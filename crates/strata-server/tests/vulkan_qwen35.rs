//! The native Vulkan `Qwen35Vk` engine behind the server (`VulkanBackedEngine`) on synthetic `qwen35moe` and dense
//! `qwen35` files (queue item 3 V4).
#![cfg(feature = "vulkan")]
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::generation::{PROMPT, request_greedy};
use common::meta::byte_tokenizer_meta;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, EngineError};
use strata_server::vulkan::{VulkanBackedEngine, VulkanOptions};
use strata_testkit::device::qwen4::Kinds4;
use strata_testkit::device::qwen35::Cfg35;

fn synthetic_qwen35(dir: &Path, dense: bool) -> PathBuf {
    let mut cfg = Cfg35::base(
        11,
        Kinds4 {
            mix: strata_gguf::GgmlType::Q8_0,
            exp_gu: strata_gguf::GgmlType::Q5K,
            exp_down: strata_gguf::GgmlType::Q6K,
            sh_gu: strata_gguf::GgmlType::Iq4Xs,
            sh_down: strata_gguf::GgmlType::Iq4Nl,
        },
        strata_gguf::GgmlType::Bf16,
    );
    cfg.state = 128;
    cfg.groups = 2;
    cfg.nv = 2;
    cfg.vocab = 256;
    cfg.sections = Some([8, 4, 4, 0]);
    cfg.output = strata_gguf::GgmlType::Q8_0;
    cfg.extra_meta = byte_tokenizer_meta();
    cfg.dense = dense;
    let name = if dense {
        "synthetic-qwen35-dense.gguf"
    } else {
        "synthetic-qwen35moe.gguf"
    };
    let path = dir.join(name);
    std::fs::write(&path, strata_testkit::device::qwen35::write(&cfg)).unwrap();
    path
}

// covers S19-R099
#[test]
fn qwen35moe_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen35(dir.path(), false);
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let vk: Arc<dyn Engine> =
        Arc::new(VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap());
    assert_eq!(vk.load_info().unwrap().arch, "qwen35moe");
    assert_eq!(vk.load_info().unwrap().device, "vulkan");
    let req = request_greedy(PROMPT.to_vec(), 8);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        let st = e
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let (want, wst) = run(cpu.as_ref());
    let (got, gst) = run(vk.as_ref());
    eprintln!(
        "cpu {want:?} finish {:?}; vk {got:?} finish {:?}, device layers {:?}",
        wst.finish, gst.finish, gst.steps.layers_on_device
    );
    assert_eq!(got, want, "Vulkan qwen35moe greedy ids vs CPU");
    assert_eq!(gst.steps.layers_on_device, Some(4));
}

#[test]
fn dense_qwen35_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen35(dir.path(), true);
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let vk = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    assert_eq!(vk.load_info().unwrap().arch, "qwen35");
    let req = request_greedy(PROMPT.to_vec(), 6);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        e.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        out
    };
    let want = run(cpu.as_ref());
    let got = run(&vk);
    assert_eq!(got, want, "Vulkan dense qwen35 greedy ids vs CPU");
}

#[test]
fn qwen35moe_vulkan_context_overflow_is_the_typed_context_full_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen35(dir.path(), false);
    let cancel = AtomicBool::new(false);
    let vk = VulkanBackedEngine::open(&path, "m", 4, VulkanOptions::default(), &[]).unwrap();
    let req = request_greedy(vec![1, 2, 3, 4, 5], 2);
    let err = vk
        .generate(&req, &cancel, &mut |_| {})
        .expect_err("prompt over the context");
    assert!(
        matches!(err, EngineError::ContextFull { pos: 5, max: 4 }),
        "{err:?}"
    );
    drop(vk);
    let vk = VulkanBackedEngine::open(&path, "m", 8, VulkanOptions::default(), &[]).unwrap();
    let req = request_greedy(vec![1, 2, 3, 4], 20);
    let err = vk
        .generate(&req, &cancel, &mut |_| {})
        .expect_err("generation past the context");
    assert!(
        matches!(err, EngineError::ContextFull { pos: 8, max: 8 }),
        "{err:?}"
    );
}

#[test]
fn lazy_vulkan_qwen35_opens_unloaded_and_loads_on_demand() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen35(dir.path(), false);
    let marker = dir.path().join("hook-ran");
    let hook = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        format!("echo x >> {}", marker.display()),
    ];
    let vk =
        VulkanBackedEngine::open_lazy(&path, "m", 32, VulkanOptions::default(), &hook).unwrap();
    assert!(!vk.is_loaded());
    assert!(vk.load_info().is_none());
    assert!(vk.describe().contains("not loaded"), "{}", vk.describe());
    assert!(!marker.exists(), "before_load ran at lazy open");
    vk.load().unwrap();
    assert!(vk.is_loaded());
    assert!(vk.load_info().is_some());
    let runs = std::fs::read_to_string(&marker)
        .unwrap_or_default()
        .lines()
        .count();
    assert_eq!(runs, 1, "the hook ran {runs} times");
    let text = vk.describe();
    assert!(text.contains("layers on the device"), "{text}");
}

#[test]
fn qwen35moe_vulkan_slots_save_restore_and_resave_identically() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen35(dir.path(), false);
    let file = dir.path().join("slot.bin");
    let a = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let req = request_greedy(PROMPT.to_vec(), 4);
    let mut tokens = Vec::new();
    a.generate(&req, &AtomicBool::new(false), &mut |t| tokens.push(t))
        .expect("generate");
    let saved = a.slot_save(&file).expect("slot_save");
    let fed = PROMPT.len() + tokens.len() - 1;
    assert_eq!(saved.tokens, fed);
    let bytes = std::fs::read(&file).unwrap();
    let set = strata_gguf::GgufSet::open(&path).unwrap();
    let decoded =
        strata_engine::slotfile::Slot::decode(&bytes, &set.model_id().to_string()).unwrap();
    let mut want_ids = PROMPT.to_vec();
    want_ids.extend(&tokens[..tokens.len() - 1]);
    assert_eq!(decoded.ids, want_ids);
    assert_eq!(decoded.logits.len(), 256);
    // A fresh engine takes the file; the restored prefix serves the same reply and resaves the same bytes.
    let b = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let restored = b.slot_restore(&file).expect("slot_restore");
    assert_eq!(restored.tokens, fed);
    assert_eq!(restored.bytes, bytes.len() as u64);
    let again = request_greedy(PROMPT.to_vec(), 4);
    let mut tokens2 = Vec::new();
    b.generate(&again, &AtomicBool::new(false), &mut |t| tokens2.push(t))
        .expect("generate restored");
    assert_eq!(tokens2, tokens);
    b.slot_save(&file).expect("resave");
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
}

#[test]
fn qwen35moe_vulkan_repeats_reuse_the_prompt_session() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen35(dir.path(), false);
    let vk = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let run = |req: &strata_server::engine::GenRequest| {
        let mut out = Vec::new();
        let st = vk
            .generate(req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let req = request_greedy(PROMPT.to_vec(), 3);
    let (a, s1) = run(&req);
    assert_eq!(s1.cached_tokens, 0);
    let (b, s2) = run(&req);
    assert_eq!(a, b, "an identical prompt gives the identical reply");
    assert_eq!(
        s2.cached_tokens,
        PROMPT.len(),
        "the end-of-prompt session is restored"
    );
}

#[test]
fn qwen35moe_vulkan_lookup_drafts_keep_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen35(dir.path(), false);
    let req = request_greedy(PROMPT.to_vec(), 10);
    let run = |spec_draft: usize| {
        let options = VulkanOptions {
            spec_draft,
            ..VulkanOptions::default()
        };
        let engine = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
        let mut out = Vec::new();
        let stats = engine
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, stats)
    };
    let (plain, _) = run(0);
    let (drafted, stats) = run(3);
    assert_eq!(drafted, plain, "lookup drafts changed the text");
    assert!(stats.steps.layers_on_device.unwrap_or(0) > 0);
}
