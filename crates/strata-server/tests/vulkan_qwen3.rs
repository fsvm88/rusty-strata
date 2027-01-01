//! The native Vulkan `Qwen3Vk` engine behind the server (`VulkanBackedEngine`) on synthetic `qwen3moe` (queue item 4)
//! and dense `qwen3` (queue item 7) files.
#![cfg(feature = "vulkan")]
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::arch::tokenizer_meta;
use common::generation::{PROMPT, request_greedy};
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, EngineError};
use strata_server::vulkan::{VulkanBackedEngine, VulkanOptions};
use strata_testkit as testkit;

fn synthetic_qwen3moe(dir: &Path) -> PathBuf {
    let bytes = testkit::tiny_qwen3moe_opts(
        11,
        &testkit::Qwen3Opts {
            meta: tokenizer_meta(),
            quantised: true,
            ..testkit::Qwen3Opts::default()
        },
    );
    let path = dir.join("synthetic-qwen3moe.gguf");
    std::fs::write(&path, bytes).unwrap();
    path
}

fn synthetic_qwen3_dense(dir: &Path) -> PathBuf {
    let bytes = testkit::tiny_qwen3_dense_opts(
        11,
        &testkit::Qwen3Opts {
            meta: tokenizer_meta(),
            quantised: true,
            ..testkit::Qwen3Opts::default()
        },
    );
    let path = dir.join("synthetic-qwen3-dense.gguf");
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn qwen3_dense_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3_dense(dir.path());
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let vk: Arc<dyn Engine> =
        Arc::new(VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap());
    assert_eq!(vk.load_info().unwrap().arch, "qwen3");
    assert_eq!(vk.load_info().unwrap().device, "vulkan");
    let req = request_greedy(PROMPT.to_vec(), 8);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        let st = e
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let (want, _) = run(cpu.as_ref());
    let (got, gst) = run(vk.as_ref());
    assert_eq!(got, want, "Vulkan dense qwen3 greedy ids vs CPU");
    assert_eq!(gst.steps.layers_on_device, Some(3));
}

#[test]
fn qwen3moe_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let vk: Arc<dyn Engine> =
        Arc::new(VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap());
    assert_eq!(vk.load_info().unwrap().arch, "qwen3moe");
    assert_eq!(vk.load_info().unwrap().device, "vulkan");
    let req = request_greedy(PROMPT.to_vec(), 8);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        let st = e
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let (want, _) = run(cpu.as_ref());
    let (got, gst) = run(vk.as_ref());
    eprintln!(
        "cpu {want:?}; vk {got:?}, device layers {:?}",
        gst.steps.layers_on_device
    );
    assert_eq!(got, want, "Vulkan qwen3moe greedy ids vs CPU");
    assert_eq!(gst.steps.layers_on_device, Some(3));
}

/// A budget that leaves the pool nothing: one expert at a time on the card, the CPU's tokens, and a later `/v1/vram`
/// is accepted.
// covers S19-R172, S19-R174
#[test]
fn qwen3moe_with_no_room_for_experts_keeps_the_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
    let cpu = CpuEngine::open_lazy(&path, "m", 64).unwrap();
    let options = VulkanOptions {
        vram_budget_mib: Some(1),
        ..VulkanOptions::default()
    };
    let vk = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    let req = request_greedy(PROMPT.to_vec(), 8);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        let st = e
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let (want, _) = run(&cpu);
    let (got, st) = run(&vk);
    assert_eq!(got, want);
    assert!(
        st.steps.expert_cache_misses.is_some_and(|m| m > 0),
        "{st:?}"
    );
    let (device, _) = vk.expert_cache_residency().expect("a pool");
    assert_eq!(device.iter().filter(|&&r| r).count(), 1);
    // with no reserve to keep the pool may grow, but only as far as the byte limit leaves
    let reply = vk.resize_expert_cache(Some(0)).expect("a resize");
    assert_eq!(reply["expert_cache_mib"], 0, "{reply}");
    assert_eq!(run(&vk).0, want, "after the resize");
}

// covers S19-R159
#[test]
fn qwen3moe_gives_experts_back_during_a_request_and_keeps_the_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
    let cpu = CpuEngine::open_lazy(&path, "m", 64).unwrap();
    let options = VulkanOptions {
        vram_governor: true,
        vram_reserve_mib: 0,
        ..VulkanOptions::default()
    };
    let vk = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    vk.set_pass_guard_interval(std::time::Duration::ZERO);
    let req = request_greedy(PROMPT.to_vec(), 8);
    let mut want = Vec::new();
    cpu.generate(&req, &AtomicBool::new(false), &mut |t| want.push(t))
        .expect("cpu generate");
    let resident = || {
        let (device, _) = vk.expert_cache_residency().expect("a pool");
        device.iter().filter(|&&r| r).count()
    };
    let mut got = Vec::new();
    vk.generate(&req, &AtomicBool::new(false), &mut |t| got.push(t))
        .expect("generate");
    let before = resident();
    got.clear();
    vk.generate(&req, &AtomicBool::new(false), &mut |t| {
        got.push(t);
        vk.set_governor_reserve_unapplied_mib(1 << 30);
    })
    .expect("generate");
    assert_eq!(got, want, "the shrink keeps the text");
    let after = resident();
    assert!(after < before, "{after} resident, {before} before");
}

#[test]
fn qwen3moe_vulkan_context_overflow_is_the_typed_context_full_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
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
fn lazy_vulkan_qwen3_opens_unloaded_and_loads_on_demand() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
    let marker = dir.path().join("hook-ran");
    let hook = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        format!("echo x >> {}", marker.display()),
    ];
    let vk =
        VulkanBackedEngine::open_lazy(&path, "m", 32, VulkanOptions::default(), &hook).unwrap();
    assert!(!vk.is_loaded());
    vk.load().unwrap();
    assert!(vk.is_loaded());
    assert_eq!(
        std::fs::read_to_string(&marker)
            .unwrap_or_default()
            .lines()
            .count(),
        1
    );
    assert!(
        vk.describe().contains("layers on the device"),
        "{}",
        vk.describe()
    );
}

// covers S19-R103
#[test]
fn qwen3moe_vulkan_slots_save_restore_and_resave_identically() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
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
    let b = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let restored = b.slot_restore(&file).expect("slot_restore");
    assert_eq!(restored.tokens, fed);
    let again = request_greedy(PROMPT.to_vec(), 4);
    let mut tokens2 = Vec::new();
    b.generate(&again, &AtomicBool::new(false), &mut |t| tokens2.push(t))
        .expect("generate restored");
    assert_eq!(tokens2, tokens);
    b.slot_save(&file).expect("resave");
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
}

#[test]
fn qwen3moe_vulkan_repeats_reuse_the_prompt_session() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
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
    assert_eq!(a, b);
    assert_eq!(s2.cached_tokens, PROMPT.len());
}

#[test]
fn qwen3moe_vulkan_lookup_drafts_keep_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen3moe(dir.path());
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
