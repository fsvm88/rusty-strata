//! The Vulkan `Deepseek4Vk`/`Deepseek41Vk` engines behind the server (`VulkanBackedEngine`) on synthetic
//! `deepseek4` and `deepseek41` files (queue items 17 and 18).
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

fn synthetic_deepseek4(dir: &Path) -> PathBuf {
    let bytes = testkit::tiny_deepseek4_opts(
        2,
        &testkit::Deepseek4Opts {
            meta: tokenizer_meta(),
            ..testkit::Deepseek4Opts::default()
        },
    );
    let path = dir.join("synthetic-deepseek4.gguf");
    std::fs::write(&path, bytes).unwrap();
    path
}

fn synthetic_deepseek41(dir: &Path) -> PathBuf {
    let bytes = testkit::tiny_deepseek41_opts(
        7,
        &testkit::Deepseek41Opts {
            meta: tokenizer_meta(),
            ..testkit::Deepseek41Opts::default()
        },
    );
    let path = dir.join("synthetic-deepseek41.gguf");
    std::fs::write(&path, bytes).unwrap();
    path
}

fn check_greedy(path: &Path, arch: &str) {
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(path, "m", 64).unwrap());
    let vk: Arc<dyn Engine> =
        Arc::new(VulkanBackedEngine::open(path, "m", 64, VulkanOptions::default(), &[]).unwrap());
    assert_eq!(vk.load_info().unwrap().arch, arch);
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
    let (got, _) = run(vk.as_ref());
    eprintln!("cpu {want:?}; vk {got:?}");
    assert_eq!(got, want, "Vulkan {arch} greedy ids vs CPU");
}

#[test]
fn deepseek4_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    check_greedy(&synthetic_deepseek4(dir.path()), "deepseek4");
}

#[test]
fn deepseek41_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    check_greedy(&synthetic_deepseek41(dir.path()), "deepseek41");
}

fn check_slots(path: &Path) {
    let dir = path.parent().unwrap();
    let file = dir.join(format!(
        "slot-{}.bin",
        path.file_stem().unwrap().to_string_lossy()
    ));
    let a = VulkanBackedEngine::open(path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let req = request_greedy(PROMPT.to_vec(), 4);
    let mut tokens = Vec::new();
    a.generate(&req, &AtomicBool::new(false), &mut |t| tokens.push(t))
        .expect("generate");
    let saved = a.slot_save(&file).expect("slot_save");
    let fed = PROMPT.len() + tokens.len() - 1;
    assert_eq!(saved.tokens, fed);
    let bytes = std::fs::read(&file).unwrap();
    let b = VulkanBackedEngine::open(path, "m", 64, VulkanOptions::default(), &[]).unwrap();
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
fn deepseek4_vulkan_slots_save_restore_and_resave_identically() {
    let dir = tempfile::tempdir().unwrap();
    check_slots(&synthetic_deepseek4(dir.path()));
}

#[test]
fn deepseek41_vulkan_slots_save_restore_and_resave_identically() {
    let dir = tempfile::tempdir().unwrap();
    check_slots(&synthetic_deepseek41(dir.path()));
}

#[test]
fn deepseek4_vulkan_context_overflow_is_the_typed_context_full_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_deepseek4(dir.path());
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
}
