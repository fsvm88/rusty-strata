//! The native Vulkan Qwen4 engine behind the server (`VulkanBackedEngine`) on a synthetic `qwen4exp` file.
#![cfg(feature = "vulkan")]
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::generation::{PROMPT, request_greedy};
use common::meta::byte_tokenizer_meta;
use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;
use strata_server::vulkan::{VulkanBackedEngine, VulkanOptions};

#[test]
fn qwen4exp_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = strata_testkit::device::qwen4::Cfg4 {
        state: 128,
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..strata_testkit::device::qwen4::Cfg4::base(
            7,
            strata_testkit::device::qwen4::Kinds4 {
                mix: strata_gguf::GgmlType::Q8_0,
                exp_gu: strata_gguf::GgmlType::Q5K,
                exp_down: strata_gguf::GgmlType::Q6K,
                sh_gu: strata_gguf::GgmlType::Q8_0,
                sh_down: strata_gguf::GgmlType::Q4K,
            },
            strata_gguf::GgmlType::Bf16,
        )
    };
    let path = dir.path().join("synthetic-qwen4exp.gguf");
    std::fs::write(&path, strata_testkit::device::qwen4::write(&cfg)).unwrap();
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let vk: Arc<dyn Engine> =
        Arc::new(VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap());
    assert_eq!(vk.load_info().unwrap().arch, "qwen4exp");
    assert_eq!(vk.load_info().unwrap().device, "vulkan");
    // greeting prompt (byte tokenizer: ids are bytes)
    let req = request_greedy(PROMPT.to_vec(), 8);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        let st = e
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let _ = &req;
    let (want, wst) = run(cpu.as_ref());
    let (got, gst) = run(vk.as_ref());
    eprintln!(
        "cpu {want:?} finish {:?}; vk {got:?} finish {:?}",
        wst.finish, gst.finish
    );
    assert_eq!(want.len(), got.len());
    assert_eq!(got, want, "Vulkan qwen4exp greedy ids vs CPU");
}
