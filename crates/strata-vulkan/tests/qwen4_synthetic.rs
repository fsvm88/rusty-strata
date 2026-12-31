//! Whole-model `qwen4exp` decode on the native Vulkan engine against the CPU engine on synthetic fixtures (first
//! cut: dense attention and PLE, no QSA/expert offload).
#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::if_same_then_else,
    clippy::chunks_exact_to_as_chunks,
    clippy::excessive_precision,
    clippy::single_element_loop
)]
mod common;

use common::{Rng, device};
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgmlType;
use strata_testkit::device::qwen4::{Cfg4, Kinds4, set_of};
use strata_vulkan::Qwen4Vk;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    })
}

// covers S19-R093, S19-R097, S19-R113, S04-R074
#[test]
fn qwen4_synthetic_decode_matches_cpu() {
    if device().is_none() {
        return;
    }
    // The fixture defaults to SSM state 32; the first-cut Vulkan delta kernel is the head-dim-128 `gdn.comp`, so use a
    // fixture with the real model's state size (128).
    let configs = [
        (
            "base",
            Cfg4 {
                state: 128,
                ..Cfg4::base(7, Kinds4::a(), GgmlType::Bf16)
            },
        ),
        (
            "ple layer 1",
            Cfg4 {
                state: 128,
                ple_layer: Some(1),
                interval: 4,
                ple_type: GgmlType::Bf16,
                ..Cfg4::base(17, Kinds4::a(), GgmlType::Bf16)
            },
        ),
        (
            "ple layer 0",
            Cfg4 {
                state: 128,
                ple_layer: Some(0),
                interval: 4,
                ple_type: GgmlType::Bf16,
                ..Cfg4::base(19, Kinds4::a(), GgmlType::Bf16)
            },
        ),
        (
            "qsa",
            Cfg4 {
                state: 128,
                index_ratio: 4,
                index_heads: 2,
                index_dim: 32,
                index_top_k: 4,
                ..Cfg4::base(23, Kinds4::a(), GgmlType::Bf16)
            },
        ),
    ];
    for (label, cfg) in configs {
        let set = set_of(&cfg);
        let cpu = Qwen4Exp::load(&set).expect("cpu load");
        let mut vk = Qwen4Vk::open(&set, 64).expect("vulkan qwen4 open");
        let mut st = cpu.new_state();
        let mut rng = Rng(31);
        let mut tok = rng.next() as u32 % cfg.vocab as u32;
        let mut worst = 0f64;
        let steps = if label == "qsa" { 12 } else { 6 };
        for t in 0..steps {
            let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
            let got = vk.step(tok).expect("vulkan step");
            assert_eq!(got.len(), want.len());
            let r = rel(&got, &want);
            eprintln!("{label} step {t}: worst relative {r:.3e}");
            worst = worst.max(r);
            assert!(
                r < if label == "qsa" { 1.2e-1 } else { 5e-2 },
                "{label} step {t}: logit relative error {r:.3e}"
            );
            // teacher-force the CPU's greedy token
            tok = want
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
        }
        eprintln!("{label}: worst relative over 6 tokens: {worst:.3e}");
    }
}
