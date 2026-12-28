//! Whole-model `qwen4exp` decode on the native Vulkan engine against the CPU engine on a synthetic fixture
//! (first cut: dense attention, no PLE/QSA).
#![allow(missing_docs)]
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

#[test]
fn qwen4_synthetic_decode_matches_cpu() {
    if device().is_none() {
        return;
    }
    // The fixture defaults to SSM state 32; the first-cut Vulkan delta kernel is the head-dim-128 `gdn.comp`, so use a
    // fixture with the real model's state size (128).
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(7, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    let mut vk = Qwen4Vk::open(&set, 64).expect("vulkan qwen4 open");
    let mut st = cpu.new_state();
    let mut rng = Rng(31);
    let mut tok = rng.next() as u32 % cfg.vocab as u32;
    let mut worst = 0f64;
    for t in 0..6 {
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let got = vk.step(tok).expect("vulkan step");
        assert_eq!(got.len(), want.len());
        let r = rel(&got, &want);
        eprintln!("step {t}: worst relative {r:.3e}");
        worst = worst.max(r);
        assert!(r < 5e-2, "step {t}: logit relative error {r:.3e}");
        // teacher-force the CPU's greedy token
        tok = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
    }
    eprintln!("worst relative over 6 tokens: {worst:.3e}");
}
