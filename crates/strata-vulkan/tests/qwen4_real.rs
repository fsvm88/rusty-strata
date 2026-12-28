//! Hand-run real-file check of the Vulkan Qwen4 engine against the CPU engine:
//! `STRATA_REAL_QWEN4=<Qwen4-...gguf> cargo test -p strata-vulkan --release --test qwen4_real -- --ignored --nocapture --test-threads=1`
#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use std::path::Path;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;
use strata_vulkan::Qwen4Vk;

#[test]
#[ignore = "needs STRATA_REAL_QWEN4 and the card"]
fn qwen4_real_matches_cpu() {
    let path = std::env::var("STRATA_REAL_QWEN4").expect("STRATA_REAL_QWEN4");
    let set = GgufSet::open(Path::new(&path)).expect("open real pack");
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    eprintln!(
        "loaded cpu: layers {} e {} hc {} rank {}",
        cpu.hp.n_layer, cpu.hp.n_embd, cpu.hp.hc, cpu.hp.hc_rank
    );
    let mut vk = Qwen4Vk::open(&set, 64).expect("vulkan open");
    eprintln!("opened vulkan engine");
    let mut st = cpu.new_state();
    let tokens = [10u32, 20];
    for (t, &tok) in tokens.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let t_cpu = t0.elapsed();
        let t1 = std::time::Instant::now();
        let got = vk.step(tok).expect("vulkan step");
        let t_vk = t1.elapsed();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let rel = got.iter().zip(&want).fold(0f64, |m, (a, b)| {
            m.max(f64::from((a - b).abs()) / f64::from(scale))
        });
        let top_cpu = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        let top_vk = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        eprintln!(
            "token {t} ({tok}): rel {rel:.3e} top cpu {top_cpu} vk {top_vk}; cpu {t_cpu:?} vk {t_vk:?}"
        );
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(rel < 1e-1, "token {t}: relative error {rel:.3e}");
    }
}
