//! A real Ternary Bonsai file (Hadamard-folded dense `qwen35`) on the wgpu device engine against the CPU engine, teacher forced
//! over a few tokens: the device layers apply the Hadamard transforms (S17-R009, S19-R073), the head and the embedding rows stay
//! on the CPU engine. Hand-run: `STRATA_REAL_BONSAI=<gguf> cargo test -p strata-gpu --release --test bonsai_real_gpu -- --ignored --nocapture`.
#![allow(missing_docs)]

mod common;

use common::gpu_or_skip;
use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;
use strata_gpu::{EngineOptions, Hybrid35Engine, Split};

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) },
        )
        .0
}

// covers S19-R073
#[test]
#[ignore = "real Bonsai file + a Vulkan adapter; hand-run"]
fn the_real_bonsai_file_runs_on_the_wgpu_engine_like_the_cpu_engine() {
    let Some(path) = std::env::var_os("STRATA_REAL_BONSAI") else {
        eprintln!("SKIP: STRATA_REAL_BONSAI is not set");
        return;
    };
    let Some(gpu) = gpu_or_skip("the_real_bonsai_file_runs_on_the_wgpu_engine_like_the_cpu_engine")
    else {
        return;
    };
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 64,
    };
    let mut eng =
        Hybrid35Engine::load(&gpu, &set, opts, Split::Layers(cpu.hp.n_layer)).expect("device load");
    let mut st = cpu.new_state();
    let prompt = [760u32, 6511, 314, 9338, 369, 11, 220, 2192];
    let (mut worst, mut flips) = (0f64, 0usize);
    for (pos, &tok) in prompt.iter().enumerate() {
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let (_, got) = eng.step_logits(tok).expect("device step");
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let row = got
            .iter()
            .zip(&want)
            .fold(0f64, |a, (&g, &w)| a.max(f64::from((g - w).abs() / scale)));
        worst = worst.max(row);
        let (a, b) = (argmax(&got), argmax(&want));
        if a != b {
            flips += 1;
        }
        eprintln!("token {pos} (id {tok}): worst relative {row:e}, top-1 device {a} cpu {b}");
    }
    eprintln!(
        "wgpu Bonsai against the CPU engine: worst relative {worst:e}, top-1 mismatches {flips}"
    );
    assert_eq!(flips, 0, "top-1 must agree");
    assert!(worst < 5e-2, "worst {worst:e} over 0.05");
}
