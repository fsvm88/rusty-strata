//! A real Ternary Bonsai file on the native Vulkan engine (ADR 0047 stage 3) against the CPU engine and its speed. Hand-run:
//! `STRATA_REAL_BONSAI=<gguf> cargo test -p strata-vulkan --release --test bonsai_real -- --ignored --nocapture`.
#![allow(missing_docs)]

use std::time::Instant;
use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;
use strata_vulkan::VkBonsai;

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) },
        )
        .0
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .fold(0f64, |a, (&g, &w)| a.max(f64::from((g - w).abs() / scale)))
}

fn open() -> Option<GgufSet> {
    let Some(path) = std::env::var_os("STRATA_REAL_BONSAI") else {
        eprintln!("SKIP: STRATA_REAL_BONSAI is not set");
        return None;
    };
    Some(GgufSet::open(std::path::Path::new(&path)).expect("open"))
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_vulkan_engine_matches_the_cpu_engine_on_the_real_file() {
    let Some(set) = open() else { return };
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let mut eng = VkBonsai::load(&set, 256).expect("vulkan load");
    let mut st = cpu.new_state();
    let prompt = [760u32, 6511, 314, 9338, 369, 11, 220, 2192];
    let mut want = Vec::new();
    let mut flips = 0;
    // single tokens through the Vulkan path, teacher forced against the CPU engine
    for (pos, &tok) in prompt.iter().enumerate() {
        want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let got = eng.forward(tok).expect("vulkan forward");
        let (a, b) = (argmax(&got), argmax(&want));
        flips += usize::from(a != b);
        eprintln!(
            "token {pos}: worst relative {:e}, top-1 vulkan {a} cpu {b}",
            rel(&got, &want)
        );
    }
    // the same prompt as one chunk
    eng.reset().expect("reset");
    let got = eng.prefill(&prompt).expect("prefill");
    eprintln!(
        "chunk of {}: worst relative {:e}, top-1 vulkan {} cpu {}",
        prompt.len(),
        rel(&got, &want),
        argmax(&got),
        argmax(&want)
    );
    assert_eq!(argmax(&got), argmax(&want));
    assert_eq!(flips, 0, "top-1 must agree token by token");
}

#[test]
#[ignore = "real Bonsai file + a Vulkan device; hand-run"]
fn the_vulkan_engine_speed() {
    let Some(set) = open() else { return };
    let ctx = 4096;
    let t0 = Instant::now();
    let mut eng = VkBonsai::load(&set, ctx).expect("vulkan load");
    eprintln!("load {:.1} s", t0.elapsed().as_secs_f64());
    let toks: Vec<u32> = (0..2048u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    for n in [256usize, 1024, 2048] {
        eng.reset().expect("reset");
        let _ = eng.prefill(&toks[..256]).expect("warm");
        eng.reset().expect("reset");
        let t = Instant::now();
        let _ = eng.prefill(&toks[..n]).expect("prefill");
        let s = t.elapsed().as_secs_f64();
        eprintln!("prefill {n} tokens: {s:.2} s = {:.0} tok/s", n as f64 / s);
    }
    eng.reset().expect("reset");
    let _ = eng.prefill(&toks[..128]).expect("prefill");
    let t = Instant::now();
    let mut tok = 1234u32;
    for _ in 0..32 {
        let l = eng.forward(tok).expect("forward");
        tok = argmax(&l) as u32;
    }
    let s = t.elapsed().as_secs_f64();
    eprintln!("decode 32 tokens: {:.1} tok/s", 32.0 / s);
}
