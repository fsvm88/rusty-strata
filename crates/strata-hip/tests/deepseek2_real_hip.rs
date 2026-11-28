//! The real DeepSeek-Coder-V2-Lite Q4_K_M file on the HIP backend (hand-run; ignored by default; spec S24-R003).
//!
//! The device holds the largest leading-layer prefix that fits `STRATA_HIP_BUDGET_MIB` (default 6144; the 12 GB test cap is
//! 12288), the rest and the head run on the CPU engine. Every logit is compared bit for bit with the CPU engine's.
//!
//! ```text
//! STRATA_REAL_DEEPSEEK2=/var/lib/strata/Strata-data/models/dsv2-lite/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf \
//!     cargo test --release -p strata-hip --test deepseek2_real_hip -- --ignored --nocapture --exact \
//!     the_real_deepseek2_file_runs_on_the_hip_device_bit_for_bit
//! ```
#![allow(missing_docs)]

use strata_engine::attention::KvFormat;
use strata_engine::deepseek2::Deepseek2;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::deepseek2::{HipDeepseek2, plan_split};

// covers S24-R003
#[test]
#[ignore = "real 10 GB file + HIP device; hand-run"]
fn the_real_deepseek2_file_runs_on_the_hip_device_bit_for_bit() {
    let Some(path) = std::env::var_os("STRATA_REAL_DEEPSEEK2") else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK2 is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    let split = std::env::var("STRATA_HIP_SPLIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            plan_split(&set, 64, budget_mib << 20, KvFormat::F32).expect("a layer fits the budget")
        });
    let cpu = Deepseek2::load(&set).expect("cpu model");
    eprintln!(
        "HIP plan: {split} of {} layers under {budget_mib} MiB",
        cpu.hp.n_layer
    );
    let mut dev = HipDeepseek2::load_split(Hip::open().expect("HIP device"), &set, 64, split)
        .expect("HIP model");
    let mut st = cpu.new_state();
    let prompt = [760u32, 6511, 314, 9338, 369];
    let mut differing = 0usize;
    let mut worst = 0f32;
    for (i, &tok) in prompt.iter().enumerate() {
        let want = cpu.forward(&mut st, tok).expect("cpu");
        let got = dev.forward(tok).expect("hip");
        let bad = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let w = want
            .iter()
            .zip(&got)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("token {i}: {bad} logits differ, worst {w:e}");
        differing += bad;
        worst = worst.max(w);
    }
    assert_eq!(
        differing, 0,
        "the HIP logits are not the CPU engine's (worst {worst:e})"
    );
}

// covers S24-R003
#[test]
#[ignore = "real 16 GB V3.2 file + HIP device + a token file; hand-run"]
fn the_real_v32_indexer_selects_on_the_device_past_its_window_bit_for_bit() {
    let (Some(path), Some(tokens)) = (
        std::env::var_os("STRATA_REAL_DEEPSEEK2"),
        std::env::var_os("STRATA_LLAMA_TOKENS"),
    ) else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK2 / STRATA_LLAMA_TOKENS are not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let toks: Vec<u32> = std::fs::read_to_string(tokens)
        .expect("token file")
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    let split = plan_split(&set, toks.len() + 8, budget_mib << 20, KvFormat::F32)
        .expect("a layer fits the budget");
    let cpu = Deepseek2::load(&set).expect("cpu model");
    let top_k = cpu.hp.indexer.expect("a V3.2 file").top_k;
    assert!(
        toks.len() > top_k + 20,
        "the prompt must pass the indexer's {top_k} cells"
    );
    // stops past the window: the indexer selects `top_k` of the cells there
    let stops = [top_k - 1, top_k, top_k + 12, toks.len() - 1];
    let mut st = cpu.new_state();
    // `STRATA_HIP_FAST=1`: fast mode (ADR 0037), where the indexer and the MLA attention run on the device and the logits are within tolerance
    let fast = std::env::var_os("STRATA_HIP_FAST").is_some();
    let hip = Hip::open().expect("HIP device");
    hip.set_fast_matvec(fast);
    let mut dev = HipDeepseek2::load_split(hip, &set, toks.len() + 8, split).expect("HIP model");
    eprintln!(
        "HIP plan: {split} of {} layers; {} tokens, stops {stops:?}",
        cpu.hp.n_layer,
        toks.len()
    );
    let mut at = 0;
    for &stop in &stops {
        let want = cpu.forward_batch(&mut st, &toks[at..=stop]).expect("cpu");
        dev.prefill(&toks[at..stop]).expect("hip prefill");
        let got = dev.forward(toks[stop]).expect("hip");
        if fast {
            let top = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
            };
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            let worst = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0f32, f32::max);
            eprintln!(
                "position {stop}: worst relative {worst:e}, top-1 cpu {:?} hip {:?}",
                top(&want),
                top(&got)
            );
            assert!(worst <= 5e-2, "position {stop}: worst relative {worst:e}");
        } else {
            let bad = want
                .iter()
                .zip(&got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            eprintln!("position {stop}: {bad} logits differ");
            assert_eq!(bad, 0, "position {stop}");
        }
        at = stop + 1;
    }
}

// covers S24-R012
#[test]
#[ignore = "real 10 GB file + HIP device; hand-run"]
fn the_real_deepseek2_chunked_prefill_matches_the_cpu_engine_bit_for_bit() {
    let Some(path) = std::env::var_os("STRATA_REAL_DEEPSEEK2") else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK2 is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    let split =
        plan_split(&set, 128, budget_mib << 20, KvFormat::F32).expect("a layer fits the budget");
    let cpu = Deepseek2::load(&set).expect("cpu model");
    let mut dev = HipDeepseek2::load_split(Hip::open().expect("HIP device"), &set, 128, split)
        .expect("HIP model");
    let toks: Vec<u32> = (0..40u32).map(|i| (i * 977 + 13) % 50_000).collect();
    let mut st = cpu.new_state();
    let want: Vec<Vec<f32>> = toks
        .iter()
        .map(|&t| cpu.forward(&mut st, t).expect("cpu"))
        .collect();
    dev.prefill(&toks[..37]).expect("hip prefill");
    for i in 37..40 {
        let got = dev.forward(toks[i]).expect("hip");
        let bad = want[i]
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!("token {i}: {bad} logits differ");
        assert_eq!(bad, 0, "token {i}");
    }
}
