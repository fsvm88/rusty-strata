//! The real gpt-oss-20b MXFP4 file on the HIP backend (hand-run; ignored by default; spec S24-R006).
//!
//! The device holds the largest leading-layer prefix that fits `STRATA_HIP_BUDGET_MIB` (default 6144; the 12 GB test cap is 12288), the
//! rest runs on the CPU engine. Every logit is compared bit for bit with the CPU engine's.
//!
//! ```text
//! STRATA_REAL_GPTOSS=/var/lib/strata/Strata-data/models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf STRATA_HIP_BUDGET_MIB=11000 \
//!     cargo test --release -p strata-hip --test gptoss_real_hip -- --ignored --nocapture --exact \
//!     the_real_gptoss_file_runs_on_the_hip_device_bit_for_bit
//! ```
#![allow(missing_docs)]

use strata_engine::gptoss::GptOss;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::KvPlan;
use strata_hip::gptoss::{HipGptOss, plan_split};

// covers S24-R006
#[test]
#[ignore = "real 12 GB file + HIP device; hand-run"]
fn the_real_gptoss_file_runs_on_the_hip_device_bit_for_bit() {
    let Some(path) = std::env::var_os("STRATA_REAL_GPTOSS") else {
        eprintln!("SKIP: STRATA_REAL_GPTOSS is not set");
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
            plan_split(&set, 64, budget_mib << 20, KvPlan::default(), true)
                .expect("a layer fits the budget")
        });
    let cpu = GptOss::load(&set).expect("cpu model");
    eprintln!(
        "HIP plan: {split} of {} layers under {budget_mib} MiB",
        cpu.hp.n_layer
    );
    let mut dev = HipGptOss::load_split(Hip::open().expect("HIP device"), &set, 64, split)
        .expect("HIP model");
    let mut st = cpu.new_state();
    let prompt = [760u32, 6511, 314, 9338, 369];
    let (mut differing, mut worst) = (0usize, 0f32);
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

// covers S24-R011
#[test]
#[ignore = "real 12 GB file + HIP device; hand-run"]
fn the_real_gptoss_chunked_prefill_matches_the_cpu_engine_bit_for_bit() {
    let Some(path) = std::env::var_os("STRATA_REAL_GPTOSS") else {
        eprintln!("SKIP: STRATA_REAL_GPTOSS is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    let split = plan_split(&set, 128, budget_mib << 20, KvPlan::default(), true)
        .expect("a layer fits the budget");
    let cpu = GptOss::load(&set).expect("cpu model");
    let mut dev = HipGptOss::load_split(Hip::open().expect("HIP device"), &set, 128, split)
        .expect("HIP model");
    // 37 tokens: chunks of 16, 16 and 5, then three single tokens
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
