//! The real DeepSeek-Coder-V2-Lite Q4_K_M file on the HIP backend (hand-run; ignored by default; spec S24-R003).
//!
//! The device holds the largest leading-layer prefix that fits `STRATA_HIP_BUDGET_MIB` (default 6144; the 12 GB test cap is
//! 12288), the rest and the head run on the CPU engine. Every logit is compared bit for bit with the CPU engine's.
//!
//! ```text
//! STRATA_REAL_DEEPSEEK2=/data/rusty-strata-models/dsv2-lite/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf \
//!     cargo test --release -p strata-hip --test deepseek2_real_hip -- --ignored --nocapture --exact \
//!     the_real_deepseek2_file_runs_on_the_hip_device_bit_for_bit
//! ```
#![allow(missing_docs)]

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
        .unwrap_or_else(|| plan_split(&set, budget_mib << 20).expect("a layer fits the budget"));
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
