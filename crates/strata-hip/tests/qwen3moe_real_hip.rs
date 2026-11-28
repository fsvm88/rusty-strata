//! The real Qwen3-30B-A3B Q4_K_M file on the HIP backend, layer-split under a budget (hand-run; ignored by default).
//!
//! The device holds the largest leading-layer prefix that fits `STRATA_HIP_BUDGET_MIB` (default 6144), the rest and the
//! head run on the CPU reference; both read the same GGUF. The comparison is the CPU engine's logits per prompt token:
//! top-1 must agree and the relative error must stay inside the file's own float-order sensitivity. Run with:
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf \
//!     cargo test --release -p strata-hip --test qwen3moe_real_hip -- --ignored --nocapture
//! ```
#![allow(missing_docs)]

mod common;
use common::argmax_best;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::KvPlan;
use strata_hip::moe::{HipMoe, MoeFamily, plan_split};

// covers S11-R013
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run"]
fn the_real_qwen3_file_runs_layer_split_on_the_hip_device() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    let hip = Hip::open().expect("HIP device");
    // `STRATA_HIP_SPLIT=n` puts exactly the first n layers on the device (to find the first layer that differs)
    let split = std::env::var("STRATA_HIP_SPLIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            plan_split(
                &set,
                64,
                budget_mib << 20,
                MoeFamily::Qwen3,
                KvPlan::default(),
            )
            .expect("a layer fits the budget")
        });
    eprintln!(
        "HIP plan: {split} of {} layers under {budget_mib} MiB",
        Qwen3Moe::load(&set).expect("cpu hp").hp.n_layer
    );
    assert!(split >= 1);
    let mut model = HipMoe::load_split(hip, &set, 64, split, MoeFamily::Qwen3)
        .expect("HIP model with the split");
    let cpu = Qwen3Moe::load(&set).expect("cpu model");
    let mut st = cpu.new_state();
    let prompt = [760u32, 6511, 314, 9338, 369];
    let (mut worst, mut top1) = (0f64, 0usize);
    for (pos, &tok) in prompt.iter().enumerate() {
        let want = cpu.forward(&mut st, tok).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let mut row = 0f64;
        for (&g, &w) in got.iter().zip(&want) {
            row = row.max(f64::from((g - w).abs() / scale));
        }
        worst = worst.max(row);
        let (a, b) = (argmax_best(&got), argmax_best(&want));
        if a != b {
            top1 += 1;
        }
        eprintln!("token {pos} (id {tok}): worst relative {row:e}, top-1 HIP {a} CPU {b}");
    }
    eprintln!(
        "HIP real qwen3moe Q4_K_M (split {split}): worst relative {worst:e}, top-1 mismatches {top1}"
    );
    // the device is the CPU engine's arithmetic bit for bit (since the rope table), so the logits are equal; the
    // file's own float-order sensitivity (8.309e-2 under a 1e-5 nudge of every layer input, S17b) is why a noise floor
    // would hide a one-bit difference
    assert_eq!(top1, 0, "top-1 must agree with the CPU engine");
    assert_eq!(
        worst, 0.0,
        "the logits are not the CPU engine's bit for bit"
    );
}
