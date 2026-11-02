//! The real Qwen3.8-35B-A3B-Distill Q6_K file (492 MB) on the HIP backend, whole model on the device. Hand-run.
#![allow(missing_docs)]

use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::model35::{HipQwen35, plan_split};

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

// covers S11-R013
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_real_qwen35_file_runs_whole_on_hip() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN35") else {
        eprintln!("SKIP: STRATA_REAL_QWEN35 is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let split = plan_split(&set, 64, budget_mib << 20).expect("a layer fits");
    let mut st = cpu.new_state();
    let mut model =
        HipQwen35::load_split(Hip::open().expect("hip"), &set, 64, split).expect("hip model");
    eprintln!(
        "HIP qwen35 plan: {} of {} layers under {budget_mib} MiB",
        model.device_layers(),
        model.total_layers()
    );
    let prompt = [760u32, 6511, 314, 9338, 369];
    let (mut worst, mut top1) = (0f64, 0usize);
    for (pos, &tok) in prompt.iter().enumerate() {
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let mut row = 0f64;
        for (&g, &w) in got.iter().zip(&want) {
            row = row.max(f64::from((g - w).abs() / scale));
        }
        worst = worst.max(row);
        let (a, b) = (argmax(&got), argmax(&want));
        if a != b {
            top1 += 1;
        }
        eprintln!("token {pos} (id {tok}): worst relative {row:e}, top-1 HIP {a} CPU {b}");
    }
    eprintln!("HIP qwen35 real: worst relative {worst:e}, top-1 mismatches {top1}");
    assert_eq!(top1, 0, "top-1 must agree");
    assert!(worst < 1e-1, "worst {worst:e} over 0.1");
}
