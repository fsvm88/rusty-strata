//! Real-file runs for the other attention-only MoE architectures on HIP (ignored; hand-run).
//!
//! Each test loads the real GGUF, layer-splits it under `STRATA_HIP_BUDGET_MIB` (default 6144), runs the same five-token
//! prompt as the real CPU oracle and compares every logit with the CPU engine. Set:
//! `STRATA_REAL_QWEN2MOE`, `STRATA_REAL_MIXTRAL` and optionally `STRATA_HIP_BUDGET_MIB`.
#![allow(missing_docs)]

use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::moe::{HipMoe, MoeFamily, cpu_model, plan_split};

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

fn run(family: MoeFamily, path: &std::path::Path) {
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(path).expect("open the real file");
    let split = plan_split(&set, 64, budget_mib << 20, family).expect("a layer fits");
    eprintln!(
        "HIP {} plan: {split} of {} layers under {budget_mib} MiB",
        family.name(),
        cpu_model(&set, family).expect("cpu hp").hp().n_layer
    );
    let hip = Hip::open().expect("HIP device");
    let mut model = HipMoe::load_split(hip, &set, 64, split, family).expect("HIP model");
    let cpu = cpu_model(&set, family).expect("cpu model");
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
        let (a, b) = (argmax(&got), argmax(&want));
        if a != b {
            top1 += 1;
        }
        eprintln!(
            "{} token {pos} (id {tok}): worst relative {row:e}, top-1 HIP {a} CPU {b}",
            family.name()
        );
    }
    eprintln!(
        "HIP {} real (split {split}): worst relative {worst:e}, top-1 mismatches {top1}",
        family.name()
    );
    assert_eq!(top1, 0, "top-1 must agree with the CPU engine");
    // the device is the CPU engine's arithmetic bit for bit (since the rope table), so the logits are equal; a
    // noise floor would hide a one-bit difference, which this model's router and softmax amplify (ADR 0019, 14th pass)
    assert_eq!(
        worst, 0.0,
        "the logits are not the CPU engine's bit for bit"
    );
}

// covers S11-R013
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_real_qwen2moe_file_runs_on_hip() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN2MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN2MOE is not set");
        return;
    };
    run(MoeFamily::Qwen2, std::path::Path::new(&path));
}

// covers S11-R013
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_real_mixtral_file_runs_on_hip() {
    let Some(path) = std::env::var_os("STRATA_REAL_MIXTRAL") else {
        eprintln!("SKIP: STRATA_REAL_MIXTRAL is not set");
        return;
    };
    run(MoeFamily::Mixtral, std::path::Path::new(&path));
}
