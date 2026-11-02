//! The real Swift IQ2_XS pack on HIP with the PLE layer on the CPU (hand-run).
#![allow(missing_docs)]

use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::model4::{HipQwen4, plan_layers};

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
#[ignore = "real 68 GB pack + HIP device; hand-run"]
fn the_real_swift_pack_runs_on_hip() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN4") else {
        eprintln!("SKIP: STRATA_REAL_QWEN4 is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the pack");
    let cpu = Qwen4Exp::load(&set).expect("cpu model");
    eprintln!(
        "dense limit {}, ple layer {:?}",
        cpu.hp.dense_limit,
        cpu.hp.ple.as_ref().map(|p| p.layer)
    );
    let mask = plan_layers(&set, 64, budget_mib << 20).expect("device layers");
    let n = mask.iter().filter(|&&b| b).count();
    eprintln!(
        "HIP qwen4 plan: {n} of {} layers under {budget_mib} MiB",
        cpu.hp.n_layer
    );
    assert!(n >= 1);
    let mut model =
        HipQwen4::load_split(Hip::open().expect("hip"), &set, 64, &mask).expect("hip model");
    let mut st = cpu.new_state();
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
    eprintln!("HIP qwen4 real: worst relative {worst:e}, top-1 mismatches {top1}");
    assert_eq!(top1, 0, "top-1 must agree");
    assert!(
        worst < 3.62e-1,
        "worst {worst:e} over the pack's 3.62e-1 CPU floor"
    );
}
