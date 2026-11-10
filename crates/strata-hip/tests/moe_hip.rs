//! Whole-model parity for the other attention-only MoE architectures on HIP (`qwen2moe`, `mixtral`).
#![allow(missing_docs)]

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;

mod common;
use common::{Rng, argmax, hip_or_skip_named};
use fixture::{Cfg, Family};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::moe::{HipMoe, MoeFamily};

fn model_file(cfg: &Cfg, tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "strata-hip-{tag}-{}-{}-{:?}-{}.gguf",
        std::process::id(),
        cfg.seed,
        cfg.weight,
        cfg.tied
    ));
    std::fs::write(&p, fixture::write(cfg)).expect("write fixture");
    p
}

fn compare(hip: Hip, family: MoeFamily, cfg: &Cfg, tokens: &[u32], new: usize, tol: f32) {
    let tag = match family {
        MoeFamily::Qwen2 => "qwen2moe",
        MoeFamily::Mixtral => "mixtral",
    };
    let path = model_file(cfg, tag);
    let set = GgufSet::open(&path).expect("open");
    let cpu = strata_hip::moe::cpu_model(&set, family).expect("cpu model");
    let mut st = cpu.new_state();
    let mut model = HipMoe::load(hip, &set, 64, family).expect("hip model");
    let mut worst = 0f32;
    let mut last = Vec::new();
    for (step, &tok) in tokens.iter().enumerate() {
        let want = cpu.forward(&mut st, tok).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        for (&g, &w) in got.iter().zip(&want) {
            worst = worst.max((g - w).abs() / scale);
        }
        assert_eq!(
            argmax(&got),
            argmax(&want),
            "step {step} (token {tok}): top-1"
        );
        last = want;
    }
    for step in 0..new {
        let tok = argmax(&last) as u32;
        let want = cpu.forward(&mut st, tok).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        for (&g, &w) in got.iter().zip(&want) {
            worst = worst.max((g - w).abs() / scale);
        }
        assert_eq!(argmax(&got), argmax(&want), "generated step {step}");
        last = want;
    }
    eprintln!("HIP {tag} {}: worst relative {worst:e}", cfg.weight.name());
    assert!(worst <= tol, "{tag}: worst {worst:e} over {tol:e}");
    drop(set);
    let _ = std::fs::remove_file(&path);
}

// covers S11-R013
#[test]
fn qwen2moe_q8_0_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_q8_0_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen2Moe, 61)
    };
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn qwen2moe_f32_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_f32_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg::base(Family::Qwen2Moe, 62);
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3], 4, 1e-4);
}

// covers S11-R013
#[test]
fn qwen2moe_q2_k_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_q2_k_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q2K,
        ..Cfg::base(Family::Qwen2Moe, 65)
    };
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn qwen2moe_iq2_xxs_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_iq2_xxs_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Iq2Xxs,
        ..Cfg::base(Family::Qwen2Moe, 67)
    };
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn qwen2moe_iq3_xxs_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_iq3_xxs_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Iq3Xxs,
        ..Cfg::base(Family::Qwen2Moe, 68)
    };
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn qwen2moe_iq2_s_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_iq2_s_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Iq2S,
        ..Cfg::base(Family::Qwen2Moe, 69)
    };
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn qwen2moe_iq3_s_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_iq3_s_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Iq3S,
        ..Cfg::base(Family::Qwen2Moe, 70)
    };
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn qwen2moe_iq1_m_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("qwen2moe_iq1_m_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Iq1M,
        ..Cfg::base(Family::Qwen2Moe, 71)
    };
    compare(hip, MoeFamily::Qwen2, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn mixtral_q2_k_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("mixtral_q2_k_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q2K,
        ..Cfg::base(Family::Mixtral, 66)
    };
    compare(hip, MoeFamily::Mixtral, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn mixtral_q8_0_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("mixtral_q8_0_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Mixtral, 63)
    };
    compare(hip, MoeFamily::Mixtral, &cfg, &[5, 17, 3, 90], 5, 1e-4);
}

// covers S11-R013
#[test]
fn mixtral_with_biases_and_a_tied_head_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_named("mixtral_with_biases_and_a_tied_head_matches_the_cpu_engine")
    else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        biases: true,
        tied: true,
        ..Cfg::base(Family::Mixtral, 64)
    };
    compare(hip, MoeFamily::Mixtral, &cfg, &[5, 17, 3], 4, 1e-4);
}
