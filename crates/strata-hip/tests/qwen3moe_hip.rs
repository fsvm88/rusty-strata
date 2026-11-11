//! Whole-model parity: the HIP `qwen3moe` forward against the CPU engine on the synthetic fixture.
//!
//! The first milestone uses the CPU reference's arithmetic orders, so the comparison is strict: every logit is checked
//! against the CPU's and the greedy tokens must agree. With no HIP device the tests skip with a note.

#![allow(missing_docs)]

use common::device::fixture;

mod common;
use common::{argmax_best, hip_or_skip_device_named};
use fixture::{Cfg, Family};
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgmlType;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::moe::{HipMoe, MoeFamily};

fn model_file(cfg: &Cfg) -> std::path::PathBuf {
    let bytes = fixture::write(cfg);
    let p = std::env::temp_dir().join(format!(
        "strata-hip-qwen3moe-{}-{}-{:?}-{:?}-{:?}-{}-{}.gguf",
        std::process::id(),
        cfg.seed,
        cfg.weight,
        cfg.router,
        cfg.norm,
        cfg.tied,
        cfg.n_layer
    ));
    std::fs::write(&p, bytes).expect("write fixture");
    p
}

/// Runs `tokens` through the CPU engine and the HIP model, comparing every logit and the greedy next tokens.
fn compare(hip: Hip, cfg: &Cfg, tokens: &[u32], new: usize, tol: f32) {
    let path = model_file(cfg);
    let set = GgufSet::open(&path).expect("open fixture");
    let cpu = Qwen3Moe::load(&set).expect("cpu model");
    let mut st = cpu.new_state();
    let mut model = HipMoe::load(hip, &set, 64, MoeFamily::Qwen3).expect("hip model");
    let mut worst = 0f32;
    let mut worst_abs = 0f32;
    let mut last = Vec::new();
    for (step, &tok) in tokens.iter().enumerate() {
        let want = cpu.forward(&mut st, tok).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        for (&g, &w) in got.iter().zip(&want) {
            worst_abs = worst_abs.max((g - w).abs());
            worst = worst.max((g - w).abs() / scale);
        }
        assert_eq!(
            argmax_best(&got),
            argmax_best(&want),
            "step {step} (token {tok}): top-1 differs"
        );
        last = want;
    }
    // greedy continuation from the last prompt row
    for step in 0..new {
        let tok = argmax_best(&last) as u32;
        let want = cpu.forward(&mut st, tok).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        let (a, b) = (argmax_best(&got), argmax_best(&want));
        assert_eq!(a, b, "generated step {step}: HIP {a} vs CPU {b}");
        let scale = want.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        for (&g, &w) in got.iter().zip(&want) {
            worst_abs = worst_abs.max((g - w).abs());
            worst = worst.max((g - w).abs() / scale);
        }
        last = want;
    }
    eprintln!(
        "HIP qwen3moe {}: {tokens:?} + {new} generated, worst relative {worst:e}, absolute {worst_abs:e}",
        cfg.weight.name()
    );
    assert!(
        worst <= tol,
        "worst relative difference {worst:e} over the {tol:e} bound"
    );
    drop(set);
    let _ = std::fs::remove_file(&path);
}

// covers S11-R013
#[test]
fn the_q8_0_whole_model_matches_the_cpu_engine() {
    // Q8_0 projections, F32 embeddings/norms/router, an untied Q8_0 head: the exact path.
    let Some(hip) = hip_or_skip_device_named("the_q8_0_whole_model_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 31)
    };
    compare(hip, &cfg, &[5, 17, 3, 90], 6, 1e-4);
}

// covers S11-R013
#[test]
fn the_f32_whole_model_matches_the_cpu_engine() {
    let Some(hip) = hip_or_skip_device_named("the_f32_whole_model_matches_the_cpu_engine") else {
        return;
    };
    let cfg = Cfg::base(Family::Qwen3Moe, 41);
    compare(hip, &cfg, &[5, 17, 3], 4, 1e-4);
}

// covers S11-R013
#[test]
fn a_tied_head_and_f16_router_run() {
    let Some(hip) = hip_or_skip_device_named("a_tied_head_and_f16_router_run") else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        router: GgmlType::F16,
        norm: GgmlType::F16,
        tied: true,
        ..Cfg::base(Family::Qwen3Moe, 43)
    };
    compare(hip, &cfg, &[5, 17, 3], 4, 1e-4);
}

// covers S11-R013
#[test]
fn the_vendored_quantised_matvecs_run_every_supported_kind() {
    // The native_mmvq kernels are the path for the kinds without an exact kernel. They quantise the activation to
    // Q8_1 while the CPU uses Q8_K/Q8_0, so the comparison is tolerance-bounded: every row within 5e-2 of its scale.
    use strata_engine::linear::Matrix;
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) =
        hip_or_skip_device_named("the_vendored_quantised_matvecs_run_every_supported_kind")
    else {
        return;
    };
    let kinds = [
        GgmlType::Q8_0,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Q2_0,
    ];
    for (i, kind) in kinds.iter().enumerate() {
        assert!(Hip::mmvq_supported(*kind), "{}", kind.name());
        let cfg = Cfg {
            n_layer: 1,
            weight: *kind,
            ..Cfg::base(Family::Qwen3Moe, 50 + i as u64)
        };
        let path = model_file(&cfg);
        let set = GgufSet::open(&path).expect("open");
        let data = set.tensor_data("blk.0.attn_q.weight").expect("tensor");
        let (cols, rows) = (256usize, 256usize);
        let m = Matrix::new(data, *kind, rows, cols).expect("matrix");
        let mut s = 0x9e37_79b9u32;
        let x: Vec<f32> = (0..cols)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect();
        let mut want = vec![0f32; rows];
        m.matvec(&x, &mut want);
        let wb = hip.buffer(data).expect("w");
        let xb = f32_buffer_of(&hip, &x).expect("x");
        let yb = f32_buffer(&hip, rows).expect("y");
        let scratch = hip.alloc(Hip::q8_1_bytes(cols, 1)).expect("scratch");
        hip.mmvq_f32(*kind, &wb, &xb, &scratch, &yb, cols, rows, 1)
            .expect("native matvec");
        let got = hip.download_f32(&yb, rows).expect("download");
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0f32, f32::max);
        eprintln!("native {}: worst relative {worst:e}", kind.name());
        assert!(worst <= 5e-2, "{}: worst {worst:e} over 5e-2", kind.name());
        drop(set);
        let _ = std::fs::remove_file(&path);
    }
}

// covers S19-R107
/// The expert-bucketed chunk path (K-quant experts: one expert block read per tile of pairs) against the token-by-token
/// rows, bit for bit, over a 19-token prompt (a 16-row chunk and a 3-row chunk). Q2_K experts are the control: they take
/// the per-slot path and must match too.
#[test]
fn the_expert_bucketed_chunks_are_the_token_by_token_rows() {
    let Some(_) =
        hip_or_skip_device_named("the_expert_bucketed_chunks_are_the_token_by_token_rows")
    else {
        return;
    };
    const TOKENS: [u32; 19] = [
        5, 17, 3, 90, 41, 8, 63, 2, 11, 70, 33, 4, 58, 26, 9, 81, 14, 47, 22,
    ];
    let last = TOKENS.len() - 1;
    // the 256-wide fixture (one block per row) and a wider one (gate/up 2 blocks per row, down 3 blocks, so the per-block
    // float chain, the activation offsets and the lanes kernel's partial rows are all exercised)
    let shapes = [(256usize, 256usize, 77u64), (512, 768, 78)];
    for (e, nff, seed) in shapes {
        for weight in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q2K] {
            let cfg = Cfg {
                n_layer: 3,
                weight,
                e,
                nff,
                ..Cfg::base(Family::Qwen3Moe, seed)
            };
            let path = model_file(&cfg);
            let set = GgufSet::open(&path).expect("open");
            // every expert in host memory (budget 0): the bucketed path runs only when the experts are offloaded
            let mut a =
                HipMoe::load_offload(Hip::open().expect("HIP"), &set, 64, 0, MoeFamily::Qwen3)
                    .expect("model");
            let rows: Vec<Vec<f32>> = TOKENS
                .iter()
                .map(|&t| a.forward(t).expect("forward"))
                .collect();
            let mut p =
                HipMoe::load_offload(Hip::open().expect("HIP"), &set, 64, 0, MoeFamily::Qwen3)
                    .expect("model");
            assert!(p.offloaded_bytes() > 0, "the experts are in host memory");
            assert_eq!(
                p.expert_bucketed(),
                weight != GgmlType::Q2K,
                "{}: the path the test is about",
                weight.name()
            );
            p.prefill(&TOKENS[..last]).expect("prefill");
            assert_eq!(
                p.forward(TOKENS[last]).expect("last"),
                rows[last],
                "{}: chunked rows differ from token by token",
                weight.name()
            );
            drop(set);
            let _ = std::fs::remove_file(&path);
        }
    }
}

// covers S17-R008
#[test]
fn a_dense_qwen3_runs_as_a_one_expert_model_and_matches_the_cpu_engine() {
    // queue item Q1b: the dense `qwen3` layer is a one-expert layer with a zero router on the device
    let Some(hip) = hip_or_skip_device_named(
        "a_dense_qwen3_runs_as_a_one_expert_model_and_matches_the_cpu_engine",
    ) else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        dense: true,
        ..Cfg::base(Family::Qwen3Moe, 47)
    };
    compare(hip, &cfg, &[5, 17, 3, 90], 6, 1e-4);
}

// covers S17-R008
#[test]
fn a_dense_qwen3_refuses_expert_offload() {
    let Some(hip) = hip_or_skip_device_named("a_dense_qwen3_refuses_expert_offload") else {
        return;
    };
    let cfg = Cfg {
        dense: true,
        ..Cfg::base(Family::Qwen3Moe, 49)
    };
    let path = model_file(&cfg);
    let set = GgufSet::open(&path).expect("open fixture");
    let err = HipMoe::load_offload(hip, &set, 64, 1 << 20, MoeFamily::Qwen3)
        .err()
        .expect("a dense model has no experts to offload");
    assert!(err.to_string().contains("dense"), "{err}");
    drop(set);
    let _ = std::fs::remove_file(&path);
}
