//! Whole-model parity: the HIP `qwen3moe` forward against the CPU engine on the synthetic fixture.
//!
//! The first milestone uses the CPU reference's arithmetic orders, so the comparison is strict: every logit is checked
//! against the CPU's and the greedy tokens must agree. With no HIP device the tests skip with a note.

#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

use common::device::fixture;

mod common;
use common::{argmax_best, hip_or_skip_device_named};
use fixture::{Cfg, Family};
use strata_engine::attention::KvFormat;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgmlType;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::KvPlan;
use strata_hip::moe::{HipMoe, MoeFamily, cpu_model, plan_split};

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
        GgmlType::Q2K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq1M,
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

// covers S11-R015
#[test]
fn the_native_mxfp4_matvec_agrees_with_the_cpu_engine() {
    // MXFP4 has no model fixture (CPU engine only), so the rows are random blocks with a sane E8M0 scale: the native kernel
    // against the CPU matvec, within the Q8_1 activation rounding.
    use common::{Rng, kquant_rows};
    use strata_engine::linear::Matrix;
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) = hip_or_skip_device_named("the_native_mxfp4_matvec_agrees_with_the_cpu_engine")
    else {
        return;
    };
    assert!(Hip::mmvq_supported(GgmlType::Mxfp4));
    let (cols, rows) = (512usize, 128usize);
    let mut rng = Rng::new(0x6d78_6670);
    let data = kquant_rows(&mut rng, GgmlType::Mxfp4, rows, cols, 1.0);
    let m = Matrix::new(&data, GgmlType::Mxfp4, rows, cols).expect("matrix");
    let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();
    let mut want = vec![0f32; rows];
    m.matvec(&x, &mut want);
    let wb = hip.buffer(&data).expect("w");
    let xb = f32_buffer_of(&hip, &x).expect("x");
    let yb = f32_buffer(&hip, rows).expect("y");
    let scratch = hip.alloc(Hip::q8_1_bytes(cols, 1)).expect("scratch");
    hip.mmvq_f32(GgmlType::Mxfp4, &wb, &xb, &scratch, &yb, cols, rows, 1)
        .expect("native matvec");
    let got = hip.download_f32(&yb, rows).expect("download");
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs() / scale)
        .fold(0f32, f32::max);
    eprintln!("native MXFP4: worst relative {worst:e}");
    assert!(worst <= 2e-2, "MXFP4: worst relative {worst:e}");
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

// covers S17-R008
// covers S11-R013
#[test]
fn the_fast_matvec_mode_stays_within_tolerance_of_the_cpu_engine() {
    // ADR 0029: with the fast mode on, the plain quantised matrices run the native kernels (Q8_1 activations), so the
    // logits are within tolerance of the CPU engine's, not bit for bit. Dense qwen3 (one-expert layers) over K-quant and
    // Q8_0 weights; the exact mode of the other tests is untouched.
    let Some(hip) =
        hip_or_skip_device_named("the_fast_matvec_mode_stays_within_tolerance_of_the_cpu_engine")
    else {
        return;
    };
    drop(hip);
    for (weight, seed) in [
        (GgmlType::Q4K, 51u64),
        (GgmlType::Q8_0, 53),
        (GgmlType::Q6K, 55),
    ] {
        let hip = Hip::open().expect("device");
        hip.set_fast_matvec(true);
        let cfg = Cfg {
            weight,
            dense: true,
            ..Cfg::base(Family::Qwen3Moe, seed)
        };
        let path = model_file(&cfg);
        let set = GgufSet::open(&path).expect("open fixture");
        let cpu = Qwen3Moe::load(&set).expect("cpu model");
        let mut st = cpu.new_state();
        let mut model = HipMoe::load(hip, &set, 64, MoeFamily::Qwen3).expect("hip model");
        let mut worst = 0f32;
        for &tok in &[5u32, 17, 3, 90, 41, 8] {
            let want = cpu.forward(&mut st, tok).expect("cpu forward");
            let got = model.forward(tok).expect("hip forward");
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            for (&g, &w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs() / scale);
            }
        }
        eprintln!("fast {weight:?}: worst relative {worst:e}");
        assert!(worst <= 5e-2, "{weight:?}: worst relative {worst:e}");
        drop(set);
        let _ = std::fs::remove_file(&path);
    }
}

// covers S11-R013
#[test]
fn the_fast_mode_runs_routed_experts_through_the_expert_indexed_launch() {
    // ADR 0029: Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 experts (no pointer table, resident) take the one-launch expert-indexed native
    // kernel; the logits stay within tolerance of the CPU engine, and the launch counter shows the fast path ran. The
    // greedy tokens are not compared (a near tie may flip under the Q8_1 activation rounding).
    if hip_or_skip_device_named(
        "the_fast_mode_runs_routed_experts_through_the_expert_indexed_launch",
    )
    .is_none()
    {
        return;
    }
    for (weight, seed) in [
        (GgmlType::Q4K, 61u64),
        (GgmlType::Q5K, 62),
        (GgmlType::Q6K, 63),
        (GgmlType::Q3K, 64),
        (GgmlType::Q8_0, 65),
    ] {
        let hip = Hip::open().expect("device");
        hip.set_fast_matvec(true);
        let cfg = Cfg {
            weight,
            ..Cfg::base(Family::Qwen3Moe, seed)
        };
        let path = model_file(&cfg);
        let set = GgufSet::open(&path).expect("open fixture");
        let cpu = Qwen3Moe::load(&set).expect("cpu model");
        let mut st = cpu.new_state();
        let mut model = HipMoe::load(hip, &set, 64, MoeFamily::Qwen3).expect("hip model");
        let mut worst = 0f32;
        for &tok in &[5u32, 17, 3, 90, 41, 8, 22] {
            let want = cpu.forward(&mut st, tok).expect("cpu forward");
            let got = model.forward(tok).expect("hip forward");
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            for (&g, &w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs() / scale);
            }
        }
        let launches = model.fast_launches();
        eprintln!("fast routed {weight:?}: worst relative {worst:e}, {launches} native launches");
        assert!(launches > 0, "{weight:?}: the native path never ran");
        // the synthetic Q6_K blocks (random scales) cost the Q8_1 activation rounding more than real weights do: the dense
        // plain launch already shows 3.4e-2, and the indexed launch equals the plain one (the test below)
        let bound = if weight == GgmlType::Q6K { 1e-1 } else { 5e-2 };
        assert!(worst <= bound, "{weight:?}: worst relative {worst:e}");
        drop(set);
        let _ = std::fs::remove_file(&path);
    }
}

// covers S11-R017
#[test]
fn a_fast_mode_prompt_chunk_runs_the_grouped_experts_within_tolerance_of_the_cpu_engine() {
    // ADR 0034: in fast mode a MoE model whose matrices all have fast kernels takes prompt chunks of up to 256 rows through the grouped
    // expert launch; a 37-token prompt (one chunk above the 16-row limit) and the tokens after it stay within tolerance of the CPU engine.
    if hip_or_skip_device_named(
        "a_fast_mode_prompt_chunk_runs_the_grouped_experts_within_tolerance_of_the_cpu_engine",
    )
    .is_none()
    {
        return;
    }
    let toks: Vec<u32> = (0..42).map(|i| (i * 7 + 3) % 90).collect();
    // Q8_0 is left out: the fixture's Q8_0 quants are all non-negative, so the attention scores are in the tens of thousands, the softmax
    // is one-hot and any fp16 perturbation of the GEMM flips the winning key (the fp16 GEMM itself is checked on Q8_0 shapes of this
    // fixture above, and the grouped kernel on Q8_0 in the kernel-level test)
    for (weight, seed) in [
        (GgmlType::Q4K, 71u64),
        (GgmlType::Q5K, 72),
        (GgmlType::Q6K, 73),
    ] {
        let hip = Hip::open().expect("device");
        hip.set_fast_matvec(true);
        let cfg = Cfg {
            weight,
            ..Cfg::base(Family::Qwen3Moe, seed)
        };
        let path = model_file(&cfg);
        let set = GgufSet::open(&path).expect("open fixture");
        let cpu = Qwen3Moe::load(&set).expect("cpu model");
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).expect("cpu forward"))
            .collect();
        let mut model = HipMoe::load(hip, &set, 64, MoeFamily::Qwen3).expect("hip model");
        assert!(
            model.chunk_capacity() > 16,
            "{weight:?}: the grouped path is not on"
        );
        model.prefill(&toks[..37]).expect("prefill");
        let mut worst = 0f32;
        for i in 37..42 {
            let got = model.forward(toks[i]).expect("hip forward");
            let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            for (&g, &w) in got.iter().zip(&want[i]) {
                worst = worst.max((g - w).abs() / scale);
            }
        }
        eprintln!("grouped chunk {weight:?}: worst relative {worst:e}");
        // random Q6_K blocks cost the Q8_1 activation rounding more than real weights (the plain native launch shows it too)
        let bound = if weight == GgmlType::Q6K { 1e-1 } else { 5e-2 };
        assert!(worst <= bound, "{weight:?}: worst relative {worst:e}");
        drop(set);
        let _ = std::fs::remove_file(&path);
    }
}

// covers S11-R013
#[test]
fn the_expert_indexed_launch_equals_the_per_expert_native_launch() {
    // ADR 0029: the same native arithmetic, so each row of the indexed launch must equal the single-expert launch on the
    // same bytes to float-reduction noise (the two differ only in the layout of the cross-warp sum), for every kind it
    // takes, with a shared (broadcast) and a per-row activation.
    use common::{Rng, kquant_rows};
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) =
        hip_or_skip_device_named("the_expert_indexed_launch_equals_the_per_expert_native_launch")
    else {
        return;
    };
    let (cols, rows, ne, ntok) = (512usize, 96usize, 6usize, 4usize);
    let mut rng = Rng::new(0xfeed_f00d);
    for kind in [
        GgmlType::Q8_0,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Q2_0,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq1M,
        GgmlType::Q2K,
        GgmlType::Mxfp4,
    ] {
        assert!(Hip::mmvq_ids_supported(kind), "{}", kind.name());
        let mut data = kquant_rows(&mut rng, kind, rows * ne, cols, 0.05);
        if kind == GgmlType::Mxfp4 {
            // some blocks have a NaN scale and must add nothing (ADR 0042), as they do in the single-pair launch
            data.iter_mut().step_by(17 * 29).for_each(|b| *b = 0xFF);
        }
        let per = data.len() / ne;
        let w_all = hip.buffer(&data).unwrap();
        let ids_host: Vec<i32> = vec![4, 0, 5, 2];
        let ids = hip
            .buffer(
                &ids_host
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
        for broadcast in [true, false] {
            let n_rows = if broadcast { 1 } else { ntok };
            let x: Vec<f32> = (0..n_rows * cols).map(|_| rng.unit() * 2.0).collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let y = f32_buffer(&hip, ntok * rows).unwrap();
            let scratch = hip.alloc(Hip::q8_1_bytes(cols, 8) * 2).unwrap();
            // SAFETY: `ids_host` is `[4, 0, 5, 2]`, all below the 6-expert stack, and the buffers match the shape.
            unsafe {
                hip.mmvq_ids(
                    kind, &w_all, per, &xb, broadcast, &scratch, &ids, 1, 0, &y, cols, rows, ntok,
                )
                .unwrap();
            }
            let got = hip.download_f32(&y, ntok * rows).unwrap();
            for t in 0..ntok {
                let e = ids_host[t] as usize;
                let wb = hip.buffer(&data[e * per..(e + 1) * per]).unwrap();
                let xr = f32_buffer_of(&hip, &x[(if broadcast { 0 } else { t }) * cols..][..cols])
                    .unwrap();
                let yr = f32_buffer(&hip, rows).unwrap();
                let sc = hip.alloc(Hip::q8_1_bytes(cols, 1)).unwrap();
                hip.mmvq_f32(kind, &wb, &xr, &sc, &yr, cols, rows, 1)
                    .unwrap();
                let want = hip.download_f32(&yr, rows).unwrap();
                let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = (0..rows)
                    .map(|r| (got[t * rows + r] - want[r]).abs() / scale)
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 1e-5,
                    "{} broadcast {broadcast} row {t}: worst relative {worst:e}",
                    kind.name()
                );
            }
        }
    }
}

// covers S11-R017
#[test]
fn the_grouped_expert_launch_equals_the_per_pair_native_launch() {
    // ADR 0034: pairs sorted by expert and cut into tiles, each weight part decoded once per tile; every pair's row must equal the
    // single-pair native launch on the same expert bytes (float-order noise only), with token rows (x_div = used) and pair rows.
    use common::{Rng, kquant_rows};
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) =
        hip_or_skip_device_named("the_grouped_expert_launch_equals_the_per_pair_native_launch")
    else {
        return;
    };
    let (cols, rows, ne, tokens, used) = (512usize, 96usize, 12usize, 37usize, 4usize);
    let n_pairs = tokens * used;
    let mut rng = Rng::new(0x6772_6f75);
    // a skewed routing: some experts get many pairs (several tiles), some none
    let ids_host: Vec<i32> = (0..n_pairs)
        .map(|p| {
            let r = rng.below(10) as usize;
            (if r < 5 { p % 3 } else { 3 + (p * 7 + r) % 6 }) as i32
        })
        .collect();
    let ids = hip
        .buffer(
            &ids_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let max_tiles = Hip::group_max_tiles(n_pairs, ne);
    let perm = hip.alloc(n_pairs * 4).unwrap();
    let tiles = hip.alloc(Hip::group_tile_bytes(max_tiles)).unwrap();
    let n_tiles = hip.alloc(4).unwrap();
    hip.group_build(&ids, n_pairs, ne, &perm, &tiles, &n_tiles)
        .unwrap();
    let count = i32::from_le_bytes(hip.download(&n_tiles, 4).unwrap().try_into().unwrap());
    assert!(
        count as usize <= max_tiles && count > 0,
        "{count} tiles of at most {max_tiles}"
    );
    for kind in [
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq1M,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Q2_0,
        GgmlType::Q2K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Mxfp4,
        GgmlType::Q8_0,
    ] {
        assert!(Hip::grouped_supported(kind), "{}", kind.name());
        let mut data = kquant_rows(&mut rng, kind, rows * ne, cols, 0.05);
        if kind == GgmlType::Mxfp4 {
            // some blocks have a NaN scale and must add nothing (ADR 0042), as they do in the single-pair launch
            data.iter_mut().step_by(17 * 29).for_each(|b| *b = 0xFF);
        }
        let per = data.len() / ne;
        let w_all = hip.buffer(&data).unwrap();
        for x_div in [used, 1] {
            let n_rows = n_pairs.div_ceil(x_div);
            let x: Vec<f32> = (0..n_rows * cols).map(|_| rng.unit() * 2.0).collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let xq = hip.alloc(Hip::q8_1_rows_bytes(cols, n_rows)).unwrap();
            hip.quantize_q8_1(&xb, &xq, cols, n_rows).unwrap();
            let y = f32_buffer(&hip, n_pairs * rows).unwrap();
            // SAFETY: `perm`/`tiles`/`n_tiles` were just written by `group_build` for the test ids (all below `ne`),
            // `w_all` holds the 12 experts `per` bytes apart, and the activation/output buffers hold `n_pairs` rows.
            unsafe {
                hip.mmvq_grouped(
                    kind,
                    &w_all,
                    per,
                    &xq,
                    x_div,
                    &y,
                    (cols, rows),
                    (&perm, &tiles, &n_tiles),
                    max_tiles,
                    None,
                )
                .unwrap();
            }
            let got = hip.download_f32(&y, n_pairs * rows).unwrap();
            for p in 0..n_pairs {
                let e = ids_host[p] as usize;
                let wb = hip.buffer(&data[e * per..(e + 1) * per]).unwrap();
                let xr = f32_buffer_of(&hip, &x[(p / x_div) * cols..][..cols]).unwrap();
                let yr = f32_buffer(&hip, rows).unwrap();
                let sc = hip.alloc(Hip::q8_1_bytes(cols, 1)).unwrap();
                hip.mmvq_f32(kind, &wb, &xr, &sc, &yr, cols, rows, 1)
                    .unwrap();
                let want = hip.download_f32(&yr, rows).unwrap();
                let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = (0..rows)
                    .map(|r| (got[p * rows + r] - want[r]).abs() / scale)
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 1e-4,
                    "{} x_div {x_div} pair {p}: worst relative {worst:e}",
                    kind.name()
                );
            }
        }
    }
}

// covers S11-R013
#[test]
fn the_fast_router_and_norm_agree_with_the_exact_kernels() {
    // ADR 0029: float wave reductions instead of the CPU-order double sums. The selected experts must be the same (random
    // logits have no near ties at this width) and every value within float noise.
    use common::Rng;
    use strata_hip::{f32_buffer, f32_buffer_of};
    if hip_or_skip_device_named("the_fast_router_and_norm_agree_with_the_exact_kernels").is_none() {
        return;
    }
    let exact = Hip::open().unwrap();
    let fast = Hip::open().unwrap();
    fast.set_fast_matvec(true);
    let mut rng = Rng::new(0x5eed_1234);
    for (n, k, norm) in [
        (128usize, 8usize, true),
        (64, 2, false),
        (256, 8, true),
        (60, 4, true),
        (512, 8, true),
    ] {
        let rows = 5usize;
        let logits: Vec<f32> = (0..rows * n).map(|_| rng.unit() * 4.0).collect();
        let run = |hip: &Hip| {
            let l = f32_buffer_of(hip, &logits).unwrap();
            let probs = f32_buffer(hip, rows * n).unwrap();
            let ids = hip.alloc(rows * k * 4).unwrap();
            let wts = f32_buffer(hip, rows * k).unwrap();
            hip.router_rows(&l, n, k, norm, &probs, &ids, &wts, rows)
                .unwrap();
            (
                hip.download_i32(&ids, rows * k).unwrap(),
                hip.download_f32(&wts, rows * k).unwrap(),
                hip.download_f32(&probs, rows * n).unwrap(),
            )
        };
        let (ie, we, pe) = run(&exact);
        let (i_f, wf, pf) = run(&fast);
        assert_eq!(ie, i_f, "n {n} k {k}: selected experts differ");
        let worst = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs() / x.abs().max(1e-6))
                .fold(0f32, f32::max)
        };
        assert!(worst(&we, &wf) < 1e-5, "n {n}: weights {}", worst(&we, &wf));
        assert!(worst(&pe, &pf) < 1e-5, "n {n}: probs {}", worst(&pe, &pf));
    }
    for n in [64usize, 2048, 2560, 5120] {
        let rows = 3usize;
        let x: Vec<f32> = (0..rows * n).map(|_| rng.unit() * 3.0).collect();
        let w: Vec<f32> = (0..n).map(|_| 1.0 + rng.unit() * 0.1).collect();
        let run = |hip: &Hip| {
            let xb = f32_buffer_of(hip, &x).unwrap();
            let wb = f32_buffer_of(hip, &w).unwrap();
            let o = f32_buffer(hip, rows * n).unwrap();
            hip.rms_norm_rows(&xb, &wb, n, 1e-6, &o, rows).unwrap();
            hip.download_f32(&o, rows * n).unwrap()
        };
        let (a, b) = (run(&exact), run(&fast));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs() / x.abs().max(1e-3))
            .fold(0f32, f32::max);
        assert!(worst < 1e-4, "rms_norm n {n}: {worst}");
    }
}

// covers S19-R139
#[test]
fn the_fast_router_picks_the_larger_probability_then_the_lower_index() {
    // The fast kernel's selection against its own probabilities, exactly: the k largest, the lower index first among equal
    // values, the weights each probability over the f32 sum of the selected ones in selection order (floored at 2^-14).
    // Logits on a coarse grid make exact ties; -inf and NaN rows the degenerate cases; widths that are not a multiple of 32.
    use common::Rng;
    use strata_hip::{f32_buffer, f32_buffer_of};
    if hip_or_skip_device_named("the_fast_router_picks_the_larger_probability_then_the_lower_index")
        .is_none()
    {
        return;
    }
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    let mut rng = Rng::new(0x7135_0139);
    for (n, k, norm) in [
        (256usize, 8usize, true),
        (256, 8, false),
        (60, 4, true),
        (200, 10, true),
        (512, 64, true),
        (512, 33, false),
        (33, 33, true),
        (128, 1, true),
    ] {
        let rows = 6usize;
        let logits: Vec<f32> = (0..rows * n)
            .map(|i| {
                let v = rng.unit() * 4.0;
                match (i / n, i % 7) {
                    (0 | 1, _) => (v * 2.0).round() / 2.0,
                    (2, 3) => f32::NEG_INFINITY,
                    (3, 5) => f32::NAN,
                    (4, _) => f32::NEG_INFINITY,
                    _ => v,
                }
            })
            .collect();
        let l = f32_buffer_of(&hip, &logits).unwrap();
        let probs = f32_buffer(&hip, rows * n).unwrap();
        let ids = hip.alloc(rows * k * 4).unwrap();
        let wts = f32_buffer(&hip, rows * k).unwrap();
        hip.router_rows(&l, n, k, norm, &probs, &ids, &wts, rows)
            .unwrap();
        let (ids, wts, probs) = (
            hip.download_i32(&ids, rows * k).unwrap(),
            hip.download_f32(&wts, rows * k).unwrap(),
            hip.download_f32(&probs, rows * n).unwrap(),
        );
        for r in 0..rows {
            let p = &probs[r * n..(r + 1) * n];
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
            let want: Vec<i32> = order[..k].iter().map(|&i| i as i32).collect();
            assert_eq!(
                &ids[r * k..(r + 1) * k],
                &want[..],
                "n {n} k {k} row {r}: selection"
            );
            let tot = order[..k].iter().fold(0f32, |t, &i| t + p[i]);
            let dv = tot.max(6.103_515_6e-5);
            for (s, &i) in order[..k].iter().enumerate() {
                let w = if norm { p[i] / dv } else { p[i] };
                assert_eq!(
                    wts[r * k + s].to_bits(),
                    w.to_bits(),
                    "n {n} k {k} row {r} slot {s}: weight"
                );
            }
        }
    }
}

// covers S11-R015, S11-R016
#[test]
fn the_fp16_gemm_matches_the_dequantised_dot() {
    // ADR 0030: dequantise to fp16 on the device, fp16 x fp16 with f32 accumulation through rocBLAS. The reference is the
    // CPU's dequantised row dotted with the activation in f64; fp16 rounding of both operands bounds the error.
    use common::{Rng, kquant_rows};
    use strata_gguf::dequantize_row;
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) = hip_or_skip_device_named("the_fp16_gemm_matches_the_dequantised_dot") else {
        return;
    };
    if !hip.gemm_available() {
        eprintln!("SKIP: rocBLAS did not open");
        return;
    }
    let mut rng = Rng::new(0x6e11_0001);
    // the second and third shapes are the synthetic MoE fixture's attention matrices
    for (kind, (cols, rows, ntok)) in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K]
        .into_iter()
        .flat_map(|k| {
            [
                (k, (768usize, 80usize, 70usize)),
                (k, (256, 256, 37)),
                (k, (256, 128, 37)),
            ]
        })
    {
        assert!(Hip::gemm_kind_supported(kind));
        let data = kquant_rows(&mut rng, kind, rows, cols, 0.05);
        let w = hip.buffer(&data).unwrap();
        let x: Vec<f32> = (0..ntok * cols).map(|_| rng.unit() * 2.0).collect();
        let xb = f32_buffer_of(&hip, &x).unwrap();
        let y = f32_buffer(&hip, ntok * rows).unwrap();
        hip.gemm_f16(kind, &w, 0, &xb, &y, cols, rows, ntok)
            .unwrap();
        let got = hip.download_f32(&y, ntok * rows).unwrap();
        let mut wf = vec![0f32; rows * cols];
        dequantize_row(kind, &data, &mut wf).unwrap();
        let mut worst = 0f64;
        let mut scale = 0f64;
        for t in 0..ntok {
            for r in 0..rows {
                let want: f64 = (0..cols)
                    .map(|k| f64::from(wf[r * cols + k]) * f64::from(x[t * cols + k]))
                    .sum();
                scale = scale.max(want.abs());
                worst = worst.max((f64::from(got[t * rows + r]) - want).abs());
            }
        }
        eprintln!(
            "gemm {}: worst absolute {worst:e} of scale {scale:e}",
            kind.name()
        );
        assert!(
            worst <= 3e-3 * scale,
            "{}: {worst:e} of {scale:e}",
            kind.name()
        );
    }
}

// covers S11-R015
#[test]
#[ignore = "timing: run by hand, with and without STRATA_GEMM_H"]
fn gemm_timing_for_a_dense_ffn_shape() {
    use common::{Rng, kquant_rows};
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) = hip_or_skip_device_named("gemm_timing_for_a_dense_ffn_shape") else {
        return;
    };
    let (cols, rows, ntok) = (2560usize, 9728usize, 256usize);
    let mut rng = Rng::new(0x71ae);
    let data = kquant_rows(&mut rng, GgmlType::Q4K, rows, cols, 0.05);
    let w = hip.buffer(&data).unwrap();
    let x: Vec<f32> = (0..ntok * cols).map(|_| rng.unit()).collect();
    let xb = f32_buffer_of(&hip, &x).unwrap();
    let y = f32_buffer(&hip, ntok * rows).unwrap();
    for _ in 0..3 {
        hip.gemm_f16(GgmlType::Q4K, &w, 0, &xb, &y, cols, rows, ntok)
            .unwrap();
    }
    hip.sync().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..20 {
        hip.gemm_f16(GgmlType::Q4K, &w, 0, &xb, &y, cols, rows, ntok)
            .unwrap();
    }
    hip.sync().unwrap();
    let per = t.elapsed().as_secs_f64() / 20.0;
    eprintln!(
        "gemm {rows}x{cols} x {ntok}: {:.0} us, {:.1} TFLOPS",
        per * 1e6,
        2.0 * (rows * cols * ntok) as f64 / per / 1e12
    );
}

// covers S23-R018
#[test]
fn a_split_moe_reports_the_cpu_tail_s_kv() {
    let Some(hip) = hip_or_skip_device_named("a_split_moe_reports_the_cpu_tail_s_kv") else {
        return;
    };
    let cfg = Cfg::base(Family::Qwen3Moe, 0x0C_0FEED);
    let path = model_file(&cfg);
    let set = GgufSet::open(&path).expect("open fixture");
    let mut model = HipMoe::load_split(hip, &set, 64, 1, MoeFamily::Qwen3).expect("split model");
    for &t in &[3u32, 7] {
        model.forward(t).expect("forward");
    }
    let u = model.kv_usage();
    assert!(u.device.is_some_and(|d| d > 0), "device KV: {u:?}");
    assert!(
        u.host.is_some_and(|h| h > 0),
        "the CPU tail holds a layer's KV and must be reported: {u:?}"
    );
    drop(set);
    let _ = std::fs::remove_file(&path);
}

// covers S24-R024
#[test]
fn the_split_plan_counts_the_kv_cache_in_its_storage_format() {
    // no device needed: the plan is arithmetic over the file's tensors. At 64k cells an f32 layer cache is 16 MiB and
    // an f16 one 8 MiB, so the exact budget of two f16 layers holds only one f32 layer (the fixture's per-layer weights
    // are far smaller than either cache)
    let path = strata_testkit::tiny_qwen3moe_file("plan-kv", 31);
    let set = GgufSet::open(&path).expect("open fixture");
    let hp = cpu_model(&set, MoeFamily::Qwen3).expect("cpu model").hp();
    let size = |name: &str| -> u64 {
        set.tensor_info(name).map_or(0, |i| {
            (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
        })
    };
    let context = 1 << 16;
    let base = size("token_embd.weight")
        + size("output_norm.weight")
        + size("output.weight")
        + (64 << 20)
        + 16 * (hp.n_head * context) as u64 * 4;
    let weights = |il: usize| -> u64 {
        let prefix = format!("blk.{il}.");
        set.tensor_names()
            .filter(|n| n.starts_with(&prefix))
            .map(&size)
            .sum()
    };
    let cell = |bytes: usize| context as u64 * 2 * (hp.n_head_kv * hp.head_dim * bytes) as u64;
    let f32_plan = KvPlan {
        format: KvFormat::F32,
        window: None,
    };
    let f16_plan = KvPlan {
        format: KvFormat::F16,
        ..f32_plan
    };
    let two_f16 = base + weights(0) + weights(1) + 2 * cell(2);
    assert_eq!(
        plan_split(&set, context, two_f16, MoeFamily::Qwen3, f16_plan).unwrap(),
        2
    );
    assert_eq!(
        plan_split(&set, context, two_f16, MoeFamily::Qwen3, f32_plan).unwrap(),
        1,
        "the f32 cache is twice as large, so the same budget must not hold the second layer"
    );
    // one f32 layer's exact cost fits; one byte less refuses it at all (the CPU tail still runs)
    let one_f32 = base + weights(0) + cell(4);
    assert_eq!(
        plan_split(&set, context, one_f32, MoeFamily::Qwen3, f32_plan).unwrap(),
        1
    );
    assert!(
        plan_split(&set, context, one_f32 - 1, MoeFamily::Qwen3, f32_plan).is_err(),
        "a budget one byte under the f32 layer must be refused"
    );
    drop(set);
    let _ = std::fs::remove_file(&path);
}
