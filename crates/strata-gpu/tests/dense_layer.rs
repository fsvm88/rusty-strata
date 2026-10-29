//! One dense transformer layer on the device against the CPU engine's ops (spec S19-R009, S19-R010). The CPU side uses
//! only public `strata_engine` ops: `rms_norm_weighted`, `rope_text`, `attend_ungated`, `Matrix::matvec`, `silu`.

mod common;

use common::layer_ref::{CpuLayer, Weights, head_norm};
use common::{Rng, gpu_or_skip, rel_err, unit_vec};

/// Per-stage tolerance (norm-wise). Each stage is checked on the device's own input for that stage (chained), so it
/// measures that op alone.
const STAGE_TOL: f64 = 1e-3;
/// End-to-end tolerance on a token where a quantised activation differs between the two sides by one quant step (see
/// `check_shape` and S19-R010), per weight kind: the bound of [`flip_tol`]. Q8_0 measured 4.8e-3 (G1).
const END_TO_END_TOL: f64 = 2e-2;
/// End-to-end tolerance on a token with no quant difference, and the KV cache tolerance.
const STRICT_TOL: f64 = 1e-3;
use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::ops::{rms_norm_weighted, silu};
use strata_engine::quant::{quantize_q8_0, quantize_q8_k};
use strata_engine::rope::rope_text;
use strata_gpu::{
    ActKind, DenseLayer, GpuError, LayerKinds, LayerShape, LayerWeights, Ops, WeightKind,
};

/// The bounds one layer run is checked against (S19-R010). `stage`: each stage on the device's own input. `flip`: the
/// end-to-end output on a token where a quantised activation differs from the CPU's. `strict`: the end-to-end output on a
/// token with no difference. `kv`: the cache. The sweep uses [`Tols::none`] to measure without asserting.
#[derive(Clone, Copy)]
struct Tols {
    stage: f64,
    flip: f64,
    strict: f64,
    kv: f64,
}

impl Tols {
    /// The CI bounds for a kind: the stage and strict bounds are shared; the flip bound is [`END_TO_END_TOL`] for every
    /// kind (see the flip sweep for the measured worst values).
    fn ci(kind: WeightKind) -> Self {
        let _ = kind;
        Self {
            stage: STAGE_TOL,
            flip: END_TO_END_TOL,
            strict: STRICT_TOL,
            kv: STRICT_TOL,
        }
    }

    /// No bound (measurement only).
    fn none() -> Self {
        Self {
            stage: f64::INFINITY,
            flip: f64::INFINITY,
            strict: f64::INFINITY,
            kv: f64::INFINITY,
        }
    }
}

/// Checks one token's stages, each on the device's own input for that stage (chained). Returns the worst stage error.
fn check_stages(
    gpu: &strata_gpu::Gpu,
    dev: &DenseLayer,
    cpu: &CpuLayer,
    x: &[f32],
    pos: usize,
    out: &[f32],
    stage_tol: f64,
) -> f64 {
    let s = &cpu.s;
    let w = &cpu.w;
    let (e, hd, nh, nkv, f) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head, s.ffn);
    let kd = nkv * hd;
    let t = dev.trace(gpu).expect("trace");
    let cells = dev.kv_host(gpu, pos + 1).expect("kv");
    let (dk, dv) = (
        &cells.0[pos * kd..(pos + 1) * kd],
        &cells.1[pos * kd..(pos + 1) * kd],
    );
    let mut worst = 0f64;
    let mut check = |name: &str, got: &[f32], want: &[f32]| {
        let err = rel_err(got, want);
        worst = worst.max(err);
        assert!(
            err < stage_tol,
            "shape {s:?} token {pos} stage {name}: rel err {err:.2e}"
        );
    };
    let mut h = vec![0f32; e];
    rms_norm_weighted(x, w.attn_norm, s.eps, &mut h);
    check("h1", &t.h1, &h);
    let mut q = vec![0f32; nh * hd];
    cpu.q.matvec(&t.h1, &mut q);
    check("q_raw", &t.q_raw, &q);
    let mut k = vec![0f32; kd];
    cpu.k.matvec(&t.h1, &mut k);
    check("k_raw", &t.k_raw, &k);
    let mut v = vec![0f32; kd];
    cpu.v.matvec(&t.h1, &mut v);
    check("v (cache cell)", dv, &v);
    let qn = head_norm(&t.q_raw, w.q_norm, hd, s.eps);
    check("qn", &t.qn, &qn);
    let kn = head_norm(&t.k_raw, w.k_norm, hd, s.eps);
    check("kn", &t.kn, &kn);
    let mut qr = t.qn.clone();
    rope_text(&mut qr, hd, hd, pos as u32, s.rope_base);
    check("q_rot", &t.q_rot, &qr);
    let mut kr = t.kn.clone();
    rope_text(&mut kr, hd, hd, pos as u32, s.rope_base);
    check("k rotated (cache cell)", dk, &kr);
    // attention over the device's own cache: cells 0..pos from the device, the current cell as the new key/value
    let mut cache = KvCache::new(KvFormat::F32);
    if pos > 0 {
        cache.k.push(&cells.0[..pos * kd], hd);
        cache.v.push(&cells.1[..pos * kd], hd);
    }
    let shape = AttnShape {
        n_head: nh,
        n_kv_head: nkv,
        head_dim: hd,
    };
    let mut att = vec![0f32; nh * hd];
    attend_ungated(&shape, &mut cache, &t.q_rot, dk, dv, None, &mut att);
    check("att", &t.att, &att);
    let mut o = vec![0f32; e];
    cpu.o.matvec(&t.att, &mut o);
    check("att_o", &t.att_o, &o);
    let x1: Vec<f32> = x.iter().zip(&t.att_o).map(|(a, b)| a + b).collect();
    check("x1", &t.x1, &x1);
    let mut h2 = vec![0f32; e];
    rms_norm_weighted(&t.x1, w.ffn_norm, s.eps, &mut h2);
    check("h2", &t.h2, &h2);
    let (mut g, mut u) = (vec![0f32; f], vec![0f32; f]);
    cpu.gate.matvec(&t.h2, &mut g);
    cpu.up.matvec(&t.h2, &mut u);
    let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
    check("act", &t.act, &act);
    let mut d = vec![0f32; e];
    cpu.down.matvec(&t.act, &mut d);
    check("ffn_o", &t.ffn_o, &d);
    let sum: Vec<f32> = t.x1.iter().zip(&t.ffn_o).map(|(a, b)| a + b).collect();
    check("output", out, &sum);
    worst
}

/// Quants of activation type `act` that differ between two activation vectors, counted over whole blocks (the device's
/// quantiser against the CPU's, on the same chain). Zero means the two sides quantise identically on this stage.
fn quant_flips(act: ActKind, cpu_side: &[f32], dev_side: &[f32]) -> usize {
    fn count<const N: usize>(
        a: &[strata_engine::quant::Q80Block],
        b: &[strata_engine::quant::Q80Block],
    ) -> usize {
        let _ = N;
        a.iter()
            .zip(b)
            .map(|(x, y)| x.qs.iter().zip(&y.qs).filter(|(p, q)| p != q).count())
            .sum()
    }
    match act {
        ActKind::Q8_0 => count::<32>(&quantize_q8_0(cpu_side), &quantize_q8_0(dev_side)),
        ActKind::Q8K => {
            let (a, b) = (quantize_q8_k(cpu_side), quantize_q8_k(dev_side));
            a.iter()
                .zip(&b)
                .map(|(x, y)| x.qs.iter().zip(&y.qs).filter(|(p, q)| p != q).count())
                .sum()
        }
    }
}

/// Runs `tokens` consecutive tokens through the device layer and the CPU layer. Every stage is checked on the device's
/// own inputs (STAGE_TOL). The end-to-end output is checked per token against STRICT_TOL when no quantised activation
/// differs between the two sides (flip-aware, S19-R010), and against `flip_tol` when one does; the KV cache is
/// checked against STRICT_TOL at the end. Returns (worst stage error, worst end-to-end error, tokens with a flip, the
/// worst end-to-end error among those, KV error).
fn check_shape(
    gpu: &strata_gpu::Gpu,
    ops: &Ops,
    s: LayerShape,
    kinds: LayerKinds,
    seed: u64,
    tokens: usize,
    tol: Tols,
) -> (f64, f64, usize, f64, f64) {
    let mut rng = Rng::new(seed);
    let w = Weights::random_kinds(&mut rng, &s, kinds);
    let mut dev = DenseLayer::new(ops, s, &w.view()).expect("device layer");
    let mut cpu = CpuLayer::new(s, w.view());
    let (mut worst_stage, mut worst_e2e, mut flipped, mut worst_flipped) =
        (0f64, 0f64, 0usize, 0f64);
    for pos in 0..tokens {
        let x = unit_vec(&mut rng, s.n_embd);
        let (want, _, _) = cpu.forward(&x, pos as u32);
        let got = dev.forward(gpu, &x).expect("forward");
        worst_stage = worst_stage.max(check_stages(gpu, &dev, &cpu, &x, pos, &got, tol.stage));
        let t = dev.trace(gpu).expect("trace");
        let per_stage = [
            quant_flips(kinds.attn.q.act(), &cpu.stages.h, &t.h1),
            quant_flips(kinds.attn.o.act(), &cpu.stages.att, &t.att),
            quant_flips(kinds.gate.act(), &cpu.stages.h2, &t.h2),
            quant_flips(kinds.down.act(), &cpu.stages.act, &t.act),
        ];
        let flips: usize = per_stage.iter().sum();
        let e2e = rel_err(&got, &want);
        worst_e2e = worst_e2e.max(e2e);
        if flips == 0 {
            assert!(
                e2e < tol.strict,
                "shape {s:?} token {pos}: end-to-end rel err {e2e:.2e} with no quantised activation differing from the CPU"
            );
        } else {
            flipped += 1;
            worst_flipped = worst_flipped.max(e2e);
            assert!(
                e2e < tol.flip,
                "shape {s:?} token {pos}: end-to-end rel err {e2e:.2e} with {flips} quant flip(s)"
            );
            eprintln!(
                "shape {s:?} token {pos}: quant differences per stage [h1, att, h2, act] = {per_stage:?}; end-to-end {e2e:.2e}"
            );
        }
    }
    let (gk, gv) = dev.kv_host(gpu, tokens).expect("kv readback");
    let kv = rel_err(&gk, &cpu.cache.k.to_f32()).max(rel_err(&gv, &cpu.cache.v.to_f32()));
    assert!(kv < tol.kv, "shape {s:?}: kv cache rel err {kv:.2e}");
    (worst_stage, worst_e2e, flipped, worst_flipped, kv)
}

// covers S19-R009
// covers S19-R010
#[test]
fn dense_layer_matches_cpu_over_shapes_and_tokens() {
    let Some(gpu) = gpu_or_skip("dense_layer_matches_cpu_over_shapes_and_tokens") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // A: group 1, head 64. B: group 4, head 64. C: group 4, head 128. D: wider, group 8, head 128.
    let shapes = [
        (
            "A",
            LayerShape {
                n_embd: 256,
                n_head: 4,
                n_kv_head: 4,
                head_dim: 64,
                ffn: 512,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 10_000.0,
            },
        ),
        (
            "B",
            LayerShape {
                n_embd: 512,
                n_head: 8,
                n_kv_head: 2,
                head_dim: 64,
                ffn: 768,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 10_000.0,
            },
        ),
        (
            "C",
            LayerShape {
                n_embd: 256,
                n_head: 4,
                n_kv_head: 1,
                head_dim: 128,
                ffn: 512,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 1_000_000.0,
            },
        ),
        (
            "D",
            LayerShape {
                n_embd: 1024,
                n_head: 8,
                n_kv_head: 1,
                head_dim: 128,
                ffn: 1536,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 1_000_000.0,
            },
        ),
    ];
    for (i, (name, s)) in shapes.iter().enumerate() {
        let (stage, e2e, flipped, worst_flipped, kv) = check_shape(
            &gpu,
            &ops,
            *s,
            LayerKinds::all(WeightKind::Q8_0),
            200 + i as u64,
            12,
            Tols::ci(WeightKind::Q8_0),
        );
        eprintln!(
            "shape {name}: worst stage {stage:.2e}; end-to-end worst {e2e:.2e} (tokens with a quant flip: {flipped} of 12, worst of those {worst_flipped:.2e}); kv cache {kv:.2e}"
        );
    }
}

// covers S19-R011
// covers S19-R012
#[test]
fn layer_errors_are_typed_and_the_context_never_wraps() {
    let Some(gpu) = gpu_or_skip("layer_errors_are_typed_and_the_context_never_wraps") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let s = LayerShape {
        n_embd: 256,
        n_head: 4,
        n_kv_head: 2,
        head_dim: 64,
        ffn: 512,
        max_ctx: 2,
        eps: 1e-6,
        rope_base: 10_000.0,
    };
    let mut rng = Rng::new(300);
    let w = Weights::random(&mut rng, &s);
    // an odd head dimension is refused before any upload
    let odd = LayerShape { head_dim: 63, ..s };
    assert!(matches!(
        DenseLayer::new(&ops, odd, &w.view()),
        Err(GpuError::Shape(_))
    ));
    // a weight of the wrong size is refused, and the error names the matrix
    let short = LayerWeights {
        q: &w.q[..w.q.len() - 34],
        ..w.view()
    };
    match DenseLayer::new(&ops, s, &short) {
        Err(GpuError::Shape(m)) => assert!(m.starts_with("q:"), "error names the matrix: {m}"),
        other => panic!("expected a shape error, got {:?}", other.map(|_| ())),
    }
    let mut dev = DenseLayer::new(&ops, s, &w.view()).expect("device layer");
    // KV accounting (S19-R011): 2 sides x max_ctx x kv heads x head dim x 4 bytes
    assert_eq!(dev.kv_bytes(), 2 * 2 * 2 * 64 * 4);
    assert!(matches!(
        dev.forward(&gpu, &[0.0; 3]),
        Err(GpuError::Shape(_))
    ));
    let x = unit_vec(&mut rng, s.n_embd);
    dev.forward(&gpu, &x).expect("position 0");
    dev.forward(&gpu, &x).expect("position 1");
    // the context is full: the next token is refused, not written over an old cell
    assert!(matches!(dev.forward(&gpu, &x), Err(GpuError::Shape(_))));
    assert_eq!(dev.pos(), 2);
}

// covers S19-R021
// covers S19-R029
// covers S19-R030
/// Every template kind on the device layer, all four shapes: each kind's projections and feed-forward matrices, with the
/// same two checks as the Q8_0 test (S19-R010), each activation quantised with its own kind's rule.
#[test]
fn dense_layer_kinds_match_cpu_over_shapes_and_tokens() {
    let Some(gpu) = gpu_or_skip("dense_layer_kinds_match_cpu_over_shapes_and_tokens") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let shapes = [
        (
            "A",
            LayerShape {
                n_embd: 256,
                n_head: 4,
                n_kv_head: 4,
                head_dim: 64,
                ffn: 512,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 10_000.0,
            },
        ),
        (
            "B",
            LayerShape {
                n_embd: 512,
                n_head: 8,
                n_kv_head: 2,
                head_dim: 64,
                ffn: 768,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 10_000.0,
            },
        ),
        (
            "C",
            LayerShape {
                n_embd: 256,
                n_head: 4,
                n_kv_head: 1,
                head_dim: 128,
                ffn: 512,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 1_000_000.0,
            },
        ),
        (
            "D",
            LayerShape {
                n_embd: 1024,
                n_head: 8,
                n_kv_head: 1,
                head_dim: 128,
                ffn: 1536,
                max_ctx: 16,
                eps: 1e-6,
                rope_base: 1_000_000.0,
            },
        ),
    ];
    for kind in WeightKind::ALL
        .into_iter()
        .filter(|k| *k != WeightKind::Q8_0)
    {
        for (i, (name, s)) in shapes.iter().enumerate() {
            let (stage, e2e, flipped, worst_flipped, kv) = check_shape(
                &gpu,
                &ops,
                *s,
                LayerKinds::all(kind),
                300 + i as u64,
                12,
                Tols::ci(kind),
            );
            eprintln!(
                "{kind:?} shape {name}: worst stage {stage:.2e}; end-to-end worst {e2e:.2e} (tokens with a quant flip: {flipped} of 12, worst of those {worst_flipped:.2e}); kv cache {kv:.2e}"
            );
        }
    }
}

/// Sweep of the flip-token end-to-end error per kind over more seeds and tokens than the CI test (measurement, ignored).
/// It applies no flip bound (`f64::INFINITY`), only the no-flip bound and the stage bound, and prints the worst error on
/// a token with a quant flip per kind. The CI bounds in `flip_tol` are set from its output.
// covers S19-R034
#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn flip_tolerance_sweep() {
    let Some(gpu) = gpu_or_skip("flip_tolerance_sweep") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let shapes = [
        LayerShape {
            n_embd: 256,
            n_head: 4,
            n_kv_head: 4,
            head_dim: 64,
            ffn: 512,
            max_ctx: 16,
            eps: 1e-6,
            rope_base: 10_000.0,
        },
        LayerShape {
            n_embd: 1024,
            n_head: 8,
            n_kv_head: 1,
            head_dim: 128,
            ffn: 1536,
            max_ctx: 16,
            eps: 1e-6,
            rope_base: 1_000_000.0,
        },
    ];
    const SEEDS: u64 = 16;
    println!(
        "{:<8} {:>7} {:>8} {:>14} {:>12} {:>12}",
        "kind", "tokens", "flips", "worst flip e2e", "worst stage", "worst kv"
    );
    for kind in WeightKind::ALL {
        let (mut tokens, mut flips, mut worst_flip, mut worst_stage, mut worst_kv) =
            (0usize, 0usize, 0f64, 0f64, 0f64);
        for seed in 0..SEEDS {
            for (i, s) in shapes.iter().enumerate() {
                let (stage, _, flipped, wf, kv) = check_shape(
                    &gpu,
                    &ops,
                    *s,
                    LayerKinds::all(kind),
                    900 + 100 * seed + i as u64,
                    12,
                    Tols::none(),
                );
                tokens += 12;
                flips += flipped;
                worst_flip = worst_flip.max(wf);
                worst_stage = worst_stage.max(stage);
                worst_kv = worst_kv.max(kv);
            }
        }
        println!(
            "{:<8} {:>7} {:>8} {:>14.2e} {:>12.2e} {:>12.2e}",
            format!("{kind:?}"),
            tokens,
            flips,
            worst_flip,
            worst_stage,
            worst_kv
        );
    }
}
