//! Per-op MoE tests (spec S19-R013..R017): each device op against the engine's own function, on seeded data and on host
//! logits. The routing decision is tested on host logits so that exact ties are exact (S19-R014): equal probabilities
//! go to the lower index, in slot order.

mod common;

use common::{Rng, gpu_or_skip, q8_0_rows, rel_err, unit_vec};
use strata_engine::linear::Matrix;
use strata_engine::moe::{ExpertSet, top_k};
use strata_engine::ops::{sigmoid, softmax};
use strata_gguf::GgmlType;
use strata_gpu::{ExpertDims, Ops};

/// Norm-wise tolerance of one MoE op against the engine (float order and quantiser rounding only).
const OP_TOL: f64 = 1e-5;

/// The engine's routing of host logits: softmax, `moe::top_k`, and the renormalised weights as `route_traced`.
fn cpu_route(logits: &[f32], k: usize, norm: bool) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
    let mut probs = logits.to_vec();
    softmax(&mut probs);
    let sel = top_k(&probs, k);
    let mut w: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
    if norm {
        let sum = w.iter().sum::<f32>().max(6.103_515_6e-5);
        w.iter_mut().for_each(|v| *v /= sum);
    }
    (probs, sel, w)
}

// covers S19-R013
#[test]
fn router_logits_match_engine_matvec() {
    let Some(gpu) = gpu_or_skip("router_logits_match_engine_matvec") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(40);
    let (rows, cols) = (512, 2048);
    let x = unit_vec(&mut rng, cols);
    // f32 router: eight-lane order of dot_f32_scalar
    let w: Vec<f32> = (0..rows * cols).map(|_| rng.unit() / 16.0).collect();
    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let want = {
        let mut out = vec![0f32; rows];
        Matrix::new(&bytes, GgmlType::F32, rows, cols)
            .expect("f32 layout")
            .matvec(&x, &mut out);
        out
    };
    let got = ops.matvec_f32_host(&w, rows, cols, &x).expect("device");
    let err = rel_err(&got, &want);
    eprintln!("router f32 512x2048: rel err {err:.2e}");
    assert!(err < 1e-6, "f32 router rel err {err:.2e}");
    // Q8_0 router: the S19-R004 path on the quantised input
    let q = q8_0_rows(&mut rng, rows, cols, 0.02);
    let want_q = {
        let mut out = vec![0f32; rows];
        Matrix::new(&q, GgmlType::Q8_0, rows, cols)
            .expect("q8 layout")
            .matvec(&x, &mut out);
        out
    };
    let got_q = ops.matvec_q8_0_host(&q, rows, cols, &x).expect("device");
    let err_q = rel_err(&got_q, &want_q);
    eprintln!("router Q8_0 512x2048: rel err {err_q:.2e}");
    assert!(err_q < 1e-5, "q8 router rel err {err_q:.2e}");
}

// covers S19-R014
#[test]
fn route_matches_engine_top_k_on_host_logits() {
    let Some(gpu) = gpu_or_skip("route_matches_engine_top_k_on_host_logits") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(41);
    let random =
        |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 3.0 * rng.unit()).collect() };
    let cases: Vec<(&str, Vec<f32>, usize, bool)> = vec![
        ("random 8 top-2", random(&mut rng, 8), 2, true),
        ("random 64 top-8", random(&mut rng, 64), 8, true),
        ("random 512 top-8", random(&mut rng, 512), 8, true),
        ("random 300 top-5 no norm", random(&mut rng, 300), 5, false),
        ("k == E", random(&mut rng, 4), 4, true),
        ("all equal 16 top-3", vec![0.5; 16], 3, true),
        (
            "tie across the k/k+1 boundary (3 and 5 tie for slot 3)",
            vec![5.0, 4.0, 3.0, 2.0, 1.0, 2.0, 0.0, -1.0],
            4,
            true,
        ),
        (
            "tie inside the selection (0 and 1 equal)",
            vec![1.0, 1.0, 0.0, 2.0],
            3,
            true,
        ),
        (
            "512 experts, values tie every 4th index: ties across threads",
            (0..512).map(|i| (i % 4) as f32).collect(),
            8,
            true,
        ),
    ];
    // a k the kernel cannot hold (its selection list is 16 entries) or that exceeds the expert count is refused
    for k in [0usize, 17, 513] {
        let bad = ops
            .route_host(&vec![0.0f32; 512], k, true)
            .expect_err("k outside 1..=16 and 1..=n");
        assert!(
            matches!(bad, strata_gpu::GpuError::Shape(_)),
            "k {k}: {bad:?}"
        );
    }
    for (name, logits, k, norm) in cases {
        let (want_p, want_ids, want_w) = cpu_route(&logits, k, norm);
        let (got_p, got_ids, got_w) = ops.route_host(&logits, k, norm).expect("device");
        let ids: Vec<usize> = got_ids.iter().map(|&v| v as usize).collect();
        assert_eq!(ids, want_ids, "{name}: selected experts in slot order");
        let (ep, ew) = (rel_err(&got_p, &want_p), rel_err(&got_w, &want_w));
        eprintln!("route {name}: ids {ids:?}; probs rel err {ep:.1e}, weights rel err {ew:.1e}");
        assert!(
            ep < OP_TOL && ew < OP_TOL,
            "{name}: probs {ep:.1e}, weights {ew:.1e}"
        );
    }
}

// covers S19-R014
#[test]
fn route_with_non_finite_logits_never_picks_an_out_of_range_expert() {
    let Some(gpu) = gpu_or_skip("route_with_non_finite_logits_never_picks_an_out_of_range_expert")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    // an all-NaN row used to survive the tree as id 0xFFFFFFFF with weight -1: the expert kernels then read a wrapped
    // offset (or ran expert 0 with a huge negative weight) while the head logits stayed finite
    let (_, ids, w) = ops
        .route_host(&vec![f32::NAN; 16], 4, true)
        .expect("device");
    assert!(
        ids.iter().all(|&i| (i as usize) < 16),
        "NaN row picked {ids:?}"
    );
    assert!(
        w.iter().all(|&v| v == 0.0),
        "a NaN row must not contribute an expert: {w:?}"
    );
    // infinities are a valid (if extreme) softmax input: the ids stay in range and the weights finite
    let mut logits = vec![0.0f32; 16];
    logits[3] = f32::INFINITY;
    logits[5] = f32::NEG_INFINITY;
    let (_, ids, w) = ops.route_host(&logits, 4, true).expect("device");
    assert!(ids.iter().all(|&i| (i as usize) < 16), "{ids:?}");
    assert!(w.iter().all(|v| v.is_finite()), "{w:?}");
}

// covers S19-R015
#[test]
fn expert_matvec_matches_engine_per_expert() {
    let Some(gpu) = gpu_or_skip("expert_matvec_matches_engine_per_expert") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(42);
    // gate/up shape: rows 64, cols 256, 8 experts, a shared activation
    // down shape: rows 256, cols 128, 16 experts, each slot its own activation (a repeated expert is allowed)
    let cases = [
        (64usize, 256usize, 8usize, vec![5u32, 0, 7], false),
        (256, 128, 16, vec![2, 2, 9, 15], true),
    ];
    for (rows, cols, n_expert, ids, per_slot) in cases {
        let stack = q8_0_rows(&mut rng, n_expert * rows, cols, 0.05);
        let k = ids.len();
        let x: Vec<f32> = if per_slot {
            unit_vec(&mut rng, k * cols)
        } else {
            unit_vec(&mut rng, cols)
        };
        let dims = ExpertDims {
            rows: rows as u32,
            cols: cols as u32,
            slots: k as u32,
            per_slot,
        };
        let got = ops
            .expert_matvec_host(&stack, dims, &ids, &x)
            .expect("device");
        let set = ExpertSet::new(&stack, GgmlType::Q8_0, rows, cols, n_expert).expect("stack");
        for (s, &e) in ids.iter().enumerate() {
            let xs = if per_slot {
                &x[s * cols..(s + 1) * cols]
            } else {
                &x[..]
            };
            let mut want = vec![0f32; rows];
            set.get(e as usize).matvec(xs, &mut want);
            let err = rel_err(&got[s * rows..(s + 1) * rows], &want);
            eprintln!(
                "expert matvec {rows}x{cols} slot {s} (expert {e}, per_slot {per_slot}): rel err {err:.1e}"
            );
            assert!(err < OP_TOL, "slot {s} expert {e}: rel err {err:.1e}");
        }
    }
}

// covers S19-R017
#[test]
fn combine_matches_engine_sum_order() {
    let Some(gpu) = gpu_or_skip("combine_matches_engine_sum_order") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(43);
    let (n, k) = (64usize, 3usize);
    let x1 = unit_vec(&mut rng, n);
    let down = unit_vec(&mut rng, k * n);
    let wts = [0.5f32, 0.3, 0.2];
    let sh = unit_vec(&mut rng, n);
    let sg = 0.7f32;
    // the engine's order: slot 0 first without an add, then += in slot order; the shared term last
    let mut acc = vec![0f32; n];
    for i in 0..n {
        for s in 0..k {
            let v = down[s * n + i] * wts[s];
            acc[i] = if s == 0 { v } else { acc[i] + v };
        }
    }
    let plain: Vec<f32> = x1.iter().zip(&acc).map(|(a, b)| a + b).collect();
    let got = ops.combine_host(&x1, &down, &wts, None).expect("device");
    let err = rel_err(&got, &plain);
    eprintln!("combine (routed only): rel err {err:.1e}");
    assert!(err < OP_TOL, "combine rel err {err:.1e}");

    let gate = sigmoid(sg);
    // the engine adds the shared term to the routed sum before the residual
    let routed_sh: Vec<f32> = acc.iter().zip(&sh).map(|(a, &s)| a + s * gate).collect();
    let want_sh: Vec<f32> = x1.iter().zip(&routed_sh).map(|(a, b)| a + b).collect();
    let got_sh = ops
        .combine_host(&x1, &down, &wts, Some((&sh, sg)))
        .expect("device");
    let err_sh = rel_err(&got_sh, &want_sh);
    eprintln!("combine (with shared gate): rel err {err_sh:.1e}");
    assert!(err_sh < OP_TOL, "combine with shared rel err {err_sh:.1e}");
}
