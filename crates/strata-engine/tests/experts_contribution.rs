//! ADR 0018 slice 3 needs the routed sum split from its routing: `moe::experts_contribution` adds `w_i * expert_i(x)` for
//! a caller-chosen set of experts, so the host can compute the experts the device did not hold. This checks that it
//! reproduces the engine's routed sum bit for bit when given the router's own ids and weights.
#![allow(missing_docs)]

use strata_engine::linear::Matrix;
use strata_engine::moe::{ExpertSet, MoeWeights, experts_contribution, moe_forward_routed_with};
use strata_gguf::GgmlType;

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Splits the routed sum of `w` on `x` into its parts: `(ids, weights, routed_sum)`.
fn routed(
    w: &MoeWeights<'_>,
    x: &[f32],
    n_used: usize,
    norm: bool,
) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let mut out = vec![0f32; x.len()];
    let (ids, weights) =
        moe_forward_routed_with(&w.routed(), x, n_used, norm, &mut out, &mut |_, _| {});
    (ids, weights, out)
}

/// The routed sum recomputed from the ids and weights through `experts_contribution` must be the same bits, and a subset
/// of the experts must add to something else (so the helper is not a no-op).
fn check(w: &MoeWeights<'_>, x: &[f32], n_used: usize, norm: bool, label: &str) {
    let (ids, weights, want) = routed(w, x, n_used, norm);
    let mut got = vec![0f32; x.len()];
    experts_contribution(&w.routed(), x, &ids, &weights, &mut got, &mut |_, _| {});
    assert_eq!(
        bits(&got),
        bits(&want),
        "{label}: contribution vs routed sum"
    );
    if ids.len() > 1 {
        let mut part = vec![0f32; x.len()];
        experts_contribution(
            &w.routed(),
            x,
            &ids[..1],
            &weights[..1],
            &mut part,
            &mut |_, _| {},
        );
        assert_ne!(bits(&part), bits(&want), "{label}: a subset must differ");
    }
}

// covers S08-R014
#[test]
fn the_contribution_helper_reproduces_the_routed_sum() {
    // One MoE layer built directly (F32): three experts, width 8, hidden 16, deterministic weights.
    let n_expert = 3usize;
    let (e, ff) = (8usize, 16usize);
    let rows = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (seed + i as f32 * 0.017).sin() * 0.1)
            .collect()
    };
    let (g, u, d) = (
        rows(n_expert * ff * e, 1.0),
        rows(n_expert * ff * e, 2.0),
        rows(n_expert * e * ff, 3.0),
    );
    let r: Vec<f32> = (0..n_expert * e)
        .map(|i| (i as f32 * 0.031).cos() * 0.5)
        .collect();
    let (sh_g, sh_u, sh_d) = (rows(ff * e, 4.0), rows(ff * e, 5.0), rows(e * ff, 6.0));
    let sh_gate_inp: Vec<f32> = (0..e).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
    let (gb, ub, db) = (f32_bytes(&g), f32_bytes(&u), f32_bytes(&d));
    let (shg, shu, shd) = (f32_bytes(&sh_g), f32_bytes(&sh_u), f32_bytes(&sh_d));
    let rb = f32_bytes(&r);
    let w = MoeWeights {
        router: Matrix::new(&rb, GgmlType::F32, n_expert, e).unwrap(),
        gate: ExpertSet::new(&gb, GgmlType::F32, ff, e, n_expert).unwrap(),
        up: ExpertSet::new(&ub, GgmlType::F32, ff, e, n_expert).unwrap(),
        down: ExpertSet::new(&db, GgmlType::F32, e, ff, n_expert).unwrap(),
        sh_gate: Matrix::new(&shg, GgmlType::F32, ff, e).unwrap(),
        sh_up: Matrix::new(&shu, GgmlType::F32, ff, e).unwrap(),
        sh_down: Matrix::new(&shd, GgmlType::F32, e, ff).unwrap(),
        sh_gate_inp,
    };
    let x: Vec<f32> = (0..e).map(|i| (i as f32 * 0.037).sin() * 0.4).collect();
    check(&w, &x, 2, true, "normalised top-2");
    check(&w, &x, 2, false, "unnormalised top-2");
    check(&w, &x, 1, true, "top-1");
    check(&w, &x, n_expert, true, "every expert");
}
