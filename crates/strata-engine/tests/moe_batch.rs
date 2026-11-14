//! S09-R005 (MoE in prefill): the tokens of a chunk are grouped by expert, so each routed expert's weights are read once
//! per chunk. Observed through `moe_forward_batch_probed`, which reports every expert pass; the output must equal
//! per-token `moe_forward` bit for bit.
#![allow(missing_docs)]

#[path = "common/experts.rs"]
mod experts;

use std::collections::BTreeMap;

use experts::{Dims, Rng, random_layer, weights};
use strata_engine::moe::{moe_forward, moe_forward_batch, moe_forward_batch_probed, route};
use strata_gguf::GgmlType;

const D: Dims = Dims {
    e: 256,
    ff: 256,
    n_expert: 8,
};
const N_USED: usize = 2;
/// Tokens per chunk: 24 tokens x 2 slots over 8 experts, so most experts serve several tokens.
const T: usize = 24;
const SEED: u64 = 0x0517_2c0d_e5a1_9b33;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

// covers S09-R005
#[test]
fn each_routed_expert_is_read_once_per_chunk_and_the_output_is_per_token_exact() {
    for ty in [GgmlType::F32, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Iq2S] {
        let mut rng = Rng(SEED ^ ty.id() as u64);
        let layer = random_layer(ty, D, &mut rng);
        let w = weights(&layer, ty, D);
        let xs: Vec<f32> = (0..T * D.e).map(|_| 0.5 * rng.unit()).collect();
        let ctx = format!("{ty:?}, seed {SEED:#x}");

        // which experts each token is routed to, and how many (token, slot) rows each expert must get
        let mut want_rows: BTreeMap<usize, usize> = BTreeMap::new();
        let mut selected = Vec::with_capacity(T);
        for x in xs.chunks(D.e) {
            let (sel, _) = route(&w, x, N_USED);
            for &ex in &sel {
                *want_rows.entry(ex).or_default() += 1;
            }
            selected.push(sel);
        }
        assert!(
            want_rows.values().any(|&n| n > 1),
            "{ctx}: no expert serves two rows, the chunk does not overlap experts"
        );

        // every expert pass the batched call makes
        let mut passes: Vec<(usize, usize)> = Vec::new();
        let mut out = vec![0f32; T * D.e];
        moe_forward_batch_probed(&w, &xs, T, N_USED, &mut out, &mut |ex, rows| {
            passes.push((ex, rows));
        });

        // one pass per routed expert: no expert twice, none unrouted, each with the rows routed to it
        let mut got_rows: BTreeMap<usize, usize> = BTreeMap::new();
        for &(ex, rows) in &passes {
            assert!(
                got_rows.insert(ex, rows).is_none(),
                "{ctx}: expert {ex} read more than once in one chunk"
            );
        }
        assert_eq!(
            got_rows, want_rows,
            "{ctx}: passes do not match the routing"
        );
        let total: usize = passes.iter().map(|p| p.1).sum();
        assert_eq!(total, T * N_USED, "{ctx}: rows over all passes");

        // the output: same as the unprobed call and as one token at a time through moe_forward
        let mut plain = vec![0f32; T * D.e];
        moe_forward_batch(&w, &xs, T, N_USED, &mut plain);
        assert_eq!(bits(&out), bits(&plain), "{ctx}: probe changed the output");
        for (t, x) in xs.chunks(D.e).enumerate() {
            let mut one = vec![0f32; D.e];
            let (sel, _) = moe_forward(&w, x, N_USED, &mut one, &mut |_, _| {});
            assert_eq!(sel, selected[t], "{ctx}: token {t} routed differently");
            assert_eq!(
                bits(&out[t * D.e..(t + 1) * D.e]),
                bits(&one),
                "{ctx}: token {t} differs from moe_forward"
            );
        }
    }
}

// covers S09-R005
#[test]
fn a_zero_token_batch_is_a_no_op_and_no_experts_zeroes_the_routed_output() {
    let mut rng = Rng(SEED ^ 0x99);
    let layer = random_layer(GgmlType::F32, D, &mut rng);
    let w = weights(&layer, GgmlType::F32, D);
    // `t = 0` used to reach `xs.chunks(0)` (a panic); a batch of no tokens writes nothing
    let mut out: Vec<f32> = Vec::new();
    moe_forward_batch(&w, &[], 0, N_USED, &mut out);
    assert!(out.is_empty());
    // `n_used = 0` has no routed sum: the routed output is overwritten with zeros, not left holding the caller's
    // values (the shared expert is added by `moe_forward_batch`, so this checks the routed half on its own)
    let xs: Vec<f32> = (0..2 * D.e).map(|_| 1.0).collect();
    let mut out = vec![7.0f32; 2 * D.e];
    strata_engine::moe::moe_forward_batch_routed_probed_with(
        &w.routed(),
        &xs,
        2,
        0,
        true,
        &mut out,
        &mut |_, _| {},
    );
    assert!(
        out.iter().all(|&v| v == 0.0),
        "n_used = 0 must zero the routed output: {:?}",
        &out[..4]
    );
}

// covers S09-R005
#[test]
fn a_shape_that_does_not_divide_evenly_is_a_no_op_not_an_index_panic() {
    let mut rng = Rng(SEED ^ 0x77);
    let layer = random_layer(GgmlType::F32, D, &mut rng);
    let w = weights(&layer, GgmlType::F32, D);
    // `xs.len() = 3` with `t = 2`: `chunks(1)` made 3 routing entries while `results`/the output loop held 2
    let xs: Vec<f32> = vec![0.25; 3];
    let mut out = vec![9.0f32; 4];
    strata_engine::moe::moe_forward_batch_routed_probed_with(
        &w.routed(),
        &xs,
        2,
        N_USED,
        true,
        &mut out,
        &mut |_, _| panic!("no expert is read for a shape that does not divide"),
    );
    assert_eq!(out, vec![9.0; 4], "the caller's values are left alone");
    // an `out` shorter than `xs` is the same kind of caller mistake (`out[ti * e..]` used to index past it)
    let xs = vec![0.25; 2 * D.e];
    let mut short = vec![9.0f32; D.e];
    strata_engine::moe::moe_forward_batch_routed_probed_with(
        &w.routed(),
        &xs,
        2,
        N_USED,
        true,
        &mut short,
        &mut |_, _| {},
    );
    assert!(short.iter().all(|&v| v == 9.0));
    // the shared expert must not touch it either
    strata_engine::moe::moe_forward_batch_probed_with(
        &w,
        &vec![0.25; 2 * D.e],
        2,
        N_USED,
        true,
        &mut short,
        &mut |_, _| {},
    );
    assert!(
        short.iter().all(|&v| v == 9.0),
        "the shared expert must not index past a short output either"
    );
}
