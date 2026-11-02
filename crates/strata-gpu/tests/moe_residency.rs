//! Partial expert residency of one device MoE layer (ADR 0018 slice 2, S08-R010/R012): a residency table holding only a
//! subset of a layer's experts, the stacks compacted into slot order and the kernels translating a routed expert id
//! through the slot map. The acceptance rule is placement invariance (S08-R010): the output must not depend on where an
//! expert lives. Three checks:
//!  1. an all-resident map is bit-identical to `MoeLayer::new` (every stage and the output);
//!  2. a partial map whose resident set covers every routed expert is bit-identical to `MoeLayer::new`;
//!  3. a routed expert that is not resident is *reported* and its contribution is exactly absent: the output equals the
//!     all-resident layer's combine with that slot's `wts[s] * down[s]` term omitted, and the partial layer's `act` and
//!     `down` rows for that slot are `+0.0`.

mod common;

use strata_engine::expert_plan::Placement;
use strata_gpu::{
    ExpertResidency, Gpu, LayerShape, MoeKinds, MoeLayer, MoeShape, Ops, RouterType, Stack,
    StackLayer, WeightKind,
};

use common::moe_ref::{Owned, RouterMode};
use common::{Rng, gpu_or_skip, rel_err, unit_vec};

/// Tokens per layer in these tests (the KV cache holds 16 cells).
const TOKENS: usize = 12;

/// A small synthetic MoE layer: `n_embd` = `ffn`, heads of width 64 (`n_head = n_embd / 64`, half as many KV heads),
/// `n_expert` experts top-2, F32 router, no shared expert.
fn shape(ffn: usize, n_expert: usize) -> MoeShape {
    let n_head = ffn / 64;
    MoeShape {
        layer: LayerShape {
            n_embd: ffn,
            n_head,
            n_kv_head: (n_head / 2).max(1),
            head_dim: 64,
            ffn,
            max_ctx: 16,
            eps: 1e-6,
            rope_base: 10_000.0,
            arch: Default::default(),
        },
        n_expert,
        n_used: 2,
        norm: true,
        shared_ffn: 0,
        router: RouterType::F32,
    }
}

/// A one-layer residency table holding exactly `resident`, in the order given: the planner's listing order is the slot
/// order, so a descending list is deliberately not the model order. The byte fields of the placement are not read by
/// [`ExpertResidency`], so they are filled with placeholder counts.
fn residency_of(resident: &[usize], n_expert: usize) -> ExpertResidency {
    let placement = Placement {
        resident: resident.iter().map(|&e| (0u16, e as u16)).collect(),
        resident_bytes: resident.len() as u64,
        host_bytes: (n_expert - resident.len()) as u64,
        expected_hit_rate: None,
        fits_host: true,
    };
    ExpertResidency::from_placement(&placement, 1, n_expert)
}

/// Every expert except `victim`.
fn all_but(victim: usize, n_expert: usize) -> Vec<usize> {
    (0..n_expert).filter(|&e| e != victim).collect()
}

fn assert_bits(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{name}[{i}]: {g:?} ({:#010x}) != {w:?} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// The combine of `moe_combine.wgsl` over the routed slots with the non-resident slots' term omitted:
/// `out = x1 + sum over resident slots in slot order of wts[s] * down[s]`. The device's skipped slot has `down = +0.0`,
/// so its term is `+0.0`; adding `+0.0` is exact for every f32 except `-0.0` (`x + 0.0 == x`), which is why omitting it
/// and adding it are the same bits here.
fn combine_without_skipped(x1: &[f32], down: &[f32], wts: &[f32], resident: &[bool]) -> Vec<f32> {
    let e = x1.len();
    let mut acc = vec![0f32; e];
    let mut first = true;
    for (slot, &keep) in resident.iter().enumerate() {
        if !keep {
            continue;
        }
        for i in 0..e {
            let v = down[slot * e + i] * wts[slot];
            acc[i] = if first { v } else { acc[i] + v };
        }
        first = false;
    }
    x1.iter().zip(&acc).map(|(a, b)| a + b).collect()
}

/// One layer's per-token records: the outputs and the traces of the tokens run so far.
struct Run {
    out: Vec<Vec<f32>>,
    trace: Vec<strata_gpu::MoeLayerTrace>,
}

fn run_layer(layer: &mut MoeLayer, gpu: &Gpu, tokens: &[Vec<f32>]) -> Run {
    let mut out = Vec::with_capacity(tokens.len());
    let mut trace = Vec::with_capacity(tokens.len());
    for x in tokens {
        out.push(layer.forward(gpu, x).expect("forward"));
        trace.push(layer.trace(gpu).expect("trace"));
    }
    Run { out, trace }
}

/// The test's [`TOKENS`] input vectors of width `e`.
fn tokens(rng: &mut Rng, e: usize) -> Vec<Vec<f32>> {
    (0..TOKENS).map(|_| unit_vec(rng, e)).collect()
}

// covers S08-R010
// covers S08-R012
/// An all-resident table must be the pre-residency path bit for bit (S08-R010): the same stack bytes in the same order
/// and an identity map, so every stage and the output are equal. One Q8_0 case and one K-quant (Q4_K) case cover the two
/// expert-kernel families that read the map; the other K kinds share the same template.
#[test]
fn an_all_resident_map_is_bit_identical() {
    let Some(gpu) = gpu_or_skip("an_all_resident_map_is_bit_identical") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (kind, ffn, seed) in [
        (WeightKind::Q8_0, 64usize, 700u64),
        (WeightKind::Q4K, 256, 701),
    ] {
        let s = shape(ffn, 8);
        let mut rng = Rng::new(seed);
        let owned = Owned::random_kinds(&mut rng, &s, RouterMode::Random, MoeKinds::all(kind));
        let tokens = tokens(&mut rng, s.layer.n_embd);
        let mut plain = MoeLayer::new(&ops, s, &owned.view()).expect("all-resident layer");
        let mut mapped = MoeLayer::new_with_residency(
            &ops,
            s,
            &owned.view(),
            &ExpertResidency::all(1, s.n_expert),
            0,
        )
        .expect("residency layer");
        assert_eq!(mapped.resident_experts(), s.n_expert, "{kind:?}");
        assert_eq!(
            mapped.weight_bytes(),
            plain.weight_bytes(),
            "{kind:?}: the all-resident table uploads the same bytes"
        );
        // one extra dispatch per token: the skip report
        assert_eq!(mapped.dispatches(), plain.dispatches() + 1, "{kind:?}");

        let a = run_layer(&mut plain, &gpu, &tokens);
        let b = run_layer(&mut mapped, &gpu, &tokens);
        for (pos, (ta, tb)) in a.trace.iter().zip(&b.trace).enumerate() {
            for (name, x, y) in [
                ("h1", &ta.h1, &tb.h1),
                ("q_raw", &ta.q_raw, &tb.q_raw),
                ("k_raw", &ta.k_raw, &tb.k_raw),
                ("qn", &ta.qn, &tb.qn),
                ("kn", &ta.kn, &tb.kn),
                ("q_rot", &ta.q_rot, &tb.q_rot),
                ("att", &ta.att, &tb.att),
                ("att_o", &ta.att_o, &tb.att_o),
                ("x1", &ta.x1, &tb.x1),
                ("h2", &ta.h2, &tb.h2),
                ("logits", &ta.logits, &tb.logits),
                ("probs", &ta.probs, &tb.probs),
                ("wts", &ta.wts, &tb.wts),
                ("act", &ta.act, &tb.act),
                ("down", &ta.down, &tb.down),
            ] {
                assert_bits(&format!("{kind:?} token {pos} {name}"), x, y);
            }
            assert_eq!(ta.ids, tb.ids, "{kind:?} token {pos}: routed ids");
            assert!(tb.skipped.is_empty(), "{kind:?} token {pos}: no skip");
        }
        for (pos, (x, y)) in a.out.iter().zip(&b.out).enumerate() {
            assert_bits(&format!("{kind:?} token {pos} output"), x, y);
        }
        eprintln!(
            "{kind:?} all-resident vs MoeLayer::new: {} tokens bit-identical ({} dispatches, weights {} bytes)",
            TOKENS,
            mapped.dispatches(),
            mapped.weight_bytes()
        );
    }
}

// covers S08-R010
// covers S08-R012
/// A partial table that still covers every expert the router picks must give the pre-residency result bit for bit
/// (S08-R010). The resident experts are listed in descending id order, so the slots are not the ids and every expert's
/// bytes are read through the map at a different offset. The union is collected from an all-resident run of the same
/// tokens, so the check is not vacuous; the layer itself still takes the partial map before it sees any token.
#[test]
fn a_partial_map_covering_the_routed_experts_is_bit_identical() {
    let Some(gpu) = gpu_or_skip("a_partial_map_covering_the_routed_experts_is_bit_identical")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let s = shape(64, 32);
    let mut rng = Rng::new(710);
    let owned = Owned::random(&mut rng, &s, RouterMode::Random);
    let tokens = tokens(&mut rng, s.layer.n_embd);
    let mut plain = MoeLayer::new(&ops, s, &owned.view()).expect("all-resident layer");
    let a = run_layer(&mut plain, &gpu, &tokens);

    // every expert the router picked over the tokens, hottest first
    let mut picked: Vec<usize> = Vec::new();
    for t in &a.trace {
        for &id in &t.ids {
            if !picked.contains(&(id as usize)) {
                picked.push(id as usize);
            }
        }
    }
    picked.sort_unstable_by(|x, y| y.cmp(x)); // descending: slot 0 is the largest id
    assert!(
        picked.len() < s.n_expert,
        "the test needs a partial set (picked {picked:?} of {})",
        s.n_expert
    );
    let residency = residency_of(&picked, s.n_expert);
    for (e, expected) in (0..s.n_expert).map(|e| (e, picked.iter().position(|&p| p == e))) {
        assert_eq!(
            (residency.slot(0, e) >= 0).then_some(residency.slot(0, e) as usize),
            expected,
            "expert {e} slot"
        );
    }
    let mut partial =
        MoeLayer::new_with_residency(&ops, s, &owned.view(), &residency, 0).expect("partial layer");
    assert_eq!(partial.resident_experts(), picked.len());
    assert!(partial.weight_bytes() < plain.weight_bytes());
    let b = run_layer(&mut partial, &gpu, &tokens);

    for (pos, (ta, tb)) in a.trace.iter().zip(&b.trace).enumerate() {
        for (name, x, y) in [
            ("x1", &ta.x1, &tb.x1),
            ("h2", &ta.h2, &tb.h2),
            ("probs", &ta.probs, &tb.probs),
            ("wts", &ta.wts, &tb.wts),
            ("act", &ta.act, &tb.act),
            ("down", &ta.down, &tb.down),
        ] {
            assert_bits(&format!("token {pos} {name}"), x, y);
        }
        assert_eq!(ta.ids, tb.ids, "token {pos}: routed ids");
        assert!(
            tb.skipped.is_empty(),
            "token {pos}: every picked expert is resident"
        );
    }
    assert!(partial.skipped_experts(&gpu).expect("report").is_empty());
    for (pos, (x, y)) in a.out.iter().zip(&b.out).enumerate() {
        assert_bits(&format!("token {pos} output"), x, y);
    }
    eprintln!(
        "partial map with {} of {} experts (slots in descending id order, routed set {picked:?}): {TOKENS} tokens bit-identical, weights {} of {} bytes",
        picked.len(),
        s.n_expert,
        partial.weight_bytes(),
        plain.weight_bytes()
    );
}

// covers S08-R010
// covers S08-R012
/// A routed expert that is not resident is *reported* and its numeric contribution is absent (S08-R010). The victim is
/// the first expert of the last all-resident token's routing, so it is certainly routed; the partial layer then runs the
/// same tokens at the same positions, which reproduces the all-resident routing because the weights, attention and KV
/// cache are identical. For each token:
///  - the report is exactly the routed ids whose map entry is `-1`, in router slot order;
///  - the partial layer's `act` and `down` rows for the skipped slot are `+0.0`;
///  - the output is bit-equal to `x1 + sum over resident slots of wts[s] * down[s]` built from the *all-resident*
///    trace's `x1`/`down`/`wts` with the skipped slot omitted (the device adds `wts[s] * 0 = +0.0`, which is exact).
#[test]
fn a_non_resident_expert_is_reported_and_contributes_nothing() {
    let Some(gpu) = gpu_or_skip("a_non_resident_expert_is_reported_and_contributes_nothing") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let s = shape(64, 8);
    let e = s.layer.n_embd;
    let mut rng = Rng::new(720);
    let owned = Owned::random(&mut rng, &s, RouterMode::Random);
    let tokens = tokens(&mut rng, e);
    let mut plain = MoeLayer::new(&ops, s, &owned.view()).expect("all-resident layer");
    let a = run_layer(&mut plain, &gpu, &tokens);

    let victim = a.trace.last().expect("a token").ids[0] as usize;
    let resident = all_but(victim, s.n_expert);
    let residency = residency_of(&resident, s.n_expert);
    assert_eq!(residency.slot(0, victim), strata_gpu::NOT_RESIDENT);
    let mut partial =
        MoeLayer::new_with_residency(&ops, s, &owned.view(), &residency, 0).expect("partial layer");
    assert_eq!(partial.resident_experts(), s.n_expert - 1);
    let b = run_layer(&mut partial, &gpu, &tokens);

    let mut skips = 0;
    for (pos, (ta, tb)) in a.trace.iter().zip(&b.trace).enumerate() {
        assert_eq!(
            ta.ids, tb.ids,
            "token {pos}: routing depends only on the router"
        );
        assert_bits(&format!("token {pos} wts"), &ta.wts, &tb.wts);
        let want_skipped: Vec<u32> = tb
            .ids
            .iter()
            .copied()
            .filter(|&id| residency.slot(0, id as usize) == strata_gpu::NOT_RESIDENT)
            .collect();
        assert_eq!(
            tb.skipped, want_skipped,
            "token {pos}: the report is the routed non-resident ids in slot order"
        );
        if !want_skipped.is_empty() {
            assert!(want_skipped.contains(&(victim as u32)));
            skips += 1;
        }
        // the skipped slot's arithmetic is absent at every stage: gate/up give 0, so the activation is silu(0) * 0,
        // and the down projection of that zero activation is 0
        for (slot, &id) in tb.ids.iter().enumerate() {
            let kept = residency.slot(0, id as usize) >= 0;
            let act = &tb.act[slot * s.layer.ffn..(slot + 1) * s.layer.ffn];
            let down = &tb.down[slot * e..(slot + 1) * e];
            if kept {
                let act_ref = &ta.act[slot * s.layer.ffn..(slot + 1) * s.layer.ffn];
                let down_ref = &ta.down[slot * e..(slot + 1) * e];
                assert_bits(&format!("token {pos} slot {slot} act"), act, act_ref);
                assert_bits(&format!("token {pos} slot {slot} down"), down, down_ref);
            } else {
                assert!(
                    act.iter().all(|v| v.to_bits() == 0.0f32.to_bits()),
                    "token {pos} slot {slot} (expert {id}): act must be +0"
                );
                assert!(
                    down.iter().all(|v| v.to_bits() == 0.0f32.to_bits()),
                    "token {pos} slot {slot} (expert {id}): down must be +0"
                );
            }
        }
        // the all-resident layer really does have a non-zero contribution for that expert (not a vacuous check)
        if let Some(slot) = tb.ids.iter().position(|&id| id as usize == victim) {
            assert!(
                ta.down[slot * e..(slot + 1) * e]
                    .iter()
                    .any(|v| v.abs() > 1e-6),
                "token {pos}: the victim's all-resident down output is zero"
            );
        }
        let kept: Vec<bool> = tb
            .ids
            .iter()
            .map(|&id| residency.slot(0, id as usize) >= 0)
            .collect();
        let want = combine_without_skipped(&ta.x1, &ta.down, &ta.wts, &kept);
        assert_bits(
            &format!("token {pos} output without the skipped term"),
            &b.out[pos],
            &want,
        );
    }
    assert!(skips > 0, "no token routed the non-resident expert");
    // the buffer read after the last token is that token's report (the traces above are per-token snapshots)
    assert_eq!(
        partial.skipped_experts(&gpu).expect("report"),
        b.trace.last().expect("a token").skipped
    );
    eprintln!(
        "expert {victim} not resident ({} of {} on the device): {skips} of {TOKENS} tokens skipped it; each output is bit-equal to the all-resident combine with that slot's term omitted",
        partial.resident_experts(),
        s.n_expert
    );
}

/// Builds the same layer as the CPU's [`strata_engine::moe::MoeWeights`] (ADR 0018 slice 3's host side) from the bytes
/// the device layer was given. `spare` supplies the (unused) shared-expert matrices of a layer with no shared expert, and
/// must outlive the result.
fn host_weights<'a>(
    o: &'a Owned,
    s: &MoeShape,
    spare: &'a [u8],
) -> strata_engine::moe::MoeWeights<'a> {
    use strata_engine::linear::Matrix;
    use strata_engine::moe::{ExpertSet, MoeWeights};
    let (e, f) = (s.layer.n_embd, s.layer.ffn);
    assert!(
        o.shared.is_none(),
        "this helper covers the no-shared-expert layer"
    );
    let router_ty = match s.router {
        RouterType::F32 => strata_gguf::GgmlType::F32,
        RouterType::Bf16 => strata_gguf::GgmlType::Bf16,
        other => panic!("this helper covers F32/BF16 routers, not {other:?}"),
    };
    MoeWeights {
        router: Matrix::new(&o.router, router_ty, s.n_expert, e).unwrap(),
        gate: ExpertSet::new(&o.gate, o.kinds.gate.ggml(), f, e, s.n_expert).unwrap(),
        up: ExpertSet::new(&o.up, o.kinds.up.ggml(), f, e, s.n_expert).unwrap(),
        down: ExpertSet::new(&o.down, o.kinds.down.ggml(), e, f, s.n_expert).unwrap(),
        sh_gate: Matrix::new(spare, WeightKind::F32.ggml(), f, e).unwrap(),
        sh_up: Matrix::new(spare, WeightKind::F32.ggml(), f, e).unwrap(),
        sh_down: Matrix::new(spare, WeightKind::F32.ggml(), e, f).unwrap(),
        sh_gate_inp: Vec::new(),
    }
}

// covers S08-R010
/// S08-R010 placement invariance with the host fallback (ADR 0018 slice 3): a layer that holds all but one expert must
/// produce the all-resident layer's output once the host completes the missing expert, including on the tokens that
/// route to it. The tolerance is the layer's own device-vs-CPU bound (the merge moves one expert to the CPU and adds it
/// after the device's residual, so the summation order differs; the arithmetic does not).
#[test]
fn a_partial_residency_with_the_host_merge_matches_the_all_resident_layer() {
    let Some(gpu) =
        gpu_or_skip("a_partial_residency_with_the_host_merge_matches_the_all_resident_layer")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (kind, ffn, seed) in [
        (WeightKind::Q8_0, 64usize, 710u64),
        (WeightKind::Q4K, 256, 711),
    ] {
        let s = shape(ffn, 8);
        let mut rng = Rng::new(seed);
        let owned = Owned::random_kinds(&mut rng, &s, RouterMode::Random, MoeKinds::all(kind));
        let tokens = tokens(&mut rng, s.layer.n_embd);
        let spare = vec![0u8; s.layer.ffn * s.layer.n_embd * 4];
        let host = host_weights(&owned, &s, &spare);

        let mut plain = MoeLayer::new(&ops, s, &owned.view()).expect("all-resident layer");
        // hold out expert 0; the seeded router must pick it on some token, or the test proves nothing
        let residency = residency_of(&all_but(0, s.n_expert), s.n_expert);
        let mut partial = MoeLayer::new_with_residency(&ops, s, &owned.view(), &residency, 0)
            .expect("partial layer");
        assert!(
            partial.resident_experts() < s.n_expert,
            "{kind:?}: not partial"
        );

        let mut worst = 0f64;
        let mut merged_tokens = 0usize;
        for (t, x) in tokens.iter().enumerate() {
            let want = plain.forward(&gpu, x).expect("all-resident forward");
            let got = partial
                .forward_with_host(&gpu, &host.routed(), x)
                .expect("partial forward with the host merge");
            if !partial.skipped_experts(&gpu).expect("skips").is_empty() {
                merged_tokens += 1;
            }
            let err = rel_err(&got, &want);
            worst = worst.max(err);
            assert!(
                err < 1e-3,
                "{kind:?} token {t}: the merged partial layer differs from the all-resident one, rel err {err:.3e}"
            );
        }
        assert!(
            merged_tokens > 0,
            "{kind:?}: no token routed to the held-out expert, so the merge was never exercised"
        );
        println!(
            "{kind:?}: {merged_tokens} of {} tokens merged on the host, worst rel err {worst:.3e}",
            tokens.len()
        );
    }
}

// covers S08-R010
/// The engine-level merge (ADR 0018 slice 4, option 2): a **prefix stack** whose last layer holds a subset of its experts
/// returns the all-resident residual once the host completes the missing ones. One layer (the stack's last), so the merge
/// target is exactly the residual the stack returns.
#[test]
fn a_prefix_stack_merges_its_last_layers_missing_experts() {
    let Some(gpu) = gpu_or_skip("a_prefix_stack_merges_its_last_layers_missing_experts") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let kind = WeightKind::Q8_0;
    let s = shape(64, 8);
    let mut rng = Rng::new(720);
    let owned = Owned::random_kinds(&mut rng, &s, RouterMode::Random, MoeKinds::all(kind));
    let spare = vec![0u8; s.layer.ffn * s.layer.n_embd * 4];
    let host = host_weights(&owned, &s, &spare);
    let vocab = 16usize;
    let table = common::kquant_rows(&mut rng, WeightKind::Q8_0, vocab, s.layer.n_embd, 0.05);
    let embed = strata_gpu::Embedding {
        kind: strata_gpu::EmbedKind::Q8_0,
        table: &table,
        vocab,
        tied: false,
    };
    let tokens: Vec<u32> = (0..12).map(|i| ((i * 5 + 1) % vocab) as u32).collect();

    let all = [StackLayer::Moe {
        shape: s,
        w: owned.view(),
        residency: None,
    }];
    let residency = residency_of(&all_but(0, s.n_expert), s.n_expert);
    let partial = [StackLayer::Moe {
        shape: s,
        w: owned.view(),
        residency: Some(residency.clone()),
    }];
    let mut want =
        Stack::new_prefix_with_embedding(&ops, &all, &embed, false).expect("all-resident stack");
    let mut got =
        Stack::new_prefix_with_embedding(&ops, &partial, &embed, false).expect("partial stack");
    // the same partial stack without the merge: it must differ on the tokens that route to the held-out expert
    let mut bare = Stack::new_prefix_with_embedding(&ops, &partial, &embed, false)
        .expect("partial stack, no host");
    assert!(
        got.memory().weights < want.memory().weights,
        "the partial stack must upload fewer expert bytes ({} vs {})",
        got.memory().weights,
        want.memory().weights
    );

    let (mut merged, mut worst, mut unmerged_differs) = (0usize, 0f64, 0usize);
    for &t in &tokens {
        let w = want
            .forward_prefix(&gpu, t)
            .expect("all-resident prefix")
            .hidden;
        // without the host the partial stack is missing an expert's contribution on the tokens that route to it
        let b = bare
            .forward_prefix(&gpu, t)
            .expect("partial prefix, no host")
            .hidden;
        if rel_err(&b, &w) > 1e-6 {
            unmerged_differs += 1;
        }
        let g = got
            .forward_prefix_with_host(&gpu, t, Some(&host.routed()))
            .expect("partial prefix with the host merge")
            .hidden;
        if rel_err(&g, &w) > 1e-6 {
            merged += 1;
        }
        let err = rel_err(&g, &w);
        worst = worst.max(err);
        assert!(
            err < 1e-3,
            "token {t}: the merged prefix differs from the all-resident one, rel err {err:.3e}"
        );
    }
    assert!(
        unmerged_differs > 0,
        "no token routed to the held-out expert: the merge was never exercised"
    );
    println!(
        "{unmerged_differs} of {} tokens needed the host merge; worst rel err {worst:.3e}",
        tokens.len()
    );
    let _ = merged;
}

// covers S08-R010
/// ADR 0018 option (1): **two** device layers, each with a partial residency, staged through the residual. Each layer is
/// its own residual-input stack; the host merge happens between them, before the next layer reads the value, so the
/// chained result must be the all-resident chain's.
#[test]
fn two_staged_partial_layers_match_the_all_resident_chain() {
    let Some(gpu) = gpu_or_skip("two_staged_partial_layers_match_the_all_resident_chain") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let kind = WeightKind::Q8_0;
    let s = shape(64, 8);
    let mut rng = Rng::new(730);
    let a = Owned::random_kinds(&mut rng, &s, RouterMode::Random, MoeKinds::all(kind));
    let b = Owned::random_kinds(&mut rng, &s, RouterMode::Random, MoeKinds::all(kind));
    let spare = vec![0u8; s.layer.ffn * s.layer.n_embd * 4];
    let host_a = host_weights(&a, &s, &spare);
    let host_b = host_weights(&b, &s, &spare);
    // both layers keep 3 of 8 experts, in a non-model order so the slots differ from the ids
    // one expert each: both layers must merge on nearly every token
    let res_a = residency_of(&[5], s.n_expert);
    let res_b = residency_of(&[2], s.n_expert);

    let mut all0 = Stack::new_host_prefix(
        &ops,
        &[StackLayer::Moe {
            shape: s,
            w: a.view(),
            residency: None,
        }],
        false,
    )
    .expect("all a");
    let mut all1 = Stack::new_host_prefix(
        &ops,
        &[StackLayer::Moe {
            shape: s,
            w: b.view(),
            residency: None,
        }],
        false,
    )
    .expect("all b");
    let mut p0 = Stack::new_host_prefix(
        &ops,
        &[StackLayer::Moe {
            shape: s,
            w: a.view(),
            residency: Some(res_a),
        }],
        false,
    )
    .expect("partial a");
    let mut p1 = Stack::new_host_prefix(
        &ops,
        &[StackLayer::Moe {
            shape: s,
            w: b.view(),
            residency: Some(res_b),
        }],
        false,
    )
    .expect("partial b");
    // the same partial first layer without the merge: it must differ on some token, or the merge went unexercised
    let mut pb0 = Stack::new_host_prefix(
        &ops,
        &[StackLayer::Moe {
            shape: s,
            w: a.view(),
            residency: Some(residency_of(&[5], s.n_expert)),
        }],
        false,
    )
    .expect("partial a, no host");

    let tokens: Vec<Vec<f32>> = (0..8).map(|_| unit_vec(&mut rng, s.layer.n_embd)).collect();
    let (mut worst, mut merged) = (0f64, 0usize);
    for (i, x) in tokens.iter().enumerate() {
        // the all-resident chain
        let h0 = all0.forward_residual(&gpu, x).expect("all layer a");
        let want = all1.forward_residual(&gpu, &h0).expect("all layer b");
        let bare0 = pb0.forward_residual(&gpu, x).expect("partial a, no host");
        if rel_err(&bare0, &h0) > 1e-6 {
            merged += 1;
        }
        // the staged partial chain: merge between the layers, and after the last one
        let g0 = p0
            .forward_residual_with_host(&gpu, x, Some(&host_a.routed()))
            .expect("partial layer a");
        let got = p1
            .forward_residual_with_host(&gpu, &g0.hidden, Some(&host_b.routed()))
            .expect("partial layer b")
            .hidden;
        let err = rel_err(&got, &want);
        worst = worst.max(err);
        assert!(
            err < 1e-3,
            "token {i}: the staged chain differs from the all-resident one, rel err {err:.3e}"
        );
    }
    assert!(merged > 0, "no token needed the first layer's merge");
    println!("staged: {merged} of 8 tokens merged between the layers, worst rel err {worst:.3e}");
}
