//! One MoE transformer layer on the device against the CPU engine (spec S19-R018, S19-R019). Each token is checked
//! stage by stage on the device's own inputs (S19-R010 check 1, extended to routing, experts and the shared expert), the
//! routing decision by the tie-margin rule of S19-R019, and the output end to end with the flip-aware bounds of
//! S19-R010 check 2. The CPU reference is `common/moe_ref.rs`, built from `strata_engine` functions.

mod common;

use common::layer_ref::head_norm;
use common::moe_ref::{MoeCpu, Owned, RouterMode};
use common::{Rng, gpu_or_skip, rel_err, unit_vec};
use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::moe::top_k;
use strata_engine::ops::{dot, rms_norm_weighted, sigmoid};
use strata_engine::quant::{quantize_q8_0, quantize_q8_k};
use strata_engine::rope::rope_text;
use strata_gpu::{
    ActKind, Gpu, LayerShape, MoeKinds, MoeLayer, MoeLayerWeights, MoeShape, Ops, RouterType,
    WeightKind,
};

/// Chained per-stage tolerance (norm-wise), as S19-R010 check 1.
const STAGE_TOL: f64 = 1e-3;
/// End-to-end bound on a token where a quantised activation differs from the CPU chain (S19-R010 check 2).
const END_TO_END_TOL: f64 = 2e-2;
/// End-to-end and KV bound on a token with no quant difference (S19-R010).
const STRICT_TOL: f64 = 1e-3;
/// Tie margin on probabilities (S19-R019): about ten times the device error measured on the test shapes.
const ROUTE_MARGIN: f64 = 1e-5;
/// Tie margin on a token whose FFN input was quantised differently from the CPU (S19-R019).
const ROUTE_MARGIN_Q: f64 = 1e-3;

/// Quants of activation type `act` that differ between two activation vectors (the device's quantiser against the CPU's),
/// counted per block.
fn quant_flips(act: ActKind, cpu_side: &[f32], dev_side: &[f32]) -> usize {
    match act {
        ActKind::Q8_0 => {
            let (a, b) = (quantize_q8_0(cpu_side), quantize_q8_0(dev_side));
            a.iter()
                .zip(&b)
                .map(|(x, y)| x.qs.iter().zip(&y.qs).filter(|(p, q)| p != q).count())
                .sum()
        }
        ActKind::Q8K => {
            let (a, b) = (quantize_q8_k(cpu_side), quantize_q8_k(dev_side));
            a.iter()
                .zip(&b)
                .map(|(x, y)| x.qs.iter().zip(&y.qs).filter(|(p, q)| p != q).count())
                .sum()
        }
    }
}

/// The routing rule of S19-R019 for one token: the CPU probabilities `p`, the device's selection and the margin.
struct RouteCheck {
    /// `k`-th largest minus `(k+1)`-th largest probability.
    gap: f64,
    /// The device's selection is the CPU's exact top-k (as a set).
    exact: bool,
}

fn check_route(p: &[f32], dev_ids: &[usize], k: usize, margin: f64) -> RouteCheck {
    let n = p.len();
    let order = top_k(p, n);
    let gap = if k < n {
        f64::from(p[order[k - 1]]) - f64::from(p[order[k]])
    } else {
        f64::INFINITY
    };
    let mut distinct = dev_ids.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        k,
        "device selected {k} distinct experts: {dev_ids:?}"
    );
    assert!(
        dev_ids.iter().all(|&e| e < n),
        "device expert ids in range: {dev_ids:?}"
    );
    let min_sel = dev_ids
        .iter()
        .map(|&e| f64::from(p[e]))
        .fold(f64::INFINITY, f64::min);
    let max_unsel = (0..n)
        .filter(|e| !dev_ids.contains(e))
        .map(|e| f64::from(p[e]))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_sel >= max_unsel - margin,
        "device selection is not a top-k within the margin {margin:e}: min selected {min_sel:e}, max unselected {max_unsel:e}, ids {dev_ids:?}"
    );
    let mut want = order[..k].to_vec();
    want.sort_unstable();
    RouteCheck {
        gap,
        exact: distinct == want,
    }
}

/// Routing weights of the CPU probabilities at the device's selection, as the engine's `route_traced`.
fn weights_at(p: &[f32], ids: &[usize], norm: bool) -> Vec<f32> {
    let mut w: Vec<f32> = ids.iter().map(|&e| p[e]).collect();
    if norm {
        let sum = w.iter().sum::<f32>().max(6.103_515_6e-5);
        w.iter_mut().for_each(|v| *v /= sum);
    }
    w
}

/// Attention stages of one token on the device's own inputs (S19-R010 check 1), as in `dense_layer.rs`.
fn check_attention(
    gpu: &Gpu,
    dev: &MoeLayer,
    s: &MoeShape,
    w: &MoeLayerWeights,
    pos: usize,
    x: &[f32],
    t: &strata_gpu::MoeLayerTrace,
) -> f64 {
    let l = &s.layer;
    let (e, hd, nh, nkv) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head);
    let kd = nkv * hd;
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
            err < STAGE_TOL,
            "{s:?} token {pos} stage {name}: rel err {err:.2e}"
        );
    };
    let mut h = vec![0f32; e];
    rms_norm_weighted(x, w.attn_norm, l.eps, &mut h);
    check("h1", &t.h1, &h);
    let mut q = vec![0f32; nh * hd];
    let mut kr = vec![0f32; kd];
    let mut vv = vec![0f32; kd];
    strata_engine::linear::Matrix::new(w.q, w.kinds.attn.q.ggml(), nh * hd, e)
        .expect("q")
        .matvec(&t.h1, &mut q);
    strata_engine::linear::Matrix::new(w.k, w.kinds.attn.k.ggml(), kd, e)
        .expect("k")
        .matvec(&t.h1, &mut kr);
    strata_engine::linear::Matrix::new(w.v, w.kinds.attn.v.ggml(), kd, e)
        .expect("v")
        .matvec(&t.h1, &mut vv);
    check("q_raw", &t.q_raw, &q);
    check("v (cache cell)", dv, &vv);
    let qn = head_norm(&t.q_raw, w.q_norm, hd, l.eps);
    check("qn", &t.qn, &qn);
    let kn = head_norm(&t.k_raw, w.k_norm, hd, l.eps);
    check("kn", &t.kn, &kn);
    let mut qr = t.qn.clone();
    rope_text(&mut qr, hd, hd, pos as u32, l.rope_base);
    check("q_rot", &t.q_rot, &qr);
    let mut kr2 = t.kn.clone();
    rope_text(&mut kr2, hd, hd, pos as u32, l.rope_base);
    check("k rotated (cache cell)", dk, &kr2);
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
    strata_engine::linear::Matrix::new(w.o, w.kinds.attn.o.ggml(), e, nh * hd)
        .expect("o")
        .matvec(&t.att, &mut o);
    check("att_o", &t.att_o, &o);
    let x1: Vec<f32> = x.iter().zip(&t.att_o).map(|(a, b)| a + b).collect();
    check("x1", &t.x1, &x1);
    worst
}

/// Runs `tokens` tokens through the device layer and the CPU reference and checks each one. Returns a summary per shape
/// (worst stage error, worst end-to-end error, routing flips, near-tie tokens, smallest gap, tokens with a quant flip,
/// worst end-to-end error among those, KV error).
struct Summary {
    worst_stage: f64,
    worst_e2e: f64,
    flips: usize,
    near_ties: usize,
    min_gap: f64,
    quant_flip_tokens: usize,
    worst_flipped_e2e: f64,
    kv: f64,
}

fn check_shape(
    gpu: &Gpu,
    ops: &Ops,
    s: MoeShape,
    seed: u64,
    tokens: usize,
    mode: RouterMode,
    kinds: MoeKinds,
) -> Summary {
    let mut rng = Rng::new(seed);
    let owned = Owned::random_kinds(&mut rng, &s, mode, kinds);
    let w = owned.view();
    let mut dev = MoeLayer::new(ops, s, &w).expect("device layer");
    let mut cpu = MoeCpu::new(s, w);
    let k = s.n_used;
    let e = s.layer.n_embd;
    let mut sum = Summary {
        worst_stage: 0.0,
        worst_e2e: 0.0,
        flips: 0,
        near_ties: 0,
        min_gap: f64::INFINITY,
        quant_flip_tokens: 0,
        worst_flipped_e2e: 0.0,
        kv: 0.0,
    };
    for pos in 0..tokens {
        let x = unit_vec(&mut rng, e);
        let got = dev.forward(gpu, &x).expect("forward");
        let t = dev.trace(gpu).expect("trace");
        sum.worst_stage = sum
            .worst_stage
            .max(check_attention(gpu, &dev, &s, &w, pos, &x, &t));

        // FFN input (chained on the device's attention output)
        let mut h2 = vec![0f32; e];
        rms_norm_weighted(&t.x1, w.ffn_norm, s.layer.eps, &mut h2);
        let err_h2 = rel_err(&t.h2, &h2);
        assert!(
            err_h2 < STAGE_TOL,
            "{s:?} token {pos} stage h2: rel err {err_h2:.2e}"
        );
        sum.worst_stage = sum.worst_stage.max(err_h2);
        let ffn_flips = quant_flips(ActKind::Q8_0, &h2, &t.h2);
        let margin = if ffn_flips == 0 {
            ROUTE_MARGIN
        } else {
            ROUTE_MARGIN_Q
        };

        // routing: CPU probabilities on the device's FFN input (chained), the tie-margin rule (S19-R019)
        let p = cpu.probs(&t.h2);
        let p_err = rel_err(&t.probs, &p);
        assert!(
            p_err < STAGE_TOL,
            "{s:?} token {pos} router probs: rel err {p_err:.2e}"
        );
        sum.worst_stage = sum.worst_stage.max(p_err);
        let dev_ids: Vec<usize> = t.ids.iter().map(|&v| v as usize).collect();
        let rc = check_route(&p, &dev_ids, k, margin);
        sum.min_gap = sum.min_gap.min(rc.gap);
        if rc.gap < margin {
            sum.near_ties += 1;
        }
        if !rc.exact {
            sum.flips += 1;
            assert!(
                rc.gap < margin,
                "{s:?} token {pos}: routing flip with gap {:.2e} >= margin {margin:e}",
                rc.gap
            );
        }

        // weights at the device's selection, experts and shared expert (chained on the device's h2 and ids)
        let want_w = weights_at(&p, &dev_ids, s.norm);
        let err_w = rel_err(&t.wts, &want_w);
        assert!(
            err_w < STAGE_TOL,
            "{s:?} token {pos} weights: rel err {err_w:.2e}"
        );
        let want_act: Vec<f32> = dev_ids
            .iter()
            .flat_map(|&ex| cpu.expert_act(&t.h2, ex))
            .collect();
        let err_act = rel_err(&t.act, &want_act);
        assert!(
            err_act < STAGE_TOL,
            "{s:?} token {pos} expert act: rel err {err_act:.2e}"
        );
        let want_down: Vec<f32> = dev_ids
            .iter()
            .enumerate()
            .flat_map(|(slot, &ex)| {
                cpu.expert_down(ex, &t.act[slot * s.layer.ffn..(slot + 1) * s.layer.ffn])
            })
            .collect();
        let err_down = rel_err(&t.down, &want_down);
        assert!(
            err_down < STAGE_TOL,
            "{s:?} token {pos} expert down: rel err {err_down:.2e}"
        );
        sum.worst_stage = sum.worst_stage.max(err_w).max(err_act).max(err_down);
        if let Some((gi, ..)) = &owned.shared {
            // the device keeps the raw gate logit (sigmoid applied in the combine); the reference's sigmoid is checked
            // through the output
            let raw = dot(gi, &t.h2);
            let (so, _) = cpu.shared(&t.h2);
            let err_sh = rel_err(&t.sh_out, &so);
            let err_sg = rel_err(&t.sg, &[raw]);
            assert!(
                err_sh < STAGE_TOL && err_sg < STAGE_TOL,
                "{s:?} token {pos} shared: {err_sh:.2e} {err_sg:.2e}"
            );
            sum.worst_stage = sum.worst_stage.max(err_sh).max(err_sg);
        }
        // the output of the combine, chained: CPU sum in the engine's order over the device's down and weights
        let mut acc = vec![0f32; e];
        for slot in 0..k {
            for (i, a) in acc.iter_mut().enumerate() {
                let v = t.down[slot * e + i] * t.wts[slot];
                *a = if slot == 0 { v } else { *a + v };
            }
        }
        if s.shared_ffn != 0 {
            let gate = sigmoid(t.sg[0]);
            for (a, &sv) in acc.iter_mut().zip(&t.sh_out) {
                *a += sv * gate;
            }
        }
        let want_out: Vec<f32> = t.x1.iter().zip(&acc).map(|(a, b)| a + b).collect();
        let err_out = rel_err(&got, &want_out);
        assert!(
            err_out < STAGE_TOL,
            "{s:?} token {pos} output (chained combine): rel err {err_out:.2e}"
        );
        sum.worst_stage = sum.worst_stage.max(err_out);

        // the engine's routed sum equals the forced path on the engine's own selection, bit for bit (checks the
        // forced path that the end-to-end reference uses)
        let (eng_out, eng_ids, eng_w) = cpu.moe_engine(&t.h2);
        let forced_out = cpu.moe_forced(&t.h2, &eng_ids, &eng_w);
        assert_eq!(
            eng_out, forced_out,
            "{s:?} token {pos}: forced sum differs from the engine's"
        );

        // end to end: the CPU chain follows the device's accepted selection (S19-R019); flip-aware bounds (S19-R010)
        let chain = cpu.chain(&x, pos as u32, Some((&dev_ids, &t.wts)));
        let flips = quant_flips(kinds.attn.q.act(), &chain.h, &t.h1)
            + quant_flips(kinds.attn.o.act(), &chain.att, &t.att)
            + quant_flips(kinds.gate.act(), &chain.h2, &t.h2)
            + quant_flips(kinds.down.act(), &chain.act, &t.act);
        let e2e = rel_err(&got, &chain.out);
        sum.worst_e2e = sum.worst_e2e.max(e2e);
        if flips == 0 {
            assert!(
                e2e < STRICT_TOL,
                "{s:?} token {pos}: end to end {e2e:.2e} with no quant difference"
            );
        } else {
            sum.quant_flip_tokens += 1;
            sum.worst_flipped_e2e = sum.worst_flipped_e2e.max(e2e);
            assert!(
                e2e < END_TO_END_TOL,
                "{s:?} token {pos}: end to end {e2e:.2e} with {flips} quant flips"
            );
        }
    }
    let (gk, gv) = dev.kv_host(gpu, tokens).expect("kv");
    let kv = rel_err(&gk, &cpu.cache.k.to_f32()).max(rel_err(&gv, &cpu.cache.v.to_f32()));
    assert!(kv < STRICT_TOL, "{s:?}: kv cache rel err {kv:.2e}");
    sum.kv = kv;
    sum
}

#[allow(clippy::too_many_arguments)]
fn shape(
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    ffn: usize,
    n_expert: usize,
    n_used: usize,
    norm: bool,
    shared_ffn: usize,
    router: RouterType,
    rope: f32,
) -> MoeShape {
    MoeShape {
        layer: LayerShape {
            n_embd,
            n_head,
            n_kv_head: n_kv,
            head_dim: hd,
            ffn,
            max_ctx: 16,
            eps: 1e-6,
            rope_base: rope,
        },
        n_expert,
        n_used,
        norm,
        shared_ffn,
        router,
    }
}

// covers S19-R016
// covers S19-R018
// covers S19-R019
#[test]
fn moe_layer_matches_cpu_over_shapes_and_tokens() {
    let Some(gpu) = gpu_or_skip("moe_layer_matches_cpu_over_shapes_and_tokens") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // E: 8 experts top-2, f32 router, qwen3moe form. F: 64 experts top-8, Q8_0 router. G: 8 experts top-2 with a shared
    // expert, norm = false (qwen2moe form), f32 router with duplicated rows. H: 4 experts top-2, f32 router with an
    // exact tie at the 2nd/3rd boundary.
    let cases = [
        (
            "E",
            shape(256, 4, 4, 64, 128, 8, 2, true, 0, RouterType::F32, 10_000.0),
            300u64,
            RouterMode::Random,
        ),
        (
            "F",
            shape(
                512,
                8,
                2,
                64,
                256,
                64,
                8,
                true,
                0,
                RouterType::Q8_0,
                1_000_000.0,
            ),
            301,
            RouterMode::Random,
        ),
        (
            "G",
            shape(
                256,
                4,
                2,
                64,
                128,
                8,
                2,
                false,
                128,
                RouterType::F32,
                10_000.0,
            ),
            302,
            RouterMode::DupHalf,
        ),
        (
            "H",
            shape(256, 4, 4, 64, 128, 4, 2, true, 0, RouterType::F32, 10_000.0),
            303,
            RouterMode::TieStraddle,
        ),
    ];
    for (name, s, seed, mode) in cases {
        let sum = check_shape(
            &gpu,
            &ops,
            s,
            seed,
            12,
            mode,
            MoeKinds::all(WeightKind::Q8_0),
        );
        eprintln!(
            "shape {name} ({} experts top-{}, norm {}, shared {}, router {:?}): worst stage {:.2e}; end to end worst {:.2e} (quant-flip tokens {} of 12, worst of those {:.2e}); routing flips {}; near-tie tokens {} (margin {:e}); smallest gap {:.2e}; kv {:.2e}",
            s.n_expert,
            s.n_used,
            s.norm,
            s.shared_ffn,
            s.router,
            sum.worst_stage,
            sum.worst_e2e,
            sum.quant_flip_tokens,
            sum.worst_flipped_e2e,
            sum.flips,
            sum.near_ties,
            ROUTE_MARGIN,
            sum.min_gap,
            sum.kv
        );
    }
}

// covers S19-R016
// covers S19-R018
// covers S19-R019
// covers S19-R028
// covers S19-R029
// covers S19-R030
/// Every template kind on the MoE layer: the kind's attention, expert stacks and shared expert, with expert and shared
/// widths of 256 (the down projection quantises its activation per slot, S19-R028). Same checks as the Q8_0 test.
#[test]
fn moe_layer_kinds_match_cpu() {
    let Some(gpu) = gpu_or_skip("moe_layer_kinds_match_cpu") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for kind in WeightKind::ALL
        .into_iter()
        .filter(|k| *k != WeightKind::Q8_0)
    {
        let cases = [
            (
                "E",
                shape(256, 4, 4, 64, 256, 8, 2, true, 0, RouterType::F32, 10_000.0),
                400u64,
                RouterMode::Random,
            ),
            (
                "G",
                shape(
                    256,
                    4,
                    2,
                    64,
                    256,
                    8,
                    2,
                    false,
                    256,
                    RouterType::F32,
                    10_000.0,
                ),
                401,
                RouterMode::DupHalf,
            ),
        ];
        for (name, s, seed, mode) in cases {
            let sum = check_shape(&gpu, &ops, s, seed, 12, mode, MoeKinds::all(kind));
            eprintln!(
                "{kind:?} shape {name} ({} experts top-{}, shared {}): worst stage {:.2e}; end to end worst {:.2e} (quant-flip tokens {} of 12, worst of those {:.2e}); routing flips {}; kv {:.2e}",
                s.n_expert,
                s.n_used,
                s.shared_ffn,
                sum.worst_stage,
                sum.worst_e2e,
                sum.quant_flip_tokens,
                sum.worst_flipped_e2e,
                sum.flips,
                sum.kv
            );
        }
    }
}
