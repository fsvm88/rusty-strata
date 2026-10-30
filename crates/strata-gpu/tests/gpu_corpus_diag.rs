//! Diagnostic for the open finding of S19-R059 / S19-R056 (not part of CI, ignored). It replays the qwen3moe Q8_0
//! configuration of `gpu_corpus.rs` (same fixture, seed, prompts and teacher forcing) on the device with the per-layer
//! taps of `Stack::trace`, and compares every stage with the CPU ops in two ways:
//!
//! - **chained** (identical inputs): each CPU stage op runs on the device's own output of the stage before it. A large
//!   error here is a kernel fault (no cascade is possible).
//! - **own** (S19-R044): each layer runs on the device's own layer input, and the CPU runs its own stage chain inside
//!   the layer, with the device's KV history. Quant flips are counted at each quantised activation of the CPU chain
//!   against the device's vector, router rounding flips at the F16 router input, and the routing is compared with the
//!   CPU's own top-k. The first stage whose error jumps, and the flips before it, localise a cascade.
//!
//! The only assertions are reference checks: the CPU reference reproduces the CPU engine's logits when run on its own,
//! the chained stages agree, and a fresh engine reproduces the reused engine's logits bit for bit. The bounds of the
//! corpus are not touched. Run with:
//! `cargo test -p strata-gpu --test gpu_corpus_diag -- --ignored --nocapture`.
mod common;

use common::check::{quant_flips, weights_at};
use common::fixture::{self, Cfg, Family};
use common::layer_ref::head_norm;
use common::{Rng, gpu_or_skip, rel_err};
use std::collections::BTreeSet;
use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::linear::Matrix;
use strata_engine::model::SeqState;
use strata_engine::moe::{ExpertSet, top_k};
use strata_engine::ops::{rms_norm_weighted, silu, softmax};
use strata_engine::quant::quantize_q8_0;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::rope::rope_text;
use strata_gguf::{GgmlType, GgufSet, f16_to_f32, f32_to_f16};
use strata_gpu::{
    ActKind, EngineOptions, Gpu, LayerShape, LayerSpec, Spec, StackLayerTrace, StackTrace, load_on,
    load_on_traced,
};

const PROMPTS: usize = 6;
const STEPS: usize = 16;
const PROMPT_LEN: usize = 4;
/// The prompt under diagnosis (S19-R059: prompt 5, steps 10 to 15 above the soft bound).
const TARGET: usize = 5;
/// Stage errors above this are reported as a jump (reporting only, not a bound: float-order noise is about 1e-7).
const JUMP: f64 = 1e-4;
/// The chained check bound (S19-R010 check 1), asserted.
const STAGE_TOL: f64 = 1e-3;
/// The soft bound of the corpus (S19-R059), reporting only here.
const SOFT: f64 = 2e-2;

/// The Q8_0 configuration of `gpu_corpus.rs::corpus_qwen3moe_matches_the_cpu_engine` (keep in sync).
fn cfg() -> Cfg {
    Cfg {
        weight: strata_gguf::GgmlType::Q8_0,
        embed: strata_gguf::GgmlType::Q8_0,
        norm: strata_gguf::GgmlType::F16,
        router: strata_gguf::GgmlType::F16,
        ..Cfg::base(Family::Qwen3Moe, 0x4C_0102)
    }
}

/// The same prompt generator as `gpu_corpus.rs`.
fn prompt(seed: u64, p: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed ^ (p as u64 + 1).wrapping_mul(0x1000_0000_01B3));
    let start = (p * 13 + 5) % vocab;
    let mut out = vec![start as u32];
    while out.len() < PROMPT_LEN {
        out.push((rng.next_u64() % vocab as u64) as u32);
    }
    out
}

/// Greedy token (lowest index on ties) and the top-two logits, as `gpu_corpus.rs`.
fn argmax2(x: &[f32]) -> (u32, f32, f32) {
    let (mut best, mut bv, mut second) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            second = bv;
            bv = v;
            best = i;
        } else if v > second {
            second = v;
        }
    }
    (best as u32, bv, second)
}

/// Round to F16 and back: the engine's `ActQuant` for an F16 matrix input (S19-R048).
fn round_f16(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect()
}

/// The CPU reference of one qwen3moe layer, built from the spec's bytes with `strata_engine` ops. The router is the
/// host-dequantised F32 rows of the spec, fed the F16-rounded input.
struct Layer<'a> {
    shape: LayerShape,
    norm: bool,
    k: usize,
    attn_norm: &'a [f32],
    ffn_norm: &'a [f32],
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    q: Matrix<'a>,
    kk: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    router: Matrix<'a>,
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
}

/// One CPU layer's stage values (own chain).
#[derive(Default)]
struct Own {
    h1: Vec<f32>,
    q_raw: Vec<f32>,
    k_rot: Vec<f32>,
    v: Vec<f32>,
    q_rot: Vec<f32>,
    att: Vec<f32>,
    att_o: Vec<f32>,
    x1: Vec<f32>,
    h2: Vec<f32>,
    logits: Vec<f32>,
    probs: Vec<f32>,
    /// The CPU's own top-k of its probabilities (slot order).
    top: Vec<usize>,
    /// The experts used: the forced selection, or `top`.
    ids: Vec<usize>,
    act: Vec<f32>,
    ffn_o: Vec<f32>,
    wts: Vec<f32>,
    out: Vec<f32>,
}

impl<'a> Layer<'a> {
    fn new(l: &'a LayerSpec<'a>, s: &Spec<'a>) -> Self {
        let e = s.layer.n_embd;
        let (nh, nkv, hd, f) = (
            s.layer.n_head,
            s.layer.n_kv_head,
            s.layer.head_dim,
            s.layer.ffn,
        );
        let m = |d: &'a [u8], kind: strata_gpu::WeightKind, rows, cols| {
            Matrix::new(d, kind.ggml(), rows, cols).expect("layout")
        };
        Self {
            shape: s.layer,
            norm: s.norm,
            k: s.n_used,
            attn_norm: &l.attn_norm,
            ffn_norm: &l.ffn_norm,
            q_norm: &l.q_norm,
            k_norm: &l.k_norm,
            q: m(l.q, l.attn_kinds.q, nh * hd, e),
            kk: m(l.k, l.attn_kinds.k, nkv * hd, e),
            v: m(l.v, l.attn_kinds.v, nkv * hd, e),
            o: m(l.o, l.attn_kinds.o, e, nh * hd),
            router: Matrix::new(&l.router, GgmlType::F32, s.n_expert, e).expect("router"),
            gate: ExpertSet::new(l.gate, l.expert_kinds[0].ggml(), f, e, s.n_expert).expect("gate"),
            up: ExpertSet::new(l.up, l.expert_kinds[1].ggml(), f, e, s.n_expert).expect("up"),
            down: ExpertSet::new(l.down, l.expert_kinds[2].ggml(), e, f, s.n_expert).expect("down"),
        }
    }

    fn h1(&self, x: &[f32]) -> Vec<f32> {
        let mut h = vec![0f32; self.shape.n_embd];
        rms_norm_weighted(x, self.attn_norm, self.shape.eps, &mut h);
        h
    }

    fn h2(&self, x1: &[f32]) -> Vec<f32> {
        let mut h = vec![0f32; self.shape.n_embd];
        rms_norm_weighted(x1, self.ffn_norm, self.shape.eps, &mut h);
        h
    }

    /// Per-head norm then NEOX rope at `pos` (the query and the key of qwen3moe).
    fn qk_rot(&self, raw: &[f32], gain: &[f32], pos: usize) -> Vec<f32> {
        let hd = self.shape.head_dim;
        let mut x = head_norm(raw, gain, hd, self.shape.eps);
        rope_text(&mut x, hd, hd, pos as u32, self.shape.rope_base);
        x
    }

    fn attend(&self, cache: &mut KvCache, q_rot: &[f32], k_rot: &[f32], v: &[f32]) -> Vec<f32> {
        let s = &self.shape;
        let shape = AttnShape {
            n_head: s.n_head,
            n_kv_head: s.n_kv_head,
            head_dim: s.head_dim,
        };
        let mut out = vec![0f32; s.n_head * s.head_dim];
        attend_ungated(&shape, cache, q_rot, k_rot, v, None, &mut out);
        out
    }

    fn router_logits(&self, h2: &[f32]) -> Vec<f32> {
        let mut lg = vec![0f32; self.router.rows];
        self.router.matvec(&round_f16(h2), &mut lg);
        lg
    }

    fn expert_act(&self, h2: &[f32], e: usize) -> Vec<f32> {
        let f = self.shape.ffn;
        let (mut g, mut u) = (vec![0f32; f], vec![0f32; f]);
        self.gate.get(e).matvec(h2, &mut g);
        self.up.get(e).matvec(h2, &mut u);
        g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect()
    }

    fn act_all(&self, h2: &[f32], ids: &[usize]) -> Vec<f32> {
        ids.iter().flat_map(|&e| self.expert_act(h2, e)).collect()
    }

    fn ffn_all(&self, act: &[f32], ids: &[usize]) -> Vec<f32> {
        let (e, f) = (self.shape.n_embd, self.shape.ffn);
        let mut out = Vec::with_capacity(ids.len() * e);
        for (slot, &ex) in ids.iter().enumerate() {
            let mut o = vec![0f32; e];
            self.down
                .get(ex)
                .matvec(&act[slot * f..(slot + 1) * f], &mut o);
            out.extend_from_slice(&o);
        }
        out
    }

    /// `x1 + sum_slot wts[slot] * ffn_o[slot]`.
    fn combine(x1: &[f32], ffn_o: &[f32], wts: &[f32]) -> Vec<f32> {
        let e = x1.len();
        (0..e)
            .map(|i| {
                x1[i]
                    + wts
                        .iter()
                        .enumerate()
                        .map(|(s, &w)| w * ffn_o[s * e + i])
                        .sum::<f32>()
            })
            .collect()
    }

    /// One layer on `x` at `pos`, the CPU's own chain. `cache` holds the history and receives this token's K and V.
    /// `forced` is the selection to follow (the device's, S19-R019); `None` uses the CPU's own top-k.
    fn own(&self, x: &[f32], pos: usize, cache: &mut KvCache, forced: Option<&[usize]>) -> Own {
        let h1 = self.h1(x);
        self.own_h1(x, h1, pos, cache, forced, None)
    }

    /// As [`Layer::own`] with the attention input `h1` given. With `inject` set to the device's values of this layer,
    /// each quantised activation (attention input, attention output, FFN input, SwiGLU activation) is replaced by the
    /// device's quants where the CPU's quant differs (`inject_device_quants`); the router input is not replaced (the
    /// device's router reads its unquantised FFN input).
    fn own_h1(
        &self,
        x: &[f32],
        h1: Vec<f32>,
        pos: usize,
        cache: &mut KvCache,
        forced: Option<&[usize]>,
        inject: Option<&StackLayerTrace>,
    ) -> Own {
        let hd = self.shape.head_dim;
        let h1 = match inject {
            Some(d) => injected("h1", &h1, &d.h1),
            None => h1,
        };
        let mut o = Own {
            h1,
            ..Own::default()
        };
        o.q_raw = self.q.matvec_vec(&o.h1, self.shape.n_head * hd);
        let k_raw = self.kk.matvec_vec(&o.h1, self.shape.n_kv_head * hd);
        o.v = self.v.matvec_vec(&o.h1, self.shape.n_kv_head * hd);
        let q_rot = self.qk_rot(&o.q_raw, self.q_norm, pos);
        o.k_rot = self.qk_rot(&k_raw, self.k_norm, pos);
        let att = self.attend(cache, &q_rot, &o.k_rot, &o.v);
        o.q_rot = q_rot;
        o.att = match inject {
            Some(d) => injected("att", &att, &d.att),
            None => att,
        };
        o.att_o = self.o.matvec_vec(&o.att, self.shape.n_embd);
        o.x1 = x.iter().zip(&o.att_o).map(|(a, b)| a + b).collect();
        o.h2 = self.h2(&o.x1);
        o.logits = self.router_logits(&o.h2);
        o.probs = o.logits.clone();
        softmax(&mut o.probs);
        o.top = top_k(&o.probs, self.k);
        o.ids = forced.map_or_else(|| o.top.clone(), <[usize]>::to_vec);
        o.wts = weights_at(&o.probs, &o.ids, self.norm);
        let h2_q = match inject {
            Some(d) => injected("h2", &o.h2, &d.h2),
            None => o.h2.clone(),
        };
        o.act = self.act_all(&h2_q, &o.ids);
        if let Some(d) = inject {
            o.act = injected("act", &o.act, &d.act);
        }
        o.ffn_o = self.ffn_all(&o.act, &o.ids);
        o.out = Self::combine(&o.x1, &o.ffn_o, &o.wts);
        o
    }
}

/// `inject_device_quants`, asserted: after the injection the CPU's quants of the vector equal the device's.
fn injected(name: &str, cpu: &[f32], dev: &[f32]) -> Vec<f32> {
    let out = inject_device_quants(cpu, dev);
    assert_eq!(
        quant_flips(ActKind::Q8_0, &out, dev),
        0,
        "{name}: the injected vector does not carry the device's quants"
    );
    out
}

/// Matrix-vector product into a fresh vector of `rows` values.
trait MatvecVec {
    fn matvec_vec(&self, x: &[f32], rows: usize) -> Vec<f32>;
}

impl MatvecVec for Matrix<'_> {
    fn matvec_vec(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0f32; rows];
        self.matvec(x, &mut out);
        out
    }
}

/// Norm-wise relative error, named.
fn err(name: &'static str, got: &[f32], want: &[f32]) -> (&'static str, f64) {
    (name, rel_err(got, want))
}

/// Chained stages of one layer: each CPU op on the device's own input to it. Returns the stage errors and the routing
/// of the chained probabilities against the device's selection.
struct Chained {
    errs: Vec<(&'static str, f64)>,
    route_flip: bool,
    route_gap: f64,
    route_min_sel_minus_unsel: f64,
}

/// `cell` is the device's K and V cell of this position, `hist` the device's K and V cells before it.
fn chained(
    layer: &Layer,
    dv: &StackLayerTrace,
    x_in: &[f32],
    pos: usize,
    cell: (&[f32], &[f32]),
    hist: (&[f32], &[f32]),
) -> Chained {
    let (cell_k, cell_v) = cell;
    let (hk, hv) = hist;
    let hd = layer.shape.head_dim;
    let mut errs = Vec::new();
    let h1 = layer.h1(x_in);
    errs.push(err("h1", &h1, &dv.h1));
    let q_raw = layer.q.matvec_vec(&dv.h1, layer.shape.n_head * hd);
    errs.push(err("q_raw", &q_raw, &dv.q_raw));
    let k_raw = layer.kk.matvec_vec(&dv.h1, layer.shape.n_kv_head * hd);
    let k_rot = layer.qk_rot(&k_raw, layer.k_norm, pos);
    errs.push(err("kv k cell", &k_rot, cell_k));
    let v = layer.v.matvec_vec(&dv.h1, layer.shape.n_kv_head * hd);
    errs.push(err("kv v cell", &v, cell_v));
    let q_rot = layer.qk_rot(&dv.q_raw, layer.q_norm, pos);
    errs.push(err("q_rot", &q_rot, &dv.q_rot));
    let mut cache = hist_cache(hk, hv, hd);
    let att = layer.attend(&mut cache, &dv.q_rot, cell_k, cell_v);
    errs.push(err("att", &att, &dv.att));
    let att_o = layer.o.matvec_vec(&dv.att, layer.shape.n_embd);
    errs.push(err("att_o", &att_o, &dv.att_o));
    let x1: Vec<f32> = x_in.iter().zip(&dv.att_o).map(|(a, b)| a + b).collect();
    errs.push(err("x1", &x1, &dv.x1));
    let h2 = layer.h2(&dv.x1);
    errs.push(err("h2", &h2, &dv.h2));
    let logits = layer.router_logits(&dv.h2);
    errs.push(err("router logits", &logits, &dv.logits));
    let mut probs = logits.clone();
    softmax(&mut probs);
    errs.push(err("router probs", &probs, &dv.probs));
    let ids: Vec<usize> = dv.ids.iter().map(|&e| e as usize).collect();
    let act = layer.act_all(&dv.h2, &ids);
    errs.push(err("act", &act, &dv.act));
    let ffn_o = layer.ffn_all(&dv.act, &ids);
    errs.push(err("ffn_o", &ffn_o, &dv.ffn_o));
    let wts = weights_at(&probs, &ids, layer.norm);
    errs.push(err("wts", &wts, &dv.wts));
    let out = Layer::combine(&dv.x1, &dv.ffn_o, &dv.wts);
    errs.push(err("out", &out, &dv.x_out));
    let (route_flip, route_gap, route_min_sel_minus_unsel) = route_info(&probs, &ids, layer.k);
    Chained {
        errs,
        route_flip,
        route_gap,
        route_min_sel_minus_unsel,
    }
}

/// Routing of a CPU probability vector against a selection: whether the selected set differs from the CPU's exact
/// top-k, the gap between the k-th and (k+1)-th probability, and the smallest selected minus the largest unselected.
fn route_info(p: &[f32], ids: &[usize], k: usize) -> (bool, f64, f64) {
    let top = top_k(p, k);
    let sel: BTreeSet<usize> = ids.iter().copied().collect();
    let want: BTreeSet<usize> = top.iter().copied().collect();
    let order = top_k(p, p.len());
    let gap = f64::from(p[order[k - 1]]) - f64::from(p[order[k]]);
    let min_sel = ids
        .iter()
        .map(|&e| f64::from(p[e]))
        .fold(f64::INFINITY, f64::min);
    let max_uns = (0..p.len())
        .filter(|e| !sel.contains(e))
        .map(|e| f64::from(p[e]))
        .fold(f64::NEG_INFINITY, f64::max);
    (sel != want, gap, min_sel - max_uns)
}

/// The device's history cells before `pos` as a CPU cache (empty at position 0).
fn hist_cache(hk: &[f32], hv: &[f32], hd: usize) -> KvCache {
    let mut c = KvCache::new(KvFormat::F32);
    if !hk.is_empty() {
        c.k.push(hk, hd);
        c.v.push(hv, hd);
    }
    c
}

/// Per-layer diagnosis of one step.
struct LayerRow {
    chained: Chained,
    own: Vec<(&'static str, f64)>,
    e2e_own: f64,
    flips: [usize; 4],
    round_flips: usize,
    own_route_flip: bool,
    own_route_gap: f64,
}

/// The first quant that differs between the CPU's and the device's vector, with the block's scale and both quants.
fn describe_flip(name: &str, cpu: &[f32], dev: &[f32]) -> Option<String> {
    let (a, b) = (quantize_q8_0(cpu), quantize_q8_0(dev));
    for (blk, (x, y)) in a.iter().zip(&b).enumerate() {
        if let Some(j) = x.qs.iter().zip(&y.qs).position(|(p, q)| p != q) {
            let i = blk * 32 + j;
            let d = f16_to_f32(x.d);
            let dq = f16_to_f32(y.d);
            return Some(format!(
                "{name}[{i}] cpu {:+.9e} dev {:+.9e} (block {blk}: d cpu {d:.9e} dev {dq:.9e}; quant cpu {} dev {})",
                cpu[i], dev[i], x.qs[j], y.qs[j]
            ));
        }
    }
    None
}

/// The CPU attention input with the device's quants at every quant that differs: each differing element is set to the
/// device's dequantised value (its block scale is the same on both sides), so that re-quantising the result gives the
/// device's quants exactly. Checked by the caller with `quant_flips`.
fn inject_device_quants(cpu: &[f32], dev: &[f32]) -> Vec<f32> {
    let (a, b) = (quantize_q8_0(cpu), quantize_q8_0(dev));
    let mut out = cpu.to_vec();
    for (blk, (x, y)) in a.iter().zip(&b).enumerate() {
        for (j, (p, q)) in x.qs.iter().zip(&y.qs).enumerate() {
            if p != q {
                out[blk * 32 + j] = f16_to_f32(y.d) * f32::from(y.qs[j]);
            }
        }
    }
    out
}

/// The CPU chain for the teacher-forced run from the device's embeddings, with its own history, following the device's
/// routing (zero route differences on this run, S19-R019). `inject` replaces every quantised activation by the device's
/// quants (`injected`). Without injection, the events are the first quant mismatches of the free CPU chain against the
/// device (step, layer, activation, count).
fn replay(
    layers: &[Layer],
    head: &Matrix,
    out_norm: &[f32],
    eps: f32,
    traces: &[StackTrace],
    inject: bool,
) -> (Vec<Vec<f32>>, Vec<String>) {
    let mut caches: Vec<KvCache> = (0..layers.len())
        .map(|_| KvCache::new(KvFormat::F32))
        .collect();
    let mut logits = Vec::with_capacity(traces.len());
    let mut events = Vec::new();
    for (step, t) in traces.iter().enumerate() {
        let mut x = t.x_in.clone();
        for (l, layer) in layers.iter().enumerate() {
            let dv = &t.layers[l];
            let ids: Vec<usize> = dv.ids.iter().map(|&e| e as usize).collect();
            let h1 = layer.h1(&x);
            let o = layer.own_h1(
                &x,
                h1,
                step,
                &mut caches[l],
                Some(&ids),
                inject.then_some(dv),
            );
            if !inject {
                for (name, cpu_v, dev_v) in [
                    ("h1", &o.h1, &dv.h1),
                    ("att", &o.att, &dv.att),
                    ("h2", &o.h2, &dv.h2),
                    ("act", &o.act, &dv.act),
                ] {
                    let n = quant_flips(ActKind::Q8_0, cpu_v, dev_v);
                    if n > 0 {
                        let d = describe_flip(name, cpu_v, dev_v).unwrap_or_default();
                        events.push(format!("step {step} layer {l} {name}: {n} quant(s); {d}"));
                    }
                }
            }
            x = o.out;
        }
        logits.push(head_logits(head, out_norm, eps, &x));
    }
    (logits, events)
}

/// The first own stage (in chain order) whose error is above `JUMP`, if any.
fn first_jump(row: &LayerRow) -> Option<(&'static str, f64)> {
    row.own.iter().copied().find(|&(_, e)| e > JUMP)
}

fn worst(list: &[(&'static str, f64)]) -> (&'static str, f64) {
    list.iter()
        .copied()
        .fold(("-", 0f64), |a, b| if b.1 > a.1 { b } else { a })
}

/// The CPU head on a vector: final norm then the head matrix (S19-R041).
fn head_logits(head: &Matrix, out_norm: &[f32], eps: f32, x: &[f32]) -> Vec<f32> {
    let mut h = vec![0f32; x.len()];
    rms_norm_weighted(x, out_norm, eps, &mut h);
    let mut lg = vec![0f32; head.rows];
    head.matvec(&h, &mut lg);
    lg
}

fn print_row(l: usize, r: &LayerRow) {
    let (cn, cv) = worst(&r.chained.errs);
    let (on, ov) = worst(&r.own);
    let jump = first_jump(r).map_or("none".to_string(), |(n, e)| format!("{n}={e:.1e}"));
    println!(
        "    L{l}: chained worst {cn}={cv:.1e} | own worst {on}={ov:.1e}, first jump {jump}, e2e {:.1e} | flips h1 {} att {} h2 {} act {} | router-round flips {} | route own {} gap {:.1e} chained {} gap {:.1e} (min sel-unsel {:.1e})",
        r.e2e_own,
        r.flips[0],
        r.flips[1],
        r.flips[2],
        r.flips[3],
        r.round_flips,
        if r.own_route_flip { "FLIP" } else { "same" },
        r.own_route_gap,
        if r.chained.route_flip { "FLIP" } else { "same" },
        r.chained.route_gap,
        r.chained.route_min_sel_minus_unsel,
    );
}

fn print_detail(l: usize, r: &LayerRow) {
    println!("    layer {l} own stages (CPU chain on device input):");
    for (n, e) in &r.own {
        println!("      {n:<16} {e:.3e}");
    }
    println!("    layer {l} chained stages (CPU op on device input of the stage):");
    for (n, e) in &r.chained.errs {
        println!("      {n:<16} {e:.3e}");
    }
}

/// The numbers of one diagnosed run, asserted by the tests.
struct Report {
    /// The worst chained stage (name, error) over all tokens and layers.
    chained: (&'static str, f64),
    /// The CPU reference run on its own against the CPU engine's logits.
    own_run: f64,
    /// The one-flip replay against the device, worst over the target prompt.
    replay: f64,
    /// A fresh untraced engine reproduces the target prompt's logits bit for bit.
    fresh_bitwise: bool,
}

/// Runs the diagnosis of one configuration: `prompts` (teacher forced over their own tokens, then the CPU's greedy
/// tokens), `steps` per prompt, one traced device stack reset between prompts, the target prompt printed in full.
fn diagnose(
    label: &str,
    gpu: &Gpu,
    c: &Cfg,
    prompts: &[Vec<u32>],
    steps: usize,
    target: usize,
    kv_capacity: usize,
) -> Report {
    let bytes = fixture::write(c);
    let set = GgufSet::from_bytes(bytes.clone()).expect("fixture gguf");
    let spec = Spec::from_set(&set).expect("spec");
    let cpu = Qwen3Moe::load(&set).expect("cpu qwen3moe");
    let layers: Vec<Layer> = spec.layers.iter().map(|l| Layer::new(l, &spec)).collect();
    let e = spec.layer.n_embd;
    let kd = spec.layer.n_kv_head * spec.layer.head_dim;
    let hd = spec.layer.head_dim;
    let head = Matrix::new(spec.head_w, spec.head_kind.ggml(), spec.n_vocab, e).expect("head");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity,
    };
    let loaded = load_on_traced(gpu, &set, opts, true).expect("traced stack");
    let mut stack = loaded.stack;
    let vocab = loaded.vocab;

    // one device, one traced stack, reset between prompts (the corpus's order)
    let mut dev_logits_target: Vec<Vec<f32>> = Vec::new();
    let mut target_tokens: Vec<u32> = Vec::new();
    let mut max_own_run = 0f64;
    let mut worst_chained = ("-", 0f64, 0usize, 0usize);
    let mut total_route_flips = 0usize;
    let mut route_flip_rows: Vec<String> = Vec::new();
    let mut total_flips = [0usize; 4];
    let mut total_round = 0usize;
    let mut logit_rows: Vec<String> = Vec::new();
    let mut first_strict: Option<(usize, usize)> = None;
    let mut detail_steps: Vec<(usize, usize, Vec<LayerRow>)> = Vec::new();
    let mut max_soft_steps = 0usize;
    let mut min_gap = (f64::INFINITY, 0usize, 0usize, 0usize);
    let mut flip_lines: Vec<String> = Vec::new();
    let mut kv_rows: Vec<String> = Vec::new();
    let mut target_traces: Vec<StackTrace> = Vec::new();
    let mut round_lines: Vec<String> = Vec::new();
    let mut soft_steps_per_prompt: Vec<usize> = Vec::with_capacity(PROMPTS);

    for (p, ids) in prompts.iter().enumerate() {
        if p > 0 {
            stack.reset();
        }
        let mut st: SeqState = cpu.new_state();
        let mut own_caches: Vec<KvCache> = (0..layers.len())
            .map(|_| KvCache::new(KvFormat::F32))
            .collect();
        let mut tok = ids[0];
        let mut soft_here = 0usize;
        for step in 0..steps {
            let want = cpu.forward(&mut st, tok).expect("cpu forward");
            let dev_tok = stack.forward_token(gpu, tok).expect("device step").token;
            let t: StackTrace = stack.trace(gpu).expect("trace");
            let got = &t.logits;
            let logit_err = rel_err(got, &want);
            let (cpu_tok, _, _) = argmax2(&want);
            if logit_err > SOFT {
                soft_here += 1;
                max_soft_steps += 1;
            }
            if p == target {
                dev_logits_target.push(got.clone());
                target_tokens.push(tok);
                target_traces.push(t.clone());
            }

            // reference check: the CPU reference run on its own (own history, device embedding) against the CPU engine
            let mut x = t.x_in.clone();
            for (l, layer) in layers.iter().enumerate() {
                let o = layer.own(&x, step, &mut own_caches[l], None);
                x = o.out;
            }
            let run_logits = head_logits(&head, &spec.out_norm, spec.layer.eps, &x);
            max_own_run = max_own_run.max(rel_err(&run_logits, &want));

            // device-side head chain (identical inputs)
            let head_chained = {
                let mut hin = vec![0f32; e];
                rms_norm_weighted(
                    &t.layers.last().expect("layers").x_out,
                    &spec.out_norm,
                    spec.layer.eps,
                    &mut hin,
                );
                let hlog = {
                    let mut lg = vec![0f32; vocab];
                    head.matvec(&t.head_in, &mut lg);
                    lg
                };
                (rel_err(&t.head_in, &hin), rel_err(&hlog, got))
            };
            if head_chained.0.max(head_chained.1) > worst_chained.1 {
                worst_chained = ("head", head_chained.0.max(head_chained.1), p, step);
            }

            // per-layer diagnosis: the device's own input of each layer
            let mut rows: Vec<LayerRow> = Vec::new();
            let mut dev_x = t.x_in.clone();
            for (l, layer) in layers.iter().enumerate() {
                let dv = &t.layers[l];
                let (kc, vc) = stack.kv_host(gpu, l, step + 1).expect("kv");
                let hk = &kc[..step * kd];
                let hv = &vc[..step * kd];
                let cell_k = &kc[step * kd..(step + 1) * kd];
                let cell_v = &vc[step * kd..(step + 1) * kd];
                let dev_ids: Vec<usize> = dv.ids.iter().map(|&x| x as usize).collect();
                let ch = chained(layer, dv, &dev_x, step, (cell_k, cell_v), (hk, hv));
                let (cw_name, cw) = worst(&ch.errs);
                if cw > worst_chained.1 {
                    worst_chained = (cw_name, cw, p, step);
                }
                let mut cache = hist_cache(hk, hv, hd);
                let o = layer.own(&dev_x, step, &mut cache, Some(&dev_ids));
                let own = vec![
                    err("h1", &o.h1, &dv.h1),
                    err("q_raw", &o.q_raw, &dv.q_raw),
                    err("kv k cell", &o.k_rot, cell_k),
                    err("kv v cell", &o.v, cell_v),
                    err("q_rot", &o.q_rot, &dv.q_rot),
                    err("att", &o.att, &dv.att),
                    err("att_o", &o.att_o, &dv.att_o),
                    err("x1", &o.x1, &dv.x1),
                    err("h2", &o.h2, &dv.h2),
                    err("router logits", &o.logits, &dv.logits),
                    err("router probs", &o.probs, &dv.probs),
                    err("act", &o.act, &dv.act),
                    err("ffn_o", &o.ffn_o, &dv.ffn_o),
                    err("out", &o.out, &dv.x_out),
                ];
                let flips = [
                    quant_flips(ActKind::Q8_0, &o.h1, &dv.h1),
                    quant_flips(ActKind::Q8_0, &o.att, &dv.att),
                    quant_flips(ActKind::Q8_0, &o.h2, &dv.h2),
                    quant_flips(ActKind::Q8_0, &o.act, &dv.act),
                ];
                let round_flips = round_f16(&o.h2)
                    .iter()
                    .zip(round_f16(&dv.h2).iter())
                    .filter(|(a, b)| a != b)
                    .count();
                let (own_route_flip, own_route_gap, _) = route_info(&o.probs, &dev_ids, layer.k);
                if own_route_gap < min_gap.0 {
                    min_gap = (own_route_gap, p, step, l);
                }
                if p == target || flips.iter().any(|&f| f > 0) {
                    for (name, cpu_v, dev_v) in [
                        ("h1", &o.h1, &dv.h1),
                        ("att", &o.att, &dv.att),
                        ("h2", &o.h2, &dv.h2),
                        ("act", &o.act, &dv.act),
                    ] {
                        if let Some(d) = describe_flip(name, cpu_v, dev_v) {
                            flip_lines.push(format!("p{p} s{step} L{l}: {d}"));
                        }
                    }
                }
                for (i, f) in flips.iter().enumerate() {
                    total_flips[i] += f;
                }
                total_round += round_flips;
                if round_flips > 0 {
                    round_lines.push(format!(
                        "p{p} s{step} L{l}: {round_flips} router F16 rounding flip(s); route {}; quant flips in this layer {}",
                        if own_route_flip { "FLIP" } else { "same" },
                        flips.iter().sum::<usize>()
                    ));
                }
                if own_route_flip || ch.route_flip {
                    total_route_flips += 1;
                    route_flip_rows.push(format!(
                        "p{p} s{step} L{l}: own {} chained {} gap {own_route_gap:.2e}",
                        if own_route_flip { "FLIP" } else { "same" },
                        if ch.route_flip { "FLIP" } else { "same" },
                    ));
                }
                let e2e_own = rel_err(&o.out, &dv.x_out);
                rows.push(LayerRow {
                    chained: ch,
                    own,
                    e2e_own,
                    flips,
                    round_flips,
                    own_route_flip,
                    own_route_gap,
                });
                dev_x = dv.x_out.clone();
            }

            // KV history: the device's cells against the CPU reference's own cache (which holds its own K and V)
            if p == target {
                let mut cells = Vec::new();
                for (l, oc) in own_caches.iter().enumerate() {
                    let (kc, vc) = stack.kv_host(gpu, l, step + 1).expect("kv");
                    let ck = oc.k.to_f32();
                    let cv = oc.v.to_f32();
                    cells.push(format!(
                        "L{l} k {:.1e} v {:.1e}",
                        rel_err(&kc, &ck),
                        rel_err(&vc, &cv)
                    ));
                }
                kv_rows.push(format!(
                    "  s{step:<2} KV history (all cells 0..={step}): {}",
                    cells.join(" | ")
                ));
            }
            let jumps: Vec<String> = rows
                .iter()
                .enumerate()
                .filter_map(|(l, r)| first_jump(r).map(|(n, e)| format!("L{l} {n}={e:.1e}")))
                .collect();
            let any_flip: usize = rows.iter().map(|r| r.flips.iter().sum::<usize>()).sum();
            if p == target {
                logit_rows.push(format!(
                    "  s{step:<2} tok {tok:>3}  logit rel {logit_err:.2e}{}  argmax dev {dev_tok} cpu {cpu_tok}  own-run {:.1e}  quant flips {any_flip}  first jumps: {}",
                    if logit_err > SOFT { " SOFT" } else { "" },
                    rel_err(&run_logits, &want),
                    if jumps.is_empty() { "none".into() } else { jumps.join(", ") },
                ));
                if logit_err > STAGE_TOL && first_strict.is_none() {
                    first_strict = Some((p, step));
                }
                detail_steps.push((p, step, rows));
            }
            tok = if step + 1 < ids.len() {
                ids[step + 1]
            } else {
                cpu_tok
            };
        }
        soft_steps_per_prompt.push(soft_here);
    }

    println!("== {label}: prompt {target} (seed {:#x}) ==", c.seed);
    println!("Device vs CPU engine logits per step (teacher forced; soft > {SOFT:.0e}):");
    for line in &logit_rows {
        println!("{line}");
    }
    if let Some((p, s)) = first_strict {
        println!("First step with logit rel err above {STAGE_TOL:.0e}: prompt {p} step {s}");
    }
    println!(
        "Soft steps per prompt (> {SOFT:.0e}): {:?} (total {max_soft_steps})",
        soft_steps_per_prompt
    );
    println!(
        "Reference check: CPU reference run on its own vs CPU engine logits, worst {max_own_run:.2e}"
    );
    println!(
        "Chained worst stage (kernel check, identical inputs): {} {:.2e} at prompt {} step {}",
        worst_chained.0, worst_chained.1, worst_chained.2, worst_chained.3
    );
    println!("Router F16 rounding flips, by location (total {total_round}):");
    for line in &round_lines {
        println!("  {line}");
    }
    println!(
        "Smallest CPU routing gap (k-th minus (k+1)-th probability) over all tokens: {:.3e} at prompt {} step {} layer {}",
        min_gap.0, min_gap.1, min_gap.2, min_gap.3
    );
    println!("Quant flips (every flip, all prompts with any flip; target prompt all steps):");
    for line in &flip_lines {
        println!("  {line}");
    }
    println!(
        "KV history of the device against the CPU reference, prompt {target} (rel err, K and V):"
    );
    for line in &kv_rows {
        println!("{line}");
    }
    println!(
        "All prompts: quant flips per activation [h1, att, h2, act] = {total_flips:?}, router-round flips = {total_round}, routing differences (own or chained) = {total_route_flips}"
    );
    for r in &route_flip_rows {
        println!("  route: {r}");
    }

    // the first deviating step of the target prompt: the stage tables
    let focus = detail_steps
        .iter()
        .find(|(p, s, _)| Some((*p, *s)) == first_strict)
        .or_else(|| detail_steps.iter().find(|(_, s, _)| *s == 10));
    if let Some((p, s, rows)) = focus {
        println!("== stage tables at prompt {p} step {s} ==");
        for (l, r) in rows.iter().enumerate() {
            print_row(l, r);
        }
        for (l, r) in rows.iter().enumerate() {
            print_detail(l, r);
        }
    }

    // the free CPU chain against the device (no injection) and the replay with the device's quants injected at every
    // quantised activation (the claim of S19-R059: the device's quant decisions explain the whole deviation)
    let (_, events) = replay(
        &layers,
        &head,
        &spec.out_norm,
        spec.layer.eps,
        &target_traces,
        false,
    );
    println!(
        "Free CPU chain against the device (no injection), prompt {target}: {} quant mismatch event(s); first ones:",
        events.len()
    );
    for ev in events.iter().take(6) {
        println!("  {ev}");
    }
    let (injected_logits, _) = replay(
        &layers,
        &head,
        &spec.out_norm,
        spec.layer.eps,
        &target_traces,
        true,
    );
    println!(
        "Replay with the device's quants injected at every quantised activation, prompt {target}:"
    );
    let mut worst_replay = 0f64;
    for (step, (inj, dev)) in injected_logits.iter().zip(&dev_logits_target).enumerate() {
        let vs_dev = rel_err(inj, dev);
        worst_replay = worst_replay.max(vs_dev);
        println!("  s{step:<2} replay(injected) vs device {vs_dev:.2e}");
    }
    println!("Worst replay(injected) vs device over prompt {target}: {worst_replay:.2e}");

    let mut fresh = load_on(gpu, &set, opts).expect("fresh engine").stack;
    let mut fresh_bitwise = true;
    for (&tok, want) in target_tokens.iter().zip(&dev_logits_target) {
        let _ = fresh.forward_token(gpu, tok).expect("fresh step");
        let got = fresh.logits_host(gpu).expect("fresh logits");
        fresh_bitwise &= got
            .iter()
            .zip(want)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    }
    println!(
        "fresh untraced engine on prompt {target} bit-identical to the reused traced engine: {fresh_bitwise}"
    );
    Report {
        chained: (worst_chained.0, worst_chained.1),
        own_run: max_own_run,
        replay: worst_replay,
        fresh_bitwise,
    }
}

#[test]
#[ignore = "diagnostic for S19-R059 (not CI): run with --ignored --nocapture"]
fn diag_qwen3moe_q8_corpus_prompt5_stages() {
    let test = "diag_qwen3moe_q8_corpus_prompt5_stages";
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    let c = cfg();
    let prompts: Vec<Vec<u32>> = (0..PROMPTS).map(|p| prompt(c.seed, p, c.vocab)).collect();
    let r = diagnose(
        "corpus qwen3moe Q8_0 (gpu_corpus.rs)",
        &gpu,
        &c,
        &prompts,
        STEPS,
        TARGET,
        STEPS,
    );
    assert!(
        r.chained.1 < STAGE_TOL,
        "chained stage {} error {:.3e} over {STAGE_TOL:e}: a kernel fault, not a cascade",
        r.chained.0,
        r.chained.1
    );
    assert!(
        r.own_run < 1e-4,
        "the CPU reference run on its own disagrees with the CPU engine: {:.3e}",
        r.own_run
    );
    assert!(
        r.replay < 1e-5,
        "the one-flip replay does not reproduce the device: worst {:.3e}",
        r.replay
    );
    assert!(
        r.fresh_bitwise,
        "fresh engine differs from the reused traced engine"
    );
}

#[test]
#[ignore = "diagnostic for S19-R056 (not CI): run with --ignored --nocapture"]
fn diag_qwen3moe_q8_gpu_model_stream() {
    let test = "diag_qwen3moe_q8_gpu_model_stream";
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    // the fixture of gpu_model.rs::qwen3moe_q8_untied_stream_matches_the_cpu_engine: start token 1, 24 steps
    let c = Cfg {
        weight: strata_gguf::GgmlType::Q8_0,
        embed: strata_gguf::GgmlType::Q8_0,
        norm: strata_gguf::GgmlType::F16,
        router: strata_gguf::GgmlType::F16,
        ..Cfg::base(Family::Qwen3Moe, 0x3B_0102)
    };
    let r = diagnose(
        "gpu_model qwen3moe Q8_0 (gpu_model.rs)",
        &gpu,
        &c,
        &[vec![1]],
        24,
        0,
        26,
    );
    println!(
        "gpu_model qwen3moe Q8_0: chained worst {} {:.2e}, own-run {:.2e}, one-flip replay worst {:.2e}",
        r.chained.0, r.chained.1, r.own_run, r.replay
    );
    assert!(
        r.chained.1 < STAGE_TOL,
        "chained stage {} error {:.3e} over {STAGE_TOL:e}",
        r.chained.0,
        r.chained.1
    );
    assert!(r.own_run < 1e-4, "own-run: {:.3e}", r.own_run);
    assert!(r.fresh_bitwise);
}
