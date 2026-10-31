//! Diagnostic for the open findings of S19-R056 and S19-R059 (not part of CI, ignored). It replays parity configurations of
//! `gpu_corpus.rs` and `gpu_model.rs` on the device with the per-stage and per-quantiser taps of `Stack::trace`, and
//! compares every stage with the CPU ops in three ways:
//!
//! - **chained** (identical inputs): each CPU stage op runs on the device's own output of the stage before it, and each
//!   device quantisation is compared with the CPU quantiser run on the same device input. A difference here is a kernel
//!   fault (no cascade is possible).
//! - **own** (S19-R044): each layer runs on the device's own layer input, and the CPU runs its own stage chain inside the
//!   layer, with the device's KV history. Quant flips are the CPU quantiser's quants of the CPU's own input against the
//!   device's quants, router rounding flips at the F16 and BF16 router input, and the routing against the CPU's top-k.
//! - **replay**: the CPU chain over the whole token stream with the device's own quants injected at every quantised
//!   activation (`inject`, asserted: the CPU quantiser of the injected values gives the device's quants).
//!
//! The configurations cover qwen3moe (QK-norm, no shared expert) and qwen2moe (QKV biases, no QK-norm, a shared expert
//! with a sigmoid gate, F32, F16 or BF16 router). The bounds of the corpus are not touched. Run with:
//! `cargo test -p strata-gpu --test gpu_corpus_diag -- --ignored --nocapture`.
mod common;

use common::check::weights_at;
use common::engine_fx::{Qwen2Opts, tiny_qwen2moe_opts};
use common::fixture::{self, Cfg, Family};
use common::layer_ref::head_norm;
use common::{Rng, gpu_or_skip, rel_err};
use std::collections::BTreeSet;
use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::linear::Matrix;
use strata_engine::model::SeqState;
use strata_engine::moe::{ExpertSet, top_k};
use strata_engine::ops::{dot, rms_norm_weighted, sigmoid, silu, softmax};
use strata_engine::quant::{ActQuant, quantize_q8_0, quantize_q8_k};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::rope::rope_text;
use strata_gguf::{GgmlType, GgufSet, f16_to_f32};
use strata_gpu::{
    ActKind, ActQuantTrace, EngineOptions, Gpu, LayerShape, LayerSpec, RouterType, Spec,
    StackLayerTrace, StackTrace, WeightKind, load_on, load_on_traced,
};

const PROMPTS: usize = 6;
const STEPS: usize = 16;
const PROMPT_LEN: usize = 4;
/// The prompt under diagnosis for the qwen3moe corpus (S19-R059: prompt 5, steps 10 to 15 above the soft bound).
const TARGET: usize = 5;
/// Stage errors above this are reported as a jump (reporting only, not a bound: float-order noise is about 1e-7).
const JUMP: f64 = 1e-4;
/// The chained check bound (S19-R010 check 1), asserted.
const STAGE_TOL: f64 = 1e-3;
/// The soft bound of the corpus (S19-R059), reporting only here.
const SOFT: f64 = 2e-2;
/// The prompt printed in full for the qwen2moe IQ2_S corpus: prompt 1 holds its soft step (S19-R059, 2.23e-2 at step 14).
const TARGET_QWEN2_CORPUS: usize = 1;
/// The six quantised inputs of a MoE layer, in the order of `StackLayerTrace::quants`.
const SLOTS: [&str; 6] = ["h1", "att", "h2", "act", "h2 sh", "sh act"];

/// The qwen3moe Q8_0 configuration of `gpu_corpus.rs::corpus_qwen3moe_matches_the_cpu_engine` (keep in sync).
fn cfg_qwen3_q8() -> Cfg {
    Cfg {
        weight: GgmlType::Q8_0,
        embed: GgmlType::Q8_0,
        norm: GgmlType::F16,
        router: GgmlType::F16,
        ..Cfg::base(Family::Qwen3Moe, 0x4C_0102)
    }
}

/// The qwen2moe IQ2_S configuration of `gpu_corpus.rs::corpus_qwen2moe_matches_the_cpu_engine` (keep in sync).
fn cfg_qwen2_iq2s_corpus() -> Cfg {
    Cfg {
        weight: GgmlType::Iq2S,
        embed: GgmlType::F16,
        norm: GgmlType::Bf16,
        ..Cfg::base(Family::Qwen2Moe, 0x4C_0202)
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

/// The CPU engine of one family (the diagnostic covers qwen3moe and qwen2moe).
enum AnyCpu<'a> {
    Q3(Qwen3Moe<'a>),
    Q2(Qwen2Moe<'a>),
}

impl<'a> AnyCpu<'a> {
    fn load(set: &'a GgufSet, f: Family) -> Self {
        match f {
            Family::Qwen3Moe => Self::Q3(Qwen3Moe::load(set).expect("cpu qwen3moe")),
            Family::Qwen2Moe => Self::Q2(Qwen2Moe::load(set).expect("cpu qwen2moe")),
            _ => panic!("the diagnostic covers qwen3moe and qwen2moe"),
        }
    }

    fn new_state(&self) -> SeqState {
        match self {
            Self::Q3(m) => m.new_state(),
            Self::Q2(m) => m.new_state(),
        }
    }

    fn forward(&self, st: &mut SeqState, token: u32) -> Vec<f32> {
        match self {
            Self::Q3(m) => m.forward(st, token),
            Self::Q2(m) => m.forward(st, token),
        }
        .expect("cpu forward")
    }
}

/// `add_bias` of qwen2moe: adds `b` to every `b.len()`-long row of `x`.
fn add_bias(x: &mut [f32], b: Option<&[f32]>) {
    if let Some(b) = b {
        for row in x.chunks_mut(b.len()) {
            for (v, &bb) in row.iter_mut().zip(b) {
                *v += bb;
            }
        }
    }
}

/// The CPU quantiser of an activation kind: the quant of every element and the scale of every block (as f32).
fn cpu_quant(kind: ActKind, x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    match kind {
        ActKind::Q8_0 => {
            let b = quantize_q8_0(x);
            (
                b.iter().flat_map(|b| b.qs).collect(),
                b.iter().map(|b| f16_to_f32(b.d)).collect(),
            )
        }
        ActKind::Q8K => {
            let b = quantize_q8_k(x);
            (
                b.iter().flat_map(|b| b.qs).collect(),
                b.iter().map(|b| b.d).collect(),
            )
        }
        ActKind::F32 => (Vec::new(), Vec::new()),
    }
}

/// The device's quantisation of one input against the CPU quantiser run on `cpu_x`.
#[derive(Clone, Copy, Default, Debug)]
struct QuantCmp {
    /// Quants that differ.
    mism: usize,
    /// Largest difference of two differing quants.
    max_diff: i32,
    /// Blocks whose scale differs in any bit.
    scale_mism: usize,
    /// Largest relative scale difference.
    scale_rel: f64,
}

fn quant_cmp(cpu_x: &[f32], dev: &ActQuantTrace) -> QuantCmp {
    let (cq, cd) = cpu_quant(dev.kind, cpu_x);
    assert_eq!(cq.len(), dev.q.len(), "quant count");
    assert_eq!(cd.len(), dev.d.len(), "block count");
    let mut c = QuantCmp::default();
    for (a, b) in cq.iter().zip(&dev.q) {
        if a != b {
            c.mism += 1;
            c.max_diff = c.max_diff.max((i32::from(*a) - i32::from(*b)).abs());
        }
    }
    for (a, b) in cd.iter().zip(&dev.d) {
        if a.to_bits() != b.to_bits() {
            c.scale_mism += 1;
        }
        let den = f64::from(a.abs()).max(1e-30);
        c.scale_rel = c.scale_rel.max((f64::from(*a) - f64::from(*b)).abs() / den);
    }
    c
}

/// The CPU vector with the device's quants injected: every block where the CPU's quants or scale differ from the device's
/// takes the device's dequantised values (`d * q`) for the whole block. The whole block is needed: a CPU value that is kept
/// can exceed `127 * d` of the device's block and move the CPU's block scale. Asserted: the CPU quantiser of the result
/// gives the device's quants exactly.
///
/// A block whose `d * q` values do not requantise to the device's quants (a sign tie of the largest magnitude: the CPU
/// takes the first largest element, and a block can hold both +127 and -127) takes the device's own float values of that
/// block instead: the device quantised those floats, and the chained check shows the CPU quantiser reproduces them.
fn inject(cpu: &[f32], dev: &ActQuantTrace, dev_float: &[f32]) -> Vec<f32> {
    let bs = dev.kind.block();
    let (cq, cd) = cpu_quant(dev.kind, cpu);
    let mut out = cpu.to_vec();
    for (b, (&cs, &ds)) in cd.iter().zip(&dev.d).enumerate() {
        let r = b * bs..(b + 1) * bs;
        let scale_differs = cs.to_bits() != ds.to_bits();
        let quant_differs = r.clone().any(|j| cq[j] != dev.q[j]);
        if scale_differs || quant_differs {
            for (o, &q) in out[r.clone()].iter_mut().zip(&dev.q[r]) {
                *o = ds * f32::from(q);
            }
        }
    }
    let (got, _) = cpu_quant(dev.kind, &out);
    for b in 0..cd.len() {
        let r = b * bs..(b + 1) * bs;
        if got[r.clone()] != dev.q[r.clone()] {
            out[r.clone()].copy_from_slice(&dev_float[r]);
        }
    }
    let (got, _) = cpu_quant(dev.kind, &out);
    assert!(
        got == dev.q,
        "injected {:?} values do not carry the device's quants",
        dev.kind
    );
    out
}

/// The injected vector of one slot (the device's input of that slot is `dev_float`), or the CPU vector when the device
/// quantised the input as f32.
fn inj(dv: &StackLayerTrace, slot: usize, cpu: &[f32]) -> Vec<f32> {
    match &dv.quants[slot] {
        Some(q) => inject(cpu, q, dev_inputs(dv)[slot]),
        None => cpu.to_vec(),
    }
}

/// The first quant of a device quantisation that differs from the CPU quantiser of `cpu_x`, described (or `None`).
///
/// `dev_float` is the device's own float input of the slot (the values it quantised); the dequantised value `d * q` is
/// printed separately, so the float difference and the quant difference are both visible.
fn describe(name: &str, cpu_x: &[f32], dev_float: &[f32], dev: &ActQuantTrace) -> Option<String> {
    let bs = dev.kind.block();
    let (cq, cd) = cpu_quant(dev.kind, cpu_x);
    for b in 0..cd.len() {
        if let Some(j) = (0..bs).find(|&j| cq[b * bs + j] != dev.q[b * bs + j]) {
            let i = b * bs + j;
            return Some(format!(
                "{name}[{i}] cpu float {:+.9e}, device float {:+.9e}, device d*q {:+.9e} (block {b}: d cpu {:.9e} dev {:.9e}; quant cpu {} dev {})",
                cpu_x[i],
                dev_float[i],
                dev.d[b] * f32::from(dev.q[i]),
                cd[b],
                dev.d[b],
                cq[i],
                dev.q[i]
            ));
        }
    }
    None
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

/// The shared expert of one layer (qwen2moe, S19-R017): the gate logit vector and the three CPU matrices.
struct Shared<'a> {
    gate_inp: &'a [f32],
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
    m: usize,
}

/// The CPU reference of one MoE layer, built from the spec's bytes with `strata_engine` ops. The router is the
/// host-dequantised F32 rows of the spec (F16 and BF16 routers) or the raw F32 or Q8_0 rows; the input is rounded as the
/// CPU engine rounds it for the router's type (`ActQuant`, S19-R048).
struct Layer<'a> {
    shape: LayerShape,
    norm: bool,
    k: usize,
    qk_norm: bool,
    router_act: ActQuant,
    attn_norm: &'a [f32],
    ffn_norm: &'a [f32],
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    bq: Option<&'a [f32]>,
    bk: Option<&'a [f32]>,
    bv: Option<&'a [f32]>,
    q: Matrix<'a>,
    kk: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    router: Matrix<'a>,
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    shared: Option<Shared<'a>>,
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
    sh_g: Vec<f32>,
    sh_u: Vec<f32>,
    sh_act: Vec<f32>,
    sh_out: Vec<f32>,
    /// The shared gate logit `dot(gate_inp, h2)` (one value; empty without a shared expert).
    sg: Vec<f32>,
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
        let m = |d: &'a [u8], kind: WeightKind, rows, cols| {
            Matrix::new(d, kind.ggml(), rows, cols).expect("layout")
        };
        let (router_ty, router_act) = match l.router_type {
            RouterType::F32 => (GgmlType::F32, ActQuant::None),
            RouterType::F16 => (GgmlType::F32, ActQuant::F16),
            RouterType::Bf16 => (GgmlType::F32, ActQuant::Bf16),
            RouterType::Q8_0 => (GgmlType::Q8_0, ActQuant::None),
        };
        let bias = |v: &'a [f32]| (!v.is_empty()).then_some(v);
        let shared = l.shared.as_ref().map(|sh| Shared {
            gate_inp: &sh.gate_inp[..],
            gate: m(sh.gate, sh.kinds[0], s.shared_ffn, e),
            up: m(sh.up, sh.kinds[1], s.shared_ffn, e),
            down: m(sh.down, sh.kinds[2], e, s.shared_ffn),
            m: s.shared_ffn,
        });
        Self {
            shape: s.layer,
            norm: s.norm,
            k: s.n_used,
            qk_norm: !l.q_norm.is_empty(),
            router_act,
            attn_norm: &l.attn_norm,
            ffn_norm: &l.ffn_norm,
            q_norm: &l.q_norm,
            k_norm: &l.k_norm,
            bq: bias(&l.bias_q[..]),
            bk: bias(&l.bias_k[..]),
            bv: bias(&l.bias_v[..]),
            q: m(l.q, l.attn_kinds.q, nh * hd, e),
            kk: m(l.k, l.attn_kinds.k, nkv * hd, e),
            v: m(l.v, l.attn_kinds.v, nkv * hd, e),
            o: m(l.o, l.attn_kinds.o, e, nh * hd),
            router: Matrix::new(&l.router, router_ty, s.n_expert, e).expect("router"),
            gate: ExpertSet::new(l.gate, l.expert_kinds[0].ggml(), f, e, s.n_expert).expect("gate"),
            up: ExpertSet::new(l.up, l.expert_kinds[1].ggml(), f, e, s.n_expert).expect("up"),
            down: ExpertSet::new(l.down, l.expert_kinds[2].ggml(), e, f, s.n_expert).expect("down"),
            shared,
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

    /// The query or key of one token: per-head norm when the family has QK-norm (qwen3moe), then NEOX rope at `pos`.
    fn qk_rot(&self, raw: &[f32], gain: &[f32], pos: usize) -> Vec<f32> {
        let hd = self.shape.head_dim;
        let mut x = if self.qk_norm {
            head_norm(raw, gain, hd, self.shape.eps)
        } else {
            raw.to_vec()
        };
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
        self.router.matvec(&self.router_act.apply(h2), &mut lg);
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

    /// `x1 + (sum_slot wts[slot] * ffn_o[slot] + sh * g)`, the device's combine order (`moe_combine.wgsl`): the shared
    /// term is `sh` scaled by `g = sigmoid(logit)` when present.
    fn combine(x1: &[f32], ffn_o: &[f32], wts: &[f32], sh: Option<(&[f32], f32)>) -> Vec<f32> {
        let e = x1.len();
        let mut acc: Vec<f32> = (0..e)
            .map(|i| {
                wts.iter()
                    .enumerate()
                    .map(|(s, &w)| w * ffn_o[s * e + i])
                    .sum::<f32>()
            })
            .collect();
        if let Some((sh_out, g)) = sh {
            for (a, &v) in acc.iter_mut().zip(sh_out) {
                *a += v * g;
            }
        }
        x1.iter().zip(&acc).map(|(&x, &a)| x + a).collect()
    }

    /// One layer on `x` at `pos`, the CPU's own chain. `cache` holds the history and receives this token's K and V.
    /// `forced` is the selection to follow (the device's, S19-R019); `None` uses the CPU's own top-k.
    fn own(&self, x: &[f32], pos: usize, cache: &mut KvCache, forced: Option<&[usize]>) -> Own {
        let h1 = self.h1(x);
        self.own_h1(x, h1, pos, cache, forced, None, false)
    }

    /// As [`Layer::own`] with the attention input `h1` given. With `inject` set to the device's values of this layer,
    /// each quantised activation (the attention input, the attention output, the routed and shared FFN inputs and the two
    /// SwiGLU activations) is replaced by the device's quants (`inject`). The router reads the unquantised FFN input, as
    /// the device's router does.
    #[allow(clippy::too_many_arguments)]
    fn own_h1(
        &self,
        x: &[f32],
        h1: Vec<f32>,
        pos: usize,
        cache: &mut KvCache,
        forced: Option<&[usize]>,
        inject: Option<&StackLayerTrace>,
        router_dev: bool,
    ) -> Own {
        let (nh, nkv, hd, e) = (
            self.shape.n_head,
            self.shape.n_kv_head,
            self.shape.head_dim,
            self.shape.n_embd,
        );
        let h1 = match inject {
            Some(d) => inj(d, 0, &h1),
            None => h1,
        };
        let mut o = Own {
            h1,
            ..Own::default()
        };
        o.q_raw = self.q.matvec_vec(&o.h1, nh * hd);
        add_bias(&mut o.q_raw, self.bq);
        let mut k_raw = self.kk.matvec_vec(&o.h1, nkv * hd);
        add_bias(&mut k_raw, self.bk);
        o.v = self.v.matvec_vec(&o.h1, nkv * hd);
        add_bias(&mut o.v, self.bv);
        let q_rot = self.qk_rot(&o.q_raw, self.q_norm, pos);
        o.k_rot = self.qk_rot(&k_raw, self.k_norm, pos);
        let att = self.attend(cache, &q_rot, &o.k_rot, &o.v);
        o.q_rot = q_rot;
        o.att = match inject {
            Some(d) => inj(d, 1, &att),
            None => att,
        };
        o.att_o = self.o.matvec_vec(&o.att, e);
        o.x1 = x.iter().zip(&o.att_o).map(|(a, b)| a + b).collect();
        o.h2 = self.h2(&o.x1);
        // the router (and the shared gate logit) read the FFN input: this CPU's own, or the device's when `router_dev`
        let rin: &[f32] = match inject {
            Some(d) if router_dev => &d.h2,
            _ => &o.h2,
        };
        o.logits = self.router_logits(rin);
        o.probs = o.logits.clone();
        softmax(&mut o.probs);
        o.top = top_k(&o.probs, self.k);
        o.ids = forced.map_or_else(|| o.top.clone(), <[usize]>::to_vec);
        o.wts = weights_at(&o.probs, &o.ids, self.norm);
        let h2_routed = match inject {
            Some(d) => inj(d, 2, &o.h2),
            None => o.h2.clone(),
        };
        o.act = self.act_all(&h2_routed, &o.ids);
        if let Some(d) = inject {
            o.act = inj(d, 3, &o.act);
        }
        o.ffn_o = self.ffn_all(&o.act, &o.ids);
        if let Some(sh) = &self.shared {
            let h2_sh = match inject {
                Some(d) => inj(d, 4, &o.h2),
                None => o.h2.clone(),
            };
            o.sh_g = sh.gate.matvec_vec(&h2_sh, sh.m);
            o.sh_u = sh.up.matvec_vec(&h2_sh, sh.m);
            o.sh_act = o
                .sh_g
                .iter()
                .zip(&o.sh_u)
                .map(|(&a, &b)| silu(a) * b)
                .collect();
            if let Some(d) = inject {
                o.sh_act = inj(d, 5, &o.sh_act);
            }
            o.sh_out = sh.down.matvec_vec(&o.sh_act, e);
            o.sg = vec![dot(sh.gate_inp, rin)];
        }
        let sh_term = self
            .shared
            .as_ref()
            .map(|_| (o.sh_out.as_slice(), sigmoid(o.sg[0])));
        o.out = Self::combine(&o.x1, &o.ffn_o, &o.wts, sh_term);
        o
    }
}

/// Chained stages of one layer: each CPU op on the device's own input to it. Returns the stage errors and the routing
/// of the chained probabilities against the device's selection.
struct Chained {
    errs: Vec<(&'static str, f64)>,
    route_flip: bool,
    route_gap: f64,
    route_min_sel_minus_unsel: f64,
    /// Absolute difference of the shared gate logit (0 without a shared expert), and the device's logit magnitude.
    sg_abs: f64,
    sg_mag: f64,
}

fn err(name: &'static str, got: &[f32], want: &[f32]) -> (&'static str, f64) {
    (name, rel_err(got, want))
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
    let (hd, nh, nkv, e) = (
        layer.shape.head_dim,
        layer.shape.n_head,
        layer.shape.n_kv_head,
        layer.shape.n_embd,
    );
    let mut errs = Vec::new();
    let h1 = layer.h1(x_in);
    errs.push(err("h1", &h1, &dv.h1));
    let mut q_raw = layer.q.matvec_vec(&dv.h1, nh * hd);
    add_bias(&mut q_raw, layer.bq);
    errs.push(err("q_raw", &q_raw, &dv.q_raw));
    let mut k_raw = layer.kk.matvec_vec(&dv.h1, nkv * hd);
    add_bias(&mut k_raw, layer.bk);
    let k_rot = layer.qk_rot(&k_raw, layer.k_norm, pos);
    errs.push(err("kv k cell", &k_rot, cell_k));
    let mut v = layer.v.matvec_vec(&dv.h1, nkv * hd);
    add_bias(&mut v, layer.bv);
    errs.push(err("kv v cell", &v, cell_v));
    let q_rot = layer.qk_rot(&dv.q_raw, layer.q_norm, pos);
    errs.push(err("q_rot", &q_rot, &dv.q_rot));
    let mut cache = hist_cache(hk, hv, hd);
    let att = layer.attend(&mut cache, &dv.q_rot, cell_k, cell_v);
    errs.push(err("att", &att, &dv.att));
    let att_o = layer.o.matvec_vec(&dv.att, e);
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
    let mut sh_term = None;
    let mut sg_abs = 0f64;
    if let Some(sh) = &layer.shared {
        let sh_g = sh.gate.matvec_vec(&dv.h2, sh.m);
        errs.push(err("sh_g", &sh_g, &dv.sh_g));
        let sh_u = sh.up.matvec_vec(&dv.h2, sh.m);
        errs.push(err("sh_u", &sh_u, &dv.sh_u));
        let sh_act: Vec<f32> = dv
            .sh_g
            .iter()
            .zip(&dv.sh_u)
            .map(|(&a, &b)| silu(a) * b)
            .collect();
        errs.push(err("sh_act", &sh_act, &dv.sh_act));
        let sh_out = sh.down.matvec_vec(&dv.sh_act, e);
        errs.push(err("sh_out", &sh_out, &dv.sh_out));
        let sg = [dot(sh.gate_inp, &dv.h2)];
        errs.push(err("sg logit", &sg, &dv.sg));
        sg_abs = (f64::from(sg[0]) - f64::from(dv.sg[0])).abs();
        sh_term = Some((&dv.sh_out[..], sigmoid(dv.sg[0])));
    }
    let out = Layer::combine(&dv.x1, &dv.ffn_o, &dv.wts, sh_term);
    errs.push(err("out", &out, &dv.x_out));
    let (route_flip, route_gap, route_min_sel_minus_unsel) = route_info(&probs, &ids, layer.k);
    Chained {
        errs,
        route_flip,
        route_gap,
        route_min_sel_minus_unsel,
        sg_abs,
        sg_mag: dv.sg.first().map_or(0.0, |v| f64::from(v.abs())),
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

/// The stage values of the CPU's own chain against the device's, in chain order. The shared-expert stages are included
/// when the layer has a shared expert.
fn own_stages(
    o: &Own,
    dv: &StackLayerTrace,
    cell_k: &[f32],
    cell_v: &[f32],
) -> Vec<(&'static str, f64)> {
    let mut v = vec![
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
    ];
    if !dv.sh_g.is_empty() {
        v.push(err("sh_g", &o.sh_g, &dv.sh_g));
        v.push(err("sh_u", &o.sh_u, &dv.sh_u));
        v.push(err("sh_act", &o.sh_act, &dv.sh_act));
        v.push(err("sh_out", &o.sh_out, &dv.sh_out));
        v.push(err("sg logit", &o.sg, &dv.sg));
    }
    v.push(err("out", &o.out, &dv.x_out));
    v
}

/// Per-layer diagnosis of one step.
struct LayerRow {
    chained: Chained,
    own: Vec<(&'static str, f64)>,
    e2e_own: f64,
    /// Own-chain quantiser comparison per slot (`None` for an f32 input).
    own_q: [Option<QuantCmp>; 6],
    /// Chained quantiser comparison per slot (identical inputs).
    chained_q: [Option<QuantCmp>; 6],
    round_flips: usize,
    own_route_flip: bool,
    own_route_gap: f64,
}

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

/// The CPU quantiser's inputs of the six slots of the own chain, and of the chained run (the device's own inputs).
fn own_inputs(o: &Own) -> [&[f32]; 6] {
    [&o.h1, &o.att, &o.h2, &o.act, &o.h2, &o.sh_act]
}

fn dev_inputs(dv: &StackLayerTrace) -> [&[f32]; 6] {
    [&dv.h1, &dv.att, &dv.h2, &dv.act, &dv.h2, &dv.sh_act]
}

fn print_row(l: usize, r: &LayerRow) {
    let (cn, cv) = worst(&r.chained.errs);
    let (on, ov) = worst(&r.own);
    let jump = first_jump(r).map_or("none".to_string(), |(n, e)| format!("{n}={e:.1e}"));
    let own_q: Vec<String> = r
        .own_q
        .iter()
        .zip(SLOTS)
        .filter_map(|(q, n)| q.map(|q| format!("{n} {}", q.mism)))
        .collect();
    let chained_q: usize = r.chained_q.iter().flatten().map(|q| q.mism).sum();
    println!(
        "    L{l}: chained worst {cn}={cv:.1e} | own worst {on}={ov:.1e}, first jump {jump}, e2e {:.1e} | own quant flips [{}] | chained quant mismatches {chained_q} | router-round flips {} | route own {} gap {:.1e} chained {} gap {:.1e} (min sel-unsel {:.1e})",
        r.e2e_own,
        own_q.join(", "),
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
    println!(
        "    layer {l} quantisers (slot: own flips / max |diff| / scale mismatches; chained: same, identical input):"
    );
    for (s, name) in SLOTS.iter().enumerate() {
        let fmt = |q: Option<QuantCmp>| {
            q.map_or("f32".to_string(), |q| {
                format!("{}/{}/{}", q.mism, q.max_diff, q.scale_mism)
            })
        };
        println!(
            "      {name:<8} own {:<14} chained {}",
            fmt(r.own_q[s]),
            fmt(r.chained_q[s])
        );
    }
}

/// The numbers of one diagnosed run, asserted by the tests.
struct Report {
    /// The worst chained stage (name, error) over all tokens and layers.
    chained: (&'static str, f64),
    /// The worst chained quantiser difference (largest |quant diff| over all inputs and steps).
    chained_quant_max_diff: i32,
    /// The largest relative scale difference of a chained quantiser.
    chained_scale_rel: f64,
    /// The CPU reference run on its own against the CPU engine's logits.
    own_run: f64,
    /// The replay with the device's quants injected (primary), worst over the target prompt.
    replay: f64,
    /// The same replay, worst over all prompts.
    replay_all: f64,
    /// The replay with the device's quants and its FFN input for the router, worst over the target prompt (secondary).
    replay_qr: f64,
    /// A fresh untraced engine reproduces the target prompt's logits bit for bit.
    fresh_bitwise: bool,
}

/// Runs the diagnosis of one configuration on one device stack: `prompts` (teacher forced over their own tokens, then the
/// CPU's greedy tokens), `steps` per prompt, the stack reset between prompts, the target prompt printed in full.
#[allow(clippy::too_many_arguments)]
fn diagnose(
    label: &str,
    gpu: &Gpu,
    bytes: &[u8],
    family: Family,
    seed: u64,
    prompts: &[Vec<u32>],
    steps: usize,
    target: usize,
    kv_capacity: usize,
) -> Report {
    let set = GgufSet::from_bytes(bytes.to_vec()).expect("fixture gguf");
    let spec = Spec::from_set(&set).expect("spec");
    let cpu = AnyCpu::load(&set, family);
    let layers: Vec<Layer> = spec.layers.iter().map(|l| Layer::new(l, &spec)).collect();
    if let Some(l0) = spec.layers.first() {
        println!(
            "{label}: router {:?}, attention kinds {:?}, expert kinds gate/up/down {:?}, shared kinds {:?}, shared width {}",
            l0.router_type,
            l0.attn_kinds,
            l0.expert_kinds,
            l0.shared.as_ref().map(|s| s.kinds),
            spec.shared_ffn
        );
    }
    let e = spec.layer.n_embd;
    let kd = spec.layer.n_kv_head * spec.layer.head_dim;
    let hd = spec.layer.head_dim;
    assert!(
        !spec.head_w.is_empty(),
        "the diagnostic needs an untied head"
    );
    let head = Matrix::new(spec.head_w, spec.head_kind.ggml(), spec.n_vocab, e).expect("head");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity,
    };
    let loaded = load_on_traced(gpu, &set, opts, true).expect("traced stack");
    let mut stack = loaded.stack;
    let vocab = loaded.vocab;

    let mut dev_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); prompts.len()];
    let mut traces: Vec<Vec<StackTrace>> = vec![Vec::new(); prompts.len()];
    let mut fed: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    let mut max_own_run = 0f64;
    let mut worst_chained = ("-", 0f64, 0usize, 0usize);
    let mut chained_quant_max = 0i32;
    let mut chained_scale_rel = 0f64;
    let mut chained_quant_mism = [0usize; 6];
    let mut chained_by_stage: Vec<(&'static str, f64)> = Vec::new();
    let mut sg_abs_max = 0f64;
    let mut sg_mag_max = 0f64;
    let mut own_flip_totals = [0usize; 6];
    let mut own_scale_totals = [0usize; 6];
    let mut total_route_flips = 0usize;
    let mut route_flip_rows: Vec<String> = Vec::new();
    let mut total_round = 0usize;
    let mut logit_rows: Vec<String> = Vec::new();
    let mut first_strict: Option<(usize, usize)> = None;
    let mut detail_steps: Vec<(usize, usize, Vec<LayerRow>)> = Vec::new();
    let mut soft_list: Vec<(usize, usize, f64)> = Vec::new();
    let mut min_gap = (f64::INFINITY, 0usize, 0usize, 0usize);
    let mut flip_lines: Vec<String> = Vec::new();
    let mut kv_rows: Vec<String> = Vec::new();
    let mut round_lines: Vec<String> = Vec::new();
    let mut soft_steps_per_prompt: Vec<usize> = Vec::with_capacity(prompts.len());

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
            let want = cpu.forward(&mut st, tok);
            let dev_tok = stack.forward_token(gpu, tok).expect("device step").token;
            let t: StackTrace = stack.trace(gpu).expect("trace");
            let got = &t.logits;
            let logit_err = rel_err(got, &want);
            let (cpu_tok, _, _) = argmax2(&want);
            if logit_err > SOFT {
                soft_here += 1;
                soft_list.push((p, step, logit_err));
            }
            dev_logits[p].push(got.clone());
            fed[p].push(tok);
            traces[p].push(t.clone());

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
                sg_abs_max = sg_abs_max.max(ch.sg_abs);
                sg_mag_max = sg_mag_max.max(ch.sg_mag);
                for (n, e) in &ch.errs {
                    match chained_by_stage.iter_mut().find(|(m, _)| m == n) {
                        Some((_, v)) => *v = v.max(*e),
                        None => chained_by_stage.push((n, *e)),
                    }
                }
                let (cw_name, cw) = worst(&ch.errs);
                if cw > worst_chained.1 {
                    worst_chained = (cw_name, cw, p, step);
                }
                // chained quantisers: the CPU quantiser on the device's own input of each slot
                let mut chained_q = [None; 6];
                for (s, (input, q)) in dev_inputs(dv).into_iter().zip(&dv.quants).enumerate() {
                    if let Some(q) = q {
                        let c = quant_cmp(input, q);
                        chained_quant_max = chained_quant_max.max(c.max_diff);
                        chained_scale_rel = chained_scale_rel.max(c.scale_rel);
                        chained_quant_mism[s] += c.mism;
                        chained_q[s] = Some(c);
                    }
                }
                let mut cache = hist_cache(hk, hv, hd);
                let o = layer.own(&dev_x, step, &mut cache, Some(&dev_ids));
                let own = own_stages(&o, dv, cell_k, cell_v);
                let mut own_q = [None; 6];
                for (s, (input, q)) in own_inputs(&o).into_iter().zip(&dv.quants).enumerate() {
                    if let Some(q) = q {
                        let c = quant_cmp(input, q);
                        own_flip_totals[s] += c.mism;
                        own_scale_totals[s] += c.scale_mism;
                        own_q[s] = Some(c);
                        if (p == target || c.mism > 0)
                            && let Some(d) = describe(SLOTS[s], input, dev_inputs(dv)[s], q)
                        {
                            flip_lines.push(format!("p{p} s{step} L{l}: {d}"));
                        }
                    }
                }
                let round_flips = if layer.router_act == ActQuant::None {
                    0
                } else {
                    layer
                        .router_act
                        .apply(&o.h2)
                        .iter()
                        .zip(layer.router_act.apply(&dv.h2))
                        .filter(|(a, b)| **a != *b)
                        .count()
                };
                let (own_route_flip, own_route_gap, _) = route_info(&o.probs, &dev_ids, layer.k);
                if own_route_gap < min_gap.0 {
                    min_gap = (own_route_gap, p, step, l);
                }
                total_round += round_flips;
                if round_flips > 0 {
                    round_lines.push(format!(
                        "p{p} s{step} L{l}: {round_flips} router {:?} rounding flip(s); route {}",
                        layer.router_act,
                        if own_route_flip { "FLIP" } else { "same" },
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
                    own_q,
                    chained_q,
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
            if p == target {
                logit_rows.push(format!(
                    "  s{step:<2} tok {tok:>3}  logit rel {logit_err:.2e}{}  argmax dev {dev_tok} cpu {cpu_tok}  own-run {:.1e}  logit[0..2] dev {:+.6e} {:+.6e} cpu {:+.6e} {:+.6e}  first jumps: {}",
                    if logit_err > SOFT { " SOFT" } else { "" },
                    rel_err(&run_logits, &want),
                    got[0], got[1], want[0], want[1],
                    if jumps.is_empty() { "none".into() } else { jumps.join(", ") },
                ));
                if logit_err > STAGE_TOL && first_strict.is_none() {
                    first_strict = Some((p, step));
                }
            }
            detail_steps.push((p, step, rows));
            tok = if step + 1 < ids.len() {
                ids[step + 1]
            } else {
                cpu_tok
            };
        }
        soft_steps_per_prompt.push(soft_here);
    }

    println!("== {label}: target prompt {target} (seed {seed:#x}) ==");
    println!(
        "Device vs CPU engine logits per step, target prompt (teacher forced; soft > {SOFT:.0e}):"
    );
    for line in &logit_rows {
        println!("{line}");
    }
    if let Some((p, s)) = first_strict {
        println!("First step with logit rel err above {STAGE_TOL:.0e}: prompt {p} step {s}");
    }
    println!(
        "Soft steps (> {SOFT:.0e}) over all prompts, prompt/step/rel err: {:?}",
        soft_list
            .iter()
            .map(|(p, s, r)| format!("p{p} s{s} {r:.2e}"))
            .collect::<Vec<_>>()
    );
    println!(
        "Soft steps per prompt: {soft_steps_per_prompt:?} (total {})",
        soft_list.len()
    );
    println!(
        "Reference check: CPU reference run on its own vs CPU engine logits, worst {max_own_run:.2e}"
    );
    println!(
        "Chained worst stage (kernel check, identical inputs): {} {:.2e} at prompt {} step {}",
        worst_chained.0, worst_chained.1, worst_chained.2, worst_chained.3
    );
    println!(
        "Chained worst per stage (relative, norm-wise): {}",
        chained_by_stage
            .iter()
            .map(|(n, v)| format!("{n} {v:.1e}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "Shared gate logit on identical inputs: largest absolute difference {sg_abs_max:.2e} (largest device logit magnitude {sg_mag_max:.2e})"
    );
    println!(
        "Chained quantisers (device quant vs CPU quantiser on the same input, all steps): mismatches per slot {:?}, largest |diff| {chained_quant_max}, largest scale rel diff {chained_scale_rel:.2e}",
        SLOTS
            .iter()
            .zip(chained_quant_mism)
            .map(|(n, m)| format!("{n} {m}"))
            .collect::<Vec<_>>()
    );
    println!(
        "Own-chain quant flips per slot (all prompts, all steps): {:?}; scale mismatches {:?}",
        SLOTS
            .iter()
            .zip(own_flip_totals)
            .map(|(n, m)| format!("{n} {m}"))
            .collect::<Vec<_>>(),
        own_scale_totals
    );
    println!("Router F16/BF16 rounding flips, by location (total {total_round}):");
    for line in &round_lines {
        println!("  {line}");
    }
    println!(
        "Smallest CPU routing gap (k-th minus (k+1)-th probability) over all tokens: {:.3e} at prompt {} step {} layer {}",
        min_gap.0, min_gap.1, min_gap.2, min_gap.3
    );
    println!("Own-chain quant flips (target prompt all steps; every flip of other prompts):");
    for line in &flip_lines {
        println!("  {line}");
    }
    println!(
        "KV history of the device against the CPU reference, prompt {target} (rel err, K and V):"
    );
    for line in &kv_rows {
        println!("{line}");
    }
    println!("routing differences (own or chained) = {total_route_flips}");
    for r in &route_flip_rows {
        println!("  route: {r}");
    }

    // the first soft step (any prompt), else the first strict step of the target, else step 10 of the target: stage tables
    let focus = soft_list
        .first()
        .map(|&(p, s, _)| (p, s))
        .or(first_strict)
        .unwrap_or((target, 10));
    if let Some((p, s, rows)) = detail_steps.iter().find(|(p, s, _)| (*p, *s) == focus) {
        println!("== stage tables at prompt {p} step {s} ==");
        for (l, r) in rows.iter().enumerate() {
            print_row(l, r);
        }
        for (l, r) in rows.iter().enumerate() {
            print_detail(l, r);
        }
    }

    // the replays (S19-R059): the device's quants injected at every quantised activation (`Quants`), and the same with
    // the router and the shared gate also reading the device's FFN input (`QuantsRouter`); the free CPU chain (`Free`)
    // gives the quant mismatch events of the same stream
    let mut worst_q = vec![0f64; prompts.len()];
    let mut worst_qr = vec![0f64; prompts.len()];
    let mut events_target: Vec<String> = Vec::new();
    for p in 0..prompts.len() {
        let (q_logits, q_events) = replay(
            &layers,
            &head,
            &spec.out_norm,
            spec.layer.eps,
            &traces[p],
            Mode::Quants,
        );
        let (qr_logits, qr_events) = replay(
            &layers,
            &head,
            &spec.out_norm,
            spec.layer.eps,
            &traces[p],
            Mode::QuantsRouter,
        );
        let (_, free_events) = replay(
            &layers,
            &head,
            &spec.out_norm,
            spec.layer.eps,
            &traces[p],
            Mode::Free,
        );
        let mut first_above = None;
        for (step, (lg, dev)) in q_logits.iter().zip(&dev_logits[p]).enumerate() {
            let vs_dev = rel_err(lg, dev);
            if vs_dev > 1e-5 && first_above.is_none() {
                first_above = Some(step);
            }
            worst_q[p] = worst_q[p].max(vs_dev);
        }
        for (lg, dev) in qr_logits.iter().zip(&dev_logits[p]) {
            worst_qr[p] = worst_qr[p].max(rel_err(lg, dev));
        }
        if p == target {
            for (step, (lg, dev)) in qr_logits.iter().zip(&dev_logits[p]).enumerate() {
                println!(
                    "  s{step:<2} replay(quants+router) vs device {:.2e}",
                    rel_err(lg, dev)
                );
            }
            events_target = free_events.clone();
        }
        println!(
            "Prompt {p}: quants-only replay first step above 1e-5: {first_above:?}; router rounding events (quants only): {}, (quants+router): {}; free CPU chain quant mismatch events: {}",
            q_events.len(),
            qr_events.len(),
            free_events.len()
        );
        for ev in q_events.iter().take(3) {
            println!("  quants-only: {ev}");
        }
    }
    let (quant_events, router_events): (Vec<&String>, Vec<&String>) =
        events_target.iter().partition(|e| e.contains("quant"));
    println!(
        "Free chain, prompt {target}: {} quant mismatch event(s) (first 4 shown), {} router rounding event(s) (first 3 shown)",
        quant_events.len(),
        router_events.len()
    );
    for ev in quant_events.iter().take(4) {
        println!("  free chain, prompt {target}: {ev}");
    }
    for ev in router_events.iter().take(3) {
        println!("  free chain, prompt {target}: {ev}");
    }
    println!(
        "Quants-only replay worst vs device per prompt: {:?}",
        worst_q
            .iter()
            .map(|v| format!("{v:.2e}"))
            .collect::<Vec<_>>()
    );
    println!(
        "Quants+router replay worst vs device per prompt: {:?}",
        worst_qr
            .iter()
            .map(|v| format!("{v:.2e}"))
            .collect::<Vec<_>>()
    );
    let worst_replay_target = worst_q[target];
    let replay_all = worst_q.iter().copied().fold(0f64, f64::max);
    let replay_qr_target = worst_qr[target];
    println!(
        "Worst replay (quants only, primary) vs device over prompt {target}: {worst_replay_target:.2e}; over all prompts: {replay_all:.2e}. Quants+router (secondary): prompt {target} {replay_qr_target:.2e}, all prompts {:.2e}",
        worst_qr.iter().copied().fold(0f64, f64::max)
    );

    let mut fresh = load_on(gpu, &set, opts).expect("fresh engine").stack;
    let mut fresh_bitwise = true;
    for (&tok, want) in fed[target].iter().zip(&dev_logits[target]) {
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
        chained_quant_max_diff: chained_quant_max,
        chained_scale_rel,
        own_run: max_own_run,
        replay: worst_replay_target,
        replay_all,
        replay_qr: replay_qr_target,
        fresh_bitwise,
    }
}

/// The replay modes of [`replay`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// No injection: the free CPU chain, its quant mismatches against the device are the events.
    Free,
    /// Every quantised activation replaced by the device's quants (`inject`).
    Quants,
    /// As `Quants`, and the router and shared gate read the device's FFN input (the device's own f32 `h2`).
    QuantsRouter,
}

/// The CPU chain for the teacher-forced run from the device's embeddings, with its own history, following the device's
/// routing (S19-R019). Returns the logits of every step and the events (`Mode::Free` only: the quant mismatches of the
/// free CPU chain against the device, and in every mode the router input rounding flips).
fn replay(
    layers: &[Layer],
    head: &Matrix,
    out_norm: &[f32],
    eps: f32,
    traces: &[StackTrace],
    mode: Mode,
) -> (Vec<Vec<f32>>, Vec<String>) {
    let inject = mode != Mode::Free;
    let router_dev = mode == Mode::QuantsRouter;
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
                router_dev,
            );
            if layer.router_act != ActQuant::None {
                let n = layer
                    .router_act
                    .apply(&o.h2)
                    .iter()
                    .zip(layer.router_act.apply(&dv.h2))
                    .filter(|(a, b)| **a != *b)
                    .count();
                if n > 0 {
                    events.push(format!(
                        "step {step} layer {l} router {:?} input rounding: {n} flip(s) ({mode:?})",
                        layer.router_act
                    ));
                }
            }
            if mode == Mode::Free {
                for (s, (input, q)) in own_inputs(&o).into_iter().zip(&dv.quants).enumerate() {
                    if let Some(q) = q {
                        let n = quant_cmp(input, q).mism;
                        if n > 0 {
                            let d =
                                describe(SLOTS[s], input, dev_inputs(dv)[s], q).unwrap_or_default();
                            events.push(format!(
                                "step {step} layer {l} {}: {n} quant(s); {d}",
                                SLOTS[s]
                            ));
                        }
                    }
                }
            }
            x = o.out;
        }
        logits.push(head_logits(head, out_norm, eps, &x));
    }
    (logits, events)
}

#[test]
#[ignore = "diagnostic for S19-R059 (not CI): run with --ignored --nocapture"]
fn diag_qwen3moe_q8_corpus_prompt5_stages() {
    let test = "diag_qwen3moe_q8_corpus_prompt5_stages";
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    let c = cfg_qwen3_q8();
    let bytes = fixture::write(&c);
    let prompts: Vec<Vec<u32>> = (0..PROMPTS).map(|p| prompt(c.seed, p, c.vocab)).collect();
    let r = diagnose(
        "corpus qwen3moe Q8_0 (gpu_corpus.rs)",
        &gpu,
        &bytes,
        Family::Qwen3Moe,
        c.seed,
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
        r.chained_quant_max_diff <= 1 && r.chained_scale_rel < 1e-5,
        "device quantiser differs from the CPU's on identical inputs by more than one LSB (max {}) or scale rel {:.2e}",
        r.chained_quant_max_diff,
        r.chained_scale_rel
    );
    assert!(
        r.own_run < 1e-4,
        "the CPU reference run on its own disagrees with the CPU engine: {:.3e}",
        r.own_run
    );
    assert!(
        r.replay < 1e-5,
        "the injected replay does not reproduce the device: worst {:.3e}",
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
        weight: GgmlType::Q8_0,
        embed: GgmlType::Q8_0,
        norm: GgmlType::F16,
        router: GgmlType::F16,
        ..Cfg::base(Family::Qwen3Moe, 0x3B_0102)
    };
    let bytes = fixture::write(&c);
    let r = diagnose(
        "gpu_model qwen3moe Q8_0 (gpu_model.rs)",
        &gpu,
        &bytes,
        Family::Qwen3Moe,
        c.seed,
        &[vec![1]],
        24,
        0,
        26,
    );
    println!(
        "gpu_model qwen3moe Q8_0: chained worst {} {:.2e}, own-run {:.2e}, injected replay worst {:.2e}",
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

#[test]
#[ignore = "diagnostic for S19-R059 (not CI): run with --ignored --nocapture"]
fn diag_qwen2moe_iq2s_corpus_stages() {
    let test = "diag_qwen2moe_iq2s_corpus_stages";
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    let c = cfg_qwen2_iq2s_corpus();
    let bytes = fixture::write(&c);
    let prompts: Vec<Vec<u32>> = (0..PROMPTS).map(|p| prompt(c.seed, p, c.vocab)).collect();
    let r = diagnose(
        "corpus qwen2moe IQ2_S (gpu_corpus.rs)",
        &gpu,
        &bytes,
        Family::Qwen2Moe,
        c.seed,
        &prompts,
        STEPS,
        TARGET_QWEN2_CORPUS,
        STEPS,
    );
    println!(
        "corpus qwen2moe IQ2_S: chained worst {} {:.2e}, chained quant max diff {}, scale rel {:.2e}, own-run {:.2e}, replay (quants) target {:.2e} / all {:.2e}, replay (quants+router) target {:.2e}",
        r.chained.0,
        r.chained.1,
        r.chained_quant_max_diff,
        r.chained_scale_rel,
        r.own_run,
        r.replay,
        r.replay_all,
        r.replay_qr
    );
    assert!(
        r.chained.1 < STAGE_TOL,
        "chained stage {} error {:.3e} over {STAGE_TOL:e}: a kernel fault, not a cascade",
        r.chained.0,
        r.chained.1
    );
    assert!(
        r.chained_quant_max_diff <= 1 && r.chained_scale_rel < 1e-5,
        "device quantiser differs from the CPU's on identical inputs by more than one LSB (max {}) or scale rel {:.2e}",
        r.chained_quant_max_diff,
        r.chained_scale_rel
    );
    assert!(r.own_run < 1e-4, "own-run: {:.3e}", r.own_run);
    assert!(
        r.replay < 1e-5,
        "the quants-only replay does not reproduce the device: worst {:.3e}",
        r.replay
    );
    assert!(r.fresh_bitwise);
}

#[test]
#[ignore = "diagnostic for S19-R056 (not CI): run with --ignored --nocapture"]
fn diag_qwen2moe_iq2s_gpu_model_stream() {
    let test = "diag_qwen2moe_iq2s_gpu_model_stream";
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    // the fixture of gpu_model.rs::qwen2moe_iq2s_stream_matches_the_cpu_engine: start token 1, 24 steps
    let c = Cfg {
        weight: GgmlType::Iq2S,
        embed: GgmlType::F16,
        norm: GgmlType::Bf16,
        ..Cfg::base(Family::Qwen2Moe, 0x3B_0103)
    };
    let bytes = fixture::write(&c);
    let r = diagnose(
        "gpu_model qwen2moe IQ2_S (gpu_model.rs)",
        &gpu,
        &bytes,
        Family::Qwen2Moe,
        c.seed,
        &[vec![1]],
        24,
        0,
        26,
    );
    println!(
        "gpu_model qwen2moe IQ2_S: chained worst {} {:.2e}, chained quant max diff {}, own-run {:.2e}, replay {:.2e}",
        r.chained.0, r.chained.1, r.chained_quant_max_diff, r.own_run, r.replay
    );
    assert!(
        r.chained.1 < STAGE_TOL,
        "chained stage {} error {:.3e} over {STAGE_TOL:e}: a kernel fault, not a cascade",
        r.chained.0,
        r.chained.1
    );
    assert!(r.own_run < 1e-4, "own-run: {:.3e}", r.own_run);
    assert!(
        r.replay < 1e-5,
        "the quants-only replay does not reproduce the device: worst {:.3e}",
        r.replay
    );
    assert!(r.fresh_bitwise);
}

#[test]
#[ignore = "diagnostic for S19-R056 (not CI): run with --ignored --nocapture"]
fn diag_qwen2moe_q8_engine_fixture_stream() {
    let test = "diag_qwen2moe_q8_engine_fixture_stream";
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    // the fixture of gpu_model.rs::engine_fixture_qwen2moe_q8_matches_the_cpu_engine: start token 1, 24 steps
    let opts = Qwen2Opts {
        quantised: true,
        ..Default::default()
    };
    let bytes = tiny_qwen2moe_opts(9, &opts);
    let r = diagnose(
        "engine fixture qwen2moe Q8_0 (gpu_model.rs)",
        &gpu,
        &bytes,
        Family::Qwen2Moe,
        9,
        &[vec![1]],
        24,
        0,
        26,
    );
    println!(
        "engine fixture qwen2moe Q8_0: chained worst {} {:.2e}, chained quant max diff {}, own-run {:.2e}, replay {:.2e}",
        r.chained.0, r.chained.1, r.chained_quant_max_diff, r.own_run, r.replay
    );
    assert!(
        r.chained.1 < STAGE_TOL,
        "chained stage {} error {:.3e} over {STAGE_TOL:e}: a kernel fault, not a cascade",
        r.chained.0,
        r.chained.1
    );
    assert!(r.own_run < 1e-4, "own-run: {:.3e}", r.own_run);
    assert!(
        r.replay < 1e-5,
        "the quants-only replay does not reproduce the device: worst {:.3e}",
        r.replay
    );
    assert!(r.fresh_bitwise);
}
