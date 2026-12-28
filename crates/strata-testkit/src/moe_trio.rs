//! Shared harness of the three CPU MoE oracle tests (`mixtral`, `qwen2moe`, `qwen3moe`).
//!
//! Each arch test file declares its engine adapter ([`Arch`]) and its reference switches ([`Graph`], through
//! [`Reference`]), then calls the checks here. The [`Engine`] forwarding impls are in this crate (the orphan rule: the
//! trait and the engine's model aliases are now foreign to the test binary). The f64 reference ([`Ref`]) is written from the
//! formulas of the arch specs, not from the engine's code: it shares only the GGUF reader and the dequantiser with the
//! engine. Its own RMS norm, matrix products, RoPE, grouped causal attention with its own K/V history, router, experts,
//! optional shared expert and output head. The test functions, their spec ids, their attributes and the fixture builders
//! stay in the arch files.
//!
//! The oracle files share [`Fixture`], [`oracle_logits`] and [`oracle_meta`] from here; the engine-side checks the
//! arch test files share are in `moe_engine`.

use std::ops::Range;
use std::path::PathBuf;

use strata_engine::attention::KvFormat;
pub use strata_engine::model::{ModelError, SeqState};
use strata_gguf::{GgmlType, GgufSet, Value, dequantize_row};

use super::N_VOCAB;

/// Tolerance of the f64 comparison, relative to `1 + |reference|`.
pub const TOL: f64 = 1e-4;
/// Prompt of the reference tests.
pub const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 2];
/// Bound on the quantised drift, as a fraction of each position's largest logit (see [`quantised`]).
pub const QUANT_BOUND: f64 = 0.1;

/// Fixed hyperparameters of the reference fixtures (the same in all three arch files).
const N_LAYER: usize = 3;
const HD: usize = 16;
const NH: usize = 4;
const NKV: usize = 2;
const NFF: usize = 32;
const NSH: usize = 64;
const NE: usize = 8;
const K_USED: usize = 2;
const EPS: f64 = 1e-6;
const BASE: f64 = 10_000.0;

/// How one arch's graph differs from the others. Each arch file declares its own value.
#[derive(Clone, Copy)]
pub struct Graph {
    /// Prefix of the temporary GGUF file names.
    pub tmp: &'static str,
    /// NEOX RoPE (pairs `i` and `i + hd/2`); NORM RoPE (adjacent pairs) otherwise.
    pub neox: bool,
    /// The QKV biases.
    pub bias: Bias,
    /// Per-head RMS norm of the query and key after the projections and before RoPE.
    pub qk_norm: bool,
    /// The output head is the token table when the file has no `output.weight` (the reference's tied fallback). When
    /// false, the file must carry `output.weight`.
    pub tied_output: bool,
    /// The selected router probabilities are divided by their sum (otherwise used as they are).
    pub renorm: bool,
    /// A sigmoid-gated shared expert is added after the routed experts.
    pub shared_expert: bool,
}

/// The QKV bias handling of an arch.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Bias {
    /// No bias is added.
    Absent,
    /// Added; a missing tensor counts as zeros.
    Optional,
    /// Added; the tensor must exist.
    Required,
}

/// The engine side of one arch: its model type, which borrows the file, and how it is loaded.
pub trait Arch {
    /// The arch's loaded model.
    type Model<'a>: Engine;
    /// The label used in the arch's test diagnostics.
    const LABEL: &'static str;
    /// Loads the model from `set`.
    fn load<'a>(set: &'a GgufSet) -> Result<Self::Model<'a>, ModelError>;
}

/// The reference side of one arch: the switches of its graph.
pub trait Reference {
    /// The arch's graph switches.
    const GRAPH: Graph;
}

/// What the harness reads from a loaded engine model. `impl_engine!` implements it for each arch's alias (see the
/// forwarding impls below).
pub trait Engine {
    /// Layers.
    fn n_layer(&self) -> usize;
    /// A fresh sequence state with the default K/V format.
    fn new_state(&self) -> SeqState;
    /// A fresh sequence state with F32 K/V.
    fn new_state_f32(&self) -> SeqState;
    /// A fresh sequence state with the given K/V format.
    fn new_state_with(&self, kv: KvFormat) -> SeqState;
    /// A whole chunk as one batch, returning the logits of its last position.
    fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError>;
    /// One token through the model, returning its logits.
    fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError>;
    /// A whole prompt as one batch, returning every position's logits.
    fn forward_batch_all(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError>;
    /// The embedding row of `token`.
    fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError>;
    /// The layers `layers` applied to `hidden` at position `pos`.
    fn forward_layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError>;
    /// The output head applied to `hidden`.
    fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError>;
}

/// Implements [`Engine`] for one arch's model alias (`$model`, e.g. `Mixtral`) by forwarding to the engine's own methods.
macro_rules! impl_engine {
    ($model:ident) => {
        impl $crate::moe_trio::Engine for $model<'_> {
            fn n_layer(&self) -> usize {
                self.hp.n_layer
            }
            fn new_state(&self) -> $crate::moe_trio::SeqState {
                self.new_state()
            }
            fn new_state_f32(&self) -> $crate::moe_trio::SeqState {
                self.new_state_with(strata_engine::attention::KvFormat::F32)
            }
            fn new_state_with(
                &self,
                kv: strata_engine::attention::KvFormat,
            ) -> $crate::moe_trio::SeqState {
                self.new_state_with(kv)
            }
            fn forward_batch(
                &self,
                st: &mut $crate::moe_trio::SeqState,
                tokens: &[u32],
            ) -> Result<Vec<f32>, $crate::moe_trio::ModelError> {
                self.forward_batch(st, tokens)
            }
            fn forward(
                &self,
                st: &mut $crate::moe_trio::SeqState,
                token: u32,
            ) -> Result<Vec<f32>, $crate::moe_trio::ModelError> {
                self.forward(st, token)
            }
            fn forward_batch_all(
                &self,
                st: &mut $crate::moe_trio::SeqState,
                tokens: &[u32],
            ) -> Result<Vec<f32>, $crate::moe_trio::ModelError> {
                self.forward_batch_all(st, tokens)
            }
            fn embed(&self, token: u32) -> Result<Vec<f32>, $crate::moe_trio::ModelError> {
                self.embed(token)
            }
            fn forward_layers(
                &self,
                st: &mut $crate::moe_trio::SeqState,
                hidden: Vec<f32>,
                layers: std::ops::Range<usize>,
                pos: u32,
            ) -> Result<Vec<f32>, $crate::moe_trio::ModelError> {
                self.forward_layers(st, hidden, layers, pos)
            }
            fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, $crate::moe_trio::ModelError> {
                self.head(hidden)
            }
        }
    };
}

use strata_engine::deepseek2::Deepseek2;
use strata_engine::gptoss::GptOss;
use strata_engine::mixtral::Mixtral;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;

// The trait lives in this crate, so the impls must too (the orphan rule): one per arch alias the tests drive.
// These forward to the inherent methods, retaining each model's own chunked run_batch path.
impl_engine!(Deepseek2);
impl_engine!(GptOss);
impl_engine!(Mixtral);
impl_engine!(Qwen2Moe);
impl_engine!(Qwen3Moe);

/// A tensor as f64 values, row-major with the innermost GGUF dim as the row length, and its dims.
pub fn tensor(set: &GgufSet, name: &str) -> (Vec<f64>, Vec<u64>) {
    let info = set
        .tensor_info(name)
        .unwrap_or_else(|| panic!("tensor {name} missing"));
    let n: usize = info.dims.iter().product::<u64>() as usize;
    let mut out = vec![0f32; n];
    dequantize_row(info.ty, set.tensor_data(name).unwrap(), &mut out).unwrap();
    (out.into_iter().map(f64::from).collect(), info.dims.clone())
}

/// The Q8_0 activation rule of ggml's `vec_dot_type` for Q8_0 weights (S17d-R008; the same rule as
/// `strata_engine::quant::quantize_q8_0`): each 32-block gets `d = amax/127`, `id = 1/d` and quants `round(x * id)`
/// (half away from zero), the value is `f16(d) * q`. The products are then f64. The rounding decisions are made in f32 as
/// the engine makes them; the rule itself is checked against llama.cpp by the Q8_0 oracle fixtures.
pub fn q8_0_activation(x: &[f64]) -> Vec<f64> {
    x.chunks(32)
        .flat_map(|blk| {
            let amax = blk.iter().fold(0f32, |m, &v| m.max((v as f32).abs()));
            if amax == 0.0 {
                return vec![0f64; blk.len()];
            }
            let d = amax / 127.0;
            let id = 1.0 / d;
            let d16 = f64::from(strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(d)));
            blk.iter()
                .map(|&v| d16 * f64::from(((v as f32) * id).round()))
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// `y[r] = sum_j w[r*cols + j] x[j]` for a row-major `rows x cols` matrix.
pub fn mv(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    (0..rows)
        .map(|r| (0..cols).map(|j| w[r * cols + j] * x[j]).sum())
        .collect()
}

/// `x / sqrt(mean(x^2) + eps) * gain`.
pub fn rms(x: &[f64], gain: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(gain).map(|(v, g)| v * s * g).collect()
}

pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// NORM rotation of each `hd`-long head of `x` at position `pos`: the adjacent pair `(2i, 2i + 1)` with angle
/// `pos * base^(-2i/hd)`, computed directly.
pub fn rope_norm(x: &mut [f64], hd: usize, pos: usize, base: f64) {
    for head in x.chunks_exact_mut(hd) {
        for i in 0..hd / 2 {
            let theta = pos as f64 * base.powf(-2.0 * i as f64 / hd as f64);
            let (c, s) = (theta.cos(), theta.sin());
            let (a, b) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = a * c - b * s;
            head[2 * i + 1] = a * s + b * c;
        }
    }
}

/// NEOX rotation of each `hd`-long head of `x` at position `pos` (pair `i` with `i + hd/2`, angle
/// `pos * base^(-2i/hd)` computed directly).
pub fn rope_neox(x: &mut [f64], hd: usize, pos: usize, base: f64) {
    let half = hd / 2;
    for head in x.chunks_exact_mut(hd) {
        for i in 0..half {
            let theta = pos as f64 * base.powf(-2.0 * i as f64 / hd as f64);
            let (c, s) = (theta.cos(), theta.sin());
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * c - b * s;
            head[i + half] = a * s + b * c;
        }
    }
}

/// One layer's weights in f64. The vectors a graph does not use are empty.
struct RefLayer {
    attn_norm: Vec<f64>,
    wq: Vec<f64>,
    bq: Vec<f64>,
    wk: Vec<f64>,
    bk: Vec<f64>,
    wv: Vec<f64>,
    bv: Vec<f64>,
    wo: Vec<f64>,
    ffn_norm: Vec<f64>,
    router: Vec<f64>,
    gate: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
    qn: Vec<f64>,
    kn: Vec<f64>,
    sh_inp: Vec<f64>,
    sh_gate: Vec<f64>,
    sh_up: Vec<f64>,
    sh_down: Vec<f64>,
}

/// The weights of a reference, in f64, read under one arch's [`Graph`].
pub struct Ref {
    graph: Graph,
    /// The weights are Q8_0, so the Q8_0 activation rule applies to the large products (see `q8_0_activation`).
    q8_act: bool,
    e: usize,
    tok: Vec<f64>,
    out_norm: Vec<f64>,
    out: Vec<f64>,
    vocab: usize,
    layers: Vec<RefLayer>,
}

impl Ref {
    /// Reads every tensor of the file that `graph` uses. The hyperparameters are the fixture's (see the constants).
    pub fn load(set: &GgufSet, graph: Graph) -> Self {
        let (tok, td) = tensor(set, "token_embd.weight");
        let (vocab, e) = (td[1] as usize, td[0] as usize);
        let out = if graph.tied_output && set.tensor_info("output.weight").is_none() {
            tok.clone()
        } else {
            tensor(set, "output.weight").0
        };
        let layers = (0..N_LAYER)
            .map(|il| {
                let t = |s: &str| tensor(set, &format!("blk.{il}.{s}")).0;
                let bias = |s: &str, len: usize| match graph.bias {
                    Bias::Absent => Vec::new(),
                    Bias::Required => t(s),
                    Bias::Optional => {
                        let name = format!("blk.{il}.{s}");
                        if set.tensor_info(&name).is_some() {
                            tensor(set, &name).0
                        } else {
                            vec![0f64; len]
                        }
                    }
                };
                let when = |s: &str, on: bool| if on { t(s) } else { Vec::new() };
                RefLayer {
                    attn_norm: t("attn_norm.weight"),
                    wq: t("attn_q.weight"),
                    bq: bias("attn_q.bias", NH * HD),
                    wk: t("attn_k.weight"),
                    bk: bias("attn_k.bias", NKV * HD),
                    wv: t("attn_v.weight"),
                    bv: bias("attn_v.bias", NKV * HD),
                    wo: t("attn_output.weight"),
                    ffn_norm: t("ffn_norm.weight"),
                    router: t("ffn_gate_inp.weight"),
                    gate: t("ffn_gate_exps.weight"),
                    up: t("ffn_up_exps.weight"),
                    down: t("ffn_down_exps.weight"),
                    qn: when("attn_q_norm.weight", graph.qk_norm),
                    kn: when("attn_k_norm.weight", graph.qk_norm),
                    sh_inp: when("ffn_gate_inp_shexp.weight", graph.shared_expert),
                    sh_gate: when("ffn_gate_shexp.weight", graph.shared_expert),
                    sh_up: when("ffn_up_shexp.weight", graph.shared_expert),
                    sh_down: when("ffn_down_shexp.weight", graph.shared_expert),
                }
            })
            .collect();
        Self {
            graph,
            q8_act: set
                .tensor_info("blk.0.attn_q.weight")
                .is_some_and(|i| i.ty == GgmlType::Q8_0),
            e,
            tok,
            out_norm: tensor(set, "output_norm.weight").0,
            out,
            vocab,
            layers,
        }
    }

    /// Logits after every token of `toks`, computed with a growing K/V history.
    pub fn logits(&self, toks: &[u32]) -> Vec<Vec<f64>> {
        let flags = self.graph;
        let act = |v: &[f64]| {
            if self.q8_act {
                q8_0_activation(v)
            } else {
                v.to_vec()
            }
        };
        let rope: fn(&mut [f64], usize, usize, f64) =
            if flags.neox { rope_neox } else { rope_norm };
        let e = self.e;
        let group = NH / NKV;
        let mut kh: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.layers.len()];
        let mut vh: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.layers.len()];
        let mut out = Vec::new();
        for (pos, &t) in toks.iter().enumerate() {
            let mut x = self.tok[t as usize * e..(t as usize + 1) * e].to_vec();
            for (il, l) in self.layers.iter().enumerate() {
                // attention: norm, projections (with their biases where the graph has them), optional QK-norm, RoPE
                let h = rms(&x, &l.attn_norm, EPS);
                let mut q = mv(&l.wq, NH * HD, e, &act(&h));
                if flags.bias != Bias::Absent {
                    for (a, b) in q.iter_mut().zip(&l.bq) {
                        *a += b;
                    }
                }
                let mut k = mv(&l.wk, NKV * HD, e, &act(&h));
                if flags.bias != Bias::Absent {
                    for (a, b) in k.iter_mut().zip(&l.bk) {
                        *a += b;
                    }
                }
                let mut v = mv(&l.wv, NKV * HD, e, &act(&h));
                if flags.bias != Bias::Absent {
                    for (a, b) in v.iter_mut().zip(&l.bv) {
                        *a += b;
                    }
                }
                if flags.qk_norm {
                    for head in q.as_chunks_mut::<HD>().0 {
                        let normed = rms(head, &l.qn, EPS);
                        head.copy_from_slice(&normed);
                    }
                    for head in k.as_chunks_mut::<HD>().0 {
                        let normed = rms(head, &l.kn, EPS);
                        head.copy_from_slice(&normed);
                    }
                }
                rope(&mut q, HD, pos, BASE);
                rope(&mut k, HD, pos, BASE);
                kh[il].push(k);
                vh[il].push(v);
                // grouped causal attention over positions 0..=pos
                let mut att = vec![0f64; NH * HD];
                for qh in 0..NH {
                    let kvh = qh / group;
                    let qv = &q[qh * HD..(qh + 1) * HD];
                    let scores: Vec<f64> = kh[il]
                        .iter()
                        .map(|kp| {
                            let kv = &kp[kvh * HD..(kvh + 1) * HD];
                            qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f64>() / (HD as f64).sqrt()
                        })
                        .collect();
                    let p = softmax(&scores);
                    for (s, vp) in vh[il].iter().enumerate() {
                        for d in 0..HD {
                            att[qh * HD + d] += p[s] * vp[kvh * HD + d];
                        }
                    }
                }
                let a = mv(&l.wo, e, NH * HD, &act(&att));
                let y: Vec<f64> = a.iter().zip(&x).map(|(p, q)| p + q).collect();
                // MoE: softmax over all experts, top-k by probability, the selected probabilities optionally renormalised
                let g = rms(&y, &l.ffn_norm, EPS);
                let probs = softmax(&mv(&l.router, NE, e, &g));
                let mut order: Vec<usize> = (0..NE).collect();
                order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
                let sel = &order[..K_USED];
                let total: f64 = sel.iter().map(|&ex| probs[ex]).sum();
                let mut m = vec![0f64; e];
                for &ex in sel {
                    let w = if flags.renorm {
                        probs[ex] / total
                    } else {
                        probs[ex]
                    };
                    let gw = &l.gate[ex * NFF * e..(ex + 1) * NFF * e];
                    let uw = &l.up[ex * NFF * e..(ex + 1) * NFF * e];
                    let dw = &l.down[ex * e * NFF..(ex + 1) * e * NFF];
                    let gv = mv(gw, NFF, e, &act(&g));
                    let uv = mv(uw, NFF, e, &act(&g));
                    let s: Vec<f64> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
                    let d = mv(dw, e, NFF, &act(&s));
                    for (mi, di) in m.iter_mut().zip(&d) {
                        *mi += w * di;
                    }
                }
                if flags.shared_expert {
                    // the shared expert, scaled by sigmoid(gate_inp . g), added after the routed experts
                    let gate: f64 = l.sh_inp.iter().zip(&g).map(|(a, b)| a * b).sum();
                    let gate = sigmoid(gate);
                    let gv = mv(&l.sh_gate, NSH, e, &act(&g));
                    let uv = mv(&l.sh_up, NSH, e, &act(&g));
                    let s: Vec<f64> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
                    let sd = mv(&l.sh_down, e, NSH, &act(&s));
                    for (mi, di) in m.iter_mut().zip(&sd) {
                        *mi += gate * di;
                    }
                }
                x = m.iter().zip(&y).map(|(p, q)| p + q).collect();
            }
            let z = rms(&x, &self.out_norm, EPS);
            out.push(mv(&self.out, self.vocab, e, &act(&z)));
        }
        out
    }
}

/// Writes `bytes` to a unique temp file named `{prefix}-{tag}-...`, runs `f` on the opened set, and removes the file.
pub fn with_file<R>(prefix: &str, tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("{prefix}-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

/// Engine logits (fed token by token) against the reference, row by row, within `tol` relative to the reference value.
/// Returns the worst relative error.
pub fn compare<A: Arch + Reference>(bytes: &[u8], tag: &str, tol: f64) -> f64 {
    with_file(A::GRAPH.tmp, tag, bytes, |set| {
        let want = Ref::load(set, A::GRAPH).logits(&PROMPT);
        let m = A::load(set).unwrap();
        let mut st = m.new_state();
        let mut worst = 0f64;
        for (pos, &t) in PROMPT.iter().enumerate() {
            let got = m.forward(&mut st, t).unwrap();
            assert_eq!(got.len(), want[pos].len());
            for (i, (&g, &w)) in got.iter().zip(&want[pos]).enumerate() {
                let err = (f64::from(g) - w).abs();
                assert!(
                    err <= tol * (1.0 + w.abs()),
                    "{tag}: position {pos}, logit {i}: engine {g}, reference {w}, error {err}"
                );
                worst = worst.max(err / (1.0 + w.abs()));
            }
        }
        worst
    })
}

/// The quantised check: the engine on the quantised file against the reference, bounded by [`QUANT_BOUND`] of the
/// largest logit, with the greedy token allowed to change only inside that bound.
pub fn quantised<A: Arch + Reference>(bytes: &[u8]) {
    with_file(A::GRAPH.tmp, "quant", bytes, |set| {
        let r = Ref::load(set, A::GRAPH);
        let want = r.logits(&PROMPT);
        let m = A::load(set).unwrap();
        let mut st = m.new_state();
        let mut worst = 0f64;
        let mut flips = 0usize;
        let top2 = |v: &[f64]| {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            (idx[0], v[idx[0]] - v[idx[1]])
        };
        for (pos, &t) in PROMPT.iter().enumerate() {
            let got = m.forward(&mut st, t).unwrap();
            let scale = want[pos].iter().fold(1f64, |a, v| a.max(v.abs()));
            for (&g, &w) in got.iter().zip(&want[pos]) {
                worst = worst.max((f64::from(g) - w).abs() / scale);
            }
            let got64: Vec<f64> = got.iter().map(|&g| f64::from(g)).collect();
            let (got_top, _) = top2(&got64);
            let (want_top, margin) = top2(&want[pos]);
            if got_top != want_top {
                flips += 1;
                // the greedy token may flip only where the reference's top-two margin is inside the error bound
                assert!(
                    margin <= 2.0 * QUANT_BOUND * scale,
                    "position {pos}: greedy token flipped with reference margin {margin} (scale {scale})"
                );
            }
        }
        eprintln!(
            "{} quantised: greedy flips {flips} of {}",
            A::LABEL,
            PROMPT.len()
        );
        eprintln!(
            "{} quantised: worst error / largest logit {worst:e}",
            A::LABEL
        );
        assert!(
            worst < QUANT_BOUND,
            "worst error {worst} of the largest logit"
        );
    });
}

/// The oracle prompt ids (the same five in all the real-file oracles; all are inside each vocabulary).
const ORACLE_PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];

/// The relative bound on every logit, as a multiple of the model's own float-order sensitivity (S19-R083 (c)'s
/// construction).
const NOISE_FACTOR: f64 = 2.0;

/// The relative perturbations of every layer input that measure that sensitivity. The floor saturates between 1e-7 and
/// 1e-5 (S19-R083 measured the same on Qwen3), so the largest of the three is used.
const NOISE_EPS: [f64; 3] = [1e-7, 1e-6, 1e-5];

/// A tiny deterministic xorshift generator (`u` in `[-1, 1)`), so the noise sample is reproducible without a dependency.
struct XorShift(u64);

impl XorShift {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        // 53 significant bits -> [0, 1), then [-1, 1)
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

fn env_path(var: &str, test: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(var) {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: {var} is not set");
        None
    }
}

/// The index of the largest value (the top-1 token of a row of logits).
pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

/// The real-file check against llama.cpp. The model file is the path in the env var `model_var`; the llama.cpp logits
/// are the file in `STRATA_LLAMA_LOGITS`. Each test skips (prints why) when either is unset.
pub fn real_oracle<A: Arch>(test: &str, model_var: &str) {
    let Some(model) = env_path(model_var, test) else {
        return;
    };
    let Some(logits_path) = env_path("STRATA_LLAMA_LOGITS", test) else {
        return;
    };

    let text = std::fs::read_to_string(&logits_path).expect("the oracle's logits file");
    let want: Vec<Vec<f32>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|x| x.parse::<f32>().expect("oracle logit"))
                .collect()
        })
        .collect();
    assert_eq!(
        want.len(),
        ORACLE_PROMPT.len(),
        "one oracle row per prompt token"
    );

    let set = GgufSet::open(&model).expect("open the real file");
    set.check_complete().expect("the file is complete");
    let m = A::load(&set).unwrap_or_else(|e| panic!("load {}: {e:?}", A::LABEL));
    let mut st = m.new_state_f32();
    let rows = m
        .forward_batch_all(&mut st, &ORACLE_PROMPT)
        .expect("read the prompt");
    let n_vocab = want[0].len();
    assert_eq!(
        rows.len(),
        ORACLE_PROMPT.len() * n_vocab,
        "one row per token"
    );

    // The model's own float-order sensitivity, on the same prompt.
    let mut noise_worst = (0f64, String::new());
    for &eps in &NOISE_EPS {
        let mut rng = XorShift(0x5eed_1234_abcd_ef01);
        let mut st = m.new_state_f32();
        let mut noise = Vec::with_capacity(ORACLE_PROMPT.len() * n_vocab);
        for (i, &tok) in ORACLE_PROMPT.iter().enumerate() {
            let mut hidden = m.embed(tok).expect("embed");
            for il in 0..m.n_layer() {
                for v in hidden.iter_mut() {
                    *v *= (1.0 + eps * rng.next_f64()) as f32;
                }
                hidden = m
                    .forward_layers(&mut st, hidden, il..il + 1, i as u32)
                    .expect("one layer");
            }
            noise.extend(m.head(&hidden).expect("head"));
        }
        let mut worst_eps = (0f64, 0usize);
        for i in 0..ORACLE_PROMPT.len() {
            let clean = &rows[i * n_vocab..(i + 1) * n_vocab];
            let noisy = &noise[i * n_vocab..(i + 1) * n_vocab];
            let scale = f64::from(clean.iter().fold(0f32, |a, &b| a.max(b.abs())));
            for (&c, &n) in clean.iter().zip(noisy) {
                let e = f64::from((c - n).abs()) / scale.max(1e-30);
                if e > worst_eps.0 {
                    worst_eps = (e, i);
                }
            }
        }
        println!(
            "noise floor: a {eps:.0e} relative nudge of every layer input moves the logits by up to {:.3e} (token {})",
            worst_eps.0, worst_eps.1
        );
        if worst_eps.0 > noise_worst.0 {
            noise_worst = (worst_eps.0, format!("{eps:.0e}, token {}", worst_eps.1));
        }
    }
    println!(
        "noise floor used: {:.3e} ({})",
        noise_worst.0, noise_worst.1
    );

    let mut worst = (0f64, 0usize);
    let mut mismatched = Vec::new();
    for (i, w) in want.iter().enumerate() {
        assert_eq!(w.len(), n_vocab, "row {i} has {} logits", w.len());
        let got = &rows[i * n_vocab..(i + 1) * n_vocab];
        let scale = f64::from(w.iter().fold(0f32, |a, &b| a.max(b.abs())));
        for (j, &g) in got.iter().enumerate() {
            let e = f64::from((g - w[j]).abs()) / scale.max(1e-30);
            if e > worst.0 {
                worst = (e, i);
            }
            assert!(
                e <= NOISE_FACTOR * noise_worst.0,
                "token {i} logit {j}: engine {g:.6e} vs llama.cpp {:.6e}, relative {e:.3e} over {NOISE_FACTOR}x the \
                 model's own {:.3e}",
                w[j],
                noise_worst.0
            );
        }
        if argmax(got) != argmax(w) {
            mismatched.push((i, argmax(got), argmax(w)));
        }
        println!(
            "token {i} (id {}): top-1 engine {} llama.cpp {}, row scale {scale:.4}",
            ORACLE_PROMPT[i],
            argmax(got),
            argmax(w)
        );
    }
    println!(
        "{} real file: {} tokens, {} logits each, worst relative error vs llama.cpp {:.3e} (token {}), {:.2}x the \
         model's own {:.3e}, top-1 mismatches {}",
        A::LABEL,
        ORACLE_PROMPT.len(),
        n_vocab,
        worst.0,
        worst.1,
        worst.0 / noise_worst.0,
        noise_worst.0,
        mismatched.len()
    );
    assert!(
        mismatched.is_empty(),
        "top-1 disagreement at {:?}",
        mismatched
    );
}

/// The tokenizer keys of the oracle inputs: llama.cpp refuses a GGUF without `tokenizer.ggml.*`, and the engine ignores
/// them. They are part of the hashed bytes of the oracle fixtures.
pub fn oracle_meta() -> Vec<(String, Value)> {
    let tokens: Vec<Value> = (0..N_VOCAB).map(|i| Value::Str(format!("t{i}"))).collect();
    vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("default".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(vec![Value::Str("t1 t2".into())]),
        ),
    ]
}

/// A parsed llama.cpp oracle fixture: `# key: value` header lines, then one line of logits per token (space separated).
pub struct Fixture {
    /// The header's (key, value) pairs, in file order.
    pub header: Vec<(String, String)>,
    /// One row of logits per token.
    pub rows: Vec<Vec<f32>>,
}

impl Fixture {
    /// Parses the fixture text.
    pub fn parse(text: &str) -> Self {
        let mut header = Vec::new();
        let mut rows = Vec::new();
        for line in text.lines() {
            if let Some(h) = line.strip_prefix('#') {
                if let Some((k, v)) = h.split_once(':') {
                    header.push((k.trim().to_owned(), v.trim().to_owned()));
                }
            } else if !line.trim().is_empty() {
                rows.push(
                    line.split_whitespace()
                        .map(|x| x.parse::<f32>().expect("fixture logit"))
                        .collect(),
                );
            }
        }
        Self { header, rows }
    }

    /// The header value of `key`.
    pub fn get(&self, key: &str) -> &str {
        &self
            .header
            .iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("fixture header lacks `{key}`"))
            .1
    }

    /// The token ids the fixture was computed on.
    pub fn tokens(&self) -> Vec<u32> {
        self.get("tokens")
            .split_whitespace()
            .map(|t| t.parse().expect("fixture token"))
            .collect()
    }
}

/// The engine on the fixture's tokens, fed one at a time over `bytes` (the GGUF the fixture was computed on): each row
/// against llama.cpp's, every logit within `tol` (absolute) and the same top-1. Returns the worst absolute logit
/// difference and the mismatches in order (empty when the engine agrees).
pub fn oracle_logits<A: Arch>(fx: &Fixture, bytes: &[u8], tol: f32) -> (f32, Vec<String>) {
    let tokens = fx.tokens();
    assert_eq!(fx.rows.len(), tokens.len(), "one oracle row per token");
    with_file(A::LABEL, "oracle", bytes, |set| {
        let m = A::load(set).unwrap();
        let mut st = m.new_state_f32();
        let mut worst = 0f32;
        let mut failures = Vec::new();
        for (pos, (&t, want)) in tokens.iter().zip(&fx.rows).enumerate() {
            let got = m.forward(&mut st, t).unwrap();
            assert_eq!(got.len(), want.len(), "position {pos}: vocabulary size");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                let err = (g - w).abs();
                worst = worst.max(err);
                if err > tol {
                    failures.push(format!(
                        "position {pos}, logit {i}: engine {g}, llama.cpp {w}"
                    ));
                }
            }
            if argmax(&got) != argmax(want) {
                failures.push(format!(
                    "position {pos}: top-1 engine {} vs llama.cpp {}",
                    argmax(&got),
                    argmax(want)
                ));
            }
        }
        (worst, failures)
    })
}
