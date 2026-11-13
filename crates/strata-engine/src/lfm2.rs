//! The `lfm2moe` model (Liquid AI LFM2 MoE, spec S17-R012): short-convolution layers and a few attention layers, each followed
//! by a dense FFN (the leading layers) or a routed MoE.
//!
//! The layers whose `attention.head_count_kv` entry is 0 are short-convolution layers: `in_proj` makes three streams `b`,
//! `c`, `x`; `b * x` goes through a depthwise causal convolution of width `shortconv.l_cache` (no bias, no activation) and the
//! result is multiplied by `c` and projected by `out_proj`. The others are grouped-query attention with a per-head RMS norm
//! of the query and key and NEOX rope. Every layer is `x + mixer(norm(x))` then `x + ffn(norm(x))`; the leading
//! `leading_dense_block_count` layers have a SwiGLU FFN, the rest a routed MoE (sigmoid or softmax gating with a selection
//! bias, weights normalised, no shared expert). The final norm is `token_embd_norm`.
//!
//! Reference: llama.cpp `src/models/lfm2moe.cpp` and `lfm2.cpp` (MIT, see `THIRD_PARTY_NOTICES.md`); the graph is re-derived
//! from the spec, not copied. CPU engine only.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use rayon::prelude::*;
use strata_gguf::{GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::deltanet::LinearState;
use crate::granitehybrid::gqa_attend;
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{DenseFfn, ExpertSet, top_k};
use crate::moe_lm::tied_output;
use crate::ops::{rms_norm_weighted, sigmoid, silu_mul, softmax};
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling, rope_text_scaling};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "lfm2moe";

/// Hyperparameters of an `lfm2moe` model.
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm2Hparams {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads of the attention layers.
    pub n_head: usize,
    /// Key/value heads of the attention layers.
    pub n_head_kv: usize,
    /// Attention head width.
    pub head_dim: usize,
    /// Short-convolution width (`shortconv.l_cache`, the taps per channel).
    pub l_cache: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// RoPE base.
    pub rope_base: f32,
    /// Dense FFN width.
    pub n_ff: usize,
    /// Routed expert width.
    pub n_ff_exp: usize,
    /// Routed experts.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Sigmoid scores (true) or softmax (false).
    pub sigmoid_gating: bool,
    /// Factor on the selected weights (0 or 1: none).
    pub weights_scale: f32,
    /// Leading layers with a dense FFN.
    pub n_dense_lead: usize,
    /// Vocabulary size.
    pub n_vocab: usize,
}

#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum Mixer<'a> {
    Conv {
        in_proj: Matrix<'a>,
        /// `l_cache` taps per channel, channel-major.
        conv_w: Vec<f32>,
        out_proj: Matrix<'a>,
    },
    Attn {
        q: Matrix<'a>,
        k: Matrix<'a>,
        v: Matrix<'a>,
        o: Matrix<'a>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum Ffn<'a> {
    Dense(DenseFfn<'a>),
    Moe {
        router: Matrix<'a>,
        select_bias: Vec<f32>,
        gate: ExpertSet<'a>,
        up: ExpertSet<'a>,
        down: ExpertSet<'a>,
    },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    mixer: Mixer<'a>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
}

/// A loaded `lfm2moe` model borrowing the GGUF mapping.
pub struct Lfm2Moe<'a> {
    /// Hyperparameters.
    pub hp: Lfm2Hparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    rope_scaling: RopeScaling,
}

fn swiglu(f: &DenseFfn<'_>, x: &[f32]) -> Vec<f32> {
    let mut g = vec![0f32; f.gate.rows];
    let mut u = vec![0f32; f.up.rows];
    f.gate.matvec(x, &mut g);
    f.up.matvec(x, &mut u);
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; f.down.rows];
    f.down.matvec(&g, &mut out);
    out
}

fn swiglu_seq(gate: &Matrix<'_>, up: &Matrix<'_>, down: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
    let mut g = vec![0f32; gate.rows];
    let mut u = vec![0f32; up.rows];
    gate.matvec(x, &mut g);
    up.matvec(x, &mut u);
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; down.rows];
    down.matvec(&g, &mut out);
    out
}

/// Prompt tokens per chunk of the batched forward.
const BATCH_CHUNK: usize = 64;

impl<'a> Lfm2Moe<'a> {
    /// Binds the model's hyperparameters and tensors from `set`.
    ///
    /// # Errors
    /// Wrong architecture (named), missing keys or tensors (named), shape mismatches (named), unsupported features and
    /// hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != ARCH {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("{ARCH}.{s}");
        let n_layer = key_u(set, &p("block_count"))?;
        check_layer_count(n_layer)?;
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let kv_key = p("attention.head_count_kv");
        let n_kv: Vec<usize> = match set.get(&kv_key) {
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    Value::U32(x) => Some(*x as usize),
                    Value::I32(x) => usize::try_from(*x).ok(),
                    Value::U64(x) => Some(*x as usize),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .filter(|v| v.len() >= n_layer)
                .ok_or_else(|| ModelError::Key(kv_key.clone()))?,
            _ => {
                return Err(ModelError::Unsupported(format!(
                    "{kv_key} must be a per-layer array: a zero marks a short-convolution layer"
                )));
            }
        };
        let n_head_kv = n_kv[..n_layer]
            .iter()
            .copied()
            .find(|&v| v > 0)
            .unwrap_or(0);
        if n_kv[..n_layer].iter().any(|&v| v != 0 && v != n_head_kv) {
            return Err(ModelError::Unsupported(
                "attention layers with different key/value head counts are not implemented".into(),
            ));
        }
        let head_dim = match opt_u(set, &p("attention.key_length"))? {
            Some(k) => k,
            None => n_embd.checked_div(n_head).unwrap_or(0),
        };
        if matches!(
            set.get(&p("expert_feed_forward_length")),
            Some(Value::Array(_))
        ) {
            return Err(ModelError::Unsupported(format!(
                "{} is per-layer (an array); only one expert width is implemented",
                p("expert_feed_forward_length")
            )));
        }
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let gating = opt_u(set, &p("expert_gating_func"))?.unwrap_or(1);
        if gating != 1 && gating != 2 {
            return Err(ModelError::Unsupported(format!(
                "expert_gating_func {gating}: only softmax (1) and sigmoid (2) are implemented"
            )));
        }
        let hp = Lfm2Hparams {
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            l_cache: key_u(set, &p("shortconv.l_cache"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            rope_base: key_f(set, &p("rope.freq_base"))?,
            n_ff: opt_u(set, &p("feed_forward_length"))?.unwrap_or(0),
            n_ff_exp: opt_u(set, &p("expert_feed_forward_length"))?.unwrap_or(0),
            n_expert: opt_u(set, &p("expert_count"))?.unwrap_or(0),
            n_expert_used: opt_u(set, &p("expert_used_count"))?.unwrap_or(0),
            sigmoid_gating: gating == 2,
            weights_scale: if set.get(&p("expert_weights_scale")).is_some() {
                key_f(set, &p("expert_weights_scale"))?
            } else {
                0.0
            },
            n_dense_lead: opt_u(set, &p("leading_dense_block_count"))?.unwrap_or(0),
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        let e = n_embd;
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let mut layers = Vec::with_capacity(n_layer);
        for (il, &kvh) in n_kv[..n_layer].iter().enumerate() {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if kvh == 0 {
                Mixer::Conv {
                    in_proj: matrix(set, &t("shortconv.in_proj.weight"), e, 3 * e)?,
                    conv_w: f32_tensor(set, &t("shortconv.conv.weight"), e * hp.l_cache)?,
                    out_proj: matrix(set, &t("shortconv.out_proj.weight"), e, e)?,
                }
            } else {
                for bias in [
                    "attn_q.bias",
                    "attn_k.bias",
                    "attn_v.bias",
                    "attn_output.bias",
                ] {
                    if set.tensor_info(&t(bias)).is_some() {
                        return Err(ModelError::Unsupported(format!(
                            "tensor blk.{il}.{bias}: attention biases are not implemented for lfm2moe"
                        )));
                    }
                }
                Mixer::Attn {
                    q: matrix(set, &t("attn_q.weight"), e, n_head * head_dim)?,
                    k: matrix(set, &t("attn_k.weight"), e, n_head_kv * head_dim)?,
                    v: matrix(set, &t("attn_v.weight"), e, n_head_kv * head_dim)?,
                    o: matrix(set, &t("attn_output.weight"), n_head * head_dim, e)?,
                    q_norm: f32_tensor(set, &t("attn_q_norm.weight"), head_dim)?,
                    k_norm: f32_tensor(set, &t("attn_k_norm.weight"), head_dim)?,
                }
            };
            let ffn = if il >= hp.n_dense_lead {
                Ffn::Moe {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, hp.n_expert)?,
                    select_bias: f32_tensor(set, &t("exp_probs_b.bias"), hp.n_expert)?,
                    gate: experts(set, &t("ffn_gate_exps.weight"), e, hp.n_ff_exp, hp.n_expert)?,
                    up: experts(set, &t("ffn_up_exps.weight"), e, hp.n_ff_exp, hp.n_expert)?,
                    down: experts(set, &t("ffn_down_exps.weight"), hp.n_ff_exp, e, hp.n_expert)?,
                }
            } else {
                Ffn::Dense(DenseFfn {
                    gate: matrix(set, &t("ffn_gate.weight"), e, hp.n_ff)?,
                    up: matrix(set, &t("ffn_up.weight"), e, hp.n_ff)?,
                    down: matrix(set, &t("ffn_down.weight"), hp.n_ff, e)?,
                })
            };
            layers.push(Layer {
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), e)?,
                mixer,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                ffn,
            });
        }
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;
        Ok(Self {
            output_norm: f32_tensor(set, "token_embd_norm.weight", e)?,
            hp,
            tok_embd,
            output,
            layers,
            rope_scaling,
        })
    }

    /// The rope scaling the file carries (spec S20).
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    /// Replaces the rope scaling (before any token runs).
    ///
    /// # Errors
    /// [`ModelError::Hparam`] when the configuration fails its validity rule.
    pub fn set_rope_scaling(&mut self, scaling: RopeScaling) -> Result<(), ModelError> {
        scaling
            .validate()
            .map_err(|why| ModelError::Hparam(format!("rope scaling: {why}")))?;
        self.rope_scaling = scaling;
        Ok(())
    }

    /// Is layer `il` a short-convolution layer (otherwise attention)?
    #[must_use]
    pub fn is_conv(&self, il: usize) -> bool {
        matches!(self.layers[il].mixer, Mixer::Conv { .. })
    }

    /// The width of one attention KV row.
    #[must_use]
    pub fn kv_row_width(&self) -> usize {
        self.hp.n_head_kv * self.hp.head_dim
    }

    /// A fresh sequence state: a convolution window for the short-convolution layers, a KV cache for the attention ones.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: self
                .layers
                .iter()
                .map(|l| match l.mixer {
                    Mixer::Conv { .. } => LayerState::Linear(LinearState {
                        conv: vec![0.0; (self.hp.l_cache - 1) * self.hp.n_embd],
                        s: Vec::new(),
                    }),
                    Mixer::Attn { .. } => LayerState::Attn(KvCache::new(kv)),
                })
                .collect(),
        }
    }

    /// A fresh sequence state with full-precision KV.
    #[must_use]
    pub fn new_state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }

    /// The embedding row of `token`.
    ///
    /// # Errors
    /// [`ModelError::BadToken`].
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        if token as usize >= self.hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; self.hp.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        Ok(x)
    }

    fn conv_token(&self, il: usize, st: &mut LinearState, cur: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Conv {
            in_proj,
            conv_w,
            out_proj,
        } = &self.layers[il].mixer
        else {
            unreachable!("conv_token on an attention layer")
        };
        let (e, l) = (hp.n_embd, hp.l_cache);
        let mut bcx = vec![0f32; 3 * e];
        in_proj.matvec(cur, &mut bcx);
        let (b, rest) = bcx.split_at(e);
        let (c, x) = rest.split_at(e);
        // the window holds the last `l - 1` values of `b * x` per channel, oldest first
        let mut y = vec![0f32; e];
        for ch in 0..e {
            let bx = b[ch] * x[ch];
            let mut acc = 0f32;
            for k in 0..l - 1 {
                acc += st.conv[k * e + ch] * conv_w[ch * l + k];
            }
            acc += bx * conv_w[ch * l + l - 1];
            y[ch] = c[ch] * acc;
        }
        // slide the window by one position
        st.conv.copy_within(e.., 0);
        let tail = (l - 2) * e;
        for ch in 0..e {
            st.conv[tail + ch] = b[ch] * x[ch];
        }
        let mut out = vec![0f32; e];
        out_proj.matvec(&y, &mut out);
        out
    }

    fn attn_token(&self, il: usize, cache: &mut KvCache, cur: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Attn {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
        } = &self.layers[il].mixer
        else {
            unreachable!("attn_token on a short-convolution layer")
        };
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let mut qv = vec![0f32; nh * hd];
        let mut kv_ = vec![0f32; nkv * hd];
        let mut vv = vec![0f32; nkv * hd];
        Matrix::matvec_group(&mut [(q, &mut qv), (k, &mut kv_), (v, &mut vv)], cur);
        // a per-head RMS norm, then NEOX rope over the whole head
        let norm_heads = |x: &mut Vec<f32>, w: &[f32]| {
            let mut out = vec![0f32; x.len()];
            for (src, dst) in x.chunks(hd).zip(out.chunks_mut(hd)) {
                rms_norm_weighted(src, w, hp.eps, dst);
            }
            *x = out;
        };
        norm_heads(&mut qv, q_norm);
        norm_heads(&mut kv_, k_norm);
        rope_text_scaling(&mut qv, hd, hd, pos, &self.rope_scaling);
        rope_text_scaling(&mut kv_, hd, hd, pos, &self.rope_scaling);
        let att = gqa_attend(
            cache,
            &qv,
            &kv_,
            &vv,
            (nh, nkv, hd),
            1.0 / (hd as f32).sqrt(),
        );
        let mut res = vec![0f32; hp.n_embd];
        o.matvec(&att, &mut res);
        res
    }

    fn ffn(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        match &self.layers[il].ffn {
            Ffn::Dense(d) => swiglu(d, x),
            Ffn::Moe {
                router,
                select_bias,
                gate,
                up,
                down,
            } => {
                let mut logits = vec![0f32; hp.n_expert];
                router.matvec(x, &mut logits);
                let probs: Vec<f32> = if hp.sigmoid_gating {
                    logits.iter().map(|&v| sigmoid(v)).collect()
                } else {
                    let mut p = logits;
                    softmax(&mut p);
                    p
                };
                let sel_scores: Vec<f32> =
                    probs.iter().zip(select_bias).map(|(p, b)| p + b).collect();
                let sel = top_k(&sel_scores, hp.n_expert_used);
                // the selected weights are always renormalised (`build_moe_ffn` with `norm_w` true)
                let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
                let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
                weights.iter_mut().for_each(|w| *w /= sum);
                if hp.weights_scale != 0.0 && hp.weights_scale != 1.0 {
                    weights.iter_mut().for_each(|w| *w *= hp.weights_scale);
                }
                let runs: Vec<Vec<f32>> = sel
                    .par_iter()
                    .map(|&ex| swiglu_seq(&gate.get(ex), &up.get(ex), &down.get(ex), x))
                    .collect();
                let mut out = vec![0f32; hp.n_embd];
                for (slot, run) in runs.iter().enumerate() {
                    for (o, &t) in out.iter_mut().zip(run) {
                        if slot == 0 {
                            *o = t * weights[slot];
                        } else {
                            *o += t * weights[slot];
                        }
                    }
                }
                out
            }
        }
    }

    /// The short convolution of `t` normed tokens (the rows of `xs`, in order): the in and out projections as `matmul`s over all the tokens, the
    /// window update token by token; each row is bit-identical to [`Self::conv_token`] on it.
    fn conv_tokens(&self, il: usize, st: &mut LinearState, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Conv {
            in_proj,
            conv_w,
            out_proj,
        } = &self.layers[il].mixer
        else {
            unreachable!("conv_tokens on an attention layer")
        };
        let (e, l) = (hp.n_embd, hp.l_cache);
        let mut bcx_all = vec![0f32; t * 3 * e];
        in_proj.matmul(xs, t, &mut bcx_all);
        let mut ys = vec![0f32; t * e];
        for (bcx, y) in bcx_all.chunks(3 * e).zip(ys.chunks_mut(e)) {
            let (b, rest) = bcx.split_at(e);
            let (c, x) = rest.split_at(e);
            for ch in 0..e {
                let bx = b[ch] * x[ch];
                let mut acc = 0f32;
                for k in 0..l - 1 {
                    acc += st.conv[k * e + ch] * conv_w[ch * l + k];
                }
                acc += bx * conv_w[ch * l + l - 1];
                y[ch] = c[ch] * acc;
            }
            st.conv.copy_within(e.., 0);
            let tail = (l - 2) * e;
            for ch in 0..e {
                st.conv[tail + ch] = b[ch] * x[ch];
            }
        }
        let mut out = vec![0f32; t * e];
        out_proj.matmul(&ys, t, &mut out);
        out
    }

    /// The feed-forward of layer `il` for the `t` normed token rows of `xs`: the routed experts grouped by expert and run through `matmul` (each weight
    /// row read once per chunk), the dense blocks per token; each row is bit-identical to [`Self::ffn`] on it.
    fn ffn_batch(&self, il: usize, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let e = hp.n_embd;
        match &self.layers[il].ffn {
            Ffn::Dense(d) => xs.chunks(e).flat_map(|x| swiglu(d, x)).collect(),
            Ffn::Moe {
                router,
                select_bias,
                gate,
                up,
                down,
            } => {
                let mut logits = vec![0f32; t * hp.n_expert];
                router.matmul(xs, t, &mut logits);
                let mut sel_all: Vec<Vec<usize>> = Vec::with_capacity(t);
                let mut wts_all: Vec<Vec<f32>> = Vec::with_capacity(t);
                for lg in logits.chunks(hp.n_expert) {
                    let probs: Vec<f32> = if hp.sigmoid_gating {
                        lg.iter().map(|&v| sigmoid(v)).collect()
                    } else {
                        let mut p = lg.to_vec();
                        softmax(&mut p);
                        p
                    };
                    let sel_scores: Vec<f32> =
                        probs.iter().zip(select_bias).map(|(p, b)| p + b).collect();
                    let sel = top_k(&sel_scores, hp.n_expert_used);
                    let mut weights: Vec<f32> = sel.iter().map(|&x| probs[x]).collect();
                    let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
                    weights.iter_mut().for_each(|w| *w /= sum);
                    if hp.weights_scale != 0.0 && hp.weights_scale != 1.0 {
                        weights.iter_mut().for_each(|w| *w *= hp.weights_scale);
                    }
                    sel_all.push(sel);
                    wts_all.push(weights);
                }
                let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); hp.n_expert];
                for (ti, s) in sel_all.iter().enumerate() {
                    for (slot, &ex) in s.iter().enumerate() {
                        by_expert[ex].push((ti, slot));
                    }
                }
                let mut results: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); hp.n_expert_used]; t];
                for (ex, items) in by_expert.iter().enumerate() {
                    if items.is_empty() {
                        continue;
                    }
                    let n = items.len();
                    let gather: Vec<f32> = items
                        .iter()
                        .flat_map(|&(ti, _)| xs[ti * e..(ti + 1) * e].iter().copied())
                        .collect();
                    let (g_m, u_m, d_m) = (gate.get(ex), up.get(ex), down.get(ex));
                    let mut g = vec![0f32; n * g_m.rows];
                    let mut u = vec![0f32; n * u_m.rows];
                    g_m.matmul(&gather, n, &mut g);
                    u_m.matmul(&gather, n, &mut u);
                    silu_mul(&mut g, &u);
                    let mut o = vec![0f32; n * d_m.rows];
                    d_m.matmul(&g, n, &mut o);
                    for (k, &(ti, slot)) in items.iter().enumerate() {
                        results[ti][slot] = o[k * e..(k + 1) * e].to_vec();
                    }
                }
                let mut out = vec![0f32; t * e];
                for ti in 0..t {
                    let o = &mut out[ti * e..(ti + 1) * e];
                    for (slot, run) in results[ti].iter().enumerate() {
                        for (ov, &v) in o.iter_mut().zip(run) {
                            if slot == 0 {
                                *ov = v * wts_all[ti][slot];
                            } else {
                                *ov += v * wts_all[ti][slot];
                            }
                        }
                    }
                }
                out
            }
        }
    }

    /// Runs the layers in `range` on the `t` hidden vectors of `xs` (the tokens at positions `pos0 .. pos0 + t`): layer by layer, which gives the
    /// one-token path's result bit for bit because a layer's state only depends on earlier tokens at that layer. The short-convolution projections and
    /// the routed experts run batched, attention in token order.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn forward_layers_batch(
        &self,
        st: &mut SeqState,
        mut xs: Vec<f32>,
        range: std::ops::Range<usize>,
        pos0: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let e = hp.n_embd;
        assert!(!xs.is_empty() && xs.len().is_multiple_of(e), "hidden rows");
        let t = xs.len() / e;
        for il in range {
            let layer = &self.layers[il];
            let mut cur = vec![0f32; t * e];
            for (x, c) in xs.chunks(e).zip(cur.chunks_mut(e)) {
                rms_norm_weighted(x, &layer.attn_norm, hp.eps, c);
            }
            let mixed = match (&layer.mixer, &mut st.layers[il]) {
                (Mixer::Conv { .. }, LayerState::Linear(s)) => self.conv_tokens(il, s, &cur, t),
                (Mixer::Attn { .. }, LayerState::Attn(c)) => {
                    let mut o = Vec::with_capacity(t * e);
                    for (i, cr) in cur.chunks(e).enumerate() {
                        o.extend(self.attn_token(il, c, cr, pos0 + i as u32));
                    }
                    o
                }
                _ => unreachable!("the state kind always matches the layer kind"),
            };
            let ffn_inp: Vec<f32> = mixed.iter().zip(&xs).map(|(a, r)| a + r).collect();
            ensure_finite(&ffn_inp, il, "mixer output")?;
            let mut normed = vec![0f32; t * e];
            for (x, c) in ffn_inp.chunks(e).zip(normed.chunks_mut(e)) {
                rms_norm_weighted(x, &layer.ffn_norm, hp.eps, c);
            }
            let f = self.ffn_batch(il, &normed, t);
            xs = f.iter().zip(&ffn_inp).map(|(a, r)| a + r).collect();
            ensure_finite(&xs, il, "layer output")?;
        }
        Ok(xs)
    }

    /// Runs the layers in `range` on the hidden vector of the token at position `pos`.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn forward_layers(
        &self,
        st: &mut SeqState,
        mut x: Vec<f32>,
        range: std::ops::Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        assert_eq!(x.len(), hp.n_embd, "hidden width");
        for il in range {
            let layer = &self.layers[il];
            let mut cur = vec![0f32; hp.n_embd];
            rms_norm_weighted(&x, &layer.attn_norm, hp.eps, &mut cur);
            let mixed = match (&layer.mixer, &mut st.layers[il]) {
                (Mixer::Conv { .. }, LayerState::Linear(s)) => self.conv_token(il, s, &cur),
                (Mixer::Attn { .. }, LayerState::Attn(c)) => self.attn_token(il, c, &cur, pos),
                _ => unreachable!("the state kind always matches the layer kind"),
            };
            let ffn_inp: Vec<f32> = mixed.iter().zip(&x).map(|(a, r)| a + r).collect();
            ensure_finite(&ffn_inp, il, "mixer output")?;
            let mut normed = vec![0f32; hp.n_embd];
            rms_norm_weighted(&ffn_inp, &layer.ffn_norm, hp.eps, &mut normed);
            let f = self.ffn(il, &normed);
            x = f.iter().zip(&ffn_inp).map(|(a, r)| a + r).collect();
            ensure_finite(&x, il, "layer output")?;
        }
        Ok(x)
    }

    /// The output norm and head on the residual `hidden` after the last layer.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(hidden, &self.output_norm, hp.eps, &mut cur);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        ensure_finite(&logits, hp.n_layer, "logits")?;
        Ok(logits)
    }

    /// Runs one token through the model and returns the logits.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.forward_layers(st, x, 0..self.hp.n_layer, pos)?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// Runs `tokens` and returns the logits after the last one (token by token).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        // all but the last token in chunks (layer by layer, the routed experts batched), the last one for its logits
        let (body, last) = tokens.split_at(tokens.len() - 1);
        for chunk in body.chunks(BATCH_CHUNK) {
            let mut xs = Vec::with_capacity(chunk.len() * self.hp.n_embd);
            for &t in chunk {
                xs.extend(self.embed(t)?);
            }
            let pos = st.pos;
            self.forward_layers_batch(st, xs, 0..self.hp.n_layer, pos)?;
            st.pos += chunk.len() as u32;
        }
        self.forward(st, last[0])
    }

    /// As [`Self::forward_batch`], returning the logits after every token, row after row.
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    pub fn forward_batch_all(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        let mut out = Vec::with_capacity(tokens.len() * self.hp.n_vocab);
        for &t in tokens {
            out.extend(self.forward(st, t)?);
        }
        Ok(out)
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::EmptyBatch);
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.hp.n_vocab) {
            return Err(ModelError::BadToken(bad));
        }
        Ok(())
    }
}

impl Lfm2Hparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph this engine does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        let mut fields = vec![
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("shortconv.l_cache", self.l_cache),
            ("vocabulary size", self.n_vocab),
        ];
        if self.n_head_kv > 0 {
            fields.push(("attention.head_count", self.n_head));
            fields.push(("attention.key_length", self.head_dim));
        }
        if self.n_dense_lead < self.n_layer {
            fields.push(("expert_count", self.n_expert));
            fields.push(("expert_used_count", self.n_expert_used));
            fields.push(("expert_feed_forward_length", self.n_ff_exp));
        }
        if self.n_dense_lead > 0 {
            fields.push(("feed_forward_length", self.n_ff));
        }
        if let Some((name, _)) = fields.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        if self.l_cache < 2 {
            return Err(ModelError::Hparam(
                "shortconv.l_cache must be at least 2".into(),
            ));
        }
        if self.n_head_kv > 0 && !self.n_head.is_multiple_of(self.n_head_kv) {
            return Err(ModelError::Hparam(
                "attention.head_count is not a multiple of head_count_kv".into(),
            ));
        }
        if self.n_head_kv > 0 {
            dim_mul(
                "attention.head_count * attention.key_length",
                self.n_head,
                self.head_dim,
            )?;
        }
        // the short-conv input projection is `3 * embedding_length` wide and its state
        // `embedding_length * shortconv.l_cache` values
        dim_mul(
            "3 * embedding_length (the short-conv input projection)",
            self.n_embd,
            3,
        )?;
        dim_mul(
            "embedding_length * shortconv.l_cache (the short-conv window)",
            self.n_embd,
            self.l_cache,
        )?;
        if self.n_expert_used > self.n_expert {
            return Err(ModelError::Hparam(
                "expert_used_count exceeds expert_count".into(),
            ));
        }
        if self.n_dense_lead > self.n_layer {
            return Err(ModelError::Hparam(
                "leading_dense_block_count exceeds block_count".into(),
            ));
        }
        if self.n_head_kv > 0 && !self.head_dim.is_multiple_of(2) {
            return Err(ModelError::Hparam(
                "attention.key_length (the rotated width) must be even".into(),
            ));
        }
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0)
        {
            return Err(ModelError::Hparam(
                "rms epsilon and rope base must be positive and finite".into(),
            ));
        }
        Ok(())
    }
}
