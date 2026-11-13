//! The `granitehybrid` model (IBM Granite 4.0-H, spec S17-R011): Mamba2 layers with a few attention layers, each followed by
//! a softmax-routed MoE (or a dense FFN) with a shared expert, and Granite's scale factors.
//!
//! The layers whose `attention.head_count_kv` entry is 0 are Mamba2 layers ([`crate::mamba2`]); the others are grouped-query
//! attention, with no position encoding unless the file asks for rope (`rope.scaling.finetuned`). The embedding is scaled
//! (`embedding_scale`), each block output is scaled (`residual_scale`) before it joins the residual stream, the attention
//! score scale is `attention.scale` (else `1/sqrt(head_dim)`), and the logits are divided by `logit_scale`.
//!
//! Reference: llama.cpp `src/models/granite-hybrid.cpp` (MIT, see `THIRD_PARTY_NOTICES.md`); the graph is re-derived from
//! the spec, not copied. CPU engine only.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use strata_gguf::{GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::deltanet::LinearState;
use crate::linear::Matrix;
use crate::mamba2::{Mamba2Shape, Mamba2Weights};
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, f32_tensor, key_f,
    key_u, matrix,
};
use crate::moe::{
    DenseFfn, RoutedMoe, moe_forward_batch_routed_probed_with, moe_forward_routed_with,
};
use crate::moe_lm::{load_routed, tied_output};
use crate::ops::{dot, rms_norm_weighted, silu_mul, softmax};
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling, rope_text_interleaved_scaling};

/// Prompt tokens per chunk of the batched forward.
const BATCH_CHUNK: usize = 64;

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "granitehybrid";

/// Hyperparameters of a `granitehybrid` model.
#[derive(Debug, Clone, PartialEq)]
pub struct GraniteHparams {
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
    /// RMS epsilon.
    pub eps: f32,
    /// RoPE base.
    pub rope_base: f32,
    /// Rotated width, when the attention layers use rope.
    pub n_rot: usize,
    /// The attention layers rotate their queries and keys.
    pub rope: bool,
    /// `attention.scale` (0: `1/sqrt(head_dim)`).
    pub attention_scale: f32,
    /// `embedding_scale` (0: none).
    pub embedding_scale: f32,
    /// `residual_scale` (0: none).
    pub residual_scale: f32,
    /// `logit_scale` (0: none).
    pub logit_scale: f32,
    /// Routed experts (0: dense FFN).
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Factor on the selected weights (0 or 1: none).
    pub expert_weights_scale: f32,
    /// Dense FFN width, or the routed expert width.
    pub n_ff: usize,
    /// Shared expert width (0: none).
    pub n_ff_shexp: usize,
    /// Vocabulary size.
    pub n_vocab: usize,
}

#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum Mixer<'a> {
    Mamba(Box<Mamba2Weights<'a>>),
    Attn {
        q: Matrix<'a>,
        k: Matrix<'a>,
        v: Matrix<'a>,
        o: Matrix<'a>,
    },
}

#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum Ffn<'a> {
    Dense(DenseFfn<'a>),
    Moe {
        routed: RoutedMoe<'a>,
        shared: Option<DenseFfn<'a>>,
    },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    mixer: Mixer<'a>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
}

/// A loaded `granitehybrid` model borrowing the GGUF mapping.
pub struct GraniteHybrid<'a> {
    /// Hyperparameters.
    pub hp: GraniteHparams,
    shape: Mamba2Shape,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    rope_scaling: RopeScaling,
}

/// Grouped-query attention for one token (shared by the hybrid families): appends the token's key and value rows (`nkv *
/// head_dim` values each, already rotated when the model rotates) to `cache`, and returns `softmax(q k^T * scale) v` for
/// every query head (`n_head * head_dim` values).
pub(crate) fn gqa_attend(
    cache: &mut KvCache,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: (usize, usize, usize),
    scale: f32,
) -> Vec<f32> {
    gqa_attend_window(cache, q, k, v, shape, scale, None)
}

/// [`gqa_attend`] with an optional sliding window: only the last `window` cells (the new one included) are attended, as
/// llama.cpp's standard sliding-window mask does (a key at distance `d` from the query is visible when `d < window`).
pub(crate) fn gqa_attend_window(
    cache: &mut KvCache,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (nh, nkv, hd): (usize, usize, usize),
    scale: f32,
    window: Option<usize>,
) -> Vec<f32> {
    let row = nkv * hd;
    cache.k.push(k, row);
    cache.v.push(v, row);
    let n = cache.k.len() / row;
    let first = window.map_or(0, |w| n.saturating_sub(w));
    let m = n - first;
    let mut kbuf = vec![0f32; m * row];
    let mut vbuf = vec![0f32; m * row];
    cache.k.read(first * row, &mut kbuf, row);
    cache.v.read(first * row, &mut vbuf, row);
    let rep = nh / nkv;
    let mut att = vec![0f32; nh * hd];
    for h in 0..nh {
        let g = h / rep;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores: Vec<f32> = (0..m)
            .map(|p| dot(qh, &kbuf[p * row + g * hd..p * row + (g + 1) * hd]) * scale)
            .collect();
        softmax(&mut scores);
        let out = &mut att[h * hd..(h + 1) * hd];
        for (p, &s) in scores.iter().enumerate() {
            let vp = &vbuf[p * row + g * hd..p * row + (g + 1) * hd];
            for (o_, &vv_) in out.iter_mut().zip(vp) {
                *o_ += s * vv_;
            }
        }
    }
    att
}

fn opt_f(set: &GgufSet, k: &str) -> Result<f32, ModelError> {
    if set.get(k).is_some() {
        key_f(set, k)
    } else {
        Ok(0.0)
    }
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

impl<'a> GraniteHybrid<'a> {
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
                    "{kv_key} must be a per-layer array: a zero marks a Mamba2 layer"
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
        let rope = matches!(
            set.get(&p("rope.scaling.finetuned")),
            None | Some(Value::Bool(true))
        );
        let n_rot = opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim);
        let shape = Mamba2Shape {
            d_conv: key_u(set, &p("ssm.conv_kernel"))?,
            d_inner: key_u(set, &p("ssm.inner_size"))?,
            d_state: key_u(set, &p("ssm.state_size"))?,
            n_head: key_u(set, &p("ssm.time_step_rank"))?,
            n_group: key_u(set, &p("ssm.group_count"))?,
        };
        let any_mamba = n_kv[..n_layer].contains(&0);
        if any_mamba {
            shape.validate().map_err(ModelError::Hparam)?;
        }
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let n_expert = opt_u(set, &p("expert_count"))?.unwrap_or(0);
        let hp = GraniteHparams {
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            rope_base: if set.get(&p("rope.freq_base")).is_some() {
                key_f(set, &p("rope.freq_base"))?
            } else {
                10_000.0
            },
            n_rot,
            rope,
            attention_scale: opt_f(set, &p("attention.scale"))?,
            embedding_scale: opt_f(set, &p("embedding_scale"))?,
            residual_scale: opt_f(set, &p("residual_scale"))?,
            logit_scale: opt_f(set, &p("logit_scale"))?,
            n_expert,
            n_expert_used: if n_expert > 0 {
                key_u(set, &p("expert_used_count"))?
            } else {
                0
            },
            expert_weights_scale: opt_f(set, &p("expert_weights_scale"))?,
            n_ff: key_u(set, &p("feed_forward_length"))?,
            n_ff_shexp: opt_u(set, &p("expert_shared_feed_forward_length"))?.unwrap_or(0),
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate(any_mamba)?;
        let e = n_embd;
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let mut layers = Vec::with_capacity(n_layer);
        for (il, &kvh) in n_kv[..n_layer].iter().enumerate() {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if kvh == 0 {
                let cd = shape.conv_dim();
                Mixer::Mamba(Box::new(Mamba2Weights {
                    ssm_in: matrix(set, &t("ssm_in.weight"), e, shape.in_proj_dim())?,
                    conv_w: f32_tensor(set, &t("ssm_conv1d.weight"), cd * shape.d_conv)?,
                    conv_b: if set.tensor_info(&t("ssm_conv1d.bias")).is_some() {
                        Some(f32_tensor(set, &t("ssm_conv1d.bias"), cd)?)
                    } else {
                        None
                    },
                    dt_b: f32_tensor(set, &t("ssm_dt.bias"), shape.n_head)?,
                    a: f32_tensor(set, &t("ssm_a"), shape.n_head)?,
                    d: f32_tensor(set, &t("ssm_d"), shape.n_head)?,
                    norm: if set.tensor_info(&t("ssm_norm.weight")).is_some() {
                        Some(f32_tensor(set, &t("ssm_norm.weight"), shape.d_inner)?)
                    } else {
                        None
                    },
                    out: matrix(set, &t("ssm_out.weight"), shape.d_inner, e)?,
                }))
            } else {
                for bias in [
                    "attn_q.bias",
                    "attn_k.bias",
                    "attn_v.bias",
                    "attn_output.bias",
                ] {
                    if set.tensor_info(&t(bias)).is_some() {
                        return Err(ModelError::Unsupported(format!(
                            "tensor blk.{il}.{bias}: attention biases are not implemented for granitehybrid"
                        )));
                    }
                }
                Mixer::Attn {
                    q: matrix(set, &t("attn_q.weight"), e, n_head * head_dim)?,
                    k: matrix(set, &t("attn_k.weight"), e, n_head_kv * head_dim)?,
                    v: matrix(set, &t("attn_v.weight"), e, n_head_kv * head_dim)?,
                    o: matrix(set, &t("attn_output.weight"), n_head * head_dim, e)?,
                }
            };
            let ffn = if n_expert > 0 {
                let shared = if hp.n_ff_shexp > 0 {
                    Some(DenseFfn {
                        gate: matrix(set, &t("ffn_gate_shexp.weight"), e, hp.n_ff_shexp)?,
                        up: matrix(set, &t("ffn_up_shexp.weight"), e, hp.n_ff_shexp)?,
                        down: matrix(set, &t("ffn_down_shexp.weight"), hp.n_ff_shexp, e)?,
                    })
                } else {
                    None
                };
                Ffn::Moe {
                    routed: load_routed(set, &t, e, hp.n_ff, n_expert)?,
                    shared,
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
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            hp,
            shape,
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

    /// The Mamba2 shape of the model's recurrent layers (meaningless when no layer is Mamba2), for a device engine.
    #[must_use]
    pub fn mamba_shape(&self) -> Mamba2Shape {
        self.shape
    }

    /// Is layer `il` a Mamba2 layer (otherwise attention)?
    #[must_use]
    pub fn is_mamba(&self, il: usize) -> bool {
        matches!(self.layers[il].mixer, Mixer::Mamba(_))
    }

    /// A fresh sequence state: recurrent state for the Mamba2 layers, a KV cache for the attention ones.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: self
                .layers
                .iter()
                .map(|l| match l.mixer {
                    Mixer::Mamba(_) => LayerState::Linear(self.shape.new_state()),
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

    /// The (scaled) embedding row of `token`.
    ///
    /// # Errors
    /// [`ModelError::BadToken`].
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        if token as usize >= self.hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; self.hp.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        if self.hp.embedding_scale != 0.0 {
            x.iter_mut().for_each(|v| *v *= self.hp.embedding_scale);
        }
        Ok(x)
    }

    fn attend(&self, il: usize, cache: &mut KvCache, cur: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Attn { q, k, v, o } = &self.layers[il].mixer else {
            unreachable!("attend on a Mamba2 layer")
        };
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let mut qv = vec![0f32; nh * hd];
        let mut kv_ = vec![0f32; nkv * hd];
        let mut vv = vec![0f32; nkv * hd];
        Matrix::matvec_group(&mut [(q, &mut qv), (k, &mut kv_), (v, &mut vv)], cur);
        if hp.rope {
            rope_text_interleaved_scaling(&mut qv, hd, hp.n_rot, pos, &self.rope_scaling);
            rope_text_interleaved_scaling(&mut kv_, hd, hp.n_rot, pos, &self.rope_scaling);
        }
        let scale = if hp.attention_scale == 0.0 {
            1.0 / (hd as f32).sqrt()
        } else {
            hp.attention_scale
        };
        let att = gqa_attend(cache, &qv, &kv_, &vv, (nh, nkv, hd), scale);
        let mut res = vec![0f32; hp.n_embd];
        o.matvec(&att, &mut res);
        res
    }

    fn ffn(&self, il: usize, x: &[f32]) -> Vec<f32> {
        match &self.layers[il].ffn {
            Ffn::Dense(d) => swiglu(d, x),
            Ffn::Moe { routed, shared } => {
                let hp = &self.hp;
                let mut out = vec![0f32; hp.n_embd];
                // softmax over the experts, the best `n_expert_used`, weights renormalised (llama.cpp `build_moe_ffn`)
                let _ = moe_forward_routed_with(
                    routed,
                    x,
                    hp.n_expert_used,
                    true,
                    &mut out,
                    &mut |_, _| {},
                );
                if hp.expert_weights_scale != 0.0 && hp.expert_weights_scale != 1.0 {
                    out.iter_mut().for_each(|v| *v *= hp.expert_weights_scale);
                }
                if let Some(s) = shared {
                    let sh = swiglu(s, x);
                    out.iter_mut().zip(&sh).for_each(|(o, v)| *o += v);
                }
                out
            }
        }
    }

    /// The feed-forward of layer `il` for the `t` normed token rows of `xs`: the routed experts batched (grouped by expert, `matmul`), the dense and
    /// shared parts per token; each row is bit-identical to [`Self::ffn`] on it.
    fn ffn_batch(&self, il: usize, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let e = hp.n_embd;
        match &self.layers[il].ffn {
            Ffn::Dense(d) => xs.chunks(e).flat_map(|x| swiglu(d, x)).collect(),
            Ffn::Moe { routed, shared } => {
                let mut out = vec![0f32; t * e];
                moe_forward_batch_routed_probed_with(
                    routed,
                    xs,
                    t,
                    hp.n_expert_used,
                    true,
                    &mut out,
                    &mut |_, _| {},
                );
                if hp.expert_weights_scale != 0.0 && hp.expert_weights_scale != 1.0 {
                    out.iter_mut().for_each(|v| *v *= hp.expert_weights_scale);
                }
                if let Some(s) = shared {
                    for (o, x) in out.chunks_mut(e).zip(xs.chunks(e)) {
                        let sh = swiglu(s, x);
                        o.iter_mut().zip(&sh).for_each(|(o, v)| *o += v);
                    }
                }
                out
            }
        }
    }

    /// Runs the layers in `range` on the `t` hidden vectors of `xs` (the tokens at positions `pos0 .. pos0 + t`): layer by layer, which gives the
    /// one-token path's result bit for bit because a layer's state only depends on earlier tokens at that layer. The Mamba projections and the routed
    /// experts run batched, attention and the rest in token order.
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
            let mut mixed = match (&layer.mixer, &mut st.layers[il]) {
                (Mixer::Mamba(w), LayerState::Linear(s)) => {
                    w.tokens(&self.shape, s, &cur, t, hp.eps)
                }
                (Mixer::Attn { .. }, LayerState::Attn(c)) => {
                    let mut o = Vec::with_capacity(t * e);
                    for (i, cr) in cur.chunks(e).enumerate() {
                        o.extend(self.attend(il, c, cr, pos0 + i as u32));
                    }
                    o
                }
                _ => unreachable!("the state kind always matches the layer kind"),
            };
            if hp.residual_scale != 0.0 {
                mixed.iter_mut().for_each(|v| *v *= hp.residual_scale);
            }
            let ffn_inp: Vec<f32> = mixed.iter().zip(&xs).map(|(a, r)| a + r).collect();
            ensure_finite(&ffn_inp, il, "mixer output")?;
            let mut normed = vec![0f32; t * e];
            for (x, c) in ffn_inp.chunks(e).zip(normed.chunks_mut(e)) {
                rms_norm_weighted(x, &layer.ffn_norm, hp.eps, c);
            }
            let mut f = self.ffn_batch(il, &normed, t);
            if hp.residual_scale != 0.0 {
                f.iter_mut().for_each(|v| *v *= hp.residual_scale);
            }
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
            let mut mixed = match (&layer.mixer, &mut st.layers[il]) {
                (Mixer::Mamba(w), LayerState::Linear(s)) => w.token(&self.shape, s, &cur, hp.eps),
                (Mixer::Attn { .. }, LayerState::Attn(c)) => self.attend(il, c, &cur, pos),
                _ => unreachable!("the state kind always matches the layer kind"),
            };
            if hp.residual_scale != 0.0 {
                mixed.iter_mut().for_each(|v| *v *= hp.residual_scale);
            }
            let ffn_inp: Vec<f32> = mixed.iter().zip(&x).map(|(a, r)| a + r).collect();
            ensure_finite(&ffn_inp, il, "mixer output")?;
            let mut normed = vec![0f32; hp.n_embd];
            rms_norm_weighted(&ffn_inp, &layer.ffn_norm, hp.eps, &mut normed);
            let mut f = self.ffn(il, &normed);
            if hp.residual_scale != 0.0 {
                f.iter_mut().for_each(|v| *v *= hp.residual_scale);
            }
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
        if hp.logit_scale != 0.0 {
            let inv = 1.0 / hp.logit_scale;
            logits.iter_mut().for_each(|v| *v *= inv);
        }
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

    /// The width of one attention KV row (`n_head_kv * head_dim`).
    #[must_use]
    pub fn kv_row_width(&self) -> usize {
        self.hp.n_head_kv * self.hp.head_dim
    }

    /// The recurrent state size of a Mamba2 layer: `(conv, state)` lengths.
    #[must_use]
    pub fn mamba_state_lens(&self) -> (usize, usize) {
        let s: LinearState = self.shape.new_state();
        (s.conv.len(), s.s.len())
    }
}

impl GraniteHparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph this engine does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self, any_mamba: bool) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        let mut fields = vec![
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("feed_forward_length", self.n_ff),
            ("vocabulary size", self.n_vocab),
        ];
        if self.n_head_kv > 0 {
            fields.push(("attention.key_length", self.head_dim));
        }
        if self.n_expert > 0 {
            fields.push(("expert_used_count", self.n_expert_used));
        }
        if let Some((name, _)) = fields.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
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
        if self.n_expert_used > self.n_expert {
            return Err(ModelError::Hparam(
                "expert_used_count exceeds expert_count".into(),
            ));
        }
        if self.rope
            && self.n_head_kv > 0
            && (self.n_rot > self.head_dim || !self.n_rot.is_multiple_of(2))
        {
            return Err(ModelError::Hparam(
                "rope.dimension_count must be even and at most the head width".into(),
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
        let _ = any_mamba;
        Ok(())
    }
}
