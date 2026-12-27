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

use strata_gguf::{GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::deltanet::LinearState;
use crate::gqa::Projections;
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, f32_tensor, key_f,
    key_u, matrix,
};
use crate::model_support::{
    check_expert_used, check_head_kv, check_positive, f_or, one_kv_count, per_layer_array,
    reject_zero, seq_surface, set_rope_scaling_fn,
};
use crate::moe::{DenseFfn, Routing, SharedMoe};
use crate::moe_lm::{load_dense, load_routed, tied_output};
use crate::ops::rms_norm_weighted;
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
        proj: Projections<'a>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum Ffn<'a> {
    Dense(DenseFfn<'a>),
    Moe {
        moe: SharedMoe<'a>,
        select_bias: Vec<f32>,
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
        let n_kv = per_layer_array(set, &kv_key, n_layer)?.ok_or_else(|| {
            ModelError::Unsupported(format!(
                "{kv_key} must be a per-layer array: a zero marks a short-convolution layer"
            ))
        })?;
        let n_head_kv = one_kv_count(&n_kv)?;
        let head_dim = match opt_u(set, &p("attention.key_length"))? {
            Some(k) => k,
            None => n_embd.checked_div(n_head).unwrap_or(0),
        };
        // the whole head is rotated (the engine has no partial-rotary path): a declared smaller width would silently
        // run a different rotation than the file describes
        if let Some(n) = opt_u(set, &p("rope.dimension_count"))?
            && n != head_dim
        {
            return Err(ModelError::Hparam(format!(
                "rope.dimension_count {n} must equal attention.key_length {head_dim} (the whole head is rotated)"
            )));
        }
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
            weights_scale: f_or(set, &p("expert_weights_scale"), 0.0)?,
            n_dense_lead: opt_u(set, &p("leading_dense_block_count"))?.unwrap_or(0),
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        let e = n_embd;
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let mut layers = Vec::with_capacity(n_layer);
        for (il, &kvh) in n_kv.iter().enumerate() {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if kvh == 0 {
                Mixer::Conv {
                    in_proj: matrix(set, &t("shortconv.in_proj.weight"), e, 3 * e)?,
                    conv_w: f32_tensor(set, &t("shortconv.conv.weight"), e * hp.l_cache)?,
                    out_proj: matrix(set, &t("shortconv.out_proj.weight"), e, e)?,
                }
            } else {
                Mixer::Attn {
                    proj: Projections::load(set, ARCH, il, e, (n_head, n_head_kv, head_dim))?,
                    q_norm: f32_tensor(set, &t("attn_q_norm.weight"), head_dim)?,
                    k_norm: f32_tensor(set, &t("attn_k_norm.weight"), head_dim)?,
                }
            };
            let ffn = if il >= hp.n_dense_lead {
                let routed = load_routed(set, &t, e, hp.n_ff_exp, hp.n_expert)?;
                Ffn::Moe {
                    moe: SharedMoe {
                        routed,
                        shared: None,
                    },
                    select_bias: f32_tensor(set, &t("exp_probs_b.bias"), hp.n_expert)?,
                }
            } else {
                Ffn::Dense(load_dense(set, &t, "", e, hp.n_ff)?)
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

    set_rope_scaling_fn! {
    /// Replaces the rope scaling (before any token runs).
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

    seq_surface!(tok = tok_embd, norm = output_norm, out = output);

    /// Attention for one normed token: a per-head RMS norm of the query and the key, then NEOX rope over the whole head.
    fn attn_token(&self, il: usize, cache: &mut KvCache, cur: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Attn {
            proj,
            q_norm,
            k_norm,
        } = &self.layers[il].mixer
        else {
            unreachable!("attn_token on a short-convolution layer")
        };
        let hd = hp.head_dim;
        let turn = |x: &mut Vec<f32>, w: &[f32]| {
            let mut out = vec![0f32; x.len()];
            for (src, dst) in x.chunks(hd).zip(out.chunks_mut(hd)) {
                rms_norm_weighted(src, w, hp.eps, dst);
            }
            rope_text_scaling(&mut out, hd, hd, pos, &self.rope_scaling);
            *x = out;
        };
        proj.attend(cache, cur, 1.0 / (hd as f32).sqrt(), |q, k| {
            turn(q, q_norm);
            turn(k, k_norm);
        })
    }

    /// The short convolution of `t` normed tokens (the rows of `xs`, in order): the in and out projections over all the tokens, the
    /// window update token by token.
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
        let bcx_all = in_proj.rows(xs, t, false);
        let mut ys = vec![0f32; t * e];
        for (bcx, y) in bcx_all.chunks(3 * e).zip(ys.chunks_mut(e)) {
            let (b, rest) = bcx.split_at(e);
            let (c, x) = rest.split_at(e);
            // the window holds the last `l - 1` values of `b * x` per channel, oldest first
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
        }
        out_proj.rows(&ys, t, false)
    }

    /// The feed-forward of layer `il` for the `t` normed token rows of `xs`. The selected weights are always renormalised
    /// (`build_moe_ffn` with `norm_w` true).
    fn ffn(&self, il: usize, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        match &self.layers[il].ffn {
            Ffn::Dense(d) => d.rows(xs, t, 0.0),
            Ffn::Moe { moe, select_bias } => {
                let routing = Routing {
                    sigmoid: hp.sigmoid_gating,
                    groups: (1, 1),
                    used: hp.n_expert_used,
                    norm: true,
                    scale: hp.weights_scale,
                };
                let routes = moe.routes(xs, |_, lg| routing.route(lg, Some(select_bias)));
                moe.sum(xs, &routes, 0.0, 0.0)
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
                (Mixer::Attn { .. }, LayerState::Attn(c)) => (pos0..)
                    .zip(cur.chunks(e))
                    .flat_map(|(pos, cr)| self.attn_token(il, c, cr, pos))
                    .collect(),
                _ => unreachable!("the state kind always matches the layer kind"),
            };
            let ffn_inp: Vec<f32> = mixed.iter().zip(&xs).map(|(a, r)| a + r).collect();
            ensure_finite(&ffn_inp, il, "mixer output")?;
            let mut normed = vec![0f32; t * e];
            for (x, c) in ffn_inp.chunks(e).zip(normed.chunks_mut(e)) {
                rms_norm_weighted(x, &layer.ffn_norm, hp.eps, c);
            }
            let f = self.ffn(il, &normed, t);
            xs = f.iter().zip(&ffn_inp).map(|(a, r)| a + r).collect();
            ensure_finite(&xs, il, "layer output")?;
        }
        Ok(xs)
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
        reject_zero(&fields)?;
        if self.l_cache < 2 {
            return Err(ModelError::Hparam(
                "shortconv.l_cache must be at least 2".into(),
            ));
        }
        check_head_kv(self.n_head, self.n_head_kv)?;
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
        check_expert_used(self.n_expert_used, self.n_expert)?;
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
        check_positive(self.eps, self.rope_base)?;
        Ok(())
    }
}
