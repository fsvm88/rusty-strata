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
use crate::gqa::Projections;
use crate::linear::Matrix;
use crate::mamba2::{Mamba2Shape, Mamba2Weights};
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, f32_tensor, key_f,
    key_u, matrix,
};
use crate::model_support::{
    check_expert_used, check_head_kv, check_positive, check_rope_dim, f_or, one_kv_count,
    per_layer_array, reject_zero, seq_surface, set_rope_scaling_fn,
};
use crate::moe::{
    DenseFfn, RoutedMoe, moe_forward_batch_routed_probed_with, moe_forward_routed_with,
};
use crate::moe_lm::{load_dense, load_routed, tied_output};
use crate::ops::rms_norm_weighted;
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling};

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
    Attn(Projections<'a>),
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
        let n_kv = per_layer_array(set, &kv_key, n_layer)?.ok_or_else(|| {
            ModelError::Unsupported(format!(
                "{kv_key} must be a per-layer array: a zero marks a Mamba2 layer"
            ))
        })?;
        let n_head_kv = one_kv_count(&n_kv)?;
        let head_dim = match opt_u(set, &p("attention.key_length"))? {
            Some(k) => k,
            None => n_embd.checked_div(n_head).unwrap_or(0),
        };
        let rope = matches!(
            set.get(&p("rope.scaling.finetuned")),
            None | Some(Value::Bool(true))
        );
        let n_rot = opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim);
        let shape = Mamba2Shape::read(set, &p)?;
        let any_mamba = n_kv.contains(&0);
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
            rope_base: f_or(set, &p("rope.freq_base"), 10_000.0)?,
            n_rot,
            rope,
            attention_scale: f_or(set, &p("attention.scale"), 0.0)?,
            embedding_scale: f_or(set, &p("embedding_scale"), 0.0)?,
            residual_scale: f_or(set, &p("residual_scale"), 0.0)?,
            logit_scale: f_or(set, &p("logit_scale"), 0.0)?,
            n_expert,
            n_expert_used: if n_expert > 0 {
                key_u(set, &p("expert_used_count"))?
            } else {
                0
            },
            expert_weights_scale: f_or(set, &p("expert_weights_scale"), 0.0)?,
            n_ff: key_u(set, &p("feed_forward_length"))?,
            n_ff_shexp: opt_u(set, &p("expert_shared_feed_forward_length"))?.unwrap_or(0),
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate(any_mamba)?;
        let e = n_embd;
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let mut layers = Vec::with_capacity(n_layer);
        for (il, &kvh) in n_kv.iter().enumerate() {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if kvh == 0 {
                Mixer::Mamba(Box::new(Mamba2Weights::load(set, &t, &shape, e)?))
            } else {
                let dims = (n_head, n_head_kv, head_dim);
                Mixer::Attn(Projections::load(set, ARCH, il, e, dims)?)
            };
            let ffn = if n_expert > 0 {
                Ffn::Moe {
                    routed: load_routed(set, &t, e, hp.n_ff, n_expert)?,
                    shared: (hp.n_ff_shexp > 0)
                        .then(|| load_dense(set, &t, "_shexp", e, hp.n_ff_shexp))
                        .transpose()?,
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

    set_rope_scaling_fn! {
    /// Replaces the rope scaling (before any token runs).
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
                    Mixer::Attn(_) => LayerState::Attn(KvCache::new(kv)),
                })
                .collect(),
        }
    }

    /// A fresh sequence state with full-precision KV.
    #[must_use]
    pub fn new_state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }

    seq_surface!(
        tok = tok_embd,
        norm = output_norm,
        out = output,
        embed_mul = embedding_scale,
        logit_scale = logit_scale
    );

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

    /// The feed-forward of layer `il` for the `t` normed token rows of `xs`: softmax over the experts, the best `n_expert_used`, weights
    /// renormalised (llama.cpp `build_moe_ffn`). One token keeps its own path, which picks the parallelism by the experts' size.
    fn ffn(&self, il: usize, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        match &self.layers[il].ffn {
            Ffn::Dense(d) => d.rows(xs, t, 0.0),
            Ffn::Moe { routed, shared } => {
                let mut out = vec![0f32; xs.len()];
                let (used, no) = (hp.n_expert_used, &mut |_, _| {});
                if t == 1 {
                    let _ =
                        moe_forward_routed_with(routed, xs, used, true, &mut out, &mut |_, _| {});
                } else {
                    moe_forward_batch_routed_probed_with(routed, xs, t, used, true, &mut out, no);
                }
                if hp.expert_weights_scale != 0.0 && hp.expert_weights_scale != 1.0 {
                    out.iter_mut().for_each(|v| *v *= hp.expert_weights_scale);
                }
                if let Some(s) = shared {
                    let sh = s.rows(xs, t, 0.0);
                    out.iter_mut().zip(&sh).for_each(|(o, v)| *o += v);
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
                (Mixer::Attn(a), LayerState::Attn(c)) => (pos0..)
                    .zip(cur.chunks(e))
                    .flat_map(|(pos, cr)| {
                        let rope = hp.rope.then_some((hp.n_rot, pos, &self.rope_scaling));
                        a.attend_hybrid(c, cr, hp.attention_scale, rope)
                    })
                    .collect(),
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
            let mut f = self.ffn(il, &normed, t);
            if hp.residual_scale != 0.0 {
                f.iter_mut().for_each(|v| *v *= hp.residual_scale);
            }
            xs = f.iter().zip(&ffn_inp).map(|(a, r)| a + r).collect();
            ensure_finite(&xs, il, "layer output")?;
        }
        Ok(xs)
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
        reject_zero(&fields)?;
        check_head_kv(self.n_head, self.n_head_kv)?;
        if self.n_head_kv > 0 {
            dim_mul(
                "attention.head_count * attention.key_length",
                self.n_head,
                self.head_dim,
            )?;
        }
        check_expert_used(self.n_expert_used, self.n_expert)?;
        if self.rope && self.n_head_kv > 0 {
            check_rope_dim(self.n_rot, self.head_dim)?;
        }
        check_positive(self.eps, self.rope_base)?;
        let _ = any_mamba;
        Ok(())
    }
}
