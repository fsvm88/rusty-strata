//! The `nemotron_h_moe` model (NVIDIA Nemotron-3-Nano and relatives, spec S17-R011): a stack of single-purpose blocks, each a
//! Mamba2 mixer, a grouped-query attention, or a feed-forward network, each added to the residual stream after its own norm.
//!
//! A layer with a key/value head count of 0 and no feed-forward width is a Mamba2 layer ([`crate::mamba2`]); one with
//! key/value heads is attention (no position encoding unless the file asks for rope); one with a feed-forward width is a
//! MoE (sigmoid routing with a selection bias, squared-ReLU experts without a gate, a shared expert, an optional latent
//! projection around the experts) or a dense squared-ReLU FFN. The next-token-prediction block of a file that carries one is
//! not run.
//!
//! Reference: llama.cpp `src/models/nemotron-h.cpp` and `nemotron-h-moe.cpp` (MIT, see `THIRD_PARTY_NOTICES.md`); the graph
//! is re-derived from the spec, not copied. CPU engine only.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use strata_gguf::{GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::gqa::Projections;
use crate::linear::Matrix;
use crate::mamba2::{Mamba2Shape, Mamba2Weights};
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::model_support::{
    check_expert_used, check_head_kv, check_positive, check_rope_dim, f_or, one_kv_count,
    per_layer, reject_zero, seq_surface, set_rope_scaling_fn, trunk_layers,
};
use crate::moe::{ExpertSet, Routing, routed_sum};
use crate::moe_lm::tied_output;
use crate::ops::rms_norm_weighted;
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "nemotron_h_moe";

/// Hyperparameters of a `nemotron_h_moe` model.
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronHparams {
    /// Layers (a next-token-prediction block is not counted).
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
    /// Routed experts.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Routed expert width.
    pub n_ff_exp: usize,
    /// Shared expert width.
    pub n_ff_shexp: usize,
    /// Width of the latent space the experts work in (0: the model width).
    pub moe_latent: usize,
    /// The selected weights are divided by their sum.
    pub weights_norm: bool,
    /// Factor on the selected weights (0 or 1: none).
    pub weights_scale: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

/// What one layer of a `nemotron_h_moe` model is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    /// A Mamba2 mixer.
    Mamba,
    /// Grouped-query attention.
    Attn,
    /// A dense ReLU^2 FFN.
    Dense,
    /// A routed MoE with a shared expert.
    Moe,
}

struct ReluFfn<'a> {
    up: Matrix<'a>,
    down: Matrix<'a>,
}

struct MoeBlock<'a> {
    router: Matrix<'a>,
    select_bias: Vec<f32>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    shared: ReluFfn<'a>,
    latent_down: Option<Matrix<'a>>,
    latent_up: Option<Matrix<'a>>,
}

enum Block<'a> {
    Mamba(Box<Mamba2Weights<'a>>),
    Attn(Projections<'a>),
    Dense(ReluFfn<'a>),
    Moe(Box<MoeBlock<'a>>),
}

struct Layer<'a> {
    norm: Vec<f32>,
    block: Block<'a>,
}

/// A loaded `nemotron_h_moe` model borrowing the GGUF mapping.
pub struct NemotronH<'a> {
    /// Hyperparameters.
    pub hp: NemotronHparams,
    shape: Mamba2Shape,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    rope_scaling: RopeScaling,
}

/// `down(relu(up x)^2)` for the `t` rows of `xs`; `seq` as in [`Matrix::rows`].
fn relu_sq_rows(up: &Matrix<'_>, down: &Matrix<'_>, xs: &[f32], t: usize, seq: bool) -> Vec<f32> {
    let mut h = up.rows(xs, t, seq);
    relu_sq(&mut h);
    down.rows(&h, t, seq)
}

fn relu_sq(v: &mut [f32]) {
    for x in v.iter_mut() {
        let r = x.max(0.0);
        *x = r * r;
    }
}

impl<'a> NemotronH<'a> {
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
        let n_layer = trunk_layers(set, &p)?;
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let n_kv = per_layer(set, &p("attention.head_count_kv"), n_layer)?;
        let n_ff = per_layer(set, &p("feed_forward_length"), n_layer)?;
        let n_head_kv = one_kv_count(&n_kv)?;
        let head_dim = match opt_u(set, &p("attention.key_length"))? {
            Some(k) => k,
            None => n_embd.checked_div(n_head).unwrap_or(0),
        };
        let shape = Mamba2Shape::read(set, &p)?;
        if (0..n_layer).any(|il| n_kv[il] == 0 && n_ff[il] == 0) {
            shape.validate().map_err(ModelError::Hparam)?;
        }
        if opt_u(set, &p("expert_group_count"))?.unwrap_or(1) > 1 {
            return Err(ModelError::Unsupported(
                "expert groups are not implemented for nemotron_h_moe".into(),
            ));
        }
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let n_expert = opt_u(set, &p("expert_count"))?.unwrap_or(0);
        let rms = if set.get(&p("attention.layer_norm_rms_epsilon")).is_some() {
            key_f(set, &p("attention.layer_norm_rms_epsilon"))?
        } else {
            key_f(set, &p("attention.layer_norm_epsilon"))?
        };
        let hp = NemotronHparams {
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            eps: rms,
            rope_base: f_or(set, &p("rope.freq_base"), 10_000.0)?,
            n_rot: opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim),
            rope: matches!(
                set.get(&p("rope.scaling.finetuned")),
                None | Some(Value::Bool(true))
            ),
            attention_scale: f_or(set, &p("attention.scale"), 0.0)?,
            n_expert,
            n_expert_used: opt_u(set, &p("expert_used_count"))?.unwrap_or(0),
            n_ff_exp: opt_u(set, &p("expert_feed_forward_length"))?.unwrap_or(0),
            n_ff_shexp: opt_u(set, &p("expert_shared_feed_forward_length"))?.unwrap_or(0),
            moe_latent: opt_u(set, &p("moe_latent_size"))?.unwrap_or(0),
            weights_norm: matches!(set.get(&p("expert_weights_norm")), Some(Value::Bool(true))),
            weights_scale: f_or(set, &p("expert_weights_scale"), 0.0)?,
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate(&n_kv, &n_ff)?;
        let e = n_embd;
        let moe_e = if hp.moe_latent > 0 { hp.moe_latent } else { e };
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let block = if n_kv[il] > 0 {
                let dims = (n_head, n_head_kv, head_dim);
                Block::Attn(Projections::load(set, ARCH, il, e, dims)?)
            } else if n_ff[il] == 0 {
                Block::Mamba(Box::new(Mamba2Weights::load(set, &t, &shape, e)?))
            } else if set.tensor_info(&t("ffn_gate_inp.weight")).is_some() {
                Block::Moe(Box::new(MoeBlock {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, n_expert)?,
                    select_bias: f32_tensor(set, &t("exp_probs_b.bias"), n_expert)?,
                    up: experts(set, &t("ffn_up_exps.weight"), moe_e, hp.n_ff_exp, n_expert)?,
                    down: experts(
                        set,
                        &t("ffn_down_exps.weight"),
                        hp.n_ff_exp,
                        moe_e,
                        n_expert,
                    )?,
                    shared: ReluFfn {
                        up: matrix(set, &t("ffn_up_shexp.weight"), e, hp.n_ff_shexp)?,
                        down: matrix(set, &t("ffn_down_shexp.weight"), hp.n_ff_shexp, e)?,
                    },
                    latent_down: if hp.moe_latent > 0 {
                        Some(matrix(set, &t("ffn_latent_down.weight"), e, moe_e)?)
                    } else {
                        None
                    },
                    latent_up: if hp.moe_latent > 0 {
                        Some(matrix(set, &t("ffn_latent_up.weight"), moe_e, e)?)
                    } else {
                        None
                    },
                }))
            } else {
                Block::Dense(ReluFfn {
                    up: matrix(set, &t("ffn_up.weight"), e, n_ff[il])?,
                    down: matrix(set, &t("ffn_down.weight"), n_ff[il], e)?,
                })
            };
            layers.push(Layer {
                norm: f32_tensor(set, &t("attn_norm.weight"), e)?,
                block,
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

    /// The Mamba2 shape of the recurrent layers (meaningless when no layer is Mamba2), for a device engine.
    #[must_use]
    pub fn mamba_shape(&self) -> Mamba2Shape {
        self.shape
    }

    /// The kind of layer `il`'s block, for a device engine.
    #[must_use]
    pub fn block_kind(&self, il: usize) -> BlockKind {
        match self.layers[il].block {
            Block::Mamba(_) => BlockKind::Mamba,
            Block::Attn(_) => BlockKind::Attn,
            Block::Dense(_) => BlockKind::Dense,
            Block::Moe(_) => BlockKind::Moe,
        }
    }

    /// Is layer `il` a Mamba2 layer?
    #[must_use]
    pub fn is_mamba(&self, il: usize) -> bool {
        matches!(self.layers[il].block, Block::Mamba(_))
    }

    /// Whether layer `il` is a grouped-query attention layer (its state is a KV cache of `pos` rows).
    #[must_use]
    pub fn is_attention(&self, il: usize) -> bool {
        matches!(self.layers[il].block, Block::Attn(_))
    }

    /// A fresh sequence state: recurrent state for the Mamba2 layers, a KV cache for the attention layers, and an empty
    /// cache (never written) for the feed-forward layers.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: self
                .layers
                .iter()
                .map(|l| match l.block {
                    Block::Mamba(_) => LayerState::Linear(self.shape.new_state()),
                    _ => LayerState::Attn(KvCache::new(kv)),
                })
                .collect(),
        }
    }

    /// A fresh sequence state with full-precision KV.
    #[must_use]
    pub fn new_state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }

    /// The width of one attention KV row.
    #[must_use]
    pub fn kv_row_width(&self) -> usize {
        self.hp.n_head_kv * self.hp.head_dim
    }

    seq_surface!(tok = tok_embd, norm = output_norm, out = output);

    /// The MoE block for the `t` token rows of `xs`: the experts work in the latent space when the model has one, the shared expert
    /// on the input itself.
    fn moe(&self, m: &MoeBlock<'_>, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let routing = Routing {
            sigmoid: true,
            groups: (1, 1),
            used: hp.n_expert_used,
            norm: hp.weights_norm,
            scale: hp.weights_scale,
        };
        let logits = m.router.rows(xs, t, false);
        let routes: Vec<_> = logits
            .chunks(hp.n_expert)
            .map(|lg| routing.route(lg, Some(&m.select_bias)))
            .collect();
        let lat = m.latent_down.as_ref().map(|d| d.rows(xs, t, false));
        let lat = lat.as_deref().unwrap_or(xs);
        let mut out = routed_sum(
            lat,
            &routes,
            hp.n_expert,
            lat.len() / t,
            &|ex, x, n, seq| relu_sq_rows(&m.up.get(ex), &m.down.get(ex), x, n, seq),
        );
        if let Some(u) = &m.latent_up {
            out = u.rows(&out, t, false);
        }
        let shared = relu_sq_rows(&m.shared.up, &m.shared.down, xs, t, false);
        out.iter().zip(&shared).map(|(a, b)| a + b).collect()
    }

    /// Runs the layers in `range` on the `t` hidden vectors of `xs` (the tokens at positions `pos0 .. pos0 + t`): layer by layer, which gives the
    /// one-token path's result bit for bit because a layer's state only depends on earlier tokens at that layer. The attention blocks
    /// take the tokens in order.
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
                rms_norm_weighted(x, &layer.norm, hp.eps, c);
            }
            let out = match (&layer.block, &mut st.layers[il]) {
                (Block::Moe(m), _) => self.moe(m, &cur, t),
                (Block::Dense(f), _) => relu_sq_rows(&f.up, &f.down, &cur, t, false),
                (Block::Mamba(w), LayerState::Linear(s)) => {
                    w.tokens(&self.shape, s, &cur, t, hp.eps)
                }
                (Block::Attn(a), LayerState::Attn(c)) => (pos0..)
                    .zip(cur.chunks(e))
                    .flat_map(|(pos, cr)| {
                        let rope = hp.rope.then_some((hp.n_rot, pos, &self.rope_scaling));
                        a.attend_hybrid(c, cr, hp.attention_scale, rope)
                    })
                    .collect(),
                _ => unreachable!("the state kind always matches the layer kind"),
            };
            xs = out.iter().zip(&xs).map(|(a, r)| a + r).collect();
            ensure_finite(&xs, il, "layer output")?;
        }
        Ok(xs)
    }
}

impl NemotronHparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph this engine does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self, n_kv: &[usize], n_ff: &[usize]) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        let mut fields = vec![
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("vocabulary size", self.n_vocab),
        ];
        if self.n_head_kv > 0 {
            fields.push(("attention.head_count", self.n_head));
            fields.push(("attention.key_length", self.head_dim));
        }
        if n_ff.iter().any(|&v| v > 0) && self.n_expert > 0 {
            fields.push(("expert_used_count", self.n_expert_used));
            fields.push(("expert_feed_forward_length", self.n_ff_exp));
            fields.push(("expert_shared_feed_forward_length", self.n_ff_shexp));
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
        if n_kv.iter().zip(n_ff).any(|(&k, &f)| k > 0 && f > 0) {
            return Err(ModelError::Unsupported(
                "a layer with both key/value heads and a feed-forward width is not a nemotron_h block".into(),
            ));
        }
        if self.rope && self.n_head_kv > 0 {
            check_rope_dim(self.n_rot, self.head_dim)?;
        }
        check_positive(self.eps, self.rope_base)?;
        Ok(())
    }
}
