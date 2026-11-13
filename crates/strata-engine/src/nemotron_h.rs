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

use rayon::prelude::*;
use strata_gguf::{GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::granitehybrid::gqa_attend;
use crate::linear::Matrix;
use crate::mamba2::{Mamba2Shape, Mamba2Weights};
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{ExpertSet, top_k};
use crate::moe_lm::tied_output;
use crate::ops::{rms_norm_weighted, sigmoid};
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling, rope_text_interleaved_scaling};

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
    Attn {
        q: Matrix<'a>,
        k: Matrix<'a>,
        v: Matrix<'a>,
        o: Matrix<'a>,
    },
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

fn per_layer(set: &GgufSet, key: &str, n: usize) -> Result<Vec<usize>, ModelError> {
    match set.get(key) {
        Some(Value::Array(a)) => {
            let v: Option<Vec<usize>> = a
                .iter()
                .map(|x| match x {
                    Value::U32(v) => Some(*v as usize),
                    Value::I32(v) => usize::try_from(*v).ok(),
                    Value::U64(v) => Some(*v as usize),
                    _ => None,
                })
                .collect();
            let v = v.ok_or_else(|| ModelError::Key(key.to_owned()))?;
            if v.len() < n {
                return Err(ModelError::Key(key.to_owned()));
            }
            Ok(v[..n].to_vec())
        }
        Some(_) => {
            let x = set
                .get_u64(key)
                .ok_or_else(|| ModelError::Key(key.to_owned()))? as usize;
            Ok(vec![x; n])
        }
        None => Err(ModelError::Key(key.to_owned())),
    }
}

fn relu_sq(v: &mut [f32]) {
    for x in v.iter_mut() {
        let r = x.max(0.0);
        *x = r * r;
    }
}

fn relu_ffn(f: &ReluFfn<'_>, x: &[f32]) -> Vec<f32> {
    let mut h = vec![0f32; f.up.rows];
    f.up.matvec(x, &mut h);
    relu_sq(&mut h);
    let mut out = vec![0f32; f.down.rows];
    f.down.matvec(&h, &mut out);
    out
}

/// Prompt tokens per chunk of the batched forward.
const BATCH_CHUNK: usize = 64;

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
        let n_all = key_u(set, &p("block_count"))?;
        check_layer_count(n_all)?;
        let nextn = opt_u(set, &p("nextn_predict_layers"))?.unwrap_or(0);
        let n_layer = if nextn > 0
            && nextn < n_all
            && set
                .tensor_info(&format!("blk.{}.nextn.eh_proj.weight", n_all - nextn))
                .is_some()
        {
            n_all - nextn
        } else {
            n_all
        };
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let n_kv = per_layer(set, &p("attention.head_count_kv"), n_layer)?;
        let n_ff = per_layer(set, &p("feed_forward_length"), n_layer)?;
        let n_head_kv = n_kv.iter().copied().find(|&v| v > 0).unwrap_or(0);
        if n_kv.iter().any(|&v| v != 0 && v != n_head_kv) {
            return Err(ModelError::Unsupported(
                "attention layers with different key/value head counts are not implemented".into(),
            ));
        }
        let head_dim = match opt_u(set, &p("attention.key_length"))? {
            Some(k) => k,
            None => n_embd.checked_div(n_head).unwrap_or(0),
        };
        let shape = Mamba2Shape {
            d_conv: key_u(set, &p("ssm.conv_kernel"))?,
            d_inner: key_u(set, &p("ssm.inner_size"))?,
            d_state: key_u(set, &p("ssm.state_size"))?,
            n_head: key_u(set, &p("ssm.time_step_rank"))?,
            n_group: key_u(set, &p("ssm.group_count"))?,
        };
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
            rope_base: if set.get(&p("rope.freq_base")).is_some() {
                key_f(set, &p("rope.freq_base"))?
            } else {
                10_000.0
            },
            n_rot: opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim),
            rope: matches!(
                set.get(&p("rope.scaling.finetuned")),
                None | Some(Value::Bool(true))
            ),
            attention_scale: if set.get(&p("attention.scale")).is_some() {
                key_f(set, &p("attention.scale"))?
            } else {
                0.0
            },
            n_expert,
            n_expert_used: opt_u(set, &p("expert_used_count"))?.unwrap_or(0),
            n_ff_exp: opt_u(set, &p("expert_feed_forward_length"))?.unwrap_or(0),
            n_ff_shexp: opt_u(set, &p("expert_shared_feed_forward_length"))?.unwrap_or(0),
            moe_latent: opt_u(set, &p("moe_latent_size"))?.unwrap_or(0),
            weights_norm: matches!(set.get(&p("expert_weights_norm")), Some(Value::Bool(true))),
            weights_scale: if set.get(&p("expert_weights_scale")).is_some() {
                key_f(set, &p("expert_weights_scale"))?
            } else {
                0.0
            },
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
                for bias in [
                    "attn_q.bias",
                    "attn_k.bias",
                    "attn_v.bias",
                    "attn_output.bias",
                ] {
                    if set.tensor_info(&t(bias)).is_some() {
                        return Err(ModelError::Unsupported(format!(
                            "tensor blk.{il}.{bias}: attention biases are not implemented for nemotron_h_moe"
                        )));
                    }
                }
                Block::Attn {
                    q: matrix(set, &t("attn_q.weight"), e, n_head * head_dim)?,
                    k: matrix(set, &t("attn_k.weight"), e, n_head_kv * head_dim)?,
                    v: matrix(set, &t("attn_v.weight"), e, n_head_kv * head_dim)?,
                    o: matrix(set, &t("attn_output.weight"), n_head * head_dim, e)?,
                }
            } else if n_ff[il] == 0 {
                let cd = shape.conv_dim();
                Block::Mamba(Box::new(Mamba2Weights {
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
            Block::Attn { .. } => BlockKind::Attn,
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
        matches!(self.layers[il].block, Block::Attn { .. })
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

    fn moe(&self, m: &MoeBlock<'_>, x: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let mut logits = vec![0f32; hp.n_expert];
        m.router.matvec(x, &mut logits);
        let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let sel_scores: Vec<f32> = probs
            .iter()
            .zip(&m.select_bias)
            .map(|(p, b)| p + b)
            .collect();
        let sel = top_k(&sel_scores, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
        if hp.weights_norm {
            let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
            weights.iter_mut().for_each(|w| *w /= sum);
        }
        if hp.weights_scale != 0.0 && hp.weights_scale != 1.0 {
            weights.iter_mut().for_each(|w| *w *= hp.weights_scale);
        }
        // the experts read the latent projection of the input when the model has one
        let lat = match &m.latent_down {
            Some(d) => {
                let mut o = vec![0f32; d.rows];
                d.matvec(x, &mut o);
                o
            }
            None => x.to_vec(),
        };
        let runs: Vec<Vec<f32>> = sel
            .par_iter()
            .map(|&ex| {
                let (up, down) = (m.up.get(ex), m.down.get(ex));
                let mut h = vec![0f32; up.rows];
                up.matvec(&lat, &mut h);
                relu_sq(&mut h);
                let mut o = vec![0f32; down.rows];
                down.matvec(&h, &mut o);
                o
            })
            .collect();
        let mut out = vec![0f32; lat.len()];
        for (slot, run) in runs.iter().enumerate() {
            for (o, &t) in out.iter_mut().zip(run) {
                if slot == 0 {
                    *o = t * weights[slot];
                } else {
                    *o += t * weights[slot];
                }
            }
        }
        if let Some(u) = &m.latent_up {
            let mut o = vec![0f32; u.rows];
            u.matvec(&out, &mut o);
            out = o;
        }
        let shared = relu_ffn(&m.shared, x);
        out.iter().zip(&shared).map(|(a, b)| a + b).collect()
    }

    /// One token through the block of layer `il` (the mixer, attention or feed-forward behind the pre-norm, before the residual).
    fn block_token(&self, il: usize, state: &mut LayerState, cur: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        match (&layer.block, state) {
            (Block::Mamba(w), LayerState::Linear(s)) => w.token(&self.shape, s, cur, hp.eps),
            (Block::Attn { q, k, v, o }, LayerState::Attn(c)) => {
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
                let att = gqa_attend(c, &qv, &kv_, &vv, (nh, nkv, hd), scale);
                let mut res = vec![0f32; hp.n_embd];
                o.matvec(&att, &mut res);
                res
            }
            (Block::Dense(f), _) => relu_ffn(f, cur),
            (Block::Moe(m), _) => self.moe(m, cur),
            _ => unreachable!("the state kind always matches the layer kind"),
        }
    }

    /// The MoE block for the `t` token rows of `xs` at once: the arithmetic of [`Self::moe`] per token (routing, expert weights, the order of the
    /// weighted sum), with the router, the latent projections, the shared expert and every routed expert applied to all the tokens that need them
    /// through `matmul`, so each weight row is read once per chunk and every result is bit-identical to the one-token path.
    fn moe_batch(&self, m: &MoeBlock<'_>, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let e = hp.n_embd;
        let mut logits = vec![0f32; t * hp.n_expert];
        m.router.matmul(xs, t, &mut logits);
        let mut sel_all: Vec<Vec<usize>> = Vec::with_capacity(t);
        let mut wts_all: Vec<Vec<f32>> = Vec::with_capacity(t);
        for lg in logits.chunks(hp.n_expert) {
            let probs: Vec<f32> = lg.iter().map(|&v| sigmoid(v)).collect();
            let sel_scores: Vec<f32> = probs
                .iter()
                .zip(&m.select_bias)
                .map(|(p, b)| p + b)
                .collect();
            let sel = top_k(&sel_scores, hp.n_expert_used);
            let mut weights: Vec<f32> = sel.iter().map(|&x| probs[x]).collect();
            if hp.weights_norm {
                let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
                weights.iter_mut().for_each(|w| *w /= sum);
            }
            if hp.weights_scale != 0.0 && hp.weights_scale != 1.0 {
                weights.iter_mut().for_each(|w| *w *= hp.weights_scale);
            }
            sel_all.push(sel);
            wts_all.push(weights);
        }
        // the experts read the latent projection of the input when the model has one
        let (lat, lw) = match &m.latent_down {
            Some(d) => {
                let mut o = vec![0f32; t * d.rows];
                d.matmul(xs, t, &mut o);
                (o, d.rows)
            }
            None => (xs.to_vec(), e),
        };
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
                .flat_map(|&(ti, _)| lat[ti * lw..(ti + 1) * lw].iter().copied())
                .collect();
            let (up, down) = (m.up.get(ex), m.down.get(ex));
            let mut h = vec![0f32; n * up.rows];
            up.matmul(&gather, n, &mut h);
            relu_sq(&mut h);
            let mut o = vec![0f32; n * down.rows];
            down.matmul(&h, n, &mut o);
            for (k, &(ti, slot)) in items.iter().enumerate() {
                results[ti][slot] = o[k * down.rows..(k + 1) * down.rows].to_vec();
            }
        }
        let mut out = vec![0f32; t * lw];
        for ti in 0..t {
            let o = &mut out[ti * lw..(ti + 1) * lw];
            for (slot, res) in results[ti].iter().enumerate() {
                for (ov, &v) in o.iter_mut().zip(res) {
                    if slot == 0 {
                        *ov = v * wts_all[ti][slot];
                    } else {
                        *ov += v * wts_all[ti][slot];
                    }
                }
            }
        }
        if let Some(u) = &m.latent_up {
            let mut o = vec![0f32; t * u.rows];
            u.matmul(&out, t, &mut o);
            out = o;
        }
        // the shared expert
        let mut h = vec![0f32; t * m.shared.up.rows];
        m.shared.up.matmul(xs, t, &mut h);
        relu_sq(&mut h);
        let mut shared = vec![0f32; t * m.shared.down.rows];
        m.shared.down.matmul(&h, t, &mut shared);
        out.iter().zip(&shared).map(|(a, b)| a + b).collect()
    }

    /// Runs the layers in `range` on the `t` hidden vectors of `xs` (the tokens at positions `pos0 .. pos0 + t`): layer by layer, which gives the
    /// one-token path's result bit for bit because a layer's state only depends on earlier tokens at that layer. The MoE blocks run batched
    /// ([`Self::moe_batch`]); the recurrent and attention blocks take the tokens in order.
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
                (Block::Moe(m), _) => self.moe_batch(m, &cur, t),
                (Block::Mamba(w), LayerState::Linear(s)) => {
                    w.tokens(&self.shape, s, &cur, t, hp.eps)
                }
                _ => {
                    let mut o = Vec::with_capacity(t * e);
                    for (i, c) in cur.chunks(e).enumerate() {
                        o.extend(self.block_token(il, &mut st.layers[il], c, pos0 + i as u32));
                    }
                    o
                }
            };
            xs = out.iter().zip(&xs).map(|(a, r)| a + r).collect();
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
            rms_norm_weighted(&x, &layer.norm, hp.eps, &mut cur);
            let out = self.block_token(il, &mut st.layers[il], &cur, pos);
            x = out.iter().zip(&x).map(|(a, r)| a + r).collect();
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
        // all but the last token in chunks (layer by layer, the MoE blocks batched), the last one for its logits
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
        if n_kv.iter().zip(n_ff).any(|(&k, &f)| k > 0 && f > 0) {
            return Err(ModelError::Unsupported(
                "a layer with both key/value heads and a feed-forward width is not a nemotron_h block".into(),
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
        Ok(())
    }
}
