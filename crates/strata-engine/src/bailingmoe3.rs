//! The `bailingmoe3` model (Ling-3.0, spec S17-R010): a hybrid stack of Kimi Delta Attention layers and MLA layers with a
//! DeepSeek-style routed MoE.
//!
//! The layers whose `attention.head_count_kv` entry is 0 are KDA layers (a recurrent mixer: three projections each through
//! their own causal depthwise convolution and SiLU, L2-normalised query and key, a per-key-channel decay gate, a delta-rule
//! state update, a gated and normalised output); the others are absorbed multi-head latent attention with a per-head
//! sigmoid output gate. The feed-forward of every layer past the leading dense block is a sigmoid-routed MoE (selection by
//! group, a bias on the selection scores, normalised and scaled weights) plus one shared expert.
//!
//! Reference: llama.cpp `src/models/bailingmoe3.cpp` and the gated delta net kernel (`kda` branch) (MIT, see
//! `THIRD_PARTY_NOTICES.md`); the graph is re-derived from the spec, not copied. CPU engine only. The next-token
//! prediction block of a file that carries one is not run.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::ops::Range;

use rayon::prelude::*;
use strata_gguf::{GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::deltanet::{LinearShape, LinearState, conv_step, kda_step};
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_add, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{DenseFfn, ExpertSet, top_k};
use crate::ops::{rms_norm_weighted, sigmoid, silu_mul, softmax};
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling, rope_text_interleaved_scaling};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "bailingmoe3";

/// Hyperparameters of a `bailingmoe3` model.
#[derive(Debug, Clone, PartialEq)]
pub struct BailingHparams {
    /// Layers (a next-token-prediction block is not counted).
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Heads (the KDA heads and the MLA query heads).
    pub n_head: usize,
    /// KDA head width (`kda.head_dim`); the KDA inner width is `n_head * head_dim`.
    pub head_dim: usize,
    /// KDA convolution width.
    pub d_conv: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// RoPE base.
    pub rope_base: f32,
    /// MLA rotated width (`rope.dimension_count`).
    pub rope: usize,
    /// MLA query/key width without the rotated part.
    pub nope: usize,
    /// MLA value width.
    pub v_dim: usize,
    /// MLA latent width.
    pub kv_lora: usize,
    /// MLA query latent width (0: a direct query projection).
    pub q_lora: usize,
    /// Routed experts.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Expert groups the selection narrows to first (1: no groups).
    pub n_groups: usize,
    /// Groups kept.
    pub n_group_used: usize,
    /// Sigmoid scores (true) or softmax (false).
    pub sigmoid_gating: bool,
    /// The selected weights are divided by their sum.
    pub weights_norm: bool,
    /// Factor on the selected weights.
    pub weights_scale: f32,
    /// Dense FFN width of the leading dense layers.
    pub n_ff: usize,
    /// Routed expert FFN width.
    pub n_ff_exp: usize,
    /// Shared expert FFN width.
    pub n_ff_shexp: usize,
    /// Leading layers with a dense FFN.
    pub n_dense_lead: usize,
    /// The KDA gate's scale: `g = bound * sigmoid(..)` (negative).
    pub gate_lower_bound: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

enum Mixer<'a> {
    Kda {
        wq: Matrix<'a>,
        wk: Matrix<'a>,
        wv: Matrix<'a>,
        /// The three convolution kernels `[q | k | v]`, `kernel` taps per channel.
        conv_w: Vec<f32>,
        f_a: Matrix<'a>,
        dt_b: Vec<f32>,
        /// `ssm_a`, one value per head.
        a: Vec<f32>,
        beta: Matrix<'a>,
        g_a: Matrix<'a>,
        o_norm: Vec<f32>,
        wo: Matrix<'a>,
    },
    Mla {
        q_a: Option<(Matrix<'a>, Vec<f32>, Matrix<'a>)>,
        wq: Option<Matrix<'a>>,
        wkv_a: Matrix<'a>,
        kv_a_norm: Vec<f32>,
        /// `[nope -> kv_lora]` per head.
        wk_b: ExpertSet<'a>,
        /// `[kv_lora -> v_dim]` per head.
        wv_b: ExpertSet<'a>,
        gate: Matrix<'a>,
        wo: Matrix<'a>,
    },
}

enum Ffn<'a> {
    Dense(DenseFfn<'a>),
    Moe(Box<MoeLayer<'a>>),
}

struct MoeLayer<'a> {
    router: Matrix<'a>,
    select_bias: Vec<f32>,
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    shared: DenseFfn<'a>,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    mixer: Mixer<'a>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
}

/// A loaded `bailingmoe3` model borrowing the GGUF mapping.
pub struct BailingMoe3<'a> {
    /// Hyperparameters.
    pub hp: BailingHparams,
    shape: LinearShape,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    rope_scaling: RopeScaling,
}

fn per_layer_ints(set: &GgufSet, key: &str, n: usize) -> Result<Vec<usize>, ModelError> {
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
        _ => Err(ModelError::Unsupported(format!(
            "{key} must be a per-layer array: it marks the delta-attention layers (0) and the MLA layers"
        ))),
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

fn swiglu_seq(gate: &Matrix<'_>, up: &Matrix<'_>, down: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
    let mut g = vec![0f32; gate.rows];
    let mut u = vec![0f32; up.rows];
    gate.matvec_seq(x, &mut g);
    up.matvec_seq(x, &mut u);
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; down.rows];
    down.matvec_seq(&g, &mut out);
    out
}

impl<'a> BailingMoe3<'a> {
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
        // a next-token-prediction block makes `block_count` larger than the trunk (kept only when its tensors are present)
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
        let head_dim = key_u(set, &p("kda.head_dim"))?;
        let d_conv = key_u(set, &p("ssm.conv_kernel"))?;
        let rope = key_u(set, &p("rope.dimension_count"))?;
        let k_mla = key_u(set, &p("attention.key_length_mla"))?;
        let v_dim = key_u(set, &p("attention.value_length_mla"))?;
        let kv_lora = key_u(set, &p("attention.kv_lora_rank"))?;
        let q_lora = opt_u(set, &p("attention.q_lora_rank"))?.unwrap_or(0);
        if k_mla <= rope {
            return Err(ModelError::Hparam(format!(
                "attention.key_length_mla ({k_mla}) must exceed rope.dimension_count ({rope})"
            )));
        }
        if !matches!(set.get(&p("kda.safe_gate")), None | Some(Value::Bool(true))) {
            return Err(ModelError::Unsupported(
                "kda.safe_gate = false is not implemented".into(),
            ));
        }
        let gate_lower_bound = key_f(set, &p("kda.gate_lower_bound"))?;
        if gate_lower_bound >= 0.0 {
            return Err(ModelError::Hparam(
                "kda.gate_lower_bound must be negative".into(),
            ));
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
        let n_ff_exp = key_u(set, &p("expert_feed_forward_length"))?;
        let n_expert_shared = opt_u(set, &p("expert_shared_count"))?.unwrap_or(1);
        let n_ff_shexp = match opt_u(set, &p("expert_shared_feed_forward_length"))? {
            Some(n) => n,
            None => dim_mul(
                "expert_feed_forward_length * expert_shared_count",
                n_ff_exp,
                n_expert_shared.max(1),
            )?,
        };
        let gating = key_u(set, &p("expert_gating_func"))?;
        if gating != 1 && gating != 2 {
            return Err(ModelError::Unsupported(format!(
                "expert_gating_func {gating}: only softmax (1) and sigmoid (2) are implemented"
            )));
        }
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = BailingHparams {
            n_layer,
            n_embd,
            n_head,
            head_dim,
            d_conv,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            rope_base: key_f(set, &p("rope.freq_base"))?,
            rope,
            nope: k_mla - rope,
            v_dim,
            kv_lora,
            q_lora,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used: key_u(set, &p("expert_used_count"))?,
            n_groups: opt_u(set, &p("expert_group_count"))?.unwrap_or(1),
            n_group_used: opt_u(set, &p("expert_group_used_count"))?.unwrap_or(1),
            sigmoid_gating: gating == 2,
            weights_norm: matches!(set.get(&p("expert_weights_norm")), Some(Value::Bool(true))),
            weights_scale: if set.get(&p("expert_weights_scale")).is_some() {
                key_f(set, &p("expert_weights_scale"))?
            } else {
                1.0
            },
            n_ff: opt_u(set, &p("feed_forward_length"))?.unwrap_or(0),
            n_ff_exp,
            n_ff_shexp,
            n_dense_lead: opt_u(set, &p("leading_dense_block_count"))?.unwrap_or(0),
            gate_lower_bound,
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        let n_kv = per_layer_ints(set, &p("attention.head_count_kv"), n_layer)?;
        let shape = LinearShape {
            conv_kernel: d_conv,
            head_dim,
            n_k_heads: n_head,
            n_v_heads: n_head,
        };
        let d_inner = shape.value_dim();
        let e = n_embd;
        let (nh, nope, rp, kl, vd) = (n_head, hp.nope, rope, kv_lora, v_dim);
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = if set.tensor_info("output.weight").is_some() {
            matrix(set, "output.weight", e, hp.n_vocab)?
        } else {
            tok_embd
        };
        let mut layers = Vec::with_capacity(n_layer);
        for (il, &kv_heads) in n_kv.iter().enumerate() {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if kv_heads == 0 {
                let mut conv_w = Vec::with_capacity(3 * d_inner * d_conv);
                for n in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                    conv_w.extend(f32_tensor(
                        set,
                        &t(&format!("{n}.weight")),
                        d_inner * d_conv,
                    )?);
                }
                Mixer::Kda {
                    wq: matrix(set, &t("attn_q.weight"), e, d_inner)?,
                    wk: matrix(set, &t("attn_k.weight"), e, d_inner)?,
                    wv: matrix(set, &t("attn_v.weight"), e, d_inner)?,
                    conv_w,
                    f_a: matrix(set, &t("ssm_f_a.weight"), e, d_inner)?,
                    dt_b: f32_tensor(set, &t("ssm_dt.bias"), d_inner)?,
                    a: f32_tensor(set, &t("ssm_a"), n_head)?,
                    beta: matrix(set, &t("ssm_beta.weight"), e, n_head)?,
                    g_a: matrix(set, &t("ssm_g_a.weight"), e, d_inner)?,
                    o_norm: f32_tensor(set, &t("ssm_norm.weight"), head_dim)?,
                    wo: matrix(set, &t("attn_output.weight"), d_inner, e)?,
                }
            } else {
                let (q_a, wq) = if q_lora > 0 {
                    (
                        Some((
                            matrix(set, &t("attn_q_a.weight"), e, q_lora)?,
                            f32_tensor(set, &t("attn_q_a_norm.weight"), q_lora)?,
                            matrix(set, &t("attn_q_b.weight"), q_lora, nh * (nope + rp))?,
                        )),
                        None,
                    )
                } else {
                    (
                        None,
                        Some(matrix(set, &t("attn_q.weight"), e, nh * (nope + rp))?),
                    )
                };
                Mixer::Mla {
                    q_a,
                    wq,
                    wkv_a: matrix(set, &t("attn_kv_a_mqa.weight"), e, kl + rp)?,
                    kv_a_norm: f32_tensor(set, &t("attn_kv_a_norm.weight"), kl)?,
                    wk_b: experts(set, &t("attn_k_b.weight"), nope, kl, nh)?,
                    wv_b: experts(set, &t("attn_v_b.weight"), kl, vd, nh)?,
                    gate: matrix(set, &t("attn_gate.weight"), e, nh)?,
                    wo: matrix(set, &t("attn_output.weight"), nh * vd, e)?,
                }
            };
            let ffn = if il < hp.n_dense_lead {
                Ffn::Dense(DenseFfn {
                    gate: matrix(set, &t("ffn_gate.weight"), e, hp.n_ff)?,
                    up: matrix(set, &t("ffn_up.weight"), e, hp.n_ff)?,
                    down: matrix(set, &t("ffn_down.weight"), hp.n_ff, e)?,
                })
            } else {
                Ffn::Moe(Box::new(MoeLayer {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, hp.n_expert)?,
                    select_bias: f32_tensor(set, &t("exp_probs_b.bias"), hp.n_expert)?,
                    gate: experts(set, &t("ffn_gate_exps.weight"), e, hp.n_ff_exp, hp.n_expert)?,
                    up: experts(set, &t("ffn_up_exps.weight"), e, hp.n_ff_exp, hp.n_expert)?,
                    down: experts(set, &t("ffn_down_exps.weight"), hp.n_ff_exp, e, hp.n_expert)?,
                    shared: DenseFfn {
                        gate: matrix(set, &t("ffn_gate_shexp.weight"), e, hp.n_ff_shexp)?,
                        up: matrix(set, &t("ffn_up_shexp.weight"), e, hp.n_ff_shexp)?,
                        down: matrix(set, &t("ffn_down_shexp.weight"), hp.n_ff_shexp, e)?,
                    },
                }))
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

    /// The width of one MLA cache row: the latent and the rotated key part.
    #[must_use]
    pub fn cache_row_width(&self) -> usize {
        self.hp.kv_lora + self.hp.rope
    }

    /// The KDA convolution and state shape, for a device engine.
    #[must_use]
    pub fn linear_shape(&self) -> LinearShape {
        self.shape
    }

    /// Is layer `il` a delta-attention layer (otherwise MLA)?
    #[must_use]
    pub fn is_kda(&self, il: usize) -> bool {
        matches!(self.layers[il].mixer, Mixer::Kda { .. })
    }

    /// A fresh sequence state: recurrent state for the delta-attention layers, a KV cache of latent rows for the MLA ones.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: self
                .layers
                .iter()
                .map(|l| match l.mixer {
                    Mixer::Kda { .. } => LayerState::Linear(self.shape.new_state()),
                    Mixer::Mla { .. } => LayerState::Attn(KvCache::new(kv)),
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

    /// The delta-attention mixer of one token (`cur` is the normed input); updates the layer's recurrent state.
    fn kda_token(&self, il: usize, st: &mut LinearState, cur: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Kda {
            wq,
            wk,
            wv,
            conv_w,
            f_a,
            dt_b,
            a,
            beta,
            g_a,
            o_norm,
            wo,
        } = &self.layers[il].mixer
        else {
            unreachable!("kda_token on an MLA layer")
        };
        let (di, dk) = (self.shape.value_dim(), hp.head_dim);
        let mut qkv = vec![0f32; 3 * di];
        let (q, rest) = qkv.split_at_mut(di);
        let (k, v) = rest.split_at_mut(di);
        Matrix::matvec_group(&mut [(wq, q), (wk, k), (wv, v)], cur);
        let mut conv_out = vec![0f32; 3 * di];
        conv_step(&self.shape, st, &qkv, conv_w, &mut conv_out);
        // the log decay of every key channel: bound * sigmoid((f_a x + dt_b) * a_head)
        let mut g = vec![0f32; di];
        f_a.matvec(cur, &mut g);
        for (i, gv) in g.iter_mut().enumerate() {
            *gv = hp.gate_lower_bound * sigmoid((*gv + dt_b[i]) * a[i / dk]);
        }
        let mut b = vec![0f32; hp.n_head];
        beta.matvec(cur, &mut b);
        b.iter_mut().for_each(|x| *x = sigmoid(*x));
        let mut out = vec![0f32; di];
        kda_step(&self.shape, st, &conv_out, &g, &b, hp.eps, &mut out);
        // output: per-head RMS norm, times sigmoid of the output gate projection
        let mut og = vec![0f32; di];
        g_a.matvec(cur, &mut og);
        let mut normed = vec![0f32; di];
        for h in 0..hp.n_head {
            rms_norm_weighted(
                &out[h * dk..(h + 1) * dk],
                o_norm,
                hp.eps,
                &mut normed[h * dk..(h + 1) * dk],
            );
        }
        for (n, &o) in normed.iter_mut().zip(&og) {
            *n *= sigmoid(o);
        }
        let mut res = vec![0f32; hp.n_embd];
        wo.matvec(&normed, &mut res);
        res
    }

    /// The MLA mixer of one token (`cur` is the normed input): appends the latent row to the layer's cache.
    fn mla_token(&self, il: usize, cache: &mut KvCache, cur: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Mla {
            q_a,
            wq,
            wkv_a,
            kv_a_norm,
            wk_b,
            wv_b,
            gate,
            wo,
        } = &self.layers[il].mixer
        else {
            unreachable!("mla_token on a delta-attention layer")
        };
        let (nh, nope, rp, kl, vd) = (hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let kd = nope + rp;
        let mut q = vec![0f32; nh * kd];
        if let Some((wa, norm, wb)) = q_a {
            let mut a = vec![0f32; hp.q_lora];
            wa.matvec(cur, &mut a);
            let mut an = vec![0f32; hp.q_lora];
            rms_norm_weighted(&a, norm, hp.eps, &mut an);
            wb.matvec(&an, &mut q);
        } else if let Some(w) = wq {
            w.matvec(cur, &mut q);
        }
        let mut kv = vec![0f32; kl + rp];
        wkv_a.matvec(cur, &mut kv);
        let (c_raw, k_pe) = kv.split_at_mut(kl);
        rope_text_interleaved_scaling(k_pe, rp, rp, pos, &self.rope_scaling);
        let mut c = vec![0f32; kl];
        rms_norm_weighted(c_raw, kv_a_norm, hp.eps, &mut c);
        // the query per head: absorb the nope part into the latent space, rotate the rope part
        let mut qa = vec![0f32; nh * (kl + rp)];
        for h in 0..nh {
            let qh = &mut q[h * kd..(h + 1) * kd];
            rope_text_interleaved_scaling(&mut qh[nope..], rp, rp, pos, &self.rope_scaling);
            let out = &mut qa[h * (kl + rp)..(h + 1) * (kl + rp)];
            wk_b.get(h).matvec_seq(&qh[..nope], &mut out[..kl]);
            out[kl..].copy_from_slice(&qh[nope..]);
        }
        let w = kl + rp;
        let mut krow = c;
        krow.extend_from_slice(k_pe);
        cache.k.push(&krow, w);
        let n = cache.k.len() / w;
        let scale = 1.0 / ((nope + rp) as f32).sqrt();
        let mut kbuf = vec![0f32; n * w];
        cache.k.read(0, &mut kbuf, w);
        // the values are the latent half of the key rows, transposed once so each dimension is one contiguous run
        let mut vt = vec![0f32; n * kl];
        for p in 0..n {
            for d in 0..kl {
                vt[d * n + p] = kbuf[p * w + d];
            }
        }
        let mut att = vec![0f32; nh * vd];
        att.par_chunks_mut(vd).enumerate().for_each(|(h, out)| {
            let qh = &qa[h * w..(h + 1) * w];
            let mut scores: Vec<f32> = (0..n)
                .map(|p| crate::ops::dot(qh, &kbuf[p * w..(p + 1) * w]) * scale)
                .collect();
            softmax(&mut scores);
            let lat: Vec<f32> = (0..kl)
                .map(|d| crate::ops::dot(&vt[d * n..(d + 1) * n], &scores))
                .collect();
            wv_b.get(h).matvec_seq(&lat, out);
        });
        // a sigmoid gate per head, from the normed layer input
        let mut gl = vec![0f32; nh];
        gate.matvec(cur, &mut gl);
        for (h, chunk) in att.chunks_mut(vd).enumerate() {
            let s = sigmoid(gl[h]);
            chunk.iter_mut().for_each(|v| *v *= s);
        }
        let mut res = vec![0f32; hp.n_embd];
        wo.matvec(&att, &mut res);
        res
    }

    /// The experts and weights selected from the router's logits (llama.cpp `build_moe_ffn`).
    fn route(&self, logits: Vec<f32>, bias: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let hp = &self.hp;
        let probs: Vec<f32> = if hp.sigmoid_gating {
            logits.iter().map(|&v| sigmoid(v)).collect()
        } else {
            let mut p = logits;
            softmax(&mut p);
            p
        };
        let mut sel_scores: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
        if hp.n_groups > 1 {
            let per = hp.n_expert / hp.n_groups;
            // a group's score is the sum of its two best selection scores
            let group_scores: Vec<f32> = (0..hp.n_groups)
                .map(|g| {
                    let top = top_k(&sel_scores[g * per..(g + 1) * per], 2);
                    top.iter().map(|&i| sel_scores[g * per + i]).sum()
                })
                .collect();
            let keep = top_k(&group_scores, hp.n_group_used);
            for g in 0..hp.n_groups {
                if !keep.contains(&g) {
                    sel_scores[g * per..(g + 1) * per]
                        .iter_mut()
                        .for_each(|s| *s = f32::NEG_INFINITY);
                }
            }
        }
        let sel = top_k(&sel_scores, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
        if hp.weights_norm {
            let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
            weights.iter_mut().for_each(|w| *w /= sum);
        }
        if hp.weights_scale != 0.0 && hp.weights_scale != 1.0 {
            weights.iter_mut().for_each(|w| *w *= hp.weights_scale);
        }
        (sel, weights)
    }

    /// Layer `il`'s FFN on the normed input `x`.
    fn ffn(&self, il: usize, x: &[f32]) -> Vec<f32> {
        match &self.layers[il].ffn {
            Ffn::Dense(d) => swiglu(d, x),
            Ffn::Moe(m) => {
                let mut logits = vec![0f32; self.hp.n_expert];
                m.router.matvec(x, &mut logits);
                let (sel, weights) = self.route(logits, &m.select_bias);
                let runs: Vec<Vec<f32>> = sel
                    .par_iter()
                    .map(|&ex| swiglu_seq(&m.gate.get(ex), &m.up.get(ex), &m.down.get(ex), x))
                    .collect();
                let mut out = vec![0f32; self.hp.n_embd];
                for (slot, run) in runs.iter().enumerate() {
                    for (o, &t) in out.iter_mut().zip(run) {
                        if slot == 0 {
                            *o = t * weights[slot];
                        } else {
                            *o += t * weights[slot];
                        }
                    }
                }
                let shared = swiglu(&m.shared, x);
                out.iter().zip(&shared).map(|(a, b)| a + b).collect()
            }
        }
    }

    /// Runs the layers in `range` on the hidden vector of the token at position `pos`.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn forward_layers(
        &self,
        st: &mut SeqState,
        mut x: Vec<f32>,
        range: Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        assert_eq!(x.len(), hp.n_embd, "hidden width");
        for il in range {
            let layer = &self.layers[il];
            let mut cur = vec![0f32; hp.n_embd];
            rms_norm_weighted(&x, &layer.attn_norm, hp.eps, &mut cur);
            let mixed = match &mut st.layers[il] {
                LayerState::Linear(s) => self.kda_token(il, s, &cur),
                LayerState::Attn(c) => self.mla_token(il, c, &cur, pos),
                _ => unreachable!("bailingmoe3 states hold recurrent and attention layers only"),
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
    /// [`ModelError::BadToken`] (nothing is consumed); [`ModelError::NonFinite`] (the state must then be discarded or
    /// restored from a checkpoint).
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.forward_layers(st, x, 0..self.hp.n_layer, pos)?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// Runs `tokens` and returns the logits after the last one (token by token: the recurrent layers keep the order).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        let mut last = Vec::new();
        for (i, &t) in tokens.iter().enumerate() {
            if i + 1 == tokens.len() {
                last = self.forward(st, t)?;
            } else {
                let x = self.embed(t)?;
                let pos = st.pos;
                self.forward_layers(st, x, 0..self.hp.n_layer, pos)?;
                st.pos += 1;
            }
        }
        Ok(last)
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

impl BailingHparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph this engine does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        let positive = [
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("kda.head_dim", self.head_dim),
            ("ssm.conv_kernel", self.d_conv),
            ("rope.dimension_count", self.rope),
            ("attention.value_length_mla", self.v_dim),
            ("attention.kv_lora_rank", self.kv_lora),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("expert_feed_forward_length", self.n_ff_exp),
            ("vocabulary size", self.n_vocab),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        if self.d_conv < 2 {
            return Err(ModelError::Hparam(
                "ssm.conv_kernel must be at least 2".into(),
            ));
        }
        if self.n_expert_used > self.n_expert {
            return Err(ModelError::Hparam(
                "expert_used_count exceeds expert_count".into(),
            ));
        }
        if self.n_groups > 1
            && (!self.n_expert.is_multiple_of(self.n_groups)
                || self.n_group_used == 0
                || self.n_group_used > self.n_groups
                || self.n_expert / self.n_groups < 2)
        {
            return Err(ModelError::Hparam(
                "expert_group_count must divide expert_count and expert_group_used_count lie in 1..=group count".into(),
            ));
        }
        if self.n_dense_lead > self.n_layer || (self.n_dense_lead > 0 && self.n_ff == 0) {
            return Err(ModelError::Hparam(
                "leading_dense_block_count needs feed_forward_length and at most block_count layers".into(),
            ));
        }
        // the projection widths the bind multiplies from the metadata
        let kd = dim_add("attention.key_length_mla", self.nope, self.rope)?;
        dim_mul(
            "attention.head_count * attention.key_length_mla",
            self.n_head,
            kd,
        )?;
        dim_mul(
            "attention.head_count * attention.value_length_mla",
            self.n_head,
            self.v_dim,
        )?;
        let kl_rope = dim_add(
            "attention.kv_lora_rank + rope.dimension_count",
            self.kv_lora,
            self.rope,
        )?;
        dim_mul(
            "attention.head_count * (kv_lora_rank + rope.dimension_count)",
            self.n_head,
            kl_rope,
        )?;
        // the bind builds three `d_inner` x `conv_kernel` convolution tensors from the metadata
        let d_inner = dim_mul(
            "kda.head_dim * attention.head_count",
            self.n_head,
            self.head_dim,
        )?;
        let conv_width = dim_mul("the KDA convolution width", d_inner, self.d_conv)?;
        dim_mul("3 * the KDA convolution width", conv_width, 3)?;
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0)
            || !self.rope.is_multiple_of(2)
        {
            return Err(ModelError::Hparam(
                "rms epsilon and rope base must be positive and finite, and the rotated width even"
                    .into(),
            ));
        }
        Ok(())
    }
}
