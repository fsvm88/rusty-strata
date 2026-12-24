//! The `nemochonk` model (Mistral 5 Nano "NemoChonk", ADR 0057, spec S26): three wide residual streams, a gated delta
//! product mixer (GDP, three Householder steps per token) or a sparse multi-query attention with a lightning indexer (no
//! position encoding), then an optional feed-forward block: a dense squared-ReLU FFN or a latent MoE with a shortcut read
//! of the streams.
//!
//! Reference: llama.cpp `src/models/nemochonk.cpp` and the `ggml` lightning-indexer and gated-delta-net kernels (MIT, see
//! `THIRD_PARTY_NOTICES.md`); the graph is re-derived from the spec, not copied. CPU engine only.
#![allow(
    clippy::unreachable,
    reason = "block kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::path::Path;
use std::sync::Mutex;

use rayon::prelude::*;
use strata_gguf::{GgmlType, GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::deltanet::LinearState;
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, ensure_finite, experts, f32_tensor, key_f,
    key_u, matrix,
};
use crate::model_support::{check_expert_used, check_positive, reject_zero, set_rope_scaling_fn};
use crate::moe::{ExpertSet, top_k};
use crate::ops::{axpy, dot, l2_norm, rms_norm_weighted, sigmoid, silu, softmax, softplus};
use crate::prof::{self, Phase};
use crate::qwen3moe::opt_u;
use crate::rope::RopeScaling;
use crate::routetrace::TraceWriter;

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "nemochonk";

/// Squared-ReLU clamp scale (`squared_relu_tanh_clamp_scale` in `params.json`, hard-coded by llama.cpp's loader).
const RELU_CLAMP: f32 = 16.0;
/// Householder steps per token (`gdp.num_householder`, hard-coded by llama.cpp's loader).
const HOUSEHOLDER: usize = 3;
/// L2 epsilon of the GDP queries and keys.
const GDP_L2_EPS: f32 = 1e-6;
/// Smallest weight sum the routed-expert weights are divided by (llama.cpp clamps to the smallest F16 normal).
/// The indexer's key cache holds raw keys only; this ratio marks "no pooled blocks" for the shared [`IndexCache`](crate::qsa::IndexCache)
/// (its consistency rule needs `pooled.len() == raw.len() / dim / ratio * dim`, which is 0 for a ratio no context reaches).
const RAW_ONLY_RATIO: usize = 1 << 30;
const WEIGHT_SUM_FLOOR: f32 = 6.103_515_6e-5;

/// Hyperparameters of a `nemochonk` model.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkHparams {
    /// Blocks (a next-token-prediction block is not counted).
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads of the attention blocks.
    pub n_head: usize,
    /// Key/value width of one attention head.
    pub head_dim: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// LayerNorm epsilon (the indexer's norms).
    pub ln_eps: f32,
    /// Residual streams (`hyper_connection.count`).
    pub n_stream: usize,
    /// Routed experts.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Width of the latent space the routed experts work in.
    pub moe_latent: usize,
    /// The selected weights are divided by their sum.
    pub weights_norm: bool,
    /// Factor on the selected weights (0 or 1: none).
    pub weights_scale: f32,
    /// The selection bias is added to the logits instead of the sigmoid scores (`router_bias_space = logit`).
    pub bias_on_logits: bool,
    /// Indexer heads.
    pub idx_heads: usize,
    /// Indexer head width.
    pub idx_dim: usize,
    /// Positions an attention token may read once the context is longer.
    pub idx_top_k: usize,
    /// GDP heads (`ssm.group_count`).
    pub gdp_heads: usize,
    /// GDP key width per head (`ssm.state_size`).
    pub gdp_dk: usize,
    /// GDP value width per head (`ssm.inner_size / group_count`).
    pub gdp_dv: usize,
    /// GDP convolution kernel.
    pub conv_kernel: usize,
    /// Lower bound of the GDP log decay (`ssm.decay_min`, 0: none).
    pub decay_min: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl NemoChonkHparams {
    /// Channels of the GDP convolution: one query row, and `HOUSEHOLDER` key and value rows.
    #[must_use]
    pub fn conv_dim(&self) -> usize {
        self.gdp_heads * (self.gdp_dk + HOUSEHOLDER * (self.gdp_dk + self.gdp_dv))
    }

    /// Floats of one GDP layer's recurrent state.
    #[must_use]
    pub fn gdp_state_len(&self) -> usize {
        self.gdp_heads * self.gdp_dv * self.gdp_dk
    }

    /// Width of one attention key (or value) row.
    #[must_use]
    pub fn kv_row_width(&self) -> usize {
        self.head_dim
    }

    /// Rejects values that would divide by zero, index out of range, or describe a graph this engine does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] / [`ModelError::Unsupported`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        reject_zero(&[
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.key_length", self.head_dim),
            ("hyper_connection.count", self.n_stream),
            ("attention.indexer.head_count", self.idx_heads),
            ("attention.indexer.key_length", self.idx_dim),
            ("attention.indexer.top_k", self.idx_top_k),
            ("ssm.group_count", self.gdp_heads),
            ("ssm.state_size", self.gdp_dk),
            ("ssm.inner_size", self.gdp_dv),
            ("vocabulary size", self.n_vocab),
        ])?;
        if self.conv_kernel < 2 {
            return Err(ModelError::Hparam(
                "ssm.conv_kernel must be at least 2".into(),
            ));
        }
        if self.n_expert > 0 {
            reject_zero(&[
                ("expert_used_count", self.n_expert_used),
                ("moe_latent_size", self.moe_latent),
            ])?;
            check_expert_used(self.n_expert_used, self.n_expert)?;
        }
        check_positive(self.eps, self.ln_eps)?;
        if self.gdp_dv > self.gdp_dk {
            return Err(ModelError::Unsupported(
                "ssm value width above the key width is not implemented".into(),
            ));
        }
        Ok(())
    }
}

struct Hc<'a> {
    read: Vec<f32>,
    write: Vec<f32>,
    mix: Vec<f32>,
    norm: Vec<f32>,
    _m: std::marker::PhantomData<&'a ()>,
}

struct Gdp<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    gate: Matrix<'a>,
    alpha: Matrix<'a>,
    beta: Matrix<'a>,
    conv: Vec<f32>,
    a: Vec<f32>,
    dt_b: Vec<f32>,
    norm: Vec<f32>,
}

struct Indexer<'a> {
    q_b: Matrix<'a>,
    k: Matrix<'a>,
    proj: Matrix<'a>,
    q_norm: Vec<f32>,
    q_norm_b: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_b: Vec<f32>,
}

struct Mqa<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    idx: Indexer<'a>,
}

enum Mixer<'a> {
    Gdp(Box<Gdp<'a>>),
    Attn(Box<Mqa<'a>>),
}

struct ReluFfn<'a> {
    up: Matrix<'a>,
    down: Matrix<'a>,
}

struct MoeFfn<'a> {
    router: Matrix<'a>,
    select_bias: Vec<f32>,
    latent_down: Matrix<'a>,
    latent_up: Matrix<'a>,
    routed_norm: Vec<f32>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    shared: ReluFfn<'a>,
    /// `hc_moe_read` and `ffn_pre_exp_norm`: the shortcut read of the streams before the mixer's update.
    shortcut: (Vec<f32>, Vec<f32>),
}

enum Ffn<'a> {
    None,
    Dense(ReluFfn<'a>),
    Moe(Box<MoeFfn<'a>>),
}

struct Block<'a> {
    hc_attn: Hc<'a>,
    mixer: Mixer<'a>,
    hc_ffn: Option<Hc<'a>>,
    ffn: Ffn<'a>,
}

/// One dense matrix a device offload can hold.
pub struct DenseTensor {
    /// The tensor name in the file.
    pub name: String,
    /// Output rows.
    pub rows: usize,
    /// Inputs per row.
    pub cols: usize,
}

/// Every `Q8_0` matrix the engine multiplies by: all blocks' and the output head (S27-R006). The routed expert stacks and the
/// embedding table are not in it, nor any vector or `F32` tensor. Sorted by name.
#[must_use]
pub fn dense_tensors(set: &GgufSet) -> Vec<DenseTensor> {
    let mut out: Vec<DenseTensor> = set
        .tensor_names()
        .filter(|n| (n.starts_with("blk.") || *n == "output.weight") && !n.contains("_exps"))
        // the latent projection runs on the experts' task, which overlaps the mixer: on the device it would wait for the
        // mixer's submission (measured: 22.4 -> 23.5 tok/s with it on the CPU)
        .filter(|n| !n.ends_with("ffn_latent_down.weight"))
        .filter_map(|n| {
            let info = set.tensor_info(n)?;
            // the converter pads a matrix to four dimensions with ones
            let matrix = info.dims.len() >= 2 && info.dims[2..].iter().all(|&d| d == 1);
            (info.ty == GgmlType::Q8_0 && matrix).then(|| DenseTensor {
                name: n.to_owned(),
                cols: info.dims[0] as usize,
                rows: info.dims[1] as usize,
            })
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// A loaded `nemochonk` model borrowing the GGUF mapping.
pub struct NemoChonk<'a> {
    /// Hyperparameters.
    pub hp: NemoChonkHparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    hc_head_read: Vec<f32>,
    output: Matrix<'a>,
    blocks: Vec<Block<'a>>,
    rope_scaling: RopeScaling,
    /// The router trace (`STRATA_ROUTE_TRACE`, S27-R001); `None` unless enabled.
    trace: Mutex<Option<TraceWriter>>,
}

fn per_block(set: &GgufSet, key: &str, n: usize) -> Result<Vec<usize>, ModelError> {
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

/// `relu(limit * tanh(x / limit))^2` in place: the squared ReLU of every FFN of the model.
fn relu_sq_clamped(v: &mut [f32]) {
    for x in v.iter_mut() {
        let c = (*x * (1.0 / RELU_CLAMP)).tanh() * RELU_CLAMP;
        let r = c.max(0.0);
        *x = r * r;
    }
}

/// Head-and-cell pairs from which the sparse attention's heads go to the side pool.
const PARALLEL_CELLS: usize = 8192;

/// What the routed half of a MoE FFN hands to the closing half.
struct Routed {
    latent: Vec<f32>,
    ids: Vec<i32>,
    weights: Vec<f32>,
}

fn relu_ffn(f: &ReluFfn<'_>, x: &[f32]) -> Vec<f32> {
    let mut h = vec![0f32; f.up.rows];
    f.up.matvec(x, &mut h);
    relu_sq_clamped(&mut h);
    let mut out = vec![0f32; f.down.rows];
    f.down.matvec(&h, &mut out);
    out
}

/// LayerNorm with weight and bias (`LLM_NORM`): `(x - mean) / sqrt(var + eps) * w + b`.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let s = 1.0 / (var + eps).sqrt();
    for (((o, &v), &g), &bb) in out.iter_mut().zip(x).zip(w).zip(b) {
        *o = (v - mean) * s * g + bb;
    }
}

impl<'a> NemoChonk<'a> {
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
        let n_layer = if nextn > 0 && nextn < n_all {
            n_all - nextn
        } else {
            n_all
        };
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let n_kv = per_block(set, &p("attention.head_count_kv"), n_layer)?;
        let n_ff = per_block(set, &p("feed_forward_length"), n_layer)?;
        let n_ff_exp = per_block(set, &p("expert_feed_forward_length"), n_layer)?;
        if n_kv.iter().any(|&v| v > 1) {
            return Err(ModelError::Unsupported(
                "nemochonk attention blocks have one key/value head".into(),
            ));
        }
        let head_dim = key_u(set, &p("attention.key_length"))?;
        if key_u(set, &p("attention.value_length"))? != head_dim {
            return Err(ModelError::Unsupported(
                "nemochonk: the value width differs from the key width".into(),
            ));
        }
        let gdp_heads = key_u(set, &p("ssm.group_count"))?;
        if key_u(set, &p("ssm.time_step_rank"))? != gdp_heads {
            return Err(ModelError::Unsupported(
                "nemochonk: ssm.time_step_rank differs from ssm.group_count".into(),
            ));
        }
        let d_inner = key_u(set, &p("ssm.inner_size"))?;
        let gdp_dv = d_inner.checked_div(gdp_heads).unwrap_or(0);
        if gdp_dv * gdp_heads != d_inner {
            return Err(ModelError::Hparam(
                "ssm.inner_size is not a multiple of ssm.group_count".into(),
            ));
        }
        let bias_space = set.get_str(&p("router_bias_space")).unwrap_or_default();
        if bias_space != "score" && bias_space != "logit" {
            return Err(ModelError::Unsupported(format!(
                "nemochonk router_bias_space {bias_space:?}"
            )));
        }
        if opt_u(set, &p("expert_gating_func"))?.unwrap_or(0) != 2 {
            return Err(ModelError::Unsupported(
                "nemochonk: only sigmoid expert gating is implemented".into(),
            ));
        }
        if opt_u(set, &p("expert_shared_count"))?.unwrap_or(1) != 1 {
            return Err(ModelError::Unsupported(
                "nemochonk: exactly one shared expert is expected".into(),
            ));
        }
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = NemoChonkHparams {
            n_layer,
            n_embd,
            n_head,
            head_dim,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            ln_eps: key_f(set, &p("attention.layer_norm_epsilon"))?,
            n_stream: key_u(set, &p("hyper_connection.count"))?,
            n_expert: opt_u(set, &p("expert_count"))?.unwrap_or(0),
            n_expert_used: opt_u(set, &p("expert_used_count"))?.unwrap_or(0),
            moe_latent: opt_u(set, &p("moe_latent_size"))?.unwrap_or(0),
            weights_norm: matches!(set.get(&p("expert_weights_norm")), Some(Value::Bool(true))),
            weights_scale: if set.get(&p("expert_weights_scale")).is_some() {
                key_f(set, &p("expert_weights_scale"))?
            } else {
                0.0
            },
            bias_on_logits: bias_space == "logit",
            idx_heads: key_u(set, &p("attention.indexer.head_count"))?,
            idx_dim: key_u(set, &p("attention.indexer.key_length"))?,
            idx_top_k: key_u(set, &p("attention.indexer.top_k"))?,
            gdp_heads,
            gdp_dk: key_u(set, &p("ssm.state_size"))?,
            gdp_dv,
            conv_kernel: key_u(set, &p("ssm.conv_kernel"))?,
            decay_min: if set.get(&p("ssm.decay_min")).is_some() {
                key_f(set, &p("ssm.decay_min"))?
            } else {
                0.0
            },
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        let e = n_embd;
        let s = hp.n_stream;
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = matrix(set, "output.weight", e, hp.n_vocab)?;
        let hc =
            |set: &'a GgufSet, il: usize, which: &str, norm: &str| -> Result<Hc<'a>, ModelError> {
                let t = |x: &str| format!("blk.{il}.{x}");
                Ok(Hc {
                    read: f32_tensor(set, &t(&format!("hc_{which}_read.weight")), s)?,
                    write: f32_tensor(set, &t(&format!("hc_{which}_write.weight")), s)?,
                    mix: f32_tensor(set, &t(&format!("hc_{which}_mix.weight")), s * s)?,
                    norm: f32_tensor(set, &t(norm), e)?,
                    _m: std::marker::PhantomData,
                })
            };
        let mut blocks = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let t = |x: &str| format!("blk.{il}.{x}");
            let hc_attn = hc(set, il, "attn", "attn_norm.weight")?;
            let mixer = if n_kv[il] == 0 {
                let (h, dk, dv) = (hp.gdp_heads, hp.gdp_dk, hp.gdp_dv);
                let (qd, kd, vd) = (h * dk, h * dk * HOUSEHOLDER, h * dv * HOUSEHOLDER);
                Mixer::Gdp(Box::new(Gdp {
                    q: matrix(set, &t("attn_q.weight"), e, qd)?,
                    k: matrix(set, &t("attn_k.weight"), e, kd)?,
                    v: matrix(set, &t("attn_v.weight"), e, vd)?,
                    o: matrix(set, &t("attn_output.weight"), h * dv, e)?,
                    gate: matrix(set, &t("attn_gate.weight"), e, h * dv)?,
                    alpha: matrix(set, &t("ssm_alpha.weight"), e, h)?,
                    beta: matrix(set, &t("ssm_beta.weight"), e, h * HOUSEHOLDER)?,
                    conv: f32_tensor(set, &t("ssm_conv1d.weight"), hp.conv_dim() * hp.conv_kernel)?,
                    a: f32_tensor(set, &t("ssm_a.weight"), h)?,
                    dt_b: f32_tensor(set, &t("ssm_dt.bias"), h)?,
                    norm: f32_tensor(set, &t("ssm_norm.weight"), h * dv)?,
                }))
            } else {
                let (nh, hd) = (hp.n_head, hp.head_dim);
                let (ih, id) = (hp.idx_heads, hp.idx_dim);
                Mixer::Attn(Box::new(Mqa {
                    q: matrix(set, &t("attn_q.weight"), e, nh * hd)?,
                    k: matrix(set, &t("attn_k.weight"), e, hd)?,
                    v: matrix(set, &t("attn_v.weight"), e, hd)?,
                    o: matrix(set, &t("attn_output.weight"), nh * hd, e)?,
                    idx: Indexer {
                        q_b: matrix(set, &t("indexer.attn_q_b.weight"), e, ih * id)?,
                        k: matrix(set, &t("indexer.attn_k.weight"), e, id)?,
                        proj: matrix(set, &t("indexer.proj.weight"), e, ih)?,
                        q_norm: f32_tensor(set, &t("indexer.q_norm.weight"), e)?,
                        q_norm_b: f32_tensor(set, &t("indexer.q_norm.bias"), e)?,
                        k_norm: f32_tensor(set, &t("indexer.k_norm.weight"), id)?,
                        k_norm_b: f32_tensor(set, &t("indexer.k_norm.bias"), id)?,
                    },
                }))
            };
            let has_ffn = set.tensor_info(&t("ffn_norm.weight")).is_some();
            let (hc_ffn, ffn) = if !has_ffn {
                (None, Ffn::None)
            } else {
                let hc_f = hc(set, il, "ffn", "ffn_norm.weight")?;
                let ffn = if n_ff_exp[il] > 0 {
                    let (d, f) = (hp.moe_latent, n_ff_exp[il]);
                    Ffn::Moe(Box::new(MoeFfn {
                        router: matrix(set, &t("ffn_gate_inp.weight"), e, hp.n_expert)?,
                        select_bias: f32_tensor(set, &t("exp_probs_b.bias"), hp.n_expert)?,
                        latent_down: matrix(set, &t("ffn_latent_down.weight"), e, d)?,
                        latent_up: matrix(set, &t("ffn_latent_up.weight"), d, e)?,
                        routed_norm: f32_tensor(set, &t("ffn_routed_norm.weight"), d)?,
                        up: experts(set, &t("ffn_up_exps.weight"), d, f, hp.n_expert)?,
                        down: experts(set, &t("ffn_down_exps.weight"), f, d, hp.n_expert)?,
                        shared: ReluFfn {
                            up: matrix(set, &t("ffn_up_shexp.weight"), e, f)?,
                            down: matrix(set, &t("ffn_down_shexp.weight"), f, e)?,
                        },
                        shortcut: (
                            f32_tensor(set, &t("hc_moe_read.weight"), s)?,
                            f32_tensor(set, &t("ffn_pre_exp_norm.weight"), e)?,
                        ),
                    }))
                } else {
                    Ffn::Dense(ReluFfn {
                        up: matrix(set, &t("ffn_up.weight"), e, n_ff[il])?,
                        down: matrix(set, &t("ffn_down.weight"), n_ff[il], e)?,
                    })
                };
                (Some(hc_f), ffn)
            };
            blocks.push(Block {
                hc_attn,
                mixer,
                hc_ffn,
                ffn,
            });
        }
        let model = Self {
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            hc_head_read: f32_tensor(set, "hc_head_read.weight", s)?,
            hp,
            tok_embd,
            output,
            blocks,
            rope_scaling: RopeScaling::default(),
            trace: Mutex::new(None),
        };
        model.route_trace_from_env();
        Ok(model)
    }

    /// Starts the router trace in `dir` (S27-R001, ADR 0044 format; `cap_bytes` bounds the bytes under `dir`). One file per call.
    ///
    /// # Errors
    /// The writer's message for an unusable directory or a shape the format cannot hold.
    pub fn enable_route_trace(&self, dir: &Path, cap_bytes: u64) -> Result<(), String> {
        let w = TraceWriter::open(
            dir,
            self.hp.n_layer,
            self.hp.n_expert_used,
            self.hp.n_expert,
            cap_bytes,
        )?;
        *self
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(w);
        Ok(())
    }

    /// Flushes the router trace to its file (a no-op without one).
    pub fn flush_route_trace(&self) {
        if let Some(w) = self
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            w.flush();
        }
    }

    /// `STRATA_ROUTE_TRACE=DIR` (cap `STRATA_ROUTE_TRACE_MAX_GIB`, default 200). A trace that cannot open is reported and the model
    /// runs without one: a trace must never keep a model from loading.
    fn route_trace_from_env(&self) {
        let Some(dir) = std::env::var_os("STRATA_ROUTE_TRACE").filter(|d| !d.is_empty()) else {
            return;
        };
        let gib = std::env::var("STRATA_ROUTE_TRACE_MAX_GIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(200);
        if let Err(e) = self.enable_route_trace(Path::new(&dir), gib << 30) {
            tracing::warn!(target: "strata::engine", "route trace disabled: {e}");
        }
    }

    /// Does block `il` carry a routed-expert FFN?
    #[must_use]
    pub fn is_moe(&self, il: usize) -> bool {
        matches!(self.blocks[il].ffn, Ffn::Moe(_))
    }

    /// The rope scaling the file carries: none (the model has no position encoding), kept for the shared trait.
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    set_rope_scaling_fn! {
    /// Stores the rope scaling (before any token runs); the model does not rotate anything, so it has no effect.
    }

    /// Is block `il` a sparse-attention block (its state is a KV cache of `pos` rows plus the indexer keys)?
    #[must_use]
    pub fn is_attention(&self, il: usize) -> bool {
        matches!(self.blocks[il].mixer, Mixer::Attn(_))
    }

    /// A fresh sequence state: recurrent state for the GDP blocks, a KV cache for the attention blocks.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        let conv = (self.hp.conv_kernel - 1) * self.hp.conv_dim();
        SeqState {
            pos: 0,
            layers: self
                .blocks
                .iter()
                .map(|b| match b.mixer {
                    Mixer::Gdp(_) => LayerState::Linear(LinearState {
                        conv: vec![0.0; conv],
                        s: vec![0.0; self.hp.gdp_state_len()],
                    }),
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

    /// The embedding row of `token`.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] for an id outside the vocabulary.
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        if token as usize >= self.hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; self.hp.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        Ok(x)
    }

    /// `RMSNorm(sum_s w[s] * streams[s]) * norm`.
    fn read(&self, streams: &[f32], w: &[f32], norm: &[f32]) -> Vec<f32> {
        let _t = prof::span(Phase::Streams);
        let e = self.hp.n_embd;
        let mut sum = vec![0f32; e];
        for (s, &ws) in w.iter().enumerate() {
            axpy(&mut sum, &streams[s * e..(s + 1) * e], ws);
        }
        let mut out = vec![0f32; e];
        rms_norm_weighted(&sum, norm, self.hp.eps, &mut out);
        out
    }

    /// `streams[o] = sum_i mix[o * n + i] * streams[i] + write[o] * update`.
    fn write(&self, streams: &mut [f32], hc: &Hc<'_>, update: &[f32]) {
        let _t = prof::span(Phase::Streams);
        let (e, n) = (self.hp.n_embd, self.hp.n_stream);
        let old = streams.to_vec();
        for o in 0..n {
            // per element: 0 + mix[0] * old[0] + .. + mix[n-1] * old[n-1] + write * update, taken a stream at a time
            let dst = &mut streams[o * e..(o + 1) * e];
            dst.fill(0.0);
            for i in 0..n {
                axpy(dst, &old[i * e..(i + 1) * e], hc.mix[o * n + i]);
            }
            axpy(dst, update, hc.write[o]);
        }
    }

    fn gdp_token(&self, g: &Gdp<'_>, st: &mut LinearState, x: &[f32]) -> Vec<f32> {
        let _t = prof::span(Phase::Gdp);
        let hp = &self.hp;
        let (h, dk, dv, r) = (hp.gdp_heads, hp.gdp_dk, hp.gdp_dv, HOUSEHOLDER);
        let cd = hp.conv_dim();
        // q | k (step, head, dk) | v (step, head, dv), the channel order of the convolution
        let mut qkv = vec![0f32; cd];
        let (q_part, rest) = qkv.split_at_mut(h * dk);
        let (k_part, v_part) = rest.split_at_mut(h * dk * r);
        // every projection of this activation in one group (a device runs it as one submission)
        let mut beta = vec![0f32; h * r];
        let mut alpha = vec![0f32; h];
        let mut gate = vec![0f32; h * dv];
        Matrix::matvec_group(
            &mut [
                (&g.q, q_part),
                (&g.k, k_part),
                (&g.v, v_part),
                (&g.beta, &mut beta),
                (&g.alpha, &mut alpha),
                (&g.gate, &mut gate),
            ],
            x,
        );
        // causal depthwise convolution over [state columns | this token], then SiLU
        let kernel = hp.conv_kernel;
        let mut mixed = vec![0f32; cd];
        for ch in 0..cd {
            let mut acc = 0f32;
            for kk in 0..kernel - 1 {
                acc += st.conv[kk * cd + ch] * g.conv[ch * kernel + kk];
            }
            acc += qkv[ch] * g.conv[ch * kernel + kernel - 1];
            mixed[ch] = silu(acc);
        }
        st.conv.copy_within(cd.., 0);
        let tail = (kernel - 2) * cd;
        st.conv[tail..tail + cd].copy_from_slice(&qkv);

        let mut q = mixed[..h * dk].to_vec();
        let mut k = mixed[h * dk..h * dk * (1 + r)].to_vec();
        let v = &mixed[h * dk * (1 + r)..];
        for c in q.chunks_mut(dk) {
            l2_norm(c, GDP_L2_EPS);
        }
        for c in k.chunks_mut(dk) {
            l2_norm(c, GDP_L2_EPS);
        }
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));
        let decay: Vec<f32> = (0..h)
            .map(|i| {
                let mut gv = softplus(alpha[i] + g.dt_b[i]) * g.a[i];
                if hp.decay_min < 0.0 {
                    gv = gv.clamp(hp.decay_min, 0.0);
                }
                gv.exp()
            })
            .collect();
        // the delta rule, `r` updates per token: the decay on the first, the read on the last
        let scale = 1.0 / (dk as f32).sqrt();
        let mut out = vec![0f32; h * dv];
        // the heads share nothing, so they run on the pool; each does its own updates in order
        st.s.chunks_mut(dv * dk)
            .zip(out.chunks_mut(dv))
            .enumerate()
            .for_each(|(head, (s, out))| {
                for step in 0..r {
                    if step == 0 {
                        for x in s.iter_mut() {
                            *x *= decay[head];
                        }
                    }
                    let kk = &k[(step * h + head) * dk..(step * h + head + 1) * dk];
                    let vv = &v[(step * h + head) * dv..(step * h + head + 1) * dv];
                    let b = beta[step * h + head];
                    for j in 0..dv {
                        let row = &mut s[j * dk..(j + 1) * dk];
                        let sk = dot(row, kk);
                        let d = (vv[j] - sk) * b;
                        axpy(row, kk, d);
                        if step == r - 1 {
                            let qh = &q[head * dk..(head + 1) * dk];
                            out[j] = dot(row, qh) * scale;
                        }
                    }
                }
            });
        // output gate, per-head RMS norm, scale, projection
        for (o, &gt) in out.iter_mut().zip(&gate) {
            *o *= silu(gt);
        }
        let mut normed = vec![0f32; h * dv];
        for (head, c) in out.chunks(dv).enumerate() {
            let ones = vec![1f32; dv];
            rms_norm_weighted(c, &ones, hp.eps, &mut normed[head * dv..(head + 1) * dv]);
        }
        for (o, &w) in normed.iter_mut().zip(&g.norm) {
            *o *= w;
        }
        let mut res = vec![0f32; hp.n_embd];
        g.o.matvec(&normed, &mut res);
        res
    }

    fn attn_token(&self, m: &Mqa<'_>, c: &mut KvCache, x: &[f32]) -> Vec<f32> {
        let _t = prof::span(Phase::Attention);
        let hp = &self.hp;
        let (nh, hd) = (hp.n_head, hp.head_dim);
        let mut q = vec![0f32; nh * hd];
        let mut kv_ = vec![0f32; hd];
        let mut vv = vec![0f32; hd];
        let mut ik_raw = vec![0f32; hp.idx_dim];
        Matrix::matvec_group(
            &mut [
                (&m.q, &mut q),
                (&m.k, &mut kv_),
                (&m.v, &mut vv),
                (&m.idx.k, &mut ik_raw),
            ],
            x,
        );
        // the indexer key of this token joins the cache first
        let mut ik = vec![0f32; hp.idx_dim];
        layer_norm(&ik_raw, &m.idx.k_norm, &m.idx.k_norm_b, hp.ln_eps, &mut ik);
        c.index.dim = hp.idx_dim;
        c.index.ratio = RAW_ONLY_RATIO;
        c.index.raw.extend_from_slice(&ik);
        c.k.push(&kv_, hd);
        c.v.push(&vv, hd);
        let n = c.k.len() / hd;
        // an `F32` cache is read where it is; other formats are dequantised into a copy
        let (kbuf, vbuf) = (c.k.as_f32(), c.v.as_f32());
        // all cells, or the best `top_k` by the lightning indexer once the context is longer
        let chosen: Vec<usize> = if n > hp.idx_top_k {
            let (ih, id) = (hp.idx_heads, hp.idx_dim);
            let mut qn = vec![0f32; x.len()];
            layer_norm(x, &m.idx.q_norm, &m.idx.q_norm_b, hp.ln_eps, &mut qn);
            let mut iq = vec![0f32; ih * id];
            m.idx.q_b.matvec(&qn, &mut iq);
            let mut w = vec![0f32; ih];
            m.idx.proj.matvec(x, &mut w);
            let ws = 1.0 / ((id * ih) as f32).sqrt();
            w.iter_mut().for_each(|v| *v *= ws);
            let raw = &c.index.raw;
            let scores: Vec<f32> = (0..n)
                .map(|p| {
                    let key = &raw[p * id..(p + 1) * id];
                    let mut sum = 0f32;
                    for (hh, qh) in iq.chunks(id).enumerate() {
                        sum += dot(qh, key).max(0.0) * w[hh];
                    }
                    sum
                })
                .collect();
            // only the set matters (it is put back in position order), so a selection replaces a full sort; the order of
            // comparison is `top_k`'s, so the set is the same
            let mut sel: Vec<usize> = (0..n).collect();
            sel.select_nth_unstable_by(hp.idx_top_k - 1, |&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            sel.truncate(hp.idx_top_k);
            sel.sort_unstable();
            sel
        } else {
            (0..n).collect()
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0f32; nh * hd];
        // the heads share K and V and nothing else
        let head = |(h, out): (usize, &mut [f32])| {
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores: Vec<f32> = chosen
                .iter()
                .map(|&p| dot(qh, &kbuf[p * hd..(p + 1) * hd]) * scale)
                .collect();
            softmax(&mut scores);
            for (&p, &s) in chosen.iter().zip(&scores) {
                axpy(out, &vbuf[p * hd..(p + 1) * hd], s);
            }
        };
        // worth handing out only when there is real work; the global pool is busy with this block's experts
        match crate::threads::side_pool() {
            Some(pool) if chosen.len() * nh >= PARALLEL_CELLS => {
                pool.install(|| att.par_chunks_mut(hd).enumerate().for_each(head));
            }
            _ => att.chunks_mut(hd).enumerate().for_each(head),
        }
        let mut res = vec![0f32; hp.n_embd];
        m.o.matvec(&att, &mut res);
        res
    }

    /// The routed half of a MoE FFN: router, latent projection and the chosen experts' weighted sum (in the latent space), plus the
    /// expert ids and final weights for the router trace. It reads only `routed`, which no mixer changes.
    fn moe_experts(&self, m: &MoeFfn<'_>, routed: &[f32]) -> Routed {
        let hp = &self.hp;
        let mut logits = vec![0f32; hp.n_expert];
        m.router.matvec(routed, &mut logits);
        let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let base = if hp.bias_on_logits { &logits } else { &probs };
        let sel_scores: Vec<f32> = base
            .iter()
            .zip(&m.select_bias)
            .map(|(p, b)| p + b)
            .collect();
        let sel = top_k(&sel_scores, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
        if hp.weights_norm {
            let sum = weights.iter().sum::<f32>().max(WEIGHT_SUM_FLOOR);
            weights.iter_mut().for_each(|w| *w /= sum);
        }
        if hp.weights_scale != 0.0 && hp.weights_scale != 1.0 {
            weights.iter_mut().for_each(|w| *w *= hp.weights_scale);
        }
        let mut lat = vec![0f32; m.latent_down.rows];
        m.latent_down.matvec(routed, &mut lat);
        let t_experts = prof::span(Phase::Experts);
        let runs: Vec<Vec<f32>> = sel
            .par_iter()
            .map(|&ex| {
                let (up, down) = (m.up.get(ex), m.down.get(ex));
                let mut h = vec![0f32; up.rows];
                up.matvec(&lat, &mut h);
                relu_sq_clamped(&mut h);
                let mut o = vec![0f32; down.rows];
                down.matvec(&h, &mut o);
                o
            })
            .collect();
        drop(t_experts);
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
        Routed {
            latent: out,
            ids: sel.iter().map(|&e| e as i32).collect(),
            weights,
        }
    }

    /// The closing half of a MoE FFN: the routed sum, normed and projected back, plus the shared FFN's output.
    fn moe_close(&self, m: &MoeFfn<'_>, latent: &[f32], shared: &[f32]) -> Vec<f32> {
        let mut normed = vec![0f32; latent.len()];
        rms_norm_weighted(latent, &m.routed_norm, self.hp.eps, &mut normed);
        let mut up = vec![0f32; m.latent_up.rows];
        m.latent_up.matvec(&normed, &mut up);
        up.iter().zip(shared).map(|(a, b)| a + b).collect()
    }

    /// One token through block `il` on the residual `streams` (`n_stream` rows of `n_embd`).
    ///
    /// In a MoE block the routed experts read the streams as they were *before* the mixer, so they run at the same time as the mixer
    /// and the shared FFN: the experts on the pool (CPU), the rest on this thread (mostly the device when an offload is attached).
    fn block_token(&self, il: usize, pos: usize, st: &mut LayerState, streams: &mut [f32]) {
        let b = &self.blocks[il];
        let cur = self.read(streams, &b.hc_attn.read, &b.hc_attn.norm);
        let mix = |streams: &mut [f32]| {
            let out = match (&b.mixer, st) {
                (Mixer::Gdp(g), LayerState::Linear(s)) => self.gdp_token(g, s, &cur),
                (Mixer::Attn(a), LayerState::Attn(c)) => self.attn_token(a, c, &cur),
                _ => unreachable!("the state kind always matches the block kind"),
            };
            self.write(streams, &b.hc_attn, &out);
            b.hc_ffn
                .as_ref()
                .map(|hc| (hc, self.read(streams, &hc.read, &hc.norm)))
        };
        match &b.ffn {
            Ffn::Moe(m) => {
                let shortcut = self.read(streams, &m.shortcut.0, &m.shortcut.1);
                let mut routed = None;
                // `in_place_scope`: this thread, which waits on the device, is not taken from the pool
                let ffn = rayon::in_place_scope(|scope| {
                    scope.spawn(|_| routed = Some(self.moe_experts(m, &shortcut)));
                    mix(streams).map(|(hc, x)| (hc, relu_ffn(&m.shared, &x)))
                });
                let (Some((hc, shared)), Some(routed)) = (ffn, routed) else {
                    return;
                };
                let out = self.moe_close(m, &routed.latent, &shared);
                if let Some(w) = self
                    .trace
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_mut()
                {
                    w.layer_rows(il, pos, &routed.ids, &routed.weights);
                }
                self.write(streams, hc, &out);
            }
            ffn => {
                let Some((hc, x)) = mix(streams) else { return };
                let out = match ffn {
                    Ffn::Dense(f) => relu_ffn(f, &x),
                    _ => return,
                };
                self.write(streams, hc, &out);
            }
        }
    }

    /// The output read, norm and head on the streams after the last block.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn head(&self, streams: &[f32]) -> Result<Vec<f32>, ModelError> {
        let _t = prof::span(Phase::Head);
        let cur = self.read(streams, &self.hc_head_read, &self.output_norm);
        let mut logits = vec![0f32; self.hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        ensure_finite(&logits, self.hp.n_layer, "logits")?;
        Ok(logits)
    }

    /// Runs one token through the model and returns the logits.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        let _t = prof::span(Phase::Token);
        let x = self.embed(token)?;
        if let Some(w) = self
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            w.begin_rows(st.pos as usize, &[token]);
        }
        self.forward_embedding(st, x)
    }

    /// As [`forward`](Self::forward) for an embedding row already looked up (the noise-floor probe of the real-file oracle
    /// test perturbs it).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn forward_embedding(
        &self,
        st: &mut SeqState,
        x: Vec<f32>,
    ) -> Result<Vec<f32>, ModelError> {
        let e = self.hp.n_embd;
        let mut streams = Vec::with_capacity(self.hp.n_stream * e);
        for _ in 0..self.hp.n_stream {
            streams.extend_from_slice(&x);
        }
        for il in 0..self.hp.n_layer {
            self.block_token(il, st.pos as usize, &mut st.layers[il], &mut streams);
            ensure_finite(&streams, il, "block output")?;
        }
        let logits = self.head(&streams)?;
        st.pos += 1;
        Ok(logits)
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

    /// Runs `tokens` and returns the logits after the last one.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        let mut last = Vec::new();
        for &t in tokens {
            last = self.forward(st, t)?;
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
}
