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

use std::borrow::Cow;
use std::path::Path;
use std::sync::Mutex;

use rayon::prelude::*;
use strata_gguf::{GgmlType, GgufSet, Value};

use crate::attention::{KvCache, KvFormat, KvStore};
use crate::deltanet::LinearState;
use crate::indexer;
use crate::keys::Keys;
use crate::linear::Matrix;
use crate::model::{
    Checkpoint, LayerCheckpoint, LayerState, ModelError, SeqState, check_layer_count, dim_add,
    dim_mul, ensure_finite, experts, f32_tensor, matrix,
};
use crate::model_support::{
    check_expert_used, check_finite, check_positive, check_tokens, reject_zero, set_rope_scaling_fn,
};
use crate::moe::{ExpertSet, sum_slots, top_k};
use crate::offload::{Stack, Stored};
use crate::ops::{axpy, axpy4, dot, l2_norm, rms_norm_weighted, sigmoid, silu, softmax, softplus};
use crate::prof::{self, Phase};
use crate::rope::RopeScaling;
use crate::routetrace::TraceWriter;

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "nemochonk";

/// Squared-ReLU clamp scale (`squared_relu_tanh_clamp_scale` in `params.json`, hard-coded by llama.cpp's loader).
/// The clamp of the FFN activation ([`relu_sq_clamped`]).
pub const RELU_CLAMP: f32 = 16.0;
/// Householder steps per token (`gdp.num_householder`, hard-coded by llama.cpp's loader).
const HOUSEHOLDER: usize = 3;
/// L2 epsilon of the GDP queries and keys.
const GDP_L2_EPS: f32 = 1e-6;
/// Smallest weight sum the routed-expert weights are divided by (llama.cpp clamps to the smallest F16 normal).
/// The indexer's key cache holds raw keys only; this ratio marks "no pooled blocks" for the shared [`IndexCache`](crate::qsa::IndexCache)
/// (its consistency rule needs `pooled.len() == raw.len() / dim / ratio * dim`, which is 0 for a ratio no context reaches).
pub(crate) const RAW_ONLY_RATIO: usize = 1 << 30;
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

/// What differs between the blocks.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BlockWidths {
    /// Key/value heads (0: a GDP block).
    pub n_kv: Vec<usize>,
    /// Dense FFN width.
    pub n_ff: Vec<usize>,
    /// Expert width.
    pub n_ff_exp: Vec<usize>,
}

impl NemoChonkHparams {
    /// The hyperparameters a file's metadata declares, validated, and each block's sizes.
    pub(crate) fn read(k: &Keys) -> Result<(Self, BlockWidths), ModelError> {
        let n_layer = run_blocks(k)?;
        let n_embd = k.u("embedding_length")?;
        let n_head = k.u("attention.head_count")?;
        let n_kv = k.per_layer("attention.head_count_kv", n_layer)?;
        let n_ff = k.per_layer("feed_forward_length", n_layer)?;
        let n_ff_exp = k.per_layer("expert_feed_forward_length", n_layer)?;
        if n_kv.iter().any(|&v| v > 1) {
            return Err(ModelError::Unsupported(
                "nemochonk attention blocks have one key/value head".into(),
            ));
        }
        let head_dim = k.u("attention.key_length")?;
        if k.u("attention.value_length")? != head_dim {
            return Err(ModelError::Unsupported(
                "nemochonk: the value width differs from the key width".into(),
            ));
        }
        let gdp_heads = k.u("ssm.group_count")?;
        if k.u("ssm.time_step_rank")? != gdp_heads {
            return Err(ModelError::Unsupported(
                "nemochonk: ssm.time_step_rank differs from ssm.group_count".into(),
            ));
        }
        let d_inner = k.u("ssm.inner_size")?;
        let gdp_dv = d_inner.checked_div(gdp_heads).unwrap_or(0);
        if gdp_dv * gdp_heads != d_inner {
            return Err(ModelError::Hparam(
                "ssm.inner_size is not a multiple of ssm.group_count".into(),
            ));
        }
        let bias_space = k
            .get("router_bias_space")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if bias_space != "score" && bias_space != "logit" {
            return Err(ModelError::Unsupported(format!(
                "nemochonk router_bias_space {bias_space:?}"
            )));
        }
        if k.u_or("expert_gating_func", 0)? != 2 {
            return Err(ModelError::Unsupported(
                "nemochonk: only sigmoid expert gating is implemented".into(),
            ));
        }
        if k.u_or("expert_shared_count", 1)? != 1 {
            return Err(ModelError::Unsupported(
                "nemochonk: exactly one shared expert is expected".into(),
            ));
        }
        let hp = Self {
            n_layer,
            n_embd,
            n_head,
            head_dim,
            eps: k.f("attention.layer_norm_rms_epsilon")?,
            ln_eps: k.f("attention.layer_norm_epsilon")?,
            n_stream: k.u("hyper_connection.count")?,
            n_expert: k.u_or("expert_count", 0)?,
            n_expert_used: k.u_or("expert_used_count", 0)?,
            moe_latent: k.u_or("moe_latent_size", 0)?,
            weights_norm: k.flag("expert_weights_norm")?,
            weights_scale: k.f("expert_weights_scale")?,
            bias_on_logits: bias_space == "logit",
            idx_heads: k.u("attention.indexer.head_count")?,
            idx_dim: k.u("attention.indexer.key_length")?,
            idx_top_k: k.u("attention.indexer.top_k")?,
            gdp_heads,
            gdp_dk: k.u("ssm.state_size")?,
            gdp_dv,
            conv_kernel: k.u("ssm.conv_kernel")?,
            decay_min: k.f_or("ssm.decay_min", 0.0)?,
            n_vocab: k.vocab()?,
        };
        hp.validate()?;
        Ok((
            hp,
            BlockWidths {
                n_kv,
                n_ff,
                n_ff_exp,
            },
        ))
    }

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
        check_finite(&[
            ("expert_weights_scale", self.weights_scale),
            ("ssm.decay_min", self.decay_min),
        ])?;
        if self.gdp_dv > self.gdp_dk {
            return Err(ModelError::Unsupported(
                "ssm value width above the key width is not implemented".into(),
            ));
        }
        // every width that `load` and the states multiply from these values (ADR 0040)
        let (h, dk, dv) = (self.gdp_heads, self.gdp_dk, self.gdp_dv);
        let kv = dim_add("ssm.state_size + the value width", dk, dv)?;
        let rows = dim_mul("the reflection rows of a head", kv, HOUSEHOLDER)?;
        let head = dim_add("the convolution width of a head", rows, dk)?;
        let conv = dim_mul("the convolution width", h, head)?;
        dim_mul("the convolution window", conv, self.conv_kernel)?;
        let values = dim_mul("ssm.group_count * the value width", h, dv)?;
        dim_mul("the recurrent state", values, dk)?;
        dim_mul(
            "attention.head_count * key_length",
            self.n_head,
            self.head_dim,
        )?;
        dim_mul(
            "attention.indexer head_count * key_length",
            self.idx_heads,
            self.idx_dim,
        )?;
        dim_mul(
            "hyper_connection.count squared",
            self.n_stream,
            self.n_stream,
        )?;
        dim_mul(
            "hyper_connection.count * embedding_length",
            self.n_stream,
            self.n_embd,
        )?;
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

/// The matrices a device could hold if it took their kind, with that kind.
fn dense_matrices(set: &GgufSet) -> impl Iterator<Item = (GgmlType, DenseTensor)> {
    let blocks = run_blocks(&keys(set)).unwrap_or(0);
    let runs = move |n: &str| {
        let block = n.strip_prefix("blk.").and_then(|n| n.split_once('.'));
        block.map_or(n == "output.weight", |(il, _)| {
            il.parse().is_ok_and(|il: usize| il < blocks)
        })
    };
    set.tensor_names()
        .filter(move |n| runs(n) && !n.contains("_exps"))
        // the latent projection runs on the experts' task, which overlaps the mixer: on the device it would wait for the
        // mixer's submission (measured: 22.4 -> 23.5 tok/s with it on the CPU)
        .filter(|n| !n.ends_with("ffn_latent_down.weight"))
        .filter_map(|n| {
            let info = set.tensor_info(n)?;
            // the converter pads a matrix to four dimensions with ones
            let matrix = info.dims.len() >= 2 && info.dims[2..].iter().all(|&d| d == 1);
            matrix.then(|| {
                let t = DenseTensor {
                    name: n.to_owned(),
                    cols: info.dims[0] as usize,
                    rows: info.dims[1] as usize,
                };
                (info.ty, t)
            })
        })
}

/// Every `Q8_0` matrix the engine multiplies by: all blocks' and the output head (S27-R006). The routed expert stacks and the
/// embedding table are not in it, nor any vector or `F32` tensor. Sorted by name.
#[must_use]
pub fn dense_tensors(set: &GgufSet) -> Vec<DenseTensor> {
    let mut out: Vec<DenseTensor> = dense_matrices(set)
        .filter(|(ty, _)| *ty == GgmlType::Q8_0)
        .map(|(_, t)| t)
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// The names of the kinds the file's dense matrices have, sorted: what to say when [`dense_tensors`] is empty.
#[must_use]
pub fn dense_kinds(set: &GgufSet) -> Vec<&'static str> {
    let mut kinds: Vec<_> = dense_matrices(set).map(|(ty, _)| ty.name()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    kinds
}

/// The distinct kinds (`up`, `down`) of the routed expert stacks, in block order.
#[must_use]
pub fn expert_kinds(set: &GgufSet) -> Vec<(GgmlType, GgmlType)> {
    let blocks = run_blocks(&keys(set)).unwrap_or(0);
    let kind = |il: usize, side: &str| {
        let info = set.tensor_info(&format!("blk.{il}.ffn_{side}_exps.weight"))?;
        Some(info.ty)
    };
    let mut kinds = Vec::new();
    for il in 0..blocks {
        if let (Some(up), Some(down)) = (kind(il, "up"), kind(il, "down"))
            && !kinds.contains(&(up, down))
        {
            kinds.push((up, down));
        }
    }
    kinds
}

/// How many routed experts the file has over all blocks, and their stored bytes: what a store can hold at most.
#[must_use]
pub fn expert_total(set: &GgufSet) -> (u64, u64) {
    let mut total = (0u64, 0u64);
    for il in 0..run_blocks(&keys(set)).unwrap_or(0) {
        let side = |side: &str| {
            let name = format!("blk.{il}.ffn_{side}_exps.weight");
            let n = set.tensor_info(&name)?.dims.get(2).copied()?;
            Some((n, set.tensor_data(&name).ok()?.len() as u64))
        };
        if let (Some((n, up)), Some((_, down))) = (side("up"), side("down")) {
            total.0 = total.0.saturating_add(n);
            total.1 = total.1.saturating_add(up).saturating_add(down);
        }
    }
    total
}

/// The stable profile dimensions: all run blocks (including dense and attention-only ones) and the routed expert count.
///
/// # Errors
/// Missing or invalid block/expert metadata, or a dimension that does not fit the profile format.
pub fn profile_dimensions(set: &GgufSet) -> Result<(u32, u32), ModelError> {
    let blocks = run_blocks(&keys(set))?;
    let experts = keys(set).u_or("expert_count", 0)?;
    if blocks > usize::from(u16::MAX) || experts > usize::from(u16::MAX) {
        return Err(ModelError::Hparam(
            "block_count/expert_count exceeds the STRP dimension limit".into(),
        ));
    }
    let blocks = u32::try_from(blocks)
        .map_err(|_| ModelError::Hparam("block_count does not fit a profile".into()))?;
    let experts = u32::try_from(experts)
        .map_err(|_| ModelError::Hparam("expert_count does not fit a profile".into()))?;
    Ok((blocks, experts))
}

/// Every routed expert stack in GGUF block order, with its stable block index and validated geometry.
///
/// # Errors
/// Missing metadata or tensors, inconsistent shapes, or a row view where a whole stack is required.
pub fn expert_stacks<'a>(
    set: &'a GgufSet,
) -> Result<Vec<(usize, Stack<'a>, Stack<'a>)>, ModelError> {
    let blocks = run_blocks(&keys(set))?;
    let n_expert = keys(set).u_or("expert_count", 0)?;
    let latent = keys(set).u_or("moe_latent_size", 0)?;
    let widths = keys(set).per_layer("expert_feed_forward_length", blocks)?;
    if widths.iter().any(|&width| width > 0) {
        reject_zero(&[("expert_count", n_expert), ("moe_latent_size", latent)])?;
    }
    let mut out = Vec::new();
    for (il, &width) in widths.iter().enumerate() {
        if width == 0 {
            continue;
        }
        let name = |side: &str| format!("blk.{il}.ffn_{side}_exps.weight");
        let up = experts(set, &name("up"), latent, width, n_expert)?;
        let down = experts(set, &name("down"), width, latent, n_expert)?;
        let up = up.stack().ok_or_else(|| {
            ModelError::Unsupported(format!(
                "blk.{il} up experts are a row view, not a whole stack"
            ))
        })?;
        let down = down.stack().ok_or_else(|| {
            ModelError::Unsupported(format!(
                "blk.{il} down experts are a row view, not a whole stack"
            ))
        })?;
        out.push((il, up, down));
    }
    Ok(out)
}

/// The keys under this architecture's prefix, whatever the file says it is: the functions below are asked about any file.
fn keys(set: &GgufSet) -> Keys<'_> {
    Keys { set, arch: ARCH }
}

/// The blocks the engine runs: all but the draft layer some files have at the end (one at most, as in llama.cpp).
fn run_blocks(k: &Keys) -> Result<usize, ModelError> {
    let n_all = k.blocks()?;
    let nextn = k.u_or("nextn_predict_layers", 0)?;
    if nextn > 1 || nextn >= n_all {
        return Err(ModelError::Hparam(format!(
            "nextn_predict_layers is {nextn} of {n_all} blocks; at most one, behind at least one other, is expected"
        )));
    }
    Ok(n_all - nextn)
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

/// `relu(limit * tanh(x / limit))^2` in place: the squared ReLU of every FFN of the model.
pub fn relu_sq_clamped(v: &mut [f32]) {
    for x in v.iter_mut() {
        let c = (*x * (1.0 / RELU_CLAMP)).tanh() * RELU_CLAMP;
        let r = c.max(0.0);
        *x = r * r;
    }
}

/// Tokens of a prompt taken through a block together (S27-R016).
const CHUNK: usize = crate::offload::BATCH_MAX;

/// The causal convolution's weights, stored channel by channel, reordered lag by lag.
fn by_lag(w: &[f32], kernel: usize) -> Vec<f32> {
    (0..kernel)
        .flat_map(|k| w.iter().skip(k).step_by(kernel).copied())
        .collect()
}

/// Convolution channels one side-pool task takes (one token's inputs).
const CHANNELS_PER_TASK: usize = 2048;

/// Attention heads one side-pool task takes.
const HEADS_PER_TASK: usize = 4;

/// Head-and-cell pairs from which the sparse attention's heads go to the side pool.
const PARALLEL_CELLS: usize = 8192;

/// One token's inputs to the delta rule.
#[doc(hidden)]
pub struct GdpStep {
    /// Normalised queries `[head][dk]`.
    pub q: Vec<f32>,
    /// Normalised keys `[step][head][dk]`.
    pub k: Vec<f32>,
    /// Values `[step][head][dv]`.
    pub v: Vec<f32>,
    /// Update rates `[step][head]`.
    pub beta: Vec<f32>,
    /// Decay of each head.
    pub decay: Vec<f32>,
}

/// What one GDP block's mixer reads, for a device form of it (S27-R029).
#[doc(hidden)]
pub struct GdpBlock<'m> {
    /// `q`, `k`, `v`, `beta`, `alpha`, `gate` and the output projection `o`, as stored.
    pub q: Stored<'m>,
    /// See [`Self::q`].
    pub k: Stored<'m>,
    /// See [`Self::q`].
    pub v: Stored<'m>,
    /// See [`Self::q`].
    pub beta: Stored<'m>,
    /// See [`Self::q`].
    pub alpha: Stored<'m>,
    /// See [`Self::q`].
    pub gate: Stored<'m>,
    /// See [`Self::q`].
    pub o: Stored<'m>,
    /// Convolution weights, lag by lag: `[kernel][conv_dim]`.
    pub conv: &'m [f32],
    /// `ssm_a`, one a head.
    pub a: &'m [f32],
    /// `ssm_dt.bias`, one a head.
    pub dt_b: &'m [f32],
    /// `ssm_norm`, `h * dv` values.
    pub norm: &'m [f32],
}

/// The vectors of one read and write of the residual streams, for a device form (S27-R032).
#[doc(hidden)]
pub struct HcParts<'m> {
    /// `hc_*_read`, one a stream.
    pub read: &'m [f32],
    /// `hc_*_write`, one a stream.
    pub write: &'m [f32],
    /// `hc_*_mix`, `[out][in]`.
    pub mix: &'m [f32],
    /// The read's norm weight, `n_embd` values.
    pub norm: &'m [f32],
}

/// The FFN of a block, for a device form (S27-R033).
#[doc(hidden)]
pub enum FfnParts<'m> {
    /// No FFN.
    None,
    /// `up`, squared ReLU, `down`.
    Dense {
        /// The FFN's stream read and write.
        hc: HcParts<'m>,
        /// See [`Self::Dense`].
        up: Stored<'m>,
        /// See [`Self::Dense`].
        down: Stored<'m>,
    },
    /// Routed experts and the shared FFN.
    Moe {
        /// The FFN's stream read and write.
        hc: HcParts<'m>,
        /// `hc_moe_read`, the routed half's read of the streams before the mixer.
        read: &'m [f32],
        /// `ffn_pre_exp_norm`, its norm.
        norm: &'m [f32],
        /// The router.
        router: Stored<'m>,
        /// The projection into the experts' space.
        latent_down: Stored<'m>,
        /// The projection back.
        latent_up: Stored<'m>,
        /// `ffn_routed_norm`.
        routed_norm: &'m [f32],
        /// The shared FFN.
        up: Stored<'m>,
        /// See [`Self::Moe`].
        down: Stored<'m>,
    },
}

/// An attention block's weights, for a device form (S27-R037).
#[doc(hidden)]
pub struct AttnParts<'m> {
    /// Queries.
    pub q: Stored<'m>,
    /// The one key head.
    pub k: Stored<'m>,
    /// The one value head.
    pub v: Stored<'m>,
    /// The output projection.
    pub o: Stored<'m>,
    /// The indexer's queries, of the input's LayerNorm.
    pub q_b: Stored<'m>,
    /// The indexer's keys.
    pub idx_k: Stored<'m>,
    /// The indexer's head weights.
    pub proj: Stored<'m>,
    /// `indexer.q_norm`, weight and bias.
    pub q_norm: &'m [f32],
    /// See [`Self::q_norm`].
    pub q_norm_b: &'m [f32],
    /// `indexer.k_norm`, weight and bias.
    pub k_norm: &'m [f32],
    /// See [`Self::k_norm`].
    pub k_norm_b: &'m [f32],
}

/// The indexer's LayerNorm, the reference of a device form (S27-R038).
#[doc(hidden)]
#[must_use]
pub fn layer_norm_reference(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    layer_norm(x, w, b, eps, &mut out);
    out
}

/// What one block does around its mixer, for a device form (S27-R033).
#[doc(hidden)]
pub struct BlockParts<'m> {
    /// The mixer's stream read and write.
    pub hc: HcParts<'m>,
    /// The mixer is a GDP one.
    pub gdp: bool,
    /// The FFN.
    pub ffn: FfnParts<'m>,
}

/// The output head, for a device form (S27-R033).
#[doc(hidden)]
pub struct HeadParts<'m> {
    /// `hc_head_read`, one a stream.
    pub read: &'m [f32],
    /// `output_norm`.
    pub norm: &'m [f32],
    /// The output matrix.
    pub output: Stored<'m>,
}

fn hc_parts<'h>(h: &'h Hc<'_>) -> HcParts<'h> {
    HcParts {
        read: &h.read,
        write: &h.write,
        mix: &h.mix,
        norm: &h.norm,
    }
}

/// The output gate, per-head RMS norm and scale of `n` tokens' delta-rule output (`out`, `gate`: `n` rows of `h * dv`).
fn gate_norm(norm: &[f32], dv: usize, eps: f32, out: &mut [f32], gate: &[f32]) -> Vec<f32> {
    let width = norm.len();
    let mut normed = vec![0f32; out.len()];
    let ones = vec![1f32; dv];
    for ((out, normed), gate) in out
        .chunks_mut(width)
        .zip(normed.chunks_mut(width))
        .zip(gate.chunks(width))
    {
        for (o, &gt) in out.iter_mut().zip(gate) {
            *o *= silu(gt);
        }
        for (head, c) in out.chunks(dv).enumerate() {
            rms_norm_weighted(c, &ones, eps, &mut normed[head * dv..(head + 1) * dv]);
        }
        for (o, &w) in normed.iter_mut().zip(norm) {
            *o *= w;
        }
    }
    normed
}

/// What a GDP block keeps of a verify window: the convolution's inputs, with the history before the window in front, and every
/// token's step.
struct GdpWindow {
    raw: Vec<f32>,
    steps: Vec<GdpStep>,
}

/// What [`NemoChonk::rewind`] needs of a window of tokens (S26-R010).
pub struct Window {
    /// The position of its first token, and how many it has.
    from: u32,
    tokens: usize,
    /// One for each GDP block, in order.
    blocks: Vec<GdpWindow>,
}

/// What the routed half of a MoE FFN hands to the closing half.
struct Routed {
    latent: Vec<f32>,
    ids: Vec<i32>,
    weights: Vec<f32>,
}

/// The FFN on `n` activations (`x`: `n` rows).
fn relu_ffn(f: &ReluFfn<'_>, x: &[f32]) -> Vec<f32> {
    let n = x.len() / f.up.cols;
    // a device that holds both matrices does the whole FFN in one submission
    if crate::offload::active()
        && let (Some(up), Some(down)) = (f.up.stored(), f.down.stored())
    {
        let mut out = vec![0f32; n * f.down.rows];
        if crate::offload::try_ffn(up, down, x, 1.0 / RELU_CLAMP, RELU_CLAMP, &mut out) {
            return out;
        }
    }
    let mut h = vec![0f32; n * f.up.rows];
    Matrix::matvec_batch(&mut [(&f.up, &mut h)], x);
    relu_sq_clamped(&mut h);
    let mut out = vec![0f32; n * f.down.rows];
    Matrix::matvec_batch(&mut [(&f.down, &mut out)], &h);
    out
}

/// One expert on one latent vector.
fn expert_one(m: &MoeFfn<'_>, ex: usize, x: &[f32]) -> Vec<f32> {
    let (up, down) = (m.up.get(ex), m.down.get(ex));
    let mut h = vec![0f32; up.rows];
    up.matvec(x, &mut h);
    relu_sq_clamped(&mut h);
    let mut o = vec![0f32; down.rows];
    down.matvec(&h, &mut o);
    o
}

/// The experts of several tokens: one task per chosen expert, which reads its weights once for all the tokens that chose it.
fn expert_runs_chunk(
    m: &MoeFfn<'_>,
    picks: &[(Vec<usize>, Vec<f32>)],
    lats: &[&[f32]],
    skip: &[bool],
) -> Vec<(usize, usize, Vec<f32>)> {
    // (expert, token, slot), grouped by expert; `skip` names the items (in token, slot order) the device runs
    let mut work: Vec<(usize, usize, usize)> = picks
        .iter()
        .enumerate()
        .flat_map(|(t, (sel, _))| sel.iter().enumerate().map(move |(slot, &ex)| (ex, t, slot)))
        .enumerate()
        .filter(|&(item, _)| skip.get(item) != Some(&true))
        .map(|(_, w)| w)
        .collect();
    work.sort_unstable();
    let groups: Vec<&[(usize, usize, usize)]> = work.chunk_by(|a, b| a.0 == b.0).collect();
    groups
        .par_iter()
        .flat_map_iter(|group| {
            let (ex, t, slot) = group[0];
            if group.len() == 1 {
                return vec![(t, slot, expert_one(m, ex, lats[t]))];
            }
            let (up, down) = (m.up.get(ex), m.down.get(ex));
            let k = group.len();
            let mut x = Vec::new();
            for &(_, t, _) in *group {
                x.extend_from_slice(lats[t]);
            }
            let mut h = vec![0f32; k * up.rows];
            up.matmul(&x, k, &mut h);
            relu_sq_clamped(&mut h);
            let mut o = vec![0f32; k * down.rows];
            down.matmul(&h, k, &mut o);
            group
                .iter()
                .zip(o.chunks(down.rows))
                .map(|(&(_, t, slot), o)| (t, slot, o.to_vec()))
                .collect()
        })
        .collect()
}

/// Runs every chosen expert of `picks`, `lat` holding the tokens' inputs one after the other: a registered device takes the
/// ones it holds (S27-R018) while `cpu(skip)` computes the items `skip` does not name.
fn with_experts_device(
    m: &MoeFfn<'_>,
    picks: &[(Vec<usize>, Vec<f32>)],
    lat: &[f32],
    cpu: impl Fn(&[bool]) -> Vec<(usize, usize, Vec<f32>)>,
) -> Vec<(usize, usize, Vec<f32>)> {
    if !crate::offload::active() {
        return cpu(&[]);
    }
    with_experts_on(m, picks, lat, cpu, &mut |job, rest| {
        crate::offload::try_experts(job, rest)
    })
}

/// What runs the items of a launch that it holds, calling back for the others: [`crate::offload::try_experts`], or a device
/// form's own store (S27-R036).
#[doc(hidden)]
pub type ExpertDevice<'d> = dyn FnMut(
        &crate::offload::Experts<'_>,
        &mut dyn FnMut(&[bool]),
    ) -> Option<crate::offload::ExpertRuns>
    + 'd;

/// [`with_experts_device`] on `device`.
fn with_experts_on(
    m: &MoeFfn<'_>,
    picks: &[(Vec<usize>, Vec<f32>)],
    lat: &[f32],
    cpu: impl Fn(&[bool]) -> Vec<(usize, usize, Vec<f32>)>,
    device: &mut ExpertDevice<'_>,
) -> Vec<(usize, usize, Vec<f32>)> {
    let (Some(up), Some(down)) = (m.up.stack(), m.down.stack()) else {
        return cpu(&[]);
    };
    let at: Vec<(usize, usize)> = picks
        .iter()
        .enumerate()
        .flat_map(|(t, (sel, _))| (0..sel.len()).map(move |slot| (t, slot)))
        .collect();
    let ids: Vec<usize> = picks.iter().flat_map(|(sel, _)| sel.clone()).collect();
    let token: Vec<usize> = at.iter().map(|&(t, _)| t).collect();
    let job = crate::offload::Experts {
        up,
        down,
        ids: &ids,
        token: &token,
        x: lat,
        inv: 1.0 / RELU_CLAMP,
        clamp: RELU_CLAMP,
    };
    let mut done = Vec::new();
    match device(&job, &mut |held| done = cpu(held)) {
        None => done = cpu(&[]),
        Some((held, Some(out))) => {
            for ((&(t, slot), o), _) in at
                .iter()
                .zip(out.chunks(down.rows))
                .zip(&held)
                .filter(|(_, h)| **h)
            {
                done.push((t, slot, o.to_vec()));
            }
        }
        Some((held, None)) => {
            let others: Vec<bool> = held.iter().map(|h| !h).collect();
            done.extend(cpu(&others));
        }
    }
    done
}

/// The cells of the `k` best `scores` in ascending order, all of them when there are no more: the set `top_k` gives, ties to the
/// lower cell. A NaN is worse than every number. Cells are counted in 32 bits, as positions are.
///
/// Only the set matters, so this selects instead of sorting, on integers that hold the score and the cell: comparing cells by a
/// look into `scores` cost 9% of a token at 64k (ADR 0058, "Long context").
#[must_use]
pub fn best_cells(scores: &[f32], k: usize) -> Vec<usize> {
    if scores.len() <= k {
        return (0..scores.len()).collect();
    }
    let Some(last) = k.checked_sub(1) else {
        return Vec::new();
    };
    // smaller is better: the score's bits in descending order of value, then the cell
    let key = |(cell, &score): (usize, &f32)| {
        // `+ 0.0` turns -0.0 into the 0.0 it is equal to
        let bits = (score + 0.0).to_bits();
        let descending = if score.is_nan() {
            u32::MAX
        } else if bits >> 31 == 1 {
            bits
        } else {
            !(bits | 1 << 31)
        };
        (u64::from(descending) << 32) | cell as u64
    };
    let mut keys: Vec<u64> = scores.iter().enumerate().map(key).collect();
    keys.select_nth_unstable(last);
    let mut cells: Vec<usize> = keys[..k].iter().map(|&key| key as u32 as usize).collect();
    cells.sort_unstable();
    cells
}

/// The cells below `cells` that any list in `chosen` names, ascending; the lists then name places in that list instead.
fn only_used_rows(chosen: &mut [Vec<usize>], cells: usize) -> Vec<usize> {
    let mut place = vec![usize::MAX; cells];
    for &cell in chosen.iter().flatten() {
        place[cell] = 0;
    }
    let mut rows = Vec::new();
    for (cell, place) in place.iter_mut().enumerate() {
        if *place == 0 {
            *place = rows.len();
            rows.push(cell);
        }
    }
    for cell in chosen.iter_mut().flatten() {
        *cell = place[*cell];
    }
    rows
}

/// The rows `rows` of `store`, `width` values each, one behind the other.
fn read_rows(
    store: &KvStore,
    rows: &[usize],
    width: usize,
    pool: Option<&rayon::ThreadPool>,
) -> Vec<f32> {
    const TASK: usize = 128;
    let mut out = vec![0f32; rows.len() * width];
    let read = |(rows, out): (&[usize], &mut [f32])| {
        for (&row, out) in rows.iter().zip(out.chunks_mut(width)) {
            store.read(row * width, out, width);
        }
    };
    match pool {
        Some(pool) if rows.len() > TASK => pool.install(|| {
            rows.par_chunks(TASK)
                .zip(out.par_chunks_mut(TASK * width))
                .for_each(read);
        }),
        _ => read((rows, &mut out)),
    }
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
        let k = Keys::of(set, &[ARCH])?;
        let (hp, widths) = NemoChonkHparams::read(&k)?;
        let NemoChonkHparams {
            n_layer, n_embd, ..
        } = hp;
        let BlockWidths {
            n_kv,
            n_ff,
            n_ff_exp,
        } = widths;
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
                    conv: by_lag(
                        &f32_tensor(set, &t("ssm_conv1d.weight"), hp.conv_dim() * hp.conv_kernel)?,
                        hp.conv_kernel,
                    ),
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
            // the widths say whether a block has an FFN; going by the tensors would run a damaged file without it
            let has_ffn = n_ff[il] > 0 || n_ff_exp[il] > 0;
            if !has_ffn && set.tensor_info(&t("ffn_norm.weight")).is_some() {
                return Err(ModelError::Hparam(format!(
                    "{} is there, but the block's FFN widths are 0",
                    t("ffn_norm.weight")
                )));
            }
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
        let gib = strata_gguf::switch::number::<u64>("STRATA_ROUTE_TRACE_MAX_GIB")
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

    /// The gated delta-rule mixer on `n` tokens (`cur`: `n` rows of `n_embd`): the projections and the output projection are
    /// taken together, the recurrence token by token in order. `keep` takes what a rewind needs.
    fn gdp_mix(
        &self,
        g: &Gdp<'_>,
        st: &mut LinearState,
        cur: &[f32],
        keep: Option<&mut Vec<GdpWindow>>,
    ) -> Vec<f32> {
        let _t = prof::span(Phase::Gdp);
        let hp = &self.hp;
        let (h, dk, dv, r) = (hp.gdp_heads, hp.gdp_dk, hp.gdp_dv, HOUSEHOLDER);
        let n = cur.len() / hp.n_embd;
        let cd = hp.conv_dim();
        let (nq, nk, nv) = (h * dk, h * dk * r, h * dv * r);
        // every projection of these activations in one group (a device runs it as one submission)
        let mut q = vec![0f32; n * nq];
        let mut k = vec![0f32; n * nk];
        let mut v = vec![0f32; n * nv];
        let mut beta = vec![0f32; n * h * r];
        let mut alpha = vec![0f32; n * h];
        let mut gate = vec![0f32; n * h * dv];
        Matrix::matvec_batch(
            &mut [
                (&g.q, &mut q),
                (&g.k, &mut k),
                (&g.v, &mut v),
                (&g.beta, &mut beta),
                (&g.alpha, &mut alpha),
                (&g.gate, &mut gate),
            ],
            cur,
        );
        // the convolution reads the raw projections of the last `kernel - 1` tokens: with the carried columns in front of
        // this run's, every token's window is there, so the tokens do not wait for each other
        let hist = (hp.conv_kernel - 1) * cd;
        let mut raw = vec![0f32; hist + n * cd];
        raw[..hist].copy_from_slice(&st.conv);
        for (t, row) in raw[hist..].chunks_mut(cd).enumerate() {
            // q | k (step, head, dk) | v (step, head, dv), the channel order of the convolution
            row[..nq].copy_from_slice(&q[t * nq..(t + 1) * nq]);
            row[nq..nq + nk].copy_from_slice(&k[t * nk..(t + 1) * nk]);
            row[nq + nk..].copy_from_slice(&v[t * nv..(t + 1) * nv]);
        }
        st.conv.copy_from_slice(&raw[n * cd..]);
        let inputs = |t: usize, pool: Option<&rayon::ThreadPool>| {
            self.gdp_inputs(
                g,
                &raw[t * cd..t * cd + hist + cd],
                &beta[t * h * r..(t + 1) * h * r],
                &alpha[t * h..(t + 1) * h],
                pool,
            )
        };
        let side = crate::threads::side_pool();
        let steps: Vec<GdpStep> = match side {
            Some(pool) if n > 1 => {
                pool.install(|| (0..n).into_par_iter().map(|t| inputs(t, None)).collect())
            }
            _ => (0..n).map(|t| inputs(t, side)).collect(),
        };
        // the delta rule: the heads share nothing, and each takes the tokens in order
        let mut out = vec![0f32; n * h * dv];
        let width = dv * dk;
        match crate::threads::side_pool() {
            // a token alone too: the heads are enough work for the side pool
            Some(pool) => {
                let mut per_head: Vec<Vec<&mut [f32]>> =
                    (0..h).map(|_| Vec::with_capacity(n)).collect();
                for row in out.chunks_mut(h * dv) {
                    for (list, part) in per_head.iter_mut().zip(row.chunks_mut(dv)) {
                        list.push(part);
                    }
                }
                pool.install(|| {
                    st.s.par_chunks_mut(width)
                        .zip(per_head)
                        .enumerate()
                        .for_each(|(head, (s, outs))| {
                            for (step, out) in steps.iter().zip(outs) {
                                self.delta_rule(head, step, s, out);
                            }
                        });
                });
            }
            _ => {
                for (step, out) in steps.iter().zip(out.chunks_mut(h * dv)) {
                    for (head, (s, out)) in
                        st.s.chunks_mut(width).zip(out.chunks_mut(dv)).enumerate()
                    {
                        self.delta_rule(head, step, s, out);
                    }
                }
            }
        }
        if let Some(keep) = keep {
            keep.push(GdpWindow { raw, steps });
        }
        // output gate, per-head RMS norm, scale
        let normed = gate_norm(&g.norm, dv, hp.eps, &mut out, &gate);
        let mut res = vec![0f32; n * hp.n_embd];
        Matrix::matvec_batch(&mut [(&g.o, &mut res)], &normed);
        res
    }

    /// What one token brings to the delta rule: the causal convolution over `window` (the raw projections of the last
    /// `kernel - 1` tokens and this one, oldest first), then the normalised queries and keys, the values, the update rates
    /// and the decays. `pool` shares out the channels of a token that runs alone.
    fn gdp_inputs(
        &self,
        g: &Gdp<'_>,
        window: &[f32],
        beta: &[f32],
        alpha: &[f32],
        pool: Option<&rayon::ThreadPool>,
    ) -> GdpStep {
        let hp = &self.hp;
        let (h, dk, r) = (hp.gdp_heads, hp.gdp_dk, HOUSEHOLDER);
        let cd = hp.conv_dim();
        // lag by lag over the channels (`g.conv` is stored that way), so the loop vectorises; each channel adds its lags in
        // the same order as a loop over channels would
        let mut mixed = vec![0f32; cd];
        let channels = |from: usize, out: &mut [f32]| {
            for (w, x) in g.conv.chunks_exact(cd).zip(window.chunks_exact(cd)) {
                let at = from..from + out.len();
                for ((m, &w), &x) in out.iter_mut().zip(&w[at.clone()]).zip(&x[at]) {
                    *m += x * w;
                }
            }
            for m in out {
                *m = silu(*m);
            }
        };
        match pool {
            Some(pool) => pool.install(|| {
                mixed
                    .par_chunks_mut(CHANNELS_PER_TASK)
                    .enumerate()
                    .for_each(|(i, out)| channels(i * CHANNELS_PER_TASK, out));
            }),
            None => channels(0, &mut mixed),
        }

        let mut q = mixed[..h * dk].to_vec();
        let mut k = mixed[h * dk..h * dk * (1 + r)].to_vec();
        let v = mixed[h * dk * (1 + r)..].to_vec();
        for c in q.chunks_mut(dk) {
            l2_norm(c, GDP_L2_EPS);
        }
        for c in k.chunks_mut(dk) {
            l2_norm(c, GDP_L2_EPS);
        }
        let beta = beta.iter().map(|&b| sigmoid(b)).collect();
        let decay = (0..h)
            .map(|i| {
                let mut gv = softplus(alpha[i] + g.dt_b[i]) * g.a[i];
                if hp.decay_min < 0.0 {
                    gv = gv.clamp(hp.decay_min, 0.0);
                }
                gv.exp()
            })
            .collect();
        GdpStep {
            q,
            k,
            v,
            beta,
            decay,
        }
    }

    /// The delta rule of one head for one token on its state `s` (`dv` rows of `dk`): `r` updates, the decay on the first,
    /// the read into `out` on the last.
    fn delta_rule(&self, head: usize, step: &GdpStep, s: &mut [f32], out: &mut [f32]) {
        let hp = &self.hp;
        let (h, dk, dv, r) = (hp.gdp_heads, hp.gdp_dk, hp.gdp_dv, HOUSEHOLDER);
        let scale = 1.0 / (dk as f32).sqrt();
        for x in s.iter_mut() {
            *x *= step.decay[head];
        }
        for i in 0..r {
            let kk = &step.k[(i * h + head) * dk..(i * h + head + 1) * dk];
            let vv = &step.v[(i * h + head) * dv..(i * h + head + 1) * dv];
            let b = step.beta[i * h + head];
            for j in 0..dv {
                let row = &mut s[j * dk..(j + 1) * dk];
                let sk = dot(row, kk);
                let d = (vv[j] - sk) * b;
                axpy(row, kk, d);
                if i == r - 1 {
                    let qh = &step.q[head * dk..(head + 1) * dk];
                    out[j] = dot(row, qh) * scale;
                }
            }
        }
    }

    /// The tensors of block `il`'s GDP mixer; `None` for another kind of block or a matrix that is not as stored.
    #[doc(hidden)]
    #[must_use]
    pub fn gdp_block(&self, il: usize) -> Option<GdpBlock<'_>> {
        let Mixer::Gdp(g) = &self.blocks.get(il)?.mixer else {
            return None;
        };
        Some(GdpBlock {
            q: g.q.stored()?,
            k: g.k.stored()?,
            v: g.v.stored()?,
            beta: g.beta.stored()?,
            alpha: g.alpha.stored()?,
            gate: g.gate.stored()?,
            o: g.o.stored()?,
            conv: &g.conv,
            a: &g.a,
            dt_b: &g.dt_b,
            norm: &g.norm,
        })
    }

    /// [`Self::gdp_mix`] on block `il`, the reference of a device form (S27-R029): `cur` is `n` normed rows.
    #[doc(hidden)]
    pub fn gdp_mix_reference(
        &self,
        il: usize,
        st: &mut LinearState,
        cur: &[f32],
    ) -> Option<Vec<f32>> {
        match &self.blocks.get(il)?.mixer {
            Mixer::Gdp(g) => Some(self.gdp_mix(g, st, cur, None)),
            Mixer::Attn(_) => None,
        }
    }

    /// [`Self::gdp_inputs`] on block `il`: `window` is `conv_kernel` rows of raw projections, oldest first.
    #[doc(hidden)]
    #[must_use]
    pub fn gdp_inputs_reference(
        &self,
        il: usize,
        window: &[f32],
        beta: &[f32],
        alpha: &[f32],
    ) -> Option<GdpStep> {
        match &self.blocks.get(il)?.mixer {
            Mixer::Gdp(g) => Some(self.gdp_inputs(g, window, beta, alpha, None)),
            Mixer::Attn(_) => None,
        }
    }

    /// The delta rule of every head over `steps` on the state `s` (`[head][dv][dk]`): `n` rows of `h * dv`.
    #[doc(hidden)]
    #[must_use]
    pub fn gdp_delta_reference(&self, steps: &[GdpStep], s: &mut [f32]) -> Vec<f32> {
        let (h, dk, dv) = (self.hp.gdp_heads, self.hp.gdp_dk, self.hp.gdp_dv);
        let mut out = vec![0f32; steps.len() * h * dv];
        for (step, out) in steps.iter().zip(out.chunks_mut(h * dv)) {
            for (head, (s, out)) in s.chunks_mut(dv * dk).zip(out.chunks_mut(dv)).enumerate() {
                self.delta_rule(head, step, s, out);
            }
        }
        out
    }

    /// The gate and head norm of block `il` on the delta rule's output.
    #[doc(hidden)]
    #[must_use]
    pub fn gdp_head_reference(&self, il: usize, out: &[f32], gate: &[f32]) -> Option<Vec<f32>> {
        match &self.blocks.get(il)?.mixer {
            Mixer::Gdp(g) => {
                let mut out = out.to_vec();
                Some(gate_norm(
                    &g.norm,
                    self.hp.gdp_dv,
                    self.hp.eps,
                    &mut out,
                    gate,
                ))
            }
            Mixer::Attn(_) => None,
        }
    }

    /// The sparse attention mixer on `n` tokens: the projections are taken together, the cache grows and is read token by token.
    fn attn_mix(&self, m: &Mqa<'_>, c: &mut KvCache, cur: &[f32]) -> Vec<f32> {
        let _t = prof::span(Phase::Attention);
        let hp = &self.hp;
        let (nh, hd) = (hp.n_head, hp.head_dim);
        let n = cur.len() / hp.n_embd;
        let mut q = vec![0f32; n * nh * hd];
        let mut kv_ = vec![0f32; n * hd];
        let mut vv = vec![0f32; n * hd];
        let mut ik_raw = vec![0f32; n * hp.idx_dim];
        Matrix::matvec_batch(
            &mut [
                (&m.q, &mut q),
                (&m.k, &mut kv_),
                (&m.v, &mut vv),
                (&m.idx.k, &mut ik_raw),
            ],
            cur,
        );
        // the cells each token of this run sees: the ones before it and its own
        let first = c.k.len() / hd + 1;
        // the indexer's queries and head weights, taken together once any token of this run sees more than `top_k` cells
        let (ih, id) = (hp.idx_heads, hp.idx_dim);
        let (mut iq, mut iw) = (Vec::new(), Vec::new());
        if first + n - 1 > hp.idx_top_k {
            let mut qn = vec![0f32; cur.len()];
            for (x, o) in cur.chunks(hp.n_embd).zip(qn.chunks_mut(hp.n_embd)) {
                layer_norm(x, &m.idx.q_norm, &m.idx.q_norm_b, hp.ln_eps, o);
            }
            iq = vec![0f32; n * ih * id];
            Matrix::matvec_batch(&mut [(&m.idx.q_b, &mut iq)], &qn);
            iw = vec![0f32; n * ih];
            Matrix::matvec_batch(&mut [(&m.idx.proj, &mut iw)], cur);
            let ws = indexer::weight_scale(id, ih);
            iw.iter_mut().for_each(|v| *v *= ws);
        }
        // every key, value and indexer key of the run joins the cache; a token then reads its own prefix of it
        c.index.dim = id;
        c.index.ratio = RAW_ONLY_RATIO;
        for t in 0..n {
            let mut ik = vec![0f32; id];
            layer_norm(
                &ik_raw[t * id..(t + 1) * id],
                &m.idx.k_norm,
                &m.idx.k_norm_b,
                hp.ln_eps,
                &mut ik,
            );
            c.index.raw.extend_from_slice(&ik);
            c.k.push(&kv_[t * hd..(t + 1) * hd], hd);
            c.v.push(&vv[t * hd..(t + 1) * hd], hd);
        }
        let raw = &c.index.raw;
        let cells = |t: usize, pool: Option<&rayon::ThreadPool>| {
            // a run that `top_k` cells hold has no queries
            let part = |v: &[f32], each: usize| match v.is_empty() {
                true => 0..0,
                false => t * each..(t + 1) * each,
            };
            let (q, w) = (&iq[part(&iq, ih * id)], &iw[part(&iw, ih)]);
            self.attn_cells(raw, first + t, q, w, pool)
        };
        // several tokens share nothing but what they read, so each runs on its own; one alone has its cells and heads handed out
        let side = crate::threads::side_pool();
        let mut chosen: Vec<Vec<usize>> = match side {
            Some(pool) if n > 1 => {
                pool.install(|| (0..n).into_par_iter().map(|t| cells(t, None)).collect())
            }
            _ => (0..n).map(|t| cells(t, side)).collect(),
        };
        // an `F32` cache is read where it is; of another format the rows some token reads are converted, and no others
        let (kbuf, vbuf) = if let (KvStore::F32(k), KvStore::F32(v)) = (&c.k, &c.v) {
            (Cow::Borrowed(&k[..]), Cow::Borrowed(&v[..]))
        } else {
            let rows = only_used_rows(&mut chosen, first + n - 1);
            let get = |store| Cow::Owned(read_rows(store, &rows, hd, side));
            (get(&c.k), get(&c.v))
        };
        let mut att = vec![0f32; n * nh * hd];
        let read = |(t, att): (usize, &mut [f32]), pool: Option<&rayon::ThreadPool>| {
            let q = &q[t * nh * hd..(t + 1) * nh * hd];
            self.attn_heads(q, &kbuf, &vbuf, &chosen[t], att, pool);
        };
        match side {
            Some(pool) if n > 1 => pool.install(|| {
                att.par_chunks_mut(nh * hd)
                    .enumerate()
                    .for_each(|token| read(token, None));
            }),
            _ => att
                .chunks_mut(nh * hd)
                .enumerate()
                .for_each(|token| read(token, side)),
        }
        let mut res = vec![0f32; n * hp.n_embd];
        Matrix::matvec_batch(&mut [(&m.o, &mut res)], &att);
        res
    }

    /// The cells a token reads, out of the first `cells`: all of them, or the best `top_k` by the lightning indexer (`iq`
    /// its queries, `w` its head weights) once the context is longer.
    fn attn_cells(
        &self,
        raw: &[f32],
        cells: usize,
        iq: &[f32],
        w: &[f32],
        pool: Option<&rayon::ThreadPool>,
    ) -> Vec<usize> {
        let hp = &self.hp;
        if cells <= hp.idx_top_k {
            return (0..cells).collect();
        }
        let id = hp.idx_dim;
        let score = |p: usize| indexer::score(iq, w, &raw[p * id..(p + 1) * id]);
        // one score per cell, independent of the others
        let scores: Vec<f32> = match pool {
            Some(pool) => pool.install(|| {
                (0..cells)
                    .into_par_iter()
                    .with_min_len(512)
                    .map(score)
                    .collect()
            }),
            None => (0..cells).map(score).collect(),
        };
        best_cells(&scores, hp.idx_top_k)
    }

    /// One token's heads over the chosen cells, into `att`.
    fn attn_heads(
        &self,
        q: &[f32],
        kbuf: &[f32],
        vbuf: &[f32],
        chosen: &[usize],
        att: &mut [f32],
        pool: Option<&rayon::ThreadPool>,
    ) {
        let (nh, hd) = (self.hp.n_head, self.hp.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        // the heads share K and V and nothing else. A task takes several heads and walks the cells once for all of them, so
        // each K and V row comes from the far caches once instead of once per head; every head sees the cells in order.
        let group = |(g, out): (usize, &mut [f32])| {
            let heads = out.len() / hd;
            let qs = &q[g * HEADS_PER_TASK * hd..][..heads * hd];
            let mut scores = vec![0f32; heads * chosen.len()];
            for (at, &p) in chosen.iter().enumerate() {
                let key = &kbuf[p * hd..(p + 1) * hd];
                for (h, qh) in qs.chunks(hd).enumerate() {
                    scores[h * chosen.len() + at] = dot(qh, key) * scale;
                }
            }
            for row in scores.chunks_mut(chosen.len()) {
                softmax(row);
            }
            let value = |p: usize| &vbuf[p * hd..(p + 1) * hd];
            let (fours, rest) = chosen.as_chunks::<4>();
            for (i, four) in fours.iter().enumerate() {
                let rows = four.map(value);
                for (h, o) in out.chunks_mut(hd).enumerate() {
                    let w = &scores[h * chosen.len() + i * 4..][..4];
                    axpy4(o, rows, [w[0], w[1], w[2], w[3]]);
                }
            }
            for (at, &p) in rest.iter().enumerate() {
                for (h, o) in out.chunks_mut(hd).enumerate() {
                    axpy(o, value(p), scores[h * chosen.len() + fours.len() * 4 + at]);
                }
            }
        };
        // worth handing out only when there is real work; the global pool is busy with this block's experts
        match pool {
            Some(pool) if chosen.len() * nh >= PARALLEL_CELLS => {
                pool.install(|| {
                    att.par_chunks_mut(HEADS_PER_TASK * hd)
                        .enumerate()
                        .for_each(group);
                });
            }
            _ => att
                .chunks_mut(HEADS_PER_TASK * hd)
                .enumerate()
                .for_each(group),
        }
    }

    /// Attention block `il`'s weights (S27-R037); `None` for another block or a folded matrix.
    #[doc(hidden)]
    #[must_use]
    pub fn attn_parts(&self, il: usize) -> Option<AttnParts<'_>> {
        let Mixer::Attn(m) = &self.blocks.get(il)?.mixer else {
            return None;
        };
        Some(AttnParts {
            q: m.q.stored()?,
            k: m.k.stored()?,
            v: m.v.stored()?,
            o: m.o.stored()?,
            q_b: m.idx.q_b.stored()?,
            idx_k: m.idx.k.stored()?,
            proj: m.idx.proj.stored()?,
            q_norm: &m.idx.q_norm,
            q_norm_b: &m.idx.q_norm_b,
            k_norm: &m.idx.k_norm,
            k_norm_b: &m.idx.k_norm_b,
        })
    }

    /// Block `il`'s vectors and dense matrices (S27-R033).
    #[doc(hidden)]
    #[must_use]
    pub fn block_parts(&self, il: usize) -> Option<BlockParts<'_>> {
        let b = self.blocks.get(il)?;
        let ffn = match (&b.ffn, &b.hc_ffn) {
            (Ffn::Dense(f), Some(h)) => FfnParts::Dense {
                hc: hc_parts(h),
                up: f.up.stored()?,
                down: f.down.stored()?,
            },
            (Ffn::Moe(m), Some(h)) => FfnParts::Moe {
                hc: hc_parts(h),
                read: &m.shortcut.0,
                norm: &m.shortcut.1,
                router: m.router.stored()?,
                latent_down: m.latent_down.stored()?,
                latent_up: m.latent_up.stored()?,
                routed_norm: &m.routed_norm,
                up: m.shared.up.stored()?,
                down: m.shared.down.stored()?,
            },
            _ => FfnParts::None,
        };
        Some(BlockParts {
            hc: hc_parts(&b.hc_attn),
            gdp: matches!(b.mixer, Mixer::Gdp(_)),
            ffn,
        })
    }

    /// The output head's vectors and matrix (S27-R033).
    #[doc(hidden)]
    #[must_use]
    pub fn head_parts(&self) -> Option<HeadParts<'_>> {
        Some(HeadParts {
            read: &self.hc_head_read,
            norm: &self.output_norm,
            output: self.output.stored()?,
        })
    }

    /// Block `il` on the residual streams of some tokens, the reference of a device form (S27-R033): the CPU engine's own
    /// step, without its window bookkeeping.
    #[doc(hidden)]
    pub fn block_reference(&self, il: usize, pos: usize, st: &mut LayerState, streams: &mut [f32]) {
        self.block_run(il, pos, st, streams, None);
    }

    /// The host's half of block `il`'s routed FFN for a device form (S27-R035): from the router logits (`[token][n_expert]`)
    /// and the latent vectors (`[token][latent]`), every chosen expert's output (`[token][slot][latent]`) and its weight
    /// (`[token][slot]`), with the CPU kernels.
    #[doc(hidden)]
    #[must_use]
    pub fn moe_host_reference(
        &self,
        il: usize,
        logits: &[f32],
        latent: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.moe_rows(il, logits, latent, None)
    }

    /// [`Self::moe_host_reference`] with the experts that `device` holds computed by it (S27-R036).
    #[doc(hidden)]
    #[must_use]
    pub fn moe_device_reference(
        &self,
        il: usize,
        logits: &[f32],
        latent: &[f32],
        device: &mut ExpertDevice<'_>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.moe_rows(il, logits, latent, Some(device))
    }

    fn moe_rows(
        &self,
        il: usize,
        logits: &[f32],
        latent: &[f32],
        device: Option<&mut ExpertDevice<'_>>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let Ffn::Moe(m) = &self.blocks.get(il)?.ffn else {
            return None;
        };
        let (ne, nl, k) = (self.hp.n_expert, m.latent_down.rows, self.hp.n_expert_used);
        let picks: Vec<_> = logits.chunks(ne).map(|l| self.route(m, l)).collect();
        let lats: Vec<&[f32]> = latent.chunks(nl).collect();
        if picks.len() != lats.len() {
            return None;
        }
        let mut rows = vec![0f32; picks.len() * k * nl];
        let cpu = |skip: &[bool]| expert_runs_chunk(m, &picks, &lats, skip);
        let done = match device {
            Some(device) => with_experts_on(m, &picks, latent, cpu, device),
            None => cpu(&[]),
        };
        for (t, slot, o) in done {
            rows[(t * k + slot) * nl..][..nl].copy_from_slice(&o);
        }
        let weights = picks.into_iter().flat_map(|(_, w)| w).collect();
        Some((rows, weights))
    }

    /// The expert ids and final weights the router gives for one token.
    fn route(&self, m: &MoeFfn<'_>, logits: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let hp = &self.hp;
        let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let base = if hp.bias_on_logits { logits } else { &probs };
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
        (sel, weights)
    }

    /// The routed half of a MoE FFN on `n` tokens: router, latent projection and the chosen experts' weighted sum (in the latent
    /// space). It reads only `routed`, which no mixer changes. An expert chosen by several tokens is run for all of them by one
    /// task, so its weights are read from memory once.
    fn moe_experts(&self, m: &MoeFfn<'_>, routed: &[f32]) -> Vec<Routed> {
        if routed.len() == self.hp.n_embd {
            self.moe_experts_token(m, routed)
        } else {
            self.moe_experts_chunk(m, routed)
        }
    }

    /// [`Self::moe_experts`] for one token: the decode step. Kept apart from the chunk form: sharing one body, however it was
    /// split, cost 1 to 2 ms of expert time per token on the real file (more idle scheduling in the pool, same kernel time).
    fn moe_experts_token(&self, m: &MoeFfn<'_>, routed: &[f32]) -> Vec<Routed> {
        let hp = &self.hp;
        let mut picks = Vec::new();
        let mut lats = Vec::new();
        for x in routed.chunks(hp.n_embd) {
            let mut logits = vec![0f32; hp.n_expert];
            m.router.matvec(x, &mut logits);
            picks.push(self.route(m, &logits));
            let mut lat = vec![0f32; m.latent_down.rows];
            m.latent_down.matvec(x, &mut lat);
            lats.push(lat);
        }
        // (expert, token, slot), grouped by expert
        let mut work: Vec<(usize, usize, usize)> = picks
            .iter()
            .enumerate()
            .flat_map(|(t, (sel, _))| sel.iter().enumerate().map(move |(slot, &ex)| (ex, t, slot)))
            .collect();
        work.sort_unstable();
        let groups: Vec<&[(usize, usize, usize)]> = work.chunk_by(|a, b| a.0 == b.0).collect();
        let t_experts = prof::span(Phase::Experts);
        // one item a group for one token; `skip` names the slots the device runs
        let cpu = |skip: &[bool]| -> Vec<(usize, usize, Vec<f32>)> {
            groups
                .par_iter()
                .flat_map_iter(|group| {
                    let (up, down) = (m.up.get(group[0].0), m.down.get(group[0].0));
                    let lats = &lats;
                    group
                        .iter()
                        .filter(|&&(_, t, slot)| {
                            skip.get(t * hp.n_expert_used + slot) != Some(&true)
                        })
                        .map(move |&(_, t, slot)| {
                            let mut h = vec![0f32; up.rows];
                            up.matvec(&lats[t], &mut h);
                            relu_sq_clamped(&mut h);
                            let mut o = vec![0f32; down.rows];
                            down.matvec(&h, &mut o);
                            (t, slot, o)
                        })
                })
                .collect()
        };
        // `lats` holds one vector here: the single-token path
        let done = with_experts_device(m, &picks, lats.first().map_or(&[], Vec::as_slice), cpu);
        drop(t_experts);
        let mut runs: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); hp.n_expert_used]; picks.len()];
        for (t, slot, o) in done {
            runs[t][slot] = o;
        }
        picks
            .into_iter()
            .zip(runs)
            .zip(lats)
            .map(|(((sel, weights), runs), lat)| {
                let mut out = vec![0f32; lat.len()];
                sum_slots(&runs, &weights, &mut out);
                Routed {
                    latent: out,
                    ids: sel.iter().map(|&e| e as i32).collect(),
                    weights,
                }
            })
            .collect()
    }

    /// [`Self::moe_experts`] for several tokens.
    fn moe_experts_chunk(&self, m: &MoeFfn<'_>, routed: &[f32]) -> Vec<Routed> {
        let hp = &self.hp;
        let n = routed.len() / hp.n_embd;
        let (ne, nl) = (hp.n_expert, m.latent_down.rows);
        let mut logits = vec![0f32; n * ne];
        let mut lat = vec![0f32; n * nl];
        m.router.matmul(routed, n, &mut logits);
        m.latent_down.matmul(routed, n, &mut lat);
        let picks: Vec<_> = logits.par_chunks(ne).map(|l| self.route(m, l)).collect();
        let lats: Vec<&[f32]> = lat.chunks(nl).collect();
        let t_experts = prof::span(Phase::Experts);
        let done = with_experts_device(m, &picks, &lat, |skip| {
            expert_runs_chunk(m, &picks, &lats, skip)
        });
        drop(t_experts);
        let mut runs: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); hp.n_expert_used]; picks.len()];
        for (t, slot, o) in done {
            runs[t][slot] = o;
        }
        picks
            .into_iter()
            .zip(runs)
            .map(|((sel, weights), runs)| {
                let mut out = vec![0f32; nl];
                sum_slots(&runs, &weights, &mut out);
                Routed {
                    latent: out,
                    ids: sel.iter().map(|&e| e as i32).collect(),
                    weights,
                }
            })
            .collect()
    }

    /// The closing half of a MoE FFN: each token's routed sum, normed and projected back, plus the shared FFN's output.
    fn moe_close(&self, m: &MoeFfn<'_>, routed: &[Routed], shared: &[f32]) -> Vec<f32> {
        let len = m.latent_up.cols;
        let mut normed = vec![0f32; routed.len() * len];
        for (r, o) in routed.iter().zip(normed.chunks_mut(len)) {
            rms_norm_weighted(&r.latent, &m.routed_norm, self.hp.eps, o);
        }
        let mut up = vec![0f32; routed.len() * m.latent_up.rows];
        Matrix::matvec_batch(&mut [(&m.latent_up, &mut up)], &normed);
        up.iter().zip(shared).map(|(a, b)| a + b).collect()
    }

    /// `n` tokens through block `il` on their residual streams (`n` groups of `n_stream` rows of `n_embd`), the first at
    /// position `pos`. The block's state advances token by token in order; what does not depend on that order is taken together.
    ///
    /// In a MoE block the routed experts read the streams as they were *before* the mixer, so they run at the same time as the mixer
    /// and the shared FFN: the experts on the pool (CPU), the rest on this thread (mostly the device when an offload is attached).
    /// `keep` is [`Self::gdp_mix`]'s.
    fn block_run(
        &self,
        il: usize,
        pos: usize,
        st: &mut LayerState,
        streams: &mut [f32],
        keep: Option<&mut Vec<GdpWindow>>,
    ) {
        let b = &self.blocks[il];
        let width = self.hp.n_stream * self.hp.n_embd;
        let read_all = |streams: &[f32], w: &[f32], norm: &[f32]| -> Vec<f32> {
            if streams.len() == width {
                return self.read(streams, w, norm);
            }
            let mut out = Vec::with_capacity(streams.len() / self.hp.n_stream);
            for s in streams.chunks(width) {
                out.extend_from_slice(&self.read(s, w, norm));
            }
            out
        };
        let write_all = |streams: &mut [f32], hc: &Hc<'_>, update: &[f32]| {
            for (s, u) in streams.chunks_mut(width).zip(update.chunks(self.hp.n_embd)) {
                self.write(s, hc, u);
            }
        };
        let cur = read_all(streams, &b.hc_attn.read, &b.hc_attn.norm);
        let mix = |streams: &mut [f32]| {
            let out = match (&b.mixer, st) {
                (Mixer::Gdp(g), LayerState::Linear(s)) => self.gdp_mix(g, s, &cur, keep),
                (Mixer::Attn(a), LayerState::Attn(c)) => self.attn_mix(a, c, &cur),
                _ => unreachable!("the state kind always matches the block kind"),
            };
            write_all(streams, &b.hc_attn, &out);
            b.hc_ffn
                .as_ref()
                .map(|hc| (hc, read_all(streams, &hc.read, &hc.norm)))
        };
        match &b.ffn {
            Ffn::Moe(m) => {
                let shortcut = read_all(streams, &m.shortcut.0, &m.shortcut.1);
                let mut routed = None;
                // `in_place_scope`: this thread, which waits on the device, is not taken from the pool
                let ffn = rayon::in_place_scope(|scope| {
                    scope.spawn(|_| routed = Some(self.moe_experts(m, &shortcut)));
                    mix(streams).map(|(hc, x)| (hc, relu_ffn(&m.shared, &x)))
                });
                let (Some((hc, shared)), Some(routed)) = (ffn, routed) else {
                    return;
                };
                let out = self.moe_close(m, &routed, &shared);
                if let Some(w) = self
                    .trace
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_mut()
                {
                    for (t, r) in routed.iter().enumerate() {
                        w.layer_rows(il, pos + t, &r.ids, &r.weights);
                    }
                }
                write_all(streams, hc, &out);
            }
            ffn => {
                let Some((hc, x)) = mix(streams) else { return };
                let out = match ffn {
                    Ffn::Dense(f) => relu_ffn(f, &x),
                    _ => return,
                };
                write_all(streams, hc, &out);
            }
        }
    }

    /// Runs the embedded tokens `xs` (`n` rows) through every block and returns their streams. `st.pos` is advanced. `keep` is
    /// [`Self::gdp_mix`]'s.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    fn run_streams(
        &self,
        st: &mut SeqState,
        xs: &[f32],
        mut keep: Option<&mut Vec<GdpWindow>>,
    ) -> Result<Vec<f32>, ModelError> {
        let e = self.hp.n_embd;
        let mut streams = Vec::with_capacity(xs.len() * self.hp.n_stream);
        for x in xs.chunks(e) {
            for _ in 0..self.hp.n_stream {
                streams.extend_from_slice(x);
            }
        }
        for il in 0..self.hp.n_layer {
            let (pos, layer) = (st.pos as usize, &mut st.layers[il]);
            self.block_run(il, pos, layer, &mut streams, keep.as_deref_mut());
            ensure_finite(&streams, il, "block output")?;
        }
        st.pos += u32::try_from(xs.len() / e).unwrap_or(u32::MAX);
        Ok(streams)
    }

    /// The output read, norm and head on one token's streams after the last block.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn head(&self, streams: &[f32]) -> Result<Vec<f32>, ModelError> {
        let mut logits = Vec::new();
        self.head_rows(streams, &mut logits)?;
        Ok(logits)
    }

    /// [`Self::head`] on the streams of a chunk's tokens, all in one product: their logits go to the end of `out`, row after row.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`], whichever token it is.
    fn head_rows(&self, streams: &[f32], out: &mut Vec<f32>) -> Result<(), ModelError> {
        let _t = prof::span(Phase::Head);
        let width = self.hp.n_stream * self.hp.n_embd;
        let cur: Vec<f32> = streams
            .chunks(width)
            .flat_map(|s| self.read(s, &self.hc_head_read, &self.output_norm))
            .collect();
        let at = out.len();
        out.resize(at + streams.len() / width * self.hp.n_vocab, 0.0);
        let logits = &mut out[at..];
        Matrix::matvec_batch(&mut [(&self.output, &mut *logits)], &cur);
        ensure_finite(logits, self.hp.n_layer, "logits")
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
        let streams = self.run_streams(st, &x, None)?;
        self.head(&streams)
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<(), ModelError> {
        check_tokens(tokens, self.hp.n_vocab)
    }

    /// Runs `tokens` in chunks of [`CHUNK`], calling `each` with the streams of every token of a chunk.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    fn run_chunks(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        mut each: impl FnMut(&[f32]) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        // the router trace writes one token's records after the other's: one token per chunk while it is on
        let chunk = if self
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
        {
            1
        } else {
            CHUNK
        };
        for part in tokens.chunks(chunk) {
            let mut xs = Vec::with_capacity(part.len() * self.hp.n_embd);
            for &t in part {
                xs.extend(self.embed(t)?);
            }
            if let Some(w) = self
                .trace
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_mut()
            {
                w.begin_rows(st.pos as usize, part);
            }
            let _t = prof::tokens(part.len());
            each(&self.run_streams(st, &xs, None)?)?;
        }
        Ok(())
    }

    /// Runs `tokens` and returns the logits after the last one. The head is computed for that one only.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        if let [t] = tokens {
            return self.forward(st, *t);
        }
        let width = self.hp.n_stream * self.hp.n_embd;
        let mut last = Vec::new();
        self.run_chunks(st, tokens, |streams| {
            last = streams[streams.len() - width..].to_vec();
            Ok(())
        })?;
        self.head(&last)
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
        if let [t] = tokens {
            return self.forward(st, *t);
        }
        let mut out = Vec::with_capacity(tokens.len() * self.hp.n_vocab);
        self.run_chunks(st, tokens, |streams| self.head_rows(streams, &mut out))?;
        Ok(out)
    }

    /// As [`Self::forward_batch_all`] for a window of draft tokens, with what [`Self::rewind`] needs. Without it for one token, for
    /// more than a chunk and under a route trace (which takes the tokens one by one).
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    pub fn forward_window(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Option<Window>), ModelError> {
        let traced = self
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();
        if traced || !(2..=CHUNK).contains(&tokens.len()) {
            return Ok((self.forward_batch_all(st, tokens)?, None));
        }
        self.check_tokens(tokens)?;
        let mut xs = Vec::with_capacity(tokens.len() * self.hp.n_embd);
        for &t in tokens {
            xs.extend(self.embed(t)?);
        }
        let _t = prof::tokens(tokens.len());
        let mut window = Window {
            from: st.pos,
            tokens: tokens.len(),
            blocks: Vec::new(),
        };
        let streams = self.run_streams(st, &xs, Some(&mut window.blocks))?;
        let mut rows = Vec::with_capacity(tokens.len() * self.hp.n_vocab);
        self.head_rows(&streams, &mut rows)?;
        Ok((rows, Some(window)))
    }

    /// Puts `st`, just fed `window` on top of `ck`, at the state after the window's first `kept` tokens: the bits of restoring
    /// `ck` and feeding those tokens (S26-R010). `false`, and `st` untouched, when the three do not belong together.
    #[must_use]
    pub fn rewind(&self, st: &mut SeqState, ck: &Checkpoint, window: &Window, kept: usize) -> bool {
        let end = u64::from(window.from) + window.tokens as u64;
        let fits = ck.pos == window.from
            && u64::from(st.pos) == end
            && (1..=window.tokens).contains(&kept)
            && ck.layers.len() == st.layers.len();
        if !fits {
            return false;
        }
        let (hd, cd) = (self.hp.kv_row_width(), self.hp.conv_dim());
        let width = self.hp.gdp_dv * self.hp.gdp_dk;
        // the heads of all GDP blocks, which wait for nothing
        let mut heads = Vec::new();
        let mut blocks = window.blocks.iter();
        for (layer, ck) in st.layers.iter_mut().zip(&ck.layers) {
            match (layer, ck) {
                (LayerState::Attn(c), LayerCheckpoint::Attn(values, cells)) => {
                    c.truncate(values + kept * hd, cells + kept);
                }
                (LayerState::Linear(s), LayerCheckpoint::Linear(old)) => {
                    let Some(w) = blocks.next() else {
                        unreachable!("a window has a record for every GDP block");
                    };
                    let history = s.conv.len();
                    s.conv
                        .copy_from_slice(&w.raw[kept * cd..kept * cd + history]);
                    let states = s.s.chunks_mut(width).zip(old.s.chunks(width));
                    heads.extend(states.enumerate().map(|(h, (s, old))| (h, s, old, w)));
                }
                _ => unreachable!("a checkpoint belongs to the state it was taken from"),
            }
        }
        let head = |(head, s, old, w): (usize, &mut [f32], &[f32], &GdpWindow)| {
            s.copy_from_slice(old);
            let mut read = vec![0f32; self.hp.gdp_dv];
            for step in &w.steps[..kept] {
                self.delta_rule(head, step, s, &mut read);
            }
        };
        match crate::threads::side_pool() {
            Some(pool) => pool.install(|| heads.into_par_iter().for_each(head)),
            None => heads.into_iter().for_each(head),
        }
        st.pos = ck.pos + kept as u32;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // covers S26-R006: a compressed cache is read by row, and only where some token reads it
    #[test]
    fn the_rows_tokens_read_are_those_of_the_whole_cache() {
        const WIDTH: usize = 7; // an odd width: a packed row of 4-bit values ends in half a byte
        let cells = 900;
        let values: Vec<f32> = (0..cells * WIDTH)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
            .collect();
        // three tokens that share some cells: enough rows for several tasks, not in order of first use
        let lists: Vec<Vec<usize>> = vec![
            (300..cells).step_by(2).collect(),
            (0..cells).step_by(3).collect(),
            vec![1, 2, cells - 1],
        ];
        let mut places = lists.clone();
        let rows = only_used_rows(&mut places, cells);
        let mut used: Vec<usize> = lists.concat();
        used.sort_unstable();
        used.dedup();
        assert!(rows == used && rows.len() < cells);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for format in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            let store = KvStore::from_f32(format, &values, WIDTH);
            let whole = store.to_f32();
            for pool in [None, Some(&pool)] {
                let got = read_rows(&store, &rows, WIDTH, pool);
                for (list, places) in lists.iter().zip(&places) {
                    for (&cell, &place) in list.iter().zip(places) {
                        let (a, b) = (place * WIDTH, cell * WIDTH);
                        assert_eq!(got[a..a + WIDTH], whole[b..b + WIDTH], "{format:?} {cell}");
                    }
                }
            }
        }
    }
}
