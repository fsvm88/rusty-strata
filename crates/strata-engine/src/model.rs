//! The `qwen35moe` model: hybrid gated-delta-net / full-attention layers, MoE feed-forward (spec S04, S17).
//! Reference implementation: processes one token at a time with f32 activations.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::ops::Range;

use strata_gguf::{GgufError, GgufSet, dequantize_row};

use crate::attention::{AttnShape, KvCache, KvFormat};
use crate::blocks::{
    AttnWeights, LinearWeights, OutGate, attn_batch, attn_token, linear_batch, linear_token,
    plain_batch_layers, plain_token_layers,
};
use crate::deltanet::{LinearShape, LinearState};
use crate::layer_plan as lp;
use crate::linear::Matrix;
use crate::model_support::set_rope_scaling_fn;
use crate::moe::{DenseFfn, ExpertSet, MoeWeights, moe_forward, moe_forward_batch};
use crate::ops::rms_norm_weighted;
use crate::rope::{RopeScaling, Sections, read_rope_scaling};

/// Engine errors.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// A required GGUF key is missing or has the wrong type.
    #[error("missing or invalid GGUF key {0}")]
    Key(String),
    /// A required tensor is missing.
    #[error("missing tensor {0}")]
    Tensor(String),
    /// Tensor shape differs from the architecture's expectation.
    #[error("tensor {name}: expected dims {expected:?}, found {found:?}")]
    Shape {
        /// Tensor name.
        name: String,
        /// Expected dims.
        expected: Vec<u64>,
        /// Found dims.
        found: Vec<u64>,
    },
    /// A feature this engine does not implement yet (reported, never silently approximated).
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Unsupported architecture.
    #[error(
        "unsupported architecture {0:?} (supported: qwen35moe, qwen35, qwen4exp, qwen3moe, qwen3, qwen2moe, bailingmoe3, granitehybrid, nemotron_h_moe, lfm2moe, gemma4, gpt-oss, deepseek2, deepseek32, deepseek4, deepseek41, nemochonk, llama with experts)"
    )]
    Arch(String),
    /// Lower-level GGUF error.
    #[error(transparent)]
    Gguf(#[from] GgufError),
    /// A hyperparameter value that cannot describe a runnable model.
    #[error("invalid hyperparameter: {0}")]
    Hparam(String),
    /// Token id outside the vocabulary.
    #[error("token id {0} is outside the vocabulary")]
    BadToken(u32),
    /// A chunk with no tokens.
    #[error("cannot run an empty chunk")]
    EmptyBatch,
    /// The MTP draft layer was given a file of another architecture, or a cell was requested out of order
    /// (spec S06-R010, R014).
    #[error("MTP draft layer: {0}")]
    Mtp(String),
    /// A NaN or infinity appeared in the activations (spec S11-R012): the weights or the input are broken.
    #[error(
        "non-finite value in the {what} of layer {layer}; the model produced garbage and the request was stopped"
    )]
    NonFinite {
        /// Layer index (the number of layers for the final logits).
        layer: usize,
        /// Which activation.
        what: &'static str,
    },
    /// A logits row or residual a device step returned is not finite (spec S11-R012): a poisoned weight or an overflow.
    /// The CPU engine's per-layer [`Self::NonFinite`] check cannot run inside the HIP kernels, so the host layer checks
    /// what they return, before the sampler sees it.
    #[error(
        "non-finite {what} from a device step: {value} at index {index} of {len} (a poisoned weight or an overflow); the request was stopped"
    )]
    DeviceNonFinite {
        /// Which row ("logits", "residual").
        what: &'static str,
        /// The first non-finite value.
        value: f32,
        /// Its index.
        index: usize,
        /// How many values the row holds.
        len: usize,
    },
}

/// Fails with [`ModelError::NonFinite`] if `x` holds a NaN or infinity. One pass over a few thousand floats per layer.
pub(crate) fn ensure_finite(x: &[f32], layer: usize, what: &'static str) -> Result<(), ModelError> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(ModelError::NonFinite { layer, what })
    }
}

/// Receives named intermediate activations (names follow llama.cpp's graph callbacks, suffixed `-<layer>`).
pub trait Tracer {
    /// Called once per recorded tensor per token.
    fn trace(&mut self, name: &str, data: &[f32]);

    /// Whether `trace` does anything. Call sites that build a name with `format!` check this first, so a disabled
    /// tracer costs no allocation (S19-R061 follow-up). Defaults to `true`.
    fn enabled(&self) -> bool {
        true
    }
}

impl<F: FnMut(&str, &[f32])> Tracer for F {
    fn trace(&mut self, name: &str, data: &[f32]) {
        self(name, data);
    }
}

pub(crate) struct NoTrace;
impl Tracer for NoTrace {
    fn trace(&mut self, _: &str, _: &[f32]) {}

    fn enabled(&self) -> bool {
        false
    }
}

/// Hyperparameters.
#[derive(Debug, Clone)]
pub struct Hparams {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// KV heads.
    pub n_head_kv: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// Experts per layer (0 for the dense `qwen35`).
    pub n_expert: usize,
    /// Experts used per token (0 for the dense `qwen35`).
    pub n_expert_used: usize,
    /// Expert FFN width (0 for the dense `qwen35`).
    pub n_ff_exp: usize,
    /// Shared expert FFN width (0 for the dense `qwen35`).
    pub n_ff_shexp: usize,
    /// Dense FFN width (`feed_forward_length`; 0 for `qwen35moe`).
    pub n_ff: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// Rotated dimensions per head.
    pub n_rot: usize,
    /// RMS eps.
    pub eps: f32,
    /// Every `full_attention_interval`-th layer is full attention.
    pub full_attention_interval: usize,
    /// Linear attention shape.
    pub linear: LinearShape,
    /// Vocabulary size.
    pub n_vocab: usize,
}

enum Mixer<'a> {
    Linear {
        qkv: Matrix<'a>,
        gate: Matrix<'a>,
        conv_w: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        beta: Matrix<'a>,
        alpha: Matrix<'a>,
        norm: Vec<f32>,
        out: Matrix<'a>,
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

/// The FFN of one layer: the routed MoE with a shared expert (`qwen35moe`) or a dense SwiGLU block (`qwen35`).
enum LayerFfn<'a> {
    Moe(Box<MoeWeights<'a>>),
    Dense(DenseFfn<'a>),
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer<'a>,
    ffn: LayerFfn<'a>,
}

/// Per-layer sequence state.
#[derive(Clone)]
pub enum LayerState {
    /// Linear-attention state.
    Linear(LinearState),
    /// Attention KV cache.
    Attn(KvCache),
    /// DeepSeek V4: the raw key window, the compressors' pooling rows and the compressed blocks (spec S17h). Cloned whole
    /// by a checkpoint, like the recurrent state.
    Dsv4(crate::deepseek4::Dsv4Layer),
    /// DeepSeek V4.1: the raw key window, the pooling rows and closed blocks of a kv source layer, and (layer 0) the token
    /// history of the n-gram hash (spec S17i).
    Dsv41(crate::deepseek41::Dsv41Layer),
}

/// All state of one sequence.
#[derive(Clone)]
pub struct SeqState {
    /// Next position.
    pub pos: u32,
    /// Per-layer state.
    pub layers: Vec<LayerState>,
}

/// What a layer needs to be rolled back: recurrent state is copied, a KV cache only remembers its length.
#[derive(Clone)]
pub enum LayerCheckpoint {
    /// Copy of the recurrent state.
    Linear(LinearState),
    /// Stored values per side, and indexer cells, at the checkpoint.
    Attn(usize, usize),
    /// Copy of a DeepSeek V4 layer's window and compressor state.
    Dsv4(crate::deepseek4::Dsv4Layer),
    /// Copy of a DeepSeek V4.1 layer's state.
    Dsv41(crate::deepseek41::Dsv41Layer),
}

impl LayerState {
    /// Notes what is needed to come back to this point.
    #[must_use]
    pub fn checkpoint(&self) -> LayerCheckpoint {
        match self {
            Self::Linear(l) => LayerCheckpoint::Linear(l.clone()),
            Self::Attn(k) => LayerCheckpoint::Attn(k.k.len(), k.index.cells()),
            Self::Dsv4(l) => LayerCheckpoint::Dsv4(l.clone()),
            Self::Dsv41(l) => LayerCheckpoint::Dsv41(l.clone()),
        }
    }

    /// Returns to a checkpoint taken earlier on this same layer (cells appended since are dropped).
    pub fn restore(&mut self, ck: &LayerCheckpoint) {
        match (self, ck) {
            (Self::Linear(l), LayerCheckpoint::Linear(c)) => l.clone_from(c),
            (Self::Attn(k), LayerCheckpoint::Attn(n, cells)) => k.truncate(*n, *cells),
            (Self::Dsv4(l), LayerCheckpoint::Dsv4(c)) => l.clone_from(c),
            (Self::Dsv41(l), LayerCheckpoint::Dsv41(c)) => l.clone_from(c),
            _ => unreachable!("a checkpoint belongs to the layer it was taken from"),
        }
    }
}

/// A point of a sequence to roll back to (spec S06-R004). Cheap: no KV cells are copied.
#[derive(Clone)]
pub struct Checkpoint {
    pub(crate) pos: u32,
    pub(crate) layers: Vec<LayerCheckpoint>,
}

impl SeqState {
    /// Notes the current point.
    #[must_use]
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            pos: self.pos,
            layers: self.layers.iter().map(LayerState::checkpoint).collect(),
        }
    }

    /// Rolls back to `ck`, taken from this sequence earlier.
    pub fn restore(&mut self, ck: &Checkpoint) {
        self.pos = ck.pos;
        for (l, c) in self.layers.iter_mut().zip(&ck.layers) {
            l.restore(c);
        }
    }
}

/// A loaded model borrowing the GGUF mapping.
pub struct Qwen35Moe<'a> {
    /// Hyperparameters.
    pub hp: Hparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    /// The per-layer plan (S17-R002), built once at load from `layers`; nothing changes the layer kinds after load.
    plan: crate::layer_plan::LayerPlan,
    /// imrope sections (`rope.dimension_sections`), `None` when the key is absent (see [`read_rope_sections`]).
    pub(crate) rope_sections: Option<Sections>,
    /// The rope scaling the file carries (spec S20); flags/config replace it before any token runs.
    pub(crate) rope_scaling: RopeScaling,
}

impl Hparams {
    /// Rejects values that would divide by zero or index out of range later (spec S17-R003).
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: &str| Err(ModelError::Hparam(m.to_owned()));
        check_layer_count(self.n_layer)?;
        let positive = [
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.head_count_kv", self.n_head_kv),
            ("attention.key_length", self.head_dim),
            ("full_attention_interval", self.full_attention_interval),
            ("ssm.conv_kernel", self.linear.conv_kernel),
            ("ssm.state_size", self.linear.head_dim),
            ("ssm.group_count", self.linear.n_k_heads),
            ("ssm.time_step_rank", self.linear.n_v_heads),
            ("vocabulary size", self.n_vocab),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        // the convolution window keeps `conv_kernel - 1` columns; kernel 1 underflows the shift and the window size
        if self.linear.conv_kernel < 2 {
            return Err(ModelError::Hparam(
                "ssm.conv_kernel must be at least 2".into(),
            ));
        }
        // a dense model has no experts and a dense width; anything else must be a complete MoE description
        if !(self.n_expert == 0 && self.n_ff > 0) {
            let experts = [
                ("expert_count", self.n_expert),
                ("expert_used_count", self.n_expert_used),
                ("expert_feed_forward_length", self.n_ff_exp),
            ];
            if let Some((name, _)) = experts.iter().find(|(_, v)| *v == 0) {
                return Err(ModelError::Hparam(format!("{name} is zero")));
            }
        }
        if !self.n_head.is_multiple_of(self.n_head_kv) {
            return bad("attention.head_count is not a multiple of head_count_kv");
        }
        if self.n_expert_used > self.n_expert {
            return bad("expert_used_count exceeds expert_count");
        }
        if self.n_rot > self.head_dim || !self.n_rot.is_multiple_of(2) {
            return bad("rope.dimension_count must be even and at most key_length");
        }
        if !self.linear.n_v_heads.is_multiple_of(self.linear.n_k_heads) {
            return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
        }
        // the projection and state widths the load multiplies from the metadata (`2 * hd * nh` for the query gate);
        // a hostile pair must be a typed error, not an overflow panic or a wrapped allocation (ADR 0040)
        let attn = dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        dim_mul("2 * attention.head_count * attention.key_length", attn, 2)?;
        dim_mul(
            "attention.head_count_kv * attention.key_length",
            self.n_head_kv,
            self.head_dim,
        )?;
        let key_dim = dim_mul(
            "ssm.group_count * ssm.state_size",
            self.linear.n_k_heads,
            self.linear.head_dim,
        )?;
        let value_dim = dim_mul(
            "ssm.time_step_rank * ssm.state_size",
            self.linear.n_v_heads,
            self.linear.head_dim,
        )?;
        let conv_dim = dim_add(
            "the linear convolution width",
            dim_mul("2 * the key width", key_dim, 2)?,
            value_dim,
        )?;
        dim_mul(
            "the linear convolution window",
            self.linear.conv_kernel - 1,
            conv_dim,
        )?;
        dim_mul(
            "the linear recurrent state size",
            value_dim,
            self.linear.head_dim,
        )?;
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0)
        {
            return bad("rms epsilon and rope base must be positive and finite");
        }
        Ok(())
    }
}

pub(crate) fn key_u(set: &GgufSet, k: &str) -> Result<usize, ModelError> {
    set.get_u64(k)
        .map(|v| v as usize)
        .ok_or_else(|| ModelError::Key(k.to_owned()))
}

/// A checked dimension product (S01/S17): hyperparameters come from the file, so a hostile pair must yield a typed
/// error rather than an overflow panic in a load path (ADR 0040).
pub(crate) fn dim_mul(what: &str, a: usize, b: usize) -> Result<usize, ModelError> {
    a.checked_mul(b)
        .ok_or_else(|| ModelError::Hparam(format!("{what}: {a} * {b} overflows")))
}

/// A checked dimension sum, same rule as [`dim_mul`].
pub(crate) fn dim_add(what: &str, a: usize, b: usize) -> Result<usize, ModelError> {
    a.checked_add(b)
        .ok_or_else(|| ModelError::Hparam(format!("{what}: {a} + {b} overflows")))
}

/// The most layers a file may declare. Every architecture preallocates its layer vector from `block_count`, so a
/// hostile small file that declares a huge count would abort the process in the allocator; the largest real files are
/// two orders of magnitude below this (S17-R003).
pub(crate) const MAX_LAYER_COUNT: usize = 10_000;

/// Rejects a `block_count` too large to describe a real model.
pub(crate) fn check_layer_count(n: usize) -> Result<(), ModelError> {
    if n > MAX_LAYER_COUNT {
        return Err(ModelError::Hparam(format!(
            "block_count ({n}) exceeds the {MAX_LAYER_COUNT}-layer limit"
        )));
    }
    Ok(())
}

pub(crate) fn key_f(set: &GgufSet, k: &str) -> Result<f32, ModelError> {
    match set.get(k) {
        Some(strata_gguf::Value::F32(v)) => Ok(*v),
        Some(strata_gguf::Value::F64(v)) => Ok(*v as f32),
        _ => Err(ModelError::Key(k.to_owned())),
    }
}

/// `rope.dimension_sections` (imrope, llama.cpp `hparams.rope_sections`, S04-R021).
///
/// Absent gives `None`: every rotary pair then follows the one text position, as before this key was read. llama.cpp
/// refuses such a file (the key is required there); this engine keeps loading it, and the test generators rely on that.
/// Present, it must be exactly 4 `int32` or `uint32` values (llama.cpp's loader types), none negative, with at least one
/// of the first three positive, and with a sum of at most `head_dim` (llama.cpp asserts `sect_dims <= ne0` in
/// `ggml_mrope_cache_init`).
pub(crate) fn read_rope_sections(
    set: &GgufSet,
    k: &str,
    head_dim: usize,
) -> Result<Option<Sections>, ModelError> {
    use strata_gguf::Value;
    let Some(v) = set.get(k) else {
        return Ok(None);
    };
    let Value::Array(items) = v else {
        return Err(ModelError::Hparam(format!(
            "{k} must be an array of 4 integers"
        )));
    };
    if items.len() != 4 {
        return Err(ModelError::Hparam(format!(
            "{k} has {} values, expected 4",
            items.len()
        )));
    }
    let mut s = [0usize; 4];
    for (dst, item) in s.iter_mut().zip(items) {
        let x = match item {
            Value::I32(x) => i64::from(*x),
            Value::U32(x) => i64::from(*x),
            _ => {
                return Err(ModelError::Hparam(format!(
                    "{k} must hold int32 or uint32 values"
                )));
            }
        };
        if x < 0 {
            return Err(ModelError::Hparam(format!(
                "{k} holds the negative section {x}"
            )));
        }
        *dst = x as usize;
    }
    if s[..3].iter().all(|&x| x == 0) {
        return Err(ModelError::Hparam(format!(
            "{k} = {s:?}: no section on the t, h or w track"
        )));
    }
    let sum: usize = s.iter().sum();
    if sum > head_dim {
        return Err(ModelError::Hparam(format!(
            "{k} sums to {sum}, more than the head dimension {head_dim}"
        )));
    }
    Ok(Some(s))
}

pub(crate) fn f32_tensor(set: &GgufSet, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| ModelError::Tensor(name.to_owned()))?;
    if info.n_elements() as usize != len {
        return Err(ModelError::Shape {
            name: name.to_owned(),
            expected: vec![len as u64],
            found: info.dims.clone(),
        });
    }
    let mut out = vec![0f32; len];
    dequantize_row(info.ty, set.tensor_data(name)?, &mut out)?;
    Ok(out)
}

/// `dims` equals `want` once trailing dimensions of 1 are dropped from both: the Mistral 5 Nano file stores its matrices as
/// `[cols, rows, 1, 1]`, which has the same layout and meaning as `[cols, rows]`.
pub(crate) fn dims_match(dims: &[u64], want: &[u64]) -> bool {
    let trim = |d: &[u64]| d.iter().rposition(|&x| x != 1).map_or(0, |i| i + 1);
    dims[..trim(dims)] == want[..trim(want)]
}

pub(crate) fn matrix<'a>(
    set: &'a GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Matrix<'a>, ModelError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| ModelError::Tensor(name.to_owned()))?;
    if !dims_match(&info.dims, &[cols as u64, rows as u64]) {
        return Err(ModelError::Shape {
            name: name.to_owned(),
            expected: vec![cols as u64, rows as u64],
            found: info.dims.clone(),
        });
    }
    Ok(Matrix::new(set.tensor_data(name)?, info.ty, rows, cols)?)
}

pub(crate) fn experts<'a>(
    set: &'a GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    n: usize,
) -> Result<ExpertSet<'a>, ModelError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| ModelError::Tensor(name.to_owned()))?;
    if !dims_match(&info.dims, &[cols as u64, rows as u64, n as u64]) {
        return Err(ModelError::Shape {
            name: name.to_owned(),
            expected: vec![cols as u64, rows as u64, n as u64],
            found: info.dims.clone(),
        });
    }
    Ok(ExpertSet::new(
        set.tensor_data(name)?,
        info.ty,
        rows,
        cols,
        n,
    )?)
}

impl<'a> Qwen35Moe<'a> {
    /// Binds the model's tensors from `set`.
    ///
    /// # Errors
    /// Wrong architecture, missing keys/tensors, shape mismatches.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != "qwen35moe" && arch != "qwen35" {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let dense = arch == "qwen35";
        let p = |s: &str| format!("{arch}.{s}");
        let n_embd = key_u(set, &p("embedding_length"))?;
        let linear = LinearShape {
            conv_kernel: key_u(set, &p("ssm.conv_kernel"))?,
            head_dim: key_u(set, &p("ssm.state_size"))?,
            n_k_heads: key_u(set, &p("ssm.group_count"))?,
            n_v_heads: key_u(set, &p("ssm.time_step_rank"))?,
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        // A next-token-prediction (MTP) block makes `block_count` larger than the trunk (Ornith-1.5 has 41 blocks and
        // `nextn_predict_layers = 1`); like llama.cpp the count is kept only when the block's tensors are there. The
        // block is not run and not exposed as a draft head here (queue item Q0b).
        let n_all = key_u(set, &p("block_count"))?;
        check_layer_count(n_all)?;
        let nextn = set.get_u64(&p("nextn_predict_layers")).unwrap_or(0) as usize;
        let n_trunk = if nextn > 0
            && nextn < n_all
            && set
                .tensor_info(&format!("blk.{}.nextn.eh_proj.weight", n_all - nextn))
                .is_some()
        {
            n_all - nextn
        } else {
            n_all
        };
        let hp = Hparams {
            n_layer: n_trunk,
            n_embd,
            n_head: key_u(set, &p("attention.head_count"))?,
            n_head_kv: key_u(set, &p("attention.head_count_kv"))?,
            head_dim: key_u(set, &p("attention.key_length"))?,
            n_expert: if dense {
                0
            } else {
                key_u(set, &p("expert_count"))?
            },
            n_expert_used: if dense {
                0
            } else {
                key_u(set, &p("expert_used_count"))?
            },
            n_ff_exp: if dense {
                0
            } else {
                key_u(set, &p("expert_feed_forward_length"))?
            },
            n_ff_shexp: if dense {
                0
            } else {
                key_u(set, &p("expert_shared_feed_forward_length"))?
            },
            n_ff: if dense {
                key_u(set, &p("feed_forward_length"))?
            } else {
                0
            },
            rope_base: key_f(set, &p("rope.freq_base"))?,
            n_rot: key_u(set, &p("rope.dimension_count"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            full_attention_interval: set.get_u64(&p("full_attention_interval")).unwrap_or(4)
                as usize,
            linear,
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        // Hadamard-folded files (Ternary Bonsai, S17-R009): the folded weights read a transformed activation; only the dense
        // family is wired (the expert stacks have no transform hook)
        let hdmd = crate::hadamard::Hadamard::from_gguf(set)?;
        if hdmd.is_some() && !dense {
            return Err(ModelError::Unsupported(
                "prism.hadamard: folded expert stacks are not implemented (qwen35moe)".into(),
            ));
        }
        let gdn = Some((linear.n_v_heads, linear.n_k_heads));
        let mx = |name: &str, cols: usize, rows: usize| -> Result<Matrix<'a>, ModelError> {
            let m = matrix(set, name, cols, rows)?;
            let tx = match hdmd {
                Some(h) => h.input_for(name, cols, gdn)?,
                None => None,
            };
            Ok(m.with_input_transform(tx))
        };
        let tok_embd = {
            let m = matrix(set, "token_embd.weight", n_embd, hp.n_vocab)?;
            match hdmd {
                Some(h) => m
                    .with_row_transform(h.row_for("token_embd.weight", n_embd)?)
                    .with_input_transform(h.input_for("token_embd.weight", n_embd, gdn)?),
                None => m,
            }
        };
        let output = if set.tensor_info("output.weight").is_some() {
            mx("output.weight", n_embd, hp.n_vocab)?
        } else {
            tok_embd
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let recurrent = (il + 1) % hp.full_attention_interval != 0;
            let mixer = if recurrent {
                Mixer::Linear {
                    qkv: mx(&t("attn_qkv.weight"), n_embd, linear.conv_dim())?,
                    gate: mx(&t("attn_gate.weight"), n_embd, linear.value_dim())?,
                    conv_w: f32_tensor(
                        set,
                        &t("ssm_conv1d.weight"),
                        linear.conv_kernel * linear.conv_dim(),
                    )?,
                    dt_bias: f32_tensor(set, &t("ssm_dt.bias"), linear.n_v_heads)?,
                    a: f32_tensor(set, &t("ssm_a"), linear.n_v_heads)?,
                    beta: mx(&t("ssm_beta.weight"), n_embd, linear.n_v_heads)?,
                    alpha: mx(&t("ssm_alpha.weight"), n_embd, linear.n_v_heads)?,
                    norm: f32_tensor(set, &t("ssm_norm.weight"), linear.head_dim)?,
                    out: mx(&t("ssm_out.weight"), linear.value_dim(), n_embd)?,
                }
            } else {
                let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
                Mixer::Attn {
                    q: mx(&t("attn_q.weight"), n_embd, 2 * hd * nh)?,
                    k: mx(&t("attn_k.weight"), n_embd, hd * nkv)?,
                    v: mx(&t("attn_v.weight"), n_embd, hd * nkv)?,
                    o: mx(&t("attn_output.weight"), hd * nh, n_embd)?,
                    q_norm: f32_tensor(set, &t("attn_q_norm.weight"), hd)?,
                    k_norm: f32_tensor(set, &t("attn_k_norm.weight"), hd)?,
                }
            };
            let ffn = if dense {
                LayerFfn::Dense(DenseFfn {
                    gate: mx(&t("ffn_gate.weight"), n_embd, hp.n_ff)?,
                    up: mx(&t("ffn_up.weight"), n_embd, hp.n_ff)?,
                    down: mx(&t("ffn_down.weight"), hp.n_ff, n_embd)?,
                })
            } else {
                LayerFfn::Moe(Box::new(MoeWeights {
                    router: matrix(set, &t("ffn_gate_inp.weight"), n_embd, hp.n_expert)?,
                    gate: experts(
                        set,
                        &t("ffn_gate_exps.weight"),
                        n_embd,
                        hp.n_ff_exp,
                        hp.n_expert,
                    )?,
                    up: experts(
                        set,
                        &t("ffn_up_exps.weight"),
                        n_embd,
                        hp.n_ff_exp,
                        hp.n_expert,
                    )?,
                    down: experts(
                        set,
                        &t("ffn_down_exps.weight"),
                        hp.n_ff_exp,
                        n_embd,
                        hp.n_expert,
                    )?,
                    sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), n_embd, hp.n_ff_shexp)?,
                    sh_up: matrix(set, &t("ffn_up_shexp.weight"), n_embd, hp.n_ff_shexp)?,
                    sh_down: matrix(set, &t("ffn_down_shexp.weight"), hp.n_ff_shexp, n_embd)?,
                    sh_gate_inp: f32_tensor(set, &t("ffn_gate_inp_shexp.weight"), n_embd)?,
                }))
            };
            layers.push(Layer {
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), n_embd)?,
                post_norm: f32_tensor(set, &t("post_attention_norm.weight"), n_embd)?,
                mixer,
                ffn,
            });
        }
        let rope_sections = read_rope_sections(set, &p("rope.dimension_sections"), hp.head_dim)?;
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;
        let plan = Self::build_plan(&layers);
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", n_embd)?,
            hp,
            tok_embd,
            output,
            layers,
            plan,
            rope_sections,
            rope_scaling,
        })
    }

    /// The imrope sections (`rope.dimension_sections`) this model was loaded with, `None` when the key is absent.
    /// The device layers take them as they are (spec S19-R098).
    #[must_use]
    pub fn rope_sections(&self) -> Option<Sections> {
        self.rope_sections
    }

    /// The rope scaling the file carries (spec S20), before any flag/config override.
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    set_rope_scaling_fn! {
    /// Replaces the file's rope scaling with the configuration resolved from the flags and the config file
    /// (spec S20). Must be called before any token is run: the KV cache stores keys after rotation, so one cache
    /// must never mix two scalings.
    }

    /// Whether layer `il` is full attention (`true`) or the gated delta-net (`false`), as the engine's layer loop
    /// chooses it. `il` must be below `hp.n_layer`.
    #[must_use]
    pub fn is_attention_layer(&self, il: usize) -> bool {
        matches!(self.layers[il].mixer, Mixer::Attn { .. })
    }

    /// The per-layer structure as data (S17-R002, pass 6; see [`crate::layer_plan`]): gated delta net or gated
    /// attention, plain residuals, and a routed MoE with a shared expert and its sigmoid gate on every layer.
    #[must_use]
    pub fn layer_plan(&self) -> lp::LayerPlan {
        self.plan.clone()
    }

    /// Builds the plan from the loaded layers (called once, by `load`).
    fn build_plan(layers: &[Layer<'_>]) -> lp::LayerPlan {
        let layers = layers
            .iter()
            .map(|l| lp::LayerKind {
                mixer: match l.mixer {
                    Mixer::Linear { .. } => lp::Mixer::Linear { silu_out: true },
                    Mixer::Attn { .. } => lp::Mixer::Attention {
                        gated: true,
                        qk_norm: true,
                        bias: false,
                        sparse: false,
                    },
                },
                residual: lp::Residual::Plain,
                ffn: match l.ffn {
                    LayerFfn::Moe(_) => lp::Ffn {
                        shared_expert: true,
                        shared_gate: true,
                        dense: false,
                    },
                    LayerFfn::Dense(_) => lp::Ffn {
                        shared_expert: false,
                        shared_gate: false,
                        dense: true,
                    },
                },
                ple: false,
            })
            .collect();
        lp::LayerPlan { layers }
    }

    /// A fresh sequence state with the given KV storage format.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        let layers = self
            .layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Linear { .. } => LayerState::Linear(self.hp.linear.new_state()),
                Mixer::Attn { .. } => LayerState::Attn(KvCache::new(kv)),
            })
            .collect();
        SeqState { pos: 0, layers }
    }

    /// A fresh sequence state with full-precision KV.
    #[must_use]
    pub fn new_state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }

    /// Runs `tokens` through the model as one chunk and returns the logits of the last one.
    ///
    /// Projections and experts are computed for the whole chunk at once (each weight row is dequantised once for all
    /// tokens), while recurrent state and attention stay sequential. The result is bit-identical to calling
    /// [`Self::forward`] on each token in turn (spec S09-R001). On error the state is **unspecified**: the layers that
    /// ran before the failing one may have advanced, so the caller must discard it or restore a checkpoint.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed), or an empty chunk.
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, false)
    }

    /// As [`Self::forward_batch`], but returns the logits after every token, row after row (`tokens.len() * n_vocab`
    /// values); row `i` equals what feeding the tokens one by one would return after token `i`.
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    pub fn forward_batch_all(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, true)
    }

    fn run_batch(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        if tokens.is_empty() {
            return Err(ModelError::EmptyBatch);
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(ModelError::BadToken(bad));
        }
        let (t, e) = (tokens.len(), hp.n_embd);
        let t0 = std::time::Instant::now();
        let mut x = vec![0f32; t * e];
        for (xi, &tok) in x.chunks_mut(e).zip(tokens) {
            self.tok_embd.row_into(tok as usize, xi);
        }
        let t1 = std::time::Instant::now();
        // the layer loop runs over the plan (S17-R002, pass 8): the chunk's norms and residuals are the driver's, the
        // delta-net and attention arms and the MoE chunk call are the model's own, as before
        let base = st.pos;
        plain_batch_layers(
            &self.plan,
            hp.eps,
            |il| {
                (
                    &self.layers[il].attn_norm[..],
                    &self.layers[il].post_norm[..],
                )
            },
            &mut st.layers,
            &mut x,
            e,
            t,
            |il, state, cur, rows, mixed| match (&self.layers[il].mixer, state) {
                (
                    Mixer::Linear {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    },
                    LayerState::Linear(ls),
                ) => {
                    let w = LinearWeights {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    };
                    linear_batch(&hp.linear, ls, &w, cur, rows, hp.eps, OutGate::Silu, mixed);
                }
                (
                    Mixer::Attn {
                        q,
                        k,
                        v,
                        o,
                        q_norm,
                        k_norm,
                    },
                    LayerState::Attn(cache),
                ) => {
                    let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
                    let shape = AttnShape {
                        n_head: nh,
                        n_kv_head: nkv,
                        head_dim: hd,
                    };
                    let mut att = vec![0f32; rows * hd * nh];
                    attn_batch(
                        &AttnWeights {
                            q,
                            k,
                            v,
                            q_norm,
                            k_norm,
                        },
                        &shape,
                        cache,
                        hp.eps,
                        hp.n_rot,
                        self.rope_scaling,
                        cur,
                        rows,
                        base,
                        self.rope_sections.as_ref(),
                        |_, _, _| None,
                        &mut att,
                    );
                    o.matmul(&att, rows, mixed);
                }
                _ => unreachable!("state kind always matches the layer kind"),
            },
            |il, cur, rows, out| match &self.layers[il].ffn {
                LayerFfn::Moe(w) => moe_forward_batch(w, cur, rows, hp.n_expert_used, out),
                LayerFfn::Dense(d) => d.batch(cur, rows, out),
            },
        )?;
        let t2 = std::time::Instant::now();
        let first = if all_rows { 0 } else { t - 1 };
        let rows = t - first;
        let mut normed = vec![0f32; rows * e];
        for (n, xi) in normed.chunks_mut(e).zip(x[first * e..].chunks(e)) {
            rms_norm_weighted(xi, &self.output_norm, hp.eps, n);
        }
        let mut logits = vec![0f32; rows * hp.n_vocab];
        if rows == 1 {
            self.output.matvec(&normed, &mut logits);
        } else {
            self.output.matmul(&normed, rows, &mut logits);
        }
        crate::phases::record(crate::phases::CpuPhase::Embed, (t1 - t0).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Layers, (t2 - t1).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Head, t2.elapsed().as_secs_f64());
        ensure_finite(&logits, hp.n_layer, "logits")?;
        st.pos += t as u32;
        Ok(logits)
    }

    /// The embedding row of `token`, the first step of [`Self::forward`] (S19-R087 G6a).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed).
    pub fn embed(
        &self,
        token: u32,
        tracer: Option<&mut dyn Tracer>,
    ) -> Result<Vec<f32>, ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let hp = &self.hp;
        if token as usize >= hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; hp.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        tr.trace("model.input_embed", &x);
        Ok(x)
    }

    /// Runs the layers in `range` (half-open) on the vector `x` of the token at position `st.pos` (S19-R087 G6a).
    /// Appends that token's state to the layers in `range` only. Does not advance `st.pos`: the caller advances it
    /// once per token ([`Self::advance`]). With `0..n_layer` this is the layer loop of [`Self::forward`].
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    ///
    /// # Panics
    /// If `range` is not inside `0..n_layer`, or `x` is not `n_embd` long.
    pub fn forward_layers(
        &self,
        st: &mut SeqState,
        x: &mut [f32],
        range: Range<usize>,
        tracer: Option<&mut dyn Tracer>,
    ) -> Result<(), ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let hp = &self.hp;
        assert!(
            range.start <= range.end && range.end <= hp.n_layer,
            "layer range {range:?} outside 0..{}",
            hp.n_layer
        );
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        assert_eq!(x.len(), hp.n_embd, "hidden width");
        let pos = st.pos;
        // the loop runs over the plan (S17-R002, pass 8); the delta-net and attention arms and the MoE call are the
        // model's own, as before
        plain_token_layers(
            &self.plan,
            hp.eps,
            |il| {
                (
                    &self.layers[il].attn_norm[..],
                    &self.layers[il].post_norm[..],
                )
            },
            &mut st.layers,
            x,
            range,
            |il, state, cur, mixed, tr| match (&self.layers[il].mixer, state) {
                (
                    Mixer::Linear {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    },
                    LayerState::Linear(ls),
                ) => {
                    // the shared delta-net arm (S17-R002); `qwen35moe` traces every stage, under its layer suffix
                    let w = LinearWeights {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    };
                    linear_token(
                        &hp.linear,
                        ls,
                        &w,
                        cur,
                        hp.eps,
                        OutGate::Silu,
                        &mut |stage, data| tr.trace(&format!("{}-{il}", stage.name()), data),
                        mixed,
                    );
                }
                (
                    Mixer::Attn {
                        q,
                        k,
                        v,
                        o,
                        q_norm,
                        k_norm,
                    },
                    LayerState::Attn(cache),
                ) => {
                    let mut att = vec![0f32; hd * nh];
                    attn_token(
                        &AttnWeights {
                            q,
                            k,
                            v,
                            q_norm,
                            k_norm,
                        },
                        &AttnShape {
                            n_head: nh,
                            n_kv_head: nkv,
                            head_dim: hd,
                        },
                        cache,
                        hp.eps,
                        hp.n_rot,
                        self.rope_scaling,
                        cur,
                        pos,
                        self.rope_sections.as_ref(),
                        None,
                        &mut att,
                    );
                    tr.trace(&format!("attn_gated-{il}"), &att);
                    o.matvec(&att, mixed);
                    tr.trace(&format!("attn_output-{il}"), mixed);
                }
                _ => unreachable!("state kind always matches the layer kind"),
            },
            |il, cur, out, tr| match &self.layers[il].ffn {
                LayerFfn::Moe(w) => {
                    moe_forward(w, cur, hp.n_expert_used, out, &mut |n, d| {
                        tr.trace(&format!("{n}-{il}"), d);
                    });
                }
                LayerFfn::Dense(f) => f.token(cur, out, &mut |n, d| {
                    tr.trace(&format!("{n}-{il}"), d);
                }),
            },
            tr,
        )
    }

    /// The output norm and the output matrix on the vector `x` after the last layer: the logits (S19-R087 G6a).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    pub fn head(&self, x: &[f32], tracer: Option<&mut dyn Tracer>) -> Result<Vec<f32>, ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let hp = &self.hp;
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(x, &self.output_norm, hp.eps, &mut cur);
        tr.trace("result_norm", &cur);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        ensure_finite(&logits, hp.n_layer, "logits")?;
        tr.trace("result_output", &logits);
        Ok(logits)
    }

    /// Advances `st` past one token: the position (S19-R087 G6a). The last step of [`Self::forward`].
    pub fn advance(&self, st: &mut SeqState) {
        st.pos += 1;
    }

    /// Runs one token through the model and returns the logits: [`Self::embed`], [`Self::forward_layers`] over all
    /// layers, [`Self::head`], [`Self::advance`].
    ///
    /// # Errors
    /// [`ModelError::BadToken`].
    pub fn forward(
        &self,
        st: &mut SeqState,
        token: u32,
        tracer: Option<&mut dyn Tracer>,
    ) -> Result<Vec<f32>, ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let mut x = self.embed(token, Some(&mut *tr))?;
        self.forward_layers(st, &mut x, 0..self.hp.n_layer, Some(&mut *tr))?;
        let logits = self.head(&x, Some(tr))?;
        self.advance(st);
        Ok(logits)
    }
}

impl LayerState {
    /// Approximate heap bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match self {
            Self::Linear(l) => (l.conv.len() + l.s.len()) * 4,
            Self::Attn(k) => k.bytes(),
            Self::Dsv4(l) => l.bytes(),
            Self::Dsv41(l) => l.bytes(),
        }
    }
}

impl SeqState {
    /// Approximate heap bytes held (what a cached copy costs).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(LayerState::bytes).sum()
    }

    /// Heap bytes of the attention KV the sequence holds (keys, values and indexer keys of its attention layers, the
    /// cells written so far, and a `deepseek4` layer's whole window and compressor state); the recurrent state of linear
    /// layers is not counted (S23-R018 `kv_bytes`).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        kv_bytes(&self.layers)
    }
}

/// [`SeqState::kv_bytes`] over a layer list: `SeqState` and `SeqState4` hold the same `LayerState`, so the rule is one
/// body.
pub(crate) fn kv_bytes(layers: &[LayerState]) -> usize {
    layers
        .iter()
        .map(|l| match l {
            LayerState::Attn(k) => k.bytes(),
            LayerState::Dsv4(l) => l.bytes(),
            LayerState::Dsv41(l) => l.bytes(),
            LayerState::Linear(_) => 0,
        })
        .sum()
}

#[cfg(test)]
mod dims_tests {
    use super::dims_match;

    // covers S26-R003
    #[test]
    fn trailing_ones_are_padding() {
        assert!(dims_match(&[3072, 262_144], &[3072, 262_144]));
        assert!(dims_match(&[3072, 262_144, 1, 1], &[3072, 262_144]));
        assert!(dims_match(&[8, 4, 2, 1], &[8, 4, 2]));
        assert!(dims_match(&[8], &[8, 1]));
    }

    #[test]
    fn real_differences_still_fail() {
        assert!(!dims_match(&[3072, 262_144], &[262_144, 3072]));
        assert!(!dims_match(&[8, 4], &[8, 4, 2]));
        assert!(!dims_match(&[8, 4, 2, 1], &[8, 2, 4]));
        assert!(!dims_match(&[8, 1, 4], &[8, 4]));
    }
}
