//! The `qwen35moe` model: hybrid gated-delta-net / full-attention layers, MoE feed-forward (spec S04, S17).
//! Reference implementation: processes one token at a time with f32 activations.

use std::ops::Range;

use strata_gguf::{GgufError, GgufSet, dequantize_row};

use crate::attention::{AttnShape, KvCache, KvFormat, attend};
use crate::blocks::{OutGate, QkNormRope, delta_gates, gated_head_norm};
use crate::deltanet::{LinearShape, LinearState, conv_step, delta_step};
use crate::linear::Matrix;
use crate::moe::{ExpertSet, MoeWeights, moe_forward, moe_forward_batch};
use crate::ops::{rms_norm_weighted, softplus};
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
        "unsupported architecture {0:?} (supported: qwen35moe, qwen4exp, qwen3moe, qwen2moe, llama with experts)"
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
    /// Experts per layer.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Expert FFN width.
    pub n_ff_exp: usize,
    /// Shared expert FFN width.
    pub n_ff_shexp: usize,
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

struct Layer<'a> {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer<'a>,
    moe: MoeWeights<'a>,
}

/// Per-layer sequence state.
#[derive(Clone)]
pub enum LayerState {
    /// Linear-attention state.
    Linear(LinearState),
    /// Attention KV cache.
    Attn(KvCache),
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
}

impl LayerState {
    /// Notes what is needed to come back to this point.
    #[must_use]
    pub fn checkpoint(&self) -> LayerCheckpoint {
        match self {
            Self::Linear(l) => LayerCheckpoint::Linear(l.clone()),
            Self::Attn(k) => LayerCheckpoint::Attn(k.k.len(), k.index.cells()),
        }
    }

    /// Returns to a checkpoint taken earlier on this same layer (cells appended since are dropped).
    pub fn restore(&mut self, ck: &LayerCheckpoint) {
        match (self, ck) {
            (Self::Linear(l), LayerCheckpoint::Linear(c)) => l.clone_from(c),
            (Self::Attn(k), LayerCheckpoint::Attn(n, cells)) => k.truncate(*n, *cells),
            _ => unreachable!("a checkpoint belongs to the layer it was taken from"),
        }
    }
}

/// A point of a sequence to roll back to (spec S06-R004). Cheap: no KV cells are copied.
#[derive(Clone)]
pub struct Checkpoint {
    pos: u32,
    layers: Vec<LayerCheckpoint>,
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
        let positive = [
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.head_count_kv", self.n_head_kv),
            ("attention.key_length", self.head_dim),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("expert_feed_forward_length", self.n_ff_exp),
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

pub(crate) fn matrix<'a>(
    set: &'a GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Matrix<'a>, ModelError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| ModelError::Tensor(name.to_owned()))?;
    if info.dims != [cols as u64, rows as u64] {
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
    if info.dims != [cols as u64, rows as u64, n as u64] {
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
        if arch != "qwen35moe" {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("qwen35moe.{s}");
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
        let hp = Hparams {
            n_layer: key_u(set, &p("block_count"))?,
            n_embd,
            n_head: key_u(set, &p("attention.head_count"))?,
            n_head_kv: key_u(set, &p("attention.head_count_kv"))?,
            head_dim: key_u(set, &p("attention.key_length"))?,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used: key_u(set, &p("expert_used_count"))?,
            n_ff_exp: key_u(set, &p("expert_feed_forward_length"))?,
            n_ff_shexp: key_u(set, &p("expert_shared_feed_forward_length"))?,
            rope_base: key_f(set, &p("rope.freq_base"))?,
            n_rot: key_u(set, &p("rope.dimension_count"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            full_attention_interval: set.get_u64(&p("full_attention_interval")).unwrap_or(4)
                as usize,
            linear,
            n_vocab: tok.dims[1] as usize,
        };
        hp.validate()?;
        let tok_embd = matrix(set, "token_embd.weight", n_embd, hp.n_vocab)?;
        let output = if set.tensor_info("output.weight").is_some() {
            matrix(set, "output.weight", n_embd, hp.n_vocab)?
        } else {
            tok_embd
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let recurrent = (il + 1) % hp.full_attention_interval != 0;
            let mixer = if recurrent {
                Mixer::Linear {
                    qkv: matrix(set, &t("attn_qkv.weight"), n_embd, linear.conv_dim())?,
                    gate: matrix(set, &t("attn_gate.weight"), n_embd, linear.value_dim())?,
                    conv_w: f32_tensor(
                        set,
                        &t("ssm_conv1d.weight"),
                        linear.conv_kernel * linear.conv_dim(),
                    )?,
                    dt_bias: f32_tensor(set, &t("ssm_dt.bias"), linear.n_v_heads)?,
                    a: f32_tensor(set, &t("ssm_a"), linear.n_v_heads)?,
                    beta: matrix(set, &t("ssm_beta.weight"), n_embd, linear.n_v_heads)?,
                    alpha: matrix(set, &t("ssm_alpha.weight"), n_embd, linear.n_v_heads)?,
                    norm: f32_tensor(set, &t("ssm_norm.weight"), linear.head_dim)?,
                    out: matrix(set, &t("ssm_out.weight"), linear.value_dim(), n_embd)?,
                }
            } else {
                let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
                Mixer::Attn {
                    q: matrix(set, &t("attn_q.weight"), n_embd, 2 * hd * nh)?,
                    k: matrix(set, &t("attn_k.weight"), n_embd, hd * nkv)?,
                    v: matrix(set, &t("attn_v.weight"), n_embd, hd * nkv)?,
                    o: matrix(set, &t("attn_output.weight"), hd * nh, n_embd)?,
                    q_norm: f32_tensor(set, &t("attn_q_norm.weight"), hd)?,
                    k_norm: f32_tensor(set, &t("attn_k_norm.weight"), hd)?,
                }
            };
            let moe = MoeWeights {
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
            };
            layers.push(Layer {
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), n_embd)?,
                post_norm: f32_tensor(set, &t("post_attention_norm.weight"), n_embd)?,
                mixer,
                moe,
            });
        }
        let rope_sections = read_rope_sections(set, &p("rope.dimension_sections"), hp.head_dim)?;
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", n_embd)?,
            hp,
            tok_embd,
            output,
            layers,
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

    /// Replaces the file's rope scaling with the configuration resolved from the flags and the config file
    /// (spec S20). Must be called before any token is run: the KV cache stores keys after rotation, so one cache
    /// must never mix two scalings.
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

    /// Whether layer `il` is full attention (`true`) or the gated delta-net (`false`), as the engine's layer loop
    /// chooses it. `il` must be below `hp.n_layer`.
    #[must_use]
    pub fn is_attention_layer(&self, il: usize) -> bool {
        matches!(self.layers[il].mixer, Mixer::Attn { .. })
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
    /// [`Self::forward`] on each token in turn (spec S09-R001); the state is only updated when the whole chunk succeeds.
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
        let mut x = vec![0f32; t * e];
        for (xi, &tok) in x.chunks_mut(e).zip(tokens) {
            self.tok_embd.row_into(tok as usize, xi);
        }
        let mut cur = vec![0f32; t * e];
        let mut mixed = vec![0f32; t * e];
        for (il, layer) in self.layers.iter().enumerate() {
            for (c, xi) in cur.chunks_mut(e).zip(x.chunks(e)) {
                rms_norm_weighted(xi, &layer.attn_norm, hp.eps, c);
            }
            match (&layer.mixer, &mut st.layers[il]) {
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
                    let sh = &hp.linear;
                    let (cd, vd, nv, hd) =
                        (sh.conv_dim(), sh.value_dim(), sh.n_v_heads, sh.head_dim);
                    let (mut qkv_v, mut z) = (vec![0f32; t * cd], vec![0f32; t * vd]);
                    let (mut beta_v, mut alpha_v) = (vec![0f32; t * nv], vec![0f32; t * nv]);
                    qkv.matmul(&cur, t, &mut qkv_v);
                    gate.matmul(&cur, t, &mut z);
                    beta.matmul(&cur, t, &mut beta_v);
                    alpha.matmul(&cur, t, &mut alpha_v);
                    let mut normed = vec![0f32; t * vd];
                    for ti in 0..t {
                        let (bv, g) = delta_gates(
                            &beta_v[ti * nv..(ti + 1) * nv],
                            &alpha_v[ti * nv..(ti + 1) * nv],
                            dt_bias,
                            a,
                        );
                        let mut conv_out = vec![0f32; cd];
                        conv_step(
                            sh,
                            ls,
                            &qkv_v[ti * cd..(ti + 1) * cd],
                            conv_w,
                            &mut conv_out,
                        );
                        let mut o = vec![0f32; vd];
                        delta_step(sh, ls, &conv_out, &g, &bv, hp.eps, &mut o);
                        gated_head_norm(
                            &o,
                            &z[ti * vd..(ti + 1) * vd],
                            norm,
                            hp.eps,
                            hd,
                            OutGate::Silu,
                            &mut normed[ti * vd..(ti + 1) * vd],
                        );
                    }
                    out.matmul(&normed, t, &mut mixed);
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
                    let (mut qfull, mut kraw, mut vraw) = (
                        vec![0f32; t * 2 * hd * nh],
                        vec![0f32; t * hd * nkv],
                        vec![0f32; t * hd * nkv],
                    );
                    q.matmul(&cur, t, &mut qfull);
                    k.matmul(&cur, t, &mut kraw);
                    v.matmul(&cur, t, &mut vraw);
                    let mut att = vec![0f32; t * hd * nh];
                    let qk = QkNormRope {
                        head_dim: hd,
                        n_head: nh,
                        n_kv_head: nkv,
                        q_norm,
                        k_norm,
                        eps: hp.eps,
                        n_rot: hp.n_rot,
                        rope_scaling: self.rope_scaling,
                    };
                    for ti in 0..t {
                        let pos = st.pos + ti as u32;
                        let (qv, gate, kv) = qk.apply_with(
                            &qfull[ti * 2 * hd * nh..(ti + 1) * 2 * hd * nh],
                            &kraw[ti * hd * nkv..(ti + 1) * hd * nkv],
                            pos,
                            self.rope_sections.as_ref(),
                        );
                        attend(
                            &AttnShape {
                                n_head: nh,
                                n_kv_head: nkv,
                                head_dim: hd,
                            },
                            cache,
                            &qv,
                            &gate,
                            &kv,
                            &vraw[ti * hd * nkv..(ti + 1) * hd * nkv],
                            None,
                            &mut att[ti * hd * nh..(ti + 1) * hd * nh],
                        );
                    }
                    o.matmul(&att, t, &mut mixed);
                }
                _ => unreachable!("state kind always matches the layer kind"),
            }
            for (m, &r) in mixed.iter_mut().zip(&x) {
                *m += r;
            }
            ensure_finite(&mixed, il, "attention output")?;
            for (c, mi) in cur.chunks_mut(e).zip(mixed.chunks(e)) {
                rms_norm_weighted(mi, &layer.post_norm, hp.eps, c);
            }
            let mut ffn = vec![0f32; t * e];
            moe_forward_batch(&layer.moe, &cur, t, hp.n_expert_used, &mut ffn);
            ensure_finite(&ffn, il, "expert output")?;
            for ((xo, &f), &r) in x.iter_mut().zip(&ffn).zip(&mixed) {
                *xo = f + r;
            }
        }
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
        let e = hp.n_embd;
        assert_eq!(x.len(), e, "hidden width");
        let (mut cur, mut tmp) = (vec![0f32; e], vec![0f32; e]);
        for il in range {
            let layer = &self.layers[il];
            let sfx = |n: &str| format!("{n}-{il}");
            rms_norm_weighted(x, &layer.attn_norm, hp.eps, &mut cur);
            tr.trace(&sfx("attn_norm"), &cur);
            let mut mixed = vec![0f32; e];
            match (&layer.mixer, &mut st.layers[il]) {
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
                    let sh = &hp.linear;
                    let mut qkv_v = vec![0f32; sh.conv_dim()];
                    let mut z = vec![0f32; sh.value_dim()];
                    let mut beta_v = vec![0f32; sh.n_v_heads];
                    let mut alpha_v = vec![0f32; sh.n_v_heads];
                    qkv.matvec(&cur, &mut qkv_v);
                    gate.matvec(&cur, &mut z);
                    beta.matvec(&cur, &mut beta_v);
                    alpha.matvec(&cur, &mut alpha_v);
                    tr.trace(&sfx("linear_attn_qkv_mixed"), &qkv_v);
                    tr.trace(&sfx("z"), &z);
                    tr.trace(&sfx("alpha"), &alpha_v);
                    let (bv, g) = delta_gates(&beta_v, &alpha_v, dt_bias, a);
                    tr.trace(&sfx("beta_sigmoid"), &bv);
                    // trace only: the softplus stage that delta_gates folds into g
                    let sp: Vec<f32> = (0..sh.n_v_heads)
                        .map(|h| softplus(alpha_v[h] + dt_bias[h]))
                        .collect();
                    tr.trace(&sfx("a_softplus"), &sp);
                    tr.trace(&sfx("gate"), &g);
                    let mut conv_out = vec![0f32; sh.conv_dim()];
                    conv_step(sh, ls, &qkv_v, conv_w, &mut conv_out);
                    tr.trace(&sfx("conv_output_silu"), &conv_out);
                    {
                        let kd = sh.key_dim();
                        let mut qn = conv_out[..kd].to_vec();
                        let mut kn = conv_out[kd..2 * kd].to_vec();
                        for h in 0..sh.n_k_heads {
                            crate::ops::l2_norm(
                                &mut qn[h * sh.head_dim..(h + 1) * sh.head_dim],
                                hp.eps,
                            );
                            crate::ops::l2_norm(
                                &mut kn[h * sh.head_dim..(h + 1) * sh.head_dim],
                                hp.eps,
                            );
                        }
                        tr.trace(&sfx("q_conv_predelta"), &qn);
                        tr.trace(&sfx("k_conv_predelta"), &kn);
                        tr.trace(&sfx("v_conv_predelta"), &conv_out[2 * kd..]);
                    }
                    let mut o = vec![0f32; sh.value_dim()];
                    delta_step(sh, ls, &conv_out, &g, &bv, hp.eps, &mut o);
                    // per-head RMS norm, gated by SiLU(z) (qwen4exp uses a sigmoid: the one difference between the two delta nets)
                    let mut normed = vec![0f32; sh.value_dim()];
                    gated_head_norm(
                        &o,
                        &z,
                        norm,
                        hp.eps,
                        sh.head_dim,
                        OutGate::Silu,
                        &mut normed,
                    );
                    tr.trace(&sfx("final_output"), &normed);
                    out.matvec(&normed, &mut mixed);
                    tr.trace(&sfx("linear_attn_out"), &mixed);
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
                    let mut qfull = vec![0f32; 2 * hd * nh];
                    q.matvec(&cur, &mut qfull);
                    let (mut kraw, mut vv) = (vec![0f32; hd * nkv], vec![0f32; hd * nkv]);
                    k.matvec(&cur, &mut kraw);
                    v.matvec(&cur, &mut vv);
                    let (qv, gate, kv) = QkNormRope {
                        head_dim: hd,
                        n_head: nh,
                        n_kv_head: nkv,
                        q_norm,
                        k_norm,
                        eps: hp.eps,
                        n_rot: hp.n_rot,
                        rope_scaling: self.rope_scaling,
                    }
                    .apply_with(
                        &qfull,
                        &kraw,
                        st.pos,
                        self.rope_sections.as_ref(),
                    );
                    let mut att = vec![0f32; hd * nh];
                    attend(
                        &AttnShape {
                            n_head: nh,
                            n_kv_head: nkv,
                            head_dim: hd,
                        },
                        cache,
                        &qv,
                        &gate,
                        &kv,
                        &vv,
                        None,
                        &mut att,
                    );
                    tr.trace(&sfx("attn_gated"), &att);
                    o.matvec(&att, &mut mixed);
                    tr.trace(&sfx("attn_output"), &mixed);
                }
                _ => unreachable!("state kind always matches the layer kind"),
            }
            for (m, &r) in mixed.iter_mut().zip(x.iter()) {
                *m += r;
            }
            tr.trace(&sfx("attn_residual"), &mixed);
            ensure_finite(&mixed, il, "attention output")?;
            rms_norm_weighted(&mixed, &layer.post_norm, hp.eps, &mut cur);
            tr.trace(&sfx("attn_post_norm"), &cur);
            moe_forward(&layer.moe, &cur, hp.n_expert_used, &mut tmp, &mut |n, d| {
                tr.trace(&format!("{n}-{il}"), d)
            });
            tr.trace(&sfx("ffn_out"), &tmp);
            ensure_finite(&tmp, il, "expert output")?;
            for ((xo, &f), &r) in x.iter_mut().zip(&tmp).zip(&mixed) {
                *xo = f + r;
            }
            tr.trace(&sfx("l_out"), x);
        }
        Ok(())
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
        }
    }
}

impl SeqState {
    /// Approximate heap bytes held (what a cached copy costs).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(LayerState::bytes).sum()
    }
}
