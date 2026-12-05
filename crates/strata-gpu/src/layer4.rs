//! One full qwen4exp layer on the device (spec S19-R093, G6f-2): the device twin of the body of the layer loop in
//! `Qwen4Exp::forward_layers` (`strata_engine::model4`).
//!
//! The order is the CPU's: the per-layer-embedding block first, when the layer has one and the device runs it
//! ([`PleBlock`], S19-R097), then the hyper-connection read of the attention block ([`HcRead`]), the mixer on its output
//! ([`DeltaMixer`] for a linear layer, [`GatedAttention`] for a full-attention layer), the hyper-connection write
//! ([`HcWrite`]), the hyper-connection read of the feed-forward block, the MoE block ([`MoeBlock`], no residual), and
//! the write. The residual stream `res` (`H * E` f32) is owned by the caller and updated in place.
//!
//! Who runs the block is one rule, [`ple_on_device`]: the device runs the block of layer `il >= 1`. Layer 0's block is
//! run by the engine's `embed` on the host, before the device layers, so the device layer 0 has no block
//! ([`Layer4::runs_ple`] is false there), and the caller starts the device from the stream `embed` returns.
//!
//! [`load_layer4`] builds one layer from a GGUF set, using the engine's validated hyperparameters and the engine's own
//! refusals (a context beyond the dense range of a sparse layer). Every weight kind the device has no kernel for is
//! refused, naming the tensor.
#![allow(
    clippy::expect_used,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use strata_engine::deltanet::LinearShape;
use strata_engine::model4::{Hp4, PleHp, Qwen4Exp};
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::delta::{DeltaMixer, MixerMatrix, MixerWeights, OutGate};
use crate::gattn::{GatedAttention, GattnIndex, GattnShape, GattnWeights};
use crate::gpu::GpuError;
use crate::graph::Graph;
use crate::hc::{HcRead, HcShape, HcWeights, HcWrite};
use crate::kquant::WeightKind;
use crate::moe_block::{
    BlockShared, MoeBlock, MoeBlockKinds, MoeBlockScratch, MoeBlockShape, MoeBlockWeights,
};
use crate::ops::Ops;
use crate::ple::{PleBlock, PleForm, PleShape, PleWeights};
use crate::qsa::{QsaMatrix, QsaWeights};

/// Why a layer cannot be loaded onto the device.
#[derive(Debug)]
pub enum Layer4Error {
    /// The layer or the context is outside what the device runs (an index out of range, a context beyond the dense range
    /// of a sparse layer, a PLE tensor of a type the device has no form for).
    Unsupported(String),
    /// A tensor the layer needs is missing from the GGUF.
    Tensor(String),
    /// A tensor has a type the device has no kernel for in that role, or a shape the model does not have.
    Format(String),
    /// A device-side shape or weight check failed.
    Gpu(GpuError),
}

impl std::fmt::Display for Layer4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(m) => write!(f, "unsupported on the device: {m}"),
            Self::Tensor(m) => write!(f, "missing tensor {m}"),
            Self::Format(m) => write!(f, "tensor format: {m}"),
            Self::Gpu(e) => write!(f, "device: {e}"),
        }
    }
}

impl std::error::Error for Layer4Error {}

impl From<GpuError> for Layer4Error {
    fn from(e: GpuError) -> Self {
        Self::Gpu(e)
    }
}

/// The mixer of one layer on the device: the gated delta-net or full attention. Shared with the qwen35moe layer
/// ([`crate::layer35`]).
pub(crate) enum Mixer4 {
    Delta(DeltaMixer),
    Attn(GatedAttention),
}

/// A mixer's saved state (S19-R104), as raw f32 values in the CPU layouts.
#[derive(Clone, Debug, PartialEq)]
pub enum MixerState {
    /// A gated delta-net layer: the conv history `[conv_kernel-1][conv_dim]` and the recurrent state
    /// `[n_v_heads][head_dim][head_dim]`.
    Delta {
        /// Conv history, oldest first (the CPU `LinearState::conv`).
        conv: Vec<f32>,
        /// Recurrent state (the CPU `LinearState::s`).
        s: Vec<f32>,
    },
    /// A gated full-attention layer: the first `cells` KV cells, keys then values, each `[cell][n_kv][head_dim]`, and
    /// the QSA indexer's caches when the layer has one (S19-R112).
    Attn {
        /// Keys.
        k: Vec<f32>,
        /// Values.
        v: Vec<f32>,
        /// The indexer's raw and pooled keys, `None` for a layer without an indexer.
        index: Option<strata_engine::qsa::IndexCache>,
    },
}

impl Mixer4 {
    /// Whether this mixer is full attention (`true`) or the gated delta-net (`false`).
    pub(crate) fn is_attention(&self) -> bool {
        matches!(self, Self::Attn(_))
    }

    /// The device KV bytes after `cells` cells (S23-R018): an attention mixer's cache, nothing for the delta-net.
    pub(crate) fn kv_written(&self, cells: usize) -> u64 {
        match self {
            Self::Delta(_) => 0,
            Self::Attn(a) => a.kv_written(cells),
        }
    }

    /// Zeroes the mixer's state (conv history, recurrent state, KV cache contents).
    pub(crate) fn reset(&self, ops: &Ops) {
        match self {
            Self::Delta(m) => m.reset(ops),
            Self::Attn(a) => a.reset(ops),
        }
    }

    /// Reads the mixer's persistent state back as [`MixerState`] (S19-R104). `cells` is the sequence length (the KV
    /// cells read of an attention mixer; ignored by the delta-net, whose state does not depend on it).
    pub(crate) fn read_state(&self, ops: &Ops, cells: usize) -> Result<MixerState, GpuError> {
        match self {
            Self::Delta(m) => {
                let (conv, s) = m.read_state(ops)?;
                Ok(MixerState::Delta { conv, s })
            }
            Self::Attn(a) => {
                let (k, v) = a.kv_host(ops, cells)?;
                let index = a.index_host(ops, cells)?;
                Ok(MixerState::Attn { k, v, index })
            }
        }
    }

    /// Uploads a saved state into the mixer (S19-R104). The state must be the mixer's own kind.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the state is the other kind or has the wrong length.
    pub(crate) fn write_state(&self, ops: &Ops, state: &MixerState) -> Result<(), GpuError> {
        match (self, state) {
            (Self::Delta(m), MixerState::Delta { conv, s }) => m.set_state(ops, conv, s),
            (Self::Attn(a), MixerState::Attn { k, v, index }) => {
                a.kv_upload(ops, k, v)?;
                a.index_upload(ops, index.as_ref())
            }
            _ => Err(GpuError::Shape(
                "the saved state is not this mixer's kind".into(),
            )),
        }
    }

    /// Appends the mixer on `input` (the normed `E` values) to `g`, writing `output` (`E` values). `pos` is the token's
    /// position, used by an attention mixer only.
    pub(crate) fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        pos: usize,
    ) -> Result<(), GpuError> {
        match self {
            Self::Delta(m) => {
                m.push(ops, g, input, output);
                Ok(())
            }
            Self::Attn(a) => a.push(ops, g, input, output, pos),
        }
    }

    /// Writes the token position for a graph built once ([`GatedAttention::write_position`]); a delta-net mixer has none.
    pub(crate) fn write_position(&self, ops: &Ops, pos: usize) -> Result<(), GpuError> {
        match self {
            Self::Delta(_) => Ok(()),
            Self::Attn(a) => a.write_position(ops, pos),
        }
    }

    /// Whether the mixer's steps are the same for every position.
    pub(crate) fn position_independent(&self) -> bool {
        match self {
            Self::Delta(_) => true,
            Self::Attn(a) => a.position_independent(),
        }
    }
}

/// One qwen4exp layer on the device (spec S19-R093): its blocks, the per-layer intermediates, and the weights' byte
/// count. Built by [`load_layer4`]; the state (conv history, recurrent state, KV cache) lives in the mixer.
pub struct Layer4 {
    il: usize,
    max_ctx: usize,
    hc_attn: HcRead,
    hc_ffn: HcRead,
    hc_write: HcWrite,
    mixer: Mixer4,
    moe: MoeBlock,
    /// The normed attention-block input `[E]` (the output of the attention read).
    cur: wgpu::Buffer,
    /// The mixer output `[E]`.
    mixed: wgpu::Buffer,
    /// The normed feed-forward input `[E]`.
    cur2: wgpu::Buffer,
    /// The MoE output `[E]`.
    ffn: wgpu::Buffer,
    /// Per-stream inject of the attention block `[H]`.
    inj_a: wgpu::Buffer,
    /// Per-stream inject of the feed-forward block `[H]`.
    inj_f: wgpu::Buffer,
    /// The per-layer-embedding block, when the device runs it (S19-R097): first in the layer.
    ple: Option<PleBlock>,
    weight_bytes: u64,
}

impl Layer4 {
    /// The layer index in the model.
    #[must_use]
    pub fn layer(&self) -> usize {
        self.il
    }

    /// Whether the mixer is full attention (`true`) or the gated delta-net (`false`).
    #[must_use]
    pub fn is_attention(&self) -> bool {
        self.mixer.is_attention()
    }

    /// The device KV bytes of this layer after `cells` cells (S23-R018 `kv_bytes`); 0 for a delta-net layer. Arithmetic
    /// on the shape: no readback.
    #[must_use]
    pub fn kv_written(&self, cells: usize) -> u64 {
        self.mixer.kv_written(cells)
    }

    /// Whether the device runs this layer's per-layer-embedding block (S19-R097): the rule of [`ple_on_device`]. When
    /// `false` and the model has a block on this layer (layer 0), the engine's `embed` runs it on the host.
    #[must_use]
    pub fn runs_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// The layer's per-layer-embedding block on the device, when it runs one (see [`Layer4::runs_ple`]). The caller
    /// uploads the token's input with [`PleBlock::set_emb`] before the graph runs.
    #[must_use]
    pub fn ple(&self) -> Option<&PleBlock> {
        self.ple.as_ref()
    }

    /// The bytes of the layer's weights on the device, for budgeting: the GGUF payload of every projection, expert and
    /// router tensor, and 4 bytes per value of every tensor held as f32 (the hyper-connection and SSM tensors, which
    /// are BF16 or F16 in the file, the norms, and the PLE block's tensors when the device runs it). Excludes the KV
    /// cache, the recurrent, conv and PLE history state, the scratch and the upload padding of `Gpu::upload` (at most
    /// 11 bytes per buffer).
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Zeroes the mixer's state (conv history, recurrent state, KV cache contents) and the PLE history, for a new
    /// sequence. The next push must then use position 0.
    pub fn reset(&self, ops: &Ops) {
        self.mixer.reset(ops);
        if let Some(p) = &self.ple {
            p.reset(ops);
        }
    }

    /// Appends one token of this layer to `g`: `res` (`H * E` f32, the residual stream) is read and updated in place.
    /// `pos` is the token's position (the KV cache cell of an attention layer, and the rope angle); the graph of this
    /// push must run before the next push, because the position is written to the device now. When the layer runs a
    /// PLE block, [`PleBlock::set_emb`] must have uploaded this token's input before the graph runs.
    ///
    /// `scratch` is the MoE arena of [`Layer4::scratch`]; any layer of the same model may share one.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when an attention layer is pushed at `pos >= max_ctx`. Nothing is recorded then.
    pub fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        scratch: &MoeBlockScratch,
        res: &wgpu::Buffer,
        pos: usize,
    ) -> Result<(), GpuError> {
        if let Mixer4::Attn(_) = &self.mixer
            && pos >= self.max_ctx
        {
            return Err(GpuError::Shape(format!(
                "layer {} position {pos} is outside the cache of {} cells",
                self.il, self.max_ctx
            )));
        }
        // the per-layer-embedding block first, as the CPU does (forward_layers, il > 0)
        if let Some(p) = &self.ple {
            p.push(ops, g, res);
        }
        // attention block: read, mixer, write
        self.hc_attn.push(ops, g, res, &self.cur, Some(&self.inj_a));
        self.mixer.push(ops, g, &self.cur, &self.mixed, pos)?;
        self.hc_write
            .push(ops, g, res, &self.mixed, Some(&self.inj_a));
        // feed-forward block: read, MoE (no residual), write
        self.hc_ffn.push(ops, g, res, &self.cur2, Some(&self.inj_f));
        self.moe.push(ops, g, scratch, &self.cur2, &self.ffn);
        self.hc_write
            .push(ops, g, res, &self.ffn, Some(&self.inj_f));
        Ok(())
    }

    /// The MoE arena for a model: one per model, shared by its layers (every layer has the same MoE shape).
    ///
    /// # Errors
    /// [`Layer4Error::Gpu`] for a shape the MoE block does not validate, or an allocation failure.
    pub fn scratch(ops: &Ops, hp: &Hp4) -> Result<MoeBlockScratch, Layer4Error> {
        Ok(MoeBlockScratch::new(ops, &moe_shape(hp))?)
    }

    /// Reads the layer's persistent mixer state back (S19-R104). `cells` is the sequence length; an attention layer's
    /// KV cells up to that position are read, a linear layer's state does not depend on it.
    ///
    /// # Errors
    /// The readback errors of [`Gpu::download_f32`].
    pub fn read_state(&self, ops: &Ops, cells: usize) -> Result<MixerState, GpuError> {
        self.mixer.read_state(ops, cells)
    }

    /// Uploads a saved mixer state into the layer (S19-R104). The layer need not be reset first: every state buffer
    /// the mixer has is written.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the state is the other mixer's kind or has the wrong length.
    pub fn write_state(&self, ops: &Ops, state: &MixerState) -> Result<(), GpuError> {
        self.mixer.write_state(ops, state)
    }

    /// The layer's per-layer-embedding conv history, when the device runs the block (S19-R097): the CPU `ple_hist`
    /// order, oldest column first.
    ///
    /// # Errors
    /// The readback errors of [`Gpu::download_f32`].
    pub fn ple_hist(&self, ops: &Ops) -> Result<Option<Vec<f32>>, GpuError> {
        match &self.ple {
            Some(p) => Ok(Some(p.read_hist(ops)?)),
            None => Ok(None),
        }
    }

    /// Uploads a saved per-layer-embedding conv history into the layer's block (S19-R104).
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the layer runs no block or the history has the wrong length.
    pub fn set_ple_hist(&self, ops: &Ops, hist: &[f32]) -> Result<(), GpuError> {
        match &self.ple {
            Some(p) => p.set_hist(ops, hist),
            None => Err(GpuError::Shape(format!(
                "layer {} runs no PLE block on the device",
                self.il
            ))),
        }
    }
}

/// Whether the device runs the per-layer-embedding block of layer `il` (spec S19-R097). The model has one block, on
/// `hp.ple.layer`, which must be a linear layer. Layer 0's block runs in the engine's `embed`, on the host, for every
/// token, so the device runs a block on layers `1..` only. `plan_of` and the engine's run use the same rule.
pub(crate) fn ple_on_device(hp: &Hp4, il: usize) -> bool {
    hp.ple.as_ref().is_some_and(|ph| ph.layer == il && il != 0)
}

/// The MoE shape of a qwen4exp model: the routed and shared widths, the top-k, and the route renormalisation the
/// engine's layer uses (`moe_forward`, `norm = true`).
pub(crate) fn moe_shape(hp: &Hp4) -> MoeBlockShape {
    MoeBlockShape {
        n_embd: hp.n_embd,
        n_expert: hp.n_expert,
        n_used: hp.n_expert_used,
        ffn: hp.n_ff_exp,
        shared_ffn: hp.n_ff_shexp,
        norm: true,
    }
}

/// A tensor's GGML type and raw bytes, or the named error.
pub(crate) fn raw<'a>(set: &'a GgufSet, name: &str) -> Result<(GgmlType, &'a [u8]), Layer4Error> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| Layer4Error::Tensor(name.to_owned()))?;
    let data = set
        .tensor_data(name)
        .map_err(|e| Layer4Error::Format(format!("{name}: {e}")))?;
    Ok((info.ty, data))
}

/// Checks the GGUF dims of `name` against `want` (the engine's order: `[cols, rows, ...]`).
pub(crate) fn check_dims(set: &GgufSet, name: &str, want: &[u64]) -> Result<(), Layer4Error> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| Layer4Error::Tensor(name.to_owned()))?;
    if info.dims != want {
        return Err(Layer4Error::Format(format!(
            "tensor {name} has dims {:?}, want {want:?}",
            info.dims
        )));
    }
    Ok(())
}

/// The device kind of a GGML type for a projection or an expert stack. F32, F16 and BF16 have no integer kernel in
/// that role, so they are refused.
pub(crate) fn kind_of(name: &str, ty: GgmlType) -> Result<WeightKind, Layer4Error> {
    WeightKind::ALL
        .iter()
        .copied()
        .find(|k| k.ggml() == ty)
        .ok_or_else(|| {
            Layer4Error::Unsupported(format!(
                "tensor {name} has type {ty:?}, which has no integer kernel on the device"
            ))
        })
}

/// Two weights that read the same input, stored either as the tensors `a` and `b` or as one `merged` tensor whose output rows are `a`'s
/// then `b`'s (S04-R072). The merged form is split into two zero-copy row slices of the file's own blocks.
pub(crate) fn matrix_pair<'a>(
    set: &'a GgufSet,
    merged: &str,
    a: &str,
    b: &str,
    cols: usize,
    (rows_a, rows_b): (usize, usize),
) -> Result<(MixerMatrix<'a>, MixerMatrix<'a>), Layer4Error> {
    if set.tensor_info(merged).is_none() {
        return Ok((matrix(set, a, cols, rows_a)?, matrix(set, b, cols, rows_b)?));
    }
    check_dims(set, merged, &[cols as u64, (rows_a + rows_b) as u64])?;
    let (ty, bytes) = raw(set, merged)?;
    let (be, bb) = (ty.block_elems(), ty.block_bytes());
    if be == 0 || !cols.is_multiple_of(be) {
        return Err(Layer4Error::Format(format!(
            "{merged}: {cols} columns are not whole {} blocks",
            ty.name()
        )));
    }
    let row_bytes = cols / be * bb;
    if bytes.len() != (rows_a + rows_b) * row_bytes {
        return Err(Layer4Error::Format(format!(
            "{merged}: {} bytes, expected {}",
            bytes.len(),
            (rows_a + rows_b) * row_bytes
        )));
    }
    let (da, db) = bytes.split_at(rows_a * row_bytes);
    let kind = kind_of(merged, ty)?;
    Ok((
        MixerMatrix { bytes: da, kind },
        MixerMatrix { bytes: db, kind },
    ))
}

/// A projection `[rows][cols]` in GGUF dims `[cols, rows]`, as its raw bytes and kind.
pub(crate) fn matrix<'a>(
    set: &'a GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<MixerMatrix<'a>, Layer4Error> {
    check_dims(set, name, &[cols as u64, rows as u64])?;
    let (ty, bytes) = raw(set, name)?;
    Ok(MixerMatrix {
        bytes,
        kind: kind_of(name, ty)?,
    })
}

/// One indexer projection as the device takes it (S19-R113): a kind with a device kernel keeps its file bytes, F32 is
/// accepted as [`WeightKind::F32`], and F16/BF16 are dequantised exactly to f32 here (`dense` receives the values), the
/// form the device multiplies with [`crate::ops::Ops::matvec_dense16`].
fn indexer_matrix<'a>(
    set: &'a GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    dense: &'a mut Vec<f32>,
) -> Result<QsaMatrix<'a>, Layer4Error> {
    check_dims(set, name, &[cols as u64, rows as u64])?;
    let (ty, bytes) = raw(set, name)?;
    match ty {
        GgmlType::Bf16 | GgmlType::F16 => {
            let n = rows * cols;
            *dense = vec![0f32; n];
            dequantize_row(ty, bytes, dense)
                .map_err(|e| Layer4Error::Format(format!("{name}: {e}")))?;
            Ok(QsaMatrix::Dense16 {
                values: dense,
                bf16: ty == GgmlType::Bf16,
            })
        }
        GgmlType::F32 => Ok(QsaMatrix::Kind {
            bytes,
            kind: WeightKind::F32,
        }),
        other => Ok(QsaMatrix::Kind {
            bytes,
            kind: kind_of(name, other)?,
        }),
    }
}

/// Whether the tensors are BF16 (`true`) or F16 (`false`): the device's dense matvec takes only these, and one rounding
/// for all of them (a block's projections round their inputs to the same type). F32 is refused.
pub(crate) fn half_kind(set: &GgufSet, names: &[&str]) -> Result<bool, Layer4Error> {
    let mut bf16: Option<bool> = None;
    for name in names {
        let info = set
            .tensor_info(name)
            .ok_or_else(|| Layer4Error::Tensor((*name).to_owned()))?;
        let this = match info.ty {
            GgmlType::Bf16 => true,
            GgmlType::F16 => false,
            other => {
                return Err(Layer4Error::Unsupported(format!(
                    "tensor {name} has type {other:?}; the device's dense matvec takes BF16 or F16"
                )));
            }
        };
        match bf16 {
            None => bf16 = Some(this),
            Some(prev) if prev != this => {
                return Err(Layer4Error::Unsupported(format!(
                    "tensor {name} is {} but {} is {}: one block takes one 16-bit type",
                    if this { "BF16" } else { "F16" },
                    names[0],
                    if prev { "BF16" } else { "F16" },
                )));
            }
            Some(_) => {}
        }
    }
    Ok(bf16.unwrap_or(true))
}

/// The f32 values of a small tensor of `n` values, dequantised on the host as the engine's `f32_tensor` does.
pub(crate) fn f32_of(set: &GgufSet, name: &str, n: usize) -> Result<Vec<f32>, Layer4Error> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| Layer4Error::Tensor(name.to_owned()))?;
    if info.n_elements() as usize != n {
        return Err(Layer4Error::Format(format!(
            "tensor {name} has {} values, want {n}",
            info.n_elements()
        )));
    }
    let (ty, data) = raw(set, name)?;
    let mut out = vec![0f32; n];
    dequantize_row(ty, data, &mut out).map_err(|e| Layer4Error::Format(format!("{name}: {e}")))?;
    Ok(out)
}

/// A hyper-connection block as f32 values (exact from BF16 or F16) with its 16-bit type.
struct HcLoaded {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
    bf16: bool,
}

impl HcLoaded {
    fn bytes(&self) -> u64 {
        4 * (self.norm.len() + self.down.len() + self.up.len() + self.inject.len()) as u64
    }
}

fn load_hc(
    set: &GgufSet,
    prefix: &str,
    dh: usize,
    rank: usize,
    hc: usize,
) -> Result<HcLoaded, Layer4Error> {
    let n = |s: &str| format!("{prefix}_{s}.weight");
    let (norm_n, down_n, up_n, inj_n) = (n("norm"), n("down"), n("up"), n("inject"));
    check_dims(set, &norm_n, &[dh as u64])?;
    check_dims(set, &up_n, &[rank as u64, dh as u64])?;
    // `{prefix}_down_inject` stores the two as one tensor, down rows first (S04-R073); its Q8_0 (or other quantised) values are
    // dequantised and rounded to the 16-bit form below, so the device sees f16-rounded weights (not bit-identical to the CPU engine)
    let merged_n = n("down_inject");
    let (down, inject, down_ty, inj_ty) = if set.tensor_info(&merged_n).is_some() {
        check_dims(set, &merged_n, &[dh as u64, (rank + hc) as u64])?;
        let all = f32_of(set, &merged_n, (rank + hc) * dh)?;
        let (d, i) = all.split_at(rank * dh);
        let ty = set.tensor_info(&merged_n).map(|t| t.ty);
        (d.to_vec(), i.to_vec(), ty, ty)
    } else {
        check_dims(set, &down_n, &[dh as u64, rank as u64])?;
        check_dims(set, &inj_n, &[dh as u64, hc as u64])?;
        // unfused files keep the exact path: BF16 or F16 only (anything else is refused, naming the tensor)
        half_kind(set, &[&down_n, &up_n, &inj_n])?;
        let ty = |n: &String| set.tensor_info(n).map(|t| t.ty);
        (
            f32_of(set, &down_n, dh * rank)?,
            f32_of(set, &inj_n, hc * dh)?,
            ty(&down_n),
            ty(&inj_n),
        )
    };
    let up_ty = set.tensor_info(&up_n).map(|t| t.ty);
    // BF16 only when every tensor is BF16; F16 otherwise (exact for F16 files, the finer rounding for a quantised file)
    let bf16 = [down_ty, up_ty, inj_ty]
        .iter()
        .all(|t| *t == Some(GgmlType::Bf16));
    Ok(HcLoaded {
        norm: f32_of(set, &norm_n, dh)?,
        down,
        up: f32_of(set, &up_n, rank * dh)?,
        inject,
        bf16,
    })
}

/// The storage form of a PLE matrix tensor: F32, BF16 or F16 (the forms of [`PleForm`]).
fn ple_form(set: &GgufSet, name: &str) -> Result<PleForm, Layer4Error> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| Layer4Error::Tensor(name.to_owned()))?;
    match info.ty {
        GgmlType::F32 => Ok(PleForm::F32),
        GgmlType::Bf16 => Ok(PleForm::Bf16),
        GgmlType::F16 => Ok(PleForm::F16),
        other => Err(Layer4Error::Unsupported(format!(
            "tensor {name} has type {other:?}; the device's PLE block takes F32, BF16 or F16"
        ))),
    }
}

/// Loads the PLE block of layer `il` (spec S19-R097): the key `[H*E][E]` and value `[E][E]` matrices, the three norm
/// gains and the conv weights, as exact f32 values, with the 16-bit form of the two matrices.
fn load_ple(
    ops: &Ops,
    set: &GgufSet,
    hp: &Hp4,
    ph: &PleHp,
    il: usize,
) -> Result<PleBlock, Layer4Error> {
    let (e, h) = (hp.n_embd, hp.hc);
    let dh = h * e;
    let t = |s: &str| format!("blk.{il}.{s}");
    let (key_n, value_n) = (t("ple_key.weight"), t("ple_value.weight"));
    check_dims(set, &key_n, &[e as u64, dh as u64])?;
    check_dims(set, &value_n, &[e as u64, e as u64])?;
    let (key_form, value_form) = (ple_form(set, &key_n)?, ple_form(set, &value_n)?);
    let shape = PleShape {
        h,
        e,
        kern: ph.conv_kernel,
        dil: ph.ngram,
        eps: hp.eps,
    };
    let weights = PleWeights {
        key: &f32_of(set, &key_n, dh * e)?,
        key_form,
        value: &f32_of(set, &value_n, e * e)?,
        value_form,
        norm_key: &f32_of(set, &t("ple_norm_key.weight"), dh)?,
        norm_query: &f32_of(set, &t("ple_norm_query.weight"), dh)?,
        norm_conv: &f32_of(set, &t("ple_norm_conv.weight"), dh)?,
        conv_w: &f32_of(set, &t("ple_conv1d.weight"), ph.conv_kernel * dh)?,
    };
    Ok(PleBlock::new(ops, shape, &weights)?)
}

/// The delta-net mixer of layer `il` on the device (its `blk.{il}.` tensors), with the out-gate `gate`, and its weight
/// bytes. Shared by the qwen4exp and qwen35moe layers (S19-R093, S19-R098).
pub(crate) fn load_delta(
    ops: &Ops,
    set: &GgufSet,
    il: usize,
    sh: LinearShape,
    e: usize,
    eps: f32,
    gate: OutGate,
) -> Result<(DeltaMixer, u64), Layer4Error> {
    let (cd, vd, nv) = (sh.conv_dim(), sh.value_dim(), sh.n_v_heads);
    let t = |s: &str| format!("blk.{il}.{s}");
    // `attn_qkv_gate` and `ssm_beta_alpha` store two projections of the same input as one tensor (S04-R072)
    let (qkv, gate_m) = matrix_pair(
        set,
        &t("attn_qkv_gate.weight"),
        &t("attn_qkv.weight"),
        &t("attn_gate.weight"),
        e,
        (cd, vd),
    )?;
    let out = matrix(set, &t("ssm_out.weight"), vd, e)?;
    let (alpha_n, beta_n) = (t("ssm_alpha.weight"), t("ssm_beta.weight"));
    let merged_n = t("ssm_beta_alpha.weight");
    // the merged tensor holds beta rows then alpha rows (S04-R072); a float kind is dequantised and split, a quantised kind keeps its
    // file bytes as two row slices (the Q8_0 of the real pack)
    let merged_ty = set.tensor_info(&merged_n).map(|i| i.ty);
    let (half_bf16, alpha, beta, alpha_beta_q, alpha_f32) = match merged_ty {
        Some(ty @ (GgmlType::F32 | GgmlType::Bf16 | GgmlType::F16)) => {
            check_dims(set, &merged_n, &[e as u64, 2 * nv as u64])?;
            let all = f32_of(set, &merged_n, 2 * nv * e)?;
            let (b, a) = all.split_at(nv * e);
            (
                ty == GgmlType::Bf16,
                a.to_vec(),
                b.to_vec(),
                None,
                ty == GgmlType::F32,
            )
        }
        Some(_) => {
            let (beta_m, alpha_m) = matrix_pair(set, &merged_n, &beta_n, &alpha_n, e, (nv, nv))?;
            (
                false,
                Vec::new(),
                Vec::new(),
                Some([alpha_m, beta_m]),
                false,
            )
        }
        None => {
            check_dims(set, &alpha_n, &[e as u64, nv as u64])?;
            check_dims(set, &beta_n, &[e as u64, nv as u64])?;
            // BF16 or F16 alpha and beta are dequantised once and multiplied densely; any other kind with a device matvec (Q8_0 in Qwen3.5-9B) stays
            // quantised and runs through the same matvec as the other projections
            // F32 alpha and beta (Ternary Bonsai): the exact values, multiplied densely without rounding the input
            let alpha_f32 = [&alpha_n, &beta_n]
                .iter()
                .all(|n| set.tensor_info(n).is_some_and(|i| i.ty == GgmlType::F32));
            match half_kind(set, &[&alpha_n, &beta_n]) {
                _ if alpha_f32 => (
                    false,
                    f32_of(set, &alpha_n, nv * e)?,
                    f32_of(set, &beta_n, nv * e)?,
                    None,
                    true,
                ),
                Ok(h) => (
                    h,
                    f32_of(set, &alpha_n, nv * e)?,
                    f32_of(set, &beta_n, nv * e)?,
                    None,
                    false,
                ),
                Err(_) => (
                    false,
                    Vec::new(),
                    Vec::new(),
                    Some([matrix(set, &alpha_n, e, nv)?, matrix(set, &beta_n, e, nv)?]),
                    false,
                ),
            }
        }
    };
    let conv_w = f32_of(set, &t("ssm_conv1d.weight"), sh.conv_kernel * cd)?;
    let dt_bias = f32_of(set, &t("ssm_dt.bias"), nv)?;
    let a = f32_of(set, &t("ssm_a"), nv)?;
    let norm = f32_of(set, &t("ssm_norm.weight"), sh.head_dim)?;
    let wb = (qkv.bytes.len() + gate_m.bytes.len() + out.bytes.len()) as u64
        + alpha_beta_q.map_or(0, |ab| (ab[0].bytes.len() + ab[1].bytes.len()) as u64)
        + 4 * (alpha.len() + beta.len() + conv_w.len() + dt_bias.len() + a.len() + norm.len())
            as u64;
    let w = MixerWeights {
        qkv,
        gate: gate_m,
        out,
        alpha: &alpha,
        beta: &beta,
        half_bf16,
        alpha_f32,
        alpha_beta_q,
        conv_w: &conv_w,
        dt_bias: &dt_bias,
        a: &a,
        norm: &norm,
    };
    Ok((DeltaMixer::new(ops, sh, e, eps, gate, &w)?, wb))
}

/// The full-attention mixer of layer `il` on the device (its `blk.{il}.` tensors), for `shape`, and its weight bytes.
/// Shared by the qwen4exp and qwen35moe layers (S19-R093, S19-R098).
pub(crate) fn load_attn(
    ops: &Ops,
    set: &GgufSet,
    il: usize,
    shape: GattnShape,
    sections: Option<strata_engine::rope::Sections>,
) -> Result<(GatedAttention, u64), Layer4Error> {
    let t = |s: &str| format!("blk.{il}.{s}");
    let (e, hd, nh, nkv) = (shape.embd, shape.head_dim, shape.n_head, shape.n_kv_head);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let q = matrix(set, &t("attn_q.weight"), e, 2 * qdim)?;
    let k = matrix(set, &t("attn_k.weight"), e, kvdim)?;
    let v = matrix(set, &t("attn_v.weight"), e, kvdim)?;
    let o = matrix(set, &t("attn_output.weight"), qdim, e)?;
    let q_norm = f32_of(set, &t("attn_q_norm.weight"), hd)?;
    let k_norm = f32_of(set, &t("attn_k_norm.weight"), hd)?;
    let mut wb = (q.bytes.len() + k.bytes.len() + v.bytes.len() + o.bytes.len()) as u64
        + 4 * (q_norm.len() + k_norm.len()) as u64;
    // the QSA indexer (S19-R110) when the layer's shape has one: its projections and gains
    let mut index_norms = (Vec::new(), Vec::new());
    let mut index_dense = (Vec::new(), Vec::new());
    let mut index_proj = None;
    if let Some(ix) = shape.indexer {
        let iq = indexer_matrix(
            set,
            &t("indexer.q_proj.weight"),
            e,
            ix.n_head * ix.dim,
            &mut index_dense.0,
        )?;
        let ik = indexer_matrix(
            set,
            &t("indexer.k_proj.weight"),
            e,
            ix.dim,
            &mut index_dense.1,
        )?;
        index_norms = (
            f32_of(set, &t("indexer.q_norm.weight"), ix.dim)?,
            f32_of(set, &t("indexer.k_norm.weight"), ix.dim)?,
        );
        wb += iq.device_bytes()
            + ik.device_bytes()
            + 4 * (index_norms.0.len() + index_norms.1.len()) as u64;
        index_proj = Some((iq, ik));
    }
    let indexer = index_proj.map(|(iq, ik)| QsaWeights {
        q_proj: iq,
        k_proj: ik,
        q_norm: &index_norms.0,
        k_norm: &index_norms.1,
    });
    let w = GattnWeights {
        q,
        k,
        v,
        o,
        q_norm: &q_norm,
        k_norm: &k_norm,
        indexer,
    };
    Ok((GatedAttention::new(ops, shape, sections, &w)?, wb))
}

/// The routed and shared expert block of layer `il` on the device (its `blk.{il}.` tensors), for `shape`, and its
/// weight bytes. The router must be F32 (the device's router is an f32 matvec; a 16-bit CPU matrix would round its
/// input). Shared by the qwen4exp and qwen35moe layers (S19-R093, S19-R098).
pub(crate) fn load_moe(
    ops: &Ops,
    set: &GgufSet,
    il: usize,
    shape: MoeBlockShape,
) -> Result<(MoeBlock, u64), Layer4Error> {
    let t = |s: &str| format!("blk.{il}.{s}");
    let (e, ne, ff, shared_n) = (shape.n_embd, shape.n_expert, shape.ffn, shape.shared_ffn);
    // a dense layer (`qwen35`: no router, plain `ffn_gate`/`ffn_up`/`ffn_down`) is a one-expert block with a zero router (softmax over one
    // expert is 1.0), its dense matrices as the expert stacks
    let dense = set.tensor_info(&t("ffn_gate_inp.weight")).is_none()
        && set.tensor_info(&t("ffn_gate.weight")).is_some();
    let zero_router;
    let (rty, rdata): (GgmlType, &[u8]) = if dense {
        zero_router = vec![0u8; ne * e * 4];
        (GgmlType::F32, &zero_router[..])
    } else {
        let router_n = t("ffn_gate_inp.weight");
        check_dims(set, &router_n, &[e as u64, ne as u64])?;
        raw(set, &router_n)?
    };
    if rty != GgmlType::F32 {
        return Err(Layer4Error::Unsupported(format!(
            "tensor {} has type {rty:?}; the device's router takes F32 only",
            t("ffn_gate_inp.weight")
        )));
    }
    let (gate_exps, up_exps, down_exps) = if dense {
        (
            t("ffn_gate.weight"),
            t("ffn_up.weight"),
            t("ffn_down.weight"),
        )
    } else {
        (
            t("ffn_gate_exps.weight"),
            t("ffn_up_exps.weight"),
            t("ffn_down_exps.weight"),
        )
    };
    let dims = |a: usize, b: usize| -> Vec<u64> {
        if dense {
            vec![a as u64, b as u64]
        } else {
            vec![a as u64, b as u64, ne as u64]
        }
    };
    check_dims(set, &gate_exps, &dims(e, ff))?;
    check_dims(set, &up_exps, &dims(e, ff))?;
    check_dims(set, &down_exps, &dims(ff, e))?;
    let (gty, gdata) = raw(set, &gate_exps)?;
    let (uty, udata) = raw(set, &up_exps)?;
    let (dty, ddata) = raw(set, &down_exps)?;
    let kinds_routed = (
        kind_of(&gate_exps, gty)?,
        kind_of(&up_exps, uty)?,
        kind_of(&down_exps, dty)?,
    );
    let (sh_gate, sh_up, sh_down, sh_inp, sh_kinds, sh_bytes) = if shared_n > 0 {
        let names = [
            t("ffn_gate_shexp.weight"),
            t("ffn_up_shexp.weight"),
            t("ffn_down_shexp.weight"),
        ];
        check_dims(set, &names[0], &[e as u64, shared_n as u64])?;
        check_dims(set, &names[1], &[e as u64, shared_n as u64])?;
        check_dims(set, &names[2], &[shared_n as u64, e as u64])?;
        let (t0, d0) = raw(set, &names[0])?;
        let (t1, d1) = raw(set, &names[1])?;
        let (t2, d2) = raw(set, &names[2])?;
        let inp = f32_of(set, &t("ffn_gate_inp_shexp.weight"), e)?;
        let kinds = (
            kind_of(&names[0], t0)?,
            kind_of(&names[1], t1)?,
            kind_of(&names[2], t2)?,
        );
        (
            d0,
            d1,
            d2,
            Some(inp),
            Some(kinds),
            (d0.len() + d1.len() + d2.len()) as u64,
        )
    } else {
        (&[][..], &[][..], &[][..], None, None, 0)
    };
    let kinds = MoeBlockKinds {
        gate: kinds_routed.0,
        up: kinds_routed.1,
        down: kinds_routed.2,
        sh_gate: sh_kinds.map_or(kinds_routed.0, |k| k.0),
        sh_up: sh_kinds.map_or(kinds_routed.0, |k| k.1),
        sh_down: sh_kinds.map_or(kinds_routed.0, |k| k.2),
    };
    let mut wb = (rdata.len() + gdata.len() + udata.len() + ddata.len()) as u64 + sh_bytes;
    if let Some(inp) = &sh_inp {
        wb += 4 * inp.len() as u64;
    }
    let shared = sh_inp.as_ref().map(|inp| BlockShared {
        gate_inp: inp,
        gate: sh_gate,
        up: sh_up,
        down: sh_down,
    });
    let moe = MoeBlock::new(
        ops,
        shape,
        kinds,
        &MoeBlockWeights {
            router: rdata,
            gate: gdata,
            up: udata,
            down: ddata,
            shared,
        },
    )?;
    Ok((moe, wb))
}

/// Builds layer `il` of the qwen4exp model `model` (loaded from `set`) on the device, for a KV cache of `max_ctx`
/// cells (spec S19-R093). The engine's validation has already run in [`Qwen4Exp::load`]. When [`ple_on_device`] holds
/// for `il`, the layer carries its PLE block (S19-R097); on layer 0 the block is the host's (see [`Layer4::runs_ple`]).
///
/// # Errors
/// - [`Layer4Error::Unsupported`]: `il` out of range; `max_ctx` beyond the dense range of the layer (the device runs
///   dense attention, which is exact only where the engine's indexer keeps every cell: `top_k + ratio - 1` cells of a
///   sparse layer, and `hp.dense_limit` overall); a tensor kind with no integer kernel in its role (named).
/// - [`Layer4Error::Tensor`] / [`Layer4Error::Format`]: a missing tensor, or one whose dims or type do not fit.
/// - [`Layer4Error::Gpu`]: a shape or weight the device blocks reject.
pub fn load_layer4(
    ops: &Ops,
    set: &GgufSet,
    model: &Qwen4Exp,
    il: usize,
    max_ctx: usize,
) -> Result<Layer4, Layer4Error> {
    let hp = &model.hp;
    if il >= hp.n_layer {
        return Err(Layer4Error::Unsupported(format!(
            "layer {il} of {} layers",
            hp.n_layer
        )));
    }
    if max_ctx == 0 || max_ctx > hp.dense_limit {
        return Err(Layer4Error::Unsupported(format!(
            "context of {max_ctx} cells beyond the dense range {} of the model",
            hp.dense_limit
        )));
    }
    let ratio = hp.ratios.get(il).copied().unwrap_or(0);
    if let Some((_, _, top_k)) = hp.index.filter(|_| ratio > 0) {
        let lim = top_k + ratio - 1;
        // with the indexer's weights the device selects the cells itself (S19-R110..R112) and any capacity works;
        // without them it runs dense attention, exact only inside the budget
        if max_ctx > lim
            && !set
                .tensor_info(&format!("blk.{il}.indexer.q_proj.weight"))
                .is_some()
        {
            return Err(Layer4Error::Unsupported(format!(
                "layer {il} is sparse (compress ratio {ratio}) without its indexer tensors: the device runs dense \
                 attention, exact only up to {lim} cells; max_ctx is {max_ctx}"
            )));
        }
    }

    let (e, h, rank) = (hp.n_embd, hp.hc, hp.hc_rank);
    let dh = h * e;
    let t = |s: &str| format!("blk.{il}.{s}");
    let shape = HcShape {
        h,
        e,
        rank,
        eps: hp.eps,
    };

    let mut wb = 0u64;
    let hca = load_hc(set, &t("hc_attn"), dh, rank, h)?;
    let hcf = load_hc(set, &t("hc_ffn"), dh, rank, h)?;
    wb += hca.bytes() + hcf.bytes();
    let hc_attn = HcRead::new(
        ops,
        shape,
        &HcWeights {
            norm: &hca.norm,
            down: &hca.down,
            up: &hca.up,
            inject: Some(&hca.inject),
            bf16: hca.bf16,
        },
    )?;
    let hc_ffn = HcRead::new(
        ops,
        shape,
        &HcWeights {
            norm: &hcf.norm,
            down: &hcf.down,
            up: &hcf.up,
            inject: Some(&hcf.inject),
            bf16: hcf.bf16,
        },
    )?;
    let hc_write = HcWrite::new(ops, h, e)?;

    let (mixer, mb) = if hp.recurrent[il] {
        let (d, b) = load_delta(ops, set, il, hp.linear, e, hp.eps, OutGate::Sigmoid)?;
        (Mixer4::Delta(d), b)
    } else {
        let ratio = hp.ratios.get(il).copied().unwrap_or(0);
        let indexer = hp
            .index
            .filter(|_| ratio > 0)
            .map(|(heads, dim, top_k)| GattnIndex {
                n_head: heads,
                dim,
                top_k,
                ratio,
            });
        let shape = GattnShape {
            embd: e,
            n_head: hp.n_head,
            n_kv_head: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_rot: hp.n_rot,
            eps: hp.eps,
            rope_base: hp.rope_base,
            max_ctx,
            indexer,
        };
        let (a, b) = load_attn(ops, set, il, shape, model.rope_sections())?;
        (Mixer4::Attn(a), b)
    };
    wb += mb;

    let (moe, mb) = load_moe(ops, set, il, moe_shape(hp))?;
    wb += mb;

    let ple = if ple_on_device(hp, il) {
        let ph = hp.ple.as_ref().expect("ple_on_device implies a PLE block");
        let block = load_ple(ops, set, hp, ph, il)?;
        wb += block.weight_bytes();
        Some(block)
    } else {
        None
    };

    let f = |n: usize| ops.buf_zero(4 * n as u64);
    Ok(Layer4 {
        il,
        max_ctx,
        hc_attn,
        hc_ffn,
        hc_write,
        mixer,
        moe,
        cur: f(e)?,
        mixed: f(e)?,
        cur2: f(e)?,
        ffn: f(e)?,
        inj_a: f(h)?,
        inj_f: f(h)?,
        ple,
        weight_bytes: wb,
    })
}
