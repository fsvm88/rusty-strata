//! The qwen4exp per-layer-embedding block on the device (spec S19-R097, G6h): the device twin of `ple_block` in
//! `strata_engine::model4`, pushed into a [`Graph`] as dispatches, with the convolution history on the device.
//!
//! Per token the host computes the block's input, the n-gram embedding of the token (`Qwen4Exp::ple_embedding_for`, `E`
//! values), and uploads it with [`PleBlock::set_emb`] before the graph runs. The block then, in the CPU order: the key
//! and value projections of that input (`ple_key` `[H*E][E]`, `ple_value` `[E][E]`; F32 with no input rounding, or BF16
//! and F16 through `Ops::matvec_dense16`, which rounds the input to the matrix type as the CPU does); the per-stream
//! RMS norms of the key and of the stream (`hc_norm`, the gains per stream); the per-stream sqrt-sign gate of the dot
//! of the normed key and query (`ple.wgsl`, `ple_gate`); the gated value; the per-stream norm of the gated value; and the
//! dilated depthwise causal conv with SiLU, the residual add and the history shift (`ple_conv`).
//!
//! The stream `res` (`H*E` f32) is owned by the caller and updated in place. The history `[(kern-1)*dil][H*E]` (oldest
//! column first, the CPU's `ple_hist` layout) is persistent on the device; [`PleBlock::reset`] zeroes it.
//!
//! Float semantics against the CPU (`ple_block`): the key, value and conv products are summed in the eight-lane order
//! of the engine's dot (the CPU's runtime dot may use a SIMD path, which differs by float rounding); the per-stream RMS
//! sums are f32 trees on the device (`hc_norm`) and f64 on the CPU (`rms_norm_weighted`); `exp` and `sqrt` are the
//! device's. Those differences are float rounding only, and the tests measure them stage by stage.

use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Step};
use crate::layer::check_len;
use crate::ops::{Ops, pipeline};

/// The storage form of a dense PLE matrix: F32 (its input is not rounded) or a 16-bit type (its input is rounded to
/// that type first, as the CPU matrix does).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleForm {
    /// Full precision: `matvec_f32`.
    F32,
    /// BF16: `matvec_dense16` with the input rounded to BF16.
    Bf16,
    /// F16: `matvec_dense16` with the input rounded to F16.
    F16,
}

/// The shape of one PLE block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PleShape {
    /// Streams (`H`).
    pub h: usize,
    /// Width per stream (`E`). A multiple of 8. The block's input (the n-gram embedding) has `E` values, which is what
    /// the engine's loader checks (`n_heads * row_dim == n_embd`).
    pub e: usize,
    /// Convolution kernel width (`ple.conv_kernel`, at least 2).
    pub kern: usize,
    /// Convolution dilation in tokens (`ple.ngram_size`, as the engine uses it).
    pub dil: usize,
    /// RMS norm epsilon.
    pub eps: f32,
}

/// The weights of one PLE block, as exact f32 values (BF16 and F16 are dequantised exactly on the host).
#[derive(Clone, Copy)]
pub struct PleWeights<'a> {
    /// `ple_key` `[H*E][E]`, row-major.
    pub key: &'a [f32],
    /// The storage form of `key`.
    pub key_form: PleForm,
    /// `ple_value` `[E][E]`, row-major.
    pub value: &'a [f32],
    /// The storage form of `value`.
    pub value_form: PleForm,
    /// Per-stream norm gain of the key `[H*E]`.
    pub norm_key: &'a [f32],
    /// Per-stream norm gain of the query, the stream `[H*E]`.
    pub norm_query: &'a [f32],
    /// Per-stream norm gain of the gated value `[H*E]`.
    pub norm_conv: &'a [f32],
    /// Depthwise conv weights `[H*E][kern]`, index `ch * kern + k`.
    pub conv_w: &'a [f32],
}

/// The diagnostic readback of the last token's intermediates (the stages the tests compare with the CPU's trace).
#[derive(Clone, Debug, PartialEq)]
pub struct PleStages {
    /// The per-stream gates `[H]`, as `ple_gate` of the CPU trace.
    pub gates: Vec<f32>,
    /// The gated values `[H*E]`, as `ple_gated_value` of the CPU trace.
    pub gated: Vec<f32>,
    /// The conv output after SiLU `[H*E]`, as `ple_conv_out` of the CPU trace.
    pub conv: Vec<f32>,
}

/// The entry points of `shaders/ple.wgsl`, and the norm of `shaders/hc.wgsl`, one pipeline each.
struct PleKernels {
    norm: wgpu::ComputePipeline,
    gate: wgpu::ComputePipeline,
    conv: wgpu::ComputePipeline,
}

impl PleKernels {
    fn new(gpu: &Gpu) -> Self {
        let src = include_str!("shaders/ple.wgsl");
        Self {
            norm: pipeline(gpu, "ple_norm", include_str!("shaders/hc.wgsl"), "hc_norm"),
            gate: pipeline(gpu, "ple_gate", src, "ple_gate"),
            conv: pipeline(gpu, "ple_conv", src, "ple_conv"),
        }
    }
}

/// One PLE block on the device: its weights, the persistent conv history, and the scratch of one token.
pub struct PleBlock {
    shape: PleShape,
    kernels: PleKernels,
    w_key: wgpu::Buffer,
    key_form: PleForm,
    w_value: wgpu::Buffer,
    value_form: PleForm,
    norm_key: wgpu::Buffer,
    norm_query: wgpu::Buffer,
    norm_conv: wgpu::Buffer,
    conv_w: wgpu::Buffer,
    p_norm: wgpu::Buffer,
    p_gate: wgpu::Buffer,
    p_conv: wgpu::Buffer,
    /// The block input of the current token (`E` f32), written by [`PleBlock::set_emb`].
    emb: wgpu::Buffer,
    /// The input rounded to the 16-bit matrix type (`E` f32).
    xr: wgpu::Buffer,
    /// The key projection `[H*E]`, then its normed value.
    key: wgpu::Buffer,
    key_n: wgpu::Buffer,
    /// The normed stream `[H*E]`.
    query_n: wgpu::Buffer,
    /// The value projection `[E]`.
    value: wgpu::Buffer,
    /// The gated value `[H*E]`.
    gated: wgpu::Buffer,
    /// The normed gated value `[H*E]`, the conv's current tap.
    gated_n: wgpu::Buffer,
    /// The gates `[H]`.
    gates: wgpu::Buffer,
    /// The conv output after SiLU `[H*E]`.
    conv_out: wgpu::Buffer,
    /// The conv history `[(kern-1)*dil][H*E]`, persistent.
    hist: wgpu::Buffer,
    weight_bytes: u64,
}

impl PleBlock {
    /// Checks the shape and the weights, uploads the weights and allocates the persistent history (zeroed) and the
    /// scratch of one token.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a zero or misaligned dimension (`E` and `H*E` must be multiples of 8, the kernel at least
    /// 2 wide, the dilation at least 1) or a weight of the wrong length.
    pub fn new(ops: &Ops, shape: PleShape, w: &PleWeights) -> Result<Self, GpuError> {
        let (h, e, kern, dil) = (shape.h, shape.e, shape.kern, shape.dil);
        if h == 0 || e == 0 || kern < 2 || dil == 0 {
            return Err(GpuError::Shape(format!(
                "PLE block h={h} e={e} kern={kern} dil={dil}: needs h, e, dil >= 1 and kern >= 2"
            )));
        }
        if !e.is_multiple_of(8) {
            return Err(GpuError::Shape(format!(
                "PLE block width {e} must be a multiple of 8"
            )));
        }
        let dh = h * e;
        check_len("PLE key", w.key.len(), dh * e)?;
        check_len("PLE value", w.value.len(), e * e)?;
        check_len("PLE norm key", w.norm_key.len(), dh)?;
        check_len("PLE norm query", w.norm_query.len(), dh)?;
        check_len("PLE norm conv", w.norm_conv.len(), dh)?;
        check_len("PLE conv", w.conv_w.len(), dh * kern)?;
        let gpu = ops.gpu();
        let (dh32, e32, h32) = (dh as u32, e as u32, h as u32);
        let hist_len = (kern - 1) * dil * dh;
        let f = |n: usize| ops.buf_zero(4 * n as u64);
        let weight_bytes = 4
            * (w.key.len()
                + w.value.len()
                + w.norm_key.len()
                + w.norm_query.len()
                + w.norm_conv.len()
                + w.conv_w.len()) as u64;
        if let Some(e) = ops.gpu().take_pending_error() {
            return Err(e);
        }
        Ok(Self {
            shape,
            kernels: PleKernels::new(gpu),
            w_key: ops.buf_f32(w.key)?,
            key_form: w.key_form,
            w_value: ops.buf_f32(w.value)?,
            value_form: w.value_form,
            norm_key: ops.buf_f32(w.norm_key)?,
            norm_query: ops.buf_f32(w.norm_query)?,
            norm_conv: ops.buf_f32(w.norm_conv)?,
            conv_w: ops.buf_f32(w.conv_w)?,
            p_norm: gpu.uniform(&[dh32, e32, shape.eps.to_bits(), 0]),
            p_gate: gpu.uniform(&[h32, e32, (1.0f32 / (e as f32).sqrt()).to_bits(), 0]),
            p_conv: gpu.uniform(&[dh32, kern as u32, dil as u32, 0]),
            emb: f(e)?,
            xr: f(e)?,
            key: f(dh)?,
            key_n: f(dh)?,
            query_n: f(dh)?,
            value: f(e)?,
            gated: f(dh)?,
            gated_n: f(dh)?,
            gates: f(h)?,
            conv_out: f(dh)?,
            hist: ops.buf_zero(4 * hist_len as u64)?,
            weight_bytes,
        })
    }

    /// The bytes of the block's weights on the device: 4 bytes per value (every PLE tensor is held as f32).
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Uploads the block input of the next token: the host's n-gram embedding (`E` values, see
    /// `Qwen4Exp::ple_embedding_for`). Call before the graph that runs the token executes.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `emb` does not have `E` values.
    pub fn set_emb(&self, gpu: &Gpu, emb: &[f32]) -> Result<(), GpuError> {
        check_len("PLE input", emb.len(), self.shape.e)?;
        gpu.write(&self.emb, &f32_bytes(emb));
        Ok(())
    }

    /// Zeroes the conv history, for a new sequence. Takes effect at the next graph execution.
    pub fn reset(&self, ops: &Ops) {
        let gpu = ops.gpu();
        gpu.write(&self.hist, &vec![0u8; self.hist_len() * 4]);
    }

    /// Values in the conv history (`[(kern-1)*dil][H*E]`).
    #[must_use]
    pub fn hist_len(&self) -> usize {
        (self.shape.kern - 1) * self.shape.dil * self.shape.h * self.shape.e
    }

    /// Uploads a saved session's conv history (S19-R104), oldest column first, as [`PleBlock::read_hist`] returns it
    /// (the CPU's `ple_hist`). Overwrites the device history; takes effect at the next graph execution.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a wrong length.
    pub fn set_hist(&self, ops: &Ops, hist: &[f32]) -> Result<(), GpuError> {
        if hist.len() != self.hist_len() {
            return Err(GpuError::Shape(format!(
                "PLE history has {} values, want {}",
                hist.len(),
                self.hist_len()
            )));
        }
        ops.gpu().write(&self.hist, &f32_bytes(hist));
        Ok(())
    }

    /// Appends one token of the block to `g`: `res` (`H*E` f32) is read and updated in place, and the history advances
    /// when the graph runs. [`PleBlock::set_emb`] must have been called for this token.
    pub fn push(&self, ops: &Ops, g: &mut Graph, res: &wgpu::Buffer) {
        let gpu = ops.gpu();
        let (h, e) = (self.shape.h as u32, self.shape.e as u32);
        let dh = h * e;
        let k = &self.kernels;
        dense(
            ops,
            g,
            &self.w_key,
            self.key_form,
            &self.emb,
            &self.xr,
            &self.key,
            dh,
            e,
        );
        dense(
            ops,
            g,
            &self.w_value,
            self.value_form,
            &self.emb,
            &self.xr,
            &self.value,
            e,
            e,
        );
        // per-stream norms: the key (norm_key), the stream as the query (norm_query), read before the conv updates it
        g.push(Step::new(
            gpu,
            &k.norm,
            &[
                (0, &self.key),
                (1, &self.norm_key),
                (2, &self.key_n),
                (3, &self.p_norm),
            ],
            [h, 1, 1],
        ));
        g.push(Step::new(
            gpu,
            &k.norm,
            &[
                (0, res),
                (1, &self.norm_query),
                (2, &self.query_n),
                (3, &self.p_norm),
            ],
            [h, 1, 1],
        ));
        g.push(Step::new(
            gpu,
            &k.gate,
            &[
                (0, &self.key_n),
                (1, &self.query_n),
                (2, &self.value),
                (3, &self.gated),
                (4, &self.gates),
                (5, &self.p_gate),
            ],
            [h, 1, 1],
        ));
        g.push(Step::new(
            gpu,
            &k.norm,
            &[
                (0, &self.gated),
                (1, &self.norm_conv),
                (2, &self.gated_n),
                (3, &self.p_norm),
            ],
            [h, 1, 1],
        ));
        g.push(Step::new(
            gpu,
            &k.conv,
            &[
                (0, &self.hist),
                (1, &self.gated_n),
                (2, &self.conv_w),
                (3, &self.gated),
                (4, res),
                (5, &self.conv_out),
                (6, &self.p_conv),
            ],
            [dh.div_ceil(64).max(1), 1, 1],
        ));
    }

    /// Diagnostic read-back of the last token's gates, gated values and conv output. The graph must have run.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn read_stages(&self, ops: &Ops) -> Result<PleStages, GpuError> {
        let gpu = ops.gpu();
        let dh = self.shape.h * self.shape.e;
        Ok(PleStages {
            gates: gpu.download_f32(&self.gates, self.shape.h)?,
            gated: gpu.download_f32(&self.gated, dh)?,
            conv: gpu.download_f32(&self.conv_out, dh)?,
        })
    }

    /// Diagnostic read-back of the conv history `[(kern-1)*dil][H*E]`, oldest column first (the CPU's `ple_hist`).
    ///
    /// # Errors
    /// Read-back failures.
    pub fn read_hist(&self, ops: &Ops) -> Result<Vec<f32>, GpuError> {
        let n = self.hist_len();
        ops.gpu().download_f32(&self.hist, n)
    }
}

/// Appends `y[r] = W[r] . x` for `rows` rows of `cols` values in the block's form: F32 without input rounding, BF16 or
/// F16 through `matvec_dense16` (which rounds `x` into `xr` first).
#[allow(clippy::too_many_arguments)]
fn dense(
    ops: &Ops,
    g: &mut Graph,
    w: &wgpu::Buffer,
    form: PleForm,
    x: &wgpu::Buffer,
    xr: &wgpu::Buffer,
    y: &wgpu::Buffer,
    rows: u32,
    cols: u32,
) {
    match form {
        PleForm::F32 => g.push(ops.matvec_f32(w, x, y, rows, cols)),
        PleForm::Bf16 => ops.matvec_dense16(g, w, x, xr, y, rows, cols, true),
        PleForm::F16 => ops.matvec_dense16(g, w, x, xr, y, rows, cols, false),
    }
}
