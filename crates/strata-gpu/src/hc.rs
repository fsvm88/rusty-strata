//! The hyper-connection read and write of qwen4exp on the device (spec S19-R091, G6e): the device twin of
//! `Qwen4Exp::hc_mix` and `Qwen4Exp::hc_combine` in `strata_engine::model4`, pushed into a [`Graph`] as dispatches.
//!
//! The residual stream `res` holds `H` streams of `E` values (`H*E` f32). The read ([`HcRead`]) returns the mixed
//! `[E]` block input (and the per-stream inject `[H]`, when the block has one); the write ([`HcWrite`]) adds the block
//! output back to every stream in place, weighted per stream by `2 * sigmoid(inject / H)`.
//!
//! The read, in the CPU order: per-stream weighted RMS norm (`hc_norm`), the down projection (BF16 or F16, through
//! `Ops::matvec_dense16`), `silu(v / H)` (`hc_silu`), the up projection (`matvec_dense16`), then the gated sum over
//! the streams (`hc_gate`, summed from stream 0 upwards, then scaled by `1/H`). The inject projection, when present,
//! is a `matvec_dense16` of the normed streams.
//!
//! Differences from the CPU, all float rounding: the RMS sum of squares is an f32 tree on the device (the CPU's
//! `rms_norm_weighted` sums in f64), so the per-stream scale can differ by a couple of ulp; and `exp` (silu, sigmoid)
//! is the device's, which differs from libm by up to a few ulp. Such a difference can flip one BF16 rounding of an
//! activation, because the projections round their inputs to BF16; one flip moves the output by roughly 1e-5 relative,
//! and the tests' stage accounting counts these flips. The dense products use the engine's eight-lane f32 order through
//! `matvec_dense16` (bit-exact on equal inputs). The rest is elementwise and in the CPU's order.
//!
//! Weights are passed as exact f32 values (`strata_gguf::dequantize_row` of the stored BF16 or F16 halves), as the
//! dense matvec takes them; the uploads are not stored in the GGUF's 16-bit form.

use crate::gpu::{Gpu, GpuError};
use crate::graph::{Graph, Step};
use crate::layer::check_len;
use crate::ops::{Ops, pipeline};

/// Shape of one hyper-connection block: `h` streams of `e` values, bottleneck `rank`, the RMS epsilon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcShape {
    /// Streams (`H`, the hyper-connection count).
    pub h: usize,
    /// Embedding width per stream (`E`). A multiple of 8.
    pub e: usize,
    /// Bottleneck width (`hc_rank`). A multiple of 8.
    pub rank: usize,
    /// RMS norm epsilon.
    pub eps: f32,
}

/// The weights of one hyper-connection block, all as exact f32 values, row-major.
#[derive(Clone, Copy)]
pub struct HcWeights<'a> {
    /// Per-stream norm gain `[H*E]`.
    pub norm: &'a [f32],
    /// Down projection `[rank][H*E]`.
    pub down: &'a [f32],
    /// Up projection `[H*E][rank]`.
    pub up: &'a [f32],
    /// Inject projection `[H][H*E]`, when the block has one.
    pub inject: Option<&'a [f32]>,
    /// Whether `down`, `up` and `inject` are BF16 (`true`) or F16 (`false`): their inputs are rounded to that type.
    pub bf16: bool,
}

/// The entry points of `shaders/hc.wgsl`, one pipeline each.
struct HcKernels {
    norm: wgpu::ComputePipeline,
    silu: wgpu::ComputePipeline,
    gate: wgpu::ComputePipeline,
    combine: wgpu::ComputePipeline,
}

impl HcKernels {
    fn new(gpu: &Gpu) -> Self {
        let src = include_str!("shaders/hc.wgsl");
        Self {
            norm: pipeline(gpu, "hc_norm", src, "hc_norm"),
            silu: pipeline(gpu, "hc_silu", src, "hc_silu"),
            gate: pipeline(gpu, "hc_gate", src, "hc_gate"),
            combine: pipeline(gpu, "hc_combine", src, "hc_combine"),
        }
    }
}

fn groups(n: u32, per_group: u32) -> [u32; 3] {
    [n.div_ceil(per_group).max(1), 1, 1]
}

/// Checks the shape and the weight lengths before anything is uploaded.
fn check_shape(shape: HcShape, w: &HcWeights) -> Result<(), GpuError> {
    let (h, e, r) = (shape.h, shape.e, shape.rank);
    if h == 0 || e == 0 || r == 0 {
        return Err(GpuError::Shape(format!(
            "hyper-connection shape h={h} e={e} rank={r} has a zero dimension"
        )));
    }
    if !e.is_multiple_of(8) || !r.is_multiple_of(8) {
        return Err(GpuError::Shape(format!(
            "hyper-connection e={e} and rank={r} must be multiples of 8"
        )));
    }
    let he = h * e;
    check_len("hc norm", w.norm.len(), he)?;
    check_len("hc down", w.down.len(), r * he)?;
    check_len("hc up", w.up.len(), he * r)?;
    if let Some(inj) = w.inject {
        check_len("hc inject", inj.len(), h * he)?;
    }
    Ok(())
}

/// The hyper-connection read (spec S19-R091): `res [H*E]` to `mixed [E]` and, when the block has one, `inject [H]`.
/// Owns the weights on the device and the scratch of one token; the state is none, so one graph per token is fine.
pub struct HcRead {
    shape: HcShape,
    kernels: HcKernels,
    norm: wgpu::Buffer,
    down: wgpu::Buffer,
    up: wgpu::Buffer,
    inject: Option<wgpu::Buffer>,
    bf16: bool,
    /// Normed streams `[H*E]`.
    xn: wgpu::Buffer,
    /// Rounded input of the dense matvecs, `max(H*E, rank)` values.
    xr: wgpu::Buffer,
    /// Bottleneck `[rank]`, after the silu.
    lo: wgpu::Buffer,
    /// Up projection `[H*E]`.
    gate: wgpu::Buffer,
    p_norm: wgpu::Buffer,
    p_silu: wgpu::Buffer,
    p_gate: wgpu::Buffer,
}

impl HcRead {
    /// Checks the shapes, uploads the weights and allocates the scratch.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a zero or misaligned dimension or a weight of the wrong length.
    pub fn new(ops: &Ops, shape: HcShape, w: &HcWeights) -> Result<Self, GpuError> {
        check_shape(shape, w)?;
        let (h, e, r) = (shape.h as u32, shape.e as u32, shape.rank as u32);
        let he = h * e;
        let inv = 1.0f32 / shape.h as f32;
        let gpu = ops.gpu();
        let k = HcKernels::new(gpu);
        let f = |n: u32| ops.buf_zero(u64::from(n) * 4);
        if let Some(e) = gpu.take_pending_error() {
            return Err(e);
        }
        Ok(Self {
            shape,
            kernels: k,
            norm: ops.buf_f32(w.norm)?,
            down: ops.buf_f32(w.down)?,
            up: ops.buf_f32(w.up)?,
            inject: w.inject.map(|inj| ops.buf_f32(inj)).transpose()?,
            bf16: w.bf16,
            xn: f(he)?,
            xr: f(he.max(r))?,
            lo: f(r)?,
            gate: f(he)?,
            p_norm: gpu.uniform(&[he, e, shape.eps.to_bits(), 0]),
            p_silu: gpu.uniform(&[r, 0, 0, inv.to_bits()]),
            p_gate: gpu.uniform(&[he, e, 0, inv.to_bits()]),
        })
    }

    /// Whether the block has an inject projection (then [`Self::push`] takes an `inject` buffer).
    #[must_use]
    pub fn has_inject(&self) -> bool {
        self.inject.is_some()
    }

    /// Diagnostic read-back of the intermediates of the last run of the read graph: the normed streams `[H*E]` and the
    /// bottleneck `[rank]` after the silu (the inputs of the two BF16 projections). For the stage accounting of the
    /// tests; the graph must have run.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn read_stages(&self, ops: &Ops) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let gpu = ops.gpu();
        let he = self.shape.h * self.shape.e;
        Ok((
            gpu.download_f32(&self.xn, he)?,
            gpu.download_f32(&self.lo, self.shape.rank)?,
        ))
    }

    /// Appends one read to `g`: `res` (`H*E` f32, read only) to `mixed` (`E` f32), and to `inject` (`H` f32) when the
    /// block has one. `inject` must be `Some` exactly when [`Self::has_inject`] is true.
    ///
    /// # Panics
    /// When `inject` does not match [`Self::has_inject`] (a caller bug, checked before any dispatch is recorded).
    pub fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        res: &wgpu::Buffer,
        mixed: &wgpu::Buffer,
        inject: Option<&wgpu::Buffer>,
    ) {
        assert_eq!(
            inject.is_some(),
            self.inject.is_some(),
            "HcRead::push: inject buffer must be given exactly when the block has an inject projection"
        );
        let gpu = ops.gpu();
        let (h, e, r) = (
            self.shape.h as u32,
            self.shape.e as u32,
            self.shape.rank as u32,
        );
        let he = h * e;
        // per-stream norm: one workgroup per stream
        g.push(Step::new(
            gpu,
            &self.kernels.norm,
            &[(0, res), (1, &self.norm), (2, &self.xn), (3, &self.p_norm)],
            [h, 1, 1],
        ));
        // down projection [rank][H*E], then silu(v / H)
        ops.matvec_dense16(
            g, &self.down, &self.xn, &self.xr, &self.lo, r, he, self.bf16,
        );
        g.push(Step::new(
            gpu,
            &self.kernels.silu,
            &[(2, &self.lo), (3, &self.p_silu)],
            groups(r, 64),
        ));
        // up projection [H*E][rank], then the gated sum over the streams, scaled by 1/H
        ops.matvec_dense16(
            g, &self.up, &self.lo, &self.xr, &self.gate, he, r, self.bf16,
        );
        g.push(Step::new(
            gpu,
            &self.kernels.gate,
            &[
                (0, &self.xn),
                (1, &self.gate),
                (2, mixed),
                (3, &self.p_gate),
            ],
            groups(e, 64),
        ));
        if let (Some(w), Some(out)) = (self.inject.as_ref(), inject) {
            ops.matvec_dense16(g, w, &self.xn, &self.xr, out, h, he, self.bf16);
        }
    }
}

/// The hyper-connection write (spec S19-R091): `res[c][i] += block_out[i] * w_c`, `w_c = 2 * sigmoid(inject[c] / H)`
/// (or exactly 1 without an inject projection), in place on `res`.
pub struct HcWrite {
    kernels: HcKernels,
    h: u32,
    e: u32,
    inv: f32,
}

impl HcWrite {
    /// Compiles the write for `h` streams of `e` values.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a zero dimension.
    pub fn new(ops: &Ops, h: usize, e: usize) -> Result<Self, GpuError> {
        if h == 0 || e == 0 {
            return Err(GpuError::Shape(format!(
                "hyper-connection write h={h} e={e}"
            )));
        }
        if let Some(e) = ops.gpu().take_pending_error() {
            return Err(e);
        }
        Ok(Self {
            kernels: HcKernels::new(ops.gpu()),
            h: h as u32,
            e: e as u32,
            inv: 1.0f32 / h as f32,
        })
    }

    /// Appends one write to `g`. `res` (`H*E` f32) is updated in place; `block_out` is `E` f32; `inject` is the `H`
    /// values of [`HcRead::push`] (`None` when the block has no inject projection, which weights every stream by 1).
    pub fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        res: &wgpu::Buffer,
        block_out: &wgpu::Buffer,
        inject: Option<&wgpu::Buffer>,
    ) {
        let gpu = ops.gpu();
        let he = self.h * self.e;
        let has = u32::from(inject.is_some());
        let p = gpu.uniform(&[he, self.e, self.inv.to_bits(), has]);
        // without an inject buffer the binding is a dummy that the shader does not read (has_inject = 0)
        let inj = inject.unwrap_or(block_out);
        g.push(Step::new(
            gpu,
            &self.kernels.combine,
            &[(4, res), (5, block_out), (6, inj), (7, &p)],
            groups(he, 64),
        ));
    }
}
