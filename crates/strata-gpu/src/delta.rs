//! The gated delta-net mixer of the qwen4exp and qwen35moe linear layers on the device (spec S19-R090, G6c): the device
//! twin of the `Mixer::Linear` branch of `Qwen4Exp::forward` (`strata_engine::model4`) and of its qwen35moe twin in
//! `strata_engine::model`, which differ only in the out-gate ([`OutGate`]).
//!
//! One token is pushed into a [`Graph`] as dispatches, in the order of the CPU branch: the quantised projections qkv
//! and gate, alpha and beta (dense F16/BF16 through `Ops::matvec_dense16`), the causal depthwise conv with SiLU
//! ([`DeltaOps::conv`]), the gates ([`DeltaOps::gates`]), the recurrence with the per-head L2 norms of q and k inside
//! it ([`DeltaOps::recurrence`], `gdn_step.wgsl`, as `deltanet::delta_step` does), the gated head norm
//! ([`DeltaOps::head_gate`]), then the out projection. The conv history and the recurrent state stay on the device
//! between tokens; [`DeltaMixer::reset`] zeroes them.

use strata_engine::deltanet::LinearShape;

use crate::gdn::recurrence_pipeline;
use crate::gpu::{Gpu, GpuError};
use crate::graph::{Copy, Graph, Step};
use crate::kquant::{ActKind, WeightKind};
use crate::layer::{check_len, check_matrix};
use crate::ops::{HadamardSite, Ops, pipeline};
use crate::scratch::QuantPair;

/// The gate that multiplies the normalised head output (the CPU `blocks::gated_head_norm`): `Silu` for qwen35moe,
/// `Sigmoid` for qwen4exp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutGate {
    /// `z / (1 + e^-z)`.
    Silu,
    /// `1 / (1 + e^-z)`.
    Sigmoid,
}

/// One projection as raw GGUF bytes of `kind`: `rows` x `cols` values, rows in row-major order, as the layers take them.
#[derive(Clone, Copy)]
pub struct MixerMatrix<'a> {
    /// The raw bytes of the matrix in `kind`.
    pub bytes: &'a [u8],
    /// The weight kind (its activation type is the input quantisation).
    pub kind: WeightKind,
}

/// The weights of one linear mixer (shapes in `LinearShape` terms: `conv_dim`, `value_dim`, `n_v_heads`, `head_dim`).
#[derive(Clone, Copy)]
pub struct MixerWeights<'a> {
    /// qkv projection `[conv_dim, embd]`.
    pub qkv: MixerMatrix<'a>,
    /// Gate projection `z` `[value_dim, embd]`.
    pub gate: MixerMatrix<'a>,
    /// Output projection `[embd, value_dim]`.
    pub out: MixerMatrix<'a>,
    /// `ssm_alpha` `[n_v_heads, embd]` as the exact f32 values of its BF16 or F16 rows (`strata_gguf::dequantize_row`).
    pub alpha: &'a [f32],
    /// `ssm_beta` `[n_v_heads, embd]`, as `alpha`.
    pub beta: &'a [f32],
    /// Whether `alpha` and `beta` are BF16 (`true`) or F16 (`false`): the input is rounded to that type first.
    pub half_bf16: bool,
    /// `alpha` and `beta` are the exact values of F32 tensors (Ternary Bonsai stores them F32): the input is then NOT rounded
    /// first, as the engine's F32 matrix does not round it, and `half_bf16` is not used.
    pub alpha_f32: bool,
    /// `ssm_alpha` and `ssm_beta` as quantised matrices of a device kind (a file that stores them Q8_0, as Qwen3.5-9B does): they then
    /// run through the same quantised matvec as the other projections, and `alpha`, `beta` and `half_bf16` are not used.
    pub alpha_beta_q: Option<[MixerMatrix<'a>; 2]>,
    /// Depthwise conv weights `[conv_dim][conv_kernel]`.
    pub conv_w: &'a [f32],
    /// `ssm_dt` bias `[n_v_heads]`.
    pub dt_bias: &'a [f32],
    /// `ssm_a` `[n_v_heads]`.
    pub a: &'a [f32],
    /// Per-head output norm gain `[head_dim]`.
    pub norm: &'a [f32],
}

/// The compiled delta-net graph ops of one head dimension. Each method returns a [`Step`] to push into a graph; the
/// buffers are the caller's (the [`DeltaMixer`] owns its own).
pub struct DeltaOps {
    head_dim: usize,
    conv: wgpu::ComputePipeline,
    gates: wgpu::ComputePipeline,
    recurrence: wgpu::ComputePipeline,
    head_gate: wgpu::ComputePipeline,
}

impl DeltaOps {
    /// Compiles the four ops for `head_dim`.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `head_dim` is not a power of two in `1..=256`.
    pub fn new(gpu: &Gpu, head_dim: usize) -> Result<Self, GpuError> {
        if !head_dim.is_power_of_two() || head_dim > 256 {
            return Err(GpuError::Shape(format!(
                "head_dim {head_dim} must be a power of two <= 256"
            )));
        }
        let head_gate_src =
            include_str!("shaders/delta_head_gate.wgsl").replace("__HD__", &format!("{head_dim}u"));
        if let Some(e) = gpu.take_pending_error() {
            return Err(e);
        }
        Ok(Self {
            head_dim,
            conv: pipeline(
                gpu,
                "delta_conv",
                include_str!("shaders/delta_conv.wgsl"),
                "main",
            ),
            gates: pipeline(
                gpu,
                "delta_gates",
                include_str!("shaders/delta_gates.wgsl"),
                "main",
            ),
            recurrence: recurrence_pipeline(gpu, head_dim),
            head_gate: pipeline(gpu, "delta_head_gate", &head_gate_src, "main"),
        })
    }

    /// One causal conv step with SiLU (`deltanet::conv_step`): `hist` (`[conv_kernel-1][conv_dim]`, oldest first) is read
    /// and shifted in place, `qkv` (`conv_dim`) is the new input, `w` (`[conv_dim][conv_kernel]`), `out` (`conv_dim`).
    #[must_use]
    pub fn conv(
        &self,
        gpu: &Gpu,
        shape: &LinearShape,
        hist: &wgpu::Buffer,
        qkv: &wgpu::Buffer,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> Step {
        let cd = shape.conv_dim() as u32;
        let p = gpu.uniform(&[cd, shape.conv_kernel as u32, 0, 0]);
        Step::new(
            gpu,
            &self.conv,
            &[(0, hist), (1, qkv), (2, w), (3, out), (4, &p)],
            [cd.div_ceil(64).max(1), 1, 1],
        )
    }

    /// The gates (`blocks::delta_gates`) of `n_v` value heads: `gb = [g | beta]` with `beta = sigmoid(beta_raw)` and
    /// `g = softplus(alpha_raw + dt_bias) * a_gain`. `gb` has `2 * n_v` values, the layout of the recurrence.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn gates(
        &self,
        gpu: &Gpu,
        n_v: u32,
        beta_raw: &wgpu::Buffer,
        alpha_raw: &wgpu::Buffer,
        dt_bias: &wgpu::Buffer,
        a_gain: &wgpu::Buffer,
        gb: &wgpu::Buffer,
    ) -> Step {
        let p = gpu.uniform(&[n_v, 0, 0, 0]);
        Step::new(
            gpu,
            &self.gates,
            &[
                (0, beta_raw),
                (1, alpha_raw),
                (2, dt_bias),
                (3, a_gain),
                (4, gb),
                (5, &p),
            ],
            [n_v.div_ceil(64).max(1), 1, 1],
        )
    }

    /// One recurrence step for all value heads (`deltanet::delta_step`, `gdn_step.wgsl`): `s` is the state (updated in
    /// place), `conv_out` the convolved `[q | k | v]`, `gb` the `[g | beta]` of [`DeltaOps::gates`], `out` `value_dim`.
    ///
    /// # Panics
    /// If `shape.head_dim` is not the head dimension this ops set was compiled for.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn recurrence(
        &self,
        gpu: &Gpu,
        shape: &LinearShape,
        eps: f32,
        s: &wgpu::Buffer,
        conv_out: &wgpu::Buffer,
        gb: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> Step {
        assert_eq!(
            shape.head_dim, self.head_dim,
            "recurrence compiled for another head dimension"
        );
        let (nk, nv) = (shape.n_k_heads as u32, shape.n_v_heads as u32);
        // the layout of gdn_step.wgsl's Params: n_k, n_v, pad, pad, eps, pad, pad, pad
        let p = gpu.uniform(&[nk, nv, 0, 0, eps.to_bits(), 0, 0, 0]);
        Step::new(
            gpu,
            &self.recurrence,
            &[(0, s), (1, conv_out), (2, gb), (3, out), (4, &p)],
            [nv, 1, 1],
        )
    }

    /// The gated head norm (`blocks::gated_head_norm`): `o` and `z` are `[n_v][head_dim]`, `norm` `[head_dim]`, `out`
    /// `[n_v][head_dim]`.
    ///
    /// # Panics
    /// If `shape.head_dim` is not the head dimension this ops set was compiled for.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn head_gate(
        &self,
        gpu: &Gpu,
        shape: &LinearShape,
        o: &wgpu::Buffer,
        z: &wgpu::Buffer,
        norm: &wgpu::Buffer,
        out: &wgpu::Buffer,
        eps: f32,
        act: OutGate,
    ) -> Step {
        assert_eq!(
            shape.head_dim, self.head_dim,
            "head gate compiled for another head dimension"
        );
        let p = gpu.uniform(&[u32::from(act == OutGate::Silu), eps.to_bits(), 0, 0]);
        Step::new(
            gpu,
            &self.head_gate,
            &[(0, o), (1, z), (2, norm), (3, out), (4, &p)],
            [shape.n_v_heads as u32, 1, 1],
        )
    }
}

/// A projection on the device: its weight buffer and kind.
struct Proj {
    w: wgpu::Buffer,
    kind: WeightKind,
}

impl Proj {
    /// Uploads a matrix of file kind `kind` in its device form (a PTQ1_0 matrix is repacked to PQ2_0, see
    /// `kquant::device_form`).
    fn of(gpu: &Gpu, kind: WeightKind, bytes: &[u8], cols: usize) -> Self {
        let (kind, bytes) = crate::kquant::device_form(kind, bytes, cols);
        Self {
            w: gpu.upload(&bytes),
            kind,
        }
    }
}

/// The scratch of a batched delta-net chunk of up to `t` tokens ([`DeltaMixer::push_chunk`]): the rows of every batched projection and of the
/// per-token core's result. One per model (every delta-net layer has the same shape).
pub struct DeltaChunk {
    t: usize,
    e: usize,
    vd: usize,
    xh: wgpu::Buffer,
    xr: wgpu::Buffer,
    xq: QuantPair,
    qkv_rows: wgpu::Buffer,
    z_rows: wgpu::Buffer,
    alpha_rows: wgpu::Buffer,
    beta_rows: wgpu::Buffer,
    normed_rows: wgpu::Buffer,
    nh: wgpu::Buffer,
    oq: QuantPair,
}

impl DeltaChunk {
    /// Scratch for chunks of at most `t` tokens (`1..=KQ_MAX_T`) of a delta-net mixer of `shape` at model width `e`.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a `t` outside the tiled kernels' limits; the errors of the allocations.
    pub fn new(ops: &Ops, shape: &LinearShape, e: usize, t: usize) -> Result<Self, GpuError> {
        if t == 0 || t > crate::kquant::KQ_MAX_T as usize {
            return Err(GpuError::Shape(format!(
                "a delta-net chunk of {t} tokens is outside 1..={}",
                crate::kquant::KQ_MAX_T
            )));
        }
        let gpu = ops.gpu();
        let (cd, vd, nv) = (shape.conv_dim(), shape.value_dim(), shape.n_v_heads);
        let b = |n: usize| ops.buf_zero(4 * n as u64);
        Ok(Self {
            t,
            e,
            vd,
            xh: b(t * e)?,
            xr: b(t * e)?,
            xq: QuantPair::new_mult(gpu, e, t)?.0,
            qkv_rows: b(t * cd)?,
            z_rows: b(t * vd)?,
            alpha_rows: b(t * nv)?,
            beta_rows: b(t * nv)?,
            normed_rows: b(t * vd)?,
            nh: b(t * vd)?,
            oq: QuantPair::new_mult(gpu, vd, t)?.0,
        })
    }
}

/// The gated delta-net mixer of one linear layer on the device (spec S19-R090), with its persistent state.
pub struct DeltaMixer {
    shape: LinearShape,
    embd: usize,
    eps: f32,
    gate: OutGate,
    kernels: DeltaOps,
    qkv: Proj,
    zproj: Proj,
    out: Proj,
    w_alpha: wgpu::Buffer,
    w_beta: wgpu::Buffer,
    half_bf16: bool,
    alpha_f32: bool,
    /// The quantised alpha and beta projections (see [`MixerWeights::alpha_beta_q`]).
    ab_q: Option<[Proj; 2]>,
    conv_w: wgpu::Buffer,
    dt_bias: wgpu::Buffer,
    a_gain: wgpu::Buffer,
    norm: wgpu::Buffer,
    /// Conv history `[conv_kernel-1][conv_dim]`, persistent.
    hist: wgpu::Buffer,
    /// Recurrent state `[n_v][head_dim][head_dim]`, persistent.
    s: wgpu::Buffer,
    /// The quantised input of the qkv and gate projections (`embd` values).
    xq: QuantPair,
    /// The quantised normed output for the out projection (`value_dim` values).
    oq: QuantPair,
    /// The input rounded to the dense F16/BF16 type of alpha and beta (`embd` values).
    xr: wgpu::Buffer,
    qkv_v: wgpu::Buffer,
    z: wgpu::Buffer,
    alpha_raw: wgpu::Buffer,
    beta_raw: wgpu::Buffer,
    gb: wgpu::Buffer,
    conv_out: wgpu::Buffer,
    o: wgpu::Buffer,
    normed: wgpu::Buffer,
    /// The Hadamard transforms of a folded file (the normed input of the qkv and gate projections, the gated output before
    /// `ssm_out`), when present; see [`DeltaMixer::with_hadamard`].
    hd: Option<DeltaHd>,
}

/// The Hadamard sites of a delta-net mixer and their scratch.
struct DeltaHd {
    norm: HadamardSite,
    ssm: HadamardSite,
    /// The transformed input (`embd` values) and the transformed gated output (`value_dim` values).
    xh: wgpu::Buffer,
    nh: wgpu::Buffer,
}

impl DeltaMixer {
    /// This mixer for a Hadamard-folded file (S17-R009): `norm` transforms the normed input that `attn_qkv` and `attn_gate` read
    /// (`ssm_alpha` and `ssm_beta` keep the raw normed input, as the format has it), `ssm` the gated head output (with its value-head
    /// reorder) that `ssm_out` reads.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `alpha` and `beta` are quantised matrices (a folded file stores them as floats), or a site of the
    /// wrong width; the errors of the allocations.
    pub fn with_hadamard(
        mut self,
        ops: &Ops,
        norm: &HadamardSite,
        ssm: &HadamardSite,
    ) -> Result<Self, GpuError> {
        if self.ab_q.is_some() {
            return Err(GpuError::Shape(
                "a Hadamard-folded delta net has float ssm_alpha and ssm_beta".into(),
            ));
        }
        let (e, vd) = (self.embd, self.shape.value_dim());
        if norm.width() != e || ssm.width() != vd {
            return Err(GpuError::Shape(format!(
                "delta Hadamard sites of widths {}/{}, want {e}/{vd}",
                norm.width(),
                ssm.width()
            )));
        }
        self.hd = Some(DeltaHd {
            norm: norm.clone(),
            ssm: ssm.clone(),
            xh: ops.buf_zero(e as u64 * 4)?,
            nh: ops.buf_zero(vd as u64 * 4)?,
        });
        Ok(self)
    }

    /// Checks every shape and weight (before any upload), uploads the weights, and allocates the persistent state
    /// (zeroed) and the scratch of one token.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or weight that does not fit (a head dimension that is not a power of two up to
    /// 256, a conv kernel below 2, `embd` not a multiple of 8, a wrong length or a matrix the kind cannot hold).
    pub fn new(
        ops: &Ops,
        shape: LinearShape,
        embd: usize,
        eps: f32,
        gate: OutGate,
        w: &MixerWeights,
    ) -> Result<Self, GpuError> {
        let gpu = ops.gpu();
        let (cd, vd, nv, hd, kern) = (
            shape.conv_dim(),
            shape.value_dim(),
            shape.n_v_heads,
            shape.head_dim,
            shape.conv_kernel,
        );
        if kern < 2 {
            return Err(GpuError::Shape(format!(
                "conv_kernel {kern} must be at least 2"
            )));
        }
        if nv == 0 || shape.n_k_heads == 0 {
            return Err(GpuError::Shape("no key or value heads".into()));
        }
        if embd == 0 || !embd.is_multiple_of(8) {
            return Err(GpuError::Shape(format!(
                "embd {embd} must be a multiple of 8"
            )));
        }
        check_matrix("qkv", w.qkv.bytes, cd, embd, w.qkv.kind)?;
        check_matrix("gate", w.gate.bytes, vd, embd, w.gate.kind)?;
        check_matrix("out", w.out.bytes, embd, vd, w.out.kind)?;
        if let Some(ab) = &w.alpha_beta_q {
            check_matrix("alpha", ab[0].bytes, nv, embd, ab[0].kind)?;
            check_matrix("beta", ab[1].bytes, nv, embd, ab[1].kind)?;
        } else {
            check_len("alpha", w.alpha.len(), nv * embd)?;
            check_len("beta", w.beta.len(), nv * embd)?;
        }
        check_len("conv_w", w.conv_w.len(), cd * kern)?;
        check_len("dt_bias", w.dt_bias.len(), nv)?;
        check_len("a", w.a.len(), nv)?;
        check_len("norm", w.norm.len(), hd)?;

        let kernels = DeltaOps::new(gpu, hd)?;
        let (xq, _) = QuantPair::new(gpu, embd)?;
        let (oq, _) = QuantPair::new(gpu, vd)?;
        if let Some(e) = gpu.take_pending_error() {
            return Err(e);
        }
        Ok(Self {
            shape,
            embd,
            eps,
            gate,
            kernels,
            qkv: Proj::of(gpu, w.qkv.kind, w.qkv.bytes, embd),
            zproj: Proj::of(gpu, w.gate.kind, w.gate.bytes, embd),
            out: Proj::of(gpu, w.out.kind, w.out.bytes, vd),
            w_alpha: if w.alpha_beta_q.is_some() {
                ops.buf_zero(4)?
            } else {
                ops.buf_f32(w.alpha)?
            },
            w_beta: if w.alpha_beta_q.is_some() {
                ops.buf_zero(4)?
            } else {
                ops.buf_f32(w.beta)?
            },
            half_bf16: w.half_bf16,
            alpha_f32: w.alpha_f32,
            ab_q: w.alpha_beta_q.map(|ab| {
                [
                    Proj::of(gpu, ab[0].kind, ab[0].bytes, embd),
                    Proj::of(gpu, ab[1].kind, ab[1].bytes, embd),
                ]
            }),
            conv_w: ops.buf_f32(w.conv_w)?,
            dt_bias: ops.buf_f32(w.dt_bias)?,
            a_gain: ops.buf_f32(w.a)?,
            norm: ops.buf_f32(w.norm)?,
            hist: ops.buf_zero((kern - 1) as u64 * cd as u64 * 4)?,
            s: ops.buf_zero((nv * hd * hd) as u64 * 4)?,
            xq,
            oq,
            xr: ops.buf_zero(embd as u64 * 4)?,
            qkv_v: ops.buf_zero(cd as u64 * 4)?,
            z: ops.buf_zero(vd as u64 * 4)?,
            alpha_raw: ops.buf_zero(nv as u64 * 4)?,
            beta_raw: ops.buf_zero(nv as u64 * 4)?,
            gb: ops.buf_zero(2 * nv as u64 * 4)?,
            conv_out: ops.buf_zero(cd as u64 * 4)?,
            o: ops.buf_zero(vd as u64 * 4)?,
            normed: ops.buf_zero(vd as u64 * 4)?,
            hd: None,
        })
    }

    /// Appends one token's mixer to `g`: `input` (`embd` f32, the normed hyper-connection stream) to `output` (`embd`
    /// f32). The state advances on the device when the graph runs. Call once per graph; the graph is then executed
    /// once per token, as `DenseDev::push` is.
    pub fn push(&self, ops: &Ops, g: &mut Graph, input: &wgpu::Buffer, output: &wgpu::Buffer) {
        let gpu = ops.gpu();
        let (cd, vd, nv) = (
            self.shape.conv_dim(),
            self.shape.value_dim(),
            self.shape.n_v_heads,
        );
        let e = self.embd as u32;
        let mut acts = vec![self.qkv.kind.act(), self.zproj.kind.act()];
        if let Some(ab) = &self.ab_q {
            acts.extend([ab[0].kind.act(), ab[1].kind.act()]);
        }
        // a folded file: the qkv and gate projections read the transformed normed input (alpha and beta below keep the raw one)
        let xin = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.norm, input, &h.xh, 1));
                &h.xh
            }
            None => input,
        };
        quantise(ops, g, &self.xq, xin, &acts, self.embd);
        let (qa, da) = act_in(&self.xq, xin, self.qkv.kind.act());
        g.push(ops.matvec_kind(
            self.qkv.kind,
            &self.qkv.w,
            qa,
            da,
            &self.qkv_v,
            cd as u32,
            e,
        ));
        let (qa, da) = act_in(&self.xq, xin, self.zproj.kind.act());
        g.push(ops.matvec_kind(
            self.zproj.kind,
            &self.zproj.w,
            qa,
            da,
            &self.z,
            vd as u32,
            e,
        ));
        if let Some(ab) = &self.ab_q {
            for (p, out) in [(&ab[0], &self.alpha_raw), (&ab[1], &self.beta_raw)] {
                let (qa, da) = act_in(&self.xq, input, p.kind.act());
                g.push(ops.matvec_kind(p.kind, &p.w, qa, da, out, nv as u32, e));
            }
        } else if self.alpha_f32 {
            // F32 alpha and beta: the plain f32 dot of the engine's F32 matrix, the input unrounded
            ops.push_matvec_f32(g, &self.w_alpha, input, &self.alpha_raw, nv as u32, e);
            ops.push_matvec_f32(g, &self.w_beta, input, &self.beta_raw, nv as u32, e);
        } else {
            ops.matvec_dense16(
                g,
                &self.w_alpha,
                input,
                &self.xr,
                &self.alpha_raw,
                nv as u32,
                e,
                self.half_bf16,
            );
            ops.matvec_dense16(
                g,
                &self.w_beta,
                input,
                &self.xr,
                &self.beta_raw,
                nv as u32,
                e,
                self.half_bf16,
            );
        }
        let k = &self.kernels;
        g.push(k.conv(
            gpu,
            &self.shape,
            &self.hist,
            &self.qkv_v,
            &self.conv_w,
            &self.conv_out,
        ));
        g.push(k.gates(
            gpu,
            nv as u32,
            &self.beta_raw,
            &self.alpha_raw,
            &self.dt_bias,
            &self.a_gain,
            &self.gb,
        ));
        g.push(k.recurrence(
            gpu,
            &self.shape,
            self.eps,
            &self.s,
            &self.conv_out,
            &self.gb,
            &self.o,
        ));
        g.push(k.head_gate(
            gpu,
            &self.shape,
            &self.o,
            &self.z,
            &self.norm,
            &self.normed,
            self.eps,
            self.gate,
        ));
        let nin = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.ssm, &self.normed, &h.nh, 1));
                &h.nh
            }
            None => &self.normed,
        };
        quantise(ops, g, &self.oq, nin, &[self.out.kind.act()], vd);
        let (qa, da) = act_in(&self.oq, nin, self.out.kind.act());
        g.push(ops.matvec_kind(self.out.kind, &self.out.w, qa, da, output, e, vd as u32));
    }

    /// Appends the delta-net mixer of `t` tokens to `g` (S19-R106): the qkv, gate, alpha, beta and output projections batched through the
    /// tiled kernels (each weight block read once for the chunk), the state-carrying core (conv, gates, recurrence, head gate) run token
    /// by token on the single-token buffers, fed by copies. `input` is `t` rows of `E` normed values, `output` receives `t` rows of `E`;
    /// bit-identical per token to [`DeltaMixer::push`].
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a chunk above the scratch's size or scratch of another shape.
    pub fn push_chunk(
        &self,
        ops: &Ops,
        g: &mut Graph,
        sc: &DeltaChunk,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        t: usize,
    ) -> Result<(), GpuError> {
        let gpu = ops.gpu();
        let (cd, vd, nv) = (
            self.shape.conv_dim(),
            self.shape.value_dim(),
            self.shape.n_v_heads,
        );
        let e = self.embd;
        if t == 0 || t > sc.t || sc.e != e || sc.vd != vd {
            return Err(GpuError::Shape(
                "a delta-net chunk needs scratch of the mixer's shape".into(),
            ));
        }
        let mut acts = vec![self.qkv.kind.act(), self.zproj.kind.act()];
        if let Some(ab) = &self.ab_q {
            acts.extend([ab[0].kind.act(), ab[1].kind.act()]);
        }
        let xin = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.norm, input, &sc.xh, t as u32));
                &sc.xh
            }
            None => input,
        };
        quantise(ops, g, &sc.xq, xin, &acts, t * e);
        for (proj, y, rows) in [(&self.qkv, &sc.qkv_rows, cd), (&self.zproj, &sc.z_rows, vd)] {
            let (qa, da) = act_in(&sc.xq, xin, proj.kind.act());
            g.push(ops.matvec_kind_t(
                proj.kind,
                &proj.w,
                qa,
                da,
                y,
                rows as u32,
                e as u32,
                t as u32,
            )?);
        }
        // alpha and beta read the raw normed input (a folded file refuses quantised ones, so `xin` is `input` there)
        if let Some(ab) = &self.ab_q {
            for (p, out) in [(&ab[0], &sc.alpha_rows), (&ab[1], &sc.beta_rows)] {
                let (qa, da) = act_in(&sc.xq, xin, p.kind.act());
                g.push(
                    ops.matvec_kind_t(p.kind, &p.w, qa, da, out, nv as u32, e as u32, t as u32)?,
                );
            }
        } else if self.alpha_f32 {
            g.push(ops.matvec_f32_t(
                &self.w_alpha,
                input,
                &sc.alpha_rows,
                nv as u32,
                e as u32,
                t as u32,
            )?);
            g.push(ops.matvec_f32_t(
                &self.w_beta,
                input,
                &sc.beta_rows,
                nv as u32,
                e as u32,
                t as u32,
            )?);
        } else {
            g.push(ops.round_act(input, &sc.xr, (t * e) as u32, self.half_bf16));
            g.push(ops.matvec_f32_t(
                &self.w_alpha,
                &sc.xr,
                &sc.alpha_rows,
                nv as u32,
                e as u32,
                t as u32,
            )?);
            g.push(ops.matvec_f32_t(
                &self.w_beta,
                &sc.xr,
                &sc.beta_rows,
                nv as u32,
                e as u32,
                t as u32,
            )?);
        }
        let k = &self.kernels;
        let f = |n: usize| 4 * n as u64;
        for i in 0..t {
            let i64_ = i as u64;
            for (src, per, dst) in [
                (&sc.qkv_rows, f(cd), &self.qkv_v),
                (&sc.z_rows, f(vd), &self.z),
                (&sc.alpha_rows, f(nv), &self.alpha_raw),
                (&sc.beta_rows, f(nv), &self.beta_raw),
            ] {
                g.push_copy(Copy::new(src, per * i64_, dst, 0, per));
            }
            g.push(k.conv(
                gpu,
                &self.shape,
                &self.hist,
                &self.qkv_v,
                &self.conv_w,
                &self.conv_out,
            ));
            g.push(k.gates(
                gpu,
                nv as u32,
                &self.beta_raw,
                &self.alpha_raw,
                &self.dt_bias,
                &self.a_gain,
                &self.gb,
            ));
            g.push(k.recurrence(
                gpu,
                &self.shape,
                self.eps,
                &self.s,
                &self.conv_out,
                &self.gb,
                &self.o,
            ));
            g.push(k.head_gate(
                gpu,
                &self.shape,
                &self.o,
                &self.z,
                &self.norm,
                &self.normed,
                self.eps,
                self.gate,
            ));
            g.push_copy(Copy::new(
                &self.normed,
                0,
                &sc.normed_rows,
                f(vd) * i64_,
                f(vd),
            ));
        }
        let nin = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.ssm, &sc.normed_rows, &sc.nh, t as u32));
                &sc.nh
            }
            None => &sc.normed_rows,
        };
        quantise(ops, g, &sc.oq, nin, &[self.out.kind.act()], t * vd);
        let (qa, da) = act_in(&sc.oq, nin, self.out.kind.act());
        g.push(ops.matvec_kind_t(
            self.out.kind,
            &self.out.w,
            qa,
            da,
            output,
            e as u32,
            vd as u32,
            t as u32,
        )?);
        Ok(())
    }

    /// Zeroes the conv history and the recurrent state, for a new sequence. Takes effect at the next graph execution.
    pub fn reset(&self, ops: &Ops) {
        let gpu = ops.gpu();
        gpu.write(&self.hist, &vec![0u8; self.hist_len() * 4]);
        gpu.write(&self.s, &vec![0u8; self.s_len() * 4]);
    }

    /// Uploads a saved session's state in the CPU layouts (S19-R104): the conv history `[conv_kernel-1][conv_dim]`,
    /// then the recurrent state `[n_v][head_dim][head_dim]`, as [`DeltaMixer::read_state`] returns them. Overwrites
    /// the device state; takes effect at the next graph execution.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a wrong length.
    pub fn set_state(&self, ops: &Ops, conv: &[f32], s: &[f32]) -> Result<(), GpuError> {
        if conv.len() != self.hist_len() || s.len() != self.s_len() {
            return Err(GpuError::Shape(format!(
                "delta state has {}/{} values, want {}/{}",
                conv.len(),
                s.len(),
                self.hist_len(),
                self.s_len()
            )));
        }
        let gpu = ops.gpu();
        gpu.write(&self.hist, &crate::gpu::f32_bytes(conv));
        gpu.write(&self.s, &crate::gpu::f32_bytes(s));
        Ok(())
    }

    /// The device state as the CPU layouts: the conv history `[conv_kernel-1][conv_dim]` and the recurrent state
    /// `[n_v][head_dim][head_dim]`. Waits for the device.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn read_state(&self, ops: &Ops) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let gpu = ops.gpu();
        Ok((
            gpu.download_f32(&self.hist, self.hist_len())?,
            gpu.download_f32(&self.s, self.s_len())?,
        ))
    }

    fn hist_len(&self) -> usize {
        (self.shape.conv_kernel - 1) * self.shape.conv_dim()
    }

    fn s_len(&self) -> usize {
        self.shape.n_v_heads * self.shape.head_dim * self.shape.head_dim
    }
}

/// Appends the quantisation of `x` (`n` values) into each activation type of `kinds` that is quantised (each once; the
/// f32 kinds read `x` as it is).
pub(crate) fn quantise(
    ops: &Ops,
    g: &mut Graph,
    pair: &QuantPair,
    x: &wgpu::Buffer,
    kinds: &[ActKind],
    n: usize,
) {
    let mut done: Vec<ActKind> = Vec::new();
    for &kind in kinds {
        if kind == ActKind::F32 || done.contains(&kind) {
            continue;
        }
        done.push(kind);
        let (q, d) = pair.get(kind);
        g.push(ops.quantize_act(kind, x, q, d, n as u32));
    }
}

/// The quantised input of activation type `kind` (for f32 kinds, `x` itself), as the matvec takes it.
pub(crate) fn act_in<'a>(
    pair: &'a QuantPair,
    x: &'a wgpu::Buffer,
    kind: ActKind,
) -> (&'a wgpu::Buffer, &'a wgpu::Buffer) {
    if kind == ActKind::F32 {
        (x, x)
    } else {
        pair.get(kind)
    }
}
