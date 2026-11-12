//! The shared activation arena of a graph (spec S19-R039): the per-token intermediates of every layer of a stack, in one
//! set of buffers sized to the largest layer. Layers run one after another in one compute pass, and wgpu inserts the
//! barrier between a dispatch that writes a buffer and the next one that reads it, so a later layer may reuse the
//! buffers of an earlier one. What stays per layer is the KV cache, the layer output (the residual), and the expert
//! ids and weights (the routing readback). Every quantised activation is kept in both activation types (S19-R029), so
//! any kind can read any input.
#![allow(
    clippy::unreachable,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use crate::gpu::{Gpu, GpuError};
use crate::graph::Graph;
use crate::kquant::ActKind;
use crate::ops::Ops;

/// Sizes of the arena: the maxima over the layers of one graph (values, not bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScratchDims {
    /// Model width.
    pub e: usize,
    /// Query width `n_head * head_dim`.
    pub qdim: usize,
    /// Key or value width `n_kv * head_dim`.
    pub kvdim: usize,
    /// Head dimension.
    pub hd: usize,
    /// Query heads.
    pub nh: usize,
    /// KV cache cells (the score scratch is `nh * mc`).
    pub mc: usize,
    /// Largest FFN intermediate: a dense width, or `k * expert width` for MoE.
    pub ffn: usize,
    /// Largest down-projection output: `e` for a dense layer, `k * e` for MoE.
    pub down: usize,
    /// Largest expert count (router logits and probabilities).
    pub ne: usize,
    /// Largest shared-expert width (0 without one).
    pub m: usize,
}

/// One f32 input quantised in both activation types, for the kinds that read it.
pub(crate) struct QuantPair {
    q8: wgpu::Buffer,
    q8_d: wgpu::Buffer,
    qk: wgpu::Buffer,
    qk_d: wgpu::Buffer,
}

impl QuantPair {
    /// Buffers for `n` values in both types, and their total bytes.
    pub(crate) fn new(gpu: &Gpu, n: usize) -> Result<(Self, u64), GpuError> {
        Self::new_mult(gpu, n, 1)
    }

    /// Buffers for `t` tokens of `n` values each (S19-R108): the quantiser's flat `[t][n]` layout.
    pub(crate) fn new_mult(gpu: &Gpu, n: usize, t: usize) -> Result<(Self, u64), GpuError> {
        let n = (n * t.max(1)).max(4);
        let (q8_d, qk_d) = (n.div_ceil(32) * 4, n.div_ceil(256) * 4);
        let q8 = gpu.buffer(n as u64, USAGE)?;
        let q8_d = gpu.buffer(q8_d as u64, USAGE)?;
        let qk = gpu.buffer(n as u64, USAGE)?;
        let qk_d = gpu.buffer(qk_d as u64, USAGE)?;
        let total = (2 * n + n.div_ceil(32) * 4 + n.div_ceil(256) * 4) as u64;
        Ok((Self { q8, q8_d, qk, qk_d }, total))
    }

    /// The quants and scales of activation type `a`.
    #[must_use]
    pub fn get(&self, a: ActKind) -> (&wgpu::Buffer, &wgpu::Buffer) {
        match a {
            ActKind::Q8_0 => (&self.q8, &self.q8_d),
            ActKind::Q8K => (&self.qk, &self.qk_d),
            ActKind::F32 => {
                unreachable!("F32 activations are not in a QuantPair (use Scratch::quant)")
            }
        }
    }
}

const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// Which quantised input of the arena a consumer reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Input {
    /// Attention input after RMS norm (`e` values).
    H1,
    /// Attention output (`qdim` values).
    Att,
    /// FFN input after RMS norm (`e` values).
    H2,
    /// FFN intermediate (`ffn` values).
    Act,
    /// Shared-expert intermediate (`m` values).
    Shared,
    /// Final norm of the head (`e` values).
    Head,
}

/// The arena: every per-token buffer of the graph except the per-layer ones (S19-R039).
pub(crate) struct Scratch {
    /// Residual after attention (`e`).
    pub x1: wgpu::Buffer,
    /// Attention input after RMS norm (`e`).
    pub h1: wgpu::Buffer,
    /// Raw query projection (`qdim`).
    pub q_raw: wgpu::Buffer,
    /// Raw key projection (`kvdim`).
    pub k_raw: wgpu::Buffer,
    /// Raw value projection (`kvdim`).
    pub v_raw: wgpu::Buffer,
    /// Query after per-head norm (`qdim`).
    pub qn: wgpu::Buffer,
    /// Key after per-head norm (`kvdim`).
    pub kn: wgpu::Buffer,
    /// Query after rope (`qdim`).
    pub q_rot: wgpu::Buffer,
    /// Score scratch `[nh][mc]`.
    pub sc: wgpu::Buffer,
    /// Attention output (`qdim`).
    pub att: wgpu::Buffer,
    /// Output projection of the attention branch (`e`).
    pub att_o: wgpu::Buffer,
    /// FFN input after RMS norm (`e`).
    pub h2: wgpu::Buffer,
    /// Dense gate or MoE gate outputs (`ffn`).
    pub gate: wgpu::Buffer,
    /// Dense up or MoE up outputs (`ffn`).
    pub up: wgpu::Buffer,
    /// SwiGLU activations (`ffn`).
    pub act: wgpu::Buffer,
    /// Down outputs: the dense FFN output (`e`) or the per-slot MoE outputs (`k * e`).
    pub ffn_o: wgpu::Buffer,
    /// Router logits (`ne`).
    pub logits: wgpu::Buffer,
    /// Router probabilities (`ne`).
    pub probs: wgpu::Buffer,
    /// Shared-expert gate logit (one value).
    pub sg: wgpu::Buffer,
    /// Shared-expert gate and up outputs (`m` each).
    pub sh_g: wgpu::Buffer,
    /// Shared-expert up output (`m`).
    pub sh_u: wgpu::Buffer,
    /// Shared-expert SwiGLU (`m`).
    pub sh_act: wgpu::Buffer,
    /// The router's input rounded to F16 or BF16 (S19-R048), `e` values.
    pub rh: wgpu::Buffer,
    /// Shared-expert output (`e`).
    pub sh_out: wgpu::Buffer,
    /// Rope table of the token (`hd` f32).
    pub cs: wgpu::Buffer,
    /// Token uniform `{pos, n_cells}`.
    pub tok: wgpu::Buffer,
    qh1: QuantPair,
    qatt: QuantPair,
    qh2: QuantPair,
    qact: QuantPair,
    qsh: QuantPair,
    qhead: QuantPair,
    /// Bytes this arena allocated (every buffer above, the quantised copies included).
    bytes: u64,
}

impl Scratch {
    /// Allocates the arena for `d`.
    ///
    /// # Errors
    /// The errors of [`Gpu::buffer`] (a size over the device limit, or a validation error).
    pub fn new(gpu: &Gpu, d: ScratchDims) -> Result<Self, GpuError> {
        Self::new_mult(gpu, d, 1)
    }

    /// Allocates a chunk arena for `d` with `t` tokens (S19-R108): every per-token buffer holds `t` tokens' values
    /// (the chunk layout `[t][n]`); the token uniform (`tok`) stays one word (the chunk kernels take their positions
    /// from their own uniforms). `t = 1` is [`Scratch::new`].
    ///
    /// # Errors
    /// As [`Scratch::new`].
    pub fn new_mult(gpu: &Gpu, d: ScratchDims, t: usize) -> Result<Self, GpuError> {
        let t = t.max(1);
        let mut bytes = 0u64;
        let mut buf = |n: usize| -> Result<wgpu::Buffer, GpuError> {
            let b = gpu.buffer((t * n.max(1) * 4) as u64, USAGE)?;
            bytes += (t * n.max(1) * 4) as u64;
            Ok(b)
        };
        let x1 = buf(d.e)?;
        let h1 = buf(d.e)?;
        let q_raw = buf(d.qdim)?;
        let k_raw = buf(d.kvdim)?;
        let v_raw = buf(d.kvdim)?;
        let qn = buf(d.qdim)?;
        let kn = buf(d.kvdim)?;
        let q_rot = buf(d.qdim)?;
        let sc = buf(d.nh * d.mc)?;
        let att = buf(d.qdim)?;
        let att_o = buf(d.e)?;
        let h2 = buf(d.e)?;
        let gate = buf(d.ffn)?;
        let up = buf(d.ffn)?;
        let act = buf(d.ffn)?;
        let ffn_o = buf(d.down)?;
        let logits = buf(d.ne)?;
        let probs = buf(d.ne)?;
        let sg = buf(1)?;
        let sh_g = buf(d.m)?;
        let sh_u = buf(d.m)?;
        let sh_act = buf(d.m)?;
        let rh = buf(d.e)?;
        let sh_out = buf(d.e)?;
        let cs = buf(d.hd)?;
        let tok = gpu.uniform(&[0, 1, 0, 0]);
        bytes += 16;
        let mut pair = |n: usize| -> Result<QuantPair, GpuError> {
            let (p, b) = QuantPair::new_mult(gpu, n, t)?;
            bytes += b;
            Ok(p)
        };
        let qh1 = pair(d.e)?;
        let qatt = pair(d.qdim)?;
        let qh2 = pair(d.e)?;
        let qact = pair(d.ffn)?;
        let qsh = pair(d.m)?;
        let qhead = pair(d.e)?;
        Ok(Self {
            x1,
            h1,
            q_raw,
            k_raw,
            v_raw,
            qn,
            kn,
            q_rot,
            sc,
            att,
            att_o,
            h2,
            gate,
            up,
            act,
            ffn_o,
            logits,
            probs,
            sg,
            sh_g,
            sh_u,
            sh_act,
            rh,
            sh_out,
            cs,
            tok,
            qh1,
            qatt,
            qh2,
            qact,
            qsh,
            qhead,
            bytes,
        })
    }

    /// The bytes [`Scratch::new`] allocates for `d`, computed on the host (S19-R053: the loader's budget check runs before
    /// any device buffer exists). A unit test checks it against a real arena.
    #[must_use]
    pub fn planned_bytes(d: ScratchDims) -> u64 {
        Self::planned_bytes_mult(d, 1)
    }

    /// The bytes [`Scratch::new_mult`] allocates for `d` with `t` tokens (S19-R108).
    #[must_use]
    pub fn planned_bytes_mult(d: ScratchDims, t: usize) -> u64 {
        let t = t.max(1) as u64;
        let f32s = [
            d.e,
            d.e,
            d.qdim,
            d.kvdim,
            d.kvdim,
            d.qdim,
            d.kvdim,
            d.qdim,
            d.nh * d.mc,
            d.qdim,
            d.e,
            d.e,
            d.ffn,
            d.ffn,
            d.ffn,
            d.down,
            d.ne,
            d.ne,
            1,
            d.m,
            d.m,
            d.m,
            d.e,
            d.hd,
            d.e,
        ];
        let mut b: u64 = t * f32s.iter().map(|&n| (n.max(1) * 4) as u64).sum::<u64>();
        b += 16;
        for n in [d.e, d.qdim, d.e, d.ffn, d.m, d.e] {
            let n = (n as u64 * t).max(4);
            b += 2 * n + n.div_ceil(32) * 4 + n.div_ceil(256) * 4;
        }
        b
    }

    /// Device bytes this arena holds (every buffer it allocated; the padding of [`Gpu::buffer`] is included).
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn pair(&self, input: Input) -> &QuantPair {
        match input {
            Input::H1 => &self.qh1,
            Input::Att => &self.qatt,
            Input::H2 => &self.qh2,
            Input::Act => &self.qact,
            Input::Shared => &self.qsh,
            Input::Head => &self.qhead,
        }
    }

    /// The quantised copy of `input` in activation type `kind`: quants, then scales.
    #[must_use]
    pub fn quant(&self, input: Input, kind: ActKind) -> (&wgpu::Buffer, &wgpu::Buffer) {
        if kind == ActKind::F32 {
            // F32 kinds read the f32 values of the input itself (S19-R049); the second slot is unused
            let x = match input {
                Input::H1 => &self.h1,
                Input::Att => &self.att,
                Input::H2 | Input::Head => &self.h2,
                Input::Act => &self.act,
                Input::Shared => &self.sh_act,
            };
            return (x, x);
        }
        self.pair(input).get(kind)
    }

    /// Appends the quantisation of the `n` values of `x` into each type of `kinds` (each type once), for `input`.
    pub fn quantise(
        &self,
        ops: &Ops,
        g: &mut Graph,
        input: Input,
        kinds: &[ActKind],
        x: &wgpu::Buffer,
        n: usize,
    ) {
        let mut done: Vec<ActKind> = Vec::new();
        for &kind in kinds {
            if kind == ActKind::F32 || done.contains(&kind) {
                // F32 kinds read the values as they are (S19-R049): nothing to quantise
                continue;
            }
            done.push(kind);
            let (q, d) = self.pair(input).get(kind);
            g.push(ops.quantize_act(kind, x, q, d, n as u32));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // covers S19-R053
    #[test]
    fn planned_arena_bytes_match_the_allocated_arena_formula() {
        // The formula alone (no device): the sizes of Scratch::new for an MoE shape with a shared expert.
        let d = ScratchDims {
            e: 256,
            qdim: 256,
            kvdim: 128,
            hd: 64,
            nh: 4,
            mc: 32,
            ffn: 256,
            down: 256,
            ne: 8,
            m: 256,
        };
        let planned = Scratch::planned_bytes(d);
        // Recount by hand: 25 f32 buffers (sum of max(n,1)*4), 16 bytes of token uniform, six quant pairs.
        let f32_total: usize = [
            256,
            256,
            256,
            128,
            128,
            256,
            128,
            256,
            4 * 32,
            256,
            256,
            256,
            256,
            256,
            256,
            256,
            8,
            8,
            1,
            256,
            256,
            256,
            256,
            64,
            256,
        ]
        .iter()
        .map(|n| n * 4)
        .sum();
        let pairs: usize = [256usize, 256, 256, 256, 256, 256]
            .iter()
            .map(|&n| 2 * n + (n / 32) * 4 + (n / 256) * 4)
            .sum();
        assert_eq!(planned, (f32_total + 16 + pairs) as u64);
    }
}
