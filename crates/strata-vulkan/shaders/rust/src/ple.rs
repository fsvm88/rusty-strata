//! Per-layer-embedding kernels of `qwen4exp` (ports of `strata-gpu/shaders/ple.wgsl`, spec S19-R097): the gated value
//! and the dilated causal convolution with SiLU. The per-stream norms are `hc_norm`.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `ple_gate` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GatePc {
    /// Streams (`H`).
    pub h: u32,
    /// Width per stream (`E`).
    pub e: u32,
    /// `1 / sqrt(E)`.
    pub scale: f32,
    /// Padding.
    pub _pad: u32,
}

/// `ple_conv` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ConvPc {
    /// Channels (`H * E`).
    pub dh: u32,
    /// Kernel width.
    pub kern: u32,
    /// Dilation in tokens.
    pub dil: u32,
    /// Padding.
    pub _pad: u32,
}

/// `ple_gate_rows` parameters (the single-token layout with the padding slot holding the row count).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GateRowsPc {
    /// Streams (`H`).
    pub h: u32,
    /// Width per stream (`E`).
    pub e: u32,
    /// `1 / sqrt(E)`.
    pub scale: f32,
    /// Tokens in the chunk (`T`).
    pub rows: u32,
}

/// `ple_conv_rows` parameters (the single-token layout with the padding slot holding the row count).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ConvRowsPc {
    /// Channels (`H * E`).
    pub dh: u32,
    /// Kernel width.
    pub kern: u32,
    /// Dilation in tokens.
    pub dil: u32,
    /// Tokens in the chunk (`T`).
    pub rows: u32,
}

/// One workgroup of 8 per stream: `s = dot(key_n[c], query_n[c]) * scale` in the eight-lane order, gate
/// `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, `gated[c][i] = value[i] * gate`.
#[spirv(compute(threads(8)))]
pub fn ple_gate(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &GatePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] key_n: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] query_n: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] value: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gated: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] gates: &mut [f32],
    #[spirv(workgroup)] lanes: &mut [f32; 8],
    #[spirv(workgroup)] gate_w: &mut [f32; 1],
) {
    let c = wg.x;
    let t = lid.x;
    let base = c * pc.e;
    let mut acc = 0.0f32;
    let mut i = t;
    while i < pc.e {
        acc += key_n[(base + i) as usize] * query_n[(base + i) as usize];
        i += 8;
    }
    lanes[t as usize] = acc;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    if t == 0 {
        let s = (((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7])))
            * pc.scale;
        let mag = s.abs().max(1e-6).sqrt();
        let mut sg = 0.0f32;
        if s > 0.0 {
            sg = 1.0;
        } else if s < 0.0 {
            sg = -1.0;
        }
        let gate = 1.0 / (1.0 + (-(sg * mag)).exp());
        gate_w[0] = gate;
        gates[c as usize] = gate;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let gate = gate_w[0];
    let mut i = t;
    while i < pc.e {
        gated[(base + i) as usize] = value[i as usize] * gate;
        i += 8;
    }
}

/// Row-batched `ple_gate`: `key_n` and `query_n` are `[T][H][E]`, `value` is `[T][E]`, `gated` is `[T][H][E]` and
/// `gates` is `[T][H]`. Grid: one workgroup of 8 per (stream, token), `groups = [H, T, 1]` (`wg.x` stream, `wg.y`
/// token). Push: `GateRowsPc` (`h`, `e`, `scale`, `rows = T`); bindings 0..4 as `ple_gate`.
#[spirv(compute(threads(8)))]
pub fn ple_gate_rows(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &GateRowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] key_n: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] query_n: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] value: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gated: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] gates: &mut [f32],
    #[spirv(workgroup)] lanes: &mut [f32; 8],
    #[spirv(workgroup)] gate_w: &mut [f32; 1],
) {
    let c = wg.x;
    let row = wg.y;
    if row >= pc.rows || c >= pc.h {
        return;
    }
    let t = lid.x;
    let base = row * pc.h * pc.e + c * pc.e;
    let vbase = row * pc.e;
    let mut acc = 0.0f32;
    let mut i = t;
    while i < pc.e {
        acc += key_n[(base + i) as usize] * query_n[(base + i) as usize];
        i += 8;
    }
    lanes[t as usize] = acc;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    if t == 0 {
        let s = (((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7])))
            * pc.scale;
        let mag = s.abs().max(1e-6).sqrt();
        let mut sg = 0.0f32;
        if s > 0.0 {
            sg = 1.0;
        } else if s < 0.0 {
            sg = -1.0;
        }
        let gate = 1.0 / (1.0 + (-(sg * mag)).exp());
        gate_w[0] = gate;
        gates[(row * pc.h + c) as usize] = gate;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let gate = gate_w[0];
    let mut i = t;
    while i < pc.e {
        gated[(base + i) as usize] = value[(vbase + i) as usize] * gate;
        i += 8;
    }
}

/// Dilated causal depthwise convolution with SiLU over the carried history, then `res[ch] += gated[ch] + conv[ch]`
/// and the per-channel history shift.
#[spirv(compute(threads(64)))]
pub fn ple_conv(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &ConvPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hist: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] xn: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cw: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gsrc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] res: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] conv_out: &mut [f32],
) {
    let ch = id.x;
    if ch >= pc.dh {
        return;
    }
    let dh = pc.dh;
    let hist_cols = (pc.kern - 1) * pc.dil;
    let mut acc = 0.0f32;
    let mut k = 0u32;
    while k < pc.kern {
        let back = (pc.kern - 1 - k) * pc.dil;
        let xv = if back != 0 {
            hist[((hist_cols - back) * dh + ch) as usize]
        } else {
            xn[ch as usize]
        };
        acc += cw[(ch * pc.kern + k) as usize] * xv;
        k += 1;
    }
    let v = acc / (1.0 + (-acc).exp());
    conv_out[ch as usize] = v;
    res[ch as usize] += gsrc[ch as usize] + v;
    let mut j = 0u32;
    while j + 1 < hist_cols {
        hist[(j * dh + ch) as usize] = hist[((j + 1) * dh + ch) as usize];
        j += 1;
    }
    if hist_cols > 0 {
        hist[((hist_cols - 1) * dh + ch) as usize] = xn[ch as usize];
    }
}

/// Row-batched `ple_conv`: runs `T` tokens through the carried history in order, one channel per thread. `hist` is
/// `[(kern - 1) * dil][H * E]` in/out and ends at the last token's state; `xn`, `gsrc`, `res` (in/out) and
/// `conv_out` are `[T][H * E]`; `cw` is `[H * E][kern]`. Grid: one thread per channel,
/// `groups = [dh.div_ceil(64), 1, 1]`. Push: `ConvRowsPc` (`dh`, `kern`, `dil`, `rows = T`); bindings 0..5 as
/// `ple_conv`.
#[spirv(compute(threads(64)))]
pub fn ple_conv_rows(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &ConvRowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hist: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] xn: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cw: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gsrc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] res: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] conv_out: &mut [f32],
) {
    let ch = id.x;
    if ch >= pc.dh {
        return;
    }
    let dh = pc.dh;
    let hist_cols = (pc.kern - 1) * pc.dil;
    let mut row = 0u32;
    while row < pc.rows {
        let base = (row * dh + ch) as usize;
        let mut acc = 0.0f32;
        let mut k = 0u32;
        while k < pc.kern {
            let back = (pc.kern - 1 - k) * pc.dil;
            let xv = if back != 0 {
                hist[((hist_cols - back) * dh + ch) as usize]
            } else {
                xn[base]
            };
            acc += cw[(ch * pc.kern + k) as usize] * xv;
            k += 1;
        }
        let v = acc / (1.0 + (-acc).exp());
        conv_out[base] = v;
        res[base] += gsrc[base] + v;
        let mut j = 0u32;
        while j + 1 < hist_cols {
            hist[(j * dh + ch) as usize] = hist[((j + 1) * dh + ch) as usize];
            j += 1;
        }
        if hist_cols > 0 {
            hist[((hist_cols - 1) * dh + ch) as usize] = xn[base];
        }
        row += 1;
    }
}
