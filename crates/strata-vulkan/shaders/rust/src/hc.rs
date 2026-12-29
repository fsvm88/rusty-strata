//! Hyper-connection kernels of `qwen4exp` (ports of `strata-gpu/shaders/hc.wgsl`, spec S19-R091): per-stream RMS
//! norm, bottleneck silu, gated stream sum and the stream combine. Push constants replace the wgpu uniform buffers.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `hc_norm` / `hc_gate` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Params {
    /// Total values (`H * E`) for the gate / silu entries; unused by `hc_norm`.
    pub n: u32,
    /// Width per stream (`E`).
    pub e: u32,
    /// RMS epsilon.
    pub eps: f32,
    /// Scale (`1 / H` for the gate and silu entries).
    pub scale: f32,
}

/// `hc_combine` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CombinePc {
    /// Total values (`H * E`).
    pub n: u32,
    /// Width per stream (`E`).
    pub e: u32,
    /// Scale (`1 / H`).
    pub scale: f32,
    /// Non-zero when the block has an inject projection.
    pub has_inject: u32,
}

/// `hc_norm_rows` / `hc_gate_rows` parameters: the single-token fields followed by the row count.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RowsPc {
    /// Values per token (`H * E`).
    pub n: u32,
    /// Width per stream (`E`).
    pub e: u32,
    /// RMS epsilon (`hc_norm_rows`).
    pub eps: f32,
    /// Scale (`1 / H` for `hc_gate_rows`; ignored by `hc_norm_rows`).
    pub scale: f32,
    /// Tokens in the chunk (`T`).
    pub rows: u32,
}

/// `hc_combine_rows` parameters: the single-token fields followed by the row count.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CombineRowsPc {
    /// Values per token (`H * E`).
    pub n: u32,
    /// Width per stream (`E`).
    pub e: u32,
    /// Scale (`1 / H`).
    pub scale: f32,
    /// Non-zero when the block has an inject projection.
    pub has_inject: u32,
    /// Tokens in the chunk (`T`).
    pub rows: u32,
}

/// `y[c][i] = (x[c][i] * s_c) * g[c][i]`, `s_c = 1 / sqrt(mean_i(x[c][i]^2) + eps)`, one workgroup per stream.
#[spirv(compute(threads(256)))]
pub fn hc_norm(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let base = wg.x * pc.e;
    let t = lid.x;
    let mut s = 0.0f32;
    let mut i = t;
    while i < pc.e {
        let v = x[(base + i) as usize];
        s += v * v;
        i += 256;
    }
    red[t as usize] = s;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            red[t as usize] += red[(t + k) as usize];
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let scale = 1.0f32 / (red[0] / pc.e as f32 + pc.eps).sqrt();
    let mut i = t;
    while i < pc.e {
        y[(base + i) as usize] = (x[(base + i) as usize] * scale) * g[(base + i) as usize];
        i += 256;
    }
}

/// Row-batched `hc_norm`: `x` is the residual `[T][H][E]`, the shared `gains` is `[H][E]` and `y` is `[T][H][E]`.
/// Grid: one workgroup of 256 per (stream, token), `groups = [H, T, 1]` (`wg.x` stream, `wg.y` token).
/// Push: `RowsPc` (`n = H * E`, `e = E`, `eps`, `scale` ignored, `rows = T`); bindings 0..2 as `hc_norm`.
#[spirv(compute(threads(256)))]
pub fn hc_norm_rows(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &RowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let c = wg.x;
    let row = wg.y;
    let h = pc.n / pc.e;
    if row >= pc.rows || c >= h {
        return;
    }
    let base = row * pc.n + c * pc.e;
    let gbase = c * pc.e;
    let t = lid.x;
    let mut s = 0.0f32;
    let mut i = t;
    while i < pc.e {
        let v = x[(base + i) as usize];
        s += v * v;
        i += 256;
    }
    red[t as usize] = s;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            red[t as usize] += red[(t + k) as usize];
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let scale = 1.0f32 / (red[0] / pc.e as f32 + pc.eps).sqrt();
    let mut i = t;
    while i < pc.e {
        y[(base + i) as usize] = (x[(base + i) as usize] * scale) * g[(gbase + i) as usize];
        i += 256;
    }
}

/// In place: `y[i] = silu(y[i] * scale)` over `n` values.
#[spirv(compute(threads(64)))]
pub fn hc_silu(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] y: &mut [f32],
) {
    let i = id.x;
    if i < pc.n {
        let v = y[i as usize] * pc.scale;
        y[i as usize] = v / (1.0 + (-v).exp());
    }
}

/// `mixed[i] = (sum_c xn[c][i] * sigmoid(gate[c][i])) * scale`, summed from stream 0 upwards.
#[spirv(compute(threads(64)))]
pub fn hc_gate(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let i = id.x;
    if i < pc.e {
        let mut acc = x[i as usize] * (1.0 / (1.0 + (-g[i as usize]).exp()));
        let h = pc.n / pc.e;
        let mut c = 1u32;
        while c < h {
            let k = (c * pc.e + i) as usize;
            acc += x[k] * (1.0 / (1.0 + (-g[k]).exp()));
            c += 1;
        }
        y[i as usize] = acc * pc.scale;
    }
}

/// Row-batched `hc_gate`: `x` is `xn [T][H][E]`, `g` is `gate [T][H][E]` (the same layout) and `y` is `mixed [T][E]`.
/// Grid: one thread per output value, `groups = [(T * E).div_ceil(64), 1, 1]`.
/// Push: `RowsPc` (`n = H * E`, `e = E`, `eps` ignored, `scale = 1 / H`, `rows = T`); bindings 0..2 as `hc_gate`.
#[spirv(compute(threads(64)))]
pub fn hc_gate_rows(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &RowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let k = id.x;
    if k >= pc.rows * pc.e {
        return;
    }
    let row = k / pc.e;
    let i = k - row * pc.e;
    let h = pc.n / pc.e;
    let xbase = row * pc.n;
    let mut acc = x[(xbase + i) as usize] * (1.0 / (1.0 + (-g[(xbase + i) as usize]).exp()));
    let mut c = 1u32;
    while c < h {
        let idx = xbase + c * pc.e + i;
        acc += x[idx as usize] * (1.0 / (1.0 + (-g[idx as usize]).exp()));
        c += 1;
    }
    y[k as usize] = acc * pc.scale;
}

/// `res[k] += block[i] * w_c`, `w_c = 2 * sigmoid(inject[c] * scale)` with an inject, else 1, in place.
#[spirv(compute(threads(64)))]
pub fn hc_combine(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &CombinePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] res: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_out: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] inject: &[f32],
) {
    let k = id.x;
    if k < pc.n {
        let c = k / pc.e;
        let i = k - c * pc.e;
        let mut w = 1.0f32;
        if pc.has_inject != 0 {
            let z = inject[c as usize] * pc.scale;
            w = (1.0 / (1.0 + (-z).exp())) * 2.0;
        }
        res[k as usize] += block_out[i as usize] * w;
    }
}

/// Row-batched `hc_combine`: in place, `res` is `[T][H][E]`, `block_out` is `[T][E]` and `inject` is `[T][H]`.
/// Grid: one thread per residual value, `groups = [(T * H * E).div_ceil(64), 1, 1]`.
/// Push: `CombineRowsPc` (`n = H * E`, `e = E`, `scale = 1 / H`, `has_inject`, `rows = T`); bindings 0..2 as
/// `hc_combine`.
#[spirv(compute(threads(64)))]
pub fn hc_combine_rows(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &CombineRowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] res: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_out: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] inject: &[f32],
) {
    let k = id.x;
    if k >= pc.rows * pc.n {
        return;
    }
    let row = k / pc.n;
    let rem = k - row * pc.n;
    let c = rem / pc.e;
    let i = rem - c * pc.e;
    let h = pc.n / pc.e;
    let mut w = 1.0f32;
    if pc.has_inject != 0 {
        let z = inject[(row * h + c) as usize] * pc.scale;
        w = (1.0 / (1.0 + (-z).exp())) * 2.0;
    }
    res[k as usize] += block_out[(row * pc.e + i) as usize] * w;
}

/// Fused [`hc_gate`] plus Q8_0 quantisation of its output (`y`, and the same blocks as `q8k::quant_q8_0` into
/// `qa`/`da`), one 64-thread workgroup per two 32-value blocks (`wg.x * 64 + lid.x` is the column): each warp owns one
/// block, reduces its absolute maximum with butterfly shuffles, and writes the packed words from the four lanes of
/// each word. When the `eps` push word is non-zero the first `H` lanes of workgroup 0 also turn the raw `inject`
/// projections into the HC combine weights (`2 * sigmoid(inject * scale)`, the same `exp` as `hc_combine`).
/// Bindings: x, g, y, qa, da, inject; push: [`Params`] (`n = H * E`, `e = E`, `eps` = transform flag, `scale = 1 / H`).
#[spirv(compute(threads(64)))]
pub fn hc_gate_q8(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] qa: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] da: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] inject: &mut [f32],
) {
    if pc.eps != 0.0 && wg.x == 0 {
        let hc = pc.n / pc.e;
        if lid.x < hc {
            let z = inject[lid.x as usize] * pc.scale;
            inject[lid.x as usize] = (1.0 / (1.0 + (-z).exp())) * 2.0;
        }
    }
    let lane = lid.x & 31;
    let warp = lid.x >> 5;
    let block = wg.x * 2 + warp;
    let nblocks = pc.e >> 5;
    let mut v = 0.0f32;
    let idx = wg.x * 64 + lid.x;
    if idx < pc.e {
        let h = pc.n / pc.e;
        let mut acc = x[idx as usize] * (1.0 / (1.0 + (-g[idx as usize]).exp()));
        let mut c = 1u32;
        while c < h {
            let k = (c * pc.e + idx) as usize;
            acc += x[k] * (1.0 / (1.0 + (-g[k]).exp()));
            c += 1;
        }
        v = acc * pc.scale;
        y[idx as usize] = v;
    }
    let mut amax = v.abs();
    let mut sh = 16u32;
    while sh > 0 {
        let other = spirv_std::arch::subgroup_shuffle_xor(amax, sh);
        amax = amax.max(other);
        sh >>= 1;
    }
    let scale = amax / 127.0f32;
    let d = crate::round_act::f16_round(scale);
    let inv = if scale != 0.0 { 1.0f32 / scale } else { 0.0 };
    let q = if inv != 0.0 {
        crate::q8k::round_even(v * inv).clamp(-127.0, 127.0) as i32
    } else {
        0
    };
    let base = lane & !3;
    let q0 = q as u32;
    let q1 = spirv_std::arch::subgroup_shuffle(q0, base + 1);
    let q2 = spirv_std::arch::subgroup_shuffle(q0, base + 2);
    let q3 = spirv_std::arch::subgroup_shuffle(q0, base + 3);
    if block < nblocks {
        if lane & 3 == 0 {
            let word = (q0 & 0xFF)
                | ((q1 & 0xFF) << 8)
                | ((q2 & 0xFF) << 16)
                | ((q3 & 0xFF) << 24);
            qa[(block * 8 + lane / 4) as usize] = word;
        }
        if lane == 0 {
            da[block as usize] = d;
        }
    }
}
