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
