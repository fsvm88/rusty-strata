//! MoE combine kernels of `qwen4exp` (ports of `strata-gpu/shaders/moe_combine.wgsl` and `moe_combine_t.wgsl`,
//! spec S19-R092/R107/R108/R017/R040): weighted slot sum in slot order, optional sigmoid-gated shared term and
//! optional residual. Push constants replace the wgpu uniform buffer.
#![allow(
    clippy::missing_docs,
    reason = "kernel crate, documented in the module header"
)]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `moe_combine` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MoePc {
    /// Width (`n`).
    pub n: u32,
    /// Number of slots (`k`).
    pub k: u32,
    /// Non-zero when the block has a shared expert term.
    pub has_sh: u32,
    /// Non-zero when the block adds a residual (`x1`).
    pub residual: u32,
}

/// `moe_combine_t` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MoeTPc {
    /// Width (`n`).
    pub n: u32,
    /// Number of slots (`k`).
    pub k: u32,
    /// Non-zero when the block has a shared expert term.
    pub has_sh: u32,
    /// Non-zero when the block adds a residual (`x1`).
    pub residual: u32,
    /// Tokens in the chunk.
    pub t: u32,
    /// Padding (matches the WGSL uniform layout).
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

/// `out[i] = acc[i]` (+ `x1[i]` when `residual != 0`), `acc = sum_s wts[s] * down[s][i]` in slot order (the first
/// term without an add), then `+ sigmoid(sg[0]) * sh[i]` when `has_sh != 0`.
#[spirv(compute(threads(64)))]
pub fn moe_combine(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &MoePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] down: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] wts: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sh: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sg: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out: &mut [f32],
) {
    let i = id.x;
    if i >= pc.n {
        return;
    }
    let mut acc = 0.0f32;
    let mut s = 0u32;
    while s < pc.k {
        let v = down[(s * pc.n + i) as usize] * wts[s as usize];
        if s == 0 {
            acc = v;
        } else {
            acc += v;
        }
        s += 1;
    }
    if pc.has_sh != 0 {
        acc += sh[i as usize] * (1.0 / (1.0 + (-sg[0]).exp()));
    }
    if pc.residual != 0 {
        out[i as usize] = x1[i as usize] + acc;
    } else {
        out[i as usize] = acc;
    }
}

/// Chunk MoE combine: one workgroup per token in `wg.y`, `i = wg.x * 64 + lid.x`. The chunk's `x1`, `sh` and `out`
/// are `[t][n]`, the down outputs `[t][k][n]` and the weights `[t][k]`.
#[spirv(compute(threads(64)))]
pub fn moe_combine_t(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &MoeTPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] down: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] wts: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sh: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sg: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out: &mut [f32],
) {
    let ti = wg.y;
    if ti >= pc.t {
        return;
    }
    let i = wg.x * 64 + lid.x;
    if i >= pc.n {
        return;
    }
    let obase = ti * pc.n;
    let dbase = ti * pc.k * pc.n;
    let wbase = ti * pc.k;
    let mut acc = 0.0f32;
    let mut s = 0u32;
    while s < pc.k {
        let v = down[(dbase + s * pc.n + i) as usize] * wts[(wbase + s) as usize];
        if s == 0 {
            acc = v;
        } else {
            acc += v;
        }
        s += 1;
    }
    if pc.has_sh != 0 {
        acc += sh[(obase + i) as usize] * (1.0 / (1.0 + (-sg[ti as usize]).exp()));
    }
    if pc.residual != 0 {
        out[(obase + i) as usize] = x1[(obase + i) as usize] + acc;
    } else {
        out[(obase + i) as usize] = acc;
    }
}
