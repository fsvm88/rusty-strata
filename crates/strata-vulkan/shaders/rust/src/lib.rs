//! Rust kernels for the native Vulkan engine (ADR 0061), compiled to SPIR-V by rust-gpu 0.11 through
//! `strata-vulkan`'s build script. Each entry point is its own SPIR-V module (`builder.multimodule`), named after
//! the Rust function, and the host creates it with `Vulkan::pipeline_named`.
//!
//! Layout matches the GLSL kernels: descriptor set 0 with one storage buffer per binding in parameter order,
//! push constants at offset 0 (`#[repr(C)]`), workgroup local sizes as given. The first entries are ports of the
//! small GLSL kernels (`rmsnorm`, `add`, `silu_mul`, `sigmoid_gate`, `argmax_f32`) to validate the pipeline and
//! keep their arithmetic identical.
#![cfg_attr(target_arch = "spirv", no_std)]
#![cfg_attr(target_arch = "spirv", feature(f16))]
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

pub mod attention;
pub mod bailing;
pub mod attention_cells;
pub mod ds2;
pub mod bias;
pub mod attention_f16;
pub mod attention_quant;
pub mod gemma4;
mod ggml;
pub mod gptoss;
pub mod hc;
pub mod lfm2;
pub mod moe;
pub mod nemotron;
pub mod ple;
pub mod q8k;
pub mod rope;
pub mod rows;
pub mod qsa;
pub mod qsa_select;
pub mod round_act;
pub mod route;
pub mod topk;

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `rmsnorm`: push constants `n`, `rows`, `eps`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RmsPc {
    /// Row length.
    pub n: u32,
    /// Number of rows.
    pub rows: u32,
    /// Epsilon.
    pub eps: f32,
}

/// `y[r][i] = (x[r][i] * s_r) * g[i]`, `s_r = 1 / sqrt(mean(x[r]^2) + eps)`. One workgroup per row, 256 threads.
#[spirv(compute(threads(256)))]
pub fn rmsnorm(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &RmsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let base = wg.x * pc.n;
    let t = lid.x;
    let mut s = 0.0f32;
    let mut i = t;
    while i < pc.n {
        let v = x[(base + i) as usize];
        s += v * v;
        i += 256;
    }
    red[t as usize] = s;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            let a = red[t as usize];
            let b = red[(t + k) as usize];
            red[t as usize] = a + b;
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let scale = 1.0f32 / (red[0] / pc.n as f32 + pc.eps).sqrt();
    let mut i = t;
    while i < pc.n {
        y[(base + i) as usize] = (x[(base + i) as usize] * scale) * g[i as usize];
        i += 256;
    }
}

/// `add`: push constant `n`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NPc {
    /// Number of values.
    pub n: u32,
}

/// `o = a + b` over `n` values, 64 threads.
#[spirv(compute(threads(64)))]
pub fn add(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &NPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] o: &mut [f32],
) {
    let i = id.x;
    if i < pc.n {
        o[i as usize] = a[i as usize] + b[i as usize];
    }
}

/// `o = silu(a) * b`, 64 threads.
#[spirv(compute(threads(64)))]
pub fn silu_mul(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &NPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] o: &mut [f32],
) {
    let i = id.x;
    if i < pc.n {
        let x = a[i as usize];
        o[i as usize] = (x / (1.0 + (-x).exp())) * b[i as usize];
    }
}

/// `o[i] *= sigmoid(g[i])`, 64 threads.
#[spirv(compute(threads(64)))]
pub fn sigmoid_gate(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &NPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] g: &[f32],
) {
    let i = id.x;
    if i < pc.n {
        o[i as usize] = o[i as usize] * (1.0 / (1.0 + (-g[i as usize]).exp()));
    }
}

/// `argmax_f32`: push constant `n`; writes the lowest index of the largest value, one workgroup of 1024.
#[spirv(compute(threads(1024)))]
pub fn argmax_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &NPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &mut [u32],
    #[spirv(workgroup)] sv: &mut [f32; 1024],
    #[spirv(workgroup)] si: &mut [u32; 1024],
) {
    let tid = lid.x;
    let mut best = -3.4e38f32;
    let mut bi = 0u32;
    let mut i = tid;
    while i < pc.n {
        let v = x[i as usize];
        if v > best {
            best = v;
            bi = i;
        }
        i += 1024;
    }
    sv[tid as usize] = best;
    si[tid as usize] = bi;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut s = 512u32;
    while s > 0 {
        if tid < s {
            let ov = sv[(tid + s) as usize];
            let oi = si[(tid + s) as usize];
            if ov > sv[tid as usize] || (ov == sv[tid as usize] && oi < si[tid as usize]) {
                sv[tid as usize] = ov;
                si[tid as usize] = oi;
            }
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        s >>= 1;
    }
    if tid == 0 {
        idx[0] = si[0];
    }
}
