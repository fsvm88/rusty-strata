//! Row-wise bias add for the `qwen2moe` attention projections (`x[r][i] += b[i]`). A rust-gpu kernel because the
//! operation is simple and the project keeps new kernels in rust-gpu where supported (ADR 0061).
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::spirv;

/// `add_bias_rows` parameters: row width and row count.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BiasPc {
    /// Values per row.
    pub n: u32,
    /// Number of rows.
    pub rows: u32,
}

/// `x[r * n + i] += b[i]` over `rows * n` values, 256 threads.
#[spirv(compute(threads(256)))]
pub fn add_bias_rows(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &BiasPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f32],
) {
    let gi = id.x;
    if gi < pc.n * pc.rows {
        let c = gi % pc.n;
        x[gi as usize] = x[gi as usize] + b[c as usize];
    }
}

/// `add_bias_rows_at` parameters: row width, row count and the bias start offset in floats (per-expert biases).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BiasAtPc {
    /// Values per row.
    pub n: u32,
    /// Number of rows.
    pub rows: u32,
    /// Offset of the bias vector in `b`, in floats.
    pub offset: u32,
    /// Padding.
    pub _p: u32,
}

/// `x[r * n + i] += b[offset + i]`, for a bias vector taken from a packed expert-major bias buffer.
#[spirv(compute(threads(256)))]
pub fn add_bias_rows_at(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &BiasAtPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f32],
) {
    let gi = id.x;
    if gi < pc.n * pc.rows {
        let c = gi % pc.n;
        x[gi as usize] = x[gi as usize] + b[(pc.offset + c) as usize];
    }
}
