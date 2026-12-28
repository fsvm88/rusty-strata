//! Row gather/scatter for the Qwen4 chunked MoE: gathers selected token rows into an expert's contiguous rows and
//! scatters an expert's results into the token-major output rows (one dispatch instead of one copy per use).
#![allow(
    clippy::missing_docs,
    reason = "kernel crate, documented in the module header"
)]

use spirv_std::glam::UVec3;
use spirv_std::spirv;

/// `gather_scatter` parameters: row width, row count, 1 to scatter (`dst[idx[r]][c] = src[r][c]`), 0 to gather
/// (`dst[r][c] = src[idx[r]][c]`).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RowsPc {
    /// Row width in f32 values.
    pub width: u32,
    /// Number of rows.
    pub n_rows: u32,
    /// Non-zero for scatter.
    pub scatter: u32,
    /// Padding.
    pub _p: u32,
}

#[spirv(compute(threads(256)))]
pub fn gather_scatter(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &RowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] dst: &mut [f32],
) {
    let gid = id.x;
    if gid >= pc.width * pc.n_rows {
        return;
    }
    let r = gid / pc.width;
    let c = gid % pc.width;
    if pc.scatter != 0 {
        let dr = idx[r as usize];
        dst[(dr * pc.width + c) as usize] = src[gid as usize];
    } else {
        let sr = idx[r as usize];
        dst[gid as usize] = src[(sr * pc.width + c) as usize];
    }
}
