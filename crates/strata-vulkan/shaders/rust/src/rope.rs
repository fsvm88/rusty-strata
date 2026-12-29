//! NORM-pairing RoPE over T tokens (`mixtral`): adjacent elements `(2i, 2i + 1)` rotate with the host table
//! `cs[t][2i], cs[t][2i+1]`, and elements beyond `n_rot` pass through. Same push-constant layout and binding order as
//! the GLSL `rope_neox` kernel, and the same `mul_add` form as the CPU engine's [`rope_text_interleaved_scaling`].
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `rope_norm` parameters (matches the GLSL `rope_neox` push-constant layout).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RopePc {
    /// Heads per token (`rows` in the GLSL kernel).
    pub rows: u32,
    /// Head width.
    pub hd: u32,
    /// Rotated values per head (even, `<= hd`).
    pub n_rot: u32,
    /// Destination row stride in floats.
    pub stride: u32,
    /// First destination row (`pos0`).
    pub pos0: u32,
    /// Tokens in the chunk.
    pub t: u32,
}

/// Rotates `src[t][head][j]` into `dst[(pos0 + t) * stride + head * hd + j]`.
#[spirv(compute(threads(64)))]
pub fn rope_norm(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &RopePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] cs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] dst: &mut [f32],
) {
    let per = pc.rows * pc.hd;
    let gi = id.x;
    if gi >= per * pc.t {
        return;
    }
    let t = gi / per;
    let idx = gi % per;
    let at = t * per + (idx / pc.hd) * pc.hd;
    let j = idx % pc.hd;
    let mut v = src[(at + j) as usize];
    if j < pc.n_rot {
        let pair = j / 2;
        let cb = t * pc.n_rot;
        let c = cs[(cb + 2 * pair) as usize];
        let s = cs[(cb + 2 * pair + 1) as usize];
        if j % 2 == 0 {
            let x0 = src[(at + j) as usize];
            let x1 = src[(at + j + 1) as usize];
            v = x0.mul_add(c, -(x1 * s));
        } else {
            let x0 = src[(at + j - 1) as usize];
            let x1 = src[(at + j) as usize];
            v = x0.mul_add(s, x1 * c);
        }
    }
    dst[((pc.pos0 + t) * pc.stride + idx) as usize] = v;
}
