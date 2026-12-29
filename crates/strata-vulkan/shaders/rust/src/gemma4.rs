//! Kernels new to `gemma4` (queue item 12): ggml's `GELU(gate) * up` with the CPU engine's binary16 round trips
//! (`ggml_table_gelu_f16`), and a constant in-place scale for `layer_output_scale`.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use crate::NPc;
use crate::round_act::f16_round;

/// `gelu_mul`: `out[i] = gelu(gate[i]) * up[i]`, 64 threads. The input and output are binary16-rounded inside the
/// `-10..10` window as the CPU engine's `gemma4::gelu` does.
#[spirv(compute(threads(64)))]
pub fn gelu_mul(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &NPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
) {
    let i = id.x;
    if i >= pc.n {
        return;
    }
    let g = gate[i as usize];
    let gl = if g <= -10.0 {
        0.0f32
    } else if g >= 10.0 {
        g
    } else {
        let x = f16_round(g);
        let y = 0.5f32 * x * (1.0f32 + (0.797_884_6f32 * x * (1.0f32 + 0.044_715f32 * x * x)).tanh());
        f16_round(y)
    };
    out[i as usize] = gl * up[i as usize];
}

/// `scale` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScalePc {
    /// Number of values.
    pub n: u32,
    /// Scale factor bits.
    pub scale: u32,
}

/// In-place `x[i] *= scale`, 64 threads.
#[spirv(compute(threads(64)))]
pub fn scale(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &ScalePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],
) {
    let i = id.x;
    if i < pc.n {
        x[i as usize] = x[i as usize] * f32::from_bits(pc.scale);
    }
}
