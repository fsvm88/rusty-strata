//! Activation rounding for F16 and BF16 matrices (port of `strata-gpu/shaders/round_act.wgsl`, spec S19-R048):
//! `y[i] = round(x[i])` to binary16 (mode 0, the CPU's `f32_to_f16` then `f16_to_f32`) or to brain-float (mode 1,
//! the CPU's `f32_to_bf16` then the shift back). Finite inputs only.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::spirv;

/// `round_act` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Params {
    /// Number of values.
    pub n: u32,
    /// 0 = F16 round trip, 1 = BF16 round.
    pub mode: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
}

/// 64 threads, one value each; binding 0 read, binding 1 write.
#[spirv(compute(threads(64)))]
pub fn round_act(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] y: &mut [f32],
) {
    let i = id.x;
    if i < pc.n {
        let v = x[i as usize];
        y[i as usize] = if pc.mode == 0 {
            f16_round(v)
        } else {
            // round to nearest even on the top 16 bits, wrapping as the CPU's u32 add does
            let u = v.to_bits();
            let r = (u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) & 0xFFFF_0000;
            f32::from_bits(r)
        };
    }
}

/// The CPU's `f32_to_f16` followed by `f16_to_f32` (round to nearest even, subnormals, overflow to infinity, the sign
/// of zero kept), matching `strata_gguf::f32_to_f16`; a Rust `as f16` cast is not used because rust-gpu 0.11's was a
/// no-op on this host.
pub(crate) fn f16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = bits & 0x8000_0000;
    let abs = bits & 0x7FFF_FFFF;
    let exp = ((abs >> 23) & 0xFF) as i32;
    let man = abs & 0x007F_FFFF;
    if exp == 0xFF {
        if man != 0 {
            return v; // NaN stays NaN
        }
        return f32::from_bits(sign | 0x7F80_0000);
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return f32::from_bits(sign | 0x7F80_0000);
    }
    if e <= 0 {
        if e < -10 {
            return f32::from_bits(sign);
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let up = rem > halfway || (rem == halfway && half & 1 == 1);
        let h = half + up as u32;
        let val = h as f32 * 5.960_464_5e-08; // 2^-24
        return f32::from_bits(sign | val.to_bits());
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    let up = rem > 0x1000 || (rem == 0x1000 && half & 1 == 1);
    let h = half + up as u32;
    if h >= 0x7C00 {
        return f32::from_bits(sign | 0x7F80_0000);
    }
    let out = (((h >> 10) + 127 - 15) << 23) | ((h & 0x3FF) << 13);
    f32::from_bits(sign | out)
}
