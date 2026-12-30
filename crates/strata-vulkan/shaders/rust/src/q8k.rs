//! Q8_K activation quantisation kernels (ports of `strata-gpu/shaders/q8k_common.wgsl`, `quant_q8_k.wgsl` and
//! `swiglu_quant_k.wgsl`, spec S19-R022/R028): one workgroup of 256 per 256-value block, 64 words per block
//! (`qa`, element `4w + k` in byte `k` of word `w`) and one f32 scale per block (`da`).
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use crate::round_act::f16_round;

/// `q8k` parameters: number of 256-value blocks.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Params {
    /// Number of complete 256-value blocks.
    pub nblocks: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

/// `round` ties to even, as WGSL `round` and the CPU's `nearest_int`.
pub(crate) fn round_even(x: f32) -> f32 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        f + 1.0
    } else if d < 0.5 {
        f
    } else if (f as i32) & 1 == 0 {
        f
    } else {
        f + 1.0
    }
}

/// Correctly rounded `a / b` as the CPU's f32 division. A shader division can be a few ULP off; take the neighbour of
/// the device quotient whose exact remainder `|a - b q|` (a product of two floats is exact as a double) is smallest,
/// ties to even.
fn div_rn(a: f32, b: f32) -> f32 {
    let approx = a / b;
    if a == 0.0 || !a.is_finite() || !b.is_finite() || b == 0.0 {
        return approx;
    }
    let bits = approx.to_bits();
    let sign = bits & 0x8000_0000;
    let mag = bits & 0x7fff_ffff;
    if mag < 8 || (mag & 0x7f80_0000) == 0x7f80_0000 {
        return approx;
    }
    let mut best = approx;
    let mut best_bits = bits;
    let mut rem = f64::INFINITY;
    let mut step = -3i32;
    while step <= 3 {
        let cb = bits.wrapping_add(step as u32);
        if (cb & 0x8000_0000) == sign && (cb & 0x7f80_0000) != 0x7f80_0000 {
            let cand = f32::from_bits(cb);
            let r = (f64::from(a) - f64::from(b) * f64::from(cand)).abs();
            if r < rem || (r == rem && (cb & 1) == 0 && (best_bits & 1) != 0) {
                best = cand;
                best_bits = cb;
                rem = r;
            }
        }
        step += 1;
    }
    best
}

/// Fused multiply-add rounded to f32 as the CPU's `mul_add`/`fmaf`: the exact product and sum in f64 (the device's
/// f32 `Fma` is not fused and a double result fed straight back to a double op is left unrounded by the driver, so the
/// f32 cast goes through a bitcast that the driver cannot see through; flipping a NaN payload bit keeps it opaque).
fn fma_rn(a: f32, b: f32, c: f32) -> f32 {
    let r = (f64::from(a) * f64::from(b) + f64::from(c)) as f32;
    let mut bits = r.to_bits();
    if r != r {
        bits ^= 1;
    }
    f32::from_bits(bits)
}

/// The CPU's `ggml_v_expf` polynomial with fused fma terms and the special-case bit paths, bit for bit
/// (`strata_reference::ops::expf_ggml`).
fn exp_ggml_cpu(x: f32) -> f32 {
    const R: f32 = 12_582_912.0;
    const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b);
    const T1_C: f32 = f32::from_bits(0x3d2b_9f17);
    let z = fma_rn(x, LOG2E, R);
    let n = z - R;
    let inner = fma_rn(-n, 0.693_145_75, x);
    let b = fma_rn(-n, 1.428_606_8e-6, inner);
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(0x3f80_0000));
    let c = n.abs() > 126.0;
    let u = b * b;
    let t1 = fma_rn(0.008_247_39, b, T1_C);
    let t2 = fma_rn(0.166_683_96, b, 0.499_991_27);
    let j = fma_rn(fma_rn(t1, u, t2), u, 0.999_999_4 * b);
    if !c {
        return fma_rn(j, k, k);
    }
    let g = if n <= 0.0 { 0x8200_0000u32 } else { 0 };
    let s1 = f32::from_bits(g.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(g));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        fma_rn(s2, j, s2) * s1
    }
}

/// The CPU's `ggml_v_expf` polynomial with fma terms (WGSL `exp_ggml`), used by the SiLU.
fn exp_ggml(x: f32) -> f32 {
    let n = round_even(x * 1.442_695_0);
    let b = (-n).mul_add(1.428_606_8e-6, (-n).mul_add(0.693_145_75, x));
    if n.abs() > 126.0 {
        return x.exp();
    }
    let k = f32::from_bits((((n as i32) + 127) as u32) << 23);
    let u = b * b;
    let t1 = 0.008_247_39f32.mul_add(b, 0.041_899_767);
    let t2 = 0.166_683_96f32.mul_add(b, 0.499_991_27);
    let j = t1.mul_add(u, t2).mul_add(u, 0.999_999_4 * b);
    j.mul_add(k, k)
}

/// One 256-value Q8_K block; every lane calls it once per block.
fn q8k_block(
    v: f32,
    lane: u32,
    b: u32,
    valid: bool,
    wv: &mut [f32; 256],
    wa: &mut [f32; 256],
    wi: &mut [u32; 256],
    wsc: &mut [f32; 2],
    qa: &mut [u32],
    da: &mut [f32],
) {
    wv[lane as usize] = v;
    wa[lane as usize] = v.abs();
    wi[lane as usize] = lane;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut s = 128u32;
    while s > 0 {
        if lane < s {
            let l = lane as usize;
            let r = (lane + s) as usize;
            let oa = wa[r];
            let oi = wi[r];
            if oa > wa[l] || (oa == wa[l] && oi < wi[l]) {
                wa[l] = oa;
                wi[l] = oi;
            }
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        s >>= 1;
    }
    if lane == 0 {
        let amax = wa[0];
        if amax > 0.0 {
            let isc = -127.0f32 / wv[wi[0] as usize];
            wsc[0] = isc;
            wsc[1] = 1.0f32 / isc;
        } else {
            wsc[0] = 0.0;
            wsc[1] = 0.0;
        }
        if valid {
            da[b as usize] = wsc[1];
        }
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    if lane < 64 && valid {
        let isc = wsc[0];
        let mut word = 0u32;
        let mut k = 0u32;
        while k < 4 {
            let x = wv[(lane * 4 + k) as usize];
            let q = if isc != 0.0 {
                round_even(isc * x).clamp(-127.0, 127.0)
            } else {
                0.0
            };
            word |= ((q as i32 as u32) & 0xFF) << (8 * k);
            k += 1;
        }
        qa[(b * 64 + lane) as usize] = word;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

/// As [`q8k_block`], with the CPU's correctly rounded divisions (the placement-exact Qwen4 activation path).
fn q8k_block_exact(
    v: f32,
    lane: u32,
    b: u32,
    valid: bool,
    wv: &mut [f32; 256],
    wa: &mut [f32; 256],
    wi: &mut [u32; 256],
    wsc: &mut [f32; 2],
    qa: &mut [u32],
    da: &mut [f32],
) {
    wv[lane as usize] = v;
    wa[lane as usize] = v.abs();
    wi[lane as usize] = lane;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut s = 128u32;
    while s > 0 {
        if lane < s {
            let l = lane as usize;
            let r = (lane + s) as usize;
            let oa = wa[r];
            let oi = wi[r];
            if oa > wa[l] || (oa == wa[l] && oi < wi[l]) {
                wa[l] = oa;
                wi[l] = oi;
            }
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        s >>= 1;
    }
    if lane == 0 {
        let amax = wa[0];
        if amax > 0.0 {
            let xb = wv[wi[0] as usize];
            let isc = div_rn(-127.0, xb);
            wsc[0] = isc;
            wsc[1] = div_rn(1.0, isc);
        } else {
            wsc[0] = 0.0;
            wsc[1] = 0.0;
        }
        if valid {
            da[b as usize] = wsc[1];
        }
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    if lane < 64 && valid {
        let isc = wsc[0];
        let mut word = 0u32;
        let mut k = 0u32;
        while k < 4 {
            let x = wv[(lane * 4 + k) as usize];
            let q = if isc != 0.0 {
                round_even(isc * x).clamp(-127.0, 127.0)
            } else {
                0.0
            };
            word |= ((q as i32 as u32) & 0xFF) << (8 * k);
            k += 1;
        }
        qa[(b * 64 + lane) as usize] = word;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

/// `quant_q8_k`: `x[nblocks * 256]` -> `qa` (64 words per block) and `da` (one f32 per block).
#[spirv(compute(threads(256)))]
pub fn quant_q8_k(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] qa: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] da: &mut [f32],
    #[spirv(workgroup)] wv: &mut [f32; 256],
    #[spirv(workgroup)] wa: &mut [f32; 256],
    #[spirv(workgroup)] wi: &mut [u32; 256],
    #[spirv(workgroup)] wsc: &mut [f32; 2],
) {
    let b = wg.x;
    let t = lid.x;
    let valid = b < pc.nblocks;
    let v = if valid { x[(b * 256 + t) as usize] } else { 0.0 };
    q8k_block(v, t, b, valid, wv, wa, wi, wsc, qa, da);
}

/// `swiglu_quant_k`: `act = silu(g) * u` over `nblocks * 256` values (kept as f32 in `act`), quantised per 256
/// values into `qa`/`da` with the Q8_K rule.
#[spirv(compute(threads(256)))]
pub fn swiglu_quant_k(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] u: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] act: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] qa: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] da: &mut [f32],
    #[spirv(workgroup)] wv: &mut [f32; 256],
    #[spirv(workgroup)] wa: &mut [f32; 256],
    #[spirv(workgroup)] wi: &mut [u32; 256],
    #[spirv(workgroup)] wsc: &mut [f32; 2],
) {
    let b = wg.x;
    let t = lid.x;
    let valid = b < pc.nblocks;
    let mut v = 0.0f32;
    if valid {
        let e = (b * 256 + t) as usize;
        let x = g[e];
        v = (x / (1.0 + exp_ggml(-x))) * u[e];
        act[e] = v;
    }
    q8k_block(v, t, b, valid, wv, wa, wi, wsc, qa, da);
}

/// `swiglu_quant_k_exp`: as `swiglu_quant_k`, with the standard `exp` of the `silu_mul` kernel (the Qwen4 path keeps
/// that kernel's bits while fusing the activation with its quantisation).
#[spirv(compute(threads(256)))]
pub fn swiglu_quant_k_exp(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] u: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] act: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] qa: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] da: &mut [f32],
    #[spirv(workgroup)] wv: &mut [f32; 256],
    #[spirv(workgroup)] wa: &mut [f32; 256],
    #[spirv(workgroup)] wi: &mut [u32; 256],
    #[spirv(workgroup)] wsc: &mut [f32; 2],
) {
    let b = wg.x;
    let t = lid.x;
    let valid = b < pc.nblocks;
    let mut v = 0.0f32;
    if valid {
        let e = (b * 256 + t) as usize;
        let x = g[e];
        v = (x / (1.0 + (-x).exp())) * u[e];
        act[e] = v;
    }
    q8k_block(v, t, b, valid, wv, wa, wi, wsc, qa, da);
}

/// `swiglu_quant_k_cpu`: as `swiglu_quant_k`, but `act = silu(g) * u` and the Q8_K block scales follow the CPU engine
/// bit for bit (`strata_reference::ops::silu_mul` and `quantize_q8_k`), so device and CPU-offloaded experts agree.
#[spirv(compute(threads(256)))]
pub fn swiglu_quant_k_cpu(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] g: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] u: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] act: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] qa: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] da: &mut [f32],
    #[spirv(workgroup)] wv: &mut [f32; 256],
    #[spirv(workgroup)] wa: &mut [f32; 256],
    #[spirv(workgroup)] wi: &mut [u32; 256],
    #[spirv(workgroup)] wsc: &mut [f32; 2],
) {
    let b = wg.x;
    let t = lid.x;
    let valid = b < pc.nblocks;
    let mut v = 0.0f32;
    if valid {
        let e = (b * 256 + t) as usize;
        let x = g[e];
        let denom = 1.0 + exp_ggml_cpu(-x);
        v = div_rn(x, denom) * u[e];
        act[e] = v;
    }
    q8k_block_exact(v, t, b, valid, wv, wa, wi, wsc, qa, da);
}

/// `quant_q8_0` parameters: number of 32-value blocks.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Q80Params {
    /// Number of 32-value blocks.
    pub nblocks: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

/// Q8_0 quantisation of one 32-value block per workgroup of 32 lanes (matches `quantize_q8_0` in the CPU engine):
/// `d = amax / 127`, stored as its f16 value; `q = nearest_even(v * 127 / amax)` clamped to `-127..127`, packed four
/// to a `qa` word. One word per four values, eight words per block.
#[spirv(compute(threads(32)))]
pub fn quant_q8_0(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &Q80Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] qa: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] da: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 32],
    #[spirv(workgroup)] qs: &mut [i32; 32],
) {
    let b = wg.x;
    if b >= pc.nblocks {
        return;
    }
    let t = lid.x;
    let v = x[(b * 32 + t) as usize];
    red[t as usize] = v.abs();
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 16u32;
    while k > 0 {
        if t < k {
            let a = red[t as usize];
            let c = red[(t + k) as usize];
            red[t as usize] = a.max(c);
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let amax = red[0];
    let scale = amax / 127.0f32;
    let d = f16_round(scale);
    let inv = if scale != 0.0 { 1.0f32 / scale } else { 0.0 };
    let q = if inv != 0.0 {
        round_even(v * inv).clamp(-127.0, 127.0) as i32
    } else {
        0
    };
    qs[t as usize] = q;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    if t == 0 {
        da[b as usize] = d;
    }
    if t < 8 {
        let mut word = 0u32;
        let mut j = 0u32;
        while j < 4 {
            word |= ((qs[(t * 4 + j) as usize] as u32) & 0xFF) << (8 * j);
            j += 1;
        }
        qa[(b * 8 + t) as usize] = word;
    }
}
