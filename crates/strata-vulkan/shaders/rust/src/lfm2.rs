//! Kernels new to `lfm2moe` (queue item 14): the short causal convolution of `b * x` and the biased router with sigmoid
//! or softmax gating.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `lfm2_conv` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Lfm2ConvPc {
    /// Model width.
    pub e: u32,
    /// Taps per channel (`l_cache`).
    pub l: u32,
}

/// Short convolution of one token: `bcx` is `[b | c | x]`, `state` the last `l - 1` values of `b * x` per channel
/// (oldest first), `conv_w` `l` taps per channel; `y[ch] = c * (window . taps + b*x * last_tap)`, then the window slides.
#[spirv(compute(threads(64)))]
pub fn lfm2_conv(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &Lfm2ConvPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] bcx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] conv_w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] y: &mut [f32],
) {
    let ch = id.x;
    if ch >= pc.e {
        return;
    }
    let e = pc.e as usize;
    let l = pc.l as usize;
    let ch = ch as usize;
    let bx = bcx[ch] * bcx[2 * e + ch];
    let mut acc = 0.0f32;
    let mut k = 0usize;
    while k + 1 < l {
        acc += state[k * e + ch] * conv_w[ch * l + k];
        k += 1;
    }
    acc += bx * conv_w[ch * l + l - 1];
    y[ch] = bcx[e + ch] * acc;
    let mut k = 0usize;
    while k + 2 < l {
        state[k * e + ch] = state[(k + 1) * e + ch];
        k += 1;
    }
    if l >= 2 {
        state[(l - 2) * e + ch] = bx;
    }
}

/// `lfm2_conv_t` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Lfm2ConvTPc {
    /// Model width.
    pub e: u32,
    /// Taps per channel (`l_cache`).
    pub l: u32,
    /// Rows.
    pub t: u32,
}

/// [`lfm2_conv`] over `t` rows in order: `bcx` is `[t][3 e]`, `y` `[t][e]`. One thread a channel; a tap older than the
/// first row comes from `state`, which ends as `t` single steps leave it.
#[spirv(compute(threads(64)))]
pub fn lfm2_conv_t(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &Lfm2ConvTPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] bcx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] conv_w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] y: &mut [f32],
) {
    let ch = id.x;
    if ch >= pc.e {
        return;
    }
    let e = pc.e as usize;
    let l = pc.l as usize;
    let t = pc.t as usize;
    let ch = ch as usize;
    let mut s = 0usize;
    while s < t {
        let row = s * 3 * e;
        let bx = bcx[row + ch] * bcx[row + 2 * e + ch];
        let mut acc = 0.0f32;
        let mut k = 0usize;
        while k + 1 < l {
            // tap `k` holds the row `back` before this one
            let back = l - 1 - k;
            let v = if s >= back {
                let r = (s - back) * 3 * e;
                bcx[r + ch] * bcx[r + 2 * e + ch]
            } else {
                state[(k + s) * e + ch]
            };
            acc += v * conv_w[ch * l + k];
            k += 1;
        }
        acc += bx * conv_w[ch * l + l - 1];
        y[s * e + ch] = bcx[row + e + ch] * acc;
        s += 1;
    }
    // the last `l - 1` values, oldest first: ascending, so an old value is read before it is overwritten
    let mut k = 0usize;
    while k + 1 < l {
        let back = l - 1 - k;
        let v = if t >= back {
            let r = (t - back) * 3 * e;
            bcx[r + ch] * bcx[r + 2 * e + ch]
        } else {
            state[(k + t) * e + ch]
        };
        state[k * e + ch] = v;
        k += 1;
    }
}

/// `route_lfm2` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RouteLfm2Pc {
    /// Experts.
    pub n: u32,
    /// Slots selected.
    pub k: u32,
    /// Non-zero to renormalise the selected weights.
    pub norm: u32,
    /// Scale factor bits (0 or 1: none).
    pub scale: u32,
    /// Non-zero for sigmoid scores, zero for softmax.
    pub sigmoid: u32,
}

/// Routes row `row`: the body of [`route_lfm2`] and [`route_lfm2_t`].
#[inline]
fn route_row(
    pc: &RouteLfm2Pc,
    row: usize,
    logits: &[f32],
    bias: &[f32],
    probs: &mut [f32],
    ids: &mut [u32],
    wts: &mut [f32],
) {
    let n = pc.n as usize;
    let k = pc.k as usize;
    let (lo, ko) = (row * n, row * k);
    if pc.sigmoid != 0 {
        let mut i = 0usize;
        while i < n {
            probs[lo + i] = 1.0f32 / (1.0f32 + (-logits[lo + i]).exp());
            i += 1;
        }
    } else {
        let mut mx = -3.0e38f32;
        let mut i = 0usize;
        while i < n {
            let v = logits[lo + i];
            if v > mx {
                mx = v;
            }
            i += 1;
        }
        let mut sum = 0.0f32;
        let mut i = 0usize;
        while i < n {
            let v = (logits[lo + i] - mx).exp();
            probs[lo + i] = v;
            sum += v;
            i += 1;
        }
        let inv = if sum > 0.0f32 { 1.0f32 / sum } else { 0.0f32 };
        let mut i = 0usize;
        while i < n {
            probs[lo + i] *= inv;
            i += 1;
        }
    }
    let mut s = 0usize;
    while s < k {
        let mut best = -3.0e38f32;
        let mut bi = 0u32;
        let mut i = 0usize;
        while i < n {
            let mut taken = false;
            let mut q = 0usize;
            while q < s {
                if ids[ko + q] as usize == i {
                    taken = true;
                }
                q += 1;
            }
            if !taken {
                let v = probs[lo + i] + bias[i];
                if v > best {
                    best = v;
                    bi = i as u32;
                }
            }
            i += 1;
        }
        ids[ko + s] = bi;
        wts[ko + s] = probs[lo + bi as usize];
        s += 1;
    }
    let mut sum = 0.0f32;
    let mut s = 0usize;
    while s < k {
        sum += wts[ko + s];
        s += 1;
    }
    let d = sum.max(6.103_515_6e-5);
    let scale = f32::from_bits(pc.scale);
    let mut s = 0usize;
    while s < k {
        let mut w = wts[ko + s];
        if pc.norm != 0 {
            w /= d;
        }
        if scale != 0.0f32 && scale != 1.0f32 {
            w *= scale;
        }
        wts[ko + s] = w;
        s += 1;
    }
}

/// Biased top-k router of `lfm2moe`: sigmoid or softmax scores, selection by `probs + bias` (lower index on ties),
/// weights from the unbiased probabilities, optional renormalisation (`6.1035e-5` floor) and scale.
#[spirv(compute(threads(1)))]
pub fn route_lfm2(
    #[spirv(push_constant)] pc: &RouteLfm2Pc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] probs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ids: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] wts: &mut [f32],
) {
    route_row(pc, 0, logits, bias, probs, ids, wts);
}

/// [`route_lfm2`] of each row, one workgroup a row (grid x): `logits` and `probs` are `[t][n]`, `ids` and `wts` `[t][k]`.
#[spirv(compute(threads(1)))]
pub fn route_lfm2_t(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(push_constant)] pc: &RouteLfm2Pc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] probs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ids: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] wts: &mut [f32],
) {
    route_row(pc, wg.x as usize, logits, bias, probs, ids, wts);
}
