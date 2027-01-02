//! Kernels new to `nemotron_h_moe` (queue item 13): the Mamba2 causal convolution and selective state scan, the grouped
//! RMS norm, the squared-ReLU activation and the sigmoid router with selection bias (`Routing { sigmoid: true }`).
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use crate::NPc;

/// `mamba2_conv` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MambaConvPc {
    /// Inner width (`d_inner`).
    pub di: u32,
    /// Convolution width.
    pub cd: u32,
    /// Kernel width (`d_conv`).
    pub kernel: u32,
}

/// Causal depthwise convolution, optional bias, SiLU into `conv_out`; the last `kernel - 1` `xBC` values slide into `state`.
#[spirv(compute(threads(64)))]
pub fn mamba2_conv(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &MambaConvPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] zxbcdt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] conv_w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] conv_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] state: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] conv_out: &mut [f32],
) {
    let ch = id.x;
    if ch >= pc.cd {
        return;
    }
    let cd = pc.cd as usize;
    let kernel = pc.kernel as usize;
    let ch = ch as usize;
    let xbc = zxbcdt[pc.di as usize + ch];
    let mut acc = 0.0f32;
    let mut k = 0usize;
    while k + 1 < kernel {
        acc += state[k * cd + ch] * conv_w[ch * kernel + k];
        k += 1;
    }
    acc += xbc * conv_w[ch * kernel + kernel - 1];
    acc += conv_b[ch];
    conv_out[ch] = acc / (1.0f32 + (-acc).exp());
    let mut k = 0usize;
    while k + 2 < kernel {
        state[k * cd + ch] = state[(k + 1) * cd + ch];
        k += 1;
    }
    state[(kernel - 2) * cd + ch] = xbc;
}

/// `mamba2_conv_t` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MambaConvTPc {
    /// Inner width (`d_inner`).
    pub di: u32,
    /// Convolution width.
    pub cd: u32,
    /// Kernel width (`d_conv`).
    pub kernel: u32,
    /// Rows.
    pub t: u32,
    /// Values per row of `zxbcdt`.
    pub stride: u32,
}

/// [`mamba2_conv`] over `t` rows in order, one thread a channel; a tap older than the first row comes from `state`,
/// which ends as `t` single steps leave it. `conv_out` is `[t][cd]`.
#[spirv(compute(threads(64)))]
pub fn mamba2_conv_t(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &MambaConvTPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] zxbcdt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] conv_w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] conv_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] state: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] conv_out: &mut [f32],
) {
    let ch = id.x;
    if ch >= pc.cd {
        return;
    }
    let cd = pc.cd as usize;
    let kernel = pc.kernel as usize;
    let t = pc.t as usize;
    let stride = pc.stride as usize;
    let ch = ch as usize;
    let at = pc.di as usize + ch;
    let mut s = 0usize;
    while s < t {
        let xbc = zxbcdt[s * stride + at];
        let mut acc = 0.0f32;
        let mut k = 0usize;
        while k + 1 < kernel {
            // tap `k` holds the row `back` before this one
            let back = kernel - 1 - k;
            let v = if s >= back {
                zxbcdt[(s - back) * stride + at]
            } else {
                state[(k + s) * cd + ch]
            };
            acc += v * conv_w[ch * kernel + k];
            k += 1;
        }
        acc += xbc * conv_w[ch * kernel + kernel - 1];
        acc += conv_b[ch];
        conv_out[s * cd + ch] = acc / (1.0f32 + (-acc).exp());
        s += 1;
    }
    // ascending, so an old value is read before it is overwritten
    let mut k = 0usize;
    while k + 1 < kernel {
        let back = kernel - 1 - k;
        let v = if t >= back {
            zxbcdt[(t - back) * stride + at]
        } else {
            state[(k + t) * cd + ch]
        };
        state[k * cd + ch] = v;
        k += 1;
    }
}

/// `mamba2_scan` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MambaScanPc {
    /// Inner width.
    pub di: u32,
    /// Convolution width.
    pub cd: u32,
    /// State size per channel.
    pub ds: u32,
    /// Heads.
    pub nh: u32,
    /// Groups of `B`/`C`.
    pub ng: u32,
}

/// Selective state update per inner channel with the per-head scalar decay, output `silu(z) * (y + x * D)`.
#[spirv(compute(threads(64)))]
pub fn mamba2_scan(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &MambaScanPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] zxbcdt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] conv_out: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] dt_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] dd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] s: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] y: &mut [f32],
) {
    let ii = id.x;
    if ii >= pc.di {
        return;
    }
    let di = pc.di as usize;
    let cd = pc.cd as usize;
    let ds = pc.ds as usize;
    let nh = pc.nh as usize;
    let ng = pc.ng as usize;
    let hd = di / nh;
    let ii = ii as usize;
    let h = ii / hd;
    let dt = zxbcdt[di + cd + h] + dt_b[h];
    let dt_sp = if dt > 20.0f32 {
        dt
    } else {
        (1.0f32 + dt.exp()).ln()
    };
    let da = (dt_sp * a[h]).exp();
    let g = h / (nh / ng);
    let bb = di + g * ds;
    let cc = di + ng * ds + g * ds;
    let x = conv_out[ii];
    let x_dt = x * dt_sp;
    let sb = ii * ds;
    let mut sum = 0.0f32;
    let mut j = 0usize;
    while j < ds {
        let v = s[sb + j] * da + conv_out[bb + j] * x_dt;
        s[sb + j] = v;
        sum += v * conv_out[cc + j];
        j += 1;
    }
    let z = zxbcdt[ii];
    y[ii] = (z / (1.0f32 + (-z).exp())) * (sum + x * dd[h]);
}

/// `mamba2_scan_t` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MambaScanTPc {
    /// Inner width.
    pub di: u32,
    /// Convolution width.
    pub cd: u32,
    /// State size per channel.
    pub ds: u32,
    /// Heads.
    pub nh: u32,
    /// Groups of `B`/`C`.
    pub ng: u32,
    /// Rows.
    pub t: u32,
    /// Values per row of `zxbcdt`.
    pub stride: u32,
}

/// [`mamba2_scan`] over `t` rows: one thread per inner channel walks the rows in order, with the one-row kernel's
/// operation order. `conv_out` is `[t][cd]`, `y` `[t][di]`.
#[spirv(compute(threads(64)))]
pub fn mamba2_scan_t(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &MambaScanTPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] zxbcdt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] conv_out: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] dt_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] dd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] s: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] y: &mut [f32],
) {
    let ii = id.x;
    if ii >= pc.di {
        return;
    }
    let di = pc.di as usize;
    let cd = pc.cd as usize;
    let ds = pc.ds as usize;
    let nh = pc.nh as usize;
    let ng = pc.ng as usize;
    let t = pc.t as usize;
    let stride = pc.stride as usize;
    let hd = di / nh;
    let ii = ii as usize;
    let h = ii / hd;
    let g = h / (nh / ng);
    let bb = di + g * ds;
    let cc = di + ng * ds + g * ds;
    let sb = ii * ds;
    let mut row = 0usize;
    while row < t {
        let zb = row * stride;
        let xb = row * cd;
        let dt = zxbcdt[zb + di + cd + h] + dt_b[h];
        let dt_sp = if dt > 20.0f32 {
            dt
        } else {
            (1.0f32 + dt.exp()).ln()
        };
        let da = (dt_sp * a[h]).exp();
        let x = conv_out[xb + ii];
        let x_dt = x * dt_sp;
        let mut sum = 0.0f32;
        let mut j = 0usize;
        while j < ds {
            let v = s[sb + j] * da + conv_out[xb + bb + j] * x_dt;
            s[sb + j] = v;
            sum += v * conv_out[xb + cc + j];
            j += 1;
        }
        let z = zxbcdt[zb + ii];
        y[row * di + ii] = (z / (1.0f32 + (-z).exp())) * (sum + x * dd[h]);
        row += 1;
    }
}

/// `group_rms_norm` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GroupNormPc {
    /// Width of one group.
    pub n: u32,
    /// Groups.
    pub rows: u32,
    /// Epsilon bits.
    pub eps: u32,
}

/// Grouped weighted RMS norm: one workgroup per group, `y = (x * scale) * w[row][i]`.
#[spirv(compute(threads(256)))]
pub fn group_rms_norm(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &GroupNormPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let base = wg.x * pc.n;
    let t = lid.x;
    let mut sum = 0.0f32;
    let mut i = t;
    while i < pc.n {
        let v = x[(base + i) as usize];
        sum += v * v;
        i += 256;
    }
    red[t as usize] = sum;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            red[t as usize] += red[(t + k) as usize];
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let scale = 1.0f32 / (red[0] / pc.n as f32 + f32::from_bits(pc.eps)).sqrt();
    let mut i = t;
    while i < pc.n {
        let at = base + i;
        out[at as usize] = (x[at as usize] * scale) * w[at as usize];
        i += 256;
    }
}

/// `group_rms_norm_t` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GroupNormTPc {
    /// Width of one group.
    pub n: u32,
    /// Groups of all rows (`t * groups`).
    pub rows: u32,
    /// Epsilon bits.
    pub eps: u32,
    /// Groups of one row: the weights repeat every `groups * n` values.
    pub groups: u32,
}

/// [`group_rms_norm`] over the groups of several rows: one workgroup per group.
#[spirv(compute(threads(256)))]
pub fn group_rms_norm_t(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &GroupNormTPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    if wg.x >= pc.rows {
        return;
    }
    let base = wg.x * pc.n;
    let wbase = (wg.x % pc.groups) * pc.n;
    let t = lid.x;
    let mut sum = 0.0f32;
    let mut i = t;
    while i < pc.n {
        let v = x[(base + i) as usize];
        sum += v * v;
        i += 256;
    }
    red[t as usize] = sum;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            red[t as usize] += red[(t + k) as usize];
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let scale = 1.0f32 / (red[0] / pc.n as f32 + f32::from_bits(pc.eps)).sqrt();
    let mut i = t;
    while i < pc.n {
        let at = base + i;
        out[at as usize] = (x[at as usize] * scale) * w[(wbase + i) as usize];
        i += 256;
    }
}

/// Squared ReLU in place: `x = max(x, 0)^2`, 64 threads.
#[spirv(compute(threads(64)))]
pub fn relu_sq(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &NPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],
) {
    let i = id.x;
    if i < pc.n {
        let r = x[i as usize].max(0.0f32);
        x[i as usize] = r * r;
    }
}

/// Sigmoid router with a selection bias (`nemotron_h_moe`): one thread, `n` experts, `k` slots.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RouteSigPc {
    /// Experts.
    pub n: u32,
    /// Slots selected.
    pub k: u32,
    /// Non-zero to renormalise the selected weights.
    pub norm: u32,
    /// Scale factor bits (0 or 1: none).
    pub scale: u32,
}

/// Routes row `row`: the body of [`route_sigmoid`] and [`route_sigmoid_t`].
#[inline]
fn route_sigmoid_row(
    pc: &RouteSigPc,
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
    let mut i = 0usize;
    while i < n {
        let v = logits[lo + i];
        probs[lo + i] = 1.0f32 / (1.0f32 + (-v).exp());
        i += 1;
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

/// `probs = sigmoid(logits)`, selection by `probs + bias` with lower index on ties, weights from `probs`, optional
/// renormalisation (floor `6.1035156e-5`) and scale. Matches the CPU engine's `Routing { sigmoid: true }`.
#[spirv(compute(threads(1)))]
pub fn route_sigmoid(
    #[spirv(push_constant)] pc: &RouteSigPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] probs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ids: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] wts: &mut [f32],
) {
    route_sigmoid_row(pc, 0, logits, bias, probs, ids, wts);
}

/// [`route_sigmoid`] of each row, one workgroup a row (grid x).
#[spirv(compute(threads(1)))]
pub fn route_sigmoid_t(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(push_constant)] pc: &RouteSigPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] probs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ids: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] wts: &mut [f32],
) {
    route_sigmoid_row(pc, wg.x as usize, logits, bias, probs, ids, wts);
}
