//! Router decision kernels of `qwen4exp` (ports of `strata-gpu/shaders/route.wgsl` and `route_t.wgsl`, spec
//! S19-R014/R107/R108): softmax over the `n` logits, `k` rounds of argmax over (probability, index) with equal
//! probabilities going to the lower index, and the selected weights, renormalised when `norm != 0`. Push constants
//! replace the wgpu uniform buffer.
#![allow(
    clippy::missing_docs,
    reason = "kernel crate, documented in the module header"
)]

use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `route` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RoutePc {
    /// Number of experts (`n`).
    pub n: u32,
    /// Slots selected (`k`).
    pub k: u32,
    /// Non-zero to renormalise the selected weights.
    pub norm: u32,
    /// Padding (matches the WGSL uniform layout).
    pub _p: u32,
}

/// `route_t` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RouteTPc {
    /// Number of experts (`n`).
    pub n: u32,
    /// Slots selected (`k`).
    pub k: u32,
    /// Non-zero to renormalise the selected weights.
    pub norm: u32,
    /// Tokens in the chunk (the grid's x).
    pub t: u32,
}

/// Workgroup control barrier with workgroup + storage memory semantics: the WGSL `storageBarrier()` followed by
/// `workgroupBarrier()`.
fn barrier_wg() {
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

/// Combined control/memory barrier ordering storage-buffer writes before reads by other threads in the workgroup.
fn barrier_storage_wg() {
    spirv_std::arch::control_barrier::<
        { Scope::Workgroup as u32 },
        { Scope::Workgroup as u32 },
        {
            Semantics::WORKGROUP_MEMORY.bits()
                | Semantics::UNIFORM_MEMORY.bits()
                | Semantics::CROSS_WORKGROUP_MEMORY.bits()
                | Semantics::ACQUIRE_RELEASE.bits()
        },
    >();
}

/// `ggml_v_expf` (the CPU engine's softmax polynomial, as `common.wgsl`'s `exp_ggml`): rounded exponent, base-2
/// split with fma, and a degree-5 polynomial; `abs(n) > 126` keeps the shader `exp` fallback.
fn exp_ggml(x: f32) -> f32 {
    let n = (x * 1.4426950216293335).round();
    let b = (-n).mul_add(1.428606765330187e-06, (-n).mul_add(0.693145751953125, x));
    if n.abs() > 126.0 {
        return x.exp();
    }
    let k = f32::from_bits(((n as i32 + 127) as u32) << 23);
    let u = b * b;
    let t1 = 0.008247390389442444f32.mul_add(b, 0.04189976677298546);
    let t2 = 0.16668395698070526f32.mul_add(b, 0.4999912679195404);
    let j = t1.mul_add(u, t2).mul_add(u, 0.9999994039535522 * b);
    j.mul_add(k, k)
}

/// Router decision of one token: outputs `probs[n]`, `ids[k]` (slot order), `wts[k]`. One workgroup of 256 threads,
/// strided over the experts, so any `n >= k` works.
#[spirv(compute(threads(256)))]
pub fn route(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &RoutePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lg: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] probs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ids: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] wts: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
    #[spirv(workgroup)] red64: &mut [f64; 256],
    #[spirv(workgroup)] rid: &mut [u32; 256],
    #[spirv(workgroup)] sel: &mut [u32; 16],
    #[spirv(workgroup)] selw: &mut [f32; 16],
) {
    let t = lid.x;

    // maximum of the logits
    let mut mx = -3.0e38f32;
    let mut i = t;
    while i < pc.n {
        mx = mx.max(lg[i as usize]);
        i += 256;
    }
    red[t as usize] = mx;
    barrier_wg();
    let mut h = 128u32;
    while h > 0 {
        if t < h {
            let a = red[t as usize];
            let b = red[(t + h) as usize];
            red[t as usize] = a.max(b);
        }
        barrier_wg();
        h >>= 1;
    }
    let m = red[0];
    barrier_wg();

    // CPU-exact softmax exponents (`exp_ggml` f32), summed in f64 across the workgroup, then scaled by the f32
    // reciprocal; the parallel f64 tree is accurate to the bit of the f32 scale.
    let mut part = 0.0f64;
    let mut i = t;
    while i < pc.n {
        let e = exp_ggml(lg[i as usize] - m);
        probs[i as usize] = e;
        part += e as f64;
        i += 256;
    }
    red64[t as usize] = part;
    barrier_wg();
    let mut h = 128u32;
    while h > 0 {
        if t < h {
            red64[t as usize] += red64[(t + h) as usize];
        }
        barrier_wg();
        h >>= 1;
    }
    if t == 0 {
        red[0] = (1.0f64 / red64[0]) as f32;
    }
    barrier_wg();
    let scale = red[0];
    let mut i = t;
    while i < pc.n {
        probs[i as usize] = probs[i as usize] * scale;
        i += 256;
    }
    // the probabilities above are read by other threads below: order the storage writes first
    barrier_storage_wg();

    // top-k: round s picks the largest unselected probability, lower index on equal values. After the reduction
    // red[0] holds the winner's probability exactly, so the weight needs no second read.
    let mut s = 0u32;
    while s < pc.k {
        let mut bv = -1.0f32;
        let mut bi = 0xFFFF_FFFFu32;
        let mut i = t;
        while i < pc.n {
            let mut taken = false;
            let mut q = 0u32;
            while q < s {
                if sel[q as usize] == i {
                    taken = true;
                }
                q += 1;
            }
            if !taken {
                let v = probs[i as usize];
                if v > bv || (v == bv && i < bi) {
                    bv = v;
                    bi = i;
                }
            }
            i += 256;
        }
        red[t as usize] = bv;
        rid[t as usize] = bi;
        barrier_wg();
        let mut h = 128u32;
        while h > 0 {
            if t < h {
                let ov = red[(t + h) as usize];
                let oi = rid[(t + h) as usize];
                let cv = red[t as usize];
                let ci = rid[t as usize];
                if ov > cv || (ov == cv && oi < ci) {
                    red[t as usize] = ov;
                    rid[t as usize] = oi;
                }
            }
            barrier_wg();
            h >>= 1;
        }
        if t == 0 {
            // A non-finite logit row leaves every comparison false, so no candidate is ever selected. A zero weight
            // and expert 0 keep the row finite and in range instead of an id of 0xFFFFFFFF.
            if rid[0] == 0xFFFF_FFFFu32 {
                sel[s as usize] = 0;
                selw[s as usize] = 0.0;
            } else {
                sel[s as usize] = rid[0];
                selw[s as usize] = red[0];
            }
        }
        barrier_wg();
        s += 1;
    }

    // renormalisation: sum over the slots in order, floored as route_traced (6.1035156e-5); thread 0 writes the
    // outputs
    if t == 0 {
        let mut sum = 0.0f32;
        let mut s = 0u32;
        while s < pc.k {
            sum += selw[s as usize];
            s += 1;
        }
        let d = sum.max(6.1035156e-5);
        let mut s = 0u32;
        while s < pc.k {
            let mut w = selw[s as usize];
            if pc.norm != 0 {
                w /= d;
            }
            ids[s as usize] = sel[s as usize];
            wts[s as usize] = w;
            s += 1;
        }
    }
}

/// Chunk router decision: as `route`, one workgroup per token (`wg.x`). The chunk's logits and probabilities are
/// `[t][n]`, the ids and weights `[t][k]`.
#[spirv(compute(threads(256)))]
pub fn route_t(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &RouteTPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lg: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] probs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ids: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] wts: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
    #[spirv(workgroup)] red64: &mut [f64; 256],
    #[spirv(workgroup)] rid: &mut [u32; 256],
    #[spirv(workgroup)] sel: &mut [u32; 16],
    #[spirv(workgroup)] selw: &mut [f32; 16],
) {
    let ti = wg.x;
    if ti >= pc.t {
        return;
    }
    let t = lid.x;
    let lbase = ti * pc.n;
    let ibase = ti * pc.k;

    // maximum of the logits
    let mut mx = -3.0e38f32;
    let mut i = t;
    while i < pc.n {
        mx = mx.max(lg[(lbase + i) as usize]);
        i += 256;
    }
    red[t as usize] = mx;
    barrier_wg();
    let mut h = 128u32;
    while h > 0 {
        if t < h {
            let a = red[t as usize];
            let b = red[(t + h) as usize];
            red[t as usize] = a.max(b);
        }
        barrier_wg();
        h >>= 1;
    }
    let m = red[0];
    barrier_wg();

    let mut part = 0.0f64;
    let mut i = t;
    while i < pc.n {
        let e = exp_ggml(lg[(lbase + i) as usize] - m);
        probs[(lbase + i) as usize] = e;
        part += e as f64;
        i += 256;
    }
    red64[t as usize] = part;
    barrier_wg();
    let mut h = 128u32;
    while h > 0 {
        if t < h {
            red64[t as usize] += red64[(t + h) as usize];
        }
        barrier_wg();
        h >>= 1;
    }
    if t == 0 {
        red[0] = (1.0f64 / red64[0]) as f32;
    }
    barrier_wg();
    let scale = red[0];
    let mut i = t;
    while i < pc.n {
        probs[(lbase + i) as usize] = probs[(lbase + i) as usize] * scale;
        i += 256;
    }
    // the probabilities above are read by other threads below: order the storage writes first
    barrier_storage_wg();

    // top-k: round s picks the largest unselected probability, lower index on equal values.
    let mut s = 0u32;
    while s < pc.k {
        let mut bv = -1.0f32;
        let mut bi = 0xFFFF_FFFFu32;
        let mut i = t;
        while i < pc.n {
            let mut taken = false;
            let mut q = 0u32;
            while q < s {
                if sel[q as usize] == i {
                    taken = true;
                }
                q += 1;
            }
            if !taken {
                let v = probs[(lbase + i) as usize];
                if v > bv || (v == bv && i < bi) {
                    bv = v;
                    bi = i;
                }
            }
            i += 256;
        }
        red[t as usize] = bv;
        rid[t as usize] = bi;
        barrier_wg();
        let mut h = 128u32;
        while h > 0 {
            if t < h {
                let ov = red[(t + h) as usize];
                let oi = rid[(t + h) as usize];
                let cv = red[t as usize];
                let ci = rid[t as usize];
                if ov > cv || (ov == cv && oi < ci) {
                    red[t as usize] = ov;
                    rid[t as usize] = oi;
                }
            }
            barrier_wg();
            h >>= 1;
        }
        if t == 0 {
            // see route: a non-finite logit row selects nothing, which must not become an id of 0xFFFFFFFF
            if rid[0] == 0xFFFF_FFFFu32 {
                sel[s as usize] = 0;
                selw[s as usize] = 0.0;
            } else {
                sel[s as usize] = rid[0];
                selw[s as usize] = red[0];
            }
        }
        barrier_wg();
        s += 1;
    }

    // renormalisation: sum over the slots in order, floored as route_traced (6.1035156e-5)
    if t == 0 {
        let mut sum = 0.0f32;
        let mut s = 0u32;
        while s < pc.k {
            sum += selw[s as usize];
            s += 1;
        }
        let d = sum.max(6.1035156e-5);
        let mut s = 0u32;
        while s < pc.k {
            let mut w = selw[s as usize];
            if pc.norm != 0 {
                w /= d;
            }
            ids[(ibase + s) as usize] = sel[s as usize];
            wts[(ibase + s) as usize] = w;
            s += 1;
        }
    }
}
