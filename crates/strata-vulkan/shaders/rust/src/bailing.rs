//! `bailingmoe3` kernels (S19-R192): the Kimi Delta Attention recurrence of one token, with a decay per key channel,
//! and the per-head output gate of its latent attention. The arithmetic follows `strata_engine::deltanet::kda_step`
//! in `f32` (the CPU's RMS sums are `f64`).
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `kda_step` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct KdaPc {
    /// Heads.
    pub nh: u32,
    /// Head width (at most 256).
    pub dk: u32,
    /// The gate's lower bound: `g = bound * sigmoid(..)`.
    pub bound: f32,
    /// RMS epsilon.
    pub eps: f32,
}

/// One workgroup per head. `conv` is the convolved `[q | k | v]` of `3 * nh * dk` values; `fa`, `dt_b` are per key
/// channel, `a` and `beta` per head. Per head: `q`, `k` are L2-normalised (`q` also over `sqrt(dk)`), every column `i`
/// of the state decays by `exp(g[i])`, then row `j` takes `S[j] += k * (v[j] - S[j] . k) * beta` and
/// `out[j] = S[j] . q`. Grid `[nh, 1, 1]`.
#[spirv(compute(threads(64)))]
pub fn kda_step(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &KdaPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] state: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] conv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] fa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] dt_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] beta: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
    #[spirv(workgroup)] qn: &mut [f32; 256],
    #[spirv(workgroup)] kn: &mut [f32; 256],
    #[spirv(workgroup)] decay: &mut [f32; 256],
) {
    let h = wg.x as usize;
    let tid = lid.x as usize;
    let nh = pc.nh as usize;
    let dk = pc.dk as usize;
    let base = h * dk;
    let qb = base;
    let kb = nh * dk + base;
    let vb = 2 * nh * dk + base;
    // every thread sums the whole head itself: the head is short and the order is the CPU's
    let mut sq = 0.0f32;
    let mut sk = 0.0f32;
    let mut i = 0usize;
    while i < dk {
        let q = conv[qb + i];
        let k = conv[kb + i];
        sq += q * q;
        sk += k * k;
        i += 1;
    }
    let n = pc.dk as f32;
    let scale_q = 1.0 / (sq / n + pc.eps / n).sqrt();
    let scale_k = 1.0 / (sk / n + pc.eps / n).sqrt();
    let t = 1.0 / n.sqrt();
    let ah = a[h];
    let mut i = tid;
    while i < dk {
        qn[i] = ((conv[qb + i] * scale_q) * t) * t;
        kn[i] = (conv[kb + i] * scale_k) * t;
        let x = (fa[base + i] + dt_b[base + i]) * ah;
        decay[i] = (pc.bound * (1.0 / (1.0 + (-x).exp()))).exp();
        i += 64;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let bh = 1.0 / (1.0 + (-beta[h]).exp());
    let mut j = tid;
    while j < dk {
        let row = h * dk * dk + j * dk;
        let mut dot = 0.0f32;
        let mut i = 0usize;
        while i < dk {
            let s = state[row + i] * decay[i];
            state[row + i] = s;
            dot += s * kn[i];
            i += 1;
        }
        let d = (conv[vb + j] - dot) * bh;
        let mut o = 0.0f32;
        let mut i = 0usize;
        while i < dk {
            let s = state[row + i] + kn[i] * d;
            state[row + i] = s;
            o += s * qn[i];
            i += 1;
        }
        out[base + j] = o;
        j += 64;
    }
}

/// `head_gate` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GatePc {
    /// Values in all heads.
    pub n: u32,
    /// Values per head.
    pub vd: u32,
}

/// `att[i] *= sigmoid(gate[i / vd])`: one gate per head. 64 threads.
#[spirv(compute(threads(64)))]
pub fn head_gate(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &GatePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] att: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[f32],
) {
    let i = id.x;
    if i < pc.n {
        let g = gate[(i / pc.vd) as usize];
        att[i as usize] = att[i as usize] * (1.0 / (1.0 + (-g).exp()));
    }
}
