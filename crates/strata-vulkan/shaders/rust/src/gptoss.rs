//! Kernels new to `gpt-oss` (queue item 9): causal GQA attention with a per-head sink logit and an optional sliding
//! window over an f32 KV cache, and the clipped `swiglu_oai` activation. Both are rust-gpu kernels; the attention
//! follows the layout of the GLSL `attention_prompt` (one workgroup per query head and token, 256 threads).
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `attention_sink_window` parameters (7 words).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct AttnPc {
    /// Query heads.
    pub n_head: u32,
    /// KV heads.
    pub n_kv: u32,
    /// Head width (`<= 256`).
    pub hd: u32,
    /// Position of the first token of the chunk.
    pub pos0: u32,
    /// Attention score scale bits.
    pub scale: u32,
    /// Tokens in the chunk.
    pub t: u32,
    /// Sliding window in cells (0: full history).
    pub window: u32,
}

fn barrier_wg() {
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

/// Causal GQA attention over `T` tokens and the f32 KV cache, with the sink logit included in the softmax
/// denominator (a zero-value entry) and an optional sliding window (`window > 0`: only cells with
/// `pos - cell < window` are visible). `q`/`out` are `[T][n_head][hd]`, `kc`/`vc` `[cell][n_kv][hd]`.
#[spirv(compute(threads(256)))]
pub fn attention_sink_window(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &AttnPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sinks: &[f32],
    #[spirv(workgroup)] qs: &mut [f32; 256],
    #[spirv(workgroup)] pr: &mut [f32; 256],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let tok = wg.y;
    let i = lid.x;
    let kvh = h / (pc.n_head / pc.n_kv);
    let ncell = pc.pos0 + tok + 1;
    let lo = if pc.window > 0 && ncell > pc.window {
        ncell - pc.window
    } else {
        0
    };
    let qb = (tok * pc.n_head + h) * pc.hd;
    let kvs = pc.n_kv * pc.hd;
    qs[i as usize] = if i < pc.hd {
        q[(qb + i) as usize]
    } else {
        0.0
    };
    barrier_wg();
    let sink = sinks[h as usize];
    let mut m = sink;
    let mut sum = 1.0f32;
    let mut acc = 0.0f32;
    let mut c0 = lo;
    while c0 < ncell {
        let cell = c0 + i;
        let mut sc = -3.0e38f32;
        if cell < ncell {
            let row = (cell * kvs + kvh * pc.hd) as usize;
            let mut a = 0.0f32;
            let mut d = 0u32;
            while d < pc.hd {
                a += qs[d as usize] * kc[row + d as usize];
                d += 1;
            }
            sc = a * f32::from_bits(pc.scale);
        }
        red[i as usize] = sc;
        barrier_wg();
        let mut k = 128u32;
        while k > 0 {
            if i < k {
                let a = red[i as usize];
                let b = red[(i + k) as usize];
                red[i as usize] = if b > a { b } else { a };
            }
            barrier_wg();
            k >>= 1;
        }
        let mx = if red[0] > m { red[0] } else { m };
        barrier_wg();
        let e = if cell < ncell {
            (sc - mx).exp()
        } else {
            0.0
        };
        pr[i as usize] = e;
        red[i as usize] = e;
        barrier_wg();
        let mut k = 128u32;
        while k > 0 {
            if i < k {
                red[i as usize] = red[i as usize] + red[(i + k) as usize];
            }
            barrier_wg();
            k >>= 1;
        }
        let resc = (m - mx).exp();
        sum = sum * resc + red[0];
        acc *= resc;
        if i < pc.hd {
            let n = if ncell - c0 < 256 { ncell - c0 } else { 256 };
            let mut j = 0u32;
            while j < n {
                acc += pr[j as usize] * vc[((c0 + j) * kvs + kvh * pc.hd + i) as usize];
                j += 1;
            }
        }
        m = mx;
        barrier_wg();
        c0 += 256;
    }
    if i < pc.hd {
        out[(qb + i) as usize] = acc / sum;
    }
}

/// [`attention_sink_window`] for a head width up to 512: each thread owns two dimensions (`gemma4`'s global layers).
#[spirv(compute(threads(256)))]
pub fn attention_sink_window_wide(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &AttnPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sinks: &[f32],
    #[spirv(workgroup)] qs: &mut [f32; 512],
    #[spirv(workgroup)] pr: &mut [f32; 256],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let tok = wg.y;
    let i = lid.x;
    let kvh = h / (pc.n_head / pc.n_kv);
    let ncell = pc.pos0 + tok + 1;
    let lo = if pc.window > 0 && ncell > pc.window {
        ncell - pc.window
    } else {
        0
    };
    let qb = (tok * pc.n_head + h) * pc.hd;
    let kvs = pc.n_kv * pc.hd;
    // this thread's two dimensions
    let i2 = i + 256;
    qs[i as usize] = if i < pc.hd {
        q[(qb + i) as usize]
    } else {
        0.0
    };
    qs[i2 as usize] = if i2 < pc.hd {
        q[(qb + i2) as usize]
    } else {
        0.0
    };
    barrier_wg();
    let sink = sinks[h as usize];
    let mut m = sink;
    let mut sum = 1.0f32;
    let mut acc = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut c0 = lo;
    while c0 < ncell {
        let cell = c0 + i;
        let mut sc = -3.0e38f32;
        if cell < ncell {
            let row = (cell * kvs + kvh * pc.hd) as usize;
            let mut a = 0.0f32;
            let mut d = 0u32;
            while d < pc.hd {
                a += qs[d as usize] * kc[row + d as usize];
                d += 1;
            }
            sc = a * f32::from_bits(pc.scale);
        }
        red[i as usize] = sc;
        barrier_wg();
        let mut k = 128u32;
        while k > 0 {
            if i < k {
                let a = red[i as usize];
                let b = red[(i + k) as usize];
                red[i as usize] = if b > a { b } else { a };
            }
            barrier_wg();
            k >>= 1;
        }
        let mx = if red[0] > m { red[0] } else { m };
        barrier_wg();
        let e = if cell < ncell {
            (sc - mx).exp()
        } else {
            0.0
        };
        pr[i as usize] = e;
        red[i as usize] = e;
        barrier_wg();
        let mut k = 128u32;
        while k > 0 {
            if i < k {
                red[i as usize] = red[i as usize] + red[(i + k) as usize];
            }
            barrier_wg();
            k >>= 1;
        }
        let resc = (m - mx).exp();
        sum = sum * resc + red[0];
        acc *= resc;
        acc2 *= resc;
        if i < pc.hd {
            let n = if ncell - c0 < 256 { ncell - c0 } else { 256 };
            let mut j = 0u32;
            while j < n {
                acc += pr[j as usize] * vc[((c0 + j) * kvs + kvh * pc.hd + i) as usize];
                j += 1;
            }
        }
        if i2 < pc.hd {
            let n = if ncell - c0 < 256 { ncell - c0 } else { 256 };
            let mut j = 0u32;
            while j < n {
                acc2 += pr[j as usize] * vc[((c0 + j) * kvs + kvh * pc.hd + i2) as usize];
                j += 1;
            }
        }
        m = mx;
        barrier_wg();
        c0 += 256;
    }
    if i < pc.hd {
        out[(qb + i) as usize] = acc / sum;
    }
    if i2 < pc.hd {
        out[(qb + i2) as usize] = acc2 / sum;
    }
}

/// GQA-grouped one-wave online-softmax attention with a sink and optional sliding window, for head width `<= 64`
/// and GQA group `<= 8`: one 256-thread workgroup per (KV head, token), one 32-lane subgroup per query head sharing
/// that KV head (unused subgroups return when the group is smaller). Each lane owns dims `lane` and `lane + 32`
/// (index clamped to 0 for lanes past a narrower head, whose query is zero), the score dot is reduced with unrolled
/// subgroup shuffles, and unchecked buffer accesses keep the cell loop branch-light; there is no shared memory or
/// barrier. Same parameters/bindings as [`attention_sink_window`], launched with subgroup size 32 and grid
/// `[n_kv, T, 1]`.
#[spirv(compute(threads(256)))]
pub fn attention_sink_window_fast(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &AttnPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sinks: &[f32],
) {
    use spirv_std::arch::IndexUnchecked;

    let tid = lid.x;
    let sub = tid >> 5u32;
    let lane = tid & 31u32;
    let group = pc.n_head / pc.n_kv;
    if sub >= group {
        return;
    }
    let kvh = wg.x;
    let h = kvh * group + sub;
    let tok = wg.y;
    let ncell = pc.pos0 + tok + 1;
    let lo = if pc.window > 0 && ncell > pc.window {
        ncell - pc.window
    } else {
        0
    };
    let qb = ((tok * pc.n_head + h) * pc.hd) as usize;
    let kvs = (pc.n_kv * pc.hd) as usize;
    let hd = pc.hd as usize;
    let d0 = lane as usize;
    let d1 = d0 + 32;
    let i0 = if d0 < hd { d0 } else { 0 };
    let i1 = if d1 < hd { d1 } else { 0 };
    let q0 = if d0 < hd {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe { *q.index_unchecked(qb + i0) }
    } else {
        0.0
    };
    let q1 = if d1 < hd {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe { *q.index_unchecked(qb + i1) }
    } else {
        0.0
    };
    let scale = f32::from_bits(pc.scale);
    let q0 = q0 * scale;
    let q1 = q1 * scale;
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
    let mut m = unsafe { *sinks.index_unchecked(h as usize) };
    let mut sum = 1.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let base = kvh as usize * hd;
    let mut row = lo as usize * kvs + base;
    let row_end = ncell as usize * kvs + base;
    while row < row_end {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let k0 = unsafe { *kc.index_unchecked(row + i0) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let k1 = unsafe { *kc.index_unchecked(row + i1) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v0 = unsafe { *vc.index_unchecked(row + i0) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v1 = unsafe { *vc.index_unchecked(row + i1) };
        let mut a = q0 * k0 + q1 * k1;
        a += spirv_std::arch::subgroup_shuffle_xor(a, 16);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 8);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 4);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 2);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 1);
        let sc = a;
        if sc > m {
            let corr = (m - sc).exp();
            sum = sum * corr + 1.0;
            acc0 = acc0 * corr + v0;
            acc1 = acc1 * corr + v1;
            m = sc;
        } else {
            let w = (sc - m).exp();
            sum += w;
            acc0 += w * v0;
            acc1 += w * v1;
        }
        row += kvs;
    }
    if d0 < hd {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *out.index_unchecked_mut(qb + i0) = acc0 / sum;
        }
    }
    if d1 < hd {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *out.index_unchecked_mut(qb + i1) = acc1 / sum;
        }
    }
}

/// Split-cell online-softmax attention with a sink and optional sliding window for single-token decode, head width
/// `<= 64`: one 256-thread workgroup (eight 32-lane subgroups) per (head, token), each subgroup owns dims `lane` and
/// `lane + 32` of a strided slice of cells, runs its own online softmax with unrolled subgroup-shuffle score
/// reduction and checks-free buffer loads, then the eight partial softmaxes are merged in shared memory. Same
/// parameters/bindings as [`attention_sink_window`], launched with subgroup size 32 and grid `[n_head, 1, 1]`.
#[spirv(compute(threads(256)))]
pub fn attention_sink_window_split(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &AttnPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sinks: &[f32],
    #[spirv(workgroup)] part_m: &mut [f32; 8],
    #[spirv(workgroup)] part_s: &mut [f32; 8],
    #[spirv(workgroup)] part_a: &mut [f32; 512],
    #[spirv(workgroup)] scales: &mut [f32; 8],
    #[spirv(workgroup)] total_s: &mut [f32; 1],
) {
    use spirv_std::arch::IndexUnchecked;

    let tid = lid.x;
    let sub = (tid >> 5u32) as usize;
    let lane = tid & 31u32;
    let lanei = lane as usize;
    let h = wg.x;
    let kvh = h / (pc.n_head / pc.n_kv);
    let ncell = pc.pos0 + wg.y + 1;
    let lo = if pc.window > 0 && ncell > pc.window {
        ncell - pc.window
    } else {
        0
    };
    let qb = h as usize * pc.hd as usize;
    let kvs = (pc.n_kv * pc.hd) as usize;
    let hd = pc.hd as usize;
    let d0 = lanei;
    let d1 = lanei + 32;
    let i0 = if d0 < hd { d0 } else { 0 };
    let i1 = if d1 < hd { d1 } else { 0 };
    let q0 = if d0 < hd {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe { *q.index_unchecked(qb + i0) }
    } else {
        0.0
    };
    let q1 = if d1 < hd {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe { *q.index_unchecked(qb + i1) }
    } else {
        0.0
    };
    let scale = f32::from_bits(pc.scale);
    let q0 = q0 * scale;
    let q1 = q1 * scale;
    let mut m = -3.0e38f32;
    let mut sum = 0.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let base = kvh as usize * hd;
    let step = 8 * kvs;
    let mut row = (lo as usize + sub) * kvs + base;
    let row_end = ncell as usize * kvs + base;
    while row < row_end {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let k0 = unsafe { *kc.index_unchecked(row + i0) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let k1 = unsafe { *kc.index_unchecked(row + i1) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v0 = unsafe { *vc.index_unchecked(row + i0) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v1 = unsafe { *vc.index_unchecked(row + i1) };
        let mut a = q0 * k0 + q1 * k1;
        a += spirv_std::arch::subgroup_shuffle_xor(a, 16);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 8);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 4);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 2);
        a += spirv_std::arch::subgroup_shuffle_xor(a, 1);
        let sc = a;
        if sc > m {
            let corr = (m - sc).exp();
            sum = sum * corr + 1.0;
            acc0 = acc0 * corr + v0;
            acc1 = acc1 * corr + v1;
            m = sc;
        } else {
            let w = (sc - m).exp();
            sum += w;
            acc0 += w * v0;
            acc1 += w * v1;
        }
        row += step;
    }
    if lane == 0 {
        part_m[sub] = m;
        part_s[sub] = sum;
    }
    part_a[sub * 64 + lanei] = acc0;
    part_a[sub * 64 + 32 + lanei] = acc1;
    barrier_wg();
    if tid == 0 {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let sink = unsafe { *sinks.index_unchecked(h as usize) };
        let mut mm = sink;
        let mut i = 0usize;
        while i < 8 {
            let v = part_m[i];
            if v > mm {
                mm = v;
            }
            i += 1;
        }
        let mut tot = (sink - mm).exp();
        let mut i = 0usize;
        while i < 8 {
            let sc = (part_m[i] - mm).exp();
            scales[i] = sc;
            tot += part_s[i] * sc;
            i += 1;
        }
        total_s[0] = tot;
    }
    barrier_wg();
    if sub == 0 {
        let inv = 1.0 / total_s[0];
        if d0 < hd {
            let mut a = 0.0f32;
            let mut i = 0usize;
            while i < 8 {
                a += part_a[i * 64 + d0] * scales[i];
                i += 1;
            }
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            unsafe {
                *out.index_unchecked_mut(qb + d0) = a * inv;
            }
        }
        if d1 < hd {
            let mut a = 0.0f32;
            let mut i = 0usize;
            while i < 8 {
                a += part_a[i * 64 + d1] * scales[i];
                i += 1;
            }
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            unsafe {
                *out.index_unchecked_mut(qb + d1) = a * inv;
            }
        }
    }
}

/// `swiglu_oai` parameters (4 words).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SwiPc {
    /// Number of value pairs.
    pub n: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

/// ggml `swiglu_oai`: `x = min(gate, 7)`, `y = clamp(up, -7, 7)`, `out = x * sigmoid(1.702 x) * (y + 1)`.
#[spirv(compute(threads(64)))]
pub fn swiglu_oai(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &SwiPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
) {
    let i = id.x;
    if i >= pc.n {
        return;
    }
    let g = gate[i as usize];
    let x = if g < 7.0 { g } else { 7.0 };
    let u = up[i as usize];
    let y = if u < -7.0 {
        -7.0
    } else if u > 7.0 {
        7.0
    } else {
        u
    };
    let glu = x / (1.0 + (1.702f32 * (-x)).exp());
    out[i as usize] = glu * (y + 1.0);
}

/// `expert_bias_ids` parameters (4 words).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BiasIdsPc {
    /// Row width of one slot.
    pub rows: u32,
    /// Slots (`k`).
    pub k: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
}

/// Adds one expert's bias to every slot row: `x[s*rows + r] += bias[ids[s] * rows + r]`.
#[spirv(compute(threads(64)))]
pub fn expert_bias_ids(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &BiasIdsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ids: &[u32],
) {
    let i = id.x;
    let total = pc.rows * pc.k;
    if i >= total {
        return;
    }
    let s = (i / pc.rows) as usize;
    let r = i % pc.rows;
    let e = ids[s];
    x[i as usize] += bias[(e * pc.rows + r) as usize];
}
