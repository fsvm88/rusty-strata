//! Single-token GQA attention over the f32 KV cache with the QSA cell mask (port of `strata-gpu/shaders/attention_decode.wgsl`,
//! spec S19-R007/R112): one workgroup per query head, scores/weights in `sc[h * max_ctx + j]`, dense when `ratio == 0`.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `attention_decode` parameters (doubles as the token uniform: `pos`, `n_cells`).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct DecodePc {
    /// Query heads.
    pub n_head: u32,
    /// KV heads.
    pub n_kv: u32,
    /// Head dimension.
    pub hd: u32,
    /// KV cache capacity in cells.
    pub max_ctx: u32,
    /// `1 / sqrt(hd)`.
    pub scale: f32,
    /// Cells per indexer block; 0 = dense.
    pub ratio: u32,
    /// Fully attended blocks have rank below this.
    pub whole: u32,
    /// The block of rank `whole` contributes its first `rest` cells.
    pub rest: u32,
    /// Cells from here on are the incomplete tail (always attended).
    pub tail_start: u32,
    /// Token position.
    pub pos: u32,
    /// Number of cells to attend, `pos + 1`.
    pub n_cells: u32,
    /// Number of ranks in the rank buffer.
    pub n_rank: u32,
}

fn sync_all() {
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

fn exp_ggml(x: f32) -> f32 {
    let n = (x * 1.442_695_0).round();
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

fn attends(pc: &DecodePc, rank: &[u32], j: u32) -> bool {
    if pc.ratio == 0 {
        return true;
    }
    if j >= pc.tail_start {
        return true;
    }
    let b = j / pc.ratio;
    if b >= pc.n_rank {
        return true;
    }
    let r = rank[b as usize];
    if r < pc.whole {
        return true;
    }
    r == pc.whole && (j % pc.ratio) < pc.rest
}

/// Decode attention: one workgroup of 256 per query head.
#[spirv(compute(threads(256)))]
pub fn attention_decode(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &DecodePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rank: &[u32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let t = lid.x;
    let group = pc.n_head / pc.n_kv;
    let kvh = h / group;
    let n = pc.n_cells;
    let qbase = h * pc.hd;
    let sbase = h * pc.max_ctx;
    let kvstride = pc.n_kv * pc.hd;

    let mut mx = -3.0e38f32;
    let mut j = t;
    while j < n {
        if attends(pc, rank, j) {
            let kb = (j * kvstride + kvh * pc.hd) as usize;
            let mut dotv = 0.0f32;
            let mut d = 0u32;
            while d < pc.hd {
                dotv += q[(qbase + d) as usize] * kc[kb + d as usize];
                d += 1;
            }
            let s = dotv * pc.scale;
            sc[(sbase + j) as usize] = s;
            mx = mx.max(s);
        }
        j += 256;
    }
    red[t as usize] = mx;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            let a = red[t as usize];
            let b = red[(t + k) as usize];
            red[t as usize] = a.max(b);
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let m = red[0];
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();

    let mut sum = 0.0f32;
    let mut j = t;
    while j < n {
        if attends(pc, rank, j) {
            let e = exp_ggml(sc[(sbase + j) as usize] - m);
            sc[(sbase + j) as usize] = e;
            sum += e;
        }
        j += 256;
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
    let inv = 1.0f32 / red[0];
    sync_all();

    let mut d = t;
    while d < pc.hd {
        let mut acc = 0.0f32;
        let mut j = 0u32;
        while j < n {
            if attends(pc, rank, j) {
                acc += sc[(sbase + j) as usize] * vc[(j * kvstride + kvh * pc.hd + d) as usize];
            }
            j += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}

/// Batched dense prompt attention over the f32 KV cache: one workgroup of 256 per (query head, batch row), grid
/// `[n_head, rows, 1]`. The bindings `q` and `out` start at the first row of the batch (`[rows][n_head * hd]`), `sc`
/// is larger than one token: scores/weights of (row, head) live at `[(row * n_head + h) * pc.max_ctx + j]`.
/// `pc.pos` is the position of the batch's first row, so row `r` attends cells `0..=pc.pos + r` with the same
/// arithmetic and order as `attention_decode` called for each token.
#[spirv(compute(threads(256)))]
pub fn attention_rows(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &DecodePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] _rank: &[u32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let row = wg.y;
    let t = lid.x;
    let group = pc.n_head / pc.n_kv;
    let kvh = h / group;
    let n = pc.pos + row + 1;
    let qbase = (row * pc.n_head + h) * pc.hd;
    let sbase = (row * pc.n_head + h) * pc.max_ctx;
    let kvstride = pc.n_kv * pc.hd;

    let mut mx = -3.0e38f32;
    let mut j = t;
    while j < n {
        let kb = (j * kvstride + kvh * pc.hd) as usize;
        let mut dotv = 0.0f32;
        let mut d = 0u32;
        while d < pc.hd {
            dotv += q[(qbase + d) as usize] * kc[kb + d as usize];
            d += 1;
        }
        let s = dotv * pc.scale;
        sc[(sbase + j) as usize] = s;
        mx = mx.max(s);
        j += 256;
    }
    red[t as usize] = mx;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            let a = red[t as usize];
            let b = red[(t + k) as usize];
            red[t as usize] = a.max(b);
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let m = red[0];
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();

    let mut sum = 0.0f32;
    let mut j = t;
    while j < n {
        let e = exp_ggml(sc[(sbase + j) as usize] - m);
        sc[(sbase + j) as usize] = e;
        sum += e;
        j += 256;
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
    let inv = 1.0f32 / red[0];
    sync_all();

    let mut d = t;
    while d < pc.hd {
        let mut acc = 0.0f32;
        let mut j = 0u32;
        while j < n {
            acc += sc[(sbase + j) as usize] * vc[(j * kvstride + kvh * pc.hd + d) as usize];
            j += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}

/// Split-KV decode attention parameters, 56 bytes (the first 12 words are [`DecodePc`], then splits and padding).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SplitPc {
    /// Query heads.
    pub n_head: u32,
    /// KV heads.
    pub n_kv: u32,
    /// Head dimension.
    pub hd: u32,
    /// KV cache capacity in cells.
    pub max_ctx: u32,
    /// `1 / sqrt(hd)`.
    pub scale: f32,
    /// Cells per indexer block; 0 = dense.
    pub ratio: u32,
    /// Fully attended blocks have rank below this.
    pub whole: u32,
    /// The block of rank `whole` contributes its first `rest` cells.
    pub rest: u32,
    /// Cells from here on are the incomplete tail.
    pub tail_start: u32,
    /// Token position.
    pub pos: u32,
    /// Number of cells to attend.
    pub n_cells: u32,
    /// Number of ranks in the rank buffer.
    pub n_rank: u32,
    /// Number of KV splits.
    pub splits: u32,
    /// Padding.
    pub _p: u32,
}

/// Split-KV partial attention: one workgroup of 256 per (query head, split), grid `[n_head, splits, 1]`. Split `s`
/// scores cells `start..end` into the head's score scratch `sc[h * max_ctx + j]`, reduces the split's max and sum, and
/// writes `[m, l, acc[hd]]` at `part[(h * splits + s) * (hd + 2)]`.
#[spirv(compute(threads(256)))]
pub fn attention_decode_part(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &SplitPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] part: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rank: &[u32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let sp = wg.y;
    let t = lid.x;
    let group = pc.n_head / pc.n_kv;
    let kvh = h / group;
    let start = (pc.n_cells * sp) / pc.splits;
    let end = (pc.n_cells * (sp + 1)) / pc.splits;
    let qbase = h * pc.hd;
    let sbase = h * pc.max_ctx;
    let kvstride = pc.n_kv * pc.hd;
    let dec = DecodePc {
        n_head: pc.n_head,
        n_kv: pc.n_kv,
        hd: pc.hd,
        max_ctx: pc.max_ctx,
        scale: pc.scale,
        ratio: pc.ratio,
        whole: pc.whole,
        rest: pc.rest,
        tail_start: pc.tail_start,
        pos: pc.pos,
        n_cells: pc.n_cells,
        n_rank: pc.n_rank,
    };
    let mut mx = -3.0e38f32;
    let mut j = start + t;
    while j < end {
        if attends(&dec, rank, j) {
            let kb = (j * kvstride + kvh * pc.hd) as usize;
            let mut dotv = 0.0f32;
            let mut d = 0u32;
            while d < pc.hd {
                dotv += q[(qbase + d) as usize] * kc[kb + d as usize];
                d += 1;
            }
            let s = dotv * pc.scale;
            sc[(sbase + j) as usize] = s;
            mx = mx.max(s);
        }
        j += 256;
    }
    red[t as usize] = mx;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            let a = red[t as usize];
            let b = red[(t + k) as usize];
            red[t as usize] = a.max(b);
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let m = red[0];
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();

    let mut sum = 0.0f32;
    let mut j = start + t;
    while j < end {
        if attends(&dec, rank, j) {
            let e = exp_ggml(sc[(sbase + j) as usize] - m);
            sc[(sbase + j) as usize] = e;
            sum += e;
        }
        j += 256;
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
    let l = red[0];
    sync_all();
    let pbase = ((h * pc.splits + sp) * (pc.hd + 2)) as usize;
    if t == 0 {
        part[pbase] = m;
        part[pbase + 1] = l;
    }
    let mut d = t;
    while d < pc.hd {
        let mut acc = 0.0f32;
        let mut j = start;
        while j < end {
            if attends(&dec, rank, j) {
                acc += sc[(sbase + j) as usize]
                    * vc[(j * kvstride + kvh * pc.hd + d) as usize];
            }
            j += 1;
        }
        part[pbase + 2 + d as usize] = acc;
        d += 256;
    }
}

/// Merge split-KV partials: one workgroup of 256 per query head, grid `[n_head, 1, 1]`. Reweights each split's
/// numerator and denominator by `exp(m_s - m_max)` and writes `out[h * hd + d] = acc / l`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MergePc {
    /// Query heads.
    pub n_head: u32,
    /// Head dimension.
    pub hd: u32,
    /// Number of splits.
    pub splits: u32,
    /// Padding.
    pub _p: u32,
}

#[spirv(compute(threads(256)))]
pub fn attention_merge(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &MergePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] part: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
) {
    let h = wg.x;
    let stride = (h * pc.splits) * (pc.hd + 2);
    let mut m = -3.0e38f32;
    let mut s = 0u32;
    while s < pc.splits {
        m = m.max(part[(stride + s * (pc.hd + 2)) as usize]);
        s += 1;
    }
    let mut l = 0.0f32;
    let mut s = 0u32;
    while s < pc.splits {
        let pbase = (stride + s * (pc.hd + 2)) as usize;
        l += exp_ggml(part[pbase] - m) * part[pbase + 1];
        s += 1;
    }
    let inv = 1.0f32 / l;
    let mut d = lid.x;
    while d < pc.hd {
        let mut acc = 0.0f32;
        let mut s = 0u32;
        while s < pc.splits {
            let pbase = (stride + s * (pc.hd + 2)) as usize;
            let w = exp_ggml(part[pbase] - m);
            acc += w * part[pbase + 2 + d as usize];
            s += 1;
        }
        out[(h * pc.hd + d) as usize] = acc * inv;
        d += 256;
    }
}
