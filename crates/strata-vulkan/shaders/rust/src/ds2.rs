//! `deepseek2` / `deepseek32` device MLA attention kernels (queue item 10 follow-up): latent cache write (RMS norm +
//! interleaved rope), query preparation, per-head unabsorbed/absorbed matrix products over f32 per-head weights,
//! split score -> softmax -> latent-value attention over the latent cache. The host keeps the exact path as fallback;
//! these kernels use the same formulas with f32 arithmetic and 2e-4-level reduction-order differences.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use spirv_std::arch::IndexUnchecked;

fn shuffle_add(mut a: f32) -> f32 {
    a += spirv_std::arch::subgroup_shuffle_xor(a, 16);
    a += spirv_std::arch::subgroup_shuffle_xor(a, 8);
    a += spirv_std::arch::subgroup_shuffle_xor(a, 4);
    a += spirv_std::arch::subgroup_shuffle_xor(a, 2);
    a += spirv_std::arch::subgroup_shuffle_xor(a, 1);
    a
}

fn shuffle_max(mut a: f32) -> f32 {
    let b = spirv_std::arch::subgroup_shuffle_xor(a, 16);
    if b > a {
        a = b;
    }
    let b = spirv_std::arch::subgroup_shuffle_xor(a, 8);
    if b > a {
        a = b;
    }
    let b = spirv_std::arch::subgroup_shuffle_xor(a, 4);
    if b > a {
        a = b;
    }
    let b = spirv_std::arch::subgroup_shuffle_xor(a, 2);
    if b > a {
        a = b;
    }
    let b = spirv_std::arch::subgroup_shuffle_xor(a, 1);
    if b > a {
        a = b;
    }
    a
}

/// `cache_rows` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CachePc {
    /// Latent width (`kv_lora`).
    pub kl: u32,
    /// Rope width.
    pub rp: u32,
    /// Raw `kv` row stride (`kl + rp`).
    pub kvdim: u32,
    /// Cache row stride (`kl + rp`).
    pub w: u32,
    /// First position of the chunk.
    pub pos0: u32,
    /// RMS epsilon.
    pub eps: f32,
}

/// Write `t` latent cache rows: RMS-normalise `kv[..kl]` with `norm` and append the rotated interleaved rope part from
/// `table[t][rp]` to `kc[(pos0 + t) * w ..]`. Grid `[t, 1, 1]`, 256 threads.
#[spirv(compute(threads(256)))]
pub fn cache_rows(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &CachePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] kv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] table: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] kc: &mut [f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let tok = wg.x as usize;
    let tid = lid.x;
    let kl = pc.kl as usize;
    let rp = pc.rp as usize;
    let kvdim = pc.kvdim as usize;
    let w = pc.w as usize;
    let kbase = tok * kvdim;
    let mut s = 0.0f32;
    let mut i = tid as usize;
    while i < kl {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v = unsafe { *kv.index_unchecked(kbase + i) };
        s += v * v;
        i += 256;
    }
    red[tid as usize] = s;
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if tid < k {
            let a = red[tid as usize];
            let b = red[(tid + k) as usize];
            red[tid as usize] = a + b;
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    let scale = 1.0f32 / (red[0] / pc.kl as f32 + pc.eps).sqrt();
    let cbase = (pc.pos0 as usize + tok) * w;
    let mut i = tid as usize;
    while i < kl {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v = unsafe { *kv.index_unchecked(kbase + i) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let g = unsafe { *norm.index_unchecked(i) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *kc.index_unchecked_mut(cbase + i) = (v * scale) * g;
        }
        i += 256;
    }
    let half = rp / 2;
    let tbase = tok * rp;
    let mut p = tid as usize;
    while p < half {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let c = unsafe { *table.index_unchecked(tbase + 2 * p) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let s = unsafe { *table.index_unchecked(tbase + 2 * p + 1) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let x0 = unsafe { *kv.index_unchecked(kbase + kl + 2 * p) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let x1 = unsafe { *kv.index_unchecked(kbase + kl + 2 * p + 1) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *kc.index_unchecked_mut(cbase + kl + 2 * p) = x0.mul_add(c, -(x1 * s));
            *kc.index_unchecked_mut(cbase + kl + 2 * p + 1) = x0.mul_add(s, x1 * c);
        }
        p += 256;
    }
}

/// `prepare_q` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct QPc {
    /// Query heads.
    pub nh: u32,
    /// Nope width.
    pub nope: u32,
    /// Rope width.
    pub rp: u32,
    /// Raw query row stride (`nope + rp`).
    pub kd: u32,
}

/// Split raw `q[t][nh][kd]` into contiguous `qn[t * nh][nope]` and rope-rotated `qpe[t * nh][rp]`. Grid `[t * nh, 1, 1]`,
/// 256 threads.
#[spirv(compute(threads(256)))]
pub fn prepare_q(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &QPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] qn: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] qpe: &mut [f32],
) {
    let pair = wg.x as usize;
    let nh = pc.nh as usize;
    let tok = pair / nh;
    let nope = pc.nope as usize;
    let rp = pc.rp as usize;
    let kd = pc.kd as usize;
    let qbase = pair * kd;
    let nbase = pair * nope;
    let pbase = pair * rp;
    let tbase = tok * rp;
    let mut i = lid.x as usize;
    while i < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *qn.index_unchecked_mut(nbase + i) = *q.index_unchecked(qbase + i);
        }
        i += 256;
    }
    let half = rp / 2;
    let mut p = lid.x as usize;
    while p < half {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let c = unsafe { *table.index_unchecked(tbase + 2 * p) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let s = unsafe { *table.index_unchecked(tbase + 2 * p + 1) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let x0 = unsafe { *q.index_unchecked(qbase + nope + 2 * p) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let x1 = unsafe { *q.index_unchecked(qbase + nope + 2 * p + 1) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *qpe.index_unchecked_mut(pbase + 2 * p) = x0.mul_add(c, -(x1 * s));
            *qpe.index_unchecked_mut(pbase + 2 * p + 1) = x0.mul_add(s, x1 * c);
        }
        p += 256;
    }
}

/// `absorb` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct AbsPc {
    /// Query heads.
    pub nh: u32,
    /// Input width (`nope <= 128`).
    pub nope: u32,
    /// Output width (`kl <= 512`).
    pub kl: u32,
    /// Tokens in the chunk.
    pub t: u32,
}

/// Per-head absorbed query: `qa[t][nh][kl] = qn[t][nh][nope] * wk[nh][kl][nope]^T` over f32 weights. One 256-thread
/// workgroup computes eight output rows of one head; each 32-lane subgroup owns one row, loads its weight row once and
/// loops the tokens. Grid `[ceil(kl / 8), nh, 1]`, subgroup size 32.
#[spirv(compute(threads(256)))]
pub fn absorb(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &AbsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qn: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] wk: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] qa: &mut [f32],
) {
    let tid = lid.x;
    let sub = (tid >> 5u32) as usize;
    let lane = tid & 31u32;
    let row = wg.x as usize * 8 + sub;
    let head = wg.y as usize;
    let kl = pc.kl as usize;
    if row >= kl {
        return;
    }
    let nh = pc.nh as usize;
    let nope = pc.nope as usize;
    let kbase = (head * kl + row) * nope;
    let c0 = lane as usize;
    let c1 = c0 + 32;
    let c2 = c0 + 64;
    let c3 = c0 + 96;
    let mut w0 = 0.0f32;
    let mut w1 = 0.0f32;
    let mut w2 = 0.0f32;
    let mut w3 = 0.0f32;
    if c0 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        w0 = unsafe { *wk.index_unchecked(kbase + c0) };
    }
    if c1 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        w1 = unsafe { *wk.index_unchecked(kbase + c1) };
    }
    if c2 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        w2 = unsafe { *wk.index_unchecked(kbase + c2) };
    }
    if c3 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        w3 = unsafe { *wk.index_unchecked(kbase + c3) };
    }
    let mut tok = 0u32;
    while tok < pc.t {
        let pair = tok as usize * nh + head;
        let xbase = pair * nope;
        let mut dot = 0.0f32;
        if c0 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            dot += w0 * unsafe { *qn.index_unchecked(xbase + c0) };
        }
        if c1 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            dot += w1 * unsafe { *qn.index_unchecked(xbase + c1) };
        }
        if c2 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            dot += w2 * unsafe { *qn.index_unchecked(xbase + c2) };
        }
        if c3 < nope {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            dot += w3 * unsafe { *qn.index_unchecked(xbase + c3) };
        }
        let dot = shuffle_add(dot);
        if lane == 0 {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            unsafe {
                *qa.index_unchecked_mut(pair * kl + row) = dot;
            }
        }
        tok += 1;
    }
}

/// `expand` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ExpPc {
    /// Query heads.
    pub nh: u32,
    /// Input width (`kl <= 512`).
    pub kl: u32,
    /// Output width.
    pub vd: u32,
    /// Tokens in the chunk.
    pub t: u32,
}

/// Per-head value expansion: `att[t][nh][vd] = lat[t][nh][kl] * wv[nh][vd][kl]^T` over f32 weights. One 256-thread
/// workgroup handles eight output rows of one head, staging the eight weight rows into shared memory once and looping
/// the tokens. Grid `[ceil(vd / 8), nh, 1]`, subgroup size 32.
#[spirv(compute(threads(256)))]
pub fn expand(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &ExpPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lat: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] wv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] att: &mut [f32],
    #[spirv(workgroup)] ws: &mut [f32; 4096],
) {
    let tid = lid.x;
    let row0 = wg.x as usize * 8;
    let head = wg.y as usize;
    let kl = pc.kl as usize;
    let vd = pc.vd as usize;
    let wbase = head * vd * kl;
    let mut idx = tid as usize;
    while idx < 4096 {
        let r = idx / 512;
        let c = idx % 512;
        let row = row0 + r;
        let mut v = 0.0f32;
        if row < vd && c < kl {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            v = unsafe { *wv.index_unchecked(wbase + row * kl + c) };
        }
        ws[idx] = v;
        idx += 256;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let sub = (tid >> 5u32) as usize;
    let lane = tid & 31u32;
    let row = row0 + sub;
    if row >= vd {
        return;
    }
    let nh = pc.nh as usize;
    let wsbase = sub * 512;
    let mut tok = 0u32;
    while tok < pc.t {
        let pair = tok as usize * nh + head;
        let xbase = pair * kl;
        let mut dot = 0.0f32;
        let mut c = lane as usize;
        while c < kl {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            dot += ws[wsbase + c] * unsafe { *lat.index_unchecked(xbase + c) };
            c += 32;
        }
        let dot = shuffle_add(dot);
        if lane == 0 {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            unsafe {
                *att.index_unchecked_mut(pair * vd + row) = dot;
            }
        }
        tok += 1;
    }
}

/// `attention_score` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScorePc {
    /// Query heads.
    pub nh: u32,
    /// Latent width.
    pub kl: u32,
    /// Rope width.
    pub rp: u32,
    /// Cache row width (`kl + rp <= 576`).
    pub w: u32,
    /// Tokens in the chunk.
    pub t: u32,
    /// First position of the chunk.
    pub pos0: u32,
    /// Score row stride (`max_ctx`).
    pub nmax: u32,
    /// Attention scale.
    pub scale: f32,
    /// Cell blocks per pair (grid y); 1 for full-row chunks, >1 splits long decode rows over more workgroups.
    pub n_blocks: u32,
}

/// Score pass: for each `(token, head)` pair, accumulate absorbed-query + rope-query dot products over the visible latent
/// cache cells into `scores[pair][nmax]`. One 256-thread workgroup (eight 32-lane subgroups) per pair stages the query
/// vector once in shared memory; the subgroups split the cells with an unrolled subgroup shuffle reduction. Grid
/// `[t * nh, 1, 1]`, subgroup size 32.
#[spirv(compute(threads(256)))]
pub fn attention_score(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &ScorePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] qpe: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scores: &mut [f32],
    #[spirv(workgroup)] qs: &mut [f32; 576],
) {
    let pair = wg.x as usize;
    let tid = lid.x;
    let sub = (tid >> 5u32) as usize;
    let lane = tid & 31u32;
    let lanei = lane as usize;
    let nh = pc.nh as usize;
    let kl = pc.kl as usize;
    let rp = pc.rp as usize;
    let w = pc.w as usize;
    let tok = pair / nh;
    let n = pc.pos0 as usize + tok + 1;
    let mut i = tid as usize;
    while i < kl {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        qs[i] = unsafe { *qa.index_unchecked(pair * kl + i) };
        i += 256;
    }
    let mut i = tid as usize;
    while i < rp {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        qs[kl + i] = unsafe { *qpe.index_unchecked(pair * rp + i) };
        i += 256;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let sbase = pair * pc.nmax as usize;
    let nb = pc.n_blocks as usize;
    let per = n.div_ceil(nb.max(1));
    let start = wg.y as usize * per;
    let end = (start + per).min(n);
    let mut cell = start + sub;
    while cell < end {
        let row = cell * w;
        let mut a = 0.0f32;
        let mut d = lanei;
        while d < w {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            a += qs[d] * unsafe { *kc.index_unchecked(row + d) };
            d += 32;
        }
        let a = shuffle_add(a);
        if lane == 0 {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            unsafe {
                *scores.index_unchecked_mut(sbase + cell) = a * pc.scale;
            }
        }
        cell += 8;
    }
}

/// `attention_softmax` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SmPc {
    /// Query heads.
    pub nh: u32,
    /// First position of the chunk.
    pub pos0: u32,
    /// Score row stride (`max_ctx`).
    pub nmax: u32,
}

/// Softmax pass over one visible score row per pair, in place in `scores[pair][nmax]`. One 256-thread workgroup
/// per pair, 256-thread strided passes and shared partial max/sum reductions. Grid `[t * nh, 1, 1]`, subgroup size 32.
#[spirv(compute(threads(256)))]
pub fn attention_softmax(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &SmPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scores: &mut [f32],
    #[spirv(workgroup)] part_m: &mut [f32; 8],
    #[spirv(workgroup)] part_s: &mut [f32; 8],
    #[spirv(workgroup)] total_m: &mut [f32; 1],
    #[spirv(workgroup)] total_inv: &mut [f32; 1],
) {
    let pair = wg.x as usize;
    let tid = lid.x;
    let tidi = tid as usize;
    let sub = (tid >> 5u32) as usize;
    let lane = tid & 31u32;
    let nh = pc.nh as usize;
    let tok = pair / nh;
    let n = pc.pos0 as usize + tok + 1;
    let sbase = pair * pc.nmax as usize;
    let mut mx = -3.0e38f32;
    let mut c = tidi;
    while c < n {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v = unsafe { *scores.index_unchecked(sbase + c) };
        if v > mx {
            mx = v;
        }
        c += 256;
    }
    let mx = shuffle_max(mx);
    if lane == 0 {
        part_m[sub] = mx;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    if tid == 0 {
        let mut mm = part_m[0];
        let mut i = 1usize;
        while i < 8 {
            let v = part_m[i];
            if v > mm {
                mm = v;
            }
            i += 1;
        }
        total_m[0] = mm;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mm = total_m[0];
    let mut sum = 0.0f32;
    let mut c = tidi;
    while c < n {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let e = (unsafe { *scores.index_unchecked(sbase + c) } - mm).exp();
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *scores.index_unchecked_mut(sbase + c) = e;
        }
        sum += e;
        c += 256;
    }
    let sum = shuffle_add(sum);
    if lane == 0 {
        part_s[sub] = sum;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    if tid == 0 {
        let mut tot = part_s[0];
        let mut i = 1usize;
        while i < 8 {
            tot += part_s[i];
            i += 1;
        }
        total_inv[0] = 1.0 / tot;
    }
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let inv = total_inv[0];
    let mut c = tidi;
    while c < n {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        let v = unsafe { *scores.index_unchecked(sbase + c) };
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *scores.index_unchecked_mut(sbase + c) = v * inv;
        }
        c += 256;
    }
}

/// `attention_value` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ValPc {
    /// Query heads.
    pub nh: u32,
    /// Latent width.
    pub kl: u32,
    /// Cache row width.
    pub w: u32,
    /// First position of the chunk.
    pub pos0: u32,
    /// Score row stride (`max_ctx`).
    pub nmax: u32,
    /// Cell splits per pair (grid z); 1 writes `lat` directly.
    pub n_splits: u32,
}

/// Weighted latent sum pass: `lat[pair][d] = sum_c weight[pair][c] * kc[c][d]` over the visible cells (or a partial
/// sum into `lat_part[(pair * n_splits + split) * kl + d]` when `n_splits > 1`). One 256-thread workgroup covers 256
/// latent dims of one `(pair, split)`, threads mapped to dims so the cache reads are coalesced. Grid
/// `[ceil(kl / 256), pairs, n_splits]`.
#[spirv(compute(threads(256)))]
pub fn attention_value(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &ValPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scores: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lat: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] lat_part: &mut [f32],
) {
    let d = wg.x as usize * 256 + lid.x as usize;
    let kl = pc.kl as usize;
    if d >= kl {
        return;
    }
    let pair = wg.y as usize;
    let nh = pc.nh as usize;
    let tok = pair / nh;
    let n = pc.pos0 as usize + tok + 1;
    let w = pc.w as usize;
    let sbase = pair * pc.nmax as usize;
    let splits = pc.n_splits.max(1) as usize;
    let split = wg.z as usize;
    let per = n.div_ceil(splits);
    let c0 = split * per;
    let c1 = (c0 + per).min(n);
    let mut acc = 0.0f32;
    let mut c = c0;
    while c < c1 {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        acc += unsafe { *scores.index_unchecked(sbase + c) }
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
            * unsafe { *kc.index_unchecked(c * w + d) };
        c += 1;
    }
    if splits == 1 {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *lat.index_unchecked_mut(pair * kl + d) = acc;
        }
    } else {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        unsafe {
            *lat_part.index_unchecked_mut((pair * splits + split) * kl + d) = acc;
        }
    }
}

/// `attention_value_merge` parameters.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct MergePc {
    /// Latent width.
    pub kl: u32,
    /// Cell splits per pair.
    pub n_splits: u32,
}

/// Merge the per-split partial sums of decode attention into `lat[pair][d]`. Grid `[ceil(kl / 256), pairs, 1]`.
#[spirv(compute(threads(256)))]
pub fn attention_value_merge(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &MergePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lat_part: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lat: &mut [f32],
) {
    let d = wg.x as usize * 256 + lid.x as usize;
    let kl = pc.kl as usize;
    if d >= kl {
        return;
    }
    let pair = wg.y as usize;
    let splits = pc.n_splits.max(1) as usize;
    let mut acc = 0.0f32;
    let mut s = 0usize;
    while s < splits {
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
        acc += unsafe { *lat_part.index_unchecked((pair * splits + s) * kl + d) };
        s += 1;
    }
    // SAFETY: every index is bounded by the host-validated launch dimensions and buffer sizes.
    unsafe {
        *lat.index_unchecked_mut(pair * kl + d) = acc;
    }
}
