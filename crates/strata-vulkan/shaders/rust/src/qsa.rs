//! QSA indexer kernels of `qwen4exp` (ports of `strata-gpu/shaders/qsa_{key,score,rank}.wgsl`, spec S19-R110/R111):
//! block pooling + RMS norm + partial NEOX rope, block scores and total-order ranks. Push constants replace the wgpu
//! uniform buffers.
#![allow(
    clippy::missing_docs,
    reason = "kernel crate, documented in the module header"
)]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `qsa_key` parameters (WGSL `Params`, 32 bytes with padding).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct KeyPc {
    /// Indexer key length (values per key), at most 256.
    pub dim: u32,
    /// Cells per block.
    pub ratio: u32,
    /// The completing block's index.
    pub block: u32,
    /// Rotated dimensions per key (even, at most `dim`).
    pub n_rot: u32,
    /// RMS epsilon.
    pub eps: f32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

/// `qsa_score` parameters (WGSL `Params`, 16 bytes with padding).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScorePc {
    /// Number of complete past blocks.
    pub n_blocks: u32,
    /// Number of query heads.
    pub n_head: u32,
    /// Indexer key length.
    pub dim: u32,
    /// Padding.
    pub _p0: u32,
}

/// `qsa_rank` parameters (WGSL `Params`, 16 bytes with padding).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RankPc {
    /// Number of blocks.
    pub n_blocks: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

/// Block key: the token completing `block` pools that block's raw indexer keys over `ratio` cells, RMS-normalises
/// the pooled vector with `gain` and rotates it with the partial NEOX rope at the block's first position
/// (`cs` supplies the cos/sin pairs), writing `pooled[block]`. One workgroup of 256 threads.
#[spirv(compute(threads(256)))]
pub fn qsa_key(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &KeyPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] raw: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gain: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pooled: &mut [f32],
    #[spirv(workgroup)] pv: &mut [f32; 256],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let t = lid.x;
    let live = t < pc.dim;
    // The block's raw keys, added in row order.
    let mut v = 0.0f32;
    if live {
        let first = pc.block * pc.ratio;
        let mut acc = raw[(first * pc.dim + t) as usize];
        let mut i = 1u32;
        while i < pc.ratio {
            acc += raw[((first + i) * pc.dim + t) as usize];
            i += 1;
        }
        v = acc * (1.0 / pc.ratio as f32);
        pv[t as usize] = v;
    }
    // Sum of squares over the pooled vector (f32 tree; inactive lanes contribute 0).
    red[t as usize] = if live { v * v } else { 0.0 };
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
    let mut k = 128u32;
    while k > 0 {
        if t < k {
            red[t as usize] += red[(t + k) as usize];
        }
        spirv_std::arch::workgroup_memory_barrier_with_group_sync();
        k >>= 1;
    }
    if !live {
        return;
    }
    let scale = 1.0f32 / (red[0] / pc.dim as f32 + pc.eps).sqrt();
    let n = (v * scale) * gain[t as usize];
    let mut out = n;
    let half = pc.n_rot / 2;
    if t < half {
        out = n * cs[(2 * t) as usize]
            - ((pv[(t + half) as usize] * scale) * gain[(t + half) as usize])
                * cs[(2 * t + 1) as usize];
    } else if t < pc.n_rot {
        let i = t - half;
        out = ((pv[i as usize] * scale) * gain[i as usize]) * cs[(2 * i + 1) as usize]
            + n * cs[(2 * i) as usize];
    }
    pooled[(pc.block * pc.dim + t) as usize] = out;
}

/// Block scores: one thread per complete past block, `sum over heads of relu(dot(q_head, pooled_block))` with the dot
/// in `strata_gguf::vecdot::dot_f32`'s order: 32-value groups into four eight-lane fused accumulators, the pairwise lane
/// reduction, then the 8-wide non-fused and scalar fused leftovers; heads are summed in order. 64 threads per
/// workgroup.
#[spirv(compute(threads(64)))]
pub fn qsa_score(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] pc: &ScorePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qn: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pooled: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scores: &mut [f32],
) {
    let b = gid.x;
    if b >= pc.n_blocks {
        return;
    }
    // This kernel is dispatched in 1-D (`groups.y = groups.z = 1`), so `gid.y` is 0. Kept as a runtime +0.0 it
    // is the addend of the non-fused leftover products, so the driver cannot fold them into the accumulator add
    // (SPIR-V allows contraction unless a result carries `NoContraction`, which rust-gpu cannot emit).
    let zero = gid.y as f32;
    let mut sum = 0.0f32;
    let mut h = 0u32;
    while h < pc.n_head {
        let qb = h * pc.dim;
        let kb = b * pc.dim;
        // Four eight-lane accumulators over whole 32-value groups (flat index j * 8 + l as acc[j][l]).
        let mut acc = [0.0f32; 32];
        let np = pc.dim & !31u32;
        let mut i = 0u32;
        while i < np {
            let mut k = 0u32;
            while k < 32 {
                let at = i + k;
                acc[k as usize] = qn[(qb + at) as usize]
                    .mul_add(pooled[(kb + at) as usize], acc[k as usize]);
                k += 1;
            }
            i += 32;
        }
        let mut r = [0.0f32; 8];
        let mut l = 0usize;
        while l < 8 {
            r[l] = (acc[l] + acc[16 + l]) + (acc[8 + l] + acc[24 + l]);
            l += 1;
        }
        let mut d = ((r[0] + r[4]) + (r[1] + r[5])) + ((r[2] + r[6]) + (r[3] + r[7]));
        let mut pos = np;
        while pos + 8 <= pc.dim {
            let mut j = 0u32;
            while j < 8 {
                let at = pos + j;
                let prod = qn[(qb + at) as usize]
                    .mul_add(pooled[(kb + at) as usize], zero);
                d += prod;
                j += 1;
            }
            pos += 8;
        }
        while pos < pc.dim {
            d = qn[(qb + pos) as usize].mul_add(pooled[(kb + pos) as usize], d);
            pos += 1;
        }
        let s = d.max(0.0);
        if h == 0 {
            sum = s;
        } else {
            sum += s;
        }
        h += 1;
    }
    scores[b as usize] = sum;
}

/// Block ranks: one thread per block counts how many blocks precede it under the CPU's total order (score
/// descending, equal scores by lower block index; every NaN score sorts strictly after every non-NaN score,
/// including -inf, and NaNs tie by lower block index). 64 threads per workgroup.
#[spirv(compute(threads(64)))]
pub fn qsa_rank(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] pc: &RankPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scores: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rank: &mut [u32],
) {
    let b = gid.x;
    if b >= pc.n_blocks {
        return;
    }
    let sb = scores[b as usize];
    let b_nan = sb != sb;
    let mut r = 0u32;
    let mut c = 0u32;
    while c < pc.n_blocks {
        let sc = scores[c as usize];
        let c_nan = sc != sc;
        let precedes = if b_nan {
            !c_nan || c < b
        } else if c_nan {
            false
        } else {
            sc > sb || (sc == sb && c < b)
        };
        if precedes {
            r += 1;
        }
        c += 1;
    }
    rank[b as usize] = r;
}
