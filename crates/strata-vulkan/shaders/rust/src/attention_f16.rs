//! Single-token GQA decode attention over an f16 KV cache (`u16` cells bound as `u32` words, two cells per word),
//! mirroring `attention_decode` and `attention_cells` arithmetic and order exactly after the f16 -> f32 conversion.
//!
//! The host stores each KV value as a little-endian binary16 bit pattern, so element `i` is the low half-word of
//! word `i / 2` when `i` is even and the high half when odd. Reading words and converting with integer bit operations
//! avoids rust-gpu 0.11's f16 storage-buffer path while preserving the reference engine's `f32_to_f16`/`f16_to_f32`
//! round trip.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `attention_decode_f16` parameters (the same layout as `attention::DecodePc`).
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

/// `attention_cells_f16` parameters (the same layout as `attention_cells::CellsPc`).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellsPc {
    /// Query heads.
    pub n_head: u32,
    /// KV heads.
    pub n_kv: u32,
    /// Head dimension.
    pub hd: u32,
    /// Scratch stride and KV capacity in cells (`n_sel <= max_ctx`).
    pub max_ctx: u32,
    /// Number of selected cells.
    pub n_sel: u32,
    /// `1 / sqrt(hd)`.
    pub scale: f32,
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

/// Binary16 bit pattern to f32, matching `strata_gguf::f16_to_f32`.
fn f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let man = h & 0x3ff;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let mut m = man;
        let mut e: i32 = -14;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        let frac = (m & 0x3ff) << 13;
        f32::from_bits(sign | (((e + 127) as u32) << 23) | frac)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (man << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
    }
}

/// Element `idx` of an f16 array stored as u32 words.
fn kv_at(words: &[u32], idx: usize) -> f32 {
    let w = words[idx >> 1];
    let bits = if idx & 1 == 0 { w & 0xffff } else { w >> 16 };
    f16_bits_to_f32(bits)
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

/// Decode attention over an f16 KV cache: one workgroup of 256 per query head.
#[spirv(compute(threads(256)))]
pub fn attention_decode_f16(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &DecodePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[u32],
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
                dotv += q[(qbase + d) as usize] * kv_at(kc, kb + d as usize);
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
                acc += sc[(sbase + j) as usize]
                    * kv_at(vc, (j * kvstride + kvh * pc.hd + d) as usize);
            }
            j += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}

/// Decode attention over an ascending f16 cell list: one workgroup of 256 per query head.
#[spirv(compute(threads(256)))]
pub fn attention_cells_f16(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &CellsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] cells: &[u32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let t = lid.x;
    let group = pc.n_head / pc.n_kv;
    let kvh = h / group;
    let n = pc.n_sel;
    let qbase = h * pc.hd;
    let sbase = h * pc.max_ctx;
    let kvstride = pc.n_kv * pc.hd;

    let mut mx = -3.0e38f32;
    let mut i = t;
    while i < n {
        let j = cells[i as usize];
        let kb = (j * kvstride + kvh * pc.hd) as usize;
        let mut dotv = 0.0f32;
        let mut d = 0u32;
        while d < pc.hd {
            dotv += q[(qbase + d) as usize] * kv_at(kc, kb + d as usize);
            d += 1;
        }
        let s = dotv * pc.scale;
        sc[(sbase + i) as usize] = s;
        mx = mx.max(s);
        i += 256;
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
    let mut i = t;
    while i < n {
        let e = exp_ggml(sc[(sbase + i) as usize] - m);
        sc[(sbase + i) as usize] = e;
        sum += e;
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
    let inv = 1.0f32 / red[0];
    sync_all();

    let mut d = t;
    while d < pc.hd {
        let mut acc = 0.0f32;
        let mut i = 0u32;
        while i < n {
            let j = cells[i as usize];
            acc += sc[(sbase + i) as usize]
                * kv_at(vc, (j * kvstride + kvh * pc.hd + d) as usize);
            i += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}
