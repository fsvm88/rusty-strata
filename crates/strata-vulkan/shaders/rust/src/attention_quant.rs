//! Single-token GQA decode attention over quantised KV caches (int8 and 4-bit, per (cell, KV head) f32 scale),
//! mirroring the f32 `attention_decode`/`attention_cells` arithmetic and order after the reference engine's
//! `KvStore::Int8`/`KvStore::Q4` dequantisation.
//!
//! Cell bytes are bound as `u32` words:
//! - int8 (`kind = 0`): element `i` is byte `i % 4` (little-endian) of word `i / 4`, sign-extended and multiplied
//!   by the cell/head scale;
//! - 4-bit (`kind = 1`): element `i` is nibble `i % 8` (low nibble first, offset binary) of word `i / 8`,
//!   `(nibble - 8) * scale`.
//!
//! `k_kind`/`v_kind` select the two sides independently (so K8V4 = int8 keys, 4-bit values). The scales are one f32
//! per `(cell, kv_head)` row, matching the store kernels and CPU `KvStore`.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `attention_quant_decode` parameters, 64 bytes.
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
    /// Key cell kind: 0 = int8, 1 = 4-bit.
    pub k_kind: u32,
    /// Value cell kind: 0 = int8, 1 = 4-bit.
    pub v_kind: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
}

/// `attention_quant_cells` parameters, 32 bytes.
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
    /// Key cell kind: 0 = int8, 1 = 4-bit.
    pub k_kind: u32,
    /// Value cell kind: 0 = int8, 1 = 4-bit.
    pub v_kind: u32,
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

/// Dequantised element `idx` of a quantised KV side.
fn kv_at(words: &[u32], idx: usize, kind: u32, scale: f32) -> f32 {
    if kind == 0 {
        let w = words[idx >> 2];
        let byte = ((w >> (8 * (idx & 3))) & 0xff) as i32;
        let s = if byte >= 128 { byte - 256 } else { byte };
        s as f32 * scale
    } else {
        let w = words[idx >> 3];
        let nib = ((w >> (4 * (idx & 7))) & 0xf) as i32;
        (nib as f32 - 8.0) * scale
    }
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

/// Decode attention over a quantised KV cache: one workgroup of 256 per query head.
#[spirv(compute(threads(256)))]
pub fn attention_quant_decode(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &DecodePc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rank: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ks: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] vs: &[f32],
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
            let row = (j * pc.n_kv + kvh) as usize;
            let scale = ks[row];
            let kb = row * pc.hd as usize;
            let mut dotv = 0.0f32;
            let mut d = 0u32;
            while d < pc.hd {
                dotv += q[(qbase + d) as usize]
                    * kv_at(kc, kb + d as usize, pc.k_kind, scale);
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
                let row = (j * pc.n_kv + kvh) as usize;
                let scale = vs[row];
                let vb = row * pc.hd as usize + d as usize;
                acc += sc[(sbase + j) as usize] * kv_at(vc, vb, pc.v_kind, scale);
            }
            j += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}

/// Decode attention over an ascending quantised cell list: one workgroup of 256 per query head.
#[spirv(compute(threads(256)))]
pub fn attention_quant_cells(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &CellsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] cells: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ks: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] vs: &[f32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let t = lid.x;
    let group = pc.n_head / pc.n_kv;
    let kvh = h / group;
    let n = pc.n_sel;
    let qbase = h * pc.hd;
    let sbase = h * pc.max_ctx;

    let mut mx = -3.0e38f32;
    let mut i = t;
    while i < n {
        let j = cells[i as usize];
        let row = (j * pc.n_kv + kvh) as usize;
        let scale = ks[row];
        let kb = row * pc.hd as usize;
        let mut dotv = 0.0f32;
        let mut d = 0u32;
        while d < pc.hd {
            dotv += q[(qbase + d) as usize] * kv_at(kc, kb + d as usize, pc.k_kind, scale);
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
            let row = (j * pc.n_kv + kvh) as usize;
            let scale = vs[row];
            let vb = row * pc.hd as usize + d as usize;
            acc += sc[(sbase + i) as usize] * kv_at(vc, vb, pc.v_kind, scale);
            i += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}
