//! Single-token GQA decode attention over an explicit ascending cell list (f32 KV cache), mirroring
//! `attention::attention_decode` arithmetic and order while iterating `cells[0..n_sel]` instead of scanning
//! `0..n_cells` with the QSA rank mask.
//!
//! # Contract
//!
//! Entry point `attention_cells::attention_cells`, one workgroup of 256 threads per query head: grid
//! `[n_head, 1, 1]`.
//!
//! Bindings (descriptor set 0):
//! - 0: `q: f32[n_head * hd]`
//! - 1: `kc: f32[n_cells * n_kv * hd]` — key cache `[cell][n_kv][hd]`
//! - 2: `vc: f32[n_cells * n_kv * hd]` — value cache `[cell][n_kv][hd]`
//! - 3: `sc: f32[n_head * max_ctx]` — score/weight scratch, same layout as `attention_decode`; this kernel
//!   indexes it by selection index `sc[h * max_ctx + i]` for `0 <= i < n_sel`, so `n_sel <= max_ctx` is required
//!   (use `max_ctx >= n_sel`; a `[n_head * max_sel]` buffer with `max_ctx = max_sel` works too)
//! - 4: `out: f32[n_head * hd]`
//! - 5: `cells: u32[n_sel]` — strictly ascending cell ids, each `< max_ctx`
//!
//! Push constants ([`CellsPc`], 24 bytes, `#[repr(C)]`):
//! - `n_head`: query heads
//! - `n_kv`: KV heads (`n_head % n_kv == 0`, GQA groups `n_head / n_kv`)
//! - `hd`: head dimension
//! - `max_ctx`: stride of `sc` in cells (capacity of the KV cache / scratch)
//! - `n_sel`: number of selected cells (`>= 1`)
//! - `scale`: `1 / sqrt(hd)` as f32
//!
//! The output is the UNGATED attention result: the caller applies the sigmoid output gate separately (e.g.
//! `sigmoid_gate`). For the same KV cache and a dense list `cells = [0, 1, ..., n-1]` (and `n_sel == n_cells`,
//! `max_ctx` equal to `attention_decode`'s), the arithmetic and order are identical to `attention_decode`:
//! sequential f32 dot per score scaled by `scale`, max reduction over the workgroup, `exp_ggml`, sum reduction,
//! then the value sums in ascending `cells` order per `d`.
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `attention_cells` parameters, 24 bytes.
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

/// The CPU engine's softmax exponential polynomial, identical to `attention::exp_ggml`.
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

/// Decode attention over the ascending `cells` list: one workgroup of 256 per query head.
#[spirv(compute(threads(256)))]
pub fn attention_cells(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &CellsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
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

    // Score phase: same sequential dot and scale as `attention_decode`, over the selected cells.
    let mut mx = -3.0e38f32;
    let mut i = t;
    while i < n {
        let j = cells[i as usize];
        let kb = (j * kvstride + kvh * pc.hd) as usize;
        let mut dotv = 0.0f32;
        let mut d = 0u32;
        while d < pc.hd {
            dotv += q[(qbase + d) as usize] * kc[kb + d as usize];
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

    // Softmax weights: same `exp_ggml` and sum reduction as `attention_decode`.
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

    // Value phase: one thread per head dimension, weights in ascending selected-cell order.
    let mut d = t;
    while d < pc.hd {
        let mut acc = 0.0f32;
        let mut i = 0u32;
        while i < n {
            let j = cells[i as usize];
            acc += sc[(sbase + i) as usize]
                * vc[(j * kvstride + kvh * pc.hd + d) as usize];
            i += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}

/// `attention_cells_rows` parameters, 32 bytes.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellsRowsPc {
    /// Query heads.
    pub n_head: u32,
    /// KV heads.
    pub n_kv: u32,
    /// Head dimension.
    pub hd: u32,
    /// Selected cells per row (`width`).
    pub n_sel: u32,
    /// Words per cells row.
    pub cells_stride: u32,
    /// `1 / sqrt(hd)`.
    pub scale: f32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
}

/// Batched cell-list attention: one workgroup of 256 per (query head, batch row), grid `[n_head, rows, 1]`. `q` and
/// `out` start at the batch's first row (`[rows][n_head * hd]`), `cells` rows lie `cells_stride` words apart, and
/// the score scratch of (row, head) is `sc[(row * n_head + h) * n_sel + i]`. Same arithmetic and order as
/// `attention_cells` called for each token.
#[spirv(compute(threads(256)))]
pub fn attention_cells_rows(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &CellsRowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] cells: &[u32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let row = wg.y;
    let t = lid.x;
    let group = pc.n_head / pc.n_kv;
    let kvh = h / group;
    let n = pc.n_sel;
    let qbase = (row * pc.n_head + h) * pc.hd;
    let sbase = (row * pc.n_head + h) * pc.n_sel;
    let cbase = row * pc.cells_stride;
    let kvstride = pc.n_kv * pc.hd;

    let mut mx = -3.0e38f32;
    let mut i = t;
    while i < n {
        let j = cells[(cbase + i) as usize];
        let kb = (j * kvstride + kvh * pc.hd) as usize;
        let mut dotv = 0.0f32;
        let mut d = 0u32;
        while d < pc.hd {
            dotv += q[(qbase + d) as usize] * kc[kb + d as usize];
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
            let j = cells[(cbase + i) as usize];
            acc += sc[(sbase + i) as usize]
                * vc[(j * kvstride + kvh * pc.hd + d) as usize];
            i += 1;
        }
        out[(qbase + d) as usize] = acc * inv;
        d += 256;
    }
}

/// Split-KV cell-list attention parameters, 32 bytes.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellsPartPc {
    /// Query heads.
    pub n_head: u32,
    /// KV heads.
    pub n_kv: u32,
    /// Head dimension.
    pub hd: u32,
    /// Score scratch stride in cells (`max_ctx`).
    pub max_ctx: u32,
    /// Number of selected cells.
    pub n_sel: u32,
    /// `1 / sqrt(hd)`.
    pub scale: f32,
    /// Number of KV splits.
    pub splits: u32,
    /// Padding.
    pub _p: u32,
}

/// Split-KV cell-list attention: one workgroup of 256 per (query head, split), grid `[n_head, splits, 1]`; split `s`
/// handles selection indices `start..end` with the same arithmetic as `attention_cells`, writing `[m, l, acc[hd]]` at
/// `part[(h * splits + s) * (hd + 2)]`.
#[spirv(compute(threads(256)))]
pub fn attention_cells_part(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &CellsPartPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] part: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] cells: &[u32],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let sp = wg.y;
    let t = lid.x;
    let group = pc.n_head / pc.n_kv;
    let kvh = h / group;
    let start = (pc.n_sel * sp) / pc.splits;
    let end = (pc.n_sel * (sp + 1)) / pc.splits;
    let qbase = h * pc.hd;
    let sbase = h * pc.max_ctx;
    let kvstride = pc.n_kv * pc.hd;

    let mut mx = -3.0e38f32;
    let mut i = start + t;
    while i < end {
        let j = cells[i as usize];
        let kb = (j * kvstride + kvh * pc.hd) as usize;
        let mut dotv = 0.0f32;
        let mut d = 0u32;
        while d < pc.hd {
            dotv += q[(qbase + d) as usize] * kc[kb + d as usize];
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
    let mut i = start + t;
    while i < end {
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
        let mut i = start;
        while i < end {
            let j = cells[i as usize];
            acc += sc[(sbase + i) as usize]
                * vc[(j * kvstride + kvh * pc.hd + d) as usize];
            i += 1;
        }
        part[pbase + 2 + d as usize] = acc;
        d += 256;
    }
}
