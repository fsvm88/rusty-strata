//! QSA cell selection (port of HIP `k_qsa_select`, S19-R111/S168): the ascending cell list of
//! `strata_reference::qsa::selection`, selected in one dispatch with a radix select.
//!
//! # Contract
//!
//! Entry point `qsa_select::qsa_select`, one dispatch: grid `[1, 1, 1]`, workgroup 1024 threads
//! (`#[spirv(compute(threads(1024)))]`). It is O(n_blocks) per pass (four 8-bit radix histogram passes and one
//! ordered compaction pass), not O(n_blocks^2) like `qsa::qsa_rank`.
//!
//! Bindings (descriptor set 0):
//! - 0: `scores: f32[n_blocks]` — one indexer score per complete block.
//! - 1: `cells: u32[budget + rem]` — output cell ids, ascending.
//!
//! Push constants ([`SelectPc`], 24 bytes, `#[repr(C)]`):
//! - `n_blocks`: complete blocks before the incomplete tail (`tail_start / ratio`).
//! - `ratio`: cells per block.
//! - `whole`: number of whole selected blocks (`budget / ratio`).
//! - `rest`: cells selected from the boundary block of rank `whole` (`budget % ratio`).
//! - `rem`: cells in the incomplete tail (`n_cells - n_blocks * ratio`).
//! - `budget`: cells selected from complete blocks (`width - rem == whole * ratio + rest`).
//!
//! The host derives the budget from the query's cell count and width (`top_k + ratio - 1`):
//! `tail_start = (n_cells / ratio) * ratio`, `n_blocks = tail_start / ratio`, `rem = n_cells - tail_start`,
//! `budget = width - rem`, `whole = budget / ratio`, `rest = budget % ratio`. The valid-input requirements are
//! `ratio >= 1`, `1 <= n_blocks`, `whole < n_blocks` (the boundary block must exist; this is the same condition as
//! HIP's budget check) and `budget == whole * ratio + rest`. If `n_blocks == 0` or `whole >= n_blocks` the kernel
//! returns without writing `cells`.
//!
//! Output: `cells[0..budget]` holds every cell of the blocks strictly before the boundary in the selection order,
//! then the first `rest` cells of the boundary block (all cells in ascending block/cell order); `cells[budget..]`
//! holds the incomplete tail `n_blocks * ratio .. n_blocks * ratio + rem`. The total written length is
//! `budget + rem`, which equals `width` whenever `width >= rem` (the validated path). The cell list is strictly
//! ascending.
//!
//! Order: score descending, equal scores by lower block index (the CPU total order). The kernel transforms each
//! score into an unsigned order key where a larger key is a better score: the IEEE-754 bits with the sign bit
//! flipped for positive values and all bits inverted for negative values, with `-0.0` mapped to `+0.0` so the two
//! signed zeros tie. Every NaN (quiet or signalling, either sign) maps to key `0`, strictly below every non-NaN
//! key (the smallest finite-key is `-inf` at `0x007f_ffff`), so every NaN sorts last; NaNs tie with other NaNs
//! by lower block index. This matches `strata_reference::qsa::selection`.
//!
//! Limits: `n_blocks`, `ratio` and the cell ids are `u32`; the host must keep `(n_blocks + 1) * ratio` within
//! `u32` and provide `n_blocks` floats and `budget + rem` words. The kernel itself has no smaller fixed table
//! (all 64k-cell contexts and the 16,384-block/64k ratio-4 case are covered), but it is one workgroup, so the
//! runtime is latency- rather than throughput-bound. Workgroup memory is 12,296 bytes (8 KiB of shared
//! histograms + 4 KiB scan array + two state words), below Vulkan's 16 KiB minimum.
#![allow(
    clippy::missing_docs,
    reason = "kernel crate, documented in the module header"
)]

use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

/// Threads per workgroup (also the histogram/ordered-pass stride).
const THREADS: u32 = 1024;
/// Consecutive blocks each thread owns in the ordered compaction pass.
const ITEMS: u32 = 8;
/// Histogram copies spread over the workgroup. The high key byte (sign + exponent) is nearly the same for every
/// score, so one histogram serialises every atomic on a single bin; eight copies was fastest on HIP (4, 16 and one
/// per wave were slower).
const HISTS: usize = 8;

/// `qsa_select` parameters, 24 bytes.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SelectPc {
    /// Number of complete blocks before the tail.
    pub n_blocks: u32,
    /// Cells per block.
    pub ratio: u32,
    /// Number of whole blocks selected (`budget / ratio`).
    pub whole: u32,
    /// Cells selected from the boundary block (`budget % ratio`).
    pub rest: u32,
    /// Cells in the incomplete tail.
    pub rem: u32,
    /// Cells selected from complete blocks (`whole * ratio + rest`).
    pub budget: u32,
}

/// `qsa_select_rows` parameters, 32 bytes.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SelectRowsPc {
    /// Cell count (`pos + 1`) of the batch's first row.
    pub cells0: u32,
    /// Cells per block.
    pub ratio: u32,
    /// Selection width (`top_k + ratio - 1`).
    pub width: u32,
    /// Floats per scores row.
    pub score_stride: u32,
    /// Words per cells row.
    pub cells_stride: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

fn barrier() {
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

/// The order key: larger sorts earlier. `-0.0` maps to `+0.0` so signed zeros tie; NaN maps to `0`, strictly below
/// every non-NaN key (even `-inf`).
fn order_key(v: f32) -> u32 {
    if v != v {
        return 0;
    }
    let z = if v == 0.0 { 0.0 } else { v };
    let bits = z.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// Exclusive prefix scan of `val` over `n` threads (`n` a power of two, at most 1024), returning
/// `(exclusive_prefix, total_sum)`. Every thread in the workgroup must call it with the same `n`.
/// The pipeline requires full subgroups of 32: each subgroup scans with shuffles, then the first subgroup scans the
/// `n / 32` subgroup totals in a second shuffle scan. Only three barriers instead of the tree's twenty-odd.
fn scan_exclusive(val: u32, t: u32, n: u32, a: &mut [u32; 1024]) -> (u32, u32) {
    barrier();
    let lane = t & 31;
    let warp = t >> 5;
    let v = if t < n { val } else { 0 };
    let mut incl = v;
    let mut d = 1u32;
    while d < 32 {
        let other = spirv_std::arch::subgroup_shuffle_up(incl, d);
        if lane >= d {
            incl += other;
        }
        d <<= 1;
    }
    let total = spirv_std::arch::subgroup_shuffle(incl, 31);
    let warps = n >> 5;
    if lane == 0 && warp < warps {
        a[warp as usize] = total;
    }
    barrier();
    if warp == 0 {
        let vv = if lane < warps { a[lane as usize] } else { 0 };
        let mut wi = vv;
        let mut dd = 1u32;
        while dd < 32 {
            let other = spirv_std::arch::subgroup_shuffle_up(wi, dd);
            if lane >= dd {
                wi += other;
            }
            dd <<= 1;
        }
        let wtot = spirv_std::arch::subgroup_shuffle(wi, 31);
        if lane < warps {
            a[lane as usize] = wi - vv;
        }
        if lane == 0 {
            a[32] = wtot;
        }
    }
    barrier();
    let excl = if t < n {
        a[warp as usize] + (incl - v)
    } else {
        0
    };
    (excl, a[32])
}

/// `qsa_select`: one workgroup of 1024 threads selects the cells of the best `whole` blocks, `rest` cells of the
/// next block, and the incomplete tail, writing them ascending to `cells`. See the module header for the full
/// contract.
#[spirv(compute(threads(1024)))]
pub fn qsa_select(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &SelectPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scores: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] cells: &mut [u32],
    #[spirv(workgroup)] hist: &mut [u32; 2048],
    #[spirv(workgroup)] scan: &mut [u32; 1024],
    #[spirv(workgroup)] state: &mut [u32; 2],
) {
    let t = lid.x;
    if pc.n_blocks == 0 || pc.whole >= pc.n_blocks {
        return;
    }

    // Radix select, most significant byte first: find the key at sort position `whole` (`need = whole + 1` from
    // the top) and which block of that key it is in block order.
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut need = pc.whole + 1;
    let mut pass = 0u32;
    while pass < 4 {
        let shift = 24 - 8 * pass;
        let mut i = t;
        while i < (HISTS * 256) as u32 {
            hist[i as usize] = 0;
            i += THREADS;
        }
        barrier();
        // Spread the histogram copies over 32-thread waves to keep atomics off one bin.
        let wave = ((t >> 5) as usize) % HISTS;
        let mut b = t;
        while b < pc.n_blocks {
            let key = order_key(scores[b as usize]);
            if (key & mask) == prefix {
                let digit = ((key >> shift) & 255) as usize;
                let idx = wave * 256 + digit;
                // SAFETY: `idx` is in 0..HISTS*256 == 0..2048, and this is the only access to `hist[idx]` here.
                unsafe {
                    spirv_std::arch::atomic_i_add::<
                        u32,
                        { Scope::Workgroup as u32 },
                        { Semantics::WORKGROUP_MEMORY.bits() },
                    >(&mut hist[idx], 1u32);
                }
            }
            b += THREADS;
        }
        barrier();
        // Thread t < 256 holds digit 255 - t: descending digits' counts in scan order.
        let mut c = 0u32;
        if t < 256 {
            let digit = 255 - t;
            let mut w = 0usize;
            while w < HISTS {
                c += hist[w * 256 + digit as usize];
                w += 1;
            }
        }
        let (above, _total) = scan_exclusive(c, t, 256, scan);
        if t < 256 && above < need && need <= above + c {
            state[0] = prefix | ((255 - t) << shift);
            state[1] = need - above;
        }
        barrier();
        prefix = state[0];
        need = state[1];
        mask |= 255u32 << shift;
        pass += 1;
    }

    // `prefix` is the key at sort position `whole`; `need` is its 1-based ordinal among blocks with that key in
    // block-index order. `tie_at = need - 1` blocks of that key sort before it.
    let tie_at = need - 1;
    let mut tie_base = 0u32;
    let mut off_base = 0u32;
    let chunk = THREADS * ITEMS;
    let mut base = 0u32;
    while base < pc.n_blocks {
        let b0 = base + t * ITEMS;
        // kind: 0 sorts after the boundary key, 1 before it (whole block selected), 2 equals it (decided by tie
        // ordinal in block order).
        let mut kind = [0u32; ITEMS as usize];
        let mut ties = 0u32;
        let mut u = 0u32;
        while u < ITEMS {
            let b = b0 + u;
            let mut k = 0u32;
            if b < pc.n_blocks {
                let key = order_key(scores[b as usize]);
                if key > prefix {
                    k = 1;
                } else if key == prefix {
                    k = 2;
                }
            }
            kind[u as usize] = k;
            if k == 2 {
                ties += 1;
            }
            u += 1;
        }
        let (tie_excl, tie_total) = scan_exclusive(ties, t, THREADS, scan);
        let mut tie_ord = tie_base + tie_excl;
        let mut cnt = [0u32; ITEMS as usize];
        let mut sum = 0u32;
        u = 0;
        while u < ITEMS {
            let k = kind[u as usize];
            let mut c = 0u32;
            if k == 1 {
                c = pc.ratio;
            } else if k == 2 {
                if tie_ord < tie_at {
                    c = pc.ratio;
                } else if tie_ord == tie_at {
                    c = pc.rest;
                }
                tie_ord += 1;
            }
            cnt[u as usize] = c;
            sum += c;
            u += 1;
        }
        let (off_excl, off_total) = scan_exclusive(sum, t, THREADS, scan);
        let mut off = off_base + off_excl;
        u = 0;
        while u < ITEMS {
            let c = cnt[u as usize];
            if c > 0 {
                let start = (b0 + u) * pc.ratio;
                let mut j = 0u32;
                while j < c {
                    cells[(off + j) as usize] = start + j;
                    j += 1;
                }
                off += c;
            }
            u += 1;
        }
        tie_base += tie_total;
        off_base += off_total;
        base += chunk;
    }

    // The incomplete tail follows the selected blocks, already in ascending order.
    let mut i = t;
    while i < pc.rem {
        cells[(pc.budget + i) as usize] = pc.n_blocks * pc.ratio + i;
        i += THREADS;
    }
}

/// Batched `qsa_select`: one workgroup of 1024 per row (`workgroup_id.x`), selecting the cells of that row's scores
/// with the same radix select and compaction as `qsa_select`. Row `r` has `cells = cells0 + r`, its scores start at
/// `r * score_stride` and its cells at `r * cells_stride`.
#[spirv(compute(threads(1024)))]
pub fn qsa_select_rows(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &SelectRowsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scores: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] cells: &mut [u32],
    #[spirv(workgroup)] hist: &mut [u32; 2048],
    #[spirv(workgroup)] scan: &mut [u32; 1024],
    #[spirv(workgroup)] state: &mut [u32; 2],
) {
    let t = lid.x;
    let row = wg.x;
    let ratio = pc.ratio;
    let cells_count = pc.cells0 + row;
    let tail_start = (cells_count / ratio) * ratio;
    let n_blocks = tail_start / ratio;
    let rem = cells_count - tail_start;
    if n_blocks == 0 || pc.width < rem {
        return;
    }
    let budget = pc.width - rem;
    let whole = budget / ratio;
    let rest = budget % ratio;
    let score_base = row * pc.score_stride;
    let cell_base = row * pc.cells_stride;
    if n_blocks == 0 || whole >= n_blocks {
        return;
    }

    // Radix select, most significant byte first: find the key at sort position `whole` (`need = whole + 1` from
    // the top) and which block of that key it is in block order.
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut need = whole + 1;
    let mut pass = 0u32;
    while pass < 4 {
        let shift = 24 - 8 * pass;
        let mut i = t;
        while i < (HISTS * 256) as u32 {
            hist[i as usize] = 0;
            i += THREADS;
        }
        barrier();
        // Spread the histogram copies over 32-thread waves to keep atomics off one bin.
        let wave = ((t >> 5) as usize) % HISTS;
        let mut b = t;
        while b < n_blocks {
            let key = order_key(scores[(score_base + b) as usize]);
            if (key & mask) == prefix {
                let digit = ((key >> shift) & 255) as usize;
                let idx = wave * 256 + digit;
                // SAFETY: `idx` is in 0..HISTS*256 == 0..2048, and this is the only access to `hist[idx]` here.
                unsafe {
                    spirv_std::arch::atomic_i_add::<
                        u32,
                        { Scope::Workgroup as u32 },
                        { Semantics::WORKGROUP_MEMORY.bits() },
                    >(&mut hist[idx], 1u32);
                }
            }
            b += THREADS;
        }
        barrier();
        // Thread t < 256 holds digit 255 - t: descending digits' counts in scan order.
        let mut c = 0u32;
        if t < 256 {
            let digit = 255 - t;
            let mut w = 0usize;
            while w < HISTS {
                c += hist[w * 256 + digit as usize];
                w += 1;
            }
        }
        let (above, _total) = scan_exclusive(c, t, 256, scan);
        if t < 256 && above < need && need <= above + c {
            state[0] = prefix | ((255 - t) << shift);
            state[1] = need - above;
        }
        barrier();
        prefix = state[0];
        need = state[1];
        mask |= 255u32 << shift;
        pass += 1;
    }

    // `prefix` is the key at sort position `whole`; `need` is its 1-based ordinal among blocks with that key in
    // block-index order. `tie_at = need - 1` blocks of that key sort before it.
    let tie_at = need - 1;
    let mut tie_base = 0u32;
    let mut off_base = 0u32;
    let chunk = THREADS * ITEMS;
    let mut base = 0u32;
    while base < n_blocks {
        let b0 = base + t * ITEMS;
        // kind: 0 sorts after the boundary key, 1 before it (whole block selected), 2 equals it (decided by tie
        // ordinal in block order).
        let mut kind = [0u32; ITEMS as usize];
        let mut ties = 0u32;
        let mut u = 0u32;
        while u < ITEMS {
            let b = b0 + u;
            let mut k = 0u32;
            if b < n_blocks {
                let key = order_key(scores[(score_base + b) as usize]);
                if key > prefix {
                    k = 1;
                } else if key == prefix {
                    k = 2;
                }
            }
            kind[u as usize] = k;
            if k == 2 {
                ties += 1;
            }
            u += 1;
        }
        let (tie_excl, tie_total) = scan_exclusive(ties, t, THREADS, scan);
        let mut tie_ord = tie_base + tie_excl;
        let mut cnt = [0u32; ITEMS as usize];
        let mut sum = 0u32;
        u = 0;
        while u < ITEMS {
            let k = kind[u as usize];
            let mut c = 0u32;
            if k == 1 {
                c = ratio;
            } else if k == 2 {
                if tie_ord < tie_at {
                    c = ratio;
                } else if tie_ord == tie_at {
                    c = rest;
                }
                tie_ord += 1;
            }
            cnt[u as usize] = c;
            sum += c;
            u += 1;
        }
        let (off_excl, off_total) = scan_exclusive(sum, t, THREADS, scan);
        let mut off = off_base + off_excl;
        u = 0;
        while u < ITEMS {
            let c = cnt[u as usize];
            if c > 0 {
                let start = (b0 + u) * ratio;
                let mut j = 0u32;
                while j < c {
                    cells[(cell_base + off + j) as usize] = start + j;
                    j += 1;
                }
                off += c;
            }
            u += 1;
        }
        tie_base += tie_total;
        off_base += off_total;
        base += chunk;
    }

    // The incomplete tail follows the selected blocks, already in ascending order.
    let mut i = t;
    while i < rem {
        cells[(cell_base + budget + i) as usize] = n_blocks * ratio + i;
        i += THREADS;
    }
}
