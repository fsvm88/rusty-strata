//! Device top-K of a logits row (S05-R014): the candidates the sampler can draw from, so only they are read back.
//!
//! Entry point `topk::topk`, grid `[ceil(n / 2048), 1, 1]`, workgroup 256 threads, 8 values each. Every workgroup
//! selects the top `k` of its own slice of 2,048 values; the host merges the slices.
//!
//! Bindings (set 0): 0: `row: u32[n]`, the f32 bits of the logits; 1: `out: u32[groups * (2 + 2k)]`. Per slice:
//! `[first non-finite id or u32::MAX, count, (id, f32 bits) * k]`, of which the first `count` pairs are valid, in no
//! particular order.
//!
//! Order: larger value first, lower id on equal values, `-0.0` equal to `0.0`; NaN and `-inf` are never candidates.
//! Values are compared as integer keys made from their bits, so a driver that flushes subnormals or assumes no NaN
//! cannot change the order. The threshold key (the `k`-th largest) is found by bisection over the 32-bit keys.
#![allow(
    clippy::missing_docs,
    reason = "kernel crate, documented in the module header"
)]

use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

const THREADS: usize = 256;
const ITEMS: usize = 8;
/// Values per workgroup.
const SLICE: u32 = (THREADS * ITEMS) as u32;
const WORKGROUP: u32 = Scope::Workgroup as u32;
const RELAXED: u32 = Semantics::NONE.bits();

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TopKPc {
    /// Values in the row.
    pub n: u32,
    /// Candidates wanted, at least 1.
    pub k: u32,
}

/// The ordering key of f32 bits: larger is better, 0 is "not a candidate". Every candidate's key is above 1.
fn key(bits: u32) -> u32 {
    let nan = bits & 0x7fff_ffff > 0x7f80_0000;
    if nan || bits == 0xff80_0000 {
        0
    } else if bits == 0x8000_0000 {
        0x8000_0000
    } else if bits >> 31 == 1 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

fn barrier() {
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

#[spirv(compute(threads(256)))]
pub fn topk(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &TopKPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] row: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [u32],
    #[spirv(workgroup)] bad: &mut u32,
    #[spirv(workgroup)] total: &mut u32,
    #[spirv(workgroup)] above: &mut [u32; THREADS],
    #[spirv(workgroup)] equal: &mut [u32; THREADS],
) {
    let t = lid.x as usize;
    if t == 0 {
        *bad = u32::MAX;
        *total = 0;
    }
    barrier();

    let first = wg.x * SLICE + lid.x * ITEMS as u32;
    let mut keys = [0u32; ITEMS];
    let mut j = 0;
    while j < ITEMS {
        let i = first + j as u32;
        if i < pc.n {
            let bits = row[i as usize];
            keys[j] = key(bits);
            if bits & 0x7f80_0000 == 0x7f80_0000 {
                // SAFETY: an atomic on this workgroup's own shared word.
                unsafe {
                    spirv_std::arch::atomic_u_min::<u32, WORKGROUP, RELAXED>(bad, i);
                }
            }
        }
        j += 1;
    }

    // the largest key with at least k values at or above it (1 when the slice has fewer than k candidates)
    let (mut lo, mut hi) = (1u32, u32::MAX);
    let mut step = 0;
    while step < 32 {
        let mid = lo + (hi - lo) / 2 + ((hi - lo) & 1);
        let mut c = 0;
        let mut j = 0;
        while j < ITEMS {
            c += (keys[j] >= mid) as u32;
            j += 1;
        }
        // SAFETY: an atomic on this workgroup's own shared word.
        unsafe {
            spirv_std::arch::atomic_i_add::<u32, WORKGROUP, RELAXED>(total, c);
        }
        barrier();
        let all = *total;
        barrier();
        if t == 0 {
            *total = 0;
        }
        barrier();
        if hi > lo {
            if all >= pc.k {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        step += 1;
    }

    let (mut a, mut e) = (0, 0);
    let mut j = 0;
    while j < ITEMS {
        a += (keys[j] > lo) as u32;
        e += (keys[j] == lo && lo > 1) as u32;
        j += 1;
    }
    above[t] = a;
    equal[t] = e;
    barrier();

    let (mut before_a, mut before_e, mut all_a, mut all_e) = (0, 0, 0, 0);
    let mut u = 0;
    while u < THREADS {
        let (ua, ue) = (above[u], equal[u]);
        if u < t {
            before_a += ua;
            before_e += ue;
        }
        all_a += ua;
        all_e += ue;
        u += 1;
    }
    // fewer than k values are above the threshold; the ties on it fill the rest, lowest id first
    let room = pc.k - all_a;
    let base = wg.x * (2 + 2 * pc.k);
    if t == 0 {
        out[base as usize] = *bad;
        out[base as usize + 1] = all_a + if all_e < room { all_e } else { room };
    }
    let mut j = 0;
    while j < ITEMS {
        let k = keys[j];
        let mut at = u32::MAX;
        if k > lo {
            at = before_a;
            before_a += 1;
        } else if k == lo && lo > 1 {
            if before_e < room {
                at = all_a + before_e;
            }
            before_e += 1;
        }
        if at != u32::MAX {
            let i = first + j as u32;
            let o = (base + 2 + 2 * at) as usize;
            out[o] = i;
            out[o + 1] = row[i as usize];
        }
        j += 1;
    }
}
