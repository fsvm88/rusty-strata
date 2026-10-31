// Shared body of the tiled (chunk) device K-quant matvec kernels (spec S19-R107). The kind file (kq_*.wgsl) in front
// defines: `ITEMS`, `BLOCK_BYTES`, `struct WItem`, `fn kload(blk, it) -> WItem` (the weight sub-block, loaded once per
// item) and `fn ksum(wi, ab) -> f32` (its float contribution against the Q8_K activation block `ab`). The arithmetic of
// `ksum(kload(..), ..)` is the one of `kitem(..)` (the one-token kernel), so a row's result is bit-identical per token.
//
// Two modes share this kernel:
//  - dense chunk (`p.experts == 0`): the chunk's `t` tokens run through one matrix; every token is an assignment, its
//    activation row is the token, and the weight sub-block is read once for the whole chunk.
//  - bucketed expert chunk (`p.experts > 0`): the workgroup covers expert `wg.y`, scans the `t * k` assignments of
//    `ids` (token-major: assignment `a` is token `a / k`, slot `a % k`) and computes every assignment that selected
//    this expert; the weight block is read once per expert and chunk. The activation row of an assignment is the
//    token (`per_slot == 0`, the gate and up projections) or the assignment itself (`per_slot == 1`, the down
//    projection, whose input is `[t][k]` slot tiles).
//
// Output `y[assignment * rows + row]`; the activation block of (row, weight block b) is `row * blocks + b`.
// Workgroup: 256 threads, LANES per row (ROWS = 256 / LANES rows per workgroup). Grid
// (ceil(rows / ROWS), experts.max(1), 1). `t` is at most MAX_T. The Rust side mirrors LANES as `KQ_LANES` and MAX_T as
// `KQ_MAX_T` in kquant.rs.

const LANES: u32 = 32u;
const ROWS: u32 = 256u / LANES;
const MAX_T: u32 = 16u;

struct Params {
    rows: u32,
    blocks: u32,        // activation blocks per row (256-value blocks)
    row_bytes: u32,     // blocks * BLOCK_BYTES
    k: u32,             // experts per token (expert mode)
    expert_bytes: u32,  // rows * row_bytes
    experts: u32,       // 0: dense chunk; > 0: experts (the grid's y)
    t: u32,             // tokens in the chunk
    per_slot: u32,      // 1: an assignment's activation row is the assignment itself
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> qa: array<u32>;
@group(0) @binding(2) var<storage, read> da: array<f32>;
@group(0) @binding(3) var<storage, read> ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;

// Bit j of n (j < 4) to byte j of the result: 0xFF where the bit is set, 0 elsewhere. Used to split signs: a signed
// sum over packed bytes is dot(g, a) - 2 * dot(g, a & expand4(mask)) (the kinds' sign rule, ADR 0011).
fn expand4(n: u32) -> u32 {
    let m = (n & 1u) | ((n & 2u) << 7u) | ((n & 4u) << 14u) | ((n & 8u) << 21u);
    return m * 255u;
}

// The 4 bytes starting at byte offset `off` of the weight stream (any alignment).
fn byte_word(off: u32) -> u32 {
    let wi = off >> 2u;
    let s = (off & 3u) * 8u;
    let lo = w[wi];
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (w[wi + 1u] << (32u - s));
}

fn kbyte(off: u32) -> u32 {
    return byte_word(off) & 0xFFu;
}

// The activation row of assignment `a` (dense: the token itself; expert shared: the token `a / k`; expert per-slot: `a`).
fn act_row(a: u32) -> u32 {
    if (p.experts == 0u || p.per_slot != 0u) {
        return a;
    }
    return a / p.k;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let rl = t / LANES;
    let lane = t % LANES;
    let r = wg.x * ROWS + rl;
    let valid = r < p.rows;
    // The assignments this workgroup computes.
    var na = 0u;
    var am: array<u32, 16>;
    if (p.experts == 0u) {
        na = min(p.t, MAX_T);
        for (var a = 0u; a < na; a++) {
            am[a] = a;
        }
    } else {
        for (var a = 0u; a < p.t * p.k; a++) {
            if (ids[a] == wg.y && na < MAX_T) {
                am[na] = a;
                na = na + 1u;
            }
        }
    }
    if (na == 0u) {
        return;
    }
    var e = 0u;
    if (p.experts != 0u) {
        e = wg.y;
    }
    let base = e * p.expert_bytes + r * p.row_bytes;
    var acc: array<f32, 16>;
    if (valid) {
        let items = p.blocks * ITEMS;
        for (var it = lane; it < items; it += LANES) {
            let b = it / ITEMS;
            let wi = kload(base + b * BLOCK_BYTES, it - b * ITEMS);
            for (var m = 0u; m < na; m++) {
                acc[m] += ksum(wi, act_row(am[m]) * p.blocks + b);
            }
        }
    }
    // One tree reduction per assignment, in the one-token kernel's order.
    for (var m = 0u; m < na; m++) {
        red[t] = acc[m];
        workgroupBarrier();
        for (var h = LANES / 2u; h > 0u; h = h >> 1u) {
            if (lane < h) {
                red[t] = red[t] + red[t + h];
            }
            workgroupBarrier();
        }
        if (lane == 0u && valid) {
            y[am[m] * p.rows + r] = red[t];
        }
        workgroupBarrier();
    }
}
