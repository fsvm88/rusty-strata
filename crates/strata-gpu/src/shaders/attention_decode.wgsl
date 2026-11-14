// Single-token GQA attention over the device KV cache (S19-R007), with the QSA cell mask of S19-R112/S04-R060. One
// workgroup per query head h, reading KV head h / (n_head / n_kv). Cells 0..n_cells (causal for the dense path: n_cells
// = pos + 1). With `ratio == 0` every cell is attended (the dense kernel); otherwise cell `j` is attended when it is a
// tail cell (`j >= tail_start`) or its block's device rank is below `whole`, or equals `whole` with `j % ratio < rest`.
// The unselected cells are skipped in the scores, the softmax and the value sum, so the sparse path sums exactly the
// set the CPU's `attend(.., select, ..)` sums (ascending, the same order). Scores and then probabilities live in the
// storage scratch sc[h * max_ctx + j]. Cache layout: [cell][n_kv][head_dim], f32.
// Storage writes are made visible between phases with storageBarrier() together with workgroupBarrier().

struct Params {
    n_head: u32,
    n_kv: u32,
    hd: u32,
    max_ctx: u32,
    scale: f32,
    ratio: u32,       // cells per indexer block; 0 = dense
    whole: u32,       // fully attended blocks are those with rank < whole
    rest: u32,        // the block with rank == whole contributes its first `rest` cells
    tail_start: u32,  // cells from here on are the incomplete tail (always attended)
}

struct Tok {
    pos: u32,
    n_cells: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<f32>;
@group(0) @binding(2) var<storage, read> vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> sc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> tok: Tok;
// The indexer's block ranks (S19-R112); not read when `p.ratio == 0` (the dense path binds a dummy storage buffer).
@group(0) @binding(7) var<storage, read> rank: array<u32>;

var<workgroup> red: array<f32, 256>;

fn sync_all() {
    storageBarrier();
    workgroupBarrier();
}

// The QSA mask of cell `j` (S19-R112); every cell when the layer has no indexer.
fn attends(j: u32) -> bool {
    if (p.ratio == 0u) {
        return true;
    }
    if (j >= p.tail_start) {
        return true;
    }
    let b = j / p.ratio;
    if (b >= arrayLength(&rank)) {
        // no rank for this block (a stale or too-short mask): attend, which is the dense behaviour
        return true;
    }
    let r = rank[b];
    if (r < p.whole) {
        return true;
    }
    return r == p.whole && (j % p.ratio) < p.rest;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = lid.x;
    let group = p.n_head / p.n_kv;
    let kvh = h / group;
    let n = tok.n_cells;
    let qbase = h * p.hd;
    let sbase = h * p.max_ctx;
    let kvstride = p.n_kv * p.hd;

    // scores and their maximum
    var mx = -3.0e38;
    for (var j = t; j < n; j += 256u) {
        if (!attends(j)) {
            continue;
        }
        let kb = j * kvstride + kvh * p.hd;
        var dotv = 0.0;
        for (var d = 0u; d < p.hd; d++) {
            dotv += q[qbase + d] * kc[kb + d];
        }
        let s = dotv * p.scale;
        sc[sbase + j] = s;
        mx = max(mx, s);
    }
    red[t] = mx;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (t < k) {
            red[t] = max(red[t], red[t + k]);
        }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();

    // exponentials and their sum
    var sum = 0.0;
    for (var j = t; j < n; j += 256u) {
        if (!attends(j)) {
            continue;
        }
        let e = exp_ggml(sc[sbase + j] - m);
        sc[sbase + j] = e;
        sum += e;
    }
    red[t] = sum;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (t < k) {
            red[t] += red[t + k];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    sync_all();

    // weighted sum of values, one output dimension per thread
    for (var d = t; d < p.hd; d += 256u) {
        var acc = 0.0;
        for (var j = 0u; j < n; j++) {
            if (!attends(j)) {
                continue;
            }
            acc += sc[sbase + j] * vc[j * kvstride + kvh * p.hd + d];
        }
        out[qbase + d] = acc * inv;
    }
}
