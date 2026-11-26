// Single-token GQA attention over the device KV cache, dense path, split over the cells (flash-decoding; S19-R007, spec S19-R007's
// arithmetic: scores scale * q . k, softmax with `exp_ggml`, weighted sum of the values). The one-workgroup-per-query-head kernel
// (`attention_decode.wgsl`) read every key row once per query head with scalar loads: 24 workgroups, 0.37 us per cached cell per layer
// on RADV (31 tok/s decode at a 2k context against 49 at 64). Here a workgroup is one (KV head, 128-cell chunk) and serves all
// G = n_head / n_kv query heads of the group (G <= 8): each key row is read once as vec4s for all of them, the chunk's scores and
// their maximum and sum are workgroup-local, and the value sum is one output dimension per thread; `part` writes one record per
// (head, chunk) (the hd unnormalised values, the maximum, the sum) and `merge` combines the chunks of a head with the usual
// max-rescaling. Cache layout [cell][n_kv][head_dim], f32; hd <= 256 and a multiple of 4.
//
// part:  grid (n_kv, ceil(max_ctx / 128)); chunks past the token's cells return at once.
// merge: grid (n_head).

struct Params {
    n_head: u32,
    n_kv: u32,
    hd: u32,
    max_ctx: u32,
    scale: f32,
    n_chunks: u32,
    _p0: u32,
    _p1: u32,
}

struct Tok {
    pos: u32,
    n_cells: u32,
    _p0: u32,
    _p1: u32,
}

const CH: u32 = 128u;

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> part: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> tok: Tok;

var<workgroup> qs: array<vec4<f32>, 512>;   // the group's query heads, 8 x (256 / 4)
var<workgroup> sh: array<f32, 1024>;        // [cell][g], 128 x 8: scores, then probabilities
var<workgroup> red: array<f32, 256>;
var<workgroup> mrow: array<f32, 8>;
var<workgroup> srow: array<f32, 8>;

@compute @workgroup_size(256)
fn part_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let kvh = wg.x;
    let c = wg.y;
    let t = lid.x;
    let n = tok.n_cells;
    let c0 = c * CH;
    if (c0 >= n) {
        return;
    }
    let ncell = min(CH, n - c0);
    let group = p.n_head / p.n_kv;
    let hd4 = p.hd / 4u;
    let kvstride4 = p.n_kv * hd4;
    // the group's queries (heads kvh * group ..), zero beyond the group so the eight dot products below need no guard
    for (var i = t; i < 8u * hd4; i += 256u) {
        let g = i / hd4;
        qs[i] = select(vec4<f32>(0.0), q[kvh * group * hd4 + i], g < group);
    }
    workgroupBarrier();
    // scores: thread t is the cell c0 + t; its key row is read once for all the heads of the group
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    if (t < ncell) {
        let row = (c0 + t) * kvstride4 + kvh * hd4;
        for (var d = 0u; d < hd4; d++) {
            let kv = kc[row + d];
            a0 += vec4<f32>(dot(qs[d], kv), dot(qs[hd4 + d], kv), dot(qs[2u * hd4 + d], kv), dot(qs[3u * hd4 + d], kv));
            a1 += vec4<f32>(dot(qs[4u * hd4 + d], kv), dot(qs[5u * hd4 + d], kv), dot(qs[6u * hd4 + d], kv), dot(qs[7u * hd4 + d], kv));
        }
    }
    let live = t < ncell;
    if (t < CH) {
    sh[t * 8u + 0u] = select(-3.0e38, a0.x * p.scale, live);
    sh[t * 8u + 1u] = select(-3.0e38, a0.y * p.scale, live);
    sh[t * 8u + 2u] = select(-3.0e38, a0.z * p.scale, live);
    sh[t * 8u + 3u] = select(-3.0e38, a0.w * p.scale, live);
    sh[t * 8u + 4u] = select(-3.0e38, a1.x * p.scale, live);
    sh[t * 8u + 5u] = select(-3.0e38, a1.y * p.scale, live);
    sh[t * 8u + 6u] = select(-3.0e38, a1.z * p.scale, live);
    sh[t * 8u + 7u] = select(-3.0e38, a1.w * p.scale, live);
    }
    workgroupBarrier();
    // the chunk's maximum of each head, then the probabilities and their sums
    for (var g = 0u; g < group; g++) {
        red[t] = select(-3.0e38, sh[min(t, CH - 1u) * 8u + g], t < CH);
        workgroupBarrier();
        for (var k = 128u; k > 0u; k = k >> 1u) {
            if (t < k) {
                red[t] = max(red[t], red[t + k]);
            }
            workgroupBarrier();
        }
        let m = red[0];
        workgroupBarrier();
        let e = select(0.0, exp_ggml(sh[min(t, CH - 1u) * 8u + g] - m), live);
        if (t < CH) {
            sh[t * 8u + g] = e;
        }
        red[t] = e;
        workgroupBarrier();
        for (var k = 128u; k > 0u; k = k >> 1u) {
            if (t < k) {
                red[t] += red[t + k];
            }
            workgroupBarrier();
        }
        if (t == 0u) {
            mrow[g] = m;
            srow[g] = red[0];
        }
        workgroupBarrier();
    }
    // the weighted values, one output dimension per thread, all heads of the group per value read
    if (t < p.hd) {
        var o0 = vec4<f32>(0.0);
        var o1 = vec4<f32>(0.0);
        for (var j = 0u; j < ncell; j++) {
            let v = vc[(c0 + j) * p.n_kv * p.hd + kvh * p.hd + t];
            o0 += vec4<f32>(sh[j * 8u], sh[j * 8u + 1u], sh[j * 8u + 2u], sh[j * 8u + 3u]) * v;
            o1 += vec4<f32>(sh[j * 8u + 4u], sh[j * 8u + 5u], sh[j * 8u + 6u], sh[j * 8u + 7u]) * v;
        }
        for (var g = 0u; g < group; g++) {
            var o = 0.0;
            if (g < 4u) {
                o = o0[g];
            } else {
                o = o1[g - 4u];
            }
            part[((kvh * group + g) * p.n_chunks + c) * (p.hd + 2u) + t] = o;
        }
    }
    if (t < group) {
        let base = ((kvh * group + t) * p.n_chunks + c) * (p.hd + 2u);
        part[base + p.hd] = mrow[t];
        part[base + p.hd + 1u] = srow[t];
    }
}

@compute @workgroup_size(256)
fn merge_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = lid.x;
    let nc = (tok.n_cells + CH - 1u) / CH;
    let base = h * p.n_chunks * (p.hd + 2u);
    var m = -3.0e38;
    for (var c = 0u; c < nc; c++) {
        m = max(m, part[base + c * (p.hd + 2u) + p.hd]);
    }
    var total = 0.0;
    for (var c = 0u; c < nc; c++) {
        total += part[base + c * (p.hd + 2u) + p.hd + 1u] * exp(part[base + c * (p.hd + 2u) + p.hd] - m);
    }
    let inv = 1.0 / total;
    if (t < p.hd) {
        var acc = 0.0;
        for (var c = 0u; c < nc; c++) {
            acc += part[base + c * (p.hd + 2u) + t] * exp(part[base + c * (p.hd + 2u) + p.hd] - m);
        }
        out[h * p.hd + t] = acc * inv;
    }
}
