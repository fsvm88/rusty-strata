// Tiled (chunk) grouped expert f32 matvec (spec S19-R107): as matvec_f32_expert.wgsl for a chunk. The workgroup
// (row-block `wg.x`, expert `wg.y`) scans the `t * k` assignments of `ids` (token-major) and computes every assignment
// that selected this expert, so its weight row is read once for the chunk. Output `y[assignment * rows + row]`, with
// the per-assignment eight-lane order of `dot_f32_scalar` (bit-identical per assignment).
// The activation row of an assignment `a` is the token `a / k` (`per_slot == 0`, gate and up) or `a` itself
// (`per_slot == 1`, down).

const MAX_T: u32 = 16u;

struct Params {
    rows: u32,
    cols: u32,
    k: u32,          // experts per token
    per_slot: u32,   // 1: an assignment's activation row is the assignment itself
    t: u32,          // tokens in the chunk (at most MAX_T)
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> lanes: array<f32, 64>;

// The activation row of assignment `a`.
fn act_row(a: u32) -> u32 {
    if (p.per_slot != 0u) {
        return a;
    }
    return a / p.k;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let e = wg.y;
    let r = wg.x * 8u + (t >> 3u);
    let lane = t & 7u;
    let valid = r < p.rows;
    var na = 0u;
    var am: array<u32, 16>;
    for (var a = 0u; a < p.t * p.k; a++) {
        if (ids[a] == e && na < MAX_T) {
            am[na] = a;
            na = na + 1u;
        }
    }
    if (na == 0u) {
        return;
    }
    var acc: array<f32, 16>;
    if (valid) {
        let base = (e * p.rows + r) * p.cols;
        for (var m = 0u; m < na; m++) {
            let xo = act_row(am[m]) * p.cols;
            for (var c = lane; c < p.cols; c += 8u) {
                acc[m] += w[base + c] * x[xo + c];
            }
        }
    }
    for (var m = 0u; m < na; m++) {
        lanes[t] = acc[m];
        workgroupBarrier();
        if (lane == 0u && valid) {
            let g = t;
            y[am[m] * p.rows + r] = ((lanes[g] + lanes[g + 1u]) + (lanes[g + 2u] + lanes[g + 3u]))
                 + ((lanes[g + 4u] + lanes[g + 5u]) + (lanes[g + 6u] + lanes[g + 7u]));
        }
        workgroupBarrier();
    }
}
