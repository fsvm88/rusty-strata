// Tiled (chunk) f32 matvec (spec S19-R107): as matvec_f32.wgsl for `t` tokens. Per token the summation order of
// dot_f32_scalar: eight lanes, lane j sums the columns c = j mod 8 in increasing order, then the fixed 8-term tree
// ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7)). A workgroup of 64 threads covers 8 rows; the weight row is read once for the
// chunk. `cols` must be a multiple of 8 and `t` at most 16. Output `y[token * rows + row]`.

const MAX_T: u32 = 16u;

struct Params {
    rows: u32,
    cols: u32,
    t: u32,
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> lanes: array<f32, 1024>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let r = wg.x * 8u + (t >> 3u);
    let lane = t & 7u;
    let valid = r < p.rows;
    let n = min(p.t, MAX_T);
    var acc: array<f32, 16>;
    if (valid) {
        let base = r * p.cols;
        for (var ti = 0u; ti < n; ti++) {
            for (var c = lane; c < p.cols; c += 8u) {
                acc[ti] += w[base + c] * x[ti * p.cols + c];
            }
        }
    }
    for (var ti = 0u; ti < n; ti++) {
        lanes[ti * 64u + t] = acc[ti];
    }
    workgroupBarrier();
    if (lane == 0u && valid) {
        for (var ti = 0u; ti < n; ti++) {
            let g = ti * 64u + t;
            y[ti * p.rows + r] = ((lanes[g] + lanes[g + 1u]) + (lanes[g + 2u] + lanes[g + 3u]))
                 + ((lanes[g + 4u] + lanes[g + 5u]) + (lanes[g + 6u] + lanes[g + 7u]));
        }
    }
}
