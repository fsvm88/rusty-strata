// Grouped expert matvec of f32 weights (spec S19-R049): y[slot * rows + r] = sum_c W[e][r][c] * x[slot * x_slot + c],
// with e = ids[slot]. x_slot = 0 for a shared activation, cols for per-slot activations. Summed in the eight-lane order of
// `dot_f32_scalar`, as matvec_f32.wgsl. A workgroup of 64 threads covers 8 rows of one slot (wg.y is the slot).

struct Params {
    rows: u32,
    cols: u32,
    x_slot: u32,
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> lanes: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let slot = wg.y;
    let r = wg.x * 8u + (t >> 3u);
    let lane = t & 7u;
    let valid = r < p.rows;
    var acc = 0.0;
    if (valid) {
        let base = (ids[slot] * p.rows + r) * p.cols;
        let xo = slot * p.x_slot;
        for (var c = lane; c < p.cols; c += 8u) {
            acc += w[base + c] * x[xo + c];
        }
    }
    lanes[t] = acc;
    workgroupBarrier();
    if (lane == 0u && valid) {
        let g = t;
        y[slot * p.rows + r] = ((lanes[g] + lanes[g + 1u]) + (lanes[g + 2u] + lanes[g + 3u]))
             + ((lanes[g + 4u] + lanes[g + 5u]) + (lanes[g + 6u] + lanes[g + 7u]));
    }
}
