// y[r] = sum_c w[r][c] * x[c] for f32 rows, in the summation order of strata_gguf::vecdot::dot_f32_scalar (S19-R013):
// eight lanes, lane j sums the columns c = j mod 8 in increasing order, then ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7)).
// A workgroup of 64 threads covers 8 rows: thread t = 8 * row_in_group + lane. cols must be a multiple of 8.

struct Params {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> lanes: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let r = wg.x * 8u + (t >> 3u);
    let lane = t & 7u;
    let valid = r < p.rows;
    var acc = 0.0;
    if (valid) {
        let base = r * p.cols;
        for (var c = lane; c < p.cols; c += 8u) {
            acc += w[base + c] * x[c];
        }
    }
    lanes[t] = acc;
    workgroupBarrier();
    if (lane == 0u && valid) {
        let g = t;
        y[r] = ((lanes[g] + lanes[g + 1u]) + (lanes[g + 2u] + lanes[g + 3u]))
             + ((lanes[g + 4u] + lanes[g + 5u]) + (lanes[g + 6u] + lanes[g + 7u]));
    }
}
