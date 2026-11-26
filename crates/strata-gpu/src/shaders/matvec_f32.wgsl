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
        // thirty-two loads of the lane's columns are issued before the thirty-two additions (which keep the lane's order, c increasing):
        // a load-then-add loop waited one memory latency per column (130 us for a 48 x 5120 matrix)
        var c = lane;
        for (; c + 248u < p.cols; c += 256u) {
            let w0 = w[base + c + 0u];
            let w1 = w[base + c + 8u];
            let w2 = w[base + c + 16u];
            let w3 = w[base + c + 24u];
            let w4 = w[base + c + 32u];
            let w5 = w[base + c + 40u];
            let w6 = w[base + c + 48u];
            let w7 = w[base + c + 56u];
            let w8 = w[base + c + 64u];
            let w9 = w[base + c + 72u];
            let w10 = w[base + c + 80u];
            let w11 = w[base + c + 88u];
            let w12 = w[base + c + 96u];
            let w13 = w[base + c + 104u];
            let w14 = w[base + c + 112u];
            let w15 = w[base + c + 120u];
            let w16 = w[base + c + 128u];
            let w17 = w[base + c + 136u];
            let w18 = w[base + c + 144u];
            let w19 = w[base + c + 152u];
            let w20 = w[base + c + 160u];
            let w21 = w[base + c + 168u];
            let w22 = w[base + c + 176u];
            let w23 = w[base + c + 184u];
            let w24 = w[base + c + 192u];
            let w25 = w[base + c + 200u];
            let w26 = w[base + c + 208u];
            let w27 = w[base + c + 216u];
            let w28 = w[base + c + 224u];
            let w29 = w[base + c + 232u];
            let w30 = w[base + c + 240u];
            let w31 = w[base + c + 248u];
            let x0 = x[c + 0u];
            let x1 = x[c + 8u];
            let x2 = x[c + 16u];
            let x3 = x[c + 24u];
            let x4 = x[c + 32u];
            let x5 = x[c + 40u];
            let x6 = x[c + 48u];
            let x7 = x[c + 56u];
            let x8 = x[c + 64u];
            let x9 = x[c + 72u];
            let x10 = x[c + 80u];
            let x11 = x[c + 88u];
            let x12 = x[c + 96u];
            let x13 = x[c + 104u];
            let x14 = x[c + 112u];
            let x15 = x[c + 120u];
            let x16 = x[c + 128u];
            let x17 = x[c + 136u];
            let x18 = x[c + 144u];
            let x19 = x[c + 152u];
            let x20 = x[c + 160u];
            let x21 = x[c + 168u];
            let x22 = x[c + 176u];
            let x23 = x[c + 184u];
            let x24 = x[c + 192u];
            let x25 = x[c + 200u];
            let x26 = x[c + 208u];
            let x27 = x[c + 216u];
            let x28 = x[c + 224u];
            let x29 = x[c + 232u];
            let x30 = x[c + 240u];
            let x31 = x[c + 248u];
            acc += w0 * x0;
            acc += w1 * x1;
            acc += w2 * x2;
            acc += w3 * x3;
            acc += w4 * x4;
            acc += w5 * x5;
            acc += w6 * x6;
            acc += w7 * x7;
            acc += w8 * x8;
            acc += w9 * x9;
            acc += w10 * x10;
            acc += w11 * x11;
            acc += w12 * x12;
            acc += w13 * x13;
            acc += w14 * x14;
            acc += w15 * x15;
            acc += w16 * x16;
            acc += w17 * x17;
            acc += w18 * x18;
            acc += w19 * x19;
            acc += w20 * x20;
            acc += w21 * x21;
            acc += w22 * x22;
            acc += w23 * x23;
            acc += w24 * x24;
            acc += w25 * x25;
            acc += w26 * x26;
            acc += w27 * x27;
            acc += w28 * x28;
            acc += w29 * x29;
            acc += w30 * x30;
            acc += w31 * x31;
        }
        for (; c < p.cols; c += 8u) {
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
