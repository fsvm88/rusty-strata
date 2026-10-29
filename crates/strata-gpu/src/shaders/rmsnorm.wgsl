// y[r][i] = (x[r][i] * s_r) * g[i], s_r = 1 / sqrt(mean(x[r]^2) + eps). One workgroup per row (S19-R005).
// The sum of squares is f32 (ops::rms_norm_weighted uses f64), so results differ by float rounding only.

struct Params {
    n: u32,
    rows: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * p.n;
    let t = lid.x;
    var s = 0.0;
    for (var i = t; i < p.n; i += 256u) {
        let v = x[base + i];
        s += v * v;
    }
    red[t] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (t < k) {
            red[t] += red[t + k];
        }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(red[0] / f32(p.n) + p.eps);
    for (var i = t; i < p.n; i += 256u) {
        y[base + i] = (x[base + i] * scale) * g[i];
    }
}
