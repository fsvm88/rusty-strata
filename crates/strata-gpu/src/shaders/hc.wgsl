// Hyper-connection kernels of qwen4exp (spec S19-R091, G6e), the device twin of `Qwen4Exp::hc_mix` and `hc_combine`
// in strata_engine::model4. Four entry points, one pipeline each (see hc.rs):
//
//   hc_norm:    xn[c][i] = (res[c][i] * s_c) * g[c][i], s_c = 1/sqrt(mean_i(res[c][i]^2) + eps); one workgroup per stream.
//               Unlike rmsnorm.wgsl the gain is indexed per stream (the stream's own [E] slice of the [H*E] gain).
//               The sum of squares is f32 in a tree over the workgroup; the CPU sums f64::from(v * v) in f64. The scale
//               is therefore within a few ulp of the CPU's, which the stage accounting in tests/hyper_conn.rs measures.
//   hc_silu:    lo[r] = silu(lo[r] * scale), silu(x) = x / (1 + e^-x), scale = 1/H.
//   hc_gate:    mixed[i] = (sum_c xn[c][i] * sigmoid(gate[c][i])) * scale, summed over c in increasing order from c = 0
//               (the CPU order), sigmoid(x) = 1 / (1 + e^-x).
//   hc_combine: res[c][i] += block[i] * w_c, w_c = sigmoid(inject[c] * scale) * 2 when `has_inject`, else exactly 1
//               (the CPU's sigmoid(0) * 2). In place on res.

struct Params {
    n: u32,
    e: u32,
    eps: f32,
    scale: f32,
}

struct Combine {
    n: u32,
    e: u32,
    scale: f32,
    has_inject: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn hc_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let base = wg.x * p.e;
    let t = lid.x;
    var s = 0.0;
    for (var i = t; i < p.e; i += 256u) {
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
    let scale = 1.0 / sqrt(red[0] / f32(p.e) + p.eps);
    for (var i = t; i < p.e; i += 256u) {
        y[base + i] = (x[base + i] * scale) * g[base + i];
    }
}

// In place on `y` (the bottleneck): y[i] = silu(y[i] * scale), n = rank values.
@compute @workgroup_size(64)
fn hc_silu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.n) {
        let v = y[i] * p.scale;
        y[i] = v / (1.0 + exp(-v));
    }
}

@compute @workgroup_size(64)
fn hc_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.e) {
        // `x` is xn (H*E), `g` is the up projection (H*E), `y` the mixed output (E)
        var acc = x[i] * (1.0 / (1.0 + exp(-g[i])));
        let h = p.n / p.e;
        for (var c = 1u; c < h; c += 1u) {
            let k = c * p.e + i;
            acc += x[k] * (1.0 / (1.0 + exp(-g[k])));
        }
        y[i] = acc * p.scale;
    }
}

// Bindings 4..7: the module-level bindings 0..3 belong to the read entry points.
@group(0) @binding(4) var<storage, read_write> res: array<f32>;
@group(0) @binding(5) var<storage, read> block_out: array<f32>;
@group(0) @binding(6) var<storage, read> inject: array<f32>;
@group(0) @binding(7) var<uniform> cp: Combine;

@compute @workgroup_size(64)
fn hc_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k < cp.n) {
        let c = k / cp.e;
        let i = k - c * cp.e;
        var w = 1.0;
        if (cp.has_inject != 0u) {
            let z = inject[c] * cp.scale;
            w = (1.0 / (1.0 + exp(-z))) * 2.0;
        }
        res[k] = res[k] + block_out[i] * w;
    }
}
