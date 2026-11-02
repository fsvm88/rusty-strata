// Chunk GQA attention (spec S19-R107/R108): as attention_decode.wgsl for `t` tokens in one dispatch. The workgroup is
// (token `wg.x`, query head `wg.y`); the token attends cells `0..pos0 + token + 1` of the shared KV cache. The chunk's
// queries and outputs are token-major (`[t][n_head][hd]`) and the score scratch is `[t][n_head][max_ctx]`. The kernel
// body is the one-token kernel's, with the token's base offsets, so every (token, head) is bit-identical.

struct Params {
    n_head: u32,
    n_kv: u32,
    hd: u32,
    max_ctx: u32,
    scale: f32,
    t: u32,   // tokens in the chunk
    _p0: u32,
    _p1: u32,
}

struct Run {
    pos0: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<f32>;
@group(0) @binding(2) var<storage, read> vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> sc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> run: Run;

var<workgroup> red: array<f32, 256>;

fn sync_all() {
    storageBarrier();
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ti = wg.x;
    let h = wg.y;
    if (ti >= p.t) {
        return;
    }
    let t = lid.x;
    let group = p.n_head / p.n_kv;
    let kvh = h / group;
    let n = run.pos0 + ti + 1u;
    let qbase = ti * p.n_head * p.hd + h * p.hd;
    let sbase = (ti * p.n_head + h) * p.max_ctx;
    let kvstride = p.n_kv * p.hd;

    // scores and their maximum
    var mx = -3.0e38;
    for (var j = t; j < n; j += 256u) {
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
            acc += sc[sbase + j] * vc[j * kvstride + kvh * p.hd + d];
        }
        out[qbase + d] = acc * inv;
    }
}
