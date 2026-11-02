// The softmax over the streamed attention's scores (S07-R005), copied from `attention_decode.wgsl`'s phases 1-2 so the
// arithmetic is the full-resident kernel's bit for bit: the per-thread sequences (j = t, t + 256, ...), the workgroup
// tree reductions and `inv = 1 / sum`. One workgroup per query head; `sc` holds the scores (and then the exps), and
// `inv[h]` receives the inverse of the sum.
struct Params {
    n_head: u32,
    max_ctx: u32,
    n: u32,
    _p: u32,
}

@group(0) @binding(0) var<storage, read_write> sc: array<f32>;
@group(0) @binding(1) var<storage, read_write> inv: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = lid.x;
    let sbase = h * p.max_ctx;

    var mx = -3.0e38;
    for (var j = t; j < p.n; j += 256u) {
        mx = max(mx, sc[sbase + j]);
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

    var sum = 0.0;
    for (var j = t; j < p.n; j += 256u) {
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
    inv[h] = 1.0 / red[0];
}
