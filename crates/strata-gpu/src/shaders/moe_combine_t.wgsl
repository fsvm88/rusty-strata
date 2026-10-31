// Chunk MoE combine (spec S19-R107/R108): as moe_combine.wgsl, one workgroup per token (`wg.x`). The chunk's x1, sh
// and out are `[t][n]`, the down outputs `[t][k][n]` and the weights `[t][k]`; the per-token arithmetic (slot order,
// the sigmoid term, the residual rule) is the one-token kernel's, so every token's output is bit-identical.

struct Params {
    n: u32,
    k: u32,
    has_sh: u32,
    residual: u32,
    t: u32,   // tokens in the chunk (the grid's x)
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> x1: array<f32>;
@group(0) @binding(1) var<storage, read> down: array<f32>;
@group(0) @binding(2) var<storage, read> wts: array<f32>;
@group(0) @binding(3) var<storage, read> sh: array<f32>;
@group(0) @binding(4) var<storage, read> sg: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ti = wg.y;
    if (ti >= p.t) {
        return;
    }
    let i = wg.x * 64u + lid.x;
    if (i >= p.n) {
        return;
    }
    let obase = ti * p.n;
    let dbase = ti * p.k * p.n;
    let wbase = ti * p.k;
    var acc = 0.0;
    for (var s = 0u; s < p.k; s++) {
        let v = down[dbase + s * p.n + i] * wts[wbase + s];
        if (s == 0u) {
            acc = v;
        } else {
            acc = acc + v;
        }
    }
    if (p.has_sh != 0u) {
        acc = acc + sh[obase + i] * (1.0 / (1.0 + exp(-sg[ti])));
    }
    if (p.residual != 0u) {
        out[obase + i] = x1[obase + i] + acc;
    } else {
        out[obase + i] = acc;
    }
}
