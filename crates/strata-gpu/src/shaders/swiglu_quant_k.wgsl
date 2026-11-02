// act = silu(g) * u over nblocks * 256 values, kept as f32 in `act`, and quantised per 256 values into qa/da with the
// Q8_K rule (spec S19-R028; the helper is q8k_common.wgsl). One workgroup per block.

struct Params {
    nblocks: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> g: array<f32>;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> act: array<f32>;
@group(0) @binding(3) var<storage, read_write> qa: array<u32>;
@group(0) @binding(4) var<storage, read_write> da: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg.x;
    let t = lid.x;
    let valid = b < p.nblocks;
    var v = 0.0;
    if (valid) {
        let e = b * 256u + t;
        let x = g[e];
        v = (x / (1.0 + exp_ggml(-x))) * u[e];
        act[e] = v;
    }
    q8k_block(v, t, b, valid);
}
