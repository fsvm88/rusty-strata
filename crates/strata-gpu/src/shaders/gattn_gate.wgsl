// The output gate of the gated full-attention mixer (spec S19-R091, G6d): o[i] *= sigmoid(g[i]) for n values, after the
// weighted sum of the attention (attention.rs, `attend_core`).

struct GateParams {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<uniform> p: GateParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.n) {
        o[i] = o[i] * (1.0 / (1.0 + exp(-g[i])));
    }
}
