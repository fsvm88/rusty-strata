// out[i] = x1[i] + acc[i] when residual != 0, out[i] = acc[i] otherwise (S19-R092: the MoE block has no residual), with
// acc = sum over slots s of wts[s] * down[s][i] in slot order (the first term without an add, as moe_forward_routed_with),
// then, when shared != 0, + sigmoid(sg[0]) * sh[i] (S19-R017, S04-R040). x1 is not read when residual == 0.

struct Params {
    n: u32,
    k: u32,
    has_sh: u32,
    residual: u32,
}

@group(0) @binding(0) var<storage, read> x1: array<f32>;
@group(0) @binding(1) var<storage, read> down: array<f32>;
@group(0) @binding(2) var<storage, read> wts: array<f32>;
@group(0) @binding(3) var<storage, read> sh: array<f32>;
@group(0) @binding(4) var<storage, read> sg: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    var acc = 0.0;
    for (var s = 0u; s < p.k; s++) {
        let v = down[s * p.n + i] * wts[s];
        if (s == 0u) {
            acc = v;
        } else {
            acc = acc + v;
        }
    }
    if (p.has_sh != 0u) {
        acc = acc + sh[i] * (1.0 / (1.0 + exp(-sg[0])));
    }
    if (p.residual != 0u) {
        out[i] = x1[i] + acc;
    } else {
        out[i] = acc;
    }
}
