// act = silu(gate) * up over n values, and act quantised per 32 values with the rule of quant_q8_0.wgsl (S19-R016).
// One thread per 32-value block. act (f32) is kept for the trace; qa and da are the down projection's input.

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

fn round_half_away(v: f32) -> f32 {
    return sign(v) * floor(abs(v) + 0.5);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= p.nblocks) {
        return;
    }
    var vals: array<f32, 32>;
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) {
        let x = g[b * 32u + i];
        let v = (x / (1.0 + exp_ggml(-x))) * u[b * 32u + i];
        vals[i] = v;
        act[b * 32u + i] = v;
        amax = max(amax, abs(v));
    }
    let d = amax / 127.0;
    let id = select(0.0, 1.0 / d, d != 0.0);
    da[b] = f16_round(d);
    for (var w = 0u; w < 8u; w++) {
        var word = 0u;
        for (var j = 0u; j < 4u; j++) {
            let q = i32(clamp(round_half_away(vals[w * 4u + j] * id), -127.0, 127.0));
            word = word | ((bitcast<u32>(q) & 0xFFu) << (8u * j));
        }
        qa[b * 8u + w] = word;
    }
}
