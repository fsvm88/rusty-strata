// Gated head norm of the delta net (strata_engine::blocks::gated_head_norm, spec S04-R030). One workgroup per value
// head h, __HD__ threads (the head dimension, a power of two; replaced when the pipeline is built). With
// s_h = 1 / sqrt(mean(o[h]^2) + eps):
//   out[h][j] = ((o[h][j] * s_h) * norm[j]) * act(z[h][j])
// act = silu(z) = z / (1 + e^-z) when p.silu != 0, else sigmoid(z) = 1 / (1 + e^-z).
// The sum of squares is an f32 tree reduction (the CPU sums in f64), so results differ by float rounding only.

const HD: u32 = __HD__;

struct Params {
    silu: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> o: array<f32>;          // [n_v][HD]
@group(0) @binding(1) var<storage, read> z: array<f32>;          // [n_v][HD]
@group(0) @binding(2) var<storage, read> norm: array<f32>;       // [HD]
@group(0) @binding(3) var<storage, read_write> out: array<f32>;  // [n_v][HD]
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> red: array<f32, HD>;

@compute @workgroup_size(HD)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = lid.x;
    let idx = wg.x * HD + j;
    let v = o[idx];
    red[j] = v * v;
    workgroupBarrier();
    for (var s = HD / 2u; s > 0u; s = s >> 1u) {
        if (j < s) {
            red[j] = red[j] + red[j + s];
        }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(red[0] / f32(HD) + p.eps);
    let zv = z[idx];
    let sg = 1.0 / (1.0 + exp(-zv));
    let act = select(sg, zv / (1.0 + exp(-zv)), p.silu != 0u);
    out[idx] = ((v * scale) * norm[j]) * act;
}
