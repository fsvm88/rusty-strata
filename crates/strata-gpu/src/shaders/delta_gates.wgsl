// Gates of the delta net per value head (strata_engine::blocks::delta_gates, spec S04-R030):
//   beta = sigmoid(beta_raw) = 1 / (1 + e^-b)
//   g    = softplus(alpha_raw + dt_bias) * a, softplus(x) = x for x > 20, else ln(1 + e^x)
// Writes gb = [g (n) | beta (n)], the layout gdn_step.wgsl reads. One thread per value head.

struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> beta_raw: array<f32>;  // [n]
@group(0) @binding(1) var<storage, read> alpha_raw: array<f32>; // [n]
@group(0) @binding(2) var<storage, read> dt_bias: array<f32>;   // [n]
@group(0) @binding(3) var<storage, read> a_gain: array<f32>;    // [n]
@group(0) @binding(4) var<storage, read_write> gb: array<f32>;   // [g (n) | beta (n)]
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    if (h >= p.n) {
        return;
    }
    gb[p.n + h] = 1.0 / (1.0 + exp(-beta_raw[h]));
    let x = alpha_raw[h] + dt_bias[h];
    let sp = select(log(1.0 + exp(x)), x, x > 20.0);
    gb[h] = sp * a_gain[h];
}
