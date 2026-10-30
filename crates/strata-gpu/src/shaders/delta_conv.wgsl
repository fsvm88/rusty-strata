// Causal depthwise conv over [history | qkv] with SiLU, and the history shift (strata_engine::deltanet::conv_step,
// spec S04-R030). One thread per channel: the channels are independent, so each thread reads and shifts only its own
// column of the history. Per channel ch, with km1 = kernel - 1:
//   acc = sum_{k < km1} hist[k][ch] * w[ch][k]  +  qkv[ch] * w[ch][km1]        (same order as the CPU loop)
//   out[ch] = acc / (1 + e^-acc)
//   hist[k][ch] = hist[k+1][ch] for k < km1 - 1, hist[km1-1][ch] = qkv[ch]
// The placeholders are plain values here: conv_dim and kernel come in the uniform.

struct Params {
    conv_dim: u32,
    kernel: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> hist: array<f32>; // [kernel-1][conv_dim], oldest first
@group(0) @binding(1) var<storage, read> qkv: array<f32>;        // [conv_dim]
@group(0) @binding(2) var<storage, read> w: array<f32>;          // [conv_dim][kernel]
@group(0) @binding(3) var<storage, read_write> outv: array<f32>; // [conv_dim]
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    if (ch >= p.conv_dim) {
        return;
    }
    let cd = p.conv_dim;
    let km1 = p.kernel - 1u;
    var acc = 0.0;
    for (var k = 0u; k < km1; k++) {
        acc += hist[k * cd + ch] * w[ch * p.kernel + k];
    }
    let x = qkv[ch];
    acc += x * w[ch * p.kernel + km1];
    outv[ch] = acc / (1.0 + exp(-acc));
    // shift in place: this thread owns column ch, and row k+1 is still old when row k is written
    for (var k = 0u; k + 1u < km1; k++) {
        hist[k * cd + ch] = hist[(k + 1u) * cd + ch];
    }
    if (km1 > 0u) {
        hist[(km1 - 1u) * cd + ch] = x;
    }
}
