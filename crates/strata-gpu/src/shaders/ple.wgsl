// Per-layer-embedding block of qwen4exp on the device (spec S19-R097, G6h), the device twin of `ple_block` in
// strata_engine::model4. The per-stream RMS norms are `hc_norm` of hc.wgsl (a per-stream gain slice, as the CPU's
// `grouped`); this file holds the two other steps. Two entry points, one pipeline each (see ple.rs):
//
//   ple_gate:  per stream c (one workgroup of 8 threads): s = dot(key_n[c], query_n[c]) * scale, with scale =
//              1/sqrt(E) computed on the host; gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))); gates[c] = gate;
//              gated[c][i] = value[i] * gate. The dot is the eight-lane order of the engine's `ops::dot` (lane j sums
//              the columns i = j mod 8 in increasing order, then ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))).
//   ple_conv:  one thread per channel ch of the H*E stream: the dilated causal conv over the carried history and the
//              current normalised value, with weights cw[ch][k] (index ch*kern + k), SiLU, then the history shift
//              (the column of ch only: this thread owns it), then res[ch] += gated[ch] + conv[ch].
//              Taps: back = (kern - 1 - k) * dil tokens; back = 0 is `xn` (this token), else the history column
//              hist_cols - back, where hist_cols = (kern - 1) * dil and the history holds the last hist_cols tokens.

struct GateP {
    h: u32,
    e: u32,
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> key_n: array<f32>;   // [H*E]
@group(0) @binding(1) var<storage, read> query_n: array<f32>; // [H*E]
@group(0) @binding(2) var<storage, read> value: array<f32>;   // [E]
@group(0) @binding(3) var<storage, read_write> gated: array<f32>; // [H*E]
@group(0) @binding(4) var<storage, read_write> gates: array<f32>; // [H]
@group(0) @binding(5) var<uniform> gp: GateP;

var<workgroup> lanes: array<f32, 8>;
var<workgroup> gate_w: f32;

@compute @workgroup_size(8)
fn ple_gate(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = wg.x;
    let t = lid.x;
    let base = c * gp.e;
    var acc = 0.0;
    for (var i = t; i < gp.e; i += 8u) {
        acc += key_n[base + i] * query_n[base + i];
    }
    lanes[t] = acc;
    workgroupBarrier();
    if (t == 0u) {
        let s = (((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7])))
            * gp.scale;
        let mag = sqrt(max(abs(s), 1e-6));
        var sg = 0.0;
        if (s > 0.0) {
            sg = 1.0;
        } else if (s < 0.0) {
            sg = -1.0;
        }
        let gate = 1.0 / (1.0 + exp(-(sg * mag)));
        gate_w = gate;
        gates[c] = gate;
    }
    workgroupBarrier();
    let gate = gate_w;
    for (var i = t; i < gp.e; i += 8u) {
        gated[base + i] = value[i] * gate;
    }
}

struct ConvP {
    dh: u32,
    kern: u32,
    dil: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read_write> hist: array<f32>;   // [(kern-1)*dil][dh], oldest first
@group(0) @binding(1) var<storage, read> xn: array<f32>;           // [dh], this token's normalised gated values
@group(0) @binding(2) var<storage, read> cw: array<f32>;           // [dh][kern]
@group(0) @binding(3) var<storage, read> gsrc: array<f32>;         // [dh], the gated values (the residual term)
@group(0) @binding(4) var<storage, read_write> res: array<f32>;    // [H*E] stream, updated in place
@group(0) @binding(5) var<storage, read_write> conv_out: array<f32>; // [dh], after SiLU (diagnostic and residual)
@group(0) @binding(6) var<uniform> cp: ConvP;

@compute @workgroup_size(64)
fn ple_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    if (ch >= cp.dh) {
        return;
    }
    let dh = cp.dh;
    let kern = cp.kern;
    let hist_cols = (kern - 1u) * cp.dil;
    var acc = 0.0;
    for (var k = 0u; k < kern; k++) {
        let back = (kern - 1u - k) * cp.dil;
        var xv = xn[ch];
        if (back != 0u) {
            xv = hist[(hist_cols - back) * dh + ch];
        }
        acc += cw[ch * kern + k] * xv;
    }
    let v = acc / (1.0 + exp(-acc));
    conv_out[ch] = v;
    res[ch] = res[ch] + (gsrc[ch] + v);
    // shift this channel's history one column (oldest out), then append this token's normalised value
    for (var j = 0u; j + 1u < hist_cols; j++) {
        hist[j * dh + ch] = hist[(j + 1u) * dh + ch];
    }
    if (hist_cols > 0u) {
        hist[(hist_cols - 1u) * dh + ch] = xn[ch];
    }
}
