// One gated delta-net step for all value heads (strata_engine::deltanet::delta_step, spec S04-R030).
// One workgroup per value head h; thread j owns row j of the state S[h] (dk x dk, row-major, key index contiguous).
// Per head: q and k of key head kh = h % n_k are L2-normalised (ops::l2_norm: x * rsqrt(mean(x^2) + eps/n) / sqrt(n)),
// q is scaled by 1/sqrt(dk); then, with decay = exp(g[h]):
//   S[j][:] *= decay;  sk = S[j] . k;  d = (v[j] - sk) * beta;  S[j][:] += k * d;  out[j] = S[j] . q
// The placeholder __DK__ is replaced by the head dimension when the pipeline is built (must be a power of two).

const DK: u32 = __DK__;

struct Params {
    n_k: u32,
    n_v: u32,
    _pad0: u32,
    _pad1: u32,
    eps: f32,
    _pad2: f32,
    _pad3: f32,
    _pad4: f32,
}

@group(0) @binding(0) var<storage, read_write> st: array<f32>;   // [n_v][dk][dk]
@group(0) @binding(1) var<storage, read> conv: array<f32>;       // [q (n_k*dk) | k (n_k*dk) | v (n_v*dk)]
@group(0) @binding(2) var<storage, read> gb: array<f32>;        // [g (n_v) | beta (n_v)]
@group(0) @binding(3) var<storage, read_write> outv: array<f32>; // [n_v][dk]
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> qn: array<f32, DK>;
var<workgroup> kn: array<f32, DK>;
var<workgroup> red_q: array<f32, DK>;
var<workgroup> red_k: array<f32, DK>;

@compute @workgroup_size(DK)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let j = lid.x;
    let kh = h % p.n_k;
    let kd = p.n_k * DK;
    let q_in = conv[kh * DK + j];
    let k_in = conv[kd + kh * DK + j];
    red_q[j] = q_in * q_in;
    red_k[j] = k_in * k_in;
    workgroupBarrier();
    for (var s = DK / 2u; s > 0u; s = s >> 1u) {
        if (j < s) {
            red_q[j] = red_q[j] + red_q[j + s];
            red_k[j] = red_k[j] + red_k[j + s];
        }
        workgroupBarrier();
    }
    let n = f32(DK);
    let sq = 1.0 / sqrt(red_q[0] / n + p.eps / n);
    let sk = 1.0 / sqrt(red_k[0] / n + p.eps / n);
    let t = 1.0 / sqrt(n);
    qn[j] = ((q_in * sq) * t) * (1.0 / sqrt(n));
    kn[j] = (k_in * sk) * t;
    workgroupBarrier();

    let decay = exp(gb[h]);
    let beta = gb[p.n_v + h];
    let vj = conv[2u * kd + h * DK + j];
    let base = h * DK * DK + j * DK;
    var skj = 0.0;
    for (var i = 0u; i < DK; i++) {
        let s_old = st[base + i] * decay;
        st[base + i] = s_old;
        skj += s_old * kn[i];
    }
    let d = (vj - skj) * beta;
    var o = 0.0;
    for (var i = 0u; i < DK; i++) {
        let r = st[base + i] + kn[i] * d;
        st[base + i] = r;
        o += r * qn[i];
    }
    outv[h * DK + j] = o;
}
