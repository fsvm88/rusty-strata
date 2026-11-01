// QSA block key (spec S19-R110, S04-R060): the token that completes a block of `ratio` cells pools that block's raw
// indexer keys, normalises the pooled vector (RMS with `k_norm`) and rotates it with the partial NEOX rope at the
// block's first position, writing `pooled[block]`. One workgroup of 256 threads (`dim <= 256`), the CPU's order:
// the block's rows are added in order per dimension, the sum multiplied by `1/ratio` once, then `(v * scale) * gain`,
// then the pair rotation with the host angle table `cs` (the extra-track angles are zero only for the query's sections;
// keys use every pair at the block start, so `cs` here is the plain table).

struct Params {
    dim: u32,     // indexer key length (values per key), at most 256
    ratio: u32,   // cells per block
    block: u32,   // the completing block's index
    n_rot: u32,   // rotated dimensions per key (even, at most `dim`)
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(1) var<storage, read> gain: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read_write> pooled: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> pv: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let live = t < p.dim;
    // the block's raw keys, added in row order
    var v = 0.0;
    if (live) {
        let first = p.block * p.ratio;
        var acc = raw[first * p.dim + t];
        for (var i = 1u; i < p.ratio; i++) {
            acc += raw[(first + i) * p.dim + t];
        }
        v = acc * (1.0 / f32(p.ratio));
        pv[t] = v;
    }
    // the sum of squares over the pooled vector (f32 tree; inactive lanes contribute 0)
    red[t] = select(0.0, v * v, live);
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (t < k) {
            red[t] += red[t + k];
        }
        workgroupBarrier();
    }
    if (!live) {
        return;
    }
    let scale = 1.0 / sqrt(red[0] / f32(p.dim) + p.eps);
    let n = (v * scale) * gain[t];
    var out = n;
    let half = p.n_rot / 2u;
    if (t < half) {
        out = n * cs[2u * t] - ((pv[t + half] * scale) * gain[t + half]) * cs[2u * t + 1u];
    } else if (t < p.n_rot) {
        let i = t - half;
        out = ((pv[i] * scale) * gain[i]) * cs[2u * i + 1u] + n * cs[2u * i];
    }
    pooled[p.block * p.dim + t] = out;
}
