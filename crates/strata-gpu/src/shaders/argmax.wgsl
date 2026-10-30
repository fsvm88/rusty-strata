// Greedy choice over `n` logits (spec S19-R042): the index of the largest value, the lowest index on equal values, and
// the value itself. One workgroup of 256 threads: each thread scans its strided indices in order (a strict comparison
// keeps the earlier index), then a tree reduction compares (value, index) pairs with the same tie rule. The result is
// `out[0]` (the index) and `out[1]` (the value's bits). WGSL leaves NaN unspecified, so the logits must be finite; the
// host tests check that. Other words of `out` are not written.

struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> wv: array<f32, 256>;
var<workgroup> wi: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    var bv = logits[0];
    var bi = 0u;
    for (var i = t; i < p.n; i += 256u) {
        let v = logits[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    wv[t] = bv;
    wi[t] = bi;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            let ov = wv[t + s];
            let oi = wi[t + s];
            if (ov > wv[t] || (ov == wv[t] && oi < wi[t])) {
                wv[t] = ov;
                wi[t] = oi;
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        out[0] = wi[0];
        out[1] = bitcast<u32>(wv[0]);
    }
}
