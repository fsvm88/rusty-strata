// Chunk router decision (spec S19-R107/R108): as route.wgsl, one workgroup per token (`wg.x`). The chunk's logits and
// probabilities are `[t][n]`, the ids and weights `[t][k]`. The per-token body is the one-token kernel's, so every
// token's selection, weights and probabilities are bit-identical.

struct Params {
    n: u32,
    k: u32,
    norm: u32,
    t: u32,   // tokens in the chunk (the grid's x)
}

@group(0) @binding(0) var<storage, read> lg: array<f32>;
@group(0) @binding(1) var<storage, read_write> probs: array<f32>;
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> wts: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;
var<workgroup> rid: array<u32, 256>;
var<workgroup> sel: array<u32, 16>;
var<workgroup> selw: array<f32, 16>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ti = wg.x;
    if (ti >= p.t) {
        return;
    }
    let t = lid.x;
    let lbase = ti * p.n;
    let ibase = ti * p.k;

    // maximum of the logits
    var mx = -3.0e38;
    for (var i = t; i < p.n; i += 256u) {
        mx = max(mx, lg[lbase + i]);
    }
    red[t] = mx;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) {
        if (t < h) {
            red[t] = max(red[t], red[t + h]);
        }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();

    // exponentials and their sum; probabilities are e * (1 / sum), as ops::softmax
    var sm = 0.0;
    for (var i = t; i < p.n; i += 256u) {
        let e = exp_ggml(lg[lbase + i] - m);
        probs[lbase + i] = e;
        sm += e;
    }
    red[t] = sm;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) {
        if (t < h) {
            red[t] += red[t + h];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    workgroupBarrier();
    for (var i = t; i < p.n; i += 256u) {
        probs[lbase + i] = probs[lbase + i] * inv;
    }
    // the probabilities above are read by other threads below: order the storage writes first
    storageBarrier();
    workgroupBarrier();

    // top-k: round s picks the largest unselected probability, lower index on equal values. After the reduction red[0]
    // holds the winner's probability exactly (the reduction moves pairs), so the weight needs no second read.
    for (var s = 0u; s < p.k; s++) {
        var bv = -1.0;
        var bi = 0xFFFFFFFFu;
        for (var i = t; i < p.n; i += 256u) {
            var taken = false;
            for (var q = 0u; q < s; q++) {
                if (sel[q] == i) {
                    taken = true;
                }
            }
            if (!taken) {
                let v = probs[lbase + i];
                if (v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
        red[t] = bv;
        rid[t] = bi;
        workgroupBarrier();
        for (var h = 128u; h > 0u; h = h >> 1u) {
            if (t < h) {
                let ov = red[t + h];
                let oi = rid[t + h];
                if (ov > red[t] || (ov == red[t] && oi < rid[t])) {
                    red[t] = ov;
                    rid[t] = oi;
                }
            }
            workgroupBarrier();
        }
        if (t == 0u) {
            // see route.wgsl: a non-finite logit row selects nothing, which must not become an expert id of 0xFFFFFFFF
            if (rid[0] == 0xFFFFFFFFu) {
                sel[s] = 0u;
                selw[s] = 0.0;
            } else {
                sel[s] = rid[0];
                selw[s] = red[0];
            }
        }
        workgroupBarrier();
    }

    // renormalisation: sum over the slots in order, floored as route_traced (6.1035156e-5); thread 0 writes the outputs
    if (t == 0u) {
        var sum = 0.0;
        for (var s = 0u; s < p.k; s++) {
            sum += selw[s];
        }
        let d = max(sum, 6.1035156e-5);
        for (var s = 0u; s < p.k; s++) {
            var w = selw[s];
            if (p.norm != 0u) {
                w = w / d;
            }
            ids[ibase + s] = sel[s];
            wts[ibase + s] = w;
        }
    }
}
