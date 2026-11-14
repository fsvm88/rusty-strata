// Router decision of one token (S19-R014): softmax over the n logits, k rounds of argmax over (probability, index) with
// equal probabilities going to the lower index (the order of strata_engine::moe::top_k), and the selected weights,
// renormalised when norm != 0 as strata_engine::moe::route_traced does. One workgroup of 256 threads, strided over the
// experts, so any n >= k works. Outputs: probs[n] (trace), ids[k] (slot order), wts[k].
// Ordering: the selection and its probabilities live in workgroup memory (written by thread 0, read after a
// workgroupBarrier). The probabilities are written to storage by other threads, so they are read only after a
// storageBarrier together with a workgroupBarrier.

struct Params {
    n: u32,
    k: u32,
    norm: u32,
    _p: u32,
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
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;

    // maximum of the logits
    var mx = -3.0e38;
    for (var i = t; i < p.n; i += 256u) {
        mx = max(mx, lg[i]);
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
        let e = exp_ggml(lg[i] - m);
        probs[i] = e;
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
        probs[i] = probs[i] * inv;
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
                let v = probs[i];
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
            // A non-finite logit row (a corrupt router tensor) leaves every comparison false, so no candidate is ever
            // selected. Writing 0xFFFFFFFF as an expert id made the expert kernels read a wrapped weight offset (or
            // silently run expert 0 with the -1 weight). A zero weight keeps the row finite and in range instead.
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
            ids[s] = sel[s];
            wts[s] = w;
        }
    }
}
