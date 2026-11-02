// Single-token GQA attention over a **residency-windowed** device KV cache (S07-R005): as `attention_decode.wgsl`, with
// the newest `p.slots` cells in kc/vc (a ring, cell `c` at slot `c % slots`) and the older cells in the host-visible
// history buffers kc_hist/vc_hist at their absolute index. The loop walks every cell 0..n_cells in the same order and
// reads the same value either way, so the result is the full kernel's bit for bit. The no-window path keeps using
// `attention_decode.wgsl` itself, so its code is unchanged.
// Storage writes are made visible between phases with storageBarrier() together with workgroupBarrier().

struct Params {
    n_head: u32,
    n_kv: u32,
    hd: u32,
    max_ctx: u32,
    scale: f32,
    slots: u32,
    _p1: u32,
    _p2: u32,
}

struct Tok {
    pos: u32,
    n_cells: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<f32>;
@group(0) @binding(2) var<storage, read> vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> sc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;
@group(0) @binding(6) var<uniform> tok: Tok;
@group(0) @binding(7) var<storage, read> kc_hist: array<f32>;
@group(0) @binding(8) var<storage, read> vc_hist: array<f32>;

var<workgroup> red: array<f32, 256>;

fn sync_all() {
    storageBarrier();
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = lid.x;
    let group = p.n_head / p.n_kv;
    let kvh = h / group;
    let n = tok.n_cells;
    let qbase = h * p.hd;
    let sbase = h * p.max_ctx;
    let kvstride = p.n_kv * p.hd;
    // the first cell still in the window; cells below it are read from the history
    let ws = select(0u, n - p.slots, n > p.slots);

    // scores and their maximum
    var mx = -3.0e38;
    for (var j = t; j < n; j += 256u) {
        var dotv = 0.0;
        if (j >= ws) {
            let kb = (j % p.slots) * kvstride + kvh * p.hd;
            for (var d = 0u; d < p.hd; d++) {
                dotv += q[qbase + d] * kc[kb + d];
            }
        } else {
            let kb = j * kvstride + kvh * p.hd;
            for (var d = 0u; d < p.hd; d++) {
                dotv += q[qbase + d] * kc_hist[kb + d];
            }
        }
        let s = dotv * p.scale;
        sc[sbase + j] = s;
        mx = max(mx, s);
    }
    red[t] = mx;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (t < k) {
            red[t] = max(red[t], red[t + k]);
        }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();

    // exponentials and their sum
    var sum = 0.0;
    for (var j = t; j < n; j += 256u) {
        let e = exp(sc[sbase + j] - m);
        sc[sbase + j] = e;
        sum += e;
    }
    red[t] = sum;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (t < k) {
            red[t] += red[t + k];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    sync_all();

    // weighted sum of values, one output dimension per thread
    for (var d = t; d < p.hd; d += 256u) {
        var acc = 0.0;
        for (var j = 0u; j < n; j++) {
            if (j >= ws) {
                acc += sc[sbase + j] * vc[(j % p.slots) * kvstride + kvh * p.hd + d];
            } else {
                acc += sc[sbase + j] * vc_hist[j * kvstride + kvh * p.hd + d];
            }
        }
        out[qbase + d] = acc * inv;
    }
}
