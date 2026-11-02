// One block of the streamed attention's weighted value sum (S07-R005). The full kernel's per-output loop is
// `acc = 0; for j = 0..n { acc += sc[j] * v[j] }`; here each block adds its cells in increasing j to the persistent
// `acc[h * hd + d]`, so the addition order and the rounding are the full-resident kernel's. One workgroup per head.
struct Params {
    n_head: u32,
    n_kv: u32,
    hd: u32,
    max_ctx: u32,
    j0: u32,
    block: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> sc: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> acc: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let kvh = h / (p.n_head / p.n_kv);
    let sbase = h * p.max_ctx;
    let kvstride = p.n_kv * p.hd;
    for (var d = lid.x; d < p.hd; d += 256u) {
        // the first block starts the sum, so no separate zeroing pass is needed
        var a = 0.0;
        if (p.j0 > 0u) {
            a = acc[h * p.hd + d];
        }
        for (var jj = 0u; jj < p.block; jj++) {
            a += sc[sbase + p.j0 + jj] * v[jj * kvstride + kvh * p.hd + d];
        }
        acc[h * p.hd + d] = a;
    }
}
