// One block of one head's attention scores over the streamed K (S07-R005). The residency window keeps the full K/V in
// host RAM; the Stack uploads it in `slots`-cell blocks to `k` (the staging buffer) and this kernel writes the block's
// scores into the same `sc[h * max_ctx + j]` slots the full-resident kernel uses, with the same dot product and scale.
// Block `b` covers the absolute cells `j0 .. j0 + block`. One workgroup per query head.
struct Params {
    n_head: u32,
    n_kv: u32,
    hd: u32,
    max_ctx: u32,
    scale: f32,
    j0: u32,
    block: u32,
    _p: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read_write> sc: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let kvh = h / (p.n_head / p.n_kv);
    let qbase = h * p.hd;
    let sbase = h * p.max_ctx;
    let kvstride = p.n_kv * p.hd;
    for (var jj = lid.x; jj < p.block; jj += 256u) {
        let kb = jj * kvstride + kvh * p.hd;
        var dotv = 0.0;
        for (var d = 0u; d < p.hd; d++) {
            dotv += q[qbase + d] * k[kb + d];
        }
        sc[sbase + p.j0 + jj] = dotv * p.scale;
    }
}
