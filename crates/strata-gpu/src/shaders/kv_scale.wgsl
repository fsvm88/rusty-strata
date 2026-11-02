// The last step of the streamed attention (S07-R005): `out = acc * inv`, the full kernel's `out[qbase + d] = acc * inv`
// with the same multiplication. One workgroup per head.
struct Params {
    n_head: u32,
    hd: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> acc: array<f32>;
@group(0) @binding(1) var<storage, read> inv: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    for (var d = lid.x; d < p.hd; d += 256u) {
        out[h * p.hd + d] = acc[h * p.hd + d] * inv[h];
    }
}
