// The residency-windowed V append (S07-R005): as `copy_pos` in `ewise.wgsl`, with the destination cell's ring slot
// `tok.pos % slots` instead of the absolute position. The plain path keeps `copy_pos`.
struct Params {
    n: u32,
    slots: u32,
    _p0: u32,
    _p1: u32,
}

struct Tok {
    pos: u32,
    n_cells: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var<uniform> tok: Tok;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.n) {
        o[(tok.pos % p.slots) * p.n + i] = a[i];
    }
}
