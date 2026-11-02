// As `rope_neox.wgsl`, for a residency-windowed KV cache (S07-R005): the destination row is `(tok.pos % p.slots)`, the
// ring slot of the token, instead of `tok.pos`. The angle table is still indexed by the absolute position. The plain
// path keeps using `rope_neox.wgsl`, so its code is unchanged.

struct Params {
    rows: u32,
    hd: u32,
    stride: u32,
    norm: u32,
    slots: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

struct Tok {
    pos: u32,
    n_cells: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> cs: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var<uniform> tok: Tok;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = p.hd / 2u;
    let idx = gid.x;
    if (idx >= p.rows * half) {
        return;
    }
    let r = idx / half;
    let i = idx % half;
    let c = cs[2u * i];
    let s = cs[2u * i + 1u];
    if (p.norm == 1u) {
        // NORM: pair i is the adjacent elements (2i, 2i+1) of the row (S19-R052)
        let at = r * p.hd + 2u * i;
        let x0 = src[at];
        let x1 = src[at + 1u];
        let off = (tok.pos % p.slots) * p.stride + at;
        dst[off] = x0 * c - x1 * s;
        dst[off + 1u] = x0 * s + x1 * c;
        return;
    }
    let at = r * p.hd + i;
    let x0 = src[at];
    let x1 = src[at + half];
    let off = (tok.pos % p.slots) * p.stride + at;
    dst[off] = x0 * c - x1 * s;
    dst[off + half] = x0 * s + x1 * c;
}
