// Partial NEOX rope for the gated full-attention mixer (spec S19-R091, G6d). Rows of `hd` values; the first n_rot values
// of each row rotate with pair i = (i, i + n_rot/2) and the angle table cs[2i], cs[2i+1] of the host (already zero-angle
// on the imrope extra track). Values past n_rot pass through. Element (r, j) is written to
// dst[tok.pos * stride + r * hd + j], so stride 0 writes a scratch row and stride n_kv * hd appends to the KV cache.
// One thread per element: every output reads only src and cs, so there are no races.

struct RopeParams {
    rows: u32,
    hd: u32,
    n_rot: u32,
    stride: u32,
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
@group(0) @binding(3) var<uniform> p: RopeParams;
@group(0) @binding(4) var<uniform> tok: Tok;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.rows * p.hd) {
        return;
    }
    let at = (idx / p.hd) * p.hd;
    let j = idx % p.hd;
    let half = p.n_rot / 2u;
    var v = src[at + j];
    if (j < half) {
        let c = cs[2u * j];
        let s = cs[2u * j + 1u];
        v = src[at + j] * c - src[at + j + half] * s;
    } else if (j < p.n_rot) {
        let i = j - half;
        let c = cs[2u * i];
        let s = cs[2u * i + 1u];
        v = src[at + i] * s + src[at + j] * c;
    }
    dst[tok.pos * p.stride + idx] = v;
}
