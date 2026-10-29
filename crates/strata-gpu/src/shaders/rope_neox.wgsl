// NEOX rotation of rows of `hd` values (S19-R006, n_rot = hd): pair i rotates (x[i], x[i + hd/2]) by the angle whose
// (cos, sin) is cs[2i], cs[2i+1] (computed on the host for this token's position). The output row r is written at
// element tok.pos * stride + r * hd. stride = 0 writes a scratch buffer; stride = n_kv * hd appends to the KV cache.

struct Params {
    rows: u32,
    hd: u32,
    stride: u32,
    _pad: u32,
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
    let at = r * p.hd + i;
    let x0 = src[at];
    let x1 = src[at + half];
    let off = tok.pos * p.stride + at;
    dst[off] = x0 * c - x1 * s;
    dst[off + half] = x0 * s + x1 * c;
}
