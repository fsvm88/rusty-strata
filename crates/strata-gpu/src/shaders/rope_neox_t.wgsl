// Chunk NEOX/NORM rope (spec S19-R107/R108): as rope_neox.wgsl for `t` tokens. The angle table is `[t][hd]` (token
// `ti`'s table at `ti * hd`), the source rows are token-major (`src[ti * rows * hd + r * hd ..]`), and the destination
// is the token's chunk scratch (`stride == 0`: `dst[ti * rows * hd + ...]`) or the KV cache cell of its position
// (`stride != 0`: `dst[(pos0 + ti) * stride + ...]`). `pos0` is read from the per-run `Run` uniform (the chunk graph is
// built once and runs at different positions). Per (token, head) the arithmetic and the table values are the one-token
// kernel's.

struct Params {
    rows: u32,
    hd: u32,
    stride: u32,
    norm: u32,
    t: u32,   // tokens in the chunk
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

struct Run {
    pos0: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> cs: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var<uniform> run: Run;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = p.hd / 2u;
    let idx = gid.x;
    if (idx >= p.t * p.rows * half) {
        return;
    }
    let ti = idx / (p.rows * half);
    let rem = idx % (p.rows * half);
    let r = rem / half;
    let i = rem % half;
    let c = cs[ti * p.hd + 2u * i];
    let s = cs[ti * p.hd + 2u * i + 1u];
    // the source row in the chunk layout, and the destination row (the token's own scratch block, or the KV cell of
    // its position)
    let row = ti * p.rows * p.hd + r * p.hd;
    let dbase = select((run.pos0 + ti) * p.stride + r * p.hd, row, p.stride == 0u);
    if (p.norm == 1u) {
        // NORM: pair i is the adjacent elements (2i, 2i+1) of the row (S19-R052)
        let x0 = src[row + 2u * i];
        let x1 = src[row + 2u * i + 1u];
        dst[dbase + 2u * i] = x0 * c - x1 * s;
        dst[dbase + 2u * i + 1u] = x0 * s + x1 * c;
        return;
    }
    let x0 = src[row + i];
    let x1 = src[row + i + half];
    dst[dbase + i] = x0 * c - x1 * s;
    dst[dbase + i + half] = x0 * s + x1 * c;
}
