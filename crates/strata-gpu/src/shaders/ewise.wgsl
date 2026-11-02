// Elementwise ops (S19-R008). add: o = a + b. silu_mul: o = silu(a) * b with silu(x) = x / (1 + e^-x), a = gate, b = up.
// copy_pos: o[tok.pos * n + i] = a[i], the V append into the device cache. copy_pos_t (S19-R108): the chunk's V append,
// one flat grid over `t * row` values: value `i % row` of token `i / row` goes to `o[(pos0 + ti) * row + ...]`.

struct Params {
    n: u32,
    pos0: u32,
    row: u32,
    _p2: u32,
}

struct Run {
    pos0: u32,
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

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.n) {
        o[i] = a[i] + b[i];
    }
}

@compute @workgroup_size(64)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.n) {
        let x = a[i];
        o[i] = (x / (1.0 + exp_ggml(-x))) * b[i];
    }
}

@group(0) @binding(4) var<uniform> tok: Tok;

@compute @workgroup_size(64)
fn copy_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.n) {
        o[tok.pos * p.n + i] = a[i];
    }
}

// The chunk's V append (S19-R108): `p.n` = `t * p.row`; token `ti`'s values go to the KV cell `run.pos0 + ti`.
@group(0) @binding(4) var<uniform> run: Run;

@compute @workgroup_size(64)
fn copy_pos_t(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.n) {
        let ti = i / p.row;
        o[(run.pos0 + ti) * p.row + (i % p.row)] = a[i];
    }
}
