// In-place bias add (spec S19-R052): x[i] += b[i] for i < n. Used on the raw q, k and v projections, before rope and
// before the cache write. Binding 0 is the bias (read only) and binding 1 the values (read write): the two never alias.
// The chunk form (S19-R108, `main_t`) is the same add over `t` token rows: `p.n` = `t * p.p0` (the bias width), token
// `i / p.p0` reads the bias at `i % p.p0`.

struct Params {
    n: u32,
    p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> b: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    x[i] = x[i] + b[i];
}

@compute @workgroup_size(64)
fn main_t(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    x[i] = x[i] + b[i % p.p0];
}
