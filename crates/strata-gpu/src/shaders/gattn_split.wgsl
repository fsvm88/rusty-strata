// The query/gate split of the gated full-attention mixer (spec S19-R091, G6d): qfull [n_head][2 * hd] holds, per head,
// the query (first hd values) and the output gate (next hd values). Writes q and gate, each [n_head][hd].

struct SplitParams {
    n_head: u32,
    hd: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> qfull: array<f32>;
@group(0) @binding(1) var<storage, read_write> qout: array<f32>;
@group(0) @binding(2) var<storage, read_write> gout: array<f32>;
@group(0) @binding(3) var<uniform> sp: SplitParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sp.n_head * sp.hd) {
        return;
    }
    let h = idx / sp.hd;
    let d = idx % sp.hd;
    qout[idx] = qfull[h * 2u * sp.hd + d];
    gout[idx] = qfull[h * 2u * sp.hd + sp.hd + d];
}
