// QSA block ranks (spec S19-R111): one thread per block counts how many blocks precede it under the CPU's total order
// (score descending, equal scores by lower block index; `qsa::select_with`'s sort), so `rank[b] = #{c: s_c > s_b}` +
// `#{c < b: s_c == s_b}`. O(blocks^2 / 64) comparisons in all, a tiny cost next to the attention it masks.

struct Params {
    n_blocks: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> rank: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= p.n_blocks) {
        return;
    }
    // a NaN score (a poisoned weight or input) never beats a real one: the host reference sorts NaNs last, and WGSL
    // comparisons with NaN are all false, which would otherwise give a NaN block rank 0 (the best)
    let neg_inf = bitcast<f32>(0xff800000u);
    var sb = scores[b];
    if (sb != sb) {
        sb = neg_inf;
    }
    var r = 0u;
    for (var c = 0u; c < p.n_blocks; c++) {
        var sc = scores[c];
        if (sc != sc) {
            sc = neg_inf;
        }
        if (sc > sb || (sc == sb && c < b)) {
            r = r + 1u;
        }
    }
    rank[b] = r;
}
