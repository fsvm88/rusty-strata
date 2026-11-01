// QSA block scores (spec S19-R111, S04-R060): one thread per complete past block, `dim` a multiple of 8. The score is
// `sum over heads of relu(dot(q_head, pooled_block))`, the dot in `dot_f32_scalar`'s eight-lane order (the CPU's
// `ops::dot`) and the heads summed in order (the first term without an add), exactly as `qsa::select_with` scores.

struct Params {
    n_blocks: u32,
    n_head: u32,
    dim: u32,     // indexer key length, a multiple of 8
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> qn: array<f32>;
@group(0) @binding(1) var<storage, read> pooled: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= p.n_blocks) {
        return;
    }
    var sum = 0.0;
    for (var h = 0u; h < p.n_head; h++) {
        let qb = h * p.dim;
        let kb = b * p.dim;
        var acc: array<f32, 8>;
        for (var c = 0u; c < p.dim / 8u; c++) {
            for (var j = 0u; j < 8u; j++) {
                acc[j] += qn[qb + c * 8u + j] * pooled[kb + c * 8u + j];
            }
        }
        let d = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        let s = max(d, 0.0);
        if (h == 0u) {
            sum = s;
        } else {
            sum = sum + s;
        }
    }
    scores[b] = sum;
}
