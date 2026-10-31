// Tiled (chunk) grouped expert Q8_0 matvec (spec S19-R107): as matvec_expert_q8.wgsl for a chunk. The workgroup
// (row `wg.x`, expert `wg.y`) scans the `t * k` assignments of `ids` (token-major) and computes every assignment that
// selected this expert, so its weight block is read once for the chunk. Output `y[assignment * rows + row]`, with the
// per-assignment arithmetic of the one-token kernel (bit-identical per assignment).
// The activation row of an assignment `a` is the token `a / k` (`per_slot == 0`, gate and up) or `a` itself
// (`per_slot == 1`, down).

const MAX_T: u32 = 16u;

struct Params {
    rows: u32,
    blocks: u32,        // Q8_0 blocks per row (cols / 32)
    row_bytes: u32,     // blocks * 34
    k: u32,             // experts per token
    expert_bytes: u32,  // rows * row_bytes
    t: u32,             // tokens in the chunk (at most MAX_T)
    per_slot: u32,      // 1: an assignment's activation row is the assignment itself
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> qa: array<u32>;
@group(0) @binding(2) var<storage, read> da: array<f32>;
@group(0) @binding(3) var<storage, read> ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> isum: array<i32, 256>;
var<workgroup> partial: array<f32, 256>;

// The 4 bytes starting at byte offset `off` of the weight stream (any alignment).
fn byte_word(off: u32) -> u32 {
    let wi = off >> 2u;
    let s = (off & 3u) * 8u;
    let lo = w[wi];
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (w[wi + 1u] << (32u - s));
}

// Signed byte k (0..3) of a word, as i32.
fn i8_at(word: u32, k: u32) -> i32 {
    return bitcast<i32>(word << (24u - 8u * k)) >> 24u;
}

// The activation row of assignment `a`.
fn act_row(a: u32) -> u32 {
    if (p.per_slot != 0u) {
        return a;
    }
    return a / p.k;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x;
    let e = wg.y;
    let t = lid.x;
    let valid = r < p.rows;
    var na = 0u;
    var am: array<u32, 16>;
    for (var a = 0u; a < p.t * p.k; a++) {
        if (ids[a] == e && na < MAX_T) {
            am[na] = a;
            na = na + 1u;
        }
    }
    if (na == 0u) {
        return;
    }
    let base = e * p.expert_bytes + r * p.row_bytes;
    var acc: array<f32, 16>;
    for (var b0 = 0u; b0 < p.blocks; b0 += 32u) {
        let b = b0 + (t >> 3u);
        let l = t & 7u;
        let bvalid = valid && b < p.blocks;
        var si: array<i32, 16>;
        if (bvalid) {
            let wq = byte_word(base + b * 34u + 2u + 4u * l);
            for (var m = 0u; m < na; m++) {
                let aq = qa[(act_row(am[m]) * p.blocks + b) * 8u + l];
                var s = 0i;
                for (var j = 0u; j < 4u; j++) {
                    s += i8_at(wq, j) * i8_at(aq, j);
                }
                si[m] = s;
            }
        } else {
            for (var m = 0u; m < na; m++) {
                si[m] = 0i;
            }
        }
        for (var m = 0u; m < na; m++) {
            isum[t] = si[m];
            workgroupBarrier();
            if (t < 32u) {
                let bb = b0 + t;
                if (valid && bb < p.blocks) {
                    var tot = 0i;
                    for (var q = 0u; q < 8u; q++) {
                        tot += isum[t * 8u + q];
                    }
                    let blk = base + bb * 34u;
                    let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[act_row(am[m]) * p.blocks + bb];
                    acc[m] += dall * f32(tot);
                }
            }
            workgroupBarrier();
        }
    }
    for (var m = 0u; m < na; m++) {
        partial[t] = acc[m];
        workgroupBarrier();
        for (var h = 128u; h > 0u; h = h >> 1u) {
            if (t < h) {
                partial[t] = partial[t] + partial[t + h];
            }
            workgroupBarrier();
        }
        if (t == 0u && valid) {
            y[am[m] * p.rows + r] = partial[0];
        }
        workgroupBarrier();
    }
}
