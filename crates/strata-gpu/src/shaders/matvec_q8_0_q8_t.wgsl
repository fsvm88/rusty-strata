// Tiled (chunk) Q8_0 matvec (spec S19-R107): as matvec_q8_0_q8.wgsl for a chunk of `t` tokens. The weight block is
// loaded once and dotted with each token's activation block; one workgroup per row, blocks strided over the 256
// threads, then one tree reduction per token (the one-token order), so a row is bit-identical per token.
// Output `y[token * rows + row]`; the activation of token `ti`, block `b` is block `ti * blocks + b`.

const MAX_T: u32 = 16u;

struct Params {
    rows: u32,
    blocks: u32,   // Q8_0 blocks per row (cols / 32)
    row_bytes: u32,
    wrap: u32,     // workgroup x-count used for the 2-D row mapping
    t: u32,        // tokens in the chunk (at most MAX_T)
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> qa: array<u32>;
@group(0) @binding(2) var<storage, read> da: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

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

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x + wg.y * p.wrap;
    let t = lid.x;
    let n = min(p.t, MAX_T);
    var acc: array<f32, 16>;
    if (row < p.rows) {
        let row_base = row * p.row_bytes;
        for (var b = t; b < p.blocks; b += 256u) {
            let blk = row_base + b * 34u;
            let wd = f16_to_f32(byte_word(blk) & 0xFFFFu);
            var wq: array<u32, 8>;
            for (var k = 0u; k < 8u; k++) {
                wq[k] = byte_word(blk + 2u + 4u * k);
            }
            for (var ti = 0u; ti < n; ti++) {
                let ab = ti * p.blocks + b;
                var sumi = 0i;
                for (var k = 0u; k < 8u; k++) {
                    let aq = qa[ab * 8u + k];
                    for (var j = 0u; j < 4u; j++) {
                        sumi += i8_at(wq[k], j) * i8_at(aq, j);
                    }
                }
                let dall = wd * da[ab];
                acc[ti] += dall * f32(sumi);
            }
        }
    }
    for (var ti = 0u; ti < n; ti++) {
        partial[t] = acc[ti];
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (t < s) {
                partial[t] = partial[t] + partial[t + s];
            }
            workgroupBarrier();
        }
        if (t == 0u && row < p.rows) {
            y[ti * p.rows + row] = partial[0];
        }
        workgroupBarrier();
    }
}
