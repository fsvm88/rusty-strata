// y[r] = sum_b dall_b * sum_j w[r][b][j] * a[b][j] with dall_b = f16(w_d) * a_d (S19-R004). Weights are the raw GGUF
// Q8_0 rows (34-byte blocks, not 4-byte aligned: every read goes through byte_word). The activation is the device
// quantiser's output (quant_q8_0.wgsl). One workgroup per output row; blocks are strided over the 256 threads, then
// a tree reduction. Integer block sums are exact (i32); the float combine follows vecdot::q8_0_dot_with.

struct Params {
    rows: u32,
    blocks: u32,   // Q8_0 blocks per row (cols / 32)
    row_bytes: u32,
    wrap: u32,     // workgroup x-count used for the 2-D row mapping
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
    var acc = 0.0;
    if (row < p.rows) {
        let row_base = row * p.row_bytes;
        for (var b = t; b < p.blocks; b += 256u) {
            let blk = row_base + b * 34u;
            let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[b];
            var sumi = 0i;
            for (var k = 0u; k < 8u; k++) {
                let wq = byte_word(blk + 2u + 4u * k);
                let aq = qa[b * 8u + k];
                for (var j = 0u; j < 4u; j++) {
                    sumi += i8_at(wq, j) * i8_at(aq, j);
                }
            }
            acc += dall * f32(sumi);
        }
    }
    partial[t] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            partial[t] = partial[t] + partial[t + s];
        }
        workgroupBarrier();
    }
    if (t == 0u && row < p.rows) {
        y[row] = partial[0];
    }
}
