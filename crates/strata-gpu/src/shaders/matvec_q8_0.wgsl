// y[r] = sum_b f16(d_b) * sum_i qs_b[i] * x[32 b + i] for the GGUF Q8_0 layout (34-byte blocks: f16 scale, 32 int8).
// Weights are the raw GGUF bytes; blocks are not 4-byte aligned, so every read goes through byte_word().
// One workgroup per output row; each thread takes groups of 4 values (8 groups per block), then a tree reduction.

struct Params {
    rows: u32,
    blocks: u32,   // Q8_0 blocks per row (cols / 32)
    row_bytes: u32,
    wrap: u32,     // workgroup x-count used for the 2-D row mapping
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 256>;

// The 4 bytes starting at byte offset `off` (any alignment).
fn byte_word(off: u32) -> u32 {
    let wi = off >> 2u;
    let s = (off & 3u) * 8u;
    let lo = w[wi];
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (w[wi + 1u] << (32u - s));
}

// Signed byte k (0..3) of a word.
fn i8_of(word: u32, k: u32) -> f32 {
    return f32(bitcast<i32>(word << (24u - 8u * k)) >> 24u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x + wg.y * p.wrap;
    let t = lid.x;
    var acc = 0.0;
    if (row < p.rows) {
        let row_base = row * p.row_bytes;
        let groups = p.blocks * 8u;
        for (var g = t; g < groups; g += 256u) {
            let b = g >> 3u;
            let k = (g & 7u) * 4u;
            let blk = row_base + b * 34u;
            let d = unpack2x16float(byte_word(blk) & 0xffffu).x;
            let q = byte_word(blk + 2u + k);
            let xi = b * 32u + k;
            acc += d * (i8_of(q, 0u) * x[xi] + i8_of(q, 1u) * x[xi + 1u]
                      + i8_of(q, 2u) * x[xi + 2u] + i8_of(q, 3u) * x[xi + 3u]);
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
