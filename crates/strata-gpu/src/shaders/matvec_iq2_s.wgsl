// y[r] = 0.125 * sum_b f16(d_b) * xd_b * bsum_b(r), the integer IQ2_S x Q8_K kernel of strata_gguf::vecdot
// (iq2_s_bsum_scalar + bsum_dot_with). Weights are the raw GGUF bytes, 82-byte blocks: f16 d, qs[32] (grid index low
// bits), signs[32] (raw sign bytes after qs[32]: bit j set negates value j), qh[8] (grid index high bits), scales[8] (two 4-bit scales per byte).
// The activation is Q8_K: xd[b] is the scale of 256-value block b, xq holds its int8 values, 4 per u32, little-endian.
// Integer sums are exact in i32. One workgroup per output row; a thread takes items (block, 32-value sub-block).

struct Params {
    rows: u32,
    blocks: u32,   // Q8_K blocks per row (cols / 256)
    row_bytes: u32,
    wrap: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> xq: array<u32>;
@group(0) @binding(2) var<storage, read> xd: array<f32>;
@group(0) @binding(3) var<storage, read> grid: array<u32>;   // IQ2S grid: 2 words per entry (bytes 0-3, 4-7)
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> partial: array<f32, 256>;

// Byte at offset `off` of the weights.
fn byte_at(off: u32) -> u32 {
    return (w[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}

// Signed int8 element k (0..3) of a word.
fn i8_of(word: u32, k: u32) -> i32 {
    return bitcast<i32>(word << (24u - 8u * k)) >> 24u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x + wg.y * p.wrap;
    let t = lid.x;
    var acc = 0.0;
    if (row < p.rows) {
        let row_base = row * p.row_bytes;
        let items = p.blocks * 8u;
        for (var it = t; it < items; it += 256u) {
            let b = it >> 3u;
            let ib = it & 7u;
            let blk = row_base + b * 82u;
            let d = unpack2x16float(byte_at(blk) | (byte_at(blk + 1u) << 8u)).x;
            let sc = byte_at(blk + 74u + ib);
            let ls0 = i32(1u + 2u * (sc & 0xfu));
            let ls1 = i32(1u + 2u * (sc >> 4u));
            let qh = byte_at(blk + 66u + ib);
            var s0 = 0;
            var s1 = 0;
            for (var l = 0u; l < 4u; l++) {
                let qb = byte_at(blk + 2u + ib * 4u + l);
                let idx = qb | ((qh << (8u - 2u * l)) & 0x300u);
                let sg = byte_at(blk + 34u + ib * 4u + l);
                let e0 = b * 256u + ib * 32u + l * 8u;
                for (var j = 0u; j < 8u; j++) {
                    let gw = grid[idx * 2u + (j >> 2u)];
                    let gb = i32((gw >> ((j & 3u) * 8u)) & 0xffu);
                    let e = e0 + j;
                    var v = i8_of(xq[e >> 2u], e & 3u) * gb;
                    if (((sg >> j) & 1u) != 0u) {
                        v = -v;
                    }
                    if (l < 2u) {
                        s0 += v;
                    } else {
                        s1 += v;
                    }
                }
            }
            acc += d * xd[b] * f32(ls0 * s0 + ls1 * s1);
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
        y[row] = partial[0] * 0.125;
    }
}
