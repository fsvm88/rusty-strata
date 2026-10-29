// IQ2_S item (spec S19-R025). Block (82 bytes): f16 d at 0, qs[32] at 2, signs[32] at 34, qh[8] at 66, scales[8] at 74.
// The grid (binding 6) holds 1024 entries of 8 bytes as two little-endian words. Matches vecdot::iq2_s_bsum_scalar.

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 82u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;

// Bit j of n (j < 4) to byte j of the result: 0xFF where the bit is set, 0 elsewhere.
fn expand4(n: u32) -> u32 {
    let m = (n & 1u) | ((n & 2u) << 7u) | ((n & 4u) << 14u) | ((n & 8u) << 21u);
    return m * 255u;
}

fn kitem(blk: u32, ab: u32, ib: u32) -> f32 {
    let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[ab];
    let sc = kbyte(blk + 74u + ib);
    let qh = kbyte(blk + 66u + ib);
    let qsw = byte_word(blk + 2u + ib * 4u);
    let sgw = byte_word(blk + 34u + ib * 4u);
    var t0 = 0i;
    var t1 = 0i;
    for (var l = 0u; l < 4u; l++) {
        let idx = ((qsw >> (8u * l)) & 0xFFu) | ((qh << (8u - 2u * l)) & 0x300u);
        let g0 = grid[idx * 2u];
        let g1 = grid[idx * 2u + 1u];
        let sg = (sgw >> (8u * l)) & 0xFFu;
        let a0 = qa[ab * 64u + ib * 8u + 2u * l];
        let a1 = qa[ab * 64u + ib * 8u + 2u * l + 1u];
        let s = dot4I8Packed(g0, a0) - 2 * dot4I8Packed(g0, a0 & expand4(sg & 15u))
              + dot4I8Packed(g1, a1) - 2 * dot4I8Packed(g1, a1 & expand4(sg >> 4u));
        if (l < 2u) {
            t0 += s;
        } else {
            t1 += s;
        }
    }
    let ls0 = i32(1u + 2u * (sc & 15u));
    let ls1 = i32(1u + 2u * (sc >> 4u));
    return 0.125 * dall * f32(ls0 * t0 + ls1 * t1);
}
