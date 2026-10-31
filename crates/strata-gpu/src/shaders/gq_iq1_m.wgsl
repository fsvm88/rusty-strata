// IQ1_M gather item (S19-R100; `dequant.rs iq1_m`). Block (56 bytes, 256 values): `qs[32]` at 0, `qh[16]` at 32, `sc`
// u16[4] at 48. The block scale is the f16 built from the top nibbles of the four u16 words; element `ci` is in
// 32-value group `ib`, 8-value item `l` and position `j`. The group's scale `d * (2 * ls + 1)` uses the low
// (first 16 values) or high (the rest) 6-bit sub-scale of `sc[ib / 2]`; each item has its own grid entry (binding 6,
// 2048 entries of two words of SIGNED bytes, so no sign split is needed) and a sign delta (+-0.125) from the bits of
// `qh[ib * 2]` / `qh[ib * 2 + 1]`. The value is `dl * (grid_signed + delta)`, the sum first as the CPU computes it.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 56u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let s0 = byte_word(blk + 48u) & 0xFFFFu;
    let s1 = byte_word(blk + 50u) & 0xFFFFu;
    let s2 = byte_word(blk + 52u) & 0xFFFFu;
    let s3 = byte_word(blk + 54u) & 0xFFFFu;
    let scale_bits = (s0 >> 12u) | ((s1 >> 8u) & 0x00F0u) | ((s2 >> 4u) & 0x0F00u) | (s3 & 0xF000u);
    let d = f16_to_f32(scale_bits);
    let ib = ci / 32u;
    let l = (ci % 32u) / 8u;
    let j = ci % 8u;
    var scw = s0;
    if ((ib >> 1u) == 1u) {
        scw = s1;
    } else if ((ib >> 1u) == 2u) {
        scw = s2;
    } else if ((ib >> 1u) == 3u) {
        scw = s3;
    }
    let ls = select((scw >> (6u * (ib & 1u) + 3u)) & 7u, (scw >> (6u * (ib & 1u))) & 7u, l < 2u);
    let dl = d * f32(2 * i32(ls) + 1);
    let h0 = kbyte(blk + 32u + 2u * ib);
    let h1 = kbyte(blk + 33u + 2u * ib);
    let hb = select(h1, h0, l < 2u);
    let idx = kbyte(blk + 4u * ib + l) | ((hb << (8u - 4u * (l & 1u))) & 0x700u);
    let gv = word_byte(grid[idx * 2u + j / 4u], j % 4u);
    let gs = bitcast<i32>(gv << 24u) >> 24u;
    let bit = select(0x80u, 0x08u, (l & 1u) == 0u);
    let delta = select(0.125, -0.125, (hb & bit) != 0u);
    return dl * (f32(gs) + delta);
}
