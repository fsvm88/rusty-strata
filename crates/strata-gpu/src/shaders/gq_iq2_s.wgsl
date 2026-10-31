// IQ2_S gather item (S19-R100; `dequant.rs iq2_s`). Block (82 bytes, 256 values): f16 `d` at 0, `qs[32]` at 2,
// `signs[32]` at 34, `qh[8]` at 66, `scales[8]` at 74. Element `ci` is in 32-value group `ib`, 8-value item `l`
// (scale nibble `l / 2`) and position `j`; the grid (binding 6) holds 1024 entries of 8 bytes as two little-endian
// words. The value is `(d * (0.5 + nibble) * 0.25) * grid_byte`, with the sign of bit `j` of the item's sign byte.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 82u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let ib = ci / 32u;
    let l = (ci % 32u) / 8u;
    let j = ci % 8u;
    let sc = kbyte(blk + 74u + ib);
    let nib = select(sc & 0xFu, sc >> 4u, l >= 2u);
    let db = d * (0.5 + f32(nib)) * 0.25;
    let qh = kbyte(blk + 66u + ib);
    let idx = kbyte(blk + 2u + ib * 4u + l) | ((qh << (8u - 2u * l)) & 0x300u);
    let g = word_byte(grid[idx * 2u + j / 4u], j % 4u);
    let sg = kbyte(blk + 34u + ib * 4u + l);
    return signed(db * f32(g), sg, j);
}
