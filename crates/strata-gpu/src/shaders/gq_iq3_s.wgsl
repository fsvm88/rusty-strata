// IQ3_S gather item (S19-R100; `dequant.rs iq3_s`). Block (110 bytes, 256 values): f16 `d` at 0, `q3[64]` at 2, `qh[8]`
// at 66 (the ninth grid index bit of each 32-value sub-block), `signs[32]` at 74, `scales[4]` at 106 (two 4-bit scales
// per byte). Element `ci` is in 32-value sub-block `bl`, 8-value item `l`, 4-value half `e` (grid index `2l + e`) and
// position `jj`; the value is `(d * (1 + 2 * scale)) * grid_byte`, sign of bit `jj + 4e`. The grid (binding 6) holds
// 512 one-word entries.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 110u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let bl = ci / 32u;
    let l = (ci % 32u) / 8u;
    let j = ci % 8u;
    let e = j / 4u;
    let jj = j % 4u;
    let scb = kbyte(blk + 106u + bl / 2u);
    let ls = (scb >> (4u * (bl & 1u))) & 15u;
    let db = d * f32(1 + 2 * i32(ls));
    let h = kbyte(blk + 66u + bl);
    let i1 = kbyte(blk + 2u + bl * 8u + 2u * l) | ((h << (8u - 2u * l)) & 256u);
    let i2 = kbyte(blk + 2u + bl * 8u + 2u * l + 1u) | ((h << (7u - 2u * l)) & 256u);
    let sg = kbyte(blk + 74u + bl * 4u + l);
    let gi = select(i2, i1, e == 0u);
    return signed(db * f32(word_byte(grid[gi], jj)), sg, jj + 4u * e);
}
