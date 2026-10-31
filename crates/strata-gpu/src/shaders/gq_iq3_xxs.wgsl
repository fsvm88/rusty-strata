// IQ3_XXS gather item (S19-R100; `dequant.rs iq3_xxs`). Block (98 bytes, 256 values): f16 `d` at 0, `q3[64]` at 2 (two
// grid indices per 8 values), then per 32-value group a u32 `aux` at `66 + 4g` (signs 7 bits x 4 and the 4-bit scale
// in the top bits). Element `ci` is in group `g`, 8-value item `l`, 4-value half `e` (grid index `2l + e`) and position
// `jj`; the value is `(d * (0.5 + scale) * 0.5) * grid_byte`, sign of bit `jj + 4e`. The grid (binding 6) holds 256
// one-word entries; `ksigns` (binding 7) the 128 sign masks.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 98u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;
@group(0) @binding(7) var<storage, read> ksigns: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let g = ci / 32u;
    let l = (ci % 32u) / 8u;
    let j = ci % 8u;
    let e = j / 4u;
    let jj = j % 4u;
    let aux = byte_word(blk + 66u + 4u * g);
    let db = d * (0.5 + f32(aux >> 28u)) * 0.5;
    let gi = kbyte(blk + 2u + g * 8u + 2u * l + e);
    let sg = ksigns[(aux >> (7u * l)) & 127u] & 0xFFu;
    return signed(db * f32(word_byte(grid[gi], jj)), sg, jj + 4u * e);
}
