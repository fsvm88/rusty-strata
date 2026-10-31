// IQ2_XXS gather item (S19-R100; `dequant.rs iq2_xxs`). Block (66 bytes, 256 values): f16 `d` at 0, `qs` u16[32] at 2
// (per 32-value group: four grid bytes at `2 + 8g`, then the signs (7 bits x 4) and the 4-bit scale at `6 + 8g`).
// Element `ci` is in group `g`, 8-value item `l` and position `j`. The grid (binding 6) holds 256 entries of two words;
// `ksigns` (binding 7) the 128 sign masks. The value is `(d * (0.5 + scale) * 0.25) * grid_byte`, sign of bit `j`.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 66u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;
@group(0) @binding(7) var<storage, read> ksigns: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let g = ci / 32u;
    let l = (ci % 32u) / 8u;
    let j = ci % 8u;
    let o = blk + 2u + 8u * g;
    let a0 = byte_word(o);
    let a1 = byte_word(o + 4u);
    let db = d * (0.5 + f32(a1 >> 28u)) * 0.25;
    let idx = (a0 >> (8u * l)) & 0xFFu;
    let gv = word_byte(grid[idx * 2u + j / 4u], j % 4u);
    let sg = ksigns[(a1 >> (7u * l)) & 127u] & 0xFFu;
    return signed(db * f32(gv), sg, j);
}
