// IQ2_XS gather item (`dequant.rs iq2_xs`). Block (74 bytes, 256 values): f16 `d` at 0, `qs` u16[32] at 2 (per 32-value
// group `ib`, four u16 at `2 + 8 ib`: grid index in bits 0..9, sign index in bits 9..16), `scales[8]` at 66. Element `ci`
// is in group `ib`, 8-value item `l` (scale nibble `l / 2`) and position `j`; the grid (binding 6) holds 512 entries of
// 8 bytes as two little-endian words, `ksigns` (binding 7) the 128 sign masks. The value is
// `(d * (0.5 + nibble) * 0.25) * grid_byte`, with the sign of bit `j`.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 74u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;
@group(0) @binding(7) var<storage, read> ksigns: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let ib = ci / 32u;
    let l = (ci % 32u) / 8u;
    let j = ci % 8u;
    let sc = kbyte(blk + 66u + ib);
    let nib = select(sc & 0xFu, sc >> 4u, l >= 2u);
    let db = d * (0.5 + f32(nib)) * 0.25;
    let w = byte_word(blk + 2u + ib * 8u + (l / 2u) * 4u);
    let q = (w >> (16u * (l & 1u))) & 0xFFFFu;
    let g = word_byte(grid[(q & 511u) * 2u + j / 4u], j % 4u);
    let sg = ksigns[q >> 9u] & 0xFFu;
    return signed(db * f32(g), sg, j);
}
