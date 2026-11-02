// Q2_K gather item (spec S19-R100 family, S19-R021; `dequant.rs q2_k`). Block (84 bytes, 256 values): scales[16] at 0,
// qs[64] at 16, f16 d at 80, f16 dmin at 82. Element `ci` is in sub-block `sub = ci / 16` (16 values each): its byte of
// `scales` holds the 4-bit scale (low nibble) and 4-bit min (high nibble). The sub-blocks run k = 0..2 (block half),
// jj = 0..4 (2-bit field shift 2 jj), half = 0..2, so `sub = 8k + 2jj + half`; the 2-bit quant of value `l` is field
// `jj` of `qs[k * 32 + half * 16 + l]`. The value is `(d * sc) * q - (dmin * mn)`, the two rounded products then the
// difference, exactly as the CPU dequantiser computes it.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 84u;

fn gitem(blk: u32, ci: u32) -> f32 {
    let sub = ci / 16u;
    let l = ci % 16u;
    let k = sub >> 3u;
    let rem = sub & 7u;
    let jj = rem >> 1u;
    let half = rem & 1u;
    let d = f16_to_f32(byte_word(blk + 80u) & 0xFFFFu);
    let dmin = f16_to_f32(byte_word(blk + 82u) & 0xFFFFu);
    let sc = kbyte(blk + sub);
    let d1 = d * f32(sc & 0x0Fu);
    let m1 = dmin * f32(sc >> 4u);
    let q = kbyte(blk + 16u + k * 32u + half * 16u + l);
    let f = (q >> (2u * jj)) & 3u;
    return d1 * f32(f) - m1;
}
