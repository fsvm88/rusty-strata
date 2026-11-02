// Q3_K gather item (spec S19-R100 family, S19-R021; `dequant.rs q3_k`). Block (110 bytes, 256 values): hmask[32] at 0,
// qs[64] at 32, scales[12] at 96, f16 d at 108. Element `ci` is in sub-block `sub = ci / 16` (16 values each): the
// sub-blocks run k = 0..2 (block half), jj = 0..4 (2-bit field shift 2 jj), half = 0..2, so `sub = 8k + 2jj + half`;
// the 2-bit quant of value `l` is field `jj` of `qs[k * 32 + half * 16 + l]` and its sign bit is bit `4k + jj` of
// `hmask[half * 16 + l]` (the byte is the same for both block halves k). The signed level is the field minus 4 when that
// bit is clear (so -4..3), the scale is the 6-bit field of `scales` minus 32 (see `unpack_q3_k_scales`), and the value is
// `(d * scale) * level`, the CPU's order.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 110u;

// The 6-bit scale of sub-block `sub` minus 32 (see `dequant.rs unpack_q3_k_scales`).
fn q3_scale(blk: u32, sub: u32) -> i32 {
    let wi = sub / 4u;
    let bi = sub % 4u;
    var v = 0u;
    if (wi < 2u) {
        v = kbyte(blk + 96u + wi * 4u + bi) & 0x0Fu;
    } else {
        v = kbyte(blk + 96u + (wi - 2u) * 4u + bi) >> 4u;
    }
    let top = byte_word(blk + 104u);
    v = v | ((((top >> (2u * wi)) >> (8u * bi)) & 3u) << 4u);
    return i32(v) - 32i;
}

fn gitem(blk: u32, ci: u32) -> f32 {
    let sub = ci / 16u;
    let l = ci % 16u;
    let k = sub >> 3u;
    let rem = sub & 7u;
    let jj = rem >> 1u;
    let half = rem & 1u;
    let q = kbyte(blk + 32u + k * 32u + half * 16u + l);
    let f = (q >> (2u * jj)) & 3u;
    let h = kbyte(blk + half * 16u + l);
    let bitm = 4u * k + jj;
    let level = i32(f) - select(4i, 0i, ((h >> bitm) & 1u) != 0u);
    let d = f16_to_f32(byte_word(blk + 108u) & 0xFFFFu);
    let dl = d * f32(q3_scale(blk, sub));
    return dl * f32(level);
}
