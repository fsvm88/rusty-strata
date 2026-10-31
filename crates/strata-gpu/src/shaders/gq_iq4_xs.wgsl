// IQ4_XS gather item (S19-R100; `dequant.rs iq4_xs`). Block (136 bytes, 256 values): f16 `d` at 0, `scales_h` u16 at 2,
// `scales_l[4]` at 4, `qs[128]` at 8. Element `ci` is in 32-value group `ib`: its scale is
// `(low nibble | high 2 bits << 4) - 32` (the CPU's `ls`), the value `(d * (ls - 32)) * codebook[nibble]`. Each byte of
// the group holds two codebook indices; the codebook (binding 6) is `kvalues_iq4nl`, signed.

const BLOCK_VALUES: u32 = 256u;
const BLOCK_BYTES: u32 = 136u;

@group(0) @binding(6) var<storage, read> kvt: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let ib = ci / 32u;
    let j = ci % 32u;
    let sh = byte_word(blk + 2u) & 0xFFFFu;
    let sl = kbyte(blk + 4u + ib / 2u);
    let ls = i32((sl >> (4u * (ib & 1u))) & 0xFu) | (i32((sh >> (2u * ib)) & 3u) << 4u);
    let dl = d * f32(ls - 32i);
    let q = kbyte(blk + 8u + ib * 16u + j % 16u);
    let code = select(q >> 4u, q & 0xFu, j < 16u);
    return dl * f32(bitcast<i32>(kvt[code] << 24u) >> 24u);
}
