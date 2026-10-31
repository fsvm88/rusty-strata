// Q2_0 gather item (S19-R100; `dequant.rs q2_0`). Block (18 bytes, 64 values): f16 `d` at 0, `qs[16]` at 2, four 2-bit
// fields per byte (low field first); the value is `(q - 1) * d`, the integer offset first as the CPU computes it.

const BLOCK_VALUES: u32 = 64u;
const BLOCK_BYTES: u32 = 18u;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let q = (kbyte(blk + 2u + ci / 4u) >> (2u * (ci % 4u))) & 3u;
    return f32(i32(q) - 1i) * d;
}
