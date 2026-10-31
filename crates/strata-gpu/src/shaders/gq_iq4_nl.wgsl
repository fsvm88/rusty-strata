// IQ4_NL gather item (S19-R100; `dequant.rs iq4_nl`). Block (18 bytes, 32 values): f16 `d` at 0, `qs[16]` at 2; byte
// `j` holds the codebook index of value `j` (low nibble) and of value `j + 16` (high nibble). The codebook (binding 6)
// is `kvalues_iq4nl`, one signed byte per entry: the value is `d * codebook[code]`.

const BLOCK_VALUES: u32 = 32u;
const BLOCK_BYTES: u32 = 18u;

@group(0) @binding(6) var<storage, read> kvt: array<u32>;

fn gitem(blk: u32, ci: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let w = kbyte(blk + 2u + ci % 16u);
    let code = select(w >> 4u, w & 0xFu, ci < 16u);
    return d * f32(bitcast<i32>(kvt[code] << 24u) >> 24u);
}
