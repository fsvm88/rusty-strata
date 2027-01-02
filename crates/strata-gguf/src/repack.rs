//! Exact rewrites of one quantised block layout into another, for kernels that read only the target layout.

use crate::dequant::unpack_q3_k_scales;

/// Rewrites whole Q3_K blocks (110 bytes per 256 values) into Q6_K blocks (210 bytes) that dequantise to bit-identical
/// values (S17d-R016).
///
/// Q3_K holds `d * (scale - 32) * level` with `level` in `-4..=3` and one 6-bit scale per 16 values; Q6_K holds
/// `d * s * (q - 32)` with an i8 scale `s` per 16 values and a 6-bit `q`. So the block keeps `d`, `s = scale - 32`
/// and `q = level + 32`, value for value. A trailing part shorter than a block is ignored.
#[must_use]
pub fn q3_k_to_q6_k(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() / 110 * 210];
    let (blocks, _) = src.as_chunks::<110>();
    for (b, o) in blocks.iter().zip(out.as_chunks_mut::<210>().0) {
        let (hmask, qs) = (&b[0..32], &b[32..96]);
        let scales = unpack_q3_k_scales(&b[96..108]);
        for (sub, &scale) in scales.iter().enumerate() {
            // sub-block `8k + 2j + half` of Q3_K is values `16 * sub ..`, in Q3_K and in Q6_K
            let (k, j, half) = (sub >> 3, (sub & 7) >> 1, sub & 1);
            o[192 + sub] = (i32::from(scale) - 32) as i8 as u8;
            for l in 0..16 {
                let at = half * 16 + l;
                let low = (qs[k * 32 + at] >> (2 * j)) & 3;
                let high = hmask[at] & (1 << (4 * k + j)) != 0;
                // level + 32, where level = low - (high ? 0 : 4)
                let q = low + if high { 32 } else { 28 };
                // Q6_K: value `128 n + 32 g + r` has its low nibble in `ql[64 n + 32 (g & 1) + r]` (high nibble for
                // g >= 2) and its top two bits at bit `2 g` of `qh[32 n + r]`
                let v = sub * 16 + l;
                let (n, g, r) = (v >> 7, (v >> 5) & 3, v & 31);
                o[n * 64 + (g & 1) * 32 + r] |= (q & 0xF) << (4 * (g >> 1));
                o[128 + n * 32 + r] |= (q >> 4) << (2 * g);
            }
        }
        o[208..210].copy_from_slice(&b[108..110]);
    }
    out
}
