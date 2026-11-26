//! The aligned, field-transposed form of the three Ternary Bonsai 2-bit packings that the device engines run (ADR 0046 item 9, ADR 0047):
//! one 36-byte block of 128 values. Word 0 holds the two f16 scales (`d0` for weights 0..63 in the low half, `d1` for 64..127 in the high
//! half; a PQ2_0 block stores its scale twice). Words 1..8: word `1 + w` holds the weights `16 w .. 16 w + 15`, the code of weight
//! `16 w + 4 j + b` in bits `2 j` of byte `b` (value = code - 1). Then `(word >> 2 j) & 0x03030303` gives four lanes that line up with one
//! activation word of four consecutive values. The conversion is per block so the callers parallelise it over their matrices.

/// Bytes of one device block (128 values).
pub const PQ2X_BYTES: usize = 36;

/// One device block into `out` (36 bytes) from its source blocks: each `(block, first weight)` is a Q2_0 block of 64 values (18 bytes: f16
/// scale, 16 bytes of codes, two bits each, weight `4 i + p` in bits `2 p` of byte `i`) or a PQ2_0 block of 128 (34 bytes, the same layout
/// over 32 bytes). Two Q2_0 blocks start at weights 0 and 64; a PQ2_0 block at 0.
///
/// # Panics
/// If `out` is not 36 bytes or a source block is shorter than its scale and codes.
pub fn pack_block(out: &mut [u8], src: &[(&[u8], usize)]) {
    assert!(out.len() == PQ2X_BYTES, "a device block is 36 bytes");
    let mut codes = [0u8; 128];
    let mut scales = [0u16; 2];
    for &(b, first) in src {
        let d = u16::from_le_bytes([b[0], b[1]]);
        let n = (b.len() - 2) * 4;
        for (e, c) in codes[first..first + n].iter_mut().enumerate() {
            *c = (b[2 + e / 4] >> (2 * (e % 4))) & 3;
        }
        if first == 0 {
            scales = [d, d];
        }
        if first == 64 {
            scales[1] = d;
        }
    }
    out[0..2].copy_from_slice(&scales[0].to_le_bytes());
    out[2..4].copy_from_slice(&scales[1].to_le_bytes());
    for w in 0..8 {
        let mut word = 0u32;
        for b in 0..4 {
            for j in 0..4 {
                word |= u32::from(codes[16 * w + 4 * j + b]) << (8 * b + 2 * j);
            }
        }
        out[4 + 4 * w..8 + 4 * w].copy_from_slice(&word.to_le_bytes());
    }
}

/// The weights of one device block as f32 (the reference the device kernels are checked against).
#[must_use]
pub fn unpack_block(block: &[u8]) -> [f32; 128] {
    let scale = |h: u16| crate::f16_to_f32(h);
    let d = [
        scale(u16::from_le_bytes([block[0], block[1]])),
        scale(u16::from_le_bytes([block[2], block[3]])),
    ];
    let mut out = [0f32; 128];
    for w in 0..8 {
        let word = u32::from_le_bytes([
            block[4 + 4 * w],
            block[5 + 4 * w],
            block[6 + 4 * w],
            block[7 + 4 * w],
        ]);
        for b in 0..4 {
            for j in 0..4 {
                let code = (word >> (8 * b + 2 * j)) & 3;
                let e = 16 * w + 4 * j + b;
                out[e] = (code as f32 - 1.0) * d[e / 64];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_block_unpacks_to_the_weights_of_its_source() {
        // a PQ2_0 block: the scale, then 32 bytes of codes in the file's order
        let mut src = vec![0u8; 34];
        src[..2].copy_from_slice(&crate::f32_to_f16(0.5).to_le_bytes());
        for (i, b) in src[2..].iter_mut().enumerate() {
            *b = (i * 37 + 11) as u8;
        }
        let mut out = [0u8; PQ2X_BYTES];
        pack_block(&mut out, &[(&src, 0)]);
        let got = unpack_block(&out);
        let mut want = [0f32; 128];
        crate::dequantize_row(crate::GgmlType::Pq2_0, &src, &mut want).expect("dequantise");
        assert_eq!(got.to_vec(), want.to_vec());
    }

    #[test]
    fn two_q2_0_blocks_keep_their_own_scales() {
        let mut a = vec![0u8; 18];
        let mut b = vec![0u8; 18];
        a[..2].copy_from_slice(&crate::f32_to_f16(0.25).to_le_bytes());
        b[..2].copy_from_slice(&crate::f32_to_f16(2.0).to_le_bytes());
        for i in 0..16 {
            a[2 + i] = (i * 53 + 3) as u8;
            b[2 + i] = (i * 29 + 7) as u8;
        }
        let mut out = [0u8; PQ2X_BYTES];
        pack_block(&mut out, &[(&a, 0), (&b, 64)]);
        let got = unpack_block(&out);
        let (mut wa, mut wb) = ([0f32; 64], [0f32; 64]);
        crate::dequantize_row(crate::GgmlType::Q2_0, &a, &mut wa).expect("dequantise");
        crate::dequantize_row(crate::GgmlType::Q2_0, &b, &mut wb).expect("dequantise");
        assert_eq!(got[..64].to_vec(), wa.to_vec());
        assert_eq!(got[64..].to_vec(), wb.to_vec());
    }
}
