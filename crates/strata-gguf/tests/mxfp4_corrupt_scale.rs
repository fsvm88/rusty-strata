//! S01-R028, ADR 0042: an MXFP4 block whose E8M0 scale byte is 255 (NaN) contributes 0 in every kernel of the crate, as on the
//! devices, and the other blocks of the row keep their bits.
#![allow(missing_docs)]

use strata_gguf::vecdot::{e8m0_to_f32_half, vec_dot_q8_0, vec_dot_q8_0_many, vec_dot_q8_0_scalar};
use strata_gguf::{GgmlType, dequantize_row};

const BLOCK: usize = 17;
/// Nibble pairs of positive values and quants of 100: a corrupt block that counts gives a huge sum, not a cancelled one.
const CORRUPT: [u8; BLOCK] = [
    0xFF, 0x77, 0x65, 0x43, 0x21, 0x77, 0x65, 0x43, 0x21, 0x77, 0x65, 0x43, 0x21, 0x77, 0x65, 0x43,
    0x21,
];

/// `blocks` valid blocks, and the same with block `at` corrupt / with a scale of 1 and only zeros.
fn rows(blocks: usize, at: usize) -> (Vec<u8>, Vec<u8>) {
    let mut row: Vec<u8> = (0..blocks * BLOCK)
        .map(|i| {
            if i % BLOCK == 0 {
                120 + (i / BLOCK % 9) as u8
            } else {
                (i * 37 + 11) as u8
            }
        })
        .collect();
    row[at * BLOCK..][..BLOCK].copy_from_slice(&CORRUPT);
    let mut zeros = row.clone();
    zeros[at * BLOCK..][..BLOCK].fill(0);
    zeros[at * BLOCK] = 128;
    (row, zeros)
}

fn activation(blocks: usize, seed: usize) -> (Vec<f32>, Vec<i8>) {
    let d = (0..blocks).map(|b| 0.01 * (b + seed + 1) as f32).collect();
    let q = (0..blocks * 32)
        .map(|i| 100 - ((i + seed) % 7) as i8)
        .collect();
    (d, q)
}

// covers S01-R028
#[test]
fn a_block_with_a_nan_scale_adds_nothing_to_a_dot() {
    for blocks in [1usize, 2, 5, 24] {
        for at in [0, blocks / 2, blocks - 1] {
            let (row, zeros) = rows(blocks, at);
            let acts: Vec<_> = (0..3).map(|s| activation(blocks, s)).collect();
            let views: Vec<(&[f32], &[i8])> = acts.iter().map(|(d, q)| (&d[..], &q[..])).collect();
            let mut many = [f32::NAN; 3];
            assert!(vec_dot_q8_0_many(GgmlType::Mxfp4, &row, &views, &mut many));
            for (&(d, q), many) in views.iter().zip(many) {
                let ctx = format!("{blocks} blocks, {at} corrupt");
                let want = vec_dot_q8_0_scalar(GgmlType::Mxfp4, &zeros, d, q).unwrap();
                let scalar = vec_dot_q8_0_scalar(GgmlType::Mxfp4, &row, d, q).unwrap();
                let simd = vec_dot_q8_0(GgmlType::Mxfp4, &row, d, q).unwrap();
                assert_eq!(scalar.to_bits(), want.to_bits(), "{ctx}: scalar {scalar}");
                assert_eq!(simd.to_bits(), want.to_bits(), "{ctx}: dispatched {simd}");
                assert_eq!(many.to_bits(), want.to_bits(), "{ctx}: many {many}");
            }
        }
    }
}

// covers S01-R028
#[test]
fn a_block_with_a_nan_scale_dequantises_to_zeros() {
    let (row, zeros) = rows(5, 2);
    let (mut got, mut want) = (vec![0f32; 160], vec![0f32; 160]);
    dequantize_row(GgmlType::Mxfp4, &row, &mut got).unwrap();
    dequantize_row(GgmlType::Mxfp4, &zeros, &mut want).unwrap();
    // the sign of a zero may differ
    assert!(
        got == want,
        "{:?}",
        got.iter().zip(&want).find(|(a, b)| a != b)
    );
}

/// The scale of a block, read from a dequantised value of 1 (the codebook is doubled: code 1 is half the scale).
fn scale_bits(e: u8) -> u32 {
    let mut block = [0u8; BLOCK];
    block[0] = e;
    block[1] = 1;
    let mut y = [0f32; 32];
    dequantize_row(GgmlType::Mxfp4, &block, &mut y).unwrap();
    y[0].to_bits()
}

// covers S01-R028: the 255 valid codes keep the bits of 2^(e - 128)
#[test]
fn every_valid_scale_keeps_its_bits() {
    for e in 0..=254u8 {
        let want = 2f64.powi(i32::from(e) - 128) as f32;
        assert_eq!(scale_bits(e), want.to_bits(), "scale byte {e}");
    }
}

// covers S01-R028: the host-side conversion is shared with the device packers too
#[test]
fn the_public_e8m0_helper_covers_every_code() {
    for e in 0..=254u8 {
        let want = 2f64.powi(i32::from(e) - 128) as f32;
        assert_eq!(
            e8m0_to_f32_half(e).to_bits(),
            want.to_bits(),
            "scale byte {e}"
        );
    }
    assert_eq!(e8m0_to_f32_half(u8::MAX).to_bits(), 0);
}
