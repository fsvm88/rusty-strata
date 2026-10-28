//! S11: activation quantisers vs ggml (testdata/actquant) and f32->f16 conversion.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_engine::quant::{ActQuant, quantize_q8_0, quantize_q8_k};
use strata_gguf::{f32_to_bf16, f32_to_f16};

fn data(name: &str) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/actquant")
            .join(name),
    )
    .unwrap()
}
fn u32le(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}

// covers S11-R001
#[test]
fn q8_k_and_q8_0_quantisers_match_ggml_bit_for_bit() {
    let b = data("actquant.bin");
    assert_eq!(&b[..4], b"QAX1");
    let n_cases = u32le(&b, 4);
    let mut off = 8;
    let (mut k_cases, mut z_cases) = (0, 0);
    for case in 0..n_cases {
        let (kind, n) = (u32le(&b, off), u32le(&b, off + 4));
        off += 8;
        let x: Vec<f32> = (0..n)
            .map(|i| f32::from_bits(u32le(&b, off + 4 * i) as u32))
            .collect();
        off += 4 * n;
        if kind == 0 {
            let blocks = quantize_q8_k(&x);
            assert_eq!(blocks.len(), n / 256);
            for (bi, blk) in blocks.iter().enumerate() {
                let want_d = f32::from_bits(u32le(&b, off) as u32);
                assert_eq!(
                    blk.d.to_bits(),
                    want_d.to_bits(),
                    "case {case} block {bi}: d"
                );
                let want: Vec<i8> = b[off + 4..off + 260].iter().map(|&v| v as i8).collect();
                assert_eq!(blk.qs.to_vec(), want, "case {case} block {bi}: qs");
                off += 260;
            }
            k_cases += 1;
        } else {
            let blocks = quantize_q8_0(&x);
            assert_eq!(blocks.len(), n / 32);
            for (bi, blk) in blocks.iter().enumerate() {
                let want_d = u16::from_le_bytes([b[off], b[off + 1]]);
                assert_eq!(blk.d, want_d, "case {case} block {bi}: d bits");
                let want: Vec<i8> = b[off + 2..off + 34].iter().map(|&v| v as i8).collect();
                assert_eq!(blk.qs.to_vec(), want, "case {case} block {bi}: qs");
                off += 34;
            }
            z_cases += 1;
        }
    }
    assert_eq!(off, b.len());
    assert!(k_cases >= 30 && z_cases >= 30);
}

// covers S11-R001
#[test]
fn f32_to_f16_matches_ggml_including_ties_subnormals_and_overflow() {
    let b = data("f16.bin");
    assert_eq!(&b[..4], b"QF16");
    let n = u32le(&b, 4);
    for i in 0..n {
        let o = 8 + 6 * i;
        let bits = u32le(&b, o) as u32;
        let want = u16::from_le_bytes([b[o + 4], b[o + 5]]);
        let got = f32_to_f16(f32::from_bits(bits));
        let nan = f32::from_bits(bits).is_nan();
        if nan {
            assert_eq!(got & 0x7C00, 0x7C00, "NaN stays NaN, bits {bits:#x}");
            assert_ne!(got & 0x3FF, 0);
        } else {
            assert_eq!(got, want, "f32 bits {bits:#010x}");
        }
    }
}

// covers S11-R002
#[test]
fn activation_as_seen_by_the_dot_is_the_dequantised_quantised_row() {
    let x: Vec<f32> = (0..512)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
        .collect();
    let seen = ActQuant::Q8K.apply(&x);
    let blocks = quantize_q8_k(&x);
    for (i, v) in seen.iter().enumerate() {
        assert_eq!(
            v.to_bits(),
            (blocks[i / 256].d * f32::from(blocks[i / 256].qs[i % 256])).to_bits()
        );
    }
    let seen0 = ActQuant::Q8_0.apply(&x[..64]);
    let b0 = quantize_q8_0(&x[..64]);
    for (i, v) in seen0.iter().enumerate() {
        let d = strata_gguf::f16_to_f32(b0[i / 32].d);
        assert_eq!(
            v.to_bits(),
            (d * f32::from(b0[i / 32].qs[i % 32])).to_bits()
        );
    }
    assert_eq!(ActQuant::None.apply(&x), x);
    assert_eq!(
        ActQuant::for_type(strata_gguf::GgmlType::Q5K),
        ActQuant::Q8K
    );
    assert_eq!(
        ActQuant::for_type(strata_gguf::GgmlType::Iq4Nl),
        ActQuant::Q8_0
    );
    assert_eq!(
        ActQuant::for_type(strata_gguf::GgmlType::F32),
        ActQuant::None
    );
}

// covers S11-R001
#[test]
fn f32_to_bf16_matches_ggml_round_to_nearest_even() {
    let b = data("bf16.bin");
    assert_eq!(&b[..4], b"QBF1");
    let n = u32le(&b, 4);
    for i in 0..n {
        let o = 8 + 6 * i;
        let bits = u32le(&b, o) as u32;
        let want = u16::from_le_bytes([b[o + 4], b[o + 5]]);
        let got = f32_to_bf16(f32::from_bits(bits));
        if f32::from_bits(bits).is_nan() {
            assert_eq!(got & 0x7F80, 0x7F80);
        } else {
            assert_eq!(got, want, "f32 bits {bits:#010x}");
        }
    }
}

// covers S11-R002
#[test]
fn bf16_and_f16_weights_see_rounded_activations() {
    let x = [1.000_976_6_f32, -2.5e-3, std::f32::consts::PI, 70000.0];
    let bf = ActQuant::for_type(strata_gguf::GgmlType::Bf16).apply(&x);
    let h = ActQuant::for_type(strata_gguf::GgmlType::F16).apply(&x);
    for (i, v) in x.iter().enumerate() {
        assert_eq!(bf[i].to_bits(), (u32::from(f32_to_bf16(*v))) << 16);
        assert_eq!(h[i], strata_gguf::f16_to_f32(f32_to_f16(*v)));
    }
    assert!(h[3].is_infinite(), "70000 overflows half precision");
}
