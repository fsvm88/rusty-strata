//! S01 dequantisation vs ggml reference vectors (testdata/quant, see PROVENANCE.md).
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_gguf::{GgmlType, dequantize_row};

fn load(name: &str) -> (u32, usize, usize, Vec<u8>, Vec<f32>) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/quant")
        .join(name);
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    assert_eq!(&b[..4], b"QFX1");
    let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
    let (ty, be, bb, nb) = (u(0) as u32, u(1), u(2), u(3));
    let inp = b[20..20 + bb * nb].to_vec();
    let out = b[20 + bb * nb..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect::<Vec<_>>();
    assert_eq!(out.len(), be * nb);
    (ty, be, bb, inp, out)
}

fn check(file: &str) {
    let (ty, be, bb, inp, expect) = load(file);
    let t = GgmlType::from_id(ty).unwrap();
    assert_eq!(
        (t.block_elems(), t.block_bytes()),
        (be, bb),
        "{file} geometry"
    );
    let nb = inp.len() / bb;
    // whole buffer at once
    let mut got = vec![0f32; nb * be];
    dequantize_row(t, &inp, &mut got).unwrap();
    for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{file}: element {i} (block {}): got {g} want {e}",
            i / be
        );
    }
    // S01 test plan 4: a multi-block row equals concatenated per-block results
    for b in 0..nb {
        let mut one = vec![0f32; be];
        dequantize_row(t, &inp[b * bb..(b + 1) * bb], &mut one).unwrap();
        assert_eq!(
            one.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expect[b * be..(b + 1) * be]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

// covers S01-R010
#[test]
fn q8_0() {
    check("q8_0.bin");
}
// covers S01-R011
#[test]
fn q2_0() {
    check("q2_0.bin");
}
// covers S01-R033
#[test]
fn pq2_0() {
    check("pq2_0.bin");
}
// covers S01-R033
#[test]
fn ptq1_0() {
    check("ptq1_0.bin");
}
// covers S01-R012
#[test]
fn q6_k() {
    check("q6_K.bin");
}
// covers S01-R013
#[test]
fn iq4_nl() {
    check("iq4_nl.bin");
}
// covers S01-R014
#[test]
fn iq4_xs() {
    check("iq4_xs.bin");
}
// covers S01-R015
#[test]
fn iq2_xxs() {
    check("iq2_xxs.bin");
}
// covers S01-R032
#[test]
fn iq2_xs() {
    check("iq2_xs.bin");
}
// covers S01-R016
#[test]
fn iq2_s() {
    check("iq2_s.bin");
}
// covers S01-R017
#[test]
fn iq3_s() {
    check("iq3_s.bin");
}
// covers S01-R018
#[test]
fn iq1_m() {
    check("iq1_m.bin");
}

// covers S01-R021
#[test]
fn q4_k() {
    check("q4_K.bin");
}

// covers S01-R022
#[test]
fn q5_k() {
    check("q5_K.bin");
}

// covers S01-R023
#[test]
fn iq3_xxs() {
    check("iq3_xxs.bin");
}

// S01-R026: the Q2_K fixture of `tools/oracle/gen_quant_fixtures.c` (ggml's own `dequantize_row_q2_K` output) is
// reproduced bit for bit, whole buffer and block by block.
// covers S01-R026
#[test]
fn q2_k() {
    check("q2_K.bin");
}

/// A second, independent derivation of S01-R026's formula: the fixture's blocks dequantised value by value in f64 from
/// the documented layout (`scales:u8[16]`, `qs:u8[64]`, `d` at byte 80, `dmin` at 82), indexing the 16 sub-blocks one
/// after another instead of the dequantiser's group/shift loop. Tolerance: 1e-6 relative to the sub-block's magnitude,
/// i.e. f32-vs-f64 rounding of `dl * q - ml` only.
#[test]
fn q2_k_matches_an_independent_f64_derivation() {
    let (ty, be, bb, inp, _) = load("q2_K.bin");
    assert_eq!((ty, be, bb), (10, 256, 84), "the fixture is Q2_K");
    let nb = inp.len() / bb;
    let mut got = vec![0f32; nb * be];
    dequantize_row(GgmlType::from_id(ty).unwrap(), &inp, &mut got).unwrap();
    let f16 = |b: &[u8], at: usize| {
        f64::from(strata_gguf::f16_to_f32(u16::from_le_bytes([
            b[at],
            b[at + 1],
        ])))
    };
    let mut worst = (0f64, 0usize);
    for b in 0..nb {
        let src = &inp[b * bb..(b + 1) * bb];
        let (d, dmin) = (f16(src, 80), f16(src, 82));
        for j in 0..16 {
            let sc = src[j];
            let (dl, ml) = (d * f64::from(sc & 0xF), dmin * f64::from(sc >> 4));
            // sub-block j covers values 16j..16j+16: its 2-bit field is bits 2*((j%8)/2) of the qs byte of its half
            let (at, shift) = (16 + (j / 8) * 32 + (j % 2) * 16, 2 * ((j % 8) / 2));
            for l in 0..16 {
                let want = dl * f64::from((src[at + l] >> shift) & 3) - ml;
                let got = f64::from(got[b * be + 16 * j + l]);
                let e = (got - want).abs() / want.abs().max(dl).max(1e-30);
                if e > worst.0 {
                    worst = (e, b * be + 16 * j + l);
                }
            }
        }
    }
    assert!(
        worst.0 <= 1e-6,
        "value {}: worst relative error {:.3e} against the f64 derivation",
        worst.1,
        worst.0
    );
}

// S01-R028: ggml's `dequantize_row_mxfp4` output (the fixture of `tools/oracle/gen_quant_fixtures.c`) is reproduced bit
// for bit, whole buffer and block by block.
// covers S01-R028
#[test]
fn mxfp4() {
    check("mxfp4.bin");
}

// S01-R027: the Q3_K fixture of `tools/oracle/gen_quant_fixtures.c` (ggml's own `dequantize_row_q3_K` output) is
// reproduced bit for bit, whole buffer and block by block.
// covers S01-R027
#[test]
fn q3_k() {
    check("q3_K.bin");
}

/// A second, independent derivation of S01-R027's formula: the fixture's blocks dequantised value by value in f64 from
/// the documented layout (`hmask:u8[32]`, `qs:u8[64]`, `scales:u8[12]`, `d` at byte 108), unpacking each 6-bit sub-block
/// scale straight from its documented nibble and 2-bit field instead of the dequantiser's word shuffle, and locating the
/// fourth bit of each value from the documented `value % 32` / `value / 32` rule (byte and bit of `hmask`) instead of
/// the dequantiser's half-block loop. Tolerance: 1e-6 of the sub-block's largest value (`|dl| * 4`), i.e. f32-vs-f64
/// rounding of `dl * level` only.
#[test]
fn q3_k_matches_an_independent_f64_derivation() {
    let (ty, be, bb, inp, _) = load("q3_K.bin");
    assert_eq!((ty, be, bb), (11, 256, 110), "the fixture is Q3_K");
    let nb = inp.len() / bb;
    let mut got = vec![0f32; nb * be];
    dequantize_row(GgmlType::from_id(ty).unwrap(), &inp, &mut got).unwrap();
    let f16 = |b: &[u8], at: usize| {
        f64::from(strata_gguf::f16_to_f32(u16::from_le_bytes([
            b[at],
            b[at + 1],
        ])))
    };
    let mut worst = (0f64, usize::MAX);
    for b in 0..nb {
        let src = &inp[b * bb..(b + 1) * bb];
        let d = f16(src, 108);
        for j in 0..16 {
            // 6-bit scale: low nibble of scales[j] (j < 8) or its high nibble, plus the 2-bit field j/4 of scales[8+j%4]
            let low = if j < 8 {
                src[96 + j] & 0xF
            } else {
                src[96 + j - 8] >> 4
            };
            let top = (src[96 + 8 + j % 4] >> (2 * (j / 4))) & 3;
            let dl = d * f64::from(i32::from(low | (top << 4)) - 32);
            // values 16j..16j+16 of the block: qs byte 32 + (j/8)*32 + (j%2)*16 + l, 2-bit field (j%8)/2;
            // the fourth bit is bit j/2 of hmask[(j%2)*16 + l] (set: level 0..3, clear: level -4..-1)
            let (at, shift) = (32 + (j / 8) * 32 + (j % 2) * 16, 2 * ((j % 8) / 2));
            for l in 0..16 {
                let field = i32::from((src[at + l] >> shift) & 3);
                let hi = src[(j % 2) * 16 + l] & (1 << (j / 2)) != 0;
                let level = field - if hi { 0 } else { 4 };
                let want = dl * f64::from(level);
                let got = f64::from(got[b * be + 16 * j + l]);
                let e = (got - want).abs() / want.abs().max(dl.abs() * 4.0).max(1e-30);
                if e > worst.0 {
                    worst = (e, b * be + 16 * j + l);
                }
            }
        }
    }
    assert!(
        worst.0 <= 1e-6,
        "value {}: worst relative error {:.3e} against the f64 derivation",
        worst.1,
        worst.0
    );
    eprintln!(
        "S01-R027 Q3_K: {nb} blocks, worst relative error {:.3e} against the f64 derivation",
        worst.0
    );
}

// covers S01-R019
#[test]
fn f16_bf16_f32_exact() {
    let mut out = [0f32; 4];
    // f16: 1.0, -2.0, smallest subnormal 2^-24, +inf
    let f16: Vec<u8> = [0x3C00u16, 0xC000, 0x0001, 0x7C00]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    dequantize_row(GgmlType::F16, &f16, &mut out).unwrap();
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], -2.0);
    assert_eq!(out[2], 2f32.powi(-24));
    assert!(out[3].is_infinite() && out[3] > 0.0);
    // bf16 is the top half of an f32
    let bf: Vec<u8> = [0x3F80u16, 0xBF80, 0x4000, 0x7FC0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    dequantize_row(GgmlType::Bf16, &bf, &mut out).unwrap();
    assert_eq!(&out[..3], &[1.0, -1.0, 2.0]);
    assert!(out[3].is_nan());
    let f32b: Vec<u8> = [0.5f32, -3.25, 0.0, 1e-30]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    dequantize_row(GgmlType::F32, &f32b, &mut out).unwrap();
    assert_eq!(out, [0.5, -3.25, 0.0, 1e-30]);
}

// covers S01-R008
#[test]
fn rejects_bad_buffers() {
    let mut out = [0f32; 64];
    assert!(
        dequantize_row(GgmlType::Q2_0, &[0u8; 17], &mut out).is_err(),
        "short source"
    );
    assert!(
        dequantize_row(GgmlType::Q2_0, &[0u8; 18], &mut out[..63]).is_err(),
        "dst not a block multiple"
    );
    assert!(GgmlType::from_id(31).is_err(), "removed ggml type id");
    assert!(GgmlType::from_id(9999).is_err());
}

// covers S01-R030
#[test]
fn q4_0() {
    check("q4_0.bin");
}

// covers S01-R030
#[test]
fn q4_1() {
    check("q4_1.bin");
}

// covers S01-R030
#[test]
fn q5_0() {
    check("q5_0.bin");
}

// covers S01-R030
#[test]
fn q5_1() {
    check("q5_1.bin");
}

// covers S01-R030
/// The integer kernels of Q4_0 and Q5_0 against the dequantised row dotted with the dequantised Q8_0 activation (ggml's
/// vec_dot is exactly this, up to float summation order).
#[test]
fn q4_0_and_q5_0_kernels_agree_with_the_dequantised_dot() {
    use strata_gguf::vecdot::{has_kernel_q8_0, vec_dot_q8_0_scalar};
    for file in ["q4_0.bin", "q5_0.bin"] {
        let (ty, be, bb, inp, w) = load(file);
        let t = GgmlType::from_id(ty).unwrap();
        assert!(has_kernel_q8_0(t));
        let nb = inp.len() / bb;
        let d: Vec<f32> = (0..nb).map(|i| 0.01 + 0.002 * (i % 7) as f32).collect();
        let qs: Vec<i8> = (0..nb * be)
            .map(|i| ((i * 37 + 11) % 255) as i32 as i8)
            .collect();
        let got = vec_dot_q8_0_scalar(t, &inp, &d, &qs).unwrap();
        let want: f64 = (0..nb * be)
            .map(|i| f64::from(w[i]) * f64::from(d[i / be]) * f64::from(qs[i]))
            .sum();
        let scale: f64 = (0..nb * be)
            .map(|i| (f64::from(w[i]) * f64::from(d[i / be]) * f64::from(qs[i])).abs())
            .sum();
        assert!(
            (f64::from(got) - want).abs() <= 1e-5 * scale,
            "{file}: kernel {got} vs dequantised dot {want}"
        );
    }
}

// covers S01-R034
/// The Q4_1 and Q5_1 kernels (Q8_0 activation plus the f16-rounded quant sum) against the dequantised row dotted with the
/// dequantised Q8_0 activation. The min term differs by the one f16 rounding of `s` (about 5e-4 relative), so the bound
/// is 2e-3 of the sum of absolute terms, not the 1e-5 of the exact-integer kinds.
#[test]
fn q4_1_and_q5_1_kernels_agree_with_the_dequantised_dot() {
    use strata_gguf::vecdot::{has_kernel_q8_0, vec_dot_q8_0_scalar};
    for file in ["q4_1.bin", "q5_1.bin"] {
        let (ty, be, bb, inp, w) = load(file);
        let t = GgmlType::from_id(ty).unwrap();
        assert!(has_kernel_q8_0(t));
        let nb = inp.len() / bb;
        let d: Vec<f32> = (0..nb).map(|i| 0.01 + 0.002 * (i % 7) as f32).collect();
        let qs: Vec<i8> = (0..nb * be)
            .map(|i| ((i * 37 + 11) % 255) as i32 as i8)
            .collect();
        let got = vec_dot_q8_0_scalar(t, &inp, &d, &qs).unwrap();
        let term = |i: usize| f64::from(w[i]) * f64::from(d[i / be]) * f64::from(qs[i]);
        let want: f64 = (0..nb * be).map(term).sum();
        let scale: f64 = (0..nb * be).map(|i| term(i).abs()).sum();
        assert!(
            (f64::from(got) - want).abs() <= 2e-3 * scale,
            "{file}: kernel {got} vs dequantised dot {want}"
        );
    }
}

// covers S01-R031
#[test]
fn iq1_s() {
    check("iq1_s.bin");
}

// covers S01-R031
/// The IQ1_S integer kernel against the dequantised row dotted with the dequantised Q8_K activation.
#[test]
fn iq1_s_kernel_agrees_with_the_dequantised_dot() {
    use strata_gguf::vecdot::{has_kernel, vec_dot_scalar};
    let (ty, be, bb, inp, w) = load("iq1_s.bin");
    let t = GgmlType::from_id(ty).unwrap();
    assert!(has_kernel(t));
    let nb = inp.len() / bb;
    let d: Vec<f32> = (0..nb).map(|i| 0.01 + 0.002 * (i % 7) as f32).collect();
    let qs: Vec<i8> = (0..nb * be)
        .map(|i| ((i * 37 + 11) % 255) as i32 as i8)
        .collect();
    let got = vec_dot_scalar(t, &inp, &d, &qs).unwrap();
    let term = |i: usize| f64::from(w[i]) * f64::from(d[i / be]) * f64::from(qs[i]);
    let want: f64 = (0..nb * be).map(term).sum();
    let scale: f64 = (0..nb * be).map(|i| term(i).abs()).sum();
    assert!(
        (f64::from(got) - want).abs() <= 1e-5 * scale,
        "kernel {got} vs dequantised dot {want}"
    );
}

// covers S01-R001
/// Every type the crate can read: its numeric id and name map back to it (the `name` table and `id` table cover every
/// variant, and an id never maps to a different type), and its block geometry is non-zero.
#[test]
fn every_supported_type_round_trips_its_id_and_name() {
    const ALL: [GgmlType; 27] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq4Nl,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq2S,
        GgmlType::Iq4Xs,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Bf16,
        GgmlType::Mxfp4,
        GgmlType::I32,
        GgmlType::Q2_0,
        GgmlType::Pq2_0,
        GgmlType::Ptq1_0,
    ];
    let mut ids = std::collections::BTreeMap::new();
    let mut names = std::collections::BTreeSet::new();
    for t in ALL {
        assert_eq!(GgmlType::from_id(t.id()).unwrap(), t, "{t:?}");
        assert!(ids.insert(t.id(), t).is_none(), "id {} twice", t.id());
        assert!(names.insert(t.name()), "name {} twice", t.name());
        assert!(!t.name().is_empty(), "{t:?}");
        assert!(t.block_elems() > 0 && t.block_bytes() > 0, "{t:?}");
    }
    assert_eq!(ALL.len(), names.len());
}
