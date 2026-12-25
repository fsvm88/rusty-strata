//! S11-R010: the AVX2 integer kernels are bit-identical to the scalar kernels on seeded random and edge-value blocks, for
//! every type with an integer kernel (Q8_K-activation k/i-quants, and the Q8_0-activation Q8_0, IQ4_NL and Q2_0); the
//! scalar kernels work on their own; `STRATA_NO_SIMD` disables the AVX2 path.
#![allow(missing_docs)]

use strata_gguf::vecdot::{
    has_kernel, has_kernel_q8_0, simd_enabled, vec_dot, vec_dot_q8_0, vec_dot_q8_0_scalar,
    vec_dot_scalar,
};
use strata_gguf::{GgmlType, dequantize_row, f32_to_f16};

/// Types with an AVX2 kernel: the Q8_K-activation types, then the Q8_0-activation types.
const SIMD_TYPES: [GgmlType; 23] = [
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Iq4Xs,
    GgmlType::Iq2Xxs,
    GgmlType::Iq2Xs,
    GgmlType::Iq3Xxs,
    GgmlType::Iq2S,
    GgmlType::Iq3S,
    GgmlType::Iq1M,
    GgmlType::Q8_0,
    GgmlType::Iq4Nl,
    GgmlType::Q2_0,
    GgmlType::Mxfp4,
    GgmlType::Q4_0,
    GgmlType::Q5_0,
    GgmlType::Q4_1,
    GgmlType::Q5_1,
    GgmlType::Iq1S,
    GgmlType::Pq2_0,
    GgmlType::Ptq1_0,
];

const SEED: u64 = 0x5a5a_1357_9bdf_0246;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn f32_in(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next() >> 40) as f32 / (1u64 << 24) as f32 * (hi - lo)
    }
}

/// Byte offset of the f16 scale that every kernel reads, and of the K-quant min (when present). IQ1_M has no such
/// offset: its scale is spread over the top nibbles of its four scale words (see [`put_scale`]).
fn scale_offsets(ty: GgmlType) -> Vec<usize> {
    match ty {
        GgmlType::Q6K => vec![208],
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => vec![0, 2],
        GgmlType::Q2K => vec![80, 82],
        GgmlType::Q3K => vec![108],
        GgmlType::Ptq1_0 => vec![26],
        _ => vec![0],
    }
}

/// Writes the f16 `bits` as the block's scale: at [`scale_offsets`], or for IQ1_M into the top nibble of each of the
/// four u16 scale words at bytes 48..56 (nibble `k` of `bits` goes to word `k`, as `iq1_m_dot_with` reads it back).
fn put_scale(ty: GgmlType, b: &mut [u8], bits: u16) {
    if ty == GgmlType::Iq1M {
        for k in 0..4 {
            let at = 49 + 2 * k;
            b[at] = (b[at] & 0x0F) | ((((bits >> (4 * k)) & 0xF) as u8) << 4);
        }
        return;
    }
    for at in scale_offsets(ty) {
        b[at..at + 2].copy_from_slice(&bits.to_le_bytes());
    }
}

/// A finite f16 scale: edge values (zero, subnormals, the largest finite value, both signs) or random bits.
fn f16_scale(r: &mut Rng) -> u16 {
    const EDGES: [u16; 8] = [
        0x0000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0x8000, 0xFBFF, 0x8001,
    ];
    if r.below(3) == 0 {
        return EDGES[r.below(EDGES.len() as u64) as usize];
    }
    let mut x = r.next() as u16;
    if (x >> 10) & 0x1F == 0x1F {
        x &= !0x0400; // keep the exponent below infinity/NaN
    }
    x
}

/// `blocks` random weight blocks of `ty`. `fill` pins every byte (edge patterns) before the scales are set.
fn weight_row(ty: GgmlType, blocks: usize, fill: Option<u8>, r: &mut Rng) -> Vec<u8> {
    let mut row: Vec<u8> = (0..blocks * ty.block_bytes())
        .map(|_| fill.unwrap_or_else(|| (r.next() >> 24) as u8))
        .collect();
    for b in row.chunks_mut(ty.block_bytes()) {
        if ty == GgmlType::Mxfp4 {
            // an E8M0 scale byte: normal exponents only (255 is NaN, 0 is the denormal edge)
            b[0] = 100 + r.below(50) as u8;
        } else if ty == GgmlType::Iq1M {
            put_scale(ty, b, f16_scale(r));
        } else {
            for at in scale_offsets(ty) {
                b[at..at + 2].copy_from_slice(&f16_scale(r).to_le_bytes());
            }
        }
    }
    row
}

/// `blocks` rounded up so the row is a whole number of activation blocks (PQ2_0's 128-value blocks against 256-value Q8_K
/// blocks come in pairs).
fn whole_acts(ty: GgmlType, blocks: usize) -> usize {
    (blocks * ty.block_elems()).next_multiple_of(act_block(ty)) / ty.block_elems()
}

/// Activation block length of `ty`'s integer kernel: 256 for the Q8_K types, 32 for the Q8_0 types.
fn act_block(ty: GgmlType) -> usize {
    if has_kernel(ty) { 256 } else { 32 }
}

/// `n` activation quants: random, or one of the extreme patterns (all -128, all 127, all 0, a mix of extremes).
fn activation_quants(n: usize, r: &mut Rng) -> Vec<i8> {
    match r.below(5) {
        0 => vec![-128; n],
        1 => vec![127; n],
        2 => vec![0; n],
        3 => (0..n)
            .map(|_| [-128i8, 127, 0, -1, 1][r.below(5) as usize])
            .collect(),
        _ => (0..n).map(|_| (r.next() >> 24) as i8).collect(),
    }
}

/// Per-block activation scales: random, zero, or the extremes of the f32 range that stay finite in a sum.
fn activation_scales(n: usize, r: &mut Rng) -> Vec<f32> {
    (0..n)
        .map(|_| match r.below(6) {
            0 => 0.0,
            1 => f32::MIN_POSITIVE,
            2 => 1.0e4,
            _ => r.f32_in(1e-6, 1e3),
        })
        .collect()
}

/// `(scalar, dispatched)` results of `ty`'s dot product: the scalar kernel, and the dispatch (AVX2 when active).
fn both(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> (f32, f32) {
    if has_kernel(ty) {
        (
            vec_dot_scalar(ty, row, d, qs).expect("scalar kernel"),
            vec_dot(ty, row, d, qs).expect("kernel"),
        )
    } else {
        assert!(has_kernel_q8_0(ty), "{ty:?} has no integer kernel");
        (
            vec_dot_q8_0_scalar(ty, row, d, qs).expect("scalar kernel"),
            vec_dot_q8_0(ty, row, d, qs).expect("kernel"),
        )
    }
}

fn assert_bit_identical(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8], ctx: &str) {
    let (scalar, dispatched) = both(ty, row, d, qs);
    assert_eq!(
        dispatched.to_bits(),
        scalar.to_bits(),
        "{ty:?} {ctx}: AVX2 (or dispatched) result {dispatched} differs from scalar {scalar} (rng seed {SEED:#x})"
    );
}

// covers S11-R010
#[test]
fn simd_matches_scalar_bit_for_bit_on_random_blocks() {
    let mut r = Rng(SEED);
    for ty in SIMD_TYPES {
        let ab = act_block(ty);
        for case in 0..4000 {
            let blocks = whole_acts(ty, 1 + r.below(3) as usize);
            let cols = blocks * ty.block_elems();
            let row = weight_row(ty, blocks, None, &mut r);
            let d = activation_scales(cols / ab, &mut r);
            let qs = activation_quants(cols, &mut r);
            assert_bit_identical(ty, &row, &d, &qs, &format!("case {case}, {blocks} blocks"));
        }
    }
}

// covers S11-R010
#[test]
fn simd_matches_scalar_bit_for_bit_on_edge_patterns() {
    let mut r = Rng(SEED ^ 0xed9e);
    for ty in SIMD_TYPES {
        let ab = act_block(ty);
        for fill in [0x00u8, 0xFF, 0x55, 0xAA, 0x0F, 0xF0, 0x80, 0x7F] {
            for q in [-128i8, 127, 0] {
                for blocks in [1usize, 2].map(|b| whole_acts(ty, b)) {
                    let cols = blocks * ty.block_elems();
                    let row = weight_row(ty, blocks, Some(fill), &mut r);
                    let d = vec![1.0f32; cols / ab];
                    let qs = vec![q; cols];
                    assert_bit_identical(
                        ty,
                        &row,
                        &d,
                        &qs,
                        &format!("fill {fill:#04x}, activation {q}, {blocks} blocks"),
                    );
                }
            }
            // largest finite f16 scale in every scale position, with the extreme activations
            let mut row = weight_row(ty, 2, Some(fill), &mut r);
            for b in row.chunks_mut(ty.block_bytes()) {
                put_scale(ty, b, f32_to_f16(65504.0));
            }
            let cols = 2 * ty.block_elems();
            let qs: Vec<i8> = (0..cols)
                .map(|i| if i % 2 == 0 { -128 } else { 127 })
                .collect();
            let d: Vec<f32> = (0..cols / ab)
                .map(|i| if i % 2 == 0 { 1.0e4 } else { 3.0e-3 })
                .collect();
            assert_bit_identical(ty, &row, &d, &qs, &format!("max scales, fill {fill:#04x}"));
        }
    }
}

// covers S11-R010
#[test]
fn scalar_kernels_agree_with_the_dequantised_dot_on_their_own() {
    let mut r = Rng(SEED ^ 0x0ddba11);
    for ty in SIMD_TYPES {
        // Q4_1 / Q5_1 follow ggml's Q8_1 pairing (the min term uses `f16(d_y * sum y)`), so they are not a plain dequantised dot (S01-R034)
        if matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1) {
            continue;
        }
        let ab = act_block(ty);
        for case in 0..300 {
            let blocks = whole_acts(ty, 1 + r.below(3) as usize);
            let n = blocks * ty.block_elems();
            let row = weight_row(ty, blocks, None, &mut r);
            let d = activation_scales(n / ab, &mut r);
            let qs = activation_quants(n, &mut r);
            let got = if has_kernel(ty) {
                vec_dot_scalar(ty, &row, &d, &qs)
            } else {
                vec_dot_q8_0_scalar(ty, &row, &d, &qs)
            }
            .expect("scalar kernel");
            let mut w = vec![0f32; n];
            dequantize_row(ty, &row, &mut w).expect("dequantise");
            let (mut want, mut mag) = (0f64, 0f64);
            for (i, wi) in w.iter().enumerate() {
                let x = f64::from(d[i / ab]) * f64::from(qs[i]);
                want += f64::from(*wi) * x;
                mag += (f64::from(*wi) * x).abs();
            }
            assert!(
                (f64::from(got) - want).abs() <= 2e-5 * mag.max(1e-9),
                "{ty:?} case {case}: scalar {got} vs dequantised {want} (rng seed {SEED:#x})"
            );
        }
    }
}

// covers S11-R010
#[test]
fn avx2_path_is_active_on_this_machine_when_available() {
    if !cpu_has_avx2() {
        eprintln!("note: this CPU reports no AVX2; the SIMD path is not exercised here");
        return;
    }
    if std::env::var_os("STRATA_NO_SIMD").is_some_and(|v| !v.is_empty() && v != "0") {
        eprintln!("note: STRATA_NO_SIMD is set; the SIMD path is disabled for this run");
        return;
    }
    assert!(
        simd_enabled(),
        "AVX2 is available and not disabled, so the kernels must be active"
    );
}

#[cfg(target_arch = "x86_64")]
fn cpu_has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_has_avx2() -> bool {
    false
}

// covers S11-R010
#[test]
fn escape_hatch_disables_simd_in_a_fresh_process() {
    // In the child (STRATA_NO_SIMD=1, set below): the flag is read once, so the dispatch is the scalar path.
    if std::env::var("STRATA_NO_SIMD").as_deref() == Ok("1") {
        assert!(
            !simd_enabled(),
            "STRATA_NO_SIMD=1 must disable the AVX2 kernels"
        );
        let mut r = Rng(SEED ^ 0x1);
        let row = weight_row(GgmlType::Q6K, 2, None, &mut r);
        let d = activation_scales(2, &mut r);
        let qs = activation_quants(512, &mut r);
        assert_bit_identical(GgmlType::Q6K, &row, &d, &qs, "with SIMD disabled");
        return;
    }
    // The flag is read once per process, so the check runs in a child process with the variable set.
    let exe = std::env::current_exe().expect("path of the test binary");
    let out = std::process::Command::new(exe)
        .args([
            "--exact",
            "escape_hatch_disables_simd_in_a_fresh_process",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("STRATA_NO_SIMD", "1")
        .output()
        .expect("spawn the child test process");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "child process failed or did not run the test:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// covers S11-R010
#[test]
#[should_panic]
fn an_unequal_length_dot_is_rejected_instead_of_read_past_the_shorter_slice() {
    use strata_gguf::vecdot::dot_f32;
    // the AVX2 kernel derives its bounds from `a`; before the length check this read 24 floats past `b`
    let _ = dot_f32(&[1.0; 32], &[1.0; 8]);
}

// covers S11-R010
#[test]
fn f32_dot_matches_scalar_bit_for_bit() {
    use strata_gguf::vecdot::{dot_f32, dot_f32_scalar};
    let mut r = Rng(SEED ^ 0xf32d);
    for case in 0..2000 {
        // lengths 0..=300, so every tail length 0..8 and the empty case are covered
        let n = r.below(301) as usize;
        let vals = |r: &mut Rng| -> Vec<f32> {
            (0..n)
                .map(|_| match r.below(8) {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f32::MIN_POSITIVE,
                    3 => 3.0e4,
                    _ => r.f32_in(-8.0, 8.0),
                })
                .collect()
        };
        let a = vals(&mut r);
        let b = vals(&mut r);
        let (want, got) = (dot_f32_scalar(&a, &b), dot_f32(&a, &b));
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "f32 dot case {case}, length {n}: {got} vs scalar {want} (rng seed {SEED:#x})"
        );
    }
}

// covers S11-R010, S27-R022: four rows at once give the bits of four rows one after the other
#[test]
fn four_axpys_in_one_pass_equal_four_in_turn() {
    use strata_gguf::vecdot::{axpy_f32, axpy4_f32};
    for n in [0usize, 1, 7, 8, 9, 63, 64, 65, 71, 256, 300] {
        let value = |i: usize| ((i * 7919 + 13) % 2003) as f32 / 517.0 - 1.9;
        let rows: Vec<Vec<f32>> = (0..4)
            .map(|r| (0..n).map(|i| value(i + r * 977)).collect())
            .collect();
        let k = [0.37f32, -1.0e-3, 2.5, 0.123_456_7];
        let start: Vec<f32> = (0..n).map(|i| value(i + 5000)).collect();
        let mut want = start.clone();
        for (row, k) in rows.iter().zip(k) {
            axpy_f32(&mut want, row, k);
        }
        let mut got = start;
        axpy4_f32(&mut got, [&rows[0], &rows[1], &rows[2], &rows[3]], k);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&want), bits(&got), "length {n}");
    }
}
