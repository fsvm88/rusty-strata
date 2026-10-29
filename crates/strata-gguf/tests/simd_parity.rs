//! S11-R010: the AVX2 integer kernels (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_XXS, IQ3_XXS) are bit-identical to the scalar kernels on seeded
//! random and edge-value blocks; the scalar kernels work on their own; `STRATA_NO_SIMD` disables the AVX2 path.
#![allow(missing_docs)]

use strata_gguf::vecdot::{simd_enabled, vec_dot, vec_dot_scalar};
use strata_gguf::{GgmlType, dequantize_row, f32_to_f16};

/// Types with an AVX2 kernel.
const SIMD_TYPES: [GgmlType; 6] = [
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Iq4Xs,
    GgmlType::Iq2Xxs,
    GgmlType::Iq3Xxs,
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

/// Byte offset of the f16 scale that every kernel reads, and of the K-quant min (when present).
fn scale_offsets(ty: GgmlType) -> Vec<usize> {
    match ty {
        GgmlType::Q6K => vec![208],
        GgmlType::Q4K | GgmlType::Q5K => vec![0, 2],
        _ => vec![0],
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
        for at in scale_offsets(ty) {
            b[at..at + 2].copy_from_slice(&f16_scale(r).to_le_bytes());
        }
    }
    row
}

/// `n` Q8_K-style activation quants: random, or one of the extreme patterns (all -128, all 127, all 0, a mix of
/// extremes).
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

fn assert_bit_identical(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8], ctx: &str) {
    let scalar = vec_dot_scalar(ty, row, d, qs).expect("type has a scalar kernel");
    let dispatched = vec_dot(ty, row, d, qs).expect("type has a kernel");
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
        for case in 0..4000 {
            let blocks = 1 + r.below(3) as usize;
            let row = weight_row(ty, blocks, None, &mut r);
            let d = activation_scales(blocks, &mut r);
            let qs = activation_quants(blocks * 256, &mut r);
            assert_bit_identical(ty, &row, &d, &qs, &format!("case {case}, {blocks} blocks"));
        }
    }
}

// covers S11-R010
#[test]
fn simd_matches_scalar_bit_for_bit_on_edge_patterns() {
    let mut r = Rng(SEED ^ 0xed9e);
    for ty in SIMD_TYPES {
        for fill in [0x00u8, 0xFF, 0x55, 0xAA, 0x0F, 0xF0, 0x80, 0x7F] {
            for q in [-128i8, 127, 0] {
                for blocks in [1usize, 2] {
                    let row = weight_row(ty, blocks, Some(fill), &mut r);
                    let d = vec![1.0f32; blocks];
                    let qs = vec![q; blocks * 256];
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
                for at in scale_offsets(ty) {
                    b[at..at + 2].copy_from_slice(&f32_to_f16(65504.0).to_le_bytes());
                }
            }
            let qs: Vec<i8> = (0..512)
                .map(|i| if i % 2 == 0 { -128 } else { 127 })
                .collect();
            assert_bit_identical(
                ty,
                &row,
                &[1.0e4, 3.0e-3],
                &qs,
                &format!("max scales, fill {fill:#04x}"),
            );
        }
    }
}

// covers S11-R010
#[test]
fn scalar_kernels_agree_with_the_dequantised_dot_on_their_own() {
    let mut r = Rng(SEED ^ 0x0ddba11);
    for ty in SIMD_TYPES {
        for case in 0..300 {
            let blocks = 1 + r.below(3) as usize;
            let n = blocks * 256;
            let row = weight_row(ty, blocks, None, &mut r);
            let d = activation_scales(blocks, &mut r);
            let qs = activation_quants(n, &mut r);
            let got = vec_dot_scalar(ty, &row, &d, &qs).expect("scalar kernel");
            let mut w = vec![0f32; n];
            dequantize_row(ty, &row, &mut w).expect("dequantise");
            let (mut want, mut mag) = (0f64, 0f64);
            for (i, wi) in w.iter().enumerate() {
                let x = f64::from(d[i / 256]) * f64::from(qs[i]);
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
