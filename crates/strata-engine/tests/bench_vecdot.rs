//! Integer kernel vs dequantise-then-dot, single thread (run: `cargo test --release -p strata-engine --test bench_vecdot -- --ignored --nocapture`).
#![allow(missing_docs)]

use std::time::Instant;
use strata_engine::ops::dot;
use strata_engine::quant::quantize_q8_k;
use strata_gguf::vecdot::vec_dot;
use strata_gguf::{GgmlType, dequantize_row};

#[test]
#[ignore = "a benchmark, not a check"]
fn kernels_against_the_reference_path() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let cols = 2048;
    let x: Vec<f32> = (0..cols)
        .map(|_| (rnd() >> 40) as f32 / 1e7 - 0.8)
        .collect();
    let q = quantize_q8_k(&x);
    let (d, qs): (Vec<f32>, Vec<i8>) = (
        q.iter().map(|b| b.d).collect(),
        q.iter().flat_map(|b| b.qs).collect(),
    );
    let xd: Vec<f32> = q
        .iter()
        .flat_map(|b| b.qs.iter().map(move |&v| b.d * f32::from(v)))
        .collect();
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq4Xs,
    ] {
        let rows = 512;
        let rb = cols / ty.block_elems() * ty.block_bytes();
        let mut data: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        for b in data.chunks_mut(ty.block_bytes()) {
            b[0] = 0x00;
            b[1] = 0x2c; // a small finite f16 scale in the block's first half-word
        }
        let mut scratch = vec![0f32; cols];
        let reps = 20;
        let t = Instant::now();
        let mut acc = 0f32;
        for _ in 0..reps {
            for r in 0..rows {
                dequantize_row(ty, &data[r * rb..(r + 1) * rb], &mut scratch).unwrap();
                acc += dot(&scratch, &xd);
            }
        }
        let old = t.elapsed().as_nanos() as f64 / (reps * rows * cols) as f64;
        let t = Instant::now();
        for _ in 0..reps {
            for r in 0..rows {
                acc += vec_dot(ty, &data[r * rb..(r + 1) * rb], &d, &qs).unwrap();
            }
        }
        let new = t.elapsed().as_nanos() as f64 / (reps * rows * cols) as f64;
        println!(
            "{:<8} dequant+dot {old:.3} ns/weight   integer kernel {new:.3} ns/weight   ({:.1}x)",
            ty.name(),
            old / new
        );
        std::hint::black_box(acc);
    }
}

/// Scalar kernel vs the AVX2 dispatch (`vec_dot`), single thread, same data (S11-R010). Covers all twelve types with
/// an integer kernel: Q8_K-activation types use Q8_K quants, Q8_0-activation types use Q8_0 quants. Run:
/// `cargo test --release -p strata-engine --test bench_vecdot -- --ignored --nocapture scalar_vs_avx2`.
#[test]
#[ignore = "a benchmark, not a check"]
fn scalar_vs_avx2() {
    use strata_engine::quant::quantize_q8_0;
    use strata_gguf::f16_to_f32;
    use strata_gguf::vecdot::{
        has_kernel, simd_enabled, vec_dot_q8_0, vec_dot_q8_0_scalar, vec_dot_scalar,
    };
    println!("AVX2 kernels active: {}", simd_enabled());
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let cols = 2048;
    let x: Vec<f32> = (0..cols)
        .map(|_| (rnd() >> 40) as f32 / 1e7 - 0.8)
        .collect();
    let q8k = quantize_q8_k(&x);
    let (k_d, k_qs): (Vec<f32>, Vec<i8>) = (
        q8k.iter().map(|b| b.d).collect(),
        q8k.iter().flat_map(|b| b.qs).collect(),
    );
    let q80 = quantize_q8_0(&x);
    let (z_d, z_qs): (Vec<f32>, Vec<i8>) = (
        q80.iter().map(|b| f16_to_f32(b.d)).collect(),
        q80.iter().flat_map(|b| b.qs).collect(),
    );
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Xs,
        GgmlType::Iq2Xxs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq2S,
        GgmlType::Iq3S,
        GgmlType::Iq1M,
        GgmlType::Q8_0,
        GgmlType::Iq4Nl,
        GgmlType::Q2_0,
    ] {
        type Kernel = fn(GgmlType, &[u8], &[f32], &[i8]) -> Option<f32>;
        let (scalar_fn, simd_fn, d, qs): (Kernel, Kernel, &[f32], &[i8]) = if has_kernel(ty) {
            (vec_dot_scalar, vec_dot, &k_d, &k_qs)
        } else {
            (vec_dot_q8_0_scalar, vec_dot_q8_0, &z_d, &z_qs)
        };
        let rows = 512;
        let rb = cols / ty.block_elems() * ty.block_bytes();
        let mut data: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        for b in data.chunks_mut(ty.block_bytes()) {
            if ty == GgmlType::Iq1M {
                // a finite scale: nibble k of 0x2c00 goes into the top nibble of scale word k (bytes 48..56)
                for k in 0..4 {
                    let nib = (0x2c00u16 >> (4 * k)) & 0xF;
                    b[49 + 2 * k] = (b[49 + 2 * k] & 0x0F) | ((nib as u8) << 4);
                }
            } else {
                // a finite f16 scale in each block's scale position (Q6_K keeps it at byte 208)
                let at = if ty == GgmlType::Q6K { 208 } else { 0 };
                b[at] = 0x00;
                b[at + 1] = 0x2c;
            }
        }
        let reps = 20;
        let t = Instant::now();
        let mut acc = 0f32;
        for _ in 0..reps {
            for r in 0..rows {
                acc += scalar_fn(ty, &data[r * rb..(r + 1) * rb], d, qs).unwrap();
            }
        }
        let scalar = t.elapsed().as_nanos() as f64 / (reps * rows * cols) as f64;
        let t = Instant::now();
        for _ in 0..reps {
            for r in 0..rows {
                acc += simd_fn(ty, &data[r * rb..(r + 1) * rb], d, qs).unwrap();
            }
        }
        let simd = t.elapsed().as_nanos() as f64 / (reps * rows * cols) as f64;
        println!(
            "{:<8} scalar {scalar:.3} ns/weight   dispatch {simd:.3} ns/weight   ({:.2}x)",
            ty.name(),
            scalar / simd
        );
        std::hint::black_box(acc);
    }
}

/// The f32 dot (`strata_gguf::vecdot::dot_f32`, AVX2 when active) vs its scalar reference, single thread, length 2048
/// (S11-R010). Run: `cargo test --release -p strata-engine --test bench_vecdot -- --ignored --nocapture dot_f32`.
#[test]
#[ignore = "a benchmark, not a check"]
fn dot_f32_scalar_vs_avx2() {
    use strata_gguf::vecdot::{dot_f32, dot_f32_scalar};
    let n = 2048;
    let a: Vec<f32> = (0..n)
        .map(|i| ((i * 37 % 101) as f32) / 50.0 - 1.0)
        .collect();
    let b: Vec<f32> = (0..n)
        .map(|i| ((i * 53 % 97) as f32) / 48.0 - 1.0)
        .collect();
    let reps = 200_000;
    let t = Instant::now();
    let mut acc = 0f32;
    for _ in 0..reps {
        acc += dot_f32_scalar(&a, &b);
    }
    let scalar = t.elapsed().as_nanos() as f64 / (reps * n) as f64;
    let t = Instant::now();
    for _ in 0..reps {
        acc += dot_f32(&a, &b);
    }
    let simd = t.elapsed().as_nanos() as f64 / (reps * n) as f64;
    println!(
        "dot_f32  scalar {scalar:.4} ns/element   dispatch {simd:.4} ns/element   ({:.2}x)",
        scalar / simd
    );
    std::hint::black_box(acc);
}
