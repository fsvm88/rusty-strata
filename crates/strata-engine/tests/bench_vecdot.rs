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

/// Scalar kernel vs the AVX2 dispatch (`vec_dot`), single thread, same data (S11-R010). Run:
/// `cargo test --release -p strata-engine --test bench_vecdot -- --ignored --nocapture scalar_vs_avx2`.
#[test]
#[ignore = "a benchmark, not a check"]
fn scalar_vs_avx2() {
    use strata_gguf::vecdot::{simd_enabled, vec_dot_scalar};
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
    let q = quantize_q8_k(&x);
    let (d, qs): (Vec<f32>, Vec<i8>) = (
        q.iter().map(|b| b.d).collect(),
        q.iter().flat_map(|b| b.qs).collect(),
    );
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Xs,
        GgmlType::Iq2Xxs,
        GgmlType::Iq3Xxs,
    ] {
        let rows = 512;
        let rb = cols / ty.block_elems() * ty.block_bytes();
        let mut data: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        // a finite f16 scale in each block's scale position (Q6_K keeps it at byte 208)
        let at = if ty == GgmlType::Q6K { 208 } else { 0 };
        for b in data.chunks_mut(ty.block_bytes()) {
            b[at] = 0x00;
            b[at + 1] = 0x2c;
        }
        let reps = 20;
        let t = Instant::now();
        let mut acc = 0f32;
        for _ in 0..reps {
            for r in 0..rows {
                acc += vec_dot_scalar(ty, &data[r * rb..(r + 1) * rb], &d, &qs).unwrap();
            }
        }
        let scalar = t.elapsed().as_nanos() as f64 / (reps * rows * cols) as f64;
        let t = Instant::now();
        for _ in 0..reps {
            for r in 0..rows {
                acc += vec_dot(ty, &data[r * rb..(r + 1) * rb], &d, &qs).unwrap();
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
