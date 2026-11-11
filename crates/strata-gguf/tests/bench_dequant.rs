//! Dequantisation speed per type (run: `cargo test --release -p strata-gguf --test bench_dequant -- --ignored --nocapture`).
#![allow(missing_docs)]

use std::time::Instant;
use strata_gguf::{GgmlType, dequantize_row};

#[test]
#[ignore = "a benchmark, not a check"]
fn nanoseconds_per_element() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq2S,
        GgmlType::Iq3S,
        GgmlType::Iq4Xs,
        GgmlType::Q8_0,
    ] {
        let blocks = 4096;
        let n = blocks * ty.block_elems();
        let mut src: Vec<u8> = (0..blocks * ty.block_bytes())
            .map(|_| rnd() as u8)
            .collect();
        // keep the f16 scales finite and small so the work is the same as on real data
        for b in src.chunks_mut(ty.block_bytes()) {
            b[0] = 0x00;
            b[1] = 0x2c;
        }
        let mut dst = vec![0f32; n];
        dequantize_row(ty, &src, &mut dst).unwrap();
        let start = Instant::now();
        let reps = 20;
        for _ in 0..reps {
            dequantize_row(ty, &src, &mut dst).unwrap();
        }
        let ns = start.elapsed().as_nanos() as f64 / (reps * n) as f64;
        println!(
            "{:<8} {ns:.3} ns/element ({:.1} M elements/s)",
            ty.name(),
            1e3 / ns
        );
        std::hint::black_box(&dst);
    }
}
