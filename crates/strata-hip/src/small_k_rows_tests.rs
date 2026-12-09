//! S19-R146: `native_small_k_rows_kernel` (every warp computes its own small-K rows) against `native_small_mmvq_kernel` (a
//! block of four warps per four rows), bit for bit, over the small-K kinds and shapes, with negative, zero and negative-zero
//! scales and all-zero blocks so that signed zeros reach the cross-warp adds. Plus a timing probe at the Qwen4 decode shapes.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, f32_buffer_of};
use strata_gguf::GgmlType;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

/// f16 scales: positive, negative, one, zero and negative zero.
const SCALES: [u16; 6] = [0x2c00, 0xac00, 0x3c00, 0xbc00, 0x0000, 0x8000];

/// `rows` rows of `cols` inputs of a small-K kind: random quant bytes, a scale from [`SCALES`], and one block in eight with
/// all quants zero (Q8_0) or all at the zero code (the 4-bit kinds) so that its dot is a signed zero.
fn weights(kind: GgmlType, rows: usize, cols: usize, r: &mut Lcg) -> Vec<u8> {
    let bb = match kind {
        GgmlType::Q8_0 => 34,
        GgmlType::Q5_0 => 22,
        _ => 18,
    };
    let n = rows * cols / 32;
    let mut w = vec![0u8; n * bb];
    for b in w.chunks_mut(bb) {
        for v in b.iter_mut() {
            *v = r.next() as u8;
        }
        let d = SCALES[(r.next() % SCALES.len() as u64) as usize];
        b[..2].copy_from_slice(&d.to_le_bytes());
        if r.next().is_multiple_of(8) {
            match kind {
                GgmlType::Q8_0 => b[2..].fill(0),
                // Q4_0: code 8 is zero; Q5_0: low nibble 0 with the high bit 1 is 16 - 16 = 0
                GgmlType::Q4_0 => b[2..].fill(0x88),
                GgmlType::Q5_0 => {
                    b[2..6].fill(0xff);
                    b[6..].fill(0x00);
                }
                // IQ4_NL has no zero code: leave it random
                _ => {}
            }
        }
    }
    w
}

// covers S19-R146
#[test]
fn the_small_k_rows_kernel_equals_the_block_kernel_bit_for_bit() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(0x5eed_0146);
    let cases: [(GgmlType, &[usize]); 4] = [
        (GgmlType::Q8_0, &[32, 64, 96, 256, 480, 512, 992]),
        (GgmlType::Q4_0, &[32, 256, 512, 1024, 2016]),
        (GgmlType::Q5_0, &[32, 256, 1024, 2016]),
        (GgmlType::Iq4Nl, &[32, 512, 2016]),
    ];
    let rows_set = [1usize, 3, 4, 5, 15, 16, 17, 33, 2048, 8193];
    let mut checked = 0;
    for (kind, cols_set) in cases {
        for &cols in cols_set {
            let x: Vec<f32> = (0..cols)
                .map(|i| match i % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => ((r.next() % 2001) as f32 - 1000.0) / 250.0,
                })
                .collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let q = hip.alloc(Hip::q8_1_bytes(cols, 1)).unwrap();
            hip.quantize_q8_1_native(&xb, &q, cols).unwrap();
            for &rows in &rows_set {
                let wb = hip.buffer(&weights(kind, rows, cols, &mut r)).unwrap();
                let (y_old, y_new) = (hip.alloc(rows * 4).unwrap(), hip.alloc(rows * 4).unwrap());
                let prev = hip.set_small_k_rows(false);
                hip.mmvq_pre(kind, &wb, 0, &q, &y_old, cols, rows).unwrap();
                hip.sync().unwrap();
                hip.set_small_k_rows(true);
                hip.mmvq_pre(kind, &wb, 0, &q, &y_new, cols, rows).unwrap();
                hip.sync().unwrap();
                hip.set_small_k_rows(prev);
                let (a, b) = (
                    hip.download_f32(&y_old, rows).unwrap(),
                    hip.download_f32(&y_new, rows).unwrap(),
                );
                let bad = a
                    .iter()
                    .zip(&b)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                assert_eq!(bad, 0, "{kind:?} {rows}x{cols}: {bad} rows differ");
                checked += rows;
            }
        }
    }
    assert!(checked > 100_000, "the sweep ran ({checked} rows)");
}

// covers S19-R165
/// The long-K single-column kernel (`native_small_mmvq_kernel<_, _, false>`, one block a row, its K loop unrolled four times)
/// against the multi-column kernel on two equal columns: both columns equal the single-column output bit for bit, at K up
/// to 8,192 (the Qwen4 attention output) and the trip counts around the unroll factor.
#[test]
fn the_long_k_single_column_kernel_equals_the_multi_column_kernel_bit_for_bit() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(0x5eed_0165);
    let cases: [(GgmlType, &[usize]); 4] = [
        (GgmlType::Q8_0, &[1024, 2048, 3072, 4096, 5120, 8192, 9216]),
        (GgmlType::Q4_0, &[2048, 4096, 6144, 8192]),
        (GgmlType::Q5_0, &[2048, 8192]),
        (GgmlType::Iq4Nl, &[2048, 8192]),
    ];
    let rows_set = [1usize, 4, 5, 256, 2048];
    let mut checked = 0;
    for (kind, cols_set) in cases {
        for &cols in cols_set {
            let x: Vec<f32> = (0..cols)
                .map(|i| match i % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => ((r.next() % 2001) as f32 - 1000.0) / 250.0,
                })
                .collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let q1 = hip.alloc(Hip::q8_1_bytes(cols, 1)).unwrap();
            hip.quantize_q8_1_native(&xb, &q1, cols).unwrap();
            let x2: Vec<f32> = x.iter().chain(&x).copied().collect();
            let xb2 = f32_buffer_of(&hip, &x2).unwrap();
            let q2 = hip.alloc(Hip::q8_1_rows_bytes(cols, 2)).unwrap();
            hip.quantize_q8_1(&xb2, &q2, cols, 2).unwrap();
            for &rows in &rows_set {
                let wb = hip.buffer(&weights(kind, rows, cols, &mut r)).unwrap();
                let (y1, y2) = (hip.alloc(rows * 4).unwrap(), hip.alloc(rows * 8).unwrap());
                hip.mmvq_pre(kind, &wb, 0, &q1, &y1, cols, rows).unwrap();
                hip.mmvq_pre_cols(kind, &wb, &q2, &y2, cols, rows, 2)
                    .unwrap();
                hip.sync().unwrap();
                let (a, b) = (
                    hip.download_f32(&y1, rows).unwrap(),
                    hip.download_f32(&y2, rows * 2).unwrap(),
                );
                for (c, col) in b.chunks(rows).enumerate() {
                    let bad = a
                        .iter()
                        .zip(col)
                        .filter(|(p, q)| p.to_bits() != q.to_bits())
                        .count();
                    assert_eq!(
                        bad, 0,
                        "{kind:?} {rows}x{cols} column {c}: {bad} rows differ"
                    );
                }
                checked += rows;
            }
        }
    }
    assert!(checked > 30_000, "the sweep ran ({checked} rows)");
}

/// Back-to-back launches of both kernels at the Qwen4-35B-A3B small-K shapes (the hc up, 8,192 x 256, and the shared expert's
/// down, 2,048 x 512, Q8_0). Run alone:
/// `cargo test -p strata-hip --release --lib small_k_rows_tests::probe -- --ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_small_k_rows_time() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(0x5eed_0147);
    for (rows, cols) in [(8192usize, 256usize), (2048, 512)] {
        let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 - 6.0).collect();
        let xb = f32_buffer_of(&hip, &x).unwrap();
        let q = hip.alloc(Hip::q8_1_bytes(cols, 1)).unwrap();
        hip.quantize_q8_1_native(&xb, &q, cols).unwrap();
        // 16 distinct copies so a launch does not find its weights in the caches
        let ws: Vec<_> = (0..16)
            .map(|_| {
                hip.buffer(&weights(GgmlType::Q8_0, rows, cols, &mut r))
                    .unwrap()
            })
            .collect();
        let y = hip.alloc(rows * 4).unwrap();
        for on in [false, true, false, true] {
            let prev = hip.set_small_k_rows(on);
            let n = 4000;
            let t = std::time::Instant::now();
            for i in 0..n {
                hip.mmvq_pre(GgmlType::Q8_0, &ws[i % 16], 0, &q, &y, cols, rows)
                    .unwrap();
            }
            hip.sync().unwrap();
            hip.set_small_k_rows(prev);
            let us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            println!(
                "small-K {rows}x{cols} {}: {us:.2} us",
                if on { "rows kernel" } else { "block kernel" }
            );
        }
    }
}

// covers S19-R147
#[test]
fn the_fused_hc_up_equals_the_silu_quantiser_then_the_up_matvec_bit_for_bit() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(0x5eed_0148);
    let mut checked = 0;
    for &rank in &[32usize, 96, 256, 320, 512, 992] {
        for &rows in &[1usize, 5, 16, 17, 2048, 8192, 8195] {
            for &scale in &[0.25f32, -1.5] {
                let x: Vec<f32> = (0..rank)
                    .map(|i| match i % 13 {
                        0 => 0.0,
                        1 => -0.0,
                        2 => -40.0,
                        _ => ((r.next() % 4001) as f32 - 2000.0) / 300.0,
                    })
                    .collect();
                let wb = hip
                    .buffer(&weights(GgmlType::Q8_0, rows, rank, &mut r))
                    .unwrap();
                // the two launches: the quantiser (which rewrites `x`) then the up matvec
                let x_old = f32_buffer_of(&hip, &x).unwrap();
                let q = hip.alloc(Hip::q8_1_bytes(rank, 1)).unwrap();
                let y_old = hip.alloc(rows * 4).unwrap();
                hip.silu_scale_q81(&x_old, rank, scale, &q).unwrap();
                hip.mmvq_pre(GgmlType::Q8_0, &wb, 0, &q, &y_old, rank, rows)
                    .unwrap();
                let x_new = f32_buffer_of(&hip, &x).unwrap();
                let y_new = hip.alloc(rows * 4).unwrap();
                hip.hc_up_silu_q80(&x_new, rank, scale, &wb, &y_new, rows)
                    .unwrap();
                hip.sync().unwrap();
                let (a, b) = (
                    hip.download_f32(&y_old, rows).unwrap(),
                    hip.download_f32(&y_new, rows).unwrap(),
                );
                let bad = a
                    .iter()
                    .zip(&b)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                assert_eq!(bad, 0, "{rows}x{rank} scale {scale}: {bad} rows differ");
                // `x` keeps its values
                let kept = hip.download_f32(&x_new, rank).unwrap();
                assert!(kept.iter().zip(&x).all(|(p, q)| p.to_bits() == q.to_bits()));
                checked += rows;
            }
        }
    }
    assert!(checked > 100_000, "the sweep ran ({checked} rows)");
    assert!(
        hip.hc_up_silu_q80(
            &hip.alloc(4096).unwrap(),
            1024,
            1.0,
            &hip.alloc(1 << 20).unwrap(),
            &hip.alloc(64).unwrap(),
            16
        )
        .is_err()
    );
}

/// Back-to-back: the silu quantiser then the up matvec, against the fused launch (8,192 x 256 Q8_0). Run by hand like
/// [`probe_small_k_rows_time`].
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_fused_hc_up_time() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(0x5eed_0149);
    let (rows, rank) = (8192usize, 256usize);
    let x: Vec<f32> = (0..rank).map(|i| (i % 13) as f32 - 6.0).collect();
    let xb = f32_buffer_of(&hip, &x).unwrap();
    let q = hip.alloc(Hip::q8_1_bytes(rank, 1)).unwrap();
    let ws: Vec<_> = (0..16)
        .map(|_| {
            hip.buffer(&weights(GgmlType::Q8_0, rows, rank, &mut r))
                .unwrap()
        })
        .collect();
    let y = hip.alloc(rows * 4).unwrap();
    for fused in [false, true, false, true] {
        let n = 4000;
        let t = std::time::Instant::now();
        for i in 0..n {
            if fused {
                hip.hc_up_silu_q80(&xb, rank, 0.25, &ws[i % 16], &y, rows)
                    .unwrap();
            } else {
                hip.silu_scale_q81(&xb, rank, 0.25, &q).unwrap();
                hip.mmvq_pre(GgmlType::Q8_0, &ws[i % 16], 0, &q, &y, rank, rows)
                    .unwrap();
            }
        }
        hip.sync().unwrap();
        let us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
        println!(
            "hc up {}: {us:.2} us",
            if fused { "fused" } else { "two launches" }
        );
    }
}

/// The native Q8_0 pair at 512 x 2,048 (1,024 blocks; the shared expert's gate and up), back-to-back; prints a fold of the
/// outputs. Run with and without `STRATA_MULTI_PAD=1`.
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_multi_pair_grid_time() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(0x5eed_014a);
    let (rows, cols) = (512usize, 2048usize);
    let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 - 6.0).collect();
    let xb = f32_buffer_of(&hip, &x).unwrap();
    let q = hip.alloc(Hip::q8_1_bytes(cols, 1)).unwrap();
    hip.quantize_q8_1_native(&xb, &q, cols).unwrap();
    let ws: Vec<_> = (0..16)
        .map(|_| {
            hip.buffer(&weights(GgmlType::Q8_0, rows, cols, &mut r))
                .unwrap()
        })
        .collect();
    let (y1, y2) = (hip.alloc(rows * 4).unwrap(), hip.alloc(rows * 4).unwrap());
    for _ in 0..3 {
        let n = 4000;
        let t = std::time::Instant::now();
        for i in 0..n {
            hip.mmvq_pair_pre(
                GgmlType::Q8_0,
                (&ws[i % 16], &ws[(i + 1) % 16]),
                &q,
                (&y1, &y2),
                cols,
                (rows, rows),
            )
            .unwrap();
        }
        hip.sync().unwrap();
        let us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
        let a = hip.download_f32(&y1, rows).unwrap();
        let b = hip.download_f32(&y2, rows).unwrap();
        let fold = a
            .iter()
            .chain(&b)
            .fold(0u64, |h, v| h.rotate_left(5) ^ u64::from(v.to_bits()));
        println!("pair 512x2048: {us:.2} us, fold {fold:016x}");
    }
}
