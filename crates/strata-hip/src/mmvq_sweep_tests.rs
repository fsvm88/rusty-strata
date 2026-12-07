//! Timing sweep (ignored by default): `mmvq_pre` back-to-back launches over Q8_0 shapes the Qwen4 decode uses; prints
//! microseconds per launch and effective GB/s, to separate fixed launch cost from memory traffic.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, f32_buffer_of};
use strata_gguf::GgmlType;

#[test]
#[ignore = "timing sweep, run with --ignored --nocapture"]
fn mmvq_pre_cost_by_shape() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    for &cols in &[512usize, 2048, 4096] {
        let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 - 6.0).collect();
        let xb = f32_buffer_of(&hip, &x).unwrap();
        let q = hip.alloc(Hip::q8_1_bytes(cols, 1)).unwrap();
        hip.quantize_q8_1_native(&xb, &q, cols).unwrap();
        for &rows in &[256usize, 496, 512, 528, 1024, 1536, 2048] {
            let mut w = vec![0x11u8; rows * cols / 32 * 34];
            for b in w.chunks_mut(34) {
                b[0] = 0;
                b[1] = 0x2c;
            }
            // 8 distinct copies so the weights miss the caches like a layer sweep does
            let ws: Vec<_> = (0..8).map(|_| hip.buffer(&w).unwrap()).collect();
            let y = hip.alloc(rows * 4).unwrap();
            let n = 3000;
            for round in 0..5 {
                let t = std::time::Instant::now();
                for i in 0..n {
                    hip.mmvq_pre(GgmlType::Q8_0, &ws[i % 8], 0, &q, &y, cols, rows)
                        .unwrap();
                }
                hip.sync().unwrap();
                let us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
                if round == 4 {
                    let mb = (rows * cols / 32 * 34) as f64 / 1e6;
                    println!(
                        "cols {cols:5} rows {rows:6}: {mb:7.2} MB  {us:7.1} us/launch  {:6.0} GB/s",
                        mb / us * 1e3
                    );
                }
            }
        }
    }
}
