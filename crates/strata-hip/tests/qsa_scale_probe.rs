//! Timing probe (ignored, not a check): the device QSA selection (`qsa_select`, `qsa_select_rows`) at long contexts,
//! ratio 4 and width 2,051 as in Qwen4-35B-A3B. `cargo test -p strata-hip --features hip --test qsa_scale_probe --
//! --ignored --nocapture`.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use std::time::Instant;
use strata_hip::{f32_buffer, f32_buffer_of};

#[test]
#[ignore = "timing probe"]
fn qsa_selection_time_by_context() {
    let Some(hip) = hip_or_skip() else { return };
    let (ratio, width) = (4usize, 2051usize);
    for n_cells in [8_192usize, 32_768, 65_536, 131_072, 262_144] {
        let n_blocks = n_cells / ratio;
        let scores: Vec<f32> = (0..n_blocks)
            .map(|i| ((i as u64).wrapping_mul(2_654_435_761) % 1_000_003) as f32 / 1e6)
            .collect();
        let s = f32_buffer_of(&hip, &scores).expect("scores");
        let cells = f32_buffer(&hip, width).expect("cells");
        hip.qsa_select(&s, &cells, n_cells, ratio, width)
            .expect("warm");
        hip.sync().expect("sync");
        let reps: usize = std::env::var("QSA_PROBE_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20);
        let t = Instant::now();
        for _ in 0..reps {
            hip.qsa_select(&s, &cells, n_cells, ratio, width)
                .expect("select");
        }
        hip.sync().expect("sync");
        let one = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        // a 256-row prefill chunk at this context
        let rows = 256usize;
        let stride = (n_cells + rows) / ratio;
        let mut all = Vec::with_capacity(rows * stride);
        for _ in 0..rows {
            all.extend((0..stride).map(|i| ((i as u64).wrapping_mul(40_503) % 65_537) as f32));
        }
        let s2 = f32_buffer_of(&hip, &all).expect("scores rows");
        let c2 = f32_buffer(&hip, rows * width).expect("cells rows");
        hip.qsa_select_rows(&s2, &c2, (n_cells, ratio, width, rows), stride)
            .expect("warm rows");
        hip.sync().expect("sync");
        let t = Instant::now();
        hip.qsa_select_rows(&s2, &c2, (n_cells, ratio, width, rows), stride)
            .expect("rows");
        hip.sync().expect("sync");
        let rows_us = t.elapsed().as_secs_f64() * 1e6;
        println!(
            "n_cells {n_cells:>7} blocks {n_blocks:>6}: select {one:>9.1} us/call, rows(256) {rows_us:>10.1} us"
        );
    }
}
