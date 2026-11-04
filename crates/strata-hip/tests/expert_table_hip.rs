//! The HIP expert-table indirection (ADR 0021, stage 1): the per-(layer, matrix) device pointer table that the routed
//! kernels read in place of `base + eid * per_expert`. These tests use synthetic fixtures and skip without a HIP device.
//! The timing test measures the default (no table) decode path; it is hand-run and ignored.

#![allow(missing_docs)]

/// xorshift64*: the GPU fixture suite's generator (the fixture reads it as `super::Rng`).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;

use std::time::Instant;

use fixture::{Cfg, Family};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::qwen3moe::HipQwen3Moe;

fn hip_or_skip(test: &str) -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return false;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return false;
    }
    true
}

/// The default decode path (no expert table, no offload) of a synthetic qwen3moe with Q4_K experts, timed: the median of
/// five runs of a 100-token decode after a 4-token prompt, in ms per token. A measurement (ignored by default); run the
/// same binary built before and after a change, alternately, to compare (ADR 0021 stage 1, Q7).
#[test]
#[ignore = "timing; hand-run with --release --nocapture"]
fn the_default_decode_ms_per_token_on_the_synthetic_file() {
    let name = "the_default_decode_ms_per_token_on_the_synthetic_file";
    if !hip_or_skip(name) {
        return;
    }
    let cfg = Cfg {
        weight: GgmlType::Q4K,
        n_layer: 8,
        e: 512,
        nff: 512,
        ne: 64,
        k: 8,
        ..Cfg::base(Family::Qwen3Moe, 91)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    // six runs of 100 tokens after the 4-token prompt
    let mut m = HipQwen3Moe::load(Hip::open().expect("HIP opens"), &set, 1024).expect("load");
    let prompt = [3u32, 17, 29, 41];
    m.prefill(&prompt).expect("prefill");
    let mut tok = 5u32;
    let mut runs = Vec::new();
    for run in 0..6 {
        let t = Instant::now();
        for _ in 0..100 {
            let logits = m.forward(tok).expect("decode");
            tok = logits
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |b, (i, &x)| if x > b.1 { (i, x) } else { b },
                )
                .0 as u32;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / 100.0;
        // the first run is a warm-up (the kernels load and the device clocks ramp)
        if run > 0 {
            runs.push(ms);
        }
    }
    runs.sort_by(|a, b| a.total_cmp(b));
    let median = runs[runs.len() / 2];
    println!("ms_per_token median={median:.4} runs={runs:.4?}");
}
