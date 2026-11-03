//! The per-token phases of the split `qwen3moe` HIP step (S23-R010): one device layer and the CPU tail give a timed device
//! phase, a timed CPU-layer phase and a timed head; the take clears them. Synthetic fixture; skips without a HIP device.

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

use fixture::{Cfg, Family};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::qwen3moe::HipQwen3Moe;

fn hip_or_skip(test: &str) -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return None;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return None;
    }
    Some(Hip::open().expect("HIP opens"))
}

// covers S23-R010
#[test]
fn the_split_qwen3moe_step_reports_its_device_and_cpu_phases() {
    let name = "the_split_qwen3moe_step_reports_its_device_and_cpu_phases";
    let Some(hip) = hip_or_skip(name) else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 71)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let mut m = HipQwen3Moe::load_split(hip, &set, 64, 1).expect("split of one layer");
    assert!(m.device_layers() == 1 && m.device_layers() < m.total_layers());
    for tok in [5u32, 17, 3] {
        m.forward(tok).expect("hip forward");
    }
    let p = m.take_phase_secs();
    assert_eq!(p[0], 0.0, "the embedding is inside the device phase: {p:?}");
    assert!(p[1] > 0.0 && p[2] > 0.0 && p[3] > 0.0, "{p:?}");
    assert_eq!(m.take_phase_secs(), [0.0; 4], "the take clears the phases");
}
