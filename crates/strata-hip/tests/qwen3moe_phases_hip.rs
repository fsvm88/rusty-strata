//! The per-token phases of the split `qwen3moe` HIP step (S23-R010): one device layer and the CPU tail give a timed device
//! phase, a timed CPU-layer phase and a timed head; the take clears them. Synthetic fixture; skips without a HIP device.

#![allow(missing_docs)]

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;

mod common;
use common::{Rng, hip_or_skip_named};
use fixture::{Cfg, Family};
use strata_gguf::{GgmlType, GgufSet};

use strata_hip::moe::{HipMoe, MoeFamily};

// covers S23-R010
#[test]
fn the_split_qwen3moe_step_reports_its_device_and_cpu_phases() {
    let name = "the_split_qwen3moe_step_reports_its_device_and_cpu_phases";
    let Some(hip) = hip_or_skip_named(name) else {
        return;
    };
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 71)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let mut m = HipMoe::load_split(hip, &set, 64, 1, MoeFamily::Qwen3).expect("split of one layer");
    assert!(m.device_layers() == 1 && m.device_layers() < m.total_layers());
    for tok in [5u32, 17, 3] {
        m.forward(tok).expect("hip forward");
    }
    let p = m.take_phase_secs();
    assert_eq!(p[0], 0.0, "the embedding is inside the device phase: {p:?}");
    assert!(p[1] > 0.0 && p[2] > 0.0 && p[3] > 0.0, "{p:?}");
    assert_eq!(m.take_phase_secs(), [0.0; 4], "the take clears the phases");
}
