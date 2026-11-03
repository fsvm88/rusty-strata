//! The per-token phase split of the recurrent device engines (S23-R010): with some device layers and some CPU layers every
//! host phase is timed, the device phase is zero with no device layers, and the take clears the accumulator. Timing has
//! no numeric effect, so only the shape of the split is checked. Synthetic fixtures; skips without an adapter.

mod common;

use common::gpu_or_skip;
use common::qwen4::{Cfg4, Kinds4, set_of as set_of4};
use common::qwen35::{Cfg35, set_of as set_of35};
use strata_gguf::GgmlType;
use strata_gpu::{EngineOptions, Hybrid4Engine, Hybrid35Engine, Split};

/// The first token of every stream and the number of tokens the engines are sized for.
const START: u32 = 3;
const TOKENS: usize = 12;

fn opts(kv: usize) -> EngineOptions {
    EngineOptions {
        budget: u64::MAX,
        kv_capacity: kv,
    }
}

// covers S23-R010
#[test]
fn the_qwen4exp_phases_split_the_device_and_the_cpu_layers() {
    let Some(gpu) = gpu_or_skip("the_qwen4exp_phases_split_the_device_and_the_cpu_layers") else {
        return;
    };
    let cfg = Cfg4::base(7, Kinds4::a(), GgmlType::Bf16);
    let set = set_of4(&cfg);
    let mut eng =
        Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(1)).expect("one device layer");
    assert!(
        eng.split_k() == 1 && eng.split_k() < cfg.n_layer,
        "the split keeps a CPU tail"
    );
    for t in [START, 5, 7] {
        eng.step_logits(t).expect("step");
    }
    let p = eng.take_phase_secs();
    assert!(p.iter().all(|s| *s > 0.0), "every phase is timed: {p:?}");
    assert_eq!(
        eng.take_phase_secs(),
        [0.0; 4],
        "the take clears the phases"
    );

    let mut cpu_only =
        Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(0)).expect("no device layers");
    cpu_only.step_logits(START).expect("step");
    let p = cpu_only.take_phase_secs();
    assert_eq!(p[1], 0.0, "no device layers, no device time: {p:?}");
    assert!(p[2] > 0.0 && p[3] > 0.0, "{p:?}");
}

// covers S23-R010
#[test]
fn the_qwen35moe_phases_split_the_device_and_the_cpu_layers() {
    let Some(gpu) = gpu_or_skip("the_qwen35moe_phases_split_the_device_and_the_cpu_layers") else {
        return;
    };
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let set = set_of35(&cfg);
    let mut eng =
        Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(1)).expect("one device layer");
    for t in [START, 5, 7] {
        eng.step_logits(t).expect("step");
    }
    let p = eng.take_phase_secs();
    assert!(p.iter().all(|s| *s > 0.0), "every phase is timed: {p:?}");
    assert_eq!(
        eng.take_phase_secs(),
        [0.0; 4],
        "the take clears the phases"
    );

    let mut cpu_only =
        Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(0)).expect("no device layers");
    cpu_only.step_logits(START).expect("step");
    let p = cpu_only.take_phase_secs();
    assert_eq!(p[1], 0.0, "no device layers, no device time: {p:?}");
    assert!(p[2] > 0.0 && p[3] > 0.0, "{p:?}");
}
