//! The HIP `gemma4` engine against the CPU engine on the synthetic fixture (spec S17-R013, ADR 0035): the tests of `common/whole_model.rs`.

#![allow(missing_docs)]

use strata_testkit as common;

#[path = "common/mod.rs"]
mod hip_common;
#[macro_use]
#[path = "common/whole_model.rs"]
#[allow(unused_macros)]
mod whole_model;
use hip_common::{fast_hip, skip, with_set, worst};

use common::N_VOCAB;
use strata_engine::gemma4::Gemma4;
use strata_hip::gemma4::HipGemma4;

// covers S24-R021
whole_model_tests!(
    Gemma4,
    HipGemma4,
    gemma4,
    "gemma4",
    common::tiny_gemma4_q8,
    common::tiny_gemma4_with,
    37
);

// covers S24-R027, S24-R028
layer_split_tests!(
    Gemma4,
    HipGemma4,
    gemma4,
    "gemma4",
    common::tiny_gemma4_q8,
    37
);

// covers S19-R104
#[test]
fn a_split_slot_with_a_wrong_kind_host_layer_is_refused_before_any_write() {
    // a host (CPU-tail) layer keeps the slot's state as passed: a wrong kind used to install `Ok` and then hit the
    // engine's `unreachable!` on the next forward
    if skip() {
        return;
    }
    let bytes = common::tiny_gemma4_q8(38);
    with_set("gemma4", &bytes, |set| {
        let mut a = HipGemma4::load_split(fast_hip(), set, 64, 1).unwrap();
        let toks: Vec<u32> = (0..8).map(|i| (i * 3 + 1) % N_VOCAB as u32).collect();
        a.prefill(&toks).unwrap();
        let good = a.slot_state().unwrap();
        let before = common::state_digest(&good);
        let mut bad = good.clone();
        // layer 1 is the first host layer; give it a linear-attention state instead of its cache
        bad.layers[1] =
            strata_engine::model::LayerState::Linear(strata_engine::deltanet::LinearState {
                conv: Vec::new(),
                s: Vec::new(),
            });
        assert!(
            matches!(
                a.install_slot_state(bad),
                Err(strata_hip::HipError::Invalid(_))
            ),
            "a wrong-kind host layer must be refused"
        );
        assert_eq!(
            common::state_digest(&a.slot_state().unwrap()),
            before,
            "the refused slot must write nothing"
        );
        a.forward(toks[0]).expect("the engine still runs");
    });
}
