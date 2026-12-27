//! S27-R010 on HIP: injected failures of the matvec offload. The cases are in [`strata_testkit::faults`], which says where
//! each [`Fault`] has to be raised, and the tests that are the same on Vulkan in [`strata_testkit::offload_tests`].
use std::sync::Arc;

use strata_engine::nemochonk::NemoChonk;
use strata_engine::offload::register;
use strata_engine::residency::ProfileUpload;
use strata_gguf::GgufSet;
use strata_testkit::faults::{self, ALL, Fault, Subject};
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::offload_tests::dense;
use strata_testkit::require;
use strata_testkit::{tiny_nemochonk_mxfp4, tiny_nemochonk_q8};

use crate::offload::HipOffload;
use crate::{Hip, live_device_bytes as held_bytes, record_device_events, take_device_events};

fn with_store(set: &GgufSet, budget: u64, reserve: u64) -> HipOffload {
    HipOffload::load_tensors(Hip::open().unwrap(), set, &dense(set), 1 << 30)
        .unwrap()
        .with_expert_store(budget, reserve)
        .unwrap()
}

fn limit(off: HipOffload, experts: u64, auto: bool) -> HipOffload {
    off.with_expert_limit(experts, auto)
}

fn profile(off: &mut HipOffload, uploads: &[ProfileUpload<'_>]) -> bool {
    off.load_expert_profile(uploads).is_ok()
}

fn no_device() -> bool {
    let none = !Hip::is_available();
    if none {
        require::missing("hip", "no HIP device");
    }
    none
}

strata_testkit::offload_fault_tests!(HipOffload);

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    require::check_hidden_card("offload_fault_tests::", &["hip"]);
}

// covers S27-R010
#[test]
fn a_failed_store_call_leaves_nothing_behind() {
    if no_device() {
        return;
    }
    // the F32 experts of the other fixture take the other kernel path
    for bytes in [tiny_nemochonk_mxfp4(5), tiny_nemochonk_q8(7)] {
        with_bytes(&bytes, |set| {
            record_device_events(true);
            // the last thing a failed call does on the device is wait for it
            let settled = || take_device_events().last() == Some(&"sync");
            faults::store_calls_survive(set, &|b| subject(set, b), &settled);
            record_device_events(false);
        });
    }
}

// covers S27-R018, S27-R010
#[test]
fn many_newcomers_keep_the_bits() {
    on_the_tiny_file(|set| {
        record_device_events(true);
        let settled = || take_device_events().last() == Some(&"sync");
        let fail = [0, 1, 3, 39].map(|skip| (Fault::ExpertUpload, skip));
        faults::many_admissions_keep_the_bits(&|b| subject(set, b), &fail, &settled);
        record_device_events(false);
    });
}

// covers S27-R025
#[test]
fn a_dropped_store_gives_all_back_and_comes_back_empty() {
    on_the_tiny_file(|set| {
        record_device_events(true);
        let settled = || {
            let events = take_device_events();
            let freed = events.iter().position(|e| *e == "free");
            freed.is_some_and(|at| events[..at].contains(&"sync"))
        };
        faults::a_dropped_store_gives_all_back_and_comes_back_empty(
            &|b| subject(set, b),
            &held_bytes,
            &settled,
        );
        record_device_events(false);
    });
}

// covers S27-R010: the dense products wait on the stream the experts' uploads are queued on
#[test]
fn a_dense_failure_leaves_no_expert_resident() {
    on_the_tiny_file(|set| {
        faults::a_dense_failure_beside_the_store(set, &|b| subject(set, b), true);
    });
}

// covers S27-R011: `auto` tries the next backend after a load that failed halfway, so that load must leave nothing on the card
#[test]
fn a_failed_load_gives_its_memory_back() {
    on_the_tiny_file(|set| {
        let _one = faults::lock();
        let dense = dense(set);
        let load = |hip| HipOffload::load_tensors(hip, set, &dense, 1 << 30).map(|off| off.bytes());
        let before = held_bytes();
        for skip in [0, 1, dense.len() - 1, dense.len()] {
            faults::arm(Fault::LoadAlloc, skip, 1);
            let failed = load(Hip::open().unwrap());
            assert_eq!(faults::disarm(), 1, "after {skip} matrices");
            assert!(failed.is_err(), "after {skip} matrices");
            assert_eq!(held_bytes(), before, "after {skip} matrices");
        }
        assert!(load(Hip::open().unwrap()).unwrap() > 0);
        assert_eq!(held_bytes(), before);
    });
}
