//! S27-R010 on HIP: injected failures of the matvec offload. The cases are in [`strata_testkit::faults`], which says where
//! each [`Fault`] has to be raised.
use std::sync::Arc;

use strata_engine::nemochonk;
use strata_gguf::GgufSet;
use strata_testkit::faults::{self, ALL, Fault, Subject};
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::require;
use strata_testkit::{tiny_nemochonk_mxfp4, tiny_nemochonk_q8};

use crate::offload::HipOffload;
use crate::{Hip, live_device_bytes, record_device_events, take_device_events};

fn subject(set: &GgufSet, budget: u64) -> Subject {
    subject_beside(set, budget, 0)
}

/// [`subject`] whose store leaves `reserve` bytes of the card free.
fn subject_beside(set: &GgufSet, budget: u64, reserve: u64) -> Subject {
    let dense: Vec<_> = nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let off = HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
        .unwrap()
        .with_expert_store(budget, reserve)
        .unwrap();
    let off = Arc::new(off);
    Subject {
        off: off.clone(),
        per_expert: Box::new(move || off.expert_store_size().map(|s| s.per_expert)),
    }
}

/// A budget for five experts: some are replaced while the model runs.
fn five(set: &GgufSet) -> u64 {
    let _one = faults::lock();
    let m = nemochonk::NemoChonk::load(set).unwrap();
    let dense = [("blk.2.ffn_latent_down.weight".to_owned(), 32, 64)];
    let off = Arc::new(
        HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
            .unwrap()
            .with_expert_store(ALL, 0)
            .unwrap(),
    );
    let reg = strata_engine::offload::register(off.clone());
    m.forward(&mut m.new_state(), 5).unwrap();
    drop(reg);
    let all = off.expert_store_size().unwrap();
    all.scratch + 5 * all.per_expert
}

fn no_device() -> bool {
    let none = !Hip::is_available();
    if none {
        require::missing("hip", "no HIP device");
    }
    none
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    require::check_hidden_card("offload_fault_tests::", &["hip"]);
}

fn survives(kind: Fault) {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let budgets = [ALL, five(set)];
        faults::model_survives(set, &|b| subject(set, b), &budgets, kind);
    });
}

// covers S27-R010
#[test]
fn a_failed_allocation_of_the_store_leaves_the_logits() {
    survives(Fault::ExpertAlloc);
}

// covers S27-R010
#[test]
fn a_failed_expert_upload_leaves_the_logits() {
    survives(Fault::ExpertUpload);
}

// covers S27-R027, S27-R010
#[test]
fn a_failed_profile_upload_frees_the_whole_store() {
    if no_device() {
        return;
    }
    let _guard = faults::lock();
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let mut counts = vec![0; 6 * 8];
        counts[2 * 8 + 4] = 40;
        counts[4 * 8 + 3] = 30;
        let uploads = strata_testkit::tiny_nemochonk_uploads(set, counts);
        let dense: Vec<_> = nemochonk::dense_tensors(set)
            .into_iter()
            .map(|d| (d.name, d.rows, d.cols))
            .collect();
        let mut off = HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
            .unwrap()
            .with_expert_store(1 << 24, 0)
            .unwrap();
        let before = live_device_bytes();
        faults::arm(Fault::ExpertUpload, 0, 1);
        let result = off.load_expert_profile(&uploads);
        faults::disarm();
        assert!(result.is_err(), "the injected upload must fail");
        let after = live_device_bytes();
        assert!(
            after <= before,
            "profile allocations leaked: {before} bytes before, {after} after"
        );
        faults::a_store_serves_after_a_failed_warm_start(set, Arc::new(off));
    });
}

// covers S27-R010
#[test]
fn a_failed_expert_launch_leaves_the_logits() {
    survives(Fault::ExpertLaunch);
}

// covers S27-R010
#[test]
fn a_failed_expert_read_back_leaves_the_logits() {
    survives(Fault::ExpertReadback);
}

// covers S27-R010
#[test]
fn a_failed_dense_launch_leaves_the_logits() {
    survives(Fault::Launch);
}

// covers S27-R010
#[test]
fn a_failed_dense_read_back_leaves_the_logits() {
    survives(Fault::Readback);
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
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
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
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        record_device_events(true);
        let settled = || {
            let events = take_device_events();
            let freed = events.iter().position(|e| *e == "free");
            freed.is_some_and(|at| events[..at].contains(&"sync"))
        };
        faults::a_dropped_store_gives_all_back_and_comes_back_empty(
            &|b| subject(set, b),
            &live_device_bytes,
            &settled,
        );
        record_device_events(false);
    });
}

// covers S27-R025
#[test]
fn a_dropped_store_leaves_the_logits() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let budgets = [ALL, five(set)];
        faults::a_dropped_store_leaves_the_logits(set, &|b| subject(set, b), &budgets);
    });
}

// covers S27-R025
#[test]
fn a_store_without_room_can_come_back() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let (full, tiny) = (subject_beside(set, ALL, u64::MAX), subject(set, 1));
        faults::a_store_without_room_can_come_back(set, &full, &tiny);
    });
}

/// A store of at most `experts`, whose size was asked for or not.
fn limited(set: &GgufSet, budget: u64, experts: u64, auto: bool) -> Subject {
    let dense: Vec<_> = nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let off = HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
        .unwrap()
        .with_expert_store(budget, 0)
        .unwrap()
        .with_expert_limit(experts, auto);
    let off = Arc::new(off);
    Subject {
        off: off.clone(),
        per_expert: Box::new(move || off.expert_store_size().map(|s| s.per_expert)),
    }
}

// covers S27-R025: inside a request
#[test]
fn a_store_dropped_between_two_blocks_leaves_the_logits() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_store_dropped_between_two_blocks_leaves_the_logits(set, &|b| subject(set, b));
    });
}

// covers S27-R025
#[test]
fn a_store_whose_caller_panicked_can_be_dropped() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_store_whose_caller_panicked_can_be_dropped(
            &|b| subject(set, b),
            &live_device_bytes,
        );
    });
}

// covers S27-R025, S27-R018
#[test]
fn an_allocation_without_memory_is_tried_again_only_by_an_automatic_store() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let (auto, asked) = (limited(set, ALL, 24, true), limited(set, ALL, 24, false));
        faults::an_allocation_without_memory(set, &auto, &asked, &live_device_bytes);
    });
}

// covers S27-R018
#[test]
fn a_store_is_no_larger_than_the_file() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        for (most, auto) in [(24, true), (24, false), (7, false)] {
            let s = limited(set, 256 << 20, most, auto);
            faults::a_store_is_no_larger_than_the_file(set, &s, most, auto);
        }
    });
}

// covers S27-R018, S01-R028
#[test]
fn a_corrupt_weight_scale_adds_nothing_on_the_card_and_on_the_cpu() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_corrupt_scale_adds_nothing(&|b| subject(set, b));
    });
}

// covers S27-R018
#[test]
fn tiny_activations_keep_the_bits() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::tiny_activations_keep_the_bits(&|b| subject(set, b));
    });
}

// covers S27-R010: the dense products wait on the stream the experts' uploads are queued on
#[test]
fn a_dense_failure_leaves_no_expert_resident() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_dense_failure_beside_the_store(set, &|b| subject(set, b), true);
    });
}

// covers S27-R010
#[test]
fn a_failed_allocation_turns_the_store_off_and_gives_the_memory_back() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_failed_allocation_turns_the_store_off(set, &|b| subject(set, b), &|| {
            live_device_bytes()
        });
    });
}

// covers S27-R011: `auto` tries the next backend after a load that failed halfway, so that load must leave nothing on the card
#[test]
fn a_failed_load_gives_its_memory_back() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let _one = faults::lock();
        let dense: Vec<_> = nemochonk::dense_tensors(set)
            .into_iter()
            .map(|d| (d.name, d.rows, d.cols))
            .collect();
        let load = |hip| HipOffload::load_tensors(hip, set, &dense, 1 << 30).map(|off| off.bytes());
        let before = live_device_bytes();
        for skip in [0, 1, dense.len() - 1, dense.len()] {
            faults::arm(Fault::LoadAlloc, skip, 1);
            let failed = load(Hip::open().unwrap());
            assert_eq!(faults::disarm(), 1, "after {skip} matrices");
            assert!(failed.is_err(), "after {skip} matrices");
            assert_eq!(live_device_bytes(), before, "after {skip} matrices");
        }
        assert!(load(Hip::open().unwrap()).unwrap() > 0);
        assert_eq!(live_device_bytes(), before);
    });
}

// covers S27-R010
#[test]
fn a_store_that_cannot_settle_is_given_up() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_store_that_cannot_settle_is_given_up(set, &|b| subject(set, b));
    });
}
