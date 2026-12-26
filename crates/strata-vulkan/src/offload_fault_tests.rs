//! S27-R010 on Vulkan: injected failures of the matvec offload. The cases are in [`strata_testkit::faults`], which says where
//! each [`Fault`] has to be raised.
use std::sync::Arc;

use strata_engine::nemochonk::{self, NemoChonk};
use strata_engine::offload::register;
use strata_gguf::GgufSet;
use strata_testkit::faults::{self, ALL, Fault, Subject};
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::require;
use strata_testkit::tiny_nemochonk_mxfp4;

use crate::{VkOffload, Vulkan, device_bytes, shader};

fn offload(set: &GgufSet, budget: u64) -> Arc<VkOffload> {
    offload_beside(set, budget, 0)
}

/// [`offload`] whose store leaves `reserve` bytes of the card free.
fn offload_beside(set: &GgufSet, budget: u64, reserve: u64) -> Arc<VkOffload> {
    let dense: Vec<_> = nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let mut off = VkOffload::load(set, &dense, 1 << 30).unwrap();
    off.add_expert_store(budget, reserve).unwrap();
    Arc::new(off)
}

fn subject(set: &GgufSet, budget: u64) -> Subject {
    subject_of(offload(set, budget))
}

fn subject_of(off: Arc<VkOffload>) -> Subject {
    Subject {
        off: off.clone(),
        per_expert: Box::new(move || off.expert_store_size().map(|s| s.per_expert)),
    }
}

/// A budget for five experts: some are replaced while the model runs.
fn five(set: &GgufSet) -> u64 {
    let _one = faults::lock();
    let m = NemoChonk::load(set).unwrap();
    let off = offload(set, ALL);
    let reg = register(off.clone());
    m.forward(&mut m.new_state(), 5).unwrap();
    drop(reg);
    let all = off.expert_store_size().unwrap();
    all.scratch + 5 * all.per_expert
}

fn no_device() -> bool {
    // the store needs double precision (S27-R019)
    let able = Vulkan::new().is_ok_and(|vk| vk.float64()) && shader("expert_mxfp4").is_some();
    if !able {
        require::missing(
            "vulkan",
            "no Vulkan device with double precision or no shaders",
        );
    }
    !able
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    require::check_hidden_card("offload_fault_tests::", &["vulkan"]);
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
        let mut off = VkOffload::load(set, &dense, 1 << 30).unwrap();
        off.add_expert_store(1 << 24, 0).unwrap();
        let before = device_bytes().0;
        faults::arm(Fault::ExpertUpload, 0, 1);
        let result = off.with_expert_profile(&uploads);
        faults::disarm();
        assert!(result.is_err(), "the injected upload must fail");
        assert_eq!(off.expert_store_size(), None);
        assert_eq!(off.experts_held_count(), 0);
        let after = device_bytes().0;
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
fn a_failed_recording_leaves_the_logits() {
    survives(Fault::Record);
}

// covers S27-R010
#[test]
fn a_failed_store_call_leaves_nothing_behind() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        // whether the queue was waited for cannot be seen from here
        faults::store_calls_survive(set, &|b| subject(set, b), &|| true);
    });
}

// covers S27-R019
#[test]
fn the_copies_of_newcomers_are_not_waited_for() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::admissions_are_not_waited_for(&|b| subject(set, b));
    });
}

// covers S27-R019, S27-R010
#[test]
fn many_newcomers_keep_the_bits() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        // 40 newcomers are ten submissions; eight are waited for between them and the last two after the launch
        let upload = [0, 1, 3, 9].map(|skip| (Fault::ExpertUpload, skip));
        let copy = [0, 1, 7, 8, 9].map(|skip| (Fault::ExpertCopy, skip));
        let fail = [&upload[..], &copy[..]].concat();
        faults::many_admissions_keep_the_bits(&|b| subject(set, b), &fail, &|| true);
    });
}

// covers S27-R025
#[test]
fn a_dropped_store_gives_all_back_and_comes_back_empty() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        // whether the queue was waited for cannot be seen from here
        faults::a_dropped_store_gives_all_back_and_comes_back_empty(
            &|b| subject(set, b),
            &|| device_bytes().0,
            &|| true,
        );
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
        let full = subject_of(offload_beside(set, ALL, u64::MAX));
        faults::a_store_without_room_can_come_back(set, &full, &subject(set, 1));
    });
}

/// A store of at most `experts`, whose size was asked for or not.
fn limited(set: &GgufSet, budget: u64, experts: u64, auto: bool) -> Subject {
    let dense: Vec<_> = nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let mut off = VkOffload::load(set, &dense, 1 << 30).unwrap();
    off.add_expert_store(budget, 0).unwrap();
    off.limit_expert_store(experts, auto);
    subject_of(Arc::new(off))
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
        faults::a_store_whose_caller_panicked_can_be_dropped(&|b| subject(set, b), &|| {
            device_bytes().0
        });
    });
}

// covers S27-R025, S27-R019
#[test]
fn an_allocation_without_memory_is_tried_again_only_by_an_automatic_store() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let (auto, asked) = (limited(set, ALL, 24, true), limited(set, ALL, 24, false));
        faults::an_allocation_without_memory(set, &auto, &asked, &|| device_bytes().0);
    });
}

// covers S27-R019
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

// covers S27-R019, S01-R028
#[test]
fn a_corrupt_weight_scale_adds_nothing_on_the_card_and_on_the_cpu() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_corrupt_scale_adds_nothing(&|b| subject(set, b));
    });
}

// covers S27-R019
#[test]
fn tiny_activations_keep_the_bits() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::tiny_activations_keep_the_bits(&|b| subject(set, b));
    });
}

// covers S27-R010: the store has its own logical device, so a dense failure says nothing about it
#[test]
fn a_dense_failure_leaves_the_experts_alone() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        faults::a_dense_failure_beside_the_store(set, &|b| subject(set, b), false);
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
            device_bytes().0
        });
    });
}

// covers S27-R010: `Vulkan::record` and `Vulkan::free_recorder` report to `faults::recorder`
#[test]
fn a_failed_recording_frees_its_command_buffer() {
    if no_device() {
        return;
    }
    with_bytes(&tiny_nemochonk_mxfp4(5), |set| {
        let _one = faults::lock();
        let m = NemoChonk::load(set).unwrap();
        let before = faults::recorders();
        let off = offload(set, ALL);
        assert!(faults::recorders() > before, "command buffers not counted");
        let reg = register(off);
        let tokens: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % 90).collect();
        let run = || {
            let mut st = m.new_state();
            m.forward_batch(&mut st, &tokens).unwrap();
            m.forward(&mut st, 9).unwrap();
        };
        // the ones that are kept
        (0..3).for_each(|_| run());
        let kept = faults::recorders();
        run();
        assert_eq!(faults::recorders(), kept, "still growing without a failure");
        let mut failed = 0;
        for skip in 0..12 {
            faults::arm(Fault::Record, skip, 1);
            run();
            failed += faults::disarm();
        }
        assert!(failed >= 8, "{failed} recordings failed");
        run();
        drop(reg);
        let now = faults::recorders();
        assert!(
            now <= kept + 1,
            "{kept} command buffers, then {now} after {failed} failures"
        );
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
        let load = || VkOffload::load(set, &dense, 1 << 30).map(|off| off.matrices());
        // buffers only: command buffers go with the device's pool, which nothing counts
        let held = || device_bytes().0;
        let before = held();
        let n = dense.len();
        // the matrices, the buffers after them, then the command buffer of each matrix
        for (fault, skip) in [0, 1, n - 1, n]
            .map(|s| (Fault::LoadAlloc, s))
            .into_iter()
            .chain([0, 1, n - 1].map(|s| (Fault::Record, s)))
        {
            faults::arm(fault, skip, 1);
            let failed = load();
            assert_eq!(faults::disarm(), 1, "{fault:?} after {skip}");
            assert!(failed.is_err(), "{fault:?} after {skip}");
            assert_eq!(held(), before, "{fault:?} after {skip}");
        }
        assert_eq!(load().unwrap(), n);
        assert_eq!(held(), before);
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
