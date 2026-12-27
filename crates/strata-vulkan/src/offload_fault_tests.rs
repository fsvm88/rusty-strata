//! S27-R010 on Vulkan: injected failures of the matvec offload. The cases are in [`strata_testkit::faults`], which says where
//! each [`Fault`] has to be raised, and the tests that are the same on HIP in [`strata_testkit::offload_tests`].
use std::sync::Arc;

use strata_engine::nemochonk::NemoChonk;
use strata_engine::offload::register;
use strata_engine::residency::ProfileUpload;
use strata_gguf::GgufSet;
use strata_testkit::faults::{self, ALL, Fault, Subject};
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::offload_tests::dense;
use strata_testkit::require;

use crate::{VkOffload, Vulkan, device_bytes, shader};

fn with_store(set: &GgufSet, budget: u64, reserve: u64) -> VkOffload {
    let mut off = VkOffload::load(set, &dense(set), 1 << 30).unwrap();
    off.add_expert_store(budget, reserve).unwrap();
    off
}

fn limit(mut off: VkOffload, experts: u64, auto: bool) -> VkOffload {
    off.limit_expert_store(experts, auto);
    off
}

fn profile(off: &mut VkOffload, uploads: &[ProfileUpload<'_>]) -> bool {
    off.with_expert_profile(uploads).is_ok()
}

/// Buffers only: command buffers go with the device's pool, which nothing counts.
fn held_bytes() -> u64 {
    device_bytes().0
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

strata_testkit::offload_fault_tests!(VkOffload);

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    require::check_hidden_card("offload_fault_tests::", &["vulkan"]);
}

// covers S27-R010
#[test]
fn a_failed_recording_leaves_the_logits() {
    survives(Fault::Record);
}

// covers S27-R010
#[test]
fn a_failed_store_call_leaves_nothing_behind() {
    on_the_tiny_file(|set| {
        // whether the queue was waited for cannot be seen from here
        faults::store_calls_survive(set, &|b| subject(set, b), &|| true);
    });
}

// covers S27-R019
#[test]
fn the_copies_of_newcomers_are_not_waited_for() {
    on_the_tiny_file(|set| {
        faults::admissions_are_not_waited_for(&|b| subject(set, b));
    });
}

// covers S27-R019, S27-R010
#[test]
fn many_newcomers_keep_the_bits() {
    on_the_tiny_file(|set| {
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
    on_the_tiny_file(|set| {
        // whether the queue was waited for cannot be seen from here
        faults::a_dropped_store_gives_all_back_and_comes_back_empty(
            &|b| subject(set, b),
            &held_bytes,
            &|| true,
        );
    });
}

// covers S27-R010: the store has its own logical device, so a dense failure says nothing about it
#[test]
fn a_dense_failure_leaves_the_experts_alone() {
    on_the_tiny_file(|set| {
        faults::a_dense_failure_beside_the_store(set, &|b| subject(set, b), false);
    });
}

// covers S27-R010: `Vulkan::record` and `Vulkan::free_recorder` report to `faults::recorder`
#[test]
fn a_failed_recording_frees_its_command_buffer() {
    on_the_tiny_file(|set| {
        let _one = faults::lock();
        let m = NemoChonk::load(set).unwrap();
        let before = faults::recorders();
        let off = Arc::new(with_store(set, ALL, 0));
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
    on_the_tiny_file(|set| {
        let _one = faults::lock();
        let dense = dense(set);
        let load = || VkOffload::load(set, &dense, 1 << 30).map(|off| off.matrices());
        // buffers only: command buffers go with the device's pool, which nothing counts
        let before = held_bytes();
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
            assert_eq!(held_bytes(), before, "{fault:?} after {skip}");
        }
        assert_eq!(load().unwrap(), n);
        assert_eq!(held_bytes(), before);
    });
}
