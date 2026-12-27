//! The tests both matvec offloads of `nemochonk` pass (HIP and Vulkan, spec S27), as macros: the two offloads have the same inherent
//! methods and no common trait for them. A test file defines the few functions that differ and calls the macro; each macro says which.
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{NemoChonk, dense_tensors};
use strata_gguf::GgufSet;

/// Enough positions to pass the indexer's `top_k` (4) and use the GDP state.
pub const TOKENS: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 7, 11, 13];

/// The dense matrices `(tensor, rows, cols)` an offload of the file takes.
#[must_use]
pub fn dense(set: &GgufSet) -> Vec<(String, usize, usize)> {
    dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect()
}

/// The bits of the logits after each of [`TOKENS`], fed one by one.
#[must_use]
pub fn run(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    TOKENS
        .iter()
        .map(|&t| {
            let l = m.forward(&mut st, t).unwrap();
            l.iter().map(|v| v.to_bits()).collect()
        })
        .collect()
}

/// The bits of the logits after each of [`TOKENS`], fed as one chunk.
#[must_use]
pub fn run_chunk(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    let all = m.forward_batch_all(&mut st, &TOKENS).unwrap();
    all.chunks(all.len() / TOKENS.len())
        .map(|r| r.iter().map(|v| v.to_bits()).collect())
        .collect()
}

/// Counts of routed experts of the tiny file (six blocks of eight): four experts, the busiest first in block 2.
#[must_use]
pub fn profile_counts() -> Vec<u64> {
    let mut counts = vec![0; 6 * 8];
    counts[2 * 8 + 4] = 40;
    counts[4 * 8 + 3] = 30;
    counts[3 * 8 + 2] = 20;
    counts[2 * 8 + 1] = 10;
    counts
}

/// `check_dense_offload!(set, off, fused)`: the offload `off` of the dense matrices gives the CPU engine's bits, for single tokens and
/// for a prompt in chunks, and really ran. `fused`: an FFN is one submission (S27-R017).
#[macro_export]
macro_rules! check_dense_offload {
    ($set:expr, $off:expr, $fused:expr) => {{
        use $crate::offload_tests::{dense, run, run_chunk};
        let m = strata_engine::nemochonk::NemoChonk::load($set).unwrap();
        let want = run(&m);
        let off = std::sync::Arc::new($off);
        assert_eq!(off.matrices(), dense($set).len());
        let reg = strata_engine::offload::register(off.clone());
        let got = run(&m);
        // a prompt in chunks: several activations per submission (S27-R016)
        assert_eq!(off.batches_run(), 0);
        let chunked = run_chunk(&m);
        assert!(off.batches_run() > 0, "no batched submission");
        drop(reg);
        assert!(off.calls() > 100, "{} device products", off.calls());
        assert_eq!(off.failed_calls(), 0);
        assert!(off.groups_run() > 0, "no grouped submission");
        assert_eq!(off.ffns_run() > 0, $fused, "{} fused FFNs", off.ffns_run());
        for (p, w) in want.iter().enumerate() {
            assert!(*w == got[p], "position {p} differs");
            assert!(*w == chunked[p], "chunked position {p} differs");
        }
    }};
}

/// `expert_store_tests!(Offload)`: routed experts held on the device give the CPU engine's bits at every store size, and a warm
/// profile fills the store once. The caller defines:
/// - `no_store_here() -> bool`, `no_free_memory_here() -> bool`: skip (and report) without a device that has a store, or that
///   says how much memory is free;
/// - `load(&GgufSet, &[(String, usize, usize)]) -> Offload`, `with_store(Offload, budget, reserve) -> Offload`;
/// - `profile(&mut Offload, &[ProfileUpload]) -> Result<(), String>`;
/// - `fixtures() -> [Vec<u8>; 2]`: files whose experts the store takes;
/// - `check_full(&Offload, took)`: what else holds for a store with all experts, for which the device allocated `took` bytes;
/// - `held_bytes() -> u64`: the device memory of this process.
#[macro_export]
macro_rules! expert_store_tests {
    ($off:ty) => {
        use $crate::offload_tests::{dense, profile_counts, run, run_chunk};

        fn offload(set: &GgufSet, budget: u64, reserve: u64) -> Arc<$off> {
            Arc::new(with_store(load(set, &dense(set)), budget, reserve))
        }

        fn profiled(set: &GgufSet, budget: u64, counts: Vec<u64>) -> Arc<$off> {
            let mut off = with_store(load(set, &dense(set)), budget, 0);
            profile(&mut off, &$crate::tiny_nemochonk_uploads(set, counts)).unwrap();
            Arc::new(off)
        }

        /// The tokens one by one, then as one chunk (the experts of several tokens in one launch), against the CPU's bits.
        fn check_bits(m: &NemoChonk<'_>, off: &Arc<$off>, want: &[Vec<u32>], at: &str) {
            let reg = register(off.clone());
            let got = run(m);
            let before = off.expert_products();
            let chunk = run_chunk(m);
            drop(reg);
            for (p, w) in want.iter().enumerate() {
                assert!(*w == got[p], "{at}: position {p} differs");
                assert!(*w == chunk[p], "{at}: position {p} of the chunk differs");
            }
            let store = off.expert_store_size().is_some();
            assert_eq!(off.expert_products() > before, store, "{at}: chunk");
            assert_eq!(before > 0, store, "{at}: tokens");
            assert_eq!(off.failed_calls(), 0, "{at}");
        }

        // covers S27-R018, S27-R019
        #[test]
        fn held_experts_give_the_cpu_engine_bits_at_every_store_size() {
            if no_store_here() {
                return;
            }
            for bytes in fixtures() {
                with_bytes(&bytes, |set| {
                    let m = NemoChonk::load(set).unwrap();
                    let want = run(&m);
                    // one that holds all 24
                    let off = offload(set, 1 << 24, 0);
                    let before = held_bytes();
                    check_bits(&m, &off, &want, "all");
                    check_full(&off, held_bytes() - before);
                    let all = off.expert_store_size().unwrap();
                    assert!(all.slots >= 24 && all.bytes() <= 1 << 24, "{all:?}");
                    assert!((1..=24).contains(&off.experts_held_count()));
                    // one that holds five, and a byte less: the scratch counts
                    let five = all.scratch + 5 * all.per_expert;
                    for (budget, slots) in [(five, 5), (five - 1, 4)] {
                        let off = offload(set, budget, 0);
                        check_bits(&m, &off, &want, &format!("budget {budget}"));
                        let size = off.expert_store_size().unwrap();
                        assert_eq!(size.slots, slots, "budget {budget}: {size:?}");
                        let held = off.experts_held_count();
                        assert!((1..=slots as usize).contains(&held), "{held} held");
                    }
                    // none: no budget, or one byte short of one expert
                    for budget in [0, all.scratch + all.per_expert - 1] {
                        let off = offload(set, budget, 0);
                        check_bits(&m, &off, &want, &format!("budget {budget}"));
                        assert_eq!(off.expert_store_size(), None, "budget {budget}");
                        assert_eq!(off.experts_held_count(), 0);
                    }
                });
            }
        }

        // covers S27-R027
        #[test]
        fn a_profile_preloads_and_stops_at_the_store_limit() {
            if no_store_here() {
                return;
            }
            with_bytes(&$crate::tiny_nemochonk_mxfp4(5), |set| {
                let m = NemoChonk::load(set).unwrap();
                let want = run(&m);
                let full = profiled(set, 1 << 24, profile_counts());
                assert_eq!(full.experts_held_count(), 4);
                assert_eq!(full.stats().admissions, 4);
                check_bits(&m, &full, &want, "full profile");
                let size = full.expert_store_size().unwrap();

                let budget = size.scratch + 2 * size.per_expert;
                let limited = profiled(set, budget, profile_counts());
                assert_eq!(limited.expert_store_size().unwrap().slots, 2);
                assert_eq!(limited.experts_held_count(), 2);
                assert_eq!(limited.stats().admissions, 2);
                check_bits(&m, &limited, &want, "limited profile");
            });
        }

        // covers S27-R027
        #[test]
        fn an_empty_profile_keeps_the_store_lazy() {
            if no_store_here() {
                return;
            }
            with_bytes(&$crate::tiny_nemochonk_mxfp4(5), |set| {
                let m = NemoChonk::load(set).unwrap();
                let want = run(&m);
                let off = profiled(set, 1 << 24, vec![0; 6 * 8]);
                assert_eq!(off.expert_store_size(), None);
                assert_eq!(off.experts_held_count(), 0);
                check_bits(&m, &off, &want, "empty profile");
            });
        }

        // covers S27-R027
        #[test]
        fn a_profile_requires_a_configured_store() {
            if no_store_here() {
                return;
            }
            with_bytes(&$crate::tiny_nemochonk_mxfp4(5), |set| {
                let uploads = $crate::tiny_nemochonk_uploads(set, profile_counts());
                let error = profile(&mut load(set, &dense(set)), &uploads)
                    .expect_err("a profile without a store must be refused");
                assert!(error.contains("expert_cache_mib"), "{error}");
            });
        }

        // covers S27-R027, S27-R025
        #[test]
        fn a_guard_rebuild_does_not_replay_the_profile() {
            if no_store_here() {
                return;
            }
            with_bytes(&$crate::tiny_nemochonk_mxfp4(5), |set| {
                let m = NemoChonk::load(set).unwrap();
                let want = run(&m);
                let off = profiled(set, 1 << 24, profile_counts());
                assert_eq!(off.experts_held_count(), 4);
                assert!(off.drop_store());
                assert_eq!(off.expert_store_size(), None);
                assert_eq!(off.experts_held_count(), 0);
                assert!(off.rebuild_store());
                assert_eq!(off.expert_store_size(), None);
                assert_eq!(off.experts_held_count(), 0);
                assert_eq!(
                    off.stats().admissions,
                    4,
                    "the profile is not uploaded again"
                );
                check_bits(&m, &off, &want, "guard rebuild");
            });
        }

        // covers S27-R016, S27-R018, S27-R019: every number of tokens an expert can have in a chunk's launch
        #[test]
        fn experts_of_several_tokens_have_the_scalar_kernels_bits() {
            if no_store_here() {
                return;
            }
            with_bytes(&$crate::dense_chunks::file(), |set| {
                let tensors = $crate::dense_chunks::tensors();
                $crate::expert_chunks::check(&|budget| {
                    let off = Arc::new(with_store(load(set, &tensors), budget, 0));
                    (off.clone(), Box::new(move || off.expert_store_size()))
                });
            });
        }

        // covers S27-R018, S27-R019
        #[test]
        fn a_reserve_larger_than_the_free_memory_keeps_the_experts_on_the_cpu() {
            if no_free_memory_here() {
                return;
            }
            with_bytes(&$crate::tiny_nemochonk_mxfp4(5), |set| {
                let m = NemoChonk::load(set).unwrap();
                let want = run(&m);
                for reserve in [1 << 40, u64::MAX] {
                    let off = offload(set, 1 << 24, reserve);
                    check_bits(&m, &off, &want, &format!("reserve {reserve}"));
                    assert_eq!(off.expert_store_size(), None);
                    assert_eq!((off.experts_held_count(), off.expert_products()), (0, 0));
                }
            });
        }
    };
}

/// `offload_fault_tests!(Offload)`: the cases of [`crate::faults`] that are the same on both backends. The caller defines:
/// - `no_device() -> bool`: skip (and report) without a device that has a store;
/// - `with_store(&GgufSet, budget, reserve) -> Offload`: the dense matrices and a store;
/// - `limit(Offload, experts, auto) -> Offload`: at most `experts` in the store, its size asked for or not;
/// - `profile(&mut Offload, &[ProfileUpload]) -> bool`: whether the warm start worked;
/// - `held_bytes() -> u64`: the device memory of this process.
#[macro_export]
macro_rules! offload_fault_tests {
    ($off:ty) => {
        fn subject_of(off: $off) -> Subject {
            let off = Arc::new(off);
            Subject {
                off: off.clone(),
                per_expert: Box::new(move || off.expert_store_size().map(|s| s.per_expert)),
            }
        }

        fn subject(set: &GgufSet, budget: u64) -> Subject {
            subject_of(with_store(set, budget, 0))
        }

        /// A budget for five experts: some are replaced while the model runs.
        fn five(set: &GgufSet) -> u64 {
            let _one = faults::lock();
            let m = NemoChonk::load(set).unwrap();
            let off = Arc::new(with_store(set, ALL, 0));
            let reg = register(off.clone());
            m.forward(&mut m.new_state(), 5).unwrap();
            drop(reg);
            let all = off.expert_store_size().unwrap();
            all.scratch + 5 * all.per_expert
        }

        /// Runs `f` on the tiny file with `MXFP4` experts.
        fn on_the_tiny_file(f: impl FnOnce(&GgufSet)) {
            if !no_device() {
                with_bytes(&$crate::tiny_nemochonk_mxfp4(5), f);
            }
        }

        fn survives(kind: Fault) {
            on_the_tiny_file(|set| {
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

        // covers S27-R027, S27-R010
        #[test]
        fn a_failed_profile_upload_frees_the_whole_store() {
            let _guard = faults::lock();
            on_the_tiny_file(|set| {
                let counts = $crate::offload_tests::profile_counts();
                let uploads = $crate::tiny_nemochonk_uploads(set, counts);
                let mut off = with_store(set, 1 << 24, 0);
                let before = held_bytes();
                faults::arm(Fault::ExpertUpload, 0, 1);
                let worked = profile(&mut off, &uploads);
                faults::disarm();
                assert!(!worked, "the injected upload must fail");
                assert_eq!(off.expert_store_size(), None);
                assert_eq!(off.experts_held_count(), 0);
                let after = held_bytes();
                assert!(
                    after <= before,
                    "profile allocations leaked: {before} bytes before, {after} after"
                );
                faults::a_store_serves_after_a_failed_warm_start(set, Arc::new(off));
            });
        }

        // covers S27-R025
        #[test]
        fn a_dropped_store_leaves_the_logits() {
            on_the_tiny_file(|set| {
                let budgets = [ALL, five(set)];
                faults::a_dropped_store_leaves_the_logits(set, &|b| subject(set, b), &budgets);
            });
        }

        // covers S27-R025
        #[test]
        fn a_store_without_room_can_come_back() {
            on_the_tiny_file(|set| {
                let full = subject_of(with_store(set, ALL, u64::MAX));
                faults::a_store_without_room_can_come_back(set, &full, &subject(set, 1));
            });
        }

        // covers S27-R025: inside a request
        #[test]
        fn a_store_dropped_between_two_blocks_leaves_the_logits() {
            on_the_tiny_file(|set| {
                faults::a_store_dropped_between_two_blocks_leaves_the_logits(set, &|b| {
                    subject(set, b)
                });
            });
        }

        // covers S27-R025
        #[test]
        fn a_store_whose_caller_panicked_can_be_dropped() {
            on_the_tiny_file(|set| {
                faults::a_store_whose_caller_panicked_can_be_dropped(
                    &|b| subject(set, b),
                    &held_bytes,
                );
            });
        }

        // covers S27-R025, S27-R018, S27-R019
        #[test]
        fn an_allocation_without_memory_is_tried_again_only_by_an_automatic_store() {
            on_the_tiny_file(|set| {
                let [auto, asked] =
                    [true, false].map(|a| subject_of(limit(with_store(set, ALL, 0), 24, a)));
                faults::an_allocation_without_memory(set, &auto, &asked, &held_bytes);
            });
        }

        // covers S27-R018, S27-R019
        #[test]
        fn a_store_is_no_larger_than_the_file() {
            on_the_tiny_file(|set| {
                for (most, auto) in [(24, true), (24, false), (7, false)] {
                    let s = subject_of(limit(with_store(set, 256 << 20, 0), most, auto));
                    faults::a_store_is_no_larger_than_the_file(set, &s, most, auto);
                }
            });
        }

        // covers S27-R018, S27-R019, S01-R028
        #[test]
        fn a_corrupt_weight_scale_adds_nothing_on_the_card_and_on_the_cpu() {
            on_the_tiny_file(|set| faults::a_corrupt_scale_adds_nothing(&|b| subject(set, b)));
        }

        // covers S27-R018, S27-R019
        #[test]
        fn tiny_activations_keep_the_bits() {
            on_the_tiny_file(|set| faults::tiny_activations_keep_the_bits(&|b| subject(set, b)));
        }

        // covers S27-R010
        #[test]
        fn a_failed_allocation_turns_the_store_off_and_gives_the_memory_back() {
            on_the_tiny_file(|set| {
                faults::a_failed_allocation_turns_the_store_off(
                    set,
                    &|b| subject(set, b),
                    &held_bytes,
                );
            });
        }

        // covers S27-R010
        #[test]
        fn a_store_that_cannot_settle_is_given_up() {
            on_the_tiny_file(|set| {
                faults::a_store_that_cannot_settle_is_given_up(set, &|b| subject(set, b));
            });
        }
    };
}
