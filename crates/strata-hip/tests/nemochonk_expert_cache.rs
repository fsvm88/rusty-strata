//! S27-R018: routed experts held on the HIP device give the CPU engine's bits, whatever part of them it holds, and the store
//! leaves the reserve of the card free.
#![allow(missing_docs)]
use std::sync::Arc;

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{self, NemoChonk};
use strata_engine::offload::{MatvecOffload, register};
use strata_engine::residency::StoreSize;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::offload::HipOffload;

const TOKENS: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 7, 11, 13];
const MIB: u64 = 1 << 20;
/// What the desktop and other programs may take or give back while a test runs.
const DRIFT: u64 = 128 * MIB;

fn profile_counts() -> Vec<u64> {
    let mut counts = vec![0; 6 * 8];
    counts[2 * 8 + 4] = 40;
    counts[4 * 8 + 3] = 30;
    counts[3 * 8 + 2] = 20;
    counts[2 * 8 + 1] = 10;
    counts
}

fn run(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    TOKENS
        .iter()
        .map(|&t| {
            m.forward(&mut st, t)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

fn offload(set: &GgufSet, budget: u64, reserve: u64) -> Arc<HipOffload> {
    let dense: Vec<_> = nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let off = HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
        .unwrap()
        .with_expert_store(budget, reserve)
        .unwrap();
    Arc::new(off)
}

fn profiled(set: &GgufSet, budget: u64, counts: Vec<u64>) -> Arc<HipOffload> {
    let uploads = common::tiny_nemochonk_uploads(set, counts);
    let dense: Vec<_> = nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let off = HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
        .unwrap()
        .with_expert_store(budget, 0)
        .unwrap()
        .with_expert_profile(&uploads)
        .unwrap();
    Arc::new(off)
}

/// The tokens one by one, then as one chunk (the experts of several tokens in one launch), against the CPU's bits.
fn check_bits(m: &NemoChonk<'_>, off: &Arc<HipOffload>, want: &[Vec<u32>], at: &str) {
    let reg = register(off.clone());
    let got = run(m);
    let before = off.expert_products();
    let mut st = m.new_state_with(KvFormat::F32);
    let all = m.forward_batch_all(&mut st, &TOKENS).unwrap();
    drop(reg);
    for (p, (a, b)) in want.iter().zip(&got).enumerate() {
        assert!(a == b, "{at}: position {p} differs");
    }
    let all: Vec<u32> = all.iter().map(|v| v.to_bits()).collect();
    assert!(all == want.concat(), "{at}: the chunk differs");
    let store = off.expert_store_size().is_some();
    assert_eq!(off.expert_products() > before, store, "{at}: chunk");
    assert_eq!(before > 0, store, "{at}: tokens");
    assert_eq!(off.failed_calls(), 0, "{at}");
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    common::require::check_hidden_card("", &["hip"]);
}

// covers S27-R018
#[test]
fn held_experts_give_the_cpu_engine_bits_at_every_store_size() {
    if Hip::open().is_err() {
        common::require::missing("hip", "no HIP device");
        return;
    }
    // MXFP4 experts as the real file has them, and the F32 ones of the other fixture
    for bytes in [
        common::tiny_nemochonk_mxfp4(5),
        common::tiny_nemochonk_q8(7),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let want = run(&m);
            // one that holds all 24
            let off = offload(set, 1 << 24, 0);
            check_bits(&m, &off, &want, "all");
            let all = off.expert_store_size().unwrap();
            assert!(all.slots >= 24 && all.bytes() <= 1 << 24, "{all:?}");
            assert!(all.free.is_some_and(|f| f > 0), "{all:?}");
            assert!((9..=24).contains(&off.experts_held_count()));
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
    if Hip::open().is_err() {
        common::require::missing("hip", "no HIP device");
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        let counts = profile_counts();
        let full = profiled(set, 1 << 24, counts.clone());
        assert_eq!(full.experts_held_count(), 4);
        assert_eq!(full.stats().admissions, 4);
        check_bits(&m, &full, &want, "full profile");
        let size = full.expert_store_size().unwrap();

        let limited = profiled(set, size.scratch + 2 * size.per_expert, counts);
        assert_eq!(limited.expert_store_size().unwrap().slots, 2);
        assert_eq!(limited.experts_held_count(), 2);
        assert_eq!(limited.stats().admissions, 2);
        check_bits(&m, &limited, &want, "limited profile");
    });
}

// covers S27-R027
#[test]
fn an_empty_profile_keeps_the_store_lazy() {
    if Hip::open().is_err() {
        common::require::missing("hip", "no HIP device");
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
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
    if Hip::open().is_err() {
        common::require::missing("hip", "no HIP device");
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let uploads = common::tiny_nemochonk_uploads(set, profile_counts());
        let dense: Vec<_> = nemochonk::dense_tensors(set)
            .into_iter()
            .map(|d| (d.name, d.rows, d.cols))
            .collect();
        let result = HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
            .unwrap()
            .with_expert_profile(&uploads);
        let error = result
            .map(|_| ())
            .expect_err("a profile without a store must be refused")
            .to_string();
        assert!(error.contains("expert_cache_mib"), "{error}");
    });
}

// covers S27-R027, S27-R025
#[test]
fn a_guard_rebuild_does_not_replay_the_profile() {
    if Hip::open().is_err() {
        common::require::missing("hip", "no HIP device");
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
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

// covers S27-R016, S27-R018: every number of tokens an expert can have in a chunk's launch
#[test]
fn experts_of_several_tokens_have_the_scalar_kernels_bits() {
    if Hip::open().is_err() {
        common::require::missing("hip", "no HIP device");
        return;
    }
    with_bytes(&common::dense_chunks::file(), |set| {
        let tensors = common::dense_chunks::tensors();
        common::expert_chunks::check(&|budget| {
            let off = HipOffload::load_tensors(Hip::open().unwrap(), set, &tensors, 1 << 30)
                .unwrap()
                .with_expert_store(budget, 0)
                .unwrap();
            let off = Arc::new(off);
            (off.clone(), Box::new(move || off.expert_store_size()))
        });
    });
}

// covers S27-R018
#[test]
fn a_reserve_larger_than_the_free_memory_keeps_the_experts_on_the_cpu() {
    let Ok(hip) = Hip::open() else {
        common::require::missing("hip", "no HIP device");
        return;
    };
    let total = hip.info().total_bytes as u64;
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        for reserve in [total, u64::MAX] {
            let off = offload(set, 1 << 24, reserve);
            check_bits(&m, &off, &want, &format!("reserve {reserve}"));
            assert_eq!(off.expert_store_size(), None);
            assert_eq!((off.experts_held_count(), off.expert_products()), (0, 0));
        }
    });
}

/// Builds an offload that may take all but `reserve` of the card, takes `pressure` bytes beside it (in this process; the server's
/// tests do it from another one), and runs.
fn store_under(set: &GgufSet, reserve: u64, pressure: u64) -> (StoreSize, u64) {
    let hip = Hip::open().unwrap();
    let m = NemoChonk::load(set).unwrap();
    let want = run(&m);
    let off = offload(set, 8 << 30, reserve);
    let before = hip.free_bytes_now().unwrap() as u64;
    let other = (pressure > 0).then(|| hip.alloc(pressure as usize).unwrap());
    let after = hip.free_bytes_now().unwrap() as u64;
    assert!(
        after <= before + DRIFT - pressure,
        "the query does not see an allocation: {before} then {after}"
    );
    check_bits(&m, &off, &want, &format!("pressure {pressure}"));
    let left = hip.free_bytes_now().unwrap() as u64;
    drop(other);
    (off.expert_store_size().unwrap(), left)
}

// covers S27-R018: the free memory is asked for again when the slots are allocated
#[test]
fn memory_taken_after_the_load_shrinks_the_store() {
    let Ok(hip) = Hip::open() else {
        common::require::missing("hip", "no HIP device");
        return;
    };
    let free = hip.free_bytes_now().unwrap() as u64;
    // at most 768 MiB are taken in all, and 1.5 GiB stay for the desktop
    if free < 2304 * MIB + DRIFT {
        eprintln!("SKIP: only {} MiB free", free >> 20);
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let reserve = free - 768 * MIB;
        let (alone, left) = store_under(set, reserve, 0);
        assert!(alone.bytes() > 768 * MIB - 2 * DRIFT, "{alone:?}");
        assert!(alone.bytes() <= 768 * MIB + DRIFT, "{alone:?}");
        assert!(left + DRIFT >= reserve, "{left} left of {reserve}");
        // the driver gives freed memory back a little later
        let start = std::time::Instant::now();
        while (hip.free_bytes_now().unwrap() as u64) + 64 * MIB < free {
            assert!(start.elapsed().as_secs() < 10, "the store was not freed");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let (pressed, left) = store_under(set, reserve, 512 * MIB);
        assert!(pressed.bytes() <= 256 * MIB + DRIFT, "{pressed:?}");
        assert!(left + DRIFT >= reserve, "{left} left of {reserve}");
    });
}
