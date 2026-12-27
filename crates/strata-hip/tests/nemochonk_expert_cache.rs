//! S27-R018: routed experts held on the HIP device give the CPU engine's bits, whatever part of them it holds, and the store
//! leaves the reserve of the card free. The tests that are the same on Vulkan are in `strata_testkit::offload_tests`.
#![allow(missing_docs)]
use std::sync::Arc;

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::nemochonk::NemoChonk;
use strata_engine::offload::{MatvecOffload, register};
use strata_engine::residency::{ProfileUpload, StoreSize};
use strata_gguf::GgufSet;
use strata_hip::offload::HipOffload;
use strata_hip::{Hip, live_device_bytes as held_bytes};

const MIB: u64 = 1 << 20;
/// What the desktop and other programs may take or give back while a test runs.
const DRIFT: u64 = 128 * MIB;

fn no_store_here() -> bool {
    let none = Hip::open().is_err();
    if none {
        common::require::missing("hip", "no HIP device");
    }
    none
}

fn no_free_memory_here() -> bool {
    no_store_here()
}

fn load(set: &GgufSet, tensors: &[(String, usize, usize)]) -> HipOffload {
    HipOffload::load_tensors(Hip::open().unwrap(), set, tensors, 1 << 30).unwrap()
}

fn with_store(off: HipOffload, budget: u64, reserve: u64) -> HipOffload {
    off.with_expert_store(budget, reserve).unwrap()
}

fn profile(off: &mut HipOffload, uploads: &[ProfileUpload<'_>]) -> Result<(), String> {
    off.load_expert_profile(uploads).map_err(|e| e.to_string())
}

/// `MXFP4` experts as the real file has them, and the `F32` ones of the other fixture.
fn fixtures() -> [Vec<u8>; 2] {
    [
        common::tiny_nemochonk_mxfp4(5),
        common::tiny_nemochonk_q8(7),
    ]
}

fn check_full(off: &HipOffload, _took: u64) {
    let all = off.expert_store_size().unwrap();
    assert!(all.free.is_some_and(|f| f > 0), "{all:?}");
    assert!(off.experts_held_count() >= 9);
}

common::expert_store_tests!(HipOffload);

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    common::require::check_hidden_card("", &["hip"]);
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
