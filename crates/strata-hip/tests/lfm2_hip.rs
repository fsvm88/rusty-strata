//! The HIP `lfm2moe` engine against the CPU engine on the synthetic fixture (spec S17-R012, ADR 0035). The engine is fast mode only, so
//! the comparison is within tolerance, not bit for bit. Skips without a device.

#![allow(missing_docs)]

use strata_testkit as common;

#[path = "common/mod.rs"]
mod hip_common;
use hip_common::{fast_hip, skip, with_set, worst};

use common::N_VOCAB;
use strata_engine::lfm2::Lfm2Moe;
use strata_hip::Hip;
use strata_hip::lfm2::HipLfm2;

// covers S24-R017
#[test]
fn the_device_engine_matches_the_cpu_engine_prefills_and_round_trips_a_slot() {
    if skip() {
        return;
    }
    let bytes = common::tiny_lfm2moe_q8(31);
    with_set("lfm2", &bytes, |set| {
        let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
        let cpu = Lfm2Moe::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        // token by token
        let mut dev = HipLfm2::load(fast_hip(), set, 64).unwrap();
        let mut w = 0f32;
        for (i, &t) in toks.iter().enumerate() {
            w = w.max(worst(&dev.forward(t).unwrap(), &want[i]));
        }
        eprintln!("lfm2 token by token: worst relative {w:e}");
        assert!(w <= 5e-2, "worst relative {w:e}");
        assert_eq!(dev.position(), toks.len());
        // a prefill, a slot round trip into a fresh engine, then the same continuation on both
        let mut a = HipLfm2::load(fast_hip(), set, 64).unwrap();
        // the batched prompt path serves the 30-token prefill
        assert!(a.chunk_capacity() > 16);
        a.prefill(&toks[..30]).unwrap();
        let saved = a.slot_state().unwrap();
        assert_eq!(saved.pos, 30);
        let mut b = HipLfm2::load(fast_hip(), set, 64).unwrap();
        b.install_slot_state(saved).unwrap();
        for i in 30..40 {
            let (ga, gb) = (a.forward(toks[i]).unwrap(), b.forward(toks[i]).unwrap());
            assert!(worst(&gb, &ga) <= 1e-5, "restored differs at {i}");
            assert!(worst(&ga, &want[i]) <= 5e-2, "prefilled differs at {i}");
        }
        assert!(a.kv_usage().device.is_some_and(|d| d > 0));
        // a reset starts over
        a.reset();
        let first = a.forward(toks[0]).unwrap();
        assert!(worst(&first, &want[0]) <= 5e-2);
    });
}

// covers S24-R017
#[test]
fn the_engine_refuses_what_it_does_not_run() {
    if skip() {
        return;
    }
    // the F32 experts have no native expert-indexed kernel; exact mode is refused as well
    let f32_bytes = common::tiny_lfm2moe_with(31, &[]);
    with_set("lfm2", &f32_bytes, |set| {
        assert!(matches!(
            HipLfm2::load(fast_hip(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
    });
    let q8_bytes = common::tiny_lfm2moe_q8(31);
    with_set("lfm2", &q8_bytes, |set| {
        assert!(matches!(
            HipLfm2::load(Hip::open().unwrap(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
        assert!(strata_hip::lfm2::plan_fit(set, 64, 1 << 20).is_err());
        assert!(strata_hip::lfm2::plan_fit(set, 64, 1 << 30).is_ok());
    });
}

// covers S24-R017
#[test]
fn the_fit_plan_covers_the_live_device_bytes() {
    if skip() {
        return;
    }
    let bytes = common::tiny_lfm2moe_q8(36);
    with_set("lfm2-plan", &bytes, |set| {
        for context in [64usize, 1 << 20] {
            let before = strata_hip::live_device_bytes();
            let m = HipLfm2::load(fast_hip(), set, context).unwrap();
            let used = strata_hip::live_device_bytes() - before;
            let total = strata_hip::lfm2::plan_fit_bytes(set, context).unwrap();
            eprintln!("lfm2 (context {context}): plan {total} bytes, actual {used} bytes");
            assert!(
                used <= total,
                "the plan ({total}) undercounts the load ({used})"
            );
            assert!(
                strata_hip::lfm2::plan_fit(set, context, total).is_ok(),
                "the exact plan must be accepted"
            );
            assert!(
                strata_hip::lfm2::plan_fit(set, context, total - 1).is_err(),
                "one byte under the plan must be refused before the load"
            );
            drop(m);
        }
    });
}

// covers S24-R017 (a refused slot install leaves the device state untouched)
#[test]
fn a_slot_refused_on_a_late_layer_writes_nothing() {
    if skip() {
        return;
    }
    let bytes = common::tiny_lfm2moe_q8(35);
    with_set("lfm2", &bytes, |set| {
        let mut m = HipLfm2::load(fast_hip(), set, 64).unwrap();
        let toks: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % N_VOCAB as u32).collect();
        m.prefill(&toks).unwrap();
        let good = m.slot_state().unwrap();
        let before = common::state_digest(&good);
        let mut bad = good.clone();
        // the last layer with a stored state: a feed-forward layer's cache is empty
        let n = bad.layers.len();
        assert!(
            (0..n)
                .rev()
                .any(|i| common::corrupt_layer_state(&mut bad, i)),
            "premise: a layer holds a state"
        );
        assert!(
            m.install_slot_state(bad).is_err(),
            "the corrupt slot is refused"
        );
        assert_eq!(
            common::state_digest(&m.slot_state().unwrap()),
            before,
            "the refused slot must not write the layers before the failing one"
        );
        m.forward(toks[0]).unwrap();
    });
}
