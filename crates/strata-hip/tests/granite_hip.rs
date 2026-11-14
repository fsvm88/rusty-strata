//! The HIP `granitehybrid` engine against the CPU engine on the synthetic fixture (spec S24-R018, ADR 0035). The engine is fast mode only, so the
//! comparison is within tolerance, not bit for bit. Skips without a device.

#![allow(missing_docs)]

use strata_testkit as common;

#[path = "common/mod.rs"]
mod hip_common;
use hip_common::{fast_hip, skip, with_set, worst};

use common::N_VOCAB;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_hip::Hip;
use strata_hip::granite::HipGranite;

// covers S24-R018
#[test]
fn the_device_engine_matches_the_cpu_engine_prefills_and_round_trips_a_slot() {
    if skip() {
        return;
    }
    let bytes = common::tiny_granitehybrid_q8(33);
    with_set("granite", &bytes, |set| {
        let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
        let cpu = GraniteHybrid::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        let mut dev = HipGranite::load(fast_hip(), set, 64).unwrap();
        let mut w = 0f32;
        for (i, &t) in toks.iter().enumerate() {
            w = w.max(worst(&dev.forward(t).unwrap(), &want[i]));
        }
        eprintln!("granitehybrid token by token: worst relative {w:e}");
        assert!(w <= 5e-2, "worst relative {w:e}");
        let mut a = HipGranite::load(fast_hip(), set, 64).unwrap();
        // the batched prompt path serves the 30-token prefill
        assert!(a.chunk_capacity() > 16);
        a.prefill(&toks[..30]).unwrap();
        let saved = a.slot_state().unwrap();
        assert_eq!(saved.pos, 30);
        let mut b = HipGranite::load(fast_hip(), set, 64).unwrap();
        b.install_slot_state(saved).unwrap();
        for i in 30..40 {
            let (ga, gb) = (a.forward(toks[i]).unwrap(), b.forward(toks[i]).unwrap());
            assert!(worst(&gb, &ga) <= 1e-5, "restored differs at {i}");
            assert!(worst(&ga, &want[i]) <= 5e-2, "prefilled differs at {i}");
        }
        assert!(a.kv_usage().device.is_some_and(|d| d > 0));
        a.reset();
        let first = a.forward(toks[0]).unwrap();
        assert!(worst(&first, &want[0]) <= 5e-2);
    });
}

// covers S24-R018
#[test]
fn the_engine_refuses_what_it_does_not_run() {
    if skip() {
        return;
    }
    let f32_bytes = common::tiny_granitehybrid_with(33, &[]);
    with_set("granite", &f32_bytes, |set| {
        assert!(matches!(
            HipGranite::load(fast_hip(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
    });
    let q8_bytes = common::tiny_granitehybrid_q8(33);
    with_set("granite", &q8_bytes, |set| {
        assert!(matches!(
            HipGranite::load(Hip::open().unwrap(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
        assert!(strata_hip::granite::plan_fit(set, 64, 1 << 20).is_err());
        assert!(strata_hip::granite::plan_fit(set, 64, 1 << 30).is_ok());
    });
}

// covers S24-R018
#[test]
fn the_fit_plan_covers_the_live_device_bytes() {
    if skip() {
        return;
    }
    let bytes = common::tiny_granitehybrid_q8(36);
    with_set("granite-plan", &bytes, |set| {
        let before = strata_hip::live_device_bytes();
        let m = HipGranite::load(fast_hip(), set, 64).unwrap();
        let used = strata_hip::live_device_bytes() - before;
        let plan = strata_hip::granite::plan_fit_bytes(set, 64).unwrap();
        eprintln!("granite: plan {plan} bytes, actual {used} bytes");
        assert!(
            used <= plan,
            "the plan ({plan}) undercounts the load ({used})"
        );
        drop(m);
    });
    // a context where the batched score block dominates: the old 128 MiB allowance could not cover it
    let context = 1 << 20;
    with_set("granite-plan-big", &bytes, |set| {
        let before = strata_hip::live_device_bytes();
        let m = HipGranite::load(fast_hip(), set, context).unwrap();
        let used = strata_hip::live_device_bytes() - before;
        let plan = strata_hip::granite::plan_fit_bytes(set, context).unwrap();
        eprintln!("granite (context {context}): plan {plan} bytes, actual {used} bytes");
        assert!(
            used <= plan,
            "the plan ({plan}) undercounts the load ({used})"
        );
        assert!(
            strata_hip::granite::plan_fit(set, context, plan).is_ok(),
            "the exact plan must be accepted"
        );
        assert!(
            strata_hip::granite::plan_fit(set, context, plan - 1).is_err(),
            "one byte under the plan must be refused before the load"
        );
        drop(m);
    });
}

// covers S24-R018 (a refused slot install leaves the device state untouched)
#[test]
fn a_slot_refused_on_a_late_layer_writes_nothing() {
    if skip() {
        return;
    }
    let bytes = common::tiny_granitehybrid_q8(35);
    with_set("granite", &bytes, |set| {
        let mut m = HipGranite::load(fast_hip(), set, 64).unwrap();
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
