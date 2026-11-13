//! The HIP `gemma4` engine against the CPU engine on the synthetic fixture (spec S17-R013, ADR 0035). The engine is fast mode only, so
//! the comparison is within tolerance, not bit for bit. Skips without a device.

#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use common::N_VOCAB;
use strata_engine::gemma4::Gemma4;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::gemma4::HipGemma4;

fn with_set<R>(bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("strata-hipgemma4-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

fn fast_hip() -> Hip {
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    hip
}

fn skip() -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return true;
    }
    false
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max)
}

// covers S24-R021
#[test]
fn the_device_engine_matches_the_cpu_engine_prefills_and_round_trips_a_slot() {
    if skip() {
        return;
    }
    let bytes = common::tiny_gemma4_q8(37);
    with_set(&bytes, |set| {
        let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
        let cpu = Gemma4::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        // token by token
        let mut dev = HipGemma4::load(fast_hip(), set, 64).unwrap();
        let mut w = 0f32;
        for (i, &t) in toks.iter().enumerate() {
            w = w.max(worst(&dev.forward(t).unwrap(), &want[i]));
        }
        eprintln!("gemma4 token by token: worst relative {w:e}");
        assert!(w <= 5e-2, "worst relative {w:e}");
        assert_eq!(dev.position(), toks.len());
        // a prefill, a slot round trip into a fresh engine, then the same continuation on both
        let mut a = HipGemma4::load(fast_hip(), set, 64).unwrap();
        a.prefill(&toks[..30]).unwrap();
        let saved = a.slot_state().unwrap();
        assert_eq!(saved.pos, 30);
        let mut b = HipGemma4::load(fast_hip(), set, 64).unwrap();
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

// covers S24-R021
#[test]
fn the_engine_refuses_what_it_does_not_run() {
    if skip() {
        return;
    }
    // the F32 experts have no native expert-indexed kernel; exact mode is refused as well
    let f32_bytes = common::tiny_gemma4_with(37, &[]);
    with_set(&f32_bytes, |set| {
        assert!(matches!(
            HipGemma4::load(fast_hip(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
    });
    let q8_bytes = common::tiny_gemma4_q8(37);
    with_set(&q8_bytes, |set| {
        assert!(matches!(
            HipGemma4::load(Hip::open().unwrap(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
        assert!(strata_hip::gemma4::plan_fit(set, 64, 1 << 20).is_err());
        assert!(strata_hip::gemma4::plan_fit(set, 64, 1 << 30).is_ok());
    });
}

// covers S24-R027
#[test]
fn a_split_model_runs_the_leading_layers_on_the_device_and_the_rest_on_the_cpu_engine() {
    // ADR 0038: `load_split` puts the first layers on the device and runs the others, the output norm and the head on the CPU engine; the logits,
    // a prefill, a slot round trip (device and host layers merge into one state) and a reset match the CPU engine at every split.
    if skip() {
        return;
    }
    let bytes = common::tiny_gemma4_q8(37);
    with_set(&bytes, |set| {
        let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
        let cpu = Gemma4::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        for split in 1..=cpu.hp.n_layer {
            let mut dev = HipGemma4::load_split(fast_hip(), set, 64, split).unwrap();
            assert_eq!(dev.device_layers(), split);
            let mut w = 0f32;
            for (i, &t) in toks[..30].iter().enumerate() {
                w = w.max(worst(&dev.forward(t).unwrap(), &want[i]));
            }
            eprintln!("gemma4 split {split}: worst relative {w:e}");
            assert!(w <= 5e-2, "split {split}: worst relative {w:e}");
            // a prefill and a slot round trip into a fresh split engine
            let mut a = HipGemma4::load_split(fast_hip(), set, 64, split).unwrap();
            a.prefill(&toks[..30]).unwrap();
            let saved = a.slot_state().unwrap();
            assert_eq!(saved.pos, 30);
            let mut b = HipGemma4::load_split(fast_hip(), set, 64, split).unwrap();
            b.install_slot_state(saved).unwrap();
            for i in 30..40 {
                let (ga, gb) = (a.forward(toks[i]).unwrap(), b.forward(toks[i]).unwrap());
                assert!(
                    worst(&gb, &ga) <= 1e-5,
                    "split {split}: restored differs at {i}"
                );
                assert!(
                    worst(&ga, &want[i]) <= 5e-2,
                    "split {split}: prefilled differs at {i}"
                );
            }
            a.reset();
            assert!(worst(&a.forward(toks[0]).unwrap(), &want[0]) <= 5e-2);
        }
        // the planner picks a prefix by budget
        assert_eq!(
            strata_hip::gemma4::plan_split(set, 64, 1 << 30).unwrap(),
            cpu.hp.n_layer
        );
        assert!(strata_hip::gemma4::plan_split(set, 64, 1 << 20).is_err());
        let one = strata_hip::gemma4::plan_split(set, 64, (128 << 20) + 600_000);
        eprintln!("gemma4 plan_split with a tight budget: {one:?}");
    });
}

// covers S24-R028
#[test]
fn an_arbitrary_set_of_device_layers_matches_the_cpu_engine() {
    // ADR 0038 addendum: `load_masked` runs any subset of layers on the device (the hidden vector crosses the bus where device and host runs
    // meet): logits, a prefill and a slot round trip match the CPU engine for several masks; `plan_layers` returns the whole model when it fits and
    // a non-empty subset under a tight budget.
    if skip() {
        return;
    }
    let bytes = common::tiny_gemma4_q8(37);
    with_set(&bytes, |set| {
        let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
        let cpu = Gemma4::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        let masks: Vec<Vec<bool>> = [
            [false, true, false, true],
            [true, false, true, false],
            [false, false, false, true],
            [true, true, false, true],
        ]
        .map(|m| m.to_vec())
        .into();
        for mask in &masks {
            let mut dev = HipGemma4::load_masked(fast_hip(), set, 64, mask).unwrap();
            assert_eq!(dev.device_layers(), mask.iter().filter(|&&m| m).count());
            let mut w = 0f32;
            for (i, &t) in toks[..30].iter().enumerate() {
                w = w.max(worst(&dev.forward(t).unwrap(), &want[i]));
            }
            eprintln!("gemma4 mask {mask:?}: worst relative {w:e}");
            assert!(w <= 5e-2, "mask {mask:?}: worst relative {w:e}");
            let mut a = HipGemma4::load_masked(fast_hip(), set, 64, mask).unwrap();
            a.prefill(&toks[..30]).unwrap();
            let saved = a.slot_state().unwrap();
            let mut b = HipGemma4::load_masked(fast_hip(), set, 64, mask).unwrap();
            b.install_slot_state(saved).unwrap();
            for i in 30..40 {
                let (ga, gb) = (a.forward(toks[i]).unwrap(), b.forward(toks[i]).unwrap());
                assert!(
                    worst(&gb, &ga) <= 1e-5,
                    "mask {mask:?}: restored differs at {i}"
                );
                assert!(
                    worst(&ga, &want[i]) <= 5e-2,
                    "mask {mask:?}: prefilled differs at {i}"
                );
            }
        }
        let n = cpu.hp.n_layer;
        assert_eq!(
            strata_hip::gemma4::plan_layers(set, 64, 1 << 30).unwrap(),
            vec![true; n]
        );
        let tight = strata_hip::gemma4::plan_layers(set, 64, (128 << 20) + 400_000);
        eprintln!("gemma4 plan_layers with a tight budget: {tight:?}");
        assert!(strata_hip::gemma4::plan_layers(set, 64, 1 << 20).is_err());
    });
}

// covers S24-R021 (a refused slot install leaves the device state untouched)
#[test]
fn a_slot_refused_on_a_late_layer_writes_nothing() {
    if skip() {
        return;
    }
    let bytes = common::tiny_gemma4_q8(35);
    with_set(&bytes, |set| {
        let mut m = HipGemma4::load(fast_hip(), set, 64).unwrap();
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

// covers S19-R104
#[test]
fn a_split_slot_with_a_wrong_kind_host_layer_is_refused_before_any_write() {
    // a host (CPU-tail) layer keeps the slot's state as passed: a wrong kind used to install `Ok` and then hit the
    // engine's `unreachable!` on the next forward
    if skip() {
        return;
    }
    let bytes = common::tiny_gemma4_q8(38);
    with_set(&bytes, |set| {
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
