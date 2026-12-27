//! The tests every whole-model engine of ADR 0035 passes (`granitehybrid`, `lfm2moe`, `bailingmoe3`, `nemotron_h_moe`, `gemma4`), against the CPU
//! engine on the synthetic fixture. The engines are fast mode only, so the comparison is within tolerance, not bit for bit. Each test skips
//! without a device.

/// `whole_model_tests!(CpuEngine, HipEngine, module, "tag", q8 fixture, F32 fixture, seed)`: the load, the slot and the refusals.
macro_rules! whole_model_tests {
    ($cpu:ident, $dev:ident, $module:ident, $tag:literal, $q8:path, $plain:path, $seed:literal) => {
        /// The CPU engine's logits after each of 40 tokens, checked against engines made by `load`: token by token, a prefill, a slot
        /// round trip into a fresh engine with the same continuation on both, and a reset.
        fn matches_the_cpu_engine<'a>(
            set: &'a strata_gguf::GgufSet,
            what: &str,
            load: impl Fn() -> $dev<'a>,
        ) {
            let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
            let cpu = $cpu::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let mut dev = load();
            let mut w = 0f32;
            for (&t, want) in toks.iter().zip(&want) {
                w = w.max(worst(&dev.forward(t).unwrap(), want));
            }
            eprintln!("{} {what}: worst relative {w:e}", $tag);
            assert!(w <= 5e-2, "{what}: worst relative {w:e}");
            assert_eq!(dev.position(), toks.len());
            let mut a = load();
            a.prefill(&toks[..30]).unwrap();
            let saved = a.slot_state().unwrap();
            assert_eq!(saved.pos, 30);
            let mut b = load();
            b.install_slot_state(saved).unwrap();
            for i in 30..40 {
                let (ga, gb) = (a.forward(toks[i]).unwrap(), b.forward(toks[i]).unwrap());
                assert!(worst(&gb, &ga) <= 1e-5, "{what}: restored differs at {i}");
                assert!(
                    worst(&ga, &want[i]) <= 5e-2,
                    "{what}: prefilled differs at {i}"
                );
            }
            a.reset();
            assert!(worst(&a.forward(toks[0]).unwrap(), &want[0]) <= 5e-2);
        }

        #[test]
        fn the_device_engine_matches_the_cpu_engine_prefills_and_round_trips_a_slot() {
            if skip() {
                return;
            }
            with_set($tag, &$q8($seed), |set| {
                let load = || $dev::load(fast_hip(), set, 64).unwrap();
                matches_the_cpu_engine(set, "whole", load);
                let mut m = load();
                m.forward(1).unwrap();
                assert!(m.kv_usage().device.is_some_and(|d| d > 0));
            });
        }

        #[test]
        fn the_engine_refuses_what_it_does_not_run() {
            if skip() {
                return;
            }
            // the F32 experts have no native expert-indexed kernel; exact mode is refused as well
            with_set($tag, &$plain($seed, &[]), |set| {
                assert!(matches!(
                    $dev::load(fast_hip(), set, 64),
                    Err(strata_hip::HipError::Unsupported(_))
                ));
            });
            with_set($tag, &$q8($seed), |set| {
                assert!(matches!(
                    $dev::load(strata_hip::Hip::open().unwrap(), set, 64),
                    Err(strata_hip::HipError::Unsupported(_))
                ));
            });
        }

        /// A refused slot install leaves the device state untouched.
        #[test]
        fn a_slot_refused_on_a_late_layer_writes_nothing() {
            if skip() {
                return;
            }
            with_set($tag, &$q8(35), |set| {
                let mut m = $dev::load(fast_hip(), set, 64).unwrap();
                let toks: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % N_VOCAB as u32).collect();
                m.prefill(&toks).unwrap();
                let good = m.slot_state().unwrap();
                let before = common::state_digest(&good);
                let mut bad = good.clone();
                // the last layer with a stored state: a feed-forward layer's cache is empty
                assert!(
                    (0..bad.layers.len())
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
    };
}

/// For the engines that must fit the card whole: the batched prompt path is on, and the plan covers the load, also at a context
/// where the batched score block dominates.
macro_rules! fit_plan_tests {
    ($dev:ident, $module:ident, $tag:literal, $q8:path) => {
        #[test]
        fn the_fit_plan_covers_the_live_device_bytes() {
            if skip() {
                return;
            }
            with_set(concat!($tag, "-plan"), &$q8(36), |set| {
                assert!(strata_hip::$module::plan_fit(set, 64, 1 << 20).is_err());
                assert!(strata_hip::$module::plan_fit(set, 64, 1 << 30).is_ok());
                for context in [64usize, 1 << 20] {
                    let before = strata_hip::live_device_bytes();
                    let m = $dev::load(fast_hip(), set, context).unwrap();
                    let used = strata_hip::live_device_bytes() - before;
                    // the batched prompt path serves the 30-token prefill of the comparison above
                    assert!(m.chunk_capacity() > 16);
                    let plan = strata_hip::$module::plan_fit_bytes(set, context).unwrap();
                    eprintln!(
                        "{} (context {context}): plan {plan} bytes, actual {used} bytes",
                        $tag
                    );
                    assert!(
                        used <= plan,
                        "the plan ({plan}) undercounts the load ({used})"
                    );
                    assert!(
                        strata_hip::$module::plan_fit(set, context, plan).is_ok(),
                        "the exact plan must be accepted"
                    );
                    assert!(
                        strata_hip::$module::plan_fit(set, context, plan - 1).is_err(),
                        "one byte under the plan must be refused before the load"
                    );
                }
            });
        }
    };
}

/// For the engines that share the layers with the CPU engine (ADR 0038): any prefix and any subset of layers on the device, with the
/// other layers, the output norm and the head on the CPU engine (device and host layers merge into one slot state).
macro_rules! layer_split_tests {
    ($cpu:ident, $dev:ident, $module:ident, $tag:literal, $q8:path, $seed:literal) => {
        #[test]
        fn a_split_model_runs_the_leading_layers_on_the_device_and_the_rest_on_the_cpu_engine() {
            if skip() {
                return;
            }
            with_set($tag, &$q8($seed), |set| {
                let n = $cpu::load(set).unwrap().hp.n_layer;
                for split in 1..=n {
                    let load = || $dev::load_split(fast_hip(), set, 64, split).unwrap();
                    assert_eq!(load().device_layers(), split);
                    matches_the_cpu_engine(set, &format!("split {split}"), load);
                }
            });
        }

        #[test]
        fn an_arbitrary_set_of_device_layers_matches_the_cpu_engine() {
            // the hidden vector crosses the bus where device and host runs meet
            if skip() {
                return;
            }
            with_set($tag, &$q8($seed), |set| {
                let n = $cpu::load(set).unwrap().hp.n_layer;
                let masks: [&dyn Fn(usize) -> bool; 4] =
                    [&|i| i % 2 == 1, &|i| i % 2 == 0, &|i| i == n - 1, &|i| {
                        i != 2
                    }];
                for mask in masks {
                    let mask: Vec<bool> = (0..n).map(mask).collect();
                    let load = || $dev::load_masked(fast_hip(), set, 64, &mask).unwrap();
                    assert_eq!(load().device_layers(), mask.iter().filter(|&&m| m).count());
                    matches_the_cpu_engine(set, &format!("mask {mask:?}"), load);
                }
                // the whole model when it fits, a non-empty subset under a tight budget
                let plan = |budget| strata_hip::$module::plan_layers(set, 64, budget);
                assert_eq!(plan(1 << 30).unwrap(), vec![true; n]);
                assert!(plan(1 << 20).is_err());
                // all layers without room for the head, which a whole model brings along, is not the whole model
                let size = |name: &str| -> u64 {
                    set.tensor_info(name).map_or(0, |i| {
                        i.n_elements() / i.ty.block_elems() as u64 * i.ty.block_bytes() as u64
                    })
                };
                let blocks: u64 = set
                    .tensor_names()
                    .filter(|n| n.starts_with("blk."))
                    .map(size)
                    .sum();
                let head = size("output_norm.weight")
                    + size("output.weight").max(if size("output.weight") == 0 {
                        size("token_embd.weight")
                    } else {
                        0
                    });
                let short = (128 << 20) + blocks + head - 1;
                let mask = strata_hip::$module::plan_layers(set, 1, short).unwrap();
                assert!(mask.contains(&false), "{} at {short}: {mask:?}", $tag);
                eprintln!(
                    "{} plan_layers with a tight budget: {:?}",
                    $tag,
                    plan((128 << 20) + 400_000)
                );
            });
        }
    };
}
