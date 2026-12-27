//! Whole-model parity of the HIP `deepseek2` / `deepseek32` engine with the CPU engine (spec S24-R002, ADR 0025): every logit is
//! bit-identical, for every synthetic variant and every layer split. With no HIP device the tests skip with a note.

#![allow(missing_docs)]

use strata_testkit as common;

#[path = "common/mod.rs"]
mod hip_common;
use common::{Deepseek2Opts, N_VOCAB};
use hip_common::{bits, with_set};
use strata_engine::attention::KvFormat;
use strata_engine::deepseek2::Deepseek2;
use strata_hip::Hip;
use strata_hip::deepseek2::HipDeepseek2;

// covers S24-R002
#[test]
fn the_split_plan_counts_the_latent_cache() {
    let bytes = common::tiny_deepseek2_opts(22, &Deepseek2Opts::default());
    with_set("deepseek2-plan", &bytes, |set| {
        let cpu = Deepseek2::load(set).unwrap();
        let n_layer = cpu.hp.n_layer;
        let weights: u64 = set
            .tensor_names()
            .filter_map(|t| set.tensor_info(t))
            .map(|i| (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64)
            .sum();
        // 1M cells per layer cannot fit a weights+96 MiB plan (the cache used to be ignored)
        assert!(
            strata_hip::deepseek2::plan_split(set, 1 << 20, weights + (96 << 20), KvFormat::F32)
                .is_err(),
            "a 1M context with only weights+96 MiB must be refused"
        );
        assert_eq!(
            strata_hip::deepseek2::plan_split(set, 64, weights + (512 << 20), KvFormat::F32)
                .unwrap(),
            n_layer
        );
    });
}

// covers S24-R002
#[test]
fn the_split_plan_counts_every_tensor_of_a_layer() {
    // no device needed. The per-head attention matrices go to the card when the attention runs there
    for legacy_kv_b in [false, true] {
        let opts = Deepseek2Opts {
            legacy_kv_b,
            ..Deepseek2Opts::default()
        };
        with_set(
            "deepseek2-exact",
            &common::tiny_deepseek2_opts(22, &opts),
            |set| {
                let hp = Deepseek2::load(set).unwrap().hp.clone();
                let size = |name: &str| -> u64 {
                    let i = set.tensor_info(name).unwrap();
                    i.n_elements() / i.ty.block_elems() as u64 * i.ty.block_bytes() as u64
                };
                let on_card = |n: &&str| n.starts_with("blk.") || n.starts_with("output");
                let tensors: u64 = set.tensor_names().filter(on_card).map(size).sum();
                let cache = (hp.n_layer * 64 * (hp.kv_lora + hp.rope) * 4) as u64;
                let scores = Hip::mla_part_floats(64, 16, hp.n_head, hp.kv_lora) as u64 * 4;
                let total = (64 << 20) + tensors + cache + scores;
                let plan = |budget| {
                    strata_hip::deepseek2::plan_split(set, 64, budget, KvFormat::F32).unwrap()
                };
                assert_eq!(plan(total), hp.n_layer);
                assert_eq!(plan(total - 1), hp.n_layer - 1);
            },
        );
    }
}

// covers S24-R002
#[test]
fn the_device_engine_is_the_cpu_engine_bit_for_bit_on_every_variant_and_split() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let variants = [
        ("v2", Deepseek2Opts::default()),
        (
            "lite",
            Deepseek2Opts {
                lite: true,
                ..Deepseek2Opts::default()
            },
        ),
        (
            "v3",
            Deepseek2Opts {
                v3: true,
                ..Deepseek2Opts::default()
            },
        ),
        (
            "v32",
            Deepseek2Opts {
                dsa: true,
                ..Deepseek2Opts::default()
            },
        ),
        (
            "legacy",
            Deepseek2Opts {
                legacy_kv_b: true,
                ..Deepseek2Opts::default()
            },
        ),
        (
            "wide",
            Deepseek2Opts {
                wide_mla: true,
                ..Deepseek2Opts::default()
            },
        ),
    ];
    let toks: Vec<u32> = (0..14).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for (name, opts) in &variants {
        let bytes = common::tiny_deepseek2_opts(21, opts);
        with_set("deepseek2", &bytes, |set| {
            let cpu = Deepseek2::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let n = cpu.hp.n_layer;
            for split in [1, 2, n.min(4), n] {
                let mut dev =
                    HipDeepseek2::load_split(Hip::open().unwrap(), set, 64, split).unwrap();
                assert_eq!(dev.device_layers(), split);
                for (i, &t) in toks.iter().enumerate() {
                    let got = dev.forward(t).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want[i]),
                        "{name}, split {split}, token {i}"
                    );
                }
                assert_eq!(dev.position(), toks.len());
            }
        });
    }
}

// covers S24-R014, S24-R022
#[test]
fn the_fast_mode_routes_and_runs_the_experts_on_the_device_within_tolerance_of_the_cpu_engine() {
    // ADR 0033: in fast mode the router (softmax or sigmoid gating, selection bias, expert groups) and every selected expert run on the
    // device with the native indexed kernels, the logits within tolerance of the CPU engine, on every synthetic variant.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let d = Deepseek2Opts::default;
    let variants = [
        ("v2", d()),
        ("lite", Deepseek2Opts { lite: true, ..d() }),
        ("v3", Deepseek2Opts { v3: true, ..d() }),
        ("v32", Deepseek2Opts { dsa: true, ..d() }),
        (
            "legacy",
            Deepseek2Opts {
                legacy_kv_b: true,
                ..d()
            },
        ),
        (
            "wide",
            Deepseek2Opts {
                wide_mla: true,
                ..d()
            },
        ),
        (
            "legacy wide",
            Deepseek2Opts {
                wide_mla: true,
                legacy_kv_b: true,
                ..d()
            },
        ),
        (
            "wide lite",
            Deepseek2Opts {
                wide_mla: true,
                lite: true,
                ..d()
            },
        ),
    ];
    let toks: Vec<u32> = (0..14).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for (name, opts) in &variants {
        let bytes = common::tiny_deepseek2_opts(21, opts);
        with_set("deepseek2", &bytes, |set| {
            let cpu = Deepseek2::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            for split in [1, cpu.hp.n_layer] {
                let hip = Hip::open().unwrap();
                hip.set_fast_matvec(true);
                let mut dev = HipDeepseek2::load_split(hip, set, 64, split).unwrap();
                let mut worst = 0f32;
                for (i, &t) in toks.iter().enumerate() {
                    let got = dev.forward(t).unwrap();
                    let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                    for (&g, &w) in got.iter().zip(&want[i]) {
                        worst = worst.max((g - w).abs() / scale);
                    }
                }
                eprintln!("fast deepseek2 {name}, split {split}: worst relative {worst:e}");
                assert!(
                    worst <= 5e-2,
                    "{name}, split {split}: worst relative {worst:e}"
                );
            }
        });
    }
}

// covers S24-R014
#[test]
fn the_device_mla_attention_prefills_saves_restores_and_rolls_back_like_the_cpu_engine() {
    // ADR 0033: with the device MLA attention (wide synthetic variants: Q8_0 per-head matrices) the latent cache of the device layers lives
    // on the device; a chunked prefill, a slot round trip and `truncate_to` leave logits within tolerance of the CPU engine.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let toks: Vec<u32> = (0..44).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for (name, opts) in [
        (
            "wide",
            Deepseek2Opts {
                wide_mla: true,
                ..Deepseek2Opts::default()
            },
        ),
        (
            "wide v3",
            Deepseek2Opts {
                wide_mla: true,
                v3: true,
                ..Deepseek2Opts::default()
            },
        ),
    ] {
        let bytes = common::tiny_deepseek2_opts(21, &opts);
        with_set("deepseek2", &bytes, |set| {
            let cpu = Deepseek2::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let close = |got: &[f32], want: &[f32], what: &str| {
                let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| (g - w).abs() / scale)
                    .fold(0f32, f32::max);
                assert!(worst <= 5e-2, "{name}, {what}: worst relative {worst:e}");
            };
            for split in [1, cpu.hp.n_layer] {
                let open = || {
                    let hip = Hip::open().unwrap();
                    hip.set_fast_matvec(true);
                    HipDeepseek2::load_split(hip, set, 64, split).unwrap()
                };
                let mut dev = open();
                // the wide variants qualify for the 256-row grouped prompt chunks (ADR 0034)
                assert!(
                    dev.chunk_capacity() > 16,
                    "{name}, split {split}: the grouped path is not on"
                );
                dev.prefill(&toks[..37]).unwrap();
                let saved = dev.slot_state().unwrap();
                assert_eq!(saved.pos, 37);
                let mut other = open();
                other.install_slot_state(saved).unwrap();
                for i in 37..40 {
                    close(&other.forward(toks[i]).unwrap(), &want[i], "restored");
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "prefilled");
                }
                dev.truncate_to(30).unwrap();
                assert_eq!(dev.position(), 30);
                for i in 30..44 {
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "rolled back");
                }
                assert!(
                    dev.kv_usage().device.is_some(),
                    "{name}: the device attention was not on"
                );
            }
        });
    }
}

// covers S24-R012
#[test]
fn a_refused_prefill_writes_nothing() {
    // the whole prompt is checked before the first chunk commits: a prompt past the context or a bad token in a later
    // chunk must leave the position where it was (a retry would otherwise append twice)
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let bytes = common::tiny_deepseek2_opts(21, &Deepseek2Opts::default());
    with_set("deepseek2", &bytes, |set| {
        let n = Deepseek2::load(set).unwrap().hp.n_layer;
        let mut dev = HipDeepseek2::load_split(Hip::open().unwrap(), set, 64, n).unwrap();
        // 100 tokens do not fit the 64-cell context
        assert!(dev.prefill(&[1; 100]).is_err());
        assert_eq!(dev.position(), 0);
        // the bad token is in the second chunk (chunks of 16)
        let mut bad: Vec<u32> = (0..20).map(|i| (i + 1) % N_VOCAB as u32).collect();
        bad.push(100_000);
        assert!(dev.prefill(&bad).is_err());
        assert_eq!(dev.position(), 0);
    });
}

// covers S24-R016
#[test]
fn a_fast_mode_prompt_chunk_runs_the_batched_mla_and_grouped_experts_within_tolerance_of_the_cpu_engine()
 {
    // ADR 0034: with the device MLA attention and routing on, a prefill takes batched chunks (up to 256 rows); a 37-token prompt (past
    // the 16-row limit) and the tokens after it stay within tolerance of the CPU engine. Measured with a probe: only the `wide`
    // variant loads the 256-row grouped path (the others' dimensions fail `grouped_ok`); they check the 16-row fast prefill.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let d = Deepseek2Opts::default;
    let variants = [
        ("v2", d()),
        ("lite", Deepseek2Opts { lite: true, ..d() }),
        ("v3", Deepseek2Opts { v3: true, ..d() }),
        (
            "wide",
            Deepseek2Opts {
                wide_mla: true,
                ..d()
            },
        ),
    ];
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for (name, opts) in &variants {
        let bytes = common::tiny_deepseek2_opts(21, opts);
        with_set("deepseek2", &bytes, |set| {
            let cpu = Deepseek2::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            for split in [1, cpu.hp.n_layer] {
                let hip = Hip::open().unwrap();
                hip.set_fast_matvec(true);
                let mut dev = HipDeepseek2::load_split(hip, set, 64, split).unwrap();
                dev.prefill(&toks[..37]).unwrap();
                assert_eq!(dev.position(), 37);
                let mut worst = 0f32;
                for i in 37..40 {
                    let got = dev.forward(toks[i]).unwrap();
                    let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                    for (&g, &w) in got.iter().zip(&want[i]) {
                        worst = worst.max((g - w).abs() / scale);
                    }
                }
                eprintln!("fast deepseek2 prefill {name}, split {split}: worst relative {worst:e}");
                assert!(
                    worst <= 5e-2,
                    "{name}, split {split}: worst relative {worst:e}"
                );
            }
        });
    }
}

// covers S24-R012
#[test]
fn a_chunked_prefill_leaves_the_state_the_cpu_engine_would() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let d = Deepseek2Opts::default;
    let variants = [
        ("v2", d()),
        ("lite", Deepseek2Opts { lite: true, ..d() }),
        ("v3", Deepseek2Opts { v3: true, ..d() }),
        ("v32", Deepseek2Opts { dsa: true, ..d() }),
        (
            "legacy",
            Deepseek2Opts {
                legacy_kv_b: true,
                ..d()
            },
        ),
    ];
    // 37 tokens = chunks of 16, 16 and 5 (past the V3.2 fixture's indexer window); then single tokens must give the CPU's logits
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for (name, opts) in &variants {
        let bytes = common::tiny_deepseek2_opts(21, opts);
        with_set("deepseek2", &bytes, |set| {
            let cpu = Deepseek2::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            for split in [1, 2, cpu.hp.n_layer] {
                let mut dev =
                    HipDeepseek2::load_split(Hip::open().unwrap(), set, 64, split).unwrap();
                dev.prefill(&toks[..37]).unwrap();
                assert_eq!(dev.position(), 37);
                for i in 37..40 {
                    let got = dev.forward(toks[i]).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want[i]),
                        "{name}, split {split}, token {i}"
                    );
                }
            }
        });
    }
}

// covers S24-R025
#[test]
fn the_device_mla_attention_runs_packed_latent_caches_like_the_cpu_engine() {
    // ADR 0036 addendum: `--kv f16|int8|q4_0|k8v4` keeps the MLA attention on the device: the latent cells are packed on write (the CPU's
    // `KvStore::push`) and dequantised by the split attention kernel; chunked prefill, slot round trip and rollback against the CPU engine
    // with the same format.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let toks: Vec<u32> = (0..44).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    let bytes = common::tiny_deepseek2_opts(
        21,
        &Deepseek2Opts {
            wide_mla: true,
            ..Deepseek2Opts::default()
        },
    );
    with_set("deepseek2", &bytes, |set| {
        let cpu = Deepseek2::load(set).unwrap();
        for (codes, fmt) in [
            ((1, 1), KvFormat::F16),
            ((2, 2), KvFormat::Int8),
            ((3, 3), KvFormat::Q4),
            ((2, 3), KvFormat::K8V4),
        ] {
            let mut st = cpu.new_state_with(fmt);
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let close = |got: &[f32], want: &[f32], what: &str| {
                let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| (g - w).abs() / scale)
                    .fold(0f32, f32::max);
                eprintln!("deepseek2 {fmt:?} {what}: worst relative {worst:e}");
                assert!(worst <= 5e-2, "{fmt:?}, {what}: worst relative {worst:e}");
            };
            for split in [1, cpu.hp.n_layer] {
                let open = || {
                    let hip = Hip::open().unwrap();
                    hip.set_fast_matvec(true);
                    hip.set_kv_format(codes.0, codes.1);
                    HipDeepseek2::load_split(hip, set, 64, split).unwrap()
                };
                let mut dev = open();
                dev.prefill(&toks[..37]).unwrap();
                assert!(
                    dev.kv_usage().device.is_some_and(|d| d > 0),
                    "{fmt:?}: the device attention was not on"
                );
                let saved = dev.slot_state().unwrap();
                let mut other = open();
                other.install_slot_state(saved).unwrap();
                for i in 37..40 {
                    close(&other.forward(toks[i]).unwrap(), &want[i], "restored");
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "prefilled");
                }
                dev.truncate_to(30).unwrap();
                for i in 30..44 {
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "rolled back");
                }
            }
        }
    });
}

// covers S24-R026
#[test]
fn the_device_indexer_selects_and_attends_like_the_cpu_engine() {
    // ADR 0037: a V3.2 (`deepseek32`) model with the wide per-head matrices keeps the indexer on the device: the key projection, LayerNorm and
    // rope, the key cache, the scores, the top-k selection and the MLA attention over the selected cells. The fixture keeps 3 positions, so
    // every token past the third exercises the selection. Prefill (token by token), slot round trip and rollback against the CPU engine.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let toks: Vec<u32> = (0..44).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    // Seeds without an exact tie at the selection boundary: a ReLU score of exactly zero is common in the tiny fixture, and among equal scores the
    // CPU engine's libstdc++ heap order picks other positions than the device's lowest-position rule (other seeds diverge at such a tie).
    for seed in [2u64, 3, 6, 7] {
        let bytes = common::tiny_deepseek2_opts(
            seed,
            &Deepseek2Opts {
                dsa: true,
                wide_mla: true,
                ..Deepseek2Opts::default()
            },
        );
        with_set("deepseek2", &bytes, |set| {
            let cpu = Deepseek2::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let close = |got: &[f32], want: &[f32], what: &str| {
                let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| (g - w).abs() / scale)
                    .fold(0f32, f32::max);
                eprintln!("deepseek32 device indexer {what}: worst relative {worst:e}");
                assert!(worst <= 5e-2, "{what}: worst relative {worst:e}");
            };
            for split in [1, cpu.hp.n_layer] {
                let open = || {
                    let hip = Hip::open().unwrap();
                    hip.set_fast_matvec(true);
                    HipDeepseek2::load_split(hip, set, 64, split).unwrap()
                };
                let mut dev = open();
                for (i, &t) in toks[..37].iter().enumerate() {
                    close(&dev.forward(t).unwrap(), &want[i], "token by token");
                }
                assert!(
                    dev.kv_usage().device.is_some_and(|d| d > 0),
                    "the device attention was not on"
                );
                let saved = dev.slot_state().unwrap();
                assert_eq!(saved.pos, 37);
                let mut other = open();
                other.install_slot_state(saved).unwrap();
                for i in 37..40 {
                    close(&other.forward(toks[i]).unwrap(), &want[i], "restored");
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "continued");
                }
                let mut pre = open();
                pre.prefill(&toks[..37]).unwrap();
                for i in 37..40 {
                    close(&pre.forward(toks[i]).unwrap(), &want[i], "prefilled");
                }
                dev.truncate_to(30).unwrap();
                for i in 30..44 {
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "rolled back");
                }
            }
        });
    }
}
