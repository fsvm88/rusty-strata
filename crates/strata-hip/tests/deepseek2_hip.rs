//! Whole-model parity of the HIP `deepseek2` / `deepseek32` engine with the CPU engine (spec S24-R002, ADR 0025): every logit is
//! bit-identical, for every synthetic variant and every layer split. With no HIP device the tests skip with a note.

#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use common::{Deepseek2Opts, N_VOCAB};
use strata_engine::deepseek2::Deepseek2;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::deepseek2::HipDeepseek2;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn with_set<R>(bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("strata-hipds2-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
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
    ];
    let toks: Vec<u32> = (0..14).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for (name, opts) in &variants {
        let bytes = common::tiny_deepseek2_opts(21, opts);
        with_set(&bytes, |set| {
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
        with_set(&bytes, |set| {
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
