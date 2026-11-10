//! Whole-model parity of the HIP `gpt-oss` engine with the CPU engine (spec S24-R005, ADR 0025): every logit is bit-identical, with F32
//! and with MXFP4 experts, at every layer split tried (the head moves to the device with the last layer). Skips without a device.

#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use common::{GptOssOpts, N_VOCAB};
use strata_engine::gptoss::GptOss;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::gptoss::HipGptOss;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn with_set<R>(bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("strata-hipgo-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

// covers S24-R005
#[test]
fn the_device_engine_is_the_cpu_engine_bit_for_bit_with_f32_and_mxfp4_experts() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    // 40 tokens cross the sliding window of the fixture, so the windowed layers drop cells
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for mxfp4 in [false, true] {
        let bytes = common::tiny_gptoss_opts(
            9,
            &GptOssOpts {
                mxfp4,
                ..GptOssOpts::default()
            },
        );
        with_set(&bytes, |set| {
            let cpu = GptOss::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let n = cpu.hp.n_layer;
            for split in [1, 2, n] {
                let mut dev = HipGptOss::load_split(Hip::open().unwrap(), set, 64, split).unwrap();
                assert_eq!(dev.device_layers(), split);
                for (i, &t) in toks.iter().enumerate() {
                    let got = dev.forward(t).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want[i]),
                        "mxfp4 {mxfp4}, split {split}, token {i}"
                    );
                }
                assert_eq!(dev.position(), toks.len());
            }
        });
    }
}

// covers S24-R011
#[test]
fn a_chunked_prefill_leaves_the_state_the_cpu_engine_would() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    // 37 tokens = chunks of 16, 16 and 5 (past the fixture's window); then single tokens must give the CPU's logits
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for mxfp4 in [false, true] {
        let bytes = common::tiny_gptoss_opts(
            9,
            &GptOssOpts {
                mxfp4,
                ..GptOssOpts::default()
            },
        );
        with_set(&bytes, |set| {
            let cpu = GptOss::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            for split in [1, 2, cpu.hp.n_layer] {
                let mut dev = HipGptOss::load_split(Hip::open().unwrap(), set, 64, split).unwrap();
                dev.prefill(&toks[..37]).unwrap();
                assert_eq!(dev.position(), 37);
                for i in 37..40 {
                    let got = dev.forward(toks[i]).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want[i]),
                        "mxfp4 {mxfp4}, split {split}, token {i}"
                    );
                }
            }
        });
    }
}
