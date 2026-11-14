//! `deepseek4` and `deepseek41` with their matrices on the device through the matvec offload (spec S24-R008, ADR 0025): every logit
//! is bit-identical to the CPU engine's, the device really computed products, and the batched prefill and the single-token path agree.
//! Skips without a device.

#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

#[path = "common/mod.rs"]
mod hip_common;
use common::N_VOCAB;
use hip_common::{bits, skip, with_set};
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_hip::Hip;
use strata_hip::offload::HipDeepseek4x;
use strata_hip::offload::HipOffload;

// covers S24-R008
#[test]
fn deepseek4_on_the_device_is_the_cpu_engine_bit_for_bit() {
    if skip() {
        return;
    }
    let toks: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    let bytes = common::tiny_deepseek4_opts(2, &common::Deepseek4Opts::default());
    with_set("deepseek4x", &bytes, |set| {
        let cpu = Deepseek4::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        let mut dev = HipDeepseek4x::load(Hip::open().unwrap(), set, 256, 1 << 30).unwrap();
        assert_eq!(dev.device_layers(), dev.total_layers());
        // a batched prefill of the first 100 tokens, then single tokens through the device
        dev.prefill(&toks[..100]).unwrap();
        for (i, &t) in toks.iter().enumerate().skip(100) {
            let got = dev.forward(t).unwrap();
            assert_eq!(bits(&got), bits(&want[i]), "token {i}");
        }
        assert!(dev.offload().calls() > 0, "the device computed nothing");
        eprintln!(
            "deepseek4: {} matrices, {} products on the device",
            dev.offload().matrices(),
            dev.offload().calls()
        );
        assert_eq!(dev.position(), toks.len());
    });
}

// covers S24-R008
#[test]
fn deepseek41_on_the_device_is_the_cpu_engine_bit_for_bit() {
    if skip() {
        return;
    }
    let toks: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    let bytes = common::tiny_deepseek41_opts(2, &common::Deepseek41Opts::default());
    with_set("deepseek4x", &bytes, |set| {
        let cpu = Deepseek41::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        let mut dev = HipDeepseek4x::load(Hip::open().unwrap(), set, 256, 1 << 30).unwrap();
        assert!(dev.is_v41());
        dev.prefill(&toks[..100]).unwrap();
        for (i, &t) in toks.iter().enumerate().skip(100) {
            let got = dev.forward(t).unwrap();
            assert_eq!(bits(&got), bits(&want[i]), "token {i}");
        }
        assert!(dev.offload().calls() > 0, "the device computed nothing");
        eprintln!(
            "deepseek41: {} matrices, {} products on the device",
            dev.offload().matrices(),
            dev.offload().calls()
        );
    });
}

// covers S24-R008
#[test]
fn a_matrix_the_device_does_not_hold_is_computed_by_the_cpu() {
    if skip() {
        return;
    }
    // a budget too small for even one layer is refused by name; a held offload gives way when dropped
    let bytes = common::tiny_deepseek4_opts(2, &common::Deepseek4Opts::default());
    with_set("deepseek4x", &bytes, |set| {
        let e = HipDeepseek4x::load(Hip::open().unwrap(), set, 64, 1024)
            .err()
            .expect("refused");
        assert!(e.to_string().contains("fit"), "{e}");
        let cpu = Deepseek4::load(set).unwrap();
        let mut st = cpu.new_state();
        let want = cpu.forward(&mut st, 5).unwrap();
        {
            let _dev = HipDeepseek4x::load(Hip::open().unwrap(), set, 64, 1 << 30).unwrap();
        }
        // registration dropped: the CPU engine computes alone again, same bits
        let mut st2 = cpu.new_state();
        assert_eq!(bits(&cpu.forward(&mut st2, 5).unwrap()), bits(&want));
        let _ = std::any::type_name::<HipOffload>();
    });
}
