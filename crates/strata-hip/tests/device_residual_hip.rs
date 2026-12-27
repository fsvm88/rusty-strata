//! A device layer of a split engine that puts out a value that is not finite (ADR 0042): the error names that layer, the CPU
//! tail is not run on it, and the position stays where it was.
#![allow(missing_docs)]

#[path = "common/mod.rs"]
mod hip_common;

use hip_common::{fast_hip, skip, with_set};
use strata_gguf::GgufSet;
use strata_hip::deepseek2::HipDeepseek2;
use strata_hip::gemma4::HipGemma4;
use strata_hip::gptoss::HipGptOss;
use strata_hip::nemotron::HipNemotron;
use strata_hip::{Hip, HipError};
use strata_testkit::{self as common, Deepseek2Opts, GptOssOpts};

/// The file with the norm before layer 0's mixer so large that the layer overflows.
fn overflowing(mut bytes: Vec<u8>) -> Vec<u8> {
    let norm = {
        let set = GgufSet::from_bytes(bytes.clone()).unwrap();
        set.tensor_data("blk.0.attn_norm.weight").unwrap().to_vec()
    };
    let at: Vec<usize> = (0..=bytes.len() - norm.len())
        .filter(|&i| bytes[i..i + norm.len()] == norm)
        .collect();
    assert_eq!(at.len(), 1, "the tensor's bytes are found once");
    for v in bytes[at[0]..at[0] + norm.len()].as_chunks_mut::<4>().0 {
        v.copy_from_slice(&3e38f32.to_le_bytes());
    }
    bytes
}

fn names_the_layer<T: std::fmt::Debug>(what: &str, r: Result<T, HipError>) {
    let e = r.expect_err(what).to_string();
    assert!(e.contains("device layer 0"), "{what}: {e}");
}

macro_rules! check {
    ($name:expr, $bytes:expr, $open:expr) => {
        with_set($name, &overflowing($bytes), |set| {
            let mut m = $open(set);
            assert!(m.device_layers() == 1, "a split model");
            names_the_layer(concat!($name, " forward"), m.forward(1));
            assert_eq!(m.position(), 0, "{} forward", $name);
            names_the_layer(concat!($name, " prefill"), m.prefill(&[1, 2, 3]));
            assert_eq!(m.position(), 0, "{} prefill", $name);
        });
    };
}

// covers S24-R005
#[test]
fn an_overflow_in_a_device_layer_is_named_and_moves_nothing() {
    if skip() {
        return;
    }
    check!(
        "gptoss",
        common::tiny_gptoss_opts(9, &GptOssOpts::default()),
        |set| { HipGptOss::load_split(Hip::open().unwrap(), set, 64, 1).unwrap() }
    );
    check!(
        "deepseek2",
        common::tiny_deepseek2_opts(21, &Deepseek2Opts::default()),
        |set| { HipDeepseek2::load_split(Hip::open().unwrap(), set, 64, 1).unwrap() }
    );
    check!("gemma4", common::tiny_gemma4_q8(38), |set| {
        HipGemma4::load_split(fast_hip(), set, 64, 1).unwrap()
    });
    check!("nemotron", common::tiny_nemotron_h_q8(38), |set| {
        HipNemotron::load_split(fast_hip(), set, 64, 1).unwrap()
    });
}
