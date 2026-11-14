//! S11-R012: a NaN in the weights stops the request with an error naming the layer; it never becomes garbage text
//! or a panic.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::attention::KvFormat;
use strata_engine::model::{ModelError, Qwen35Moe};
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

const PROMPT: [u32; 5] = [5, 17, 3, 90, 41];

fn open(bytes: &[u8], tag: &str) -> (GgufSet, std::path::PathBuf) {
    let path = std::env::temp_dir().join(format!("strata-nan-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    (GgufSet::open(&path).unwrap(), path)
}

fn named(e: Result<Vec<f32>, ModelError>) -> (usize, &'static str) {
    match e {
        Err(ModelError::NonFinite { layer, what }) => (layer, what),
        other => panic!("expected a non-finite error, got {other:?}"),
    }
}

// covers S11-R012
#[test]
fn qwen35moe_names_the_layer_where_garbage_began() {
    // layer 0 is clean; the NaN is in layer 2's mixer input weights
    let (set, path) = open(
        &common::tiny_model_poisoned(3, "blk.2.attn_qkv.weight"),
        "q35",
    );
    let m = Qwen35Moe::load(&set).unwrap();
    let (layer, what) = named(m.forward(&mut m.new_state(), PROMPT[0], None));
    assert_eq!((layer, what), (2, "attention output"));
    let (layer, _) = named(m.forward_batch(&mut m.new_state(), &PROMPT));
    assert_eq!(layer, 2, "the batch path guards too");
    let (layer, _) = named(m.forward_batch_all(&mut m.new_state(), &PROMPT));
    assert_eq!(layer, 2);
    // the message says what to do
    let msg = m
        .forward(&mut m.new_state(), 1, None)
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("layer 2") && msg.contains("request was stopped"),
        "{msg}"
    );
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
    // a NaN in the output head reaches only the logits
    let (set, path) = open(&common::tiny_model_poisoned(3, "output.weight"), "q35head");
    let m = Qwen35Moe::load(&set).unwrap();
    let (layer, what) = named(m.forward(&mut m.new_state(), 1, None));
    assert_eq!((layer, what), (m.hp.n_layer, "logits"));
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S11-R012
#[test]
fn a_poisoned_value_is_caught_with_every_kv_format() {
    // layer 3 has separate k/v projections in the tiny model: only the value carries the NaN, so an f32 cache catches it
    // directly while a quantised cache must not round it to a finite zero (the row's scale is poisoned instead)
    let (set, path) = open(
        &common::tiny_model_poisoned(4, "blk.3.attn_v.weight"),
        "kvfmt",
    );
    let m = Qwen35Moe::load(&set).unwrap();
    for format in [
        KvFormat::F32,
        KvFormat::F16,
        KvFormat::Int8,
        KvFormat::Q4,
        KvFormat::K8V4,
    ] {
        let (layer, what) = named(m.forward(&mut m.new_state_with(format), PROMPT[0], None));
        assert_eq!((layer, what), (3, "attention output"), "{format:?}");
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S11-R012
#[test]
fn qwen4exp_guards_both_paths_too() {
    let (set, path) = open(
        &common::tiny_qwen4_poisoned(5, "blk.1.ssm_out.weight"),
        "q4",
    );
    let m = Qwen4Exp::load(&set).unwrap();
    assert_eq!(named(m.forward(&mut m.new_state(), PROMPT[0], None)).0, 1);
    assert_eq!(named(m.forward_batch(&mut m.new_state(), &PROMPT)).0, 1);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S11-R012
#[test]
fn healthy_models_never_trip_the_guard() {
    let (set, path) = open(&common::tiny_model_bytes(3, false), "ok");
    let m = Qwen35Moe::load(&set).unwrap();
    assert!(m.forward_batch(&mut m.new_state(), &PROMPT).is_ok());
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}
