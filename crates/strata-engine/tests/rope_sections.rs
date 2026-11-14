//! `rope.dimension_sections` validation for the imrope models (spec S04-R021): the loader accepts the layouts that
//! llama.cpp accepts and refuses malformed ones with a typed `ModelError::Hparam`.
// covers S04-R021
#![allow(missing_docs)]
use strata_testkit as common;

use common::N_VOCAB;
use strata_engine::model::{ModelError, Qwen35Moe};
use strata_engine::model4::Qwen4Exp;
use strata_gguf::{GgufSet, Value};

fn sections(vals: Vec<Value>) -> (&'static str, Value) {
    ("rope.dimension_sections", Value::Array(vals))
}

fn ints(v: &[i32]) -> Vec<Value> {
    v.iter().map(|&x| Value::I32(x)).collect()
}

/// The GGUF `bytes` as an in-memory set.
fn open(bytes: &[u8]) -> GgufSet {
    GgufSet::from_bytes(bytes.to_vec()).unwrap()
}

/// The qwen35moe tiny model (head dimension 16) with the tokenizer llama.cpp needs and the given extra keys.
fn qwen35(extra: Vec<(&str, Value)>) -> Vec<u8> {
    let tokens = (0..N_VOCAB).map(|i| Value::Str(format!("t{i}"))).collect();
    let mut meta = extra;
    meta.push(("tokenizer.ggml.model", Value::Str("gpt2".into())));
    meta.push(("tokenizer.ggml.pre", Value::Str("default".into())));
    meta.push(("tokenizer.ggml.tokens", Value::Array(tokens)));
    meta.push((
        "tokenizer.ggml.merges",
        Value::Array(vec![Value::Str("t1 t2".into())]),
    ));
    common::tiny_model_with(3, &meta)
}

/// The Hparam message of loading qwen35moe with `rope.dimension_sections = s`.
fn qwen35_hparam_error(s: Vec<Value>) -> String {
    let set = open(&qwen35(vec![sections(s)]));
    match Qwen35Moe::load(&set) {
        Err(ModelError::Hparam(msg)) => msg,
        Err(e) => panic!("expected an Hparam error, got {e}"),
        Ok(_) => panic!("a malformed rope.dimension_sections loaded"),
    }
}

#[test]
fn qwen35moe_accepts_the_layouts_llama_cpp_accepts() {
    for s in [[2, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 2]] {
        let set = open(&qwen35(vec![sections(ints(&s))]));
        assert!(Qwen35Moe::load(&set).is_ok(), "sections {s:?} must load");
    }
}

#[test]
fn qwen35moe_refuses_malformed_sections_with_a_typed_error() {
    assert!(qwen35_hparam_error(ints(&[2, 1, 1])).contains("expected 4"));
    assert!(qwen35_hparam_error(ints(&[2, 1, 1, 0, 0])).contains("expected 4"));
    assert!(qwen35_hparam_error(ints(&[2, -1, 1, 0])).contains("negative"));
    assert!(qwen35_hparam_error(ints(&[0, 0, 0, 4])).contains("t, h or w"));
    // sum 24 > head dimension 16
    assert!(qwen35_hparam_error(ints(&[8, 8, 8, 0])).contains("head dimension"));
    // element type llama.cpp refuses (float)
    let f = vec![
        Value::F32(2.0),
        Value::F32(1.0),
        Value::F32(1.0),
        Value::F32(0.0),
    ];
    assert!(qwen35_hparam_error(f).contains("int32 or uint32"));
    // not an array
    let set = open(&qwen35(vec![("rope.dimension_sections", Value::I32(4))]));
    assert!(matches!(Qwen35Moe::load(&set), Err(ModelError::Hparam(_))));
}

#[test]
fn qwen35moe_without_the_key_still_loads() {
    // The test generators do not write the key. llama.cpp would refuse such a file: documented deviation (S04-R021).
    let set = open(&qwen35(vec![]));
    assert!(Qwen35Moe::load(&set).is_ok());
}

#[test]
fn qwen4exp_refuses_sections_above_the_head_dimension() {
    // The tiny qwen4exp model has head dimension 16; sections summing to 24 are refused.
    let set = open(&common::tiny_qwen4_with(
        3,
        &[sections(ints(&[8, 8, 8, 0]))],
    ));
    match Qwen4Exp::load(&set) {
        Err(ModelError::Hparam(msg)) => assert!(msg.contains("head dimension"), "{msg}"),
        Err(e) => panic!("expected an Hparam error, got {e}"),
        Ok(_) => panic!("sections above the head dimension loaded"),
    }
    let set = open(&common::tiny_qwen4_with(
        3,
        &[sections(ints(&[2, 1, 1, 0]))],
    ));
    assert!(Qwen4Exp::load(&set).is_ok());
}
