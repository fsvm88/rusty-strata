//! `granitehybrid`, `nemotron_h_moe` (spec S17-R011) and `lfm2moe` (S17-R012) on synthetic models against llama.cpp (ADR 0005). The oracle
//! outputs are committed in `testdata/oracle/{granitehybrid,nemotron_h,lfm2moe}_synth_f32.txt` with provenance headers; the GGUFs are
//! regenerated here (`common::tiny_granitehybrid_with`, `common::tiny_nemotron_h_with`, plus the keys llama.cpp's loader
//! needs: a tokenizer) and are not committed. Their SHA-256 is in the headers, so a test fails if a generator changes
//! without its fixture being regenerated (tools/oracle/README.md, section 3).
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_trio::Fixture;
use common::oracle::check_logits_at;
use sha2::{Digest, Sha256};
use strata_engine::attention::KvFormat;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::nemotron_h::NemotronH;
use strata_gguf::Value;

const SEED: u64 = 3;
const GRANITE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/granitehybrid_synth_f32.txt"
);
const LFM2: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/lfm2moe_synth_f32.txt"
);
const NEMOTRON: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/nemotron_h_synth_f32.txt"
);
/// Absolute tolerance on every logit (the other oracles' 1e-4).
const TOL: f32 = 1e-4;

fn tokenizer_meta() -> Vec<(&'static str, Value)> {
    let tokens = (0..common::N_VOCAB)
        .map(|i| Value::Str(format!("t{i}")))
        .collect();
    vec![
        ("tokenizer.ggml.model", Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Value::Str("default".into())),
        ("tokenizer.ggml.tokens", Value::Array(tokens)),
        (
            "tokenizer.ggml.merges",
            Value::Array(vec![Value::Str("t1 t2".into())]),
        ),
    ]
}

fn granite_bytes() -> Vec<u8> {
    common::tiny_granitehybrid_with(SEED, &tokenizer_meta())
}

fn lfm2_bytes() -> Vec<u8> {
    common::tiny_lfm2moe_with(SEED, &tokenizer_meta())
}

fn nemotron_bytes() -> Vec<u8> {
    common::tiny_nemotron_h_with(SEED, &tokenizer_meta())
}

/// Regenerates the oracle inputs: `STRATA_ORACLE_GGUF_GRANITE_OUT` and `STRATA_ORACLE_GGUF_NEMOTRON_OUT`.
#[test]
#[ignore = "writes the oracle input; see tools/oracle/README.md"]
fn write_oracle_gguf() {
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_GRANITE_OUT") {
        std::fs::write(out, granite_bytes()).unwrap();
    }
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_NEMOTRON_OUT") {
        std::fs::write(out, nemotron_bytes()).unwrap();
    }
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_LFM2_OUT") {
        std::fs::write(out, lfm2_bytes()).unwrap();
    }
}

fn header_check(fixture: &str, bytes: &[u8], what: &str) -> Fixture {
    let fx = Fixture::parse(&std::fs::read_to_string(fixture).expect("oracle fixture"));
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        fx.get("gguf_sha256"),
        "the synthetic {what} GGUF changed: regenerate testdata/oracle (tools/oracle/README.md)"
    );
    fx
}

// covers S17-R011
#[test]
fn granitehybrid_matches_the_llama_cpp_oracle() {
    let bytes = granite_bytes();
    let fx = header_check(GRANITE, &bytes, "granitehybrid");
    let tokens = fx.tokens();
    let want_pos: Vec<usize> = (0..tokens.len()).collect();
    check_logits_at(
        "granitehybrid",
        "strata-graniteoracle",
        "synth",
        &bytes,
        &fx,
        &want_pos,
        TOL,
        |set, observe| {
            let m = GraniteHybrid::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            for (pos, &t) in tokens.iter().enumerate() {
                observe(pos, &m.forward(&mut st, t).unwrap());
            }
        },
    );
}

// covers S17-R011
#[test]
fn nemotron_h_matches_the_llama_cpp_oracle() {
    let bytes = nemotron_bytes();
    let fx = header_check(NEMOTRON, &bytes, "nemotron_h_moe");
    let tokens = fx.tokens();
    let want_pos: Vec<usize> = (0..tokens.len()).collect();
    check_logits_at(
        "nemotron_h_moe",
        "strata-nemotronoracle",
        "synth",
        &bytes,
        &fx,
        &want_pos,
        TOL,
        |set, observe| {
            let m = NemotronH::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            for (pos, &t) in tokens.iter().enumerate() {
                observe(pos, &m.forward(&mut st, t).unwrap());
            }
        },
    );
}

// covers S17-R012
#[test]
fn lfm2moe_matches_the_llama_cpp_oracle() {
    let bytes = lfm2_bytes();
    let fx = header_check(LFM2, &bytes, "lfm2moe");
    let tokens = fx.tokens();
    let want_pos: Vec<usize> = (0..tokens.len()).collect();
    check_logits_at(
        "lfm2moe",
        "strata-lfm2oracle",
        "synth",
        &bytes,
        &fx,
        &want_pos,
        TOL,
        |set, observe| {
            let m = Lfm2Moe::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            for (pos, &t) in tokens.iter().enumerate() {
                observe(pos, &m.forward(&mut st, t).unwrap());
            }
        },
    );
}
