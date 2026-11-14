//! The dense `qwen35` (spec S17-R008, queue item Q1) on a synthetic model against llama.cpp: three gated delta-net layers
//! and one attention layer, each with a dense SwiGLU FFN of width 96 (`common::tiny_qwen35_dense_with`), F32 and Q8_0. The
//! oracle outputs are committed in `testdata/oracle/qwen35_dense_synth_{f32,q8_f32}.txt` with provenance headers; the GGUFs
//! are regenerated here (not committed) and their SHA-256 is in the headers (tools/oracle/README.md, sections 2 and 3).
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_trio::Fixture;
use common::oracle::check_logits_at;
use sha2::{Digest, Sha256};
use strata_engine::attention::KvFormat;
use strata_engine::model::Qwen35Moe;
use strata_gguf::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/qwen35_dense_synth_f32.txt"
);
const FIXTURE_Q8: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/qwen35_dense_synth_q8_f32.txt"
);
const TOL: f32 = 1e-4;
const SEED: u64 = 3;
const Q8_SEED: u64 = 55;

/// The oracle's input: the synthetic dense model plus what llama.cpp's loader needs (a tokenizer, `context_length`,
/// `rope.dimension_sections` `[2,1,1,0]`).
fn oracle_gguf_bytes(seed: u64, quantised: bool) -> Vec<u8> {
    let tokens = (0..common::N_VOCAB)
        .map(|i| Value::Str(format!("t{i}")))
        .collect();
    common::tiny_qwen35_dense_with(
        seed,
        quantised,
        &[
            ("context_length", Value::U32(256)),
            (
                "rope.dimension_sections",
                Value::Array([2, 1, 1, 0].iter().map(|&s| Value::I32(s)).collect()),
            ),
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("default".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            (
                "tokenizer.ggml.merges",
                Value::Array(vec![Value::Str("t1 t2".into())]),
            ),
        ],
    )
}

fn compare_with_llama_cpp(fixture: &str, bytes: Vec<u8>) {
    let fx = Fixture::parse(&std::fs::read_to_string(fixture).expect("oracle fixture"));
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        fx.get("gguf_sha256"),
        "the synthetic dense qwen35 GGUF changed: regenerate testdata/oracle (tools/oracle/README.md)"
    );
    let tokens = fx.tokens();
    assert_eq!(fx.rows.len(), tokens.len(), "one oracle row per token");
    let stem = std::path::Path::new(fixture)
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let want_pos: Vec<usize> = (0..tokens.len()).collect();
    check_logits_at(
        "qwen35",
        "strata-q35denseoracle",
        &stem,
        &bytes,
        &fx,
        &want_pos,
        TOL,
        |set, observe| {
            let m = Qwen35Moe::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            for (pos, &t) in tokens.iter().enumerate() {
                let got = m.forward(&mut st, t, None).unwrap();
                observe(pos, &got);
            }
        },
    );
}

/// Regenerates the oracle inputs: `STRATA_ORACLE_GGUF_OUT` (F32, seed 3) and `STRATA_ORACLE_GGUF_Q8_OUT` (Q8_0, seed 55).
#[test]
#[ignore = "writes the oracle input; see tools/oracle/README.md"]
fn write_oracle_gguf() {
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_OUT") {
        std::fs::write(out, oracle_gguf_bytes(SEED, false)).unwrap();
    }
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_Q8_OUT") {
        std::fs::write(out, oracle_gguf_bytes(Q8_SEED, true)).unwrap();
    }
}

// covers S17-R008
#[test]
fn dense_f32_logits_and_top1_match_the_llama_cpp_oracle() {
    compare_with_llama_cpp(FIXTURE, oracle_gguf_bytes(SEED, false));
}

// covers S17-R008
#[test]
fn dense_q8_0_logits_match_the_llama_cpp_oracle() {
    compare_with_llama_cpp(FIXTURE_Q8, oracle_gguf_bytes(Q8_SEED, true));
}
