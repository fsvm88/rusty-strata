//! `gemma4` (spec S17-R013) on a synthetic model against llama.cpp (ADR 0005). The oracle output is committed in
//! `testdata/oracle/gemma4_synth_f32.txt` with a provenance header; the GGUF it was computed on is regenerated here
//! (`common::tiny_gemma4_with` plus the keys llama.cpp's loader needs: a tokenizer) and is not committed. Its SHA-256 is in
//! the header, so the test fails if the generator changes without the fixture being regenerated (tools/oracle/README.md,
//! section 3). Nine tokens against a window of 4 exercise the sliding-window mask on three layers.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_trio::Fixture;
use common::oracle::check_logits_at;
use sha2::{Digest, Sha256};
use strata_engine::attention::KvFormat;
use strata_engine::gemma4::Gemma4;
use strata_gguf::Value;

const SEED: u64 = 3;
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/gemma4_synth_f32.txt"
);
/// Absolute tolerance on every logit (the other oracles' 1e-4).
const TOL: f32 = 1e-4;

fn oracle_gguf_bytes() -> Vec<u8> {
    let tokens = (0..common::N_VOCAB)
        .map(|i| Value::Str(format!("t{i}")))
        .collect();
    common::tiny_gemma4_with(
        SEED,
        &[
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

/// Regenerates the GGUF the oracle fixture is computed on: `STRATA_ORACLE_GGUF_OUT=/path/g4.gguf cargo test -p strata-engine
/// --test gemma4_synth_oracle -- --ignored write_oracle_gguf`.
#[test]
#[ignore = "writes the oracle input; see tools/oracle/README.md"]
fn write_oracle_gguf() {
    let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_OUT") else {
        eprintln!("SKIP: STRATA_ORACLE_GGUF_OUT not set (see tools/oracle/README.md)");
        return;
    };
    std::fs::write(out, oracle_gguf_bytes()).unwrap();
}

// covers S17-R013
#[test]
fn gemma4_matches_the_llama_cpp_oracle() {
    let fx = Fixture::parse(&std::fs::read_to_string(FIXTURE).expect("oracle fixture"));
    let bytes = oracle_gguf_bytes();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        fx.get("gguf_sha256"),
        "the synthetic gemma4 GGUF changed: regenerate testdata/oracle (tools/oracle/README.md)"
    );
    let tokens = fx.tokens();
    let want_pos: Vec<usize> = (0..tokens.len()).collect();
    check_logits_at(
        "gemma4",
        "strata-gemma4oracle",
        "synth",
        &bytes,
        &fx,
        &want_pos,
        TOL,
        |set, observe| {
            let m = Gemma4::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            for (pos, &t) in tokens.iter().enumerate() {
                observe(pos, &m.forward(&mut st, t).unwrap());
            }
        },
    );
}
