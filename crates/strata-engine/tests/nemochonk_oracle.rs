//! `nemochonk` (ADR 0057, spec S26) on a synthetic model against llama.cpp (ADR 0005). The oracle output is committed in
//! `testdata/oracle/nemochonk_synth_f32.txt` with a provenance header; the GGUF is regenerated here
//! (`common::tiny_nemochonk_with`, plus the tokenizer keys llama.cpp's loader needs) and is not committed. Its SHA-256 is in the
//! header, so a test fails if the generator changes without the fixture being regenerated (tools/oracle/README.md, section 3).
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_trio::Fixture;
use common::oracle::check_logits_at;
use sha2::{Digest, Sha256};
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::NemoChonk;
use strata_gguf::Value;

const SEED: u64 = 3;
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/nemochonk_synth_f32.txt"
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

fn bytes() -> Vec<u8> {
    common::tiny_nemochonk_with(SEED, &tokenizer_meta())
}

/// Regenerates the oracle input: `STRATA_ORACLE_GGUF_NEMOCHONK_OUT`.
#[test]
#[ignore = "writes the oracle input; see tools/oracle/README.md"]
fn write_oracle_gguf() {
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_NEMOCHONK_OUT") {
        std::fs::write(out, bytes()).unwrap();
    }
}

fn header_check(bytes: &[u8]) -> Fixture {
    let fx = Fixture::parse(&std::fs::read_to_string(FIXTURE).expect("oracle fixture"));
    assert_eq!(
        hex::encode(Sha256::digest(bytes)),
        fx.get("gguf_sha256"),
        "the synthetic nemochonk GGUF changed: regenerate testdata/oracle (tools/oracle/README.md)"
    );
    fx
}

// covers S26-R004, S26-R005, S26-R006, S26-R007 (the indexer past `top_k` too), S27-R022 (the convolution's lags in their order)
#[test]
fn nemochonk_matches_the_llama_cpp_oracle() {
    let bytes = bytes();
    let fx = header_check(&bytes);
    let tokens = fx.tokens();
    let want_pos: Vec<usize> = (0..tokens.len()).collect();
    check_logits_at(
        "nemochonk",
        "strata-nemochonkoracle",
        "synth",
        &bytes,
        &fx,
        &want_pos,
        TOL,
        |set, observe| {
            let m = NemoChonk::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            for (pos, &t) in tokens.iter().enumerate() {
                observe(pos, &m.forward(&mut st, t).unwrap());
            }
        },
    );
}
