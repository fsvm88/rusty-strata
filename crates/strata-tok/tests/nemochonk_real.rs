//! `tekken-num3` (ADR 0057) on the real Mistral 5 Nano vocabulary against llama.cpp's own tokenizer.
//!
//! Gated: set `STRATA_TEST_NEMOCHONK_GGUF` to the first shard of a Nano GGUF (not committed). Without the variable the test prints
//! SKIP and passes. The golden is `testdata/tokenizer/nemochonk_corpus.json`, made by `tools/oracle/gen_tekken_corpus.py` with
//! `tools/oracle/tokenize_batch.c` (vocabulary only, no special-token parsing, no BOS).
#![allow(missing_docs)]

use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/tokenizer/nemochonk_corpus.json"
);

// covers S26-R008, when the file is given
#[test]
fn ids_match_llama_cpp_on_the_nemochonk_vocabulary() {
    let Some(path) = std::env::var_os("STRATA_TEST_NEMOCHONK_GGUF") else {
        eprintln!("SKIP nemochonk_real: STRATA_TEST_NEMOCHONK_GGUF is not set");
        return;
    };
    let corpus: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(CORPUS).expect("corpus")).expect("json");
    let cases = corpus["cases"].as_array().expect("cases");
    let set = GgufSet::open(std::path::Path::new(&path)).expect("real nemochonk GGUF");
    let tok = Tokenizer::from_gguf(&set).expect("nemochonk tokenizer");
    let mut bad = Vec::new();
    for c in cases {
        let text = c["text"].as_str().expect("text");
        let want: Vec<u32> = c["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("id")).expect("id range"))
            .collect();
        let got = tok.encode(text, false).expect("encode");
        if got != want {
            bad.push(format!("{text:?}: got {got:?} want {want:?}"));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} mismatches:\n{}",
        bad.len(),
        cases.len(),
        bad[..bad.len().min(12)].join("\n")
    );
    assert!(cases.len() >= 400, "too few cases: {}", cases.len());
}
