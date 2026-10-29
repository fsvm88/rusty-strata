//! S02-R017, S02-R018, S02-R019 on the real Qwen vocabulary: llama.cpp ids (`tools/oracle/gen_pre_golden.py` ->
//! `testdata/tokenizer/pre_golden.json`, provenance inside). Gated: needs `STRATA_TEST_TOKENIZER_GGUF` set to any GGUF with
//! the Qwen (gpt2 byte-level) vocabulary, e.g. the Qwen3.6 file under strata-eval/baseline. Without it the test prints SKIP.
//! The vocabulary is read from that file, and each pre-tokenizer is built from the same tokens, merges and token types.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_gguf::{GgufSet, Value};
use strata_tok::Tokenizer;

fn strings(set: &GgufSet, key: &str) -> Vec<String> {
    match set.get(key) {
        Some(Value::Array(a)) => a
            .iter()
            .map(|v| v.as_str().expect("string array").to_owned())
            .collect(),
        _ => panic!("{key} is missing"),
    }
}

// covers S02-R017
// covers S02-R018
// covers S02-R019
#[test]
fn ids_match_llama_cpp_on_the_real_qwen_vocabulary() {
    let Some(path) = std::env::var_os("STRATA_TEST_TOKENIZER_GGUF") else {
        eprintln!("SKIP: STRATA_TEST_TOKENIZER_GGUF not set (gated golden test)");
        return;
    };
    let set = GgufSet::open(&PathBuf::from(path)).unwrap();
    let tokens = strings(&set, "tokenizer.ggml.tokens");
    let merges = strings(&set, "tokenizer.ggml.merges");
    let types = match set.get("tokenizer.ggml.token_type") {
        Some(Value::Array(a)) => Some(
            a.iter()
                .map(|v| v.as_u64().expect("token type") as i32)
                .collect::<Vec<_>>(),
        ),
        _ => None,
    };
    let f: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/tokenizer/pre_golden.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 500, "golden too small: {}", cases.len());
    let mut checked = 0usize;
    for pre in ["qwen35", "qwen2", "llama-bpe"] {
        let t = Tokenizer::new(tokens.clone(), merges.clone(), types.clone(), pre).unwrap();
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let special = c["parse_special"].as_bool().unwrap();
            let want: Vec<u32> = c["ids"][pre]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(
                t.encode(text, special).unwrap(),
                want,
                "{pre} parse_special={special} on {text:?}"
            );
            checked += 1;
        }
    }
    eprintln!(
        "golden: {checked} comparisons (3 pre-tokenizers x {} cases) matched llama.cpp",
        cases.len()
    );
}
