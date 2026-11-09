//! S02-R017 (`qwen2`) and S02-R018 (`llama-bpe`): the hand-written splitters vs the llama.cpp patterns, computed with
//! Python `regex` (`tools/oracle/gen_pretok_variants.py`, fixture `testdata/tokenizer/pretok_variants.json`). No model needed.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_tok::{pretokenize_as, registry};

fn fixture() -> serde_json::Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/tokenizer/pretok_variants.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

// covers S02-R017
// covers S02-R018
// covers S02-R047
#[test]
fn splits_match_the_llama_cpp_patterns() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 1500, "fixture too small: {}", cases.len());
    for name in ["qwen2", "llama-bpe", "gpt-4o"] {
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<&str> = c[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap())
                .collect();
            let got = pretokenize_as(name, text).unwrap();
            assert_eq!(got, want, "{name} on {text:?}");
        }
    }
}

// covers S02-R017
// covers S02-R018
// covers S02-R047
#[test]
fn registry_regex_is_the_fixture_pattern() {
    let f = fixture();
    for name in ["qwen2", "llama-bpe", "gpt-4o"] {
        let spec = registry().iter().find(|s| s.name == name).unwrap();
        assert_eq!(spec.regex, f["patterns"][name].as_str().unwrap(), "{name}");
    }
}

// covers S02-R017
// covers S02-R018
#[test]
fn hand_checked_splits_and_the_qwen2_vs_qwen35_difference() {
    // qwen2 splits every digit; llama-bpe takes digit runs of up to three
    assert_eq!(
        pretokenize_as("qwen2", "1234").unwrap(),
        ["1", "2", "3", "4"]
    );
    assert_eq!(
        pretokenize_as("llama-bpe", "1234567").unwrap(),
        ["123", "456", "7"]
    );
    // a combining mark is a letter in qwen35 but punctuation in qwen2: the two splits differ
    assert_eq!(
        pretokenize_as("qwen35", "a\u{301}b").unwrap(),
        ["a\u{301}b"]
    );
    assert_eq!(
        pretokenize_as("qwen2", "a\u{301}b").unwrap(),
        ["a", "\u{301}b"]
    );
    // contractions are ASCII case-insensitive in all three
    for name in ["qwen2", "llama-bpe"] {
        assert_eq!(
            pretokenize_as(name, "DON'T").unwrap(),
            ["DON", "'T"],
            "{name}"
        );
    }
    // the qwen35 entry of the registry agrees with the public qwen35 splitter
    let s = "mixed a\u{301} 12 \n\n x";
    assert_eq!(
        pretokenize_as("qwen35", s).unwrap(),
        strata_tok::pretokenize(s)
    );
}
