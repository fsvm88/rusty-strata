//! S02-R048: the multi-regex pre-tokenizers (`deepseek-llm`, `deepseek-coder`, `deepseek-v3`) split exactly as llama.cpp's own
//! `unicode_regex_split` does. The golden (`testdata/tokenizer/pretok_seq.json`) is made by `tools/oracle/gen_pretok_seq.py`
//! through libllama, so the quirks of its std::regex path are in it. No model file is needed.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_tok::pretokenize_as;

fn fixture() -> serde_json::Value {
    let p =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tokenizer/pretok_seq.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

// covers S02-R048
#[test]
fn splits_equal_llama_cpp_on_the_golden_corpus() {
    let f = fixture();
    let names = f["names"].as_object().unwrap();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 10_000, "{} cases", cases.len());
    let mut bad = Vec::new();
    for c in cases {
        let name = names[c["pre"].as_str().unwrap()].as_str().unwrap();
        let text = c["text"].as_str().unwrap();
        let want: Vec<&str> = c["pieces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap())
            .collect();
        let got = pretokenize_as(name, text).unwrap();
        if got != want {
            bad.push(format!("{name} {text:?}: got {got:?}, llama.cpp {want:?}"));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} differ, first: {:#?}",
        bad.len(),
        cases.len(),
        &bad[..bad.len().min(400)]
    );
}

// covers S02-R048
#[test]
fn the_engine_quirks_are_reproduced() {
    // gaps stay one piece; digits split off first, so a digit never joins the word before it
    assert_eq!(
        pretokenize_as("deepseek-v3", "Hello, World 123456!").unwrap(),
        ["Hello", ",", " World", " ", "123", "456", "!"]
    );
    // U+001C is not whitespace for the engine's \s (C isspace), U+0085 is
    let a = pretokenize_as("deepseek-v3", "a\u{1c}b").unwrap();
    let b = pretokenize_as("deepseek-v3", "a\u{85}b").unwrap();
    assert_ne!(a, b, "{a:?} vs {b:?}");
    // the punctuation-then-letters alternative: "$abc" is one pre-token, "$ abc" is not
    assert_eq!(pretokenize_as("deepseek-v3", "$abc").unwrap(), ["$abc"]);
    // deepseek-coder: single digits; deepseek-v3: up to three
    assert_eq!(
        pretokenize_as("deepseek-coder", "a123").unwrap(),
        ["a", "1", "2", "3"]
    );
    assert_eq!(
        pretokenize_as("deepseek-v3", "a1234").unwrap(),
        ["a", "123", "4"]
    );
}

/// Every non-surrogate code point alone, after `a` and before ` 1`, for the three sets: `FILE` has lines `NAME HEXTEXT` (made by
/// `gen_pretok_seq.py --full`) and `FILE.out` the pieces llama.cpp made (regex_split_batch). Run with
/// `STRATA_TEST_PRETOK_SEQ_FULL=FILE cargo test -p strata-tok --test pretok_seq -- --ignored`.
// covers S02-R048
#[test]
#[ignore = "needs the exhaustive corpus and libllama's answers (tools/oracle/README.md)"]
fn every_code_point_matches_llama_cpp() {
    let file =
        std::env::var("STRATA_TEST_PRETOK_SEQ_FULL").expect("set STRATA_TEST_PRETOK_SEQ_FULL");
    let inp = std::fs::read_to_string(&file).unwrap();
    let out = std::fs::read_to_string(format!("{file}.out")).unwrap();
    let (mut n, mut bad) = (0usize, 0usize);
    for (l, o) in inp.lines().zip(out.lines()) {
        let (name, hex) = l.split_once(' ').unwrap();
        let bytes: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        let text = String::from_utf8(bytes).unwrap();
        let want: Vec<String> = o
            .split(' ')
            .filter(|h| !h.is_empty())
            .map(|h| {
                String::from_utf8(
                    (0..h.len() / 2)
                        .map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap())
                        .collect(),
                )
                .unwrap()
            })
            .collect();
        let pre = match name {
            "llm" => "deepseek-llm",
            "coder" => "deepseek-coder",
            _ => "deepseek-v3",
        };
        let got = pretokenize_as(pre, &text).unwrap();
        n += 1;
        if got != want {
            bad += 1;
            if bad <= 10 {
                eprintln!("{pre} {text:?}: got {got:?}, llama.cpp {want:?}");
            }
        }
    }
    assert_eq!(bad, 0, "{bad} of {n} differ");
    eprintln!("S02-R048: {n} cases equal");
}

// covers S02-R048
#[test]
fn joyai_llm_is_the_deepseek_v3_list() {
    for t in [
        "Hello, World 123456!",
        "a\u{1c}b",
        "$abc",
        "x  \n\n y",
        "日本語のテキスト 12",
    ] {
        assert_eq!(
            pretokenize_as("joyai-llm", t).unwrap(),
            pretokenize_as("deepseek-v3", t).unwrap(),
            "{t:?}"
        );
    }
}
