//! S02-R046: the `gpt2` BPE tokenizer with the `llama-bpe` pre-tokenizer on llama.cpp's own vocabulary file,
//! `models/ggml-vocab-llama-bpe.gguf` (the Llama-3 vocabulary, vocabulary only).
//!
//! Gated: set `STRATA_TEST_LLAMA_BPE_GGUF` to that file (not committed; it ships with llama.cpp, MIT). Without the
//! variable the test prints SKIP and passes. The golden is llama.cpp's own: the file's neighbours
//! `<file>.inp` (cases split by a `__ggml_vocab_test__` line) and `<file>.out` (one line of token ids per case, made by
//! llama.cpp's `test-tokenizer-0` with no special-token parsing and no BOS). The same test runs on llama.cpp's
//! `qwen2` and `qwen35` vocabulary files.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

// covers S02-R046
#[test]
fn ids_match_llama_cpp_on_its_own_llama_bpe_vocabulary() {
    let Some(path) = std::env::var_os("STRATA_TEST_LLAMA_BPE_GGUF") else {
        eprintln!("SKIP bpe_llama_real: STRATA_TEST_LLAMA_BPE_GGUF is not set");
        return;
    };
    let path = PathBuf::from(path);
    let side = |ext: &str| {
        let mut p = path.clone().into_os_string();
        p.push(ext);
        std::fs::read_to_string(PathBuf::from(p))
            .expect("llama.cpp ships .inp and .out next to the vocabulary")
    };
    let inp = side(".inp");
    let out = side(".out");
    let cases: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
    let mut lines: Vec<&str> = out.split('\n').collect();
    if lines.len() == cases.len() + 1 && lines.last() == Some(&"") {
        lines.pop();
    }
    assert_eq!(
        cases.len(),
        lines.len(),
        "cases and golden lines differ in number"
    );
    let set = GgufSet::open(&path).expect("real llama-bpe GGUF");
    let tok = Tokenizer::from_gguf(&set).expect("llama-bpe tokenizer");
    let mut bad = Vec::new();
    for (text, line) in cases.iter().zip(&lines) {
        let want: Vec<u32> = line
            .split_whitespace()
            .map(|t| t.parse().expect("ids"))
            .collect();
        let got = tok.encode(text, false).unwrap();
        if got != want {
            bad.push(format!("{text:?}: got {got:?} want {want:?}"));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} mismatches:\n{}",
        bad.len(),
        cases.len(),
        bad[..bad.len().min(10)].join("\n")
    );
    assert!(cases.len() >= 40, "too few cases: {}", cases.len());
}
