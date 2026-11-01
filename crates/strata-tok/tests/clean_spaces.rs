//! S02-O6: llama.cpp's `clean_up_tokenization_spaces` detokenizer passes.
//!
//! The expected bytes come from `tools/oracle/clean_spaces.c` (the `if (clean_spaces)` block of
//! `llama_vocab::impl::tokenizer_decode`, `llama-vocab.cpp` L3835-3901, copied verbatim out of the upstream checkout)
//! through `tools/oracle/gen_clean_spaces.py` -> `testdata/tokenizer/clean_spaces.json`. The cases run through the
//! public tokenizer over the 256 byte tokens: `encode` then `decode` on a `llama-bpe` tokenizer applies the passes, so
//! the comparison covers both the port and the per-type wiring. `qwen2` clears the flag in llama.cpp (L2264) and its
//! decode must return the bytes unchanged.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_tok::{Tokenizer, byte_to_char};

fn fixture() -> serde_json::Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/tokenizer/clean_spaces.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

/// The 256 single-byte tokens, no merges, the given `pre` type.
fn byte_tokenizer(pre: &str) -> Tokenizer {
    let vocab: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
    Tokenizer::new(vocab, Vec::new(), None, pre).unwrap()
}

// covers S02-O6
#[test]
fn llama_bpe_decode_cleans_spaces_like_llama_cpp() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 500, "{} cases", cases.len());
    let t = byte_tokenizer("llama-bpe");
    assert!(
        t.clean_spaces(),
        "llama-bpe keeps clean_up_tokenization_spaces"
    );
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want = c["cleaned"].as_str().unwrap();
        let ids = t.encode(text, false).unwrap();
        let got = t.decode(&ids).unwrap();
        assert_eq!(got, want, "text {text:?} ids {ids:?}");
    }
}

// covers S02-O6
#[test]
fn qwen2_decode_keeps_the_raw_bytes() {
    let f = fixture();
    let t = byte_tokenizer("qwen2");
    assert!(
        !t.clean_spaces(),
        "qwen2 clears clean_up_tokenization_spaces"
    );
    let mut cleaned_differ = 0usize;
    for c in f["cases"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let ids = t.encode(text, false).unwrap();
        assert_eq!(t.decode(&ids).unwrap(), text, "text {text:?}");
        if c["cleaned"].as_str().unwrap() != text {
            cleaned_differ += 1;
        }
    }
    assert!(
        cleaned_differ > 100,
        "the corpus must contain cases the passes change ({cleaned_differ})"
    );
}
