//! S02-R053: the real Qwen4-35B-A3B vocabulary (`tokenizer.ggml.pre = qwen4`) against llama.cpp.
//!
//! The golden ids in `testdata/tokenizer/qwen4_golden.json` were produced by `llama-tokenize` (llama.cpp 8b8de44, after
//! #33626) on a vocab-only GGUF copied from the unsloth `UD-Q4_K_M` shard 1 (KV section only, no tensors). The 371 texts are the
//! unique texts of `corpus.json`. Needs `STRATA_QWEN4_VOCAB` (a GGUF with the tokenizer keys), else
//! `$STRATA_TEST_MODELS/qwen4-35b-a3b/qwen4_vocab.gguf`; skips when neither exists.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

fn vocab() -> Option<Tokenizer> {
    let p = match std::env::var_os("STRATA_QWEN4_VOCAB") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(std::env::var_os("STRATA_TEST_MODELS")?)
            .join("qwen4-35b-a3b/qwen4_vocab.gguf"),
    };
    if !p.exists() {
        return None;
    }
    Some(Tokenizer::from_gguf(&GgufSet::open(&p).unwrap()).unwrap())
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

// covers S02-R053
#[test]
fn qwen4_vocabulary_matches_llama_cpp() {
    let Some(t) = vocab() else {
        eprintln!("SKIP: no Qwen4 vocabulary (STRATA_QWEN4_VOCAB / STRATA_TEST_MODELS)");
        return;
    };
    assert_eq!(t.vocab_size(), 248_320);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/tokenizer/qwen4_golden.json");
    let f: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 300, "golden too small: {}", cases.len());
    let mut bad = Vec::new();
    for c in cases {
        let text = c["text"].as_str().unwrap();
        for (flag, key) in [(false, "plain"), (true, "special")] {
            let want = ids(&c[key]);
            let got = t.encode(text, flag).unwrap();
            if got != want {
                bad.push(format!(
                    "{text:?} special={flag}: got {got:?} want {want:?}"
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} comparisons differ, first: {:?}",
        bad.len(),
        cases.len() * 2,
        &bad[..bad.len().min(3)]
    );
}
