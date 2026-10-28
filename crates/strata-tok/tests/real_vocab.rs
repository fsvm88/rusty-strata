//! S02 against the real Swift vocabulary and the cross-checked corpus (needs STRATA_TEST_MODELS).
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

fn swift() -> Option<Tokenizer> {
    let root = std::env::var_os("STRATA_TEST_MODELS")?;
    let p = PathBuf::from(root)
        .join("swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf");
    if !p.exists() {
        return None;
    }
    let set = GgufSet::open(&p).unwrap();
    Some(Tokenizer::from_gguf(&set).unwrap())
}

// covers S02-R001
// covers S02-R007
// covers S02-R012
#[test]
fn corpus_matches_reference_and_llama_cpp() {
    let Some(t) = swift() else {
        eprintln!("SKIP: STRATA_TEST_MODELS not set or Swift pack missing");
        return;
    };
    assert_eq!(t.vocab_size(), 248_320);
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tokenizer/corpus.json");
    let f: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 400, "corpus too small: {}", cases.len());
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let special = c["parse_special"].as_bool().unwrap();
        let want: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let got = t.encode(text, special).unwrap();
        assert_eq!(got, want, "text {text:?} special={special}");
        if !special {
            assert_eq!(t.decode(&got).unwrap(), text, "round trip");
        }
    }
}
