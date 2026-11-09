//! S02-R017, S02-R018, S02-R019: ids of the three pre-tokenizers over a tiny synthetic vocabulary, against llama.cpp
//! (`tools/oracle/gen_pre_synth.py` -> `testdata/tokenizer/pre_synth.json`). The vocabulary is built so the pre-split is
//! visible in the ids (digit runs of three under llama-bpe; `ignore_merges` on the whole-word token `xy`). No model needed.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_tok::Tokenizer;

fn fixture() -> serde_json::Value {
    let p =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tokenizer/pre_synth.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

fn strings(v: &serde_json::Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_owned())
        .collect()
}

// covers S02-R017
// covers S02-R018
// covers S02-R019
#[test]
fn ids_match_llama_cpp_for_all_three_pre_tokenizers() {
    let f = fixture();
    let tokens = strings(&f["tokens"]);
    let merges = strings(&f["merges"]);
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for pre in ["qwen35", "qwen2", "llama-bpe"] {
        let t = Tokenizer::new(tokens.clone(), merges.clone(), None, pre).unwrap();
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<u32> = c["ids"][pre]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(t.encode(text, true).unwrap(), want, "{pre} on {text:?}");
        }
    }
}

// covers S02-R018
#[test]
fn llama_bpe_digit_runs_and_ignore_merges_are_visible_in_the_ids() {
    let f = fixture();
    let tokens = strings(&f["tokens"]);
    let merges = strings(&f["merges"]);
    let llama = Tokenizer::new(tokens.clone(), merges.clone(), None, "llama-bpe").unwrap();
    let qwen2 = Tokenizer::new(tokens, merges, None, "qwen2").unwrap();
    // "12" is one pre-token under llama-bpe (merge `1 2`) but two digits under qwen2
    assert_eq!(llama.encode("12", true).unwrap(), vec![256]);
    assert_eq!(qwen2.encode("12", true).unwrap(), vec![49, 50]);
    // `xy` is a whole-word token with no merge that builds it: ignore_merges emits it under llama-bpe only
    assert_eq!(llama.encode("xy", true).unwrap(), vec![259]);
    assert_eq!(qwen2.encode("xy", true).unwrap(), vec![120, 121]);
}

// covers S02-R047
#[test]
fn gpt_4o_ids_match_llama_cpp_over_the_synthetic_vocabulary() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/tokenizer/pre_synth_gpt4o.json");
    let f: serde_json::Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
    let (tokens, merges) = (strings(&f["tokens"]), strings(&f["merges"]));
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() >= 40);
    for pre in ["gpt-4o", "qwen2"] {
        let t = Tokenizer::new(tokens.clone(), merges.clone(), None, pre).unwrap();
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<u32> = c["ids"][pre]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(t.encode(text, true).unwrap(), want, "{pre} on {text:?}");
        }
    }
    // the split is visible: `HelloWorld` is two pre-tokens under gpt-4o and one under qwen2
    let g = Tokenizer::new(tokens.clone(), merges.clone(), None, "gpt-4o").unwrap();
    let q = Tokenizer::new(tokens, merges, None, "qwen2").unwrap();
    assert_eq!(g.encode("HelloWorld", true).unwrap(), vec![260, 264]);
    assert_ne!(q.encode("HelloWorld", true).unwrap(), vec![260, 264]);
}
