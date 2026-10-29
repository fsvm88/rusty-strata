//! S02-R024: the special-token roles and the end-of-generation set of the real Qwen3.6 file, and the stop set the
//! Qwen path used before the metadata-driven derivation (ids of `<|endoftext|>` and `<|im_end|>`).
//! Gated on `STRATA_TEST_TOKENIZER_GGUF` (a path to a Qwen3.6 GGUF); prints SKIP otherwise.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_gguf::GgufSet;
use strata_tok::{SpecialTokens, Tokenizer};

fn qwen_file() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("STRATA_TEST_TOKENIZER_GGUF")?);
    p.exists().then_some(p)
}

// covers S02-R024
#[test]
fn real_qwen_stop_set_equals_the_previously_hardcoded_ids() {
    let Some(path) = qwen_file() else {
        eprintln!("SKIP: STRATA_TEST_TOKENIZER_GGUF not set or missing");
        return;
    };
    let set = GgufSet::open(&path).expect("GGUF opens");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let s = SpecialTokens::from_gguf(&set, &tok).expect("special tokens");
    // the ids the Qwen path hardcoded before: `<|endoftext|>` and `<|im_end|>`
    let hardcoded: Vec<u32> = {
        let mut v: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|t| tok.token_id(t))
            .collect();
        v.sort_unstable();
        v
    };
    assert_eq!(hardcoded, vec![248_044, 248_046]);
    assert_eq!(s.eog, hardcoded, "derived stop set");
    assert_eq!(s.eos, vec![248_046]);
    assert_eq!(s.bos, Some(248_044));
    assert_eq!(s.eot, None);
    assert_eq!(s.eom, None);
    assert!(!s.add_bos);
    assert!(s.warnings.is_empty(), "{:?}", s.warnings);
}
