//! S02-R042: the SentencePiece tokenizer on llama.cpp's own vocabulary file, `models/ggml-vocab-llama-spm.gguf`.
//!
//! Gated: set `STRATA_TEST_SPM_GGUF` to that file (the file is not committed; it ships with llama.cpp, MIT). Without the
//! variable the test prints SKIP and passes. The golden is `testdata/tokenizer/spm_real.json` (made by
//! `tools/oracle/gen_spm_synth.py --real`, from `tokenize_batch.c` on the same file). The file's size and sha256 are
//! checked before comparing, so the golden cannot be applied to another file silently.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

// covers S02-R042
#[test]
fn ids_match_llama_cpp_on_its_own_spm_vocabulary() {
    let Some(path) = std::env::var_os("STRATA_TEST_SPM_GGUF") else {
        eprintln!("SKIP spm_real: STRATA_TEST_SPM_GGUF is not set");
        return;
    };
    let path = PathBuf::from(path);
    let golden: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/tokenizer/spm_real.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(
        bytes.len() as u64,
        golden["provenance"]["gguf_bytes"].as_u64().unwrap(),
        "the file is not the one the golden was made from"
    );
    use sha2::{Digest, Sha256};
    let sha = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        sha,
        golden["provenance"]["gguf_sha256"].as_str().unwrap(),
        "the file is not the one the golden was made from"
    );
    let set = GgufSet::open(&path).expect("real SPM GGUF");
    let tok = Tokenizer::from_gguf(&set).expect("SPM tokenizer");
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    let mut bad = Vec::new();
    let mut n = 0usize;
    for case in golden["encode"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let checks = [
            ("p0", tok.encode(text, false).unwrap(), ids(&case["p0"])),
            ("p1", tok.encode(text, true).unwrap(), ids(&case["p1"])),
        ];
        let bos = tok
            .add_bos_id()
            .expect("the real file sets BOS, add_bos true");
        let with_bos = |v: Vec<u32>| std::iter::once(bos).chain(v).collect::<Vec<u32>>();
        let more = [
            (
                "p0a1",
                with_bos(tok.encode(text, false).unwrap()),
                ids(&case["p0a1"]),
            ),
            (
                "p1a1",
                with_bos(tok.encode(text, true).unwrap()),
                ids(&case["p1a1"]),
            ),
        ];
        for (key, got, want) in checks.into_iter().chain(more) {
            n += 1;
            if got != want {
                bad.push(format!("{key} {text:?}: got {got:?} want {want:?}"));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} mismatches:\n{}",
        bad.len(),
        bad[..bad.len().min(20)].join("\n")
    );
    assert!(n >= 400, "too few comparisons: {n}");
}
