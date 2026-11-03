//! S02-O9: overlapping special literals, against llama.cpp's own splits. The goldens are
//! `testdata/tokenizer/overlap/overlap.json` (written by `tools/oracle/gen_overlap_literal.py` with the built
//! `tokenize_batch` oracle, `parse_special` = 1, `add_special` = 0). Each case is a byte-level BPE vocabulary (`qwen2`)
//! whose specials overlap: the pair `PQRST`/`STUVW` in both id orders, with 3, 16, 17, 30 or 64 other specials (the
//! sort of llama.cpp's special cache is an insertion sort up to 16 elements and an introsort past it), and the mixed
//! lengths `ab`/`bcde`.

use std::path::Path;

use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

/// Checks one golden directory (`testdata/tokenizer/<sub>`); returns the number of checks and the failures.
fn check(sub: &str) -> (usize, Vec<String>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/tokenizer")
        .join(sub);
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("overlap.json")).expect("the overlap goldens"),
    )
    .expect("valid JSON");
    let mut checked = 0usize;
    let mut failures = Vec::new();
    for case in doc["cases"].as_array().expect("cases") {
        let file = case["file"].as_str().expect("file");
        let set = GgufSet::open(&dir.join(file)).expect("the case's GGUF");
        let tok = Tokenizer::from_gguf(&set).expect("its tokenizer");
        for t in case["texts"].as_array().expect("texts") {
            let text = t["text"].as_str().expect("text");
            let want: Vec<u32> = t["ids"]
                .as_array()
                .expect("ids")
                .iter()
                .map(|v| v.as_u64().expect("id") as u32)
                .collect();
            let got = tok.encode(text, true).expect("encode");
            checked += 1;
            if got != want {
                failures.push(format!(
                    "{sub}/{file} {text:?}: llama.cpp {want:?}, strata {got:?}"
                ));
            }
        }
    }
    (checked, failures)
}

// covers S02-R029
#[test]
fn overlapping_bpe_specials_split_as_llama_cpp_splits_them() {
    let (checked, failures) = check("overlap");
    assert!(checked >= 60, "the goldens are present ({checked} checks)");
    assert!(
        failures.is_empty(),
        "{} of {checked} differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

// covers S02-R029
#[test]
fn overlapping_spm_specials_split_as_llama_cpp_splits_them() {
    let (checked, failures) = check("overlap_spm");
    assert!(checked >= 60, "the goldens are present ({checked} checks)");
    assert!(
        failures.is_empty(),
        "{} of {checked} differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
