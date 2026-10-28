//! S02-R004/R005: pre-tokenizer splits and Unicode class tables vs the reference regex engine.
#![allow(missing_docs)]

use std::path::PathBuf;

fn fixture() -> serde_json::Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tokenizer/pretok.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

// covers S02-R004
#[test]
fn splits_match_reference_regex() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 1500);
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want: Vec<&str> = c["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap())
            .collect();
        let got = strata_tok::pretokenize(text);
        assert_eq!(got, want, "text {text:?}");
    }
}

// covers S02-R005
#[test]
fn unicode_classes_match_reference_for_every_code_point() {
    let f = fixture();
    let want = u64::from_str_radix(
        f["class_digest_fnv1a"]
            .as_str()
            .unwrap()
            .trim_start_matches("0x"),
        16,
    )
    .unwrap();
    assert_eq!(strata_tok::class_digest(), want);
}

// covers S02-R004
#[test]
fn hand_checked_splits() {
    let p = strata_tok::pretokenize;
    assert_eq!(p("Hello, world!"), ["Hello", ",", " world", "!"]);
    assert_eq!(p("don't"), ["don", "'t"]);
    assert_eq!(p("1234"), ["1", "2", "3", "4"]);
    assert_eq!(
        p("a  b"),
        ["a", " ", " b"],
        "whitespace run backs off one char before a word"
    );
    assert_eq!(p("a\n\nb"), ["a", "\n\n", "b"]);
    assert_eq!(p("x \n y"), ["x", " \n", " y"]);
    assert_eq!(p(""), Vec::<&str>::new());
}
