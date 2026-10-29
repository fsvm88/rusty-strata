//! S02-R025..R037, R041, R045: the SentencePiece tokenizer against llama.cpp on the synthetic vocabulary
//! (`testdata/tokenizer/spm_synth.gguf`, `spm_synth_nopref.gguf`; goldens `spm_synth.json`, made by
//! `tools/oracle/gen_spm_synth.py` from `tokenize_batch.c` and `detokenize_batch.c`). No model needed.
//!
//! Every golden is compared id for id (encode) and byte for byte (decode, before UTF-8 replacement). The explicit tests
//! below name the rules that the synthetic vocabulary was built to show, so a regression says which rule broke.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_gguf::GgufSet;
use strata_tok::{Detokenizer, TokError, Tokenizer};

fn testdata(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/tokenizer")
        .join(name)
}

fn fixture() -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(testdata("spm_synth.json")).unwrap()).unwrap()
}

fn tokenizer(file: &str) -> Tokenizer {
    let set = GgufSet::open(&testdata(file)).expect("synthetic SPM GGUF");
    Tokenizer::from_gguf(&set).expect("SPM tokenizer")
}

fn ids_of(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn id(tok: &Tokenizer, text: &str) -> u32 {
    tok.token_id(text)
        .unwrap_or_else(|| panic!("token {text:?} missing from the fixture vocabulary"))
}

/// The token texts of a sequence, for readable assertions.
fn pieces(tok: &Tokenizer, ids: &[u32]) -> Vec<String> {
    ids.iter()
        .map(|&i| tok.token_text(i).unwrap().to_owned())
        .collect()
}

// covers S02-R025
// covers S02-R026
// covers S02-R027
// covers S02-R028
// covers S02-R029
// covers S02-R030
// covers S02-R031
// covers S02-R032
// covers S02-R033
// covers S02-R034
// covers S02-R035
// covers S02-R036
// covers S02-R041
// covers S02-R045
#[test]
fn encode_and_decode_match_llama_cpp_on_the_synthetic_vocabulary() {
    let f = fixture();
    let mut checked = [0usize; 2];
    let mut mismatches = Vec::new();
    for case in f["encode"].as_array().unwrap() {
        let file = case["file"].as_str().unwrap();
        let tok = tokenizer(file);
        let text = case["text"].as_str().unwrap();
        let k = usize::from(file != "spm_synth.gguf");
        let mut check = |key: &str, got: Vec<u32>, expect: Vec<u32>| {
            checked[k] += 1;
            if got != expect {
                mismatches.push(format!(
                    "{file} {key} {text:?}: got {got:?} want {expect:?}"
                ));
            }
        };
        check("p0", tok.encode(text, false).unwrap(), ids_of(&case["p0"]));
        check("p1", tok.encode(text, true).unwrap(), ids_of(&case["p1"]));
        if let Some(a1) = case.get("p0a1") {
            let bos = tok.add_bos_id().expect("the fixture sets BOS and add_bos");
            let mut with_bos = vec![bos];
            with_bos.extend(tok.encode(text, false).unwrap());
            check("p0a1", with_bos, ids_of(a1));
            let mut with_bos = vec![bos];
            with_bos.extend(tok.encode(text, true).unwrap());
            check("p1a1", with_bos, ids_of(&case["p1a1"]));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{}",
        mismatches.len(),
        mismatches[..mismatches.len().min(20)].join("\n")
    );
    assert!(
        checked[0] > 500 && checked[1] > 500,
        "too few comparisons: {checked:?}"
    );

    let mut decode_mismatches = Vec::new();
    let mut n_decode = 0usize;
    for case in f["decode"].as_array().unwrap() {
        let file = case["file"].as_str().unwrap();
        let tok = tokenizer(file);
        let ids = ids_of(&case["ids"]);
        let want = case["hex"].as_str().unwrap();
        let got = hex(&tok.decode_bytes(&ids).unwrap());
        n_decode += 1;
        if got != want {
            decode_mismatches.push(format!("{file} {ids:?}: got {got} want {want}"));
        }
    }
    assert!(
        decode_mismatches.is_empty(),
        "{:?}",
        &decode_mismatches[..decode_mismatches.len().min(20)]
    );
    assert!(n_decode > 400, "too few decode cases: {n_decode}");
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// covers S02-R034
// covers S02-R035
// covers S02-R037
#[test]
fn streaming_output_is_the_decode_without_the_leading_space_rule() {
    let tok = tokenizer("spm_synth.gguf");
    let f = fixture();
    for case in f["decode"].as_array().unwrap() {
        if case["file"] != "spm_synth.gguf" {
            continue;
        }
        let ids = ids_of(&case["ids"]);
        let mut d = Detokenizer::default();
        let mut streamed = String::new();
        for &i in &ids {
            streamed.push_str(&d.push(&tok, i).unwrap());
        }
        streamed.push_str(&d.finish());
        // the same bytes as decode, but with the first-token strip not applied (S02-R037)
        let mut raw = Vec::new();
        for &i in &ids {
            raw.extend_from_slice(&tok.token_bytes(i).unwrap());
        }
        assert_eq!(streamed, String::from_utf8_lossy(&raw), "ids {ids:?}");
    }
}

// covers S02-R030
// covers S02-R041
#[test]
fn equal_scores_merge_leftmost_first() {
    // without the prefix space, `abc` has `ab` (-10) and `bc` (-10) at the same score: the leftmost pair goes first
    let tok = tokenizer("spm_synth_nopref.gguf");
    let got = pieces(&tok, &tok.encode("abc", false).unwrap());
    assert_eq!(got, ["ab", "c"]);
}

// covers S02-R030
// covers S02-R041
#[test]
fn negative_zero_equals_zero_in_the_queue_order() {
    // `uv` has score -0.0 and `vw` has 0.0: C compares them equal, so the leftmost (`uv`) merges first
    let tok = tokenizer("spm_synth_nopref.gguf");
    assert_eq!(
        pieces(&tok, &tok.encode("uvw", false).unwrap()),
        ["uv", "w"]
    );
}

// covers S02-R030
#[test]
fn higher_score_wins_over_position() {
    // `\u{2581}a` (-4.5) is a candidate before `ab` (-10): the prefix space and `a` merge first
    let tok = tokenizer("spm_synth.gguf");
    assert_eq!(
        pieces(&tok, &tok.encode("abc", true).unwrap()),
        ["\u{2581}a", "bc"]
    );
}

// covers S02-R029
#[test]
fn longer_literal_wins_over_an_earlier_overlapping_one() {
    // `wx` and `xyz` are USER_DEFINED. llama.cpp splits on `xyz` first (longest), so `w` stays raw
    let tok = tokenizer("spm_synth_nopref.gguf");
    let got = tok.encode("wxyz", false).unwrap();
    assert_eq!(pieces(&tok, &got), ["w", "xyz"]);
}

// covers S02-R030
// covers S02-R029
#[test]
fn plain_text_forms_a_control_token_by_merging() {
    // `</` (-2) and `s>` (-2) merge into `</s>`, which is a CONTROL token: id 2 with parse_special off too (S02-R030)
    let tok = tokenizer("spm_synth.gguf");
    let off = tok.encode("</s>", false).unwrap();
    assert_eq!(off, [id(&tok, "\u{2581}"), id(&tok, "</s>")]);
    let on = tok.encode("</s>", true).unwrap();
    assert_eq!(on, [id(&tok, "</s>")]);
}

// covers S02-R028
#[test]
fn prefix_space_follows_a_special_token() {
    let tok = tokenizer("spm_synth.gguf");
    let got = tok.encode("<s>a", true).unwrap();
    assert_eq!(got, [id(&tok, "<s>"), id(&tok, "\u{2581}a")]);
    // the start of the text gets the prefix too
    assert_eq!(tok.encode("a", true).unwrap(), [id(&tok, "\u{2581}a")]);
}

// covers S02-R026
#[test]
fn no_prefix_space_when_the_flag_is_false() {
    let tok = tokenizer("spm_synth_nopref.gguf");
    assert_eq!(pieces(&tok, &tok.encode("a", false).unwrap()), ["a"]);
}

// covers S02-R029
#[test]
fn user_defined_matches_without_parse_special_but_control_does_not() {
    let tok = tokenizer("spm_synth_nopref.gguf");
    assert_eq!(
        tok.encode("<|user|>", false).unwrap(),
        [id(&tok, "<|user|>")]
    );
    // `<|sys|>` is CONTROL: without parse_special it is ordinary text (pieces of its characters)
    let raw = tok.encode("<|sys|>", false).unwrap();
    assert!(
        raw.len() > 1 && !raw.contains(&id(&tok, "<|sys|>")),
        "{:?}",
        pieces(&tok, &raw)
    );
    assert_eq!(tok.encode("<|sys|>", true).unwrap(), [id(&tok, "<|sys|>")]);
}

// covers S02-R032
#[test]
fn empty_text_has_no_tokens() {
    let tok = tokenizer("spm_synth.gguf");
    assert!(tok.encode("", false).unwrap().is_empty());
    assert!(tok.encode("", true).unwrap().is_empty());
}

// covers S02-R033
#[test]
fn encode_adds_no_bos_and_the_bos_id_is_the_metadata_one() {
    let tok = tokenizer("spm_synth.gguf");
    assert_eq!(tok.add_bos_id(), Some(1));
    assert_eq!(tok.bos_id(), Some(1));
    assert!(!tok.encode("a", true).unwrap().contains(&1));
}

// covers S02-R035
#[test]
fn first_space_byte_is_stripped_and_an_unused_first_token_is_not() {
    let tok = tokenizer("spm_synth.gguf");
    let sp = id(&tok, "<0x20>");
    assert_eq!(tok.decode(&[sp, id(&tok, "a")]).unwrap(), "a");
    assert_eq!(tok.decode(&[sp, sp, id(&tok, "a")]).unwrap(), " a");
    // UNUSED contributes nothing, and the next piece then keeps its space (remove_space is cleared after token 0)
    let unused = id(&tok, "<unused1>");
    assert_eq!(tok.decode(&[unused, id(&tok, "\u{2581}a")]).unwrap(), " a");
}

// covers S02-R034
#[test]
fn every_token_type_has_its_piece() {
    let tok = tokenizer("spm_synth.gguf");
    assert_eq!(tok.decode(&[id(&tok, "<unk>")]).unwrap(), "<unk>");
    assert_eq!(tok.decode(&[id(&tok, "<s>")]).unwrap(), "<s>");
    assert_eq!(tok.decode(&[id(&tok, "<|user|>")]).unwrap(), "<|user|>");
    assert_eq!(tok.decode(&[id(&tok, "<unused2>")]).unwrap(), "");
    assert_eq!(
        tok.decode_bytes(&[id(&tok, "<0xC3>"), id(&tok, "<0xA9>")])
            .unwrap(),
        "é".as_bytes()
    );
}

// covers S02-R036
#[test]
fn decode_keeps_specials_and_is_lossy_only_at_the_end() {
    let tok = tokenizer("spm_synth.gguf");
    // a lone lead byte is raw in decode_bytes and U+FFFD in decode
    let lead = [id(&tok, "<0xE4>")];
    assert_eq!(tok.decode_bytes(&lead).unwrap(), [0xE4]);
    assert_eq!(tok.decode(&lead).unwrap(), "\u{FFFD}");
}

// covers S02-R038
#[test]
fn round_trip_on_the_corpus_without_specials() {
    let tok = tokenizer("spm_synth.gguf");
    for s in [
        "the cat",
        "  two  leading",
        "tab\there",
        "new\nline",
        "\u{e9}t\u{e9}",
        "\u{4e2d}\u{6587}",
        "\u{1F600} smile",
        "e\u{301}",
        "pqr pq",
        "x  ",
    ] {
        let ids = tok.encode(s, true).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), s, "ids {ids:?}");
    }
}

// covers S02-R038
#[test]
fn a_special_is_followed_by_one_extra_space_after_the_round_trip() {
    // the normalisation of S02-R038: the text after a special gains one leading space (S02-R028)
    let tok = tokenizer("spm_synth.gguf");
    let ids = tok.encode("<s>a", true).unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), "<s> a");
}

// covers S02-R031
#[test]
fn a_character_with_no_fallback_is_a_typed_error() {
    let tok = Tokenizer::new_spm(
        vec!["\u{2581}".into(), "a".into()],
        vec![-1.0, -1.0],
        None,
        true,
    )
    .unwrap();
    let e = tok.encode("\u{e9}", false).unwrap_err();
    assert!(matches!(e, TokError::NoByteFallback(0xC3)), "{e:?}");
    // a one-byte token stands in for a missing <0xHH>: `▁` (id 0) then `a` (id 1, through the one-byte token)
    assert_eq!(tok.encode("a", false).unwrap(), [0, 1]);
}

// covers S02-R025
#[test]
fn score_count_and_finiteness_are_checked() {
    let e = Tokenizer::new_spm(vec!["a".into()], vec![], None, true).unwrap_err();
    assert!(matches!(e, TokError::BadKey { .. }), "{e:?}");
    let e = Tokenizer::new_spm(vec!["a".into()], vec![f32::NAN], None, true).unwrap_err();
    assert!(matches!(e, TokError::NonFiniteScore(0)), "{e:?}");
}

// covers S02-R034
#[test]
fn a_byte_token_with_bad_text_is_a_typed_error() {
    let tok = Tokenizer::new_spm(vec!["<0x4Z>".into()], vec![0.0], Some(vec![6]), true).unwrap();
    assert!(matches!(tok.token_bytes(0), Err(TokError::BadByteToken(0))));
}

// covers S02-R040
#[test]
fn spm_special_metadata_defaults_and_ids() {
    let set = GgufSet::open(&testdata("spm_synth.gguf")).expect("synthetic SPM GGUF");
    let tok = Tokenizer::from_gguf(&set).expect("SPM tokenizer");
    let s = strata_tok::SpecialTokens::from_gguf(&set, &tok).expect("special tokens");
    // add_bos_token is absent in this file: true for SPM (S02-R040)
    assert!(s.add_bos);
    assert_eq!(s.bos, Some(1));
    assert_eq!(s.eos, vec![2]);
    assert!(s.is_eog(2), "the EOS id ends generation");
}

// covers S02-R045
#[test]
fn a_literal_inside_a_plain_span_stays_text() {
    let tok = tokenizer("spm_synth_nopref.gguf");
    // `<|user|>` (USER_DEFINED, always matched) starts at 0; the plain span covers its first byte, so it is not split
    let plain = [(0usize, 1usize)];
    let got = tok.encode_with_plain("<|user|>", false, &plain).unwrap();
    assert!(
        !got.contains(&id(&tok, "<|user|>")),
        "{:?}",
        pieces(&tok, &got)
    );
    // without the span the same text is the special token
    assert_eq!(
        tok.encode_with_plain("<|user|>", false, &[]).unwrap(),
        [id(&tok, "<|user|>")]
    );
}
