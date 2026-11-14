//! S02-R052: the `gemma4` tokenizer model (BPE over raw characters, `▁` for spaces, `<0xXX>` byte fallback) on a small
//! hand-built vocabulary. The llama.cpp comparison on the real vocabulary is `bpe_llama_real.rs` (gated by
//! `STRATA_TEST_LLAMA_BPE_GGUF`; 416 cases agreed on the Gemma 4 26B-A4B vocabulary).
#![allow(missing_docs)]

use strata_tok::Tokenizer;

const BYTE: i32 = 6;
const CONTROL: i32 = 3;

/// `<bos>`, `▁`, letters, a few merged pieces, newline runs and the byte tokens of `é`, `b` and `c`.
fn tok() -> Tokenizer {
    let mut tokens = vec!["<bos>", "▁", "a", "b", "c", "ab", "▁ab", "\n", "\n\n"];
    let mut types = vec![CONTROL, 1, 1, 1, 1, 1, 1, 1, 1];
    for b in [0xC3u8, 0xA9, 0x62, 0x63] {
        tokens.push(Box::leak(format!("<0x{b:02X}>").into_boxed_str()));
        types.push(BYTE);
    }
    let merges = ["a b", "▁ ab", "b c"].map(str::to_owned).to_vec();
    Tokenizer::new_gemma4(
        tokens.into_iter().map(str::to_owned).collect(),
        merges,
        Some(types),
    )
    .unwrap()
}

fn enc(t: &Tokenizer, s: &str) -> Vec<String> {
    t.encode(s, false)
        .unwrap()
        .iter()
        .map(|&i| t.token_text(i).unwrap().to_owned())
        .collect()
}

// covers S02-R052
#[test]
fn merges_run_on_the_texts_with_spaces_as_blocks() {
    let t = tok();
    assert_eq!(enc(&t, "ab"), ["ab"]);
    assert_eq!(enc(&t, " ab"), ["▁ab"]);
    assert_eq!(enc(&t, "a b"), ["a", "▁", "b"]);
}

// covers S02-R052
#[test]
fn a_symbol_that_is_no_token_falls_back_to_byte_tokens() {
    let t = tok();
    // `é` is no token: its two bytes; `bc` merges (rank 2) but "bc" is no token: the bytes of `b` and `c`
    assert_eq!(enc(&t, "cé"), ["c", "<0xC3>", "<0xA9>"]);
    assert_eq!(enc(&t, "bc"), ["<0x62>", "<0x63>"]);
}

// covers S02-R052
#[test]
fn newline_runs_split_off_and_a_run_in_the_vocabulary_stays_whole() {
    let t = tok();
    assert_eq!(enc(&t, "a\n\nb"), ["a", "\n\n", "b"]);
    assert_eq!(enc(&t, "a\n\n\nb"), ["a", "\n", "\n", "\n", "b"]);
}

// covers S02-R052
#[test]
fn decode_turns_blocks_to_spaces_and_byte_tokens_to_bytes() {
    let t = tok();
    let ids = t.encode(" ab cé", false).unwrap();
    assert_eq!(t.decode(&ids).unwrap(), " ab cé");
    assert!(t.add_bos_id().is_none(), "no BOS id without the metadata");
    let bos = t.token_id("<bos>").unwrap();
    assert_eq!(t.encode("<bos>ab", true).unwrap()[0], bos);
}

// covers S02-R052
#[test]
fn decode_runs_llama_cpps_space_cleanup() {
    // Gemma 4 is a BPE type with the default clean_up_tokenization_spaces; `" ."` must become `"."` (llama.cpp)
    let t = Tokenizer::new_gemma4(
        vec!["a".into(), "▁".into(), ".".into(), ",".into()],
        Vec::new(),
        Some(vec![1, 1, 1, 1]),
    )
    .unwrap();
    assert!(t.clean_spaces(), "the gemma4 type keeps the BPE default");
    let ids = t.encode("a .", false).unwrap();
    assert_eq!(t.decode(&ids).unwrap(), "a.");
    let ids = t.encode("a ,", false).unwrap();
    assert_eq!(t.decode(&ids).unwrap(), "a,");
}

// covers S02-R052
#[test]
fn a_token_piece_follows_the_bpe_type_rules() {
    // control/user-defined: raw text (no ▁ unescaping); unused/undefined: nothing; byte: the byte; normal: ▁ as a space
    let t = Tokenizer::new_gemma4(
        vec![
            "<unused0>".into(),
            "<ctrl>".into(),
            "<|u|>".into(),
            "<0x41>".into(),
            "▁x".into(),
            "<undef>".into(),
        ],
        Vec::new(),
        Some(vec![5, 3, 4, 6, 1, 0]),
    )
    .unwrap();
    assert_eq!(t.token_bytes(0).unwrap().as_ref(), b"");
    assert_eq!(t.token_bytes(1).unwrap().as_ref(), b"<ctrl>");
    assert_eq!(t.token_bytes(2).unwrap().as_ref(), b"<|u|>");
    assert_eq!(t.token_bytes(3).unwrap().as_ref(), b"A");
    assert_eq!(t.token_bytes(4).unwrap().as_ref(), b" x");
    assert_eq!(t.token_bytes(5).unwrap().as_ref(), b"");
}

// covers S02-R052
#[test]
fn a_merge_without_a_separator_is_refused() {
    let r = Tokenizer::new_gemma4(vec!["a".into()], vec!["ab".into()], None);
    assert!(r.is_err());
}

// covers S02-R052
#[test]
fn a_malformed_byte_token_is_its_text_not_a_short_hex_byte() {
    // `u8::from_str_radix` accepts a leading `+` and one digit; llama.cpp's byte tokens are exactly `<0xHH>`
    let t = Tokenizer::new_gemma4(
        vec!["<0x1>".into(), "<0x+1>".into()],
        Vec::new(),
        Some(vec![BYTE, BYTE]),
    )
    .unwrap();
    assert_eq!(t.token_bytes(0).unwrap().as_ref(), b"<0x1>");
    assert_eq!(t.token_bytes(1).unwrap().as_ref(), b"<0x+1>");
}
