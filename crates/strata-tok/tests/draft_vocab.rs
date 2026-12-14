//! S16-R007: the draft vocabulary format and generator. The format is upstream `mtp.hpp`'s (a little-endian `i32` id
//! list, no header); the generator is upstream `tools/draft_vocab.py`'s rule re-derived (scripts wholesale, or a corpus's
//! most frequent tokens to a coverage). The tests also read the shipped `data/draft_vocab.bin` and, when the real
//! Qwen3.6 file is on this machine, regenerate it and require the same bytes.

use std::path::Path;

use strata_gguf::GgufSet;
use strata_tok::{DraftVocab, DraftVocabError, Script, Tokenizer};

/// The real Qwen3.6 tokenizer (the asset in `data/` is generated from it): the GGUF named by `STRATA_REAL_QWEN35`
/// (for example `Qwen3.6-35B-A3B-UD-IQ2_M.gguf`); the tests that need it return early when it is unset or missing.
fn qwen36() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var_os("STRATA_REAL_QWEN35")?);
    p.exists().then_some(p)
}

fn shipped(path: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

#[test]
fn the_format_is_a_little_endian_id_list() {
    let v = DraftVocab::from_ids(vec![0, 1, 2, 300, 248_319]);
    let bytes = v.to_bytes();
    assert_eq!(bytes.len(), 5 * 4);
    assert_eq!(&bytes[..4], &0i32.to_le_bytes());
    assert_eq!(&bytes[4..8], &1i32.to_le_bytes());
    assert_eq!(&bytes[16..20], &248_319i32.to_le_bytes());
    assert_eq!(DraftVocab::from_bytes(&bytes).unwrap(), v);
    assert!(v.contains(300) && !v.contains(301));
    assert_eq!(v.len(), 5);
    v.check(248_320).unwrap();
    assert!(matches!(
        v.check(248_319),
        Err(DraftVocabError::Outside { id: 248_319, .. })
    ));
}

#[test]
fn malformed_files_are_refused() {
    assert!(matches!(
        DraftVocab::from_bytes(&[0, 0, 0]),
        Err(DraftVocabError::Length { len: 3 })
    ));
    assert!(matches!(
        DraftVocab::from_bytes(&(-1i32).to_le_bytes()),
        Err(DraftVocabError::Negative { at: 0, id: -1 })
    ));
    assert!(matches!(
        Script::parse("klingon"),
        Err(DraftVocabError::Script { .. })
    ));
    assert!(matches!(
        DraftVocab::from_tokenizer(
            &Tokenizer::new(Vec::new(), Vec::new(), None, "llama-bpe").unwrap(),
            &DraftVocab::default(),
            &[],
            &[],
            0.0
        ),
        Err(DraftVocabError::Coverage(_))
    ));
}

#[test]
fn scripts_classify_the_blocks() {
    assert_eq!(Script::of("汉"), vec![Script::Han]);
    assert_eq!(Script::of("ア"), vec![Script::Kana]);
    assert_eq!(Script::of("한"), vec![Script::Hangul]);
    assert_eq!(Script::of("，"), vec![Script::CjkPunct]);
    assert_eq!(Script::of("ж"), vec![Script::Cyrillic]);
    assert!(Script::of("abc 123").is_empty());
    // a mixed token carries every script it contains
    assert_eq!(Script::of("a汉"), vec![Script::Han]);
    assert_eq!(Script::parse("cjk").unwrap().len(), 4);
}

// covers S16-R007
#[test]
fn the_shipped_draft_vocab_is_a_valid_subset() {
    let path = shipped("data/draft_vocab.bin");
    let Some(bytes) = std::fs::read(&path).ok() else {
        return;
    };
    let v = DraftVocab::from_bytes(&bytes).expect("the shipped file is the int32 format");
    // the Qwen3.6 vocabulary has 248,320 rows; the shipped subset is generated from it
    v.check(248_320).expect("ids inside the vocabulary");
    assert!(!v.is_empty(), "the shipped subset is not empty");
    // base ids keep their order and the added ones follow, so the list is not globally ascending; ids are unique
    let mut seen = std::collections::HashSet::new();
    assert!(
        v.ids().iter().all(|i| seen.insert(*i)),
        "the shipped ids are unique"
    );
}

fn data(name: &str) -> Vec<u8> {
    std::fs::read(shipped(&format!("data/{name}"))).expect("the data asset is in the repository")
}

// covers S16-R007
#[test]
fn the_shipped_variants_are_valid_and_nested() {
    // upstream's English, French and Cyrillic subsets (copied, MIT; see THIRD_PARTY_NOTICES.md and data/README.md)
    let en = DraftVocab::from_bytes(&data("draft_vocab_en.bin")).expect("int32 format");
    let fr = DraftVocab::from_bytes(&data("draft_vocab_fr.bin")).expect("int32 format");
    let cy = DraftVocab::from_bytes(&data("draft_vocab_cyrillic.bin")).expect("int32 format");
    assert_eq!(en.len(), 40_525);
    assert_eq!(fr.len(), 46_211);
    assert_eq!(cy.len(), 58_963);
    for v in [&en, &fr, &cy] {
        v.check(248_320).expect("ids inside the Qwen3.6 vocabulary");
        let distinct: std::collections::HashSet<u32> = v.ids().iter().copied().collect();
        assert_eq!(distinct.len(), v.len(), "no id twice");
    }
    // the base keeps its order and the added ids follow it (generator rule), so only the English base is ascending
    assert!(en.ids().windows(2).all(|w| w[0] < w[1]));
    // each language subset is the English base plus its own tokens
    assert!(en.ids().iter().all(|&i| fr.contains(i) && cy.contains(i)));
}

// covers S16-R007
#[test]
fn the_cyrillic_variant_is_the_en_base_plus_the_cyrillic_script() {
    let Some(qwen36) = qwen36() else {
        return;
    };
    let set = GgufSet::open(&qwen36).expect("the Qwen3.6 file");
    let tok = Tokenizer::from_gguf(&set).expect("its tokenizer");
    let en = DraftVocab::from_bytes(&data("draft_vocab_en.bin")).expect("int32 format");
    let v = DraftVocab::from_tokenizer(&tok, &en, &Script::parse("cyrillic").unwrap(), &[], 0.99)
        .expect("generated");
    assert_eq!(
        v.to_bytes(),
        data("draft_vocab_cyrillic.bin"),
        "the copied Cyrillic subset is what `strata assets --base draft_vocab_en.bin --add cyrillic` produces"
    );
}

// covers S16-R007
#[test]
fn upstream_default_subset_is_the_en_base_plus_cjk() {
    // upstream's own default `draft_vocab.bin` (en + cjk), when the reference checkout is present; the repository's
    // shipped `draft_vocab.bin` is a different selection (cjk + cyrillic, no English) and is pinned separately above
    let Ok(upstream) = std::fs::read("/var/lib/strata/strata/data/draft_vocab.bin") else {
        return;
    };
    let Some(qwen36) = qwen36() else {
        return;
    };
    let set = GgufSet::open(&qwen36).expect("the Qwen3.6 file");
    let tok = Tokenizer::from_gguf(&set).expect("its tokenizer");
    let en = DraftVocab::from_bytes(&data("draft_vocab_en.bin")).expect("int32 format");
    let v = DraftVocab::from_tokenizer(&tok, &en, &Script::parse("cjk").unwrap(), &[], 0.99)
        .expect("generated");
    assert_eq!(v.len(), 106_299);
    assert_eq!(v.to_bytes(), upstream);
}

// covers S16-R007
#[test]
fn the_upstream_file_reads_back() {
    // upstream's own data asset, when the reference checkout is present (read-only; the format is checked, nothing is
    // copied into this repo)
    let path = Path::new("/var/lib/strata/strata/data/draft_vocab_en.bin");
    let Ok(bytes) = std::fs::read(path) else {
        return;
    };
    let v = DraftVocab::from_bytes(&bytes).expect("upstream's int32 format");
    assert_eq!(v.len(), 40_525, "upstream's English subset has 40,525 ids");
    v.check(248_320).unwrap();
    assert!(v.ids().windows(2).all(|w| w[0] < w[1]));
}

// covers S16-R007
#[test]
fn the_shipped_asset_regenerates_byte_for_byte() {
    let Some(qwen36) = qwen36() else {
        return;
    };
    let set = GgufSet::open(&qwen36).expect("the Qwen3.6 file");
    let tok = Tokenizer::from_gguf(&set).expect("its tokenizer");
    assert_eq!(tok.vocab_size(), 248_320);
    // the same selection the asset was generated with: upstream's English subset plus the CJK tokens
    let en = DraftVocab::from_bytes(&data("draft_vocab_en.bin")).expect("int32 format");
    let v = DraftVocab::from_tokenizer(&tok, &en, &Script::parse("cjk").unwrap(), &[], 0.99)
        .expect("generated");
    assert_eq!(v.len(), 106_299, "the shipped subset's id count");
    let shipped = std::fs::read(shipped("data/draft_vocab.bin")).expect("the shipped file");
    assert_eq!(
        v.to_bytes(),
        shipped,
        "the shipped data/draft_vocab.bin is exactly what the generator produces from this tokenizer"
    );
}

// covers S16-R007
/// The corpus arm: the most frequent tokens are added in frequency order (lower id first on a tie) until they cover the
/// requested share of the corpus's token occurrences.
#[test]
fn the_corpus_arm_adds_tokens_by_frequency_to_a_coverage() {
    let vocab: Vec<String> = (0..=255u8)
        .map(|b| strata_tok::byte_to_char(b).to_string())
        .collect();
    let tok = Tokenizer::new(vocab, Vec::new(), None, "qwen35").unwrap();
    let base = DraftVocab::default();
    // "aaaab": five byte tokens, 'a' four times and 'b' once
    let half = DraftVocab::from_tokenizer(&tok, &base, &[], &["aaaab"], 0.5).unwrap();
    assert_eq!(
        half.ids(),
        &[u32::from(b'a')],
        "the four-of-five token covers 50% on its own"
    );
    let all = DraftVocab::from_tokenizer(&tok, &base, &[], &["aaaab"], 1.0).unwrap();
    assert_eq!(
        all.ids(),
        &[u32::from(b'a'), u32::from(b'b')],
        "100% needs every corpus token, in id order"
    );
    // a tie takes the lower id first, but the added ids are emitted in id order either way
    let tie = DraftVocab::from_tokenizer(&tok, &base, &[], &["ba"], 1.0).unwrap();
    assert_eq!(tie.ids(), &[u32::from(b'a'), u32::from(b'b')]);
    // an empty corpus adds nothing from it (and no script is asked for)
    let empty = DraftVocab::from_tokenizer(&tok, &base, &[], &[], 0.5).unwrap();
    assert!(empty.is_empty());
}
