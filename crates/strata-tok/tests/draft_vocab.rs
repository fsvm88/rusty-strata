//! S16-R007: the draft vocabulary format and generator. The format is upstream `mtp.hpp`'s (a little-endian `i32` id
//! list, no header); the generator is upstream `tools/draft_vocab.py`'s rule re-derived (scripts wholesale, or a corpus's
//! most frequent tokens to a coverage). The tests also read the shipped `data/draft_vocab.bin` and, when the real
//! Qwen3.6 file is on this machine, regenerate it and require the same bytes.

use std::path::Path;

use strata_gguf::GgufSet;
use strata_tok::{DraftVocab, DraftVocabError, Script, Tokenizer};

/// The real Qwen3.6 tokenizer, when this machine has the file (the asset in `data/` is generated from it).
const QWEN36: &str = "~/src/strata-eval/baseline/Qwen3.6-35B-A3B-UD-IQ2_M.gguf";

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
    assert!(
        v.ids().windows(2).all(|w| w[0] < w[1]),
        "the shipped ids are strictly ascending"
    );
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
    if !Path::new(QWEN36).exists() {
        return;
    }
    let set = GgufSet::open(Path::new(QWEN36)).expect("the Qwen3.6 file");
    let tok = Tokenizer::from_gguf(&set).expect("its tokenizer");
    assert_eq!(tok.vocab_size(), 248_320);
    // the same selection the asset was generated with: every Han, kana, hangul, CJK-punctuation and Cyrillic token
    let mut scripts = Script::parse("cjk").unwrap();
    scripts.extend(Script::parse("cyrillic").unwrap());
    let v = DraftVocab::from_tokenizer(&tok, &DraftVocab::default(), &scripts, &[], 0.99)
        .expect("generated");
    assert_eq!(v.len(), 84_509, "the shipped subset's id count");
    let shipped = std::fs::read(shipped("data/draft_vocab.bin")).expect("the shipped file");
    assert_eq!(
        v.to_bytes(),
        shipped,
        "the shipped data/draft_vocab.bin is exactly what the generator produces from this tokenizer"
    );
}
