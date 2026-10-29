//! S02-R043, R038: seeded fuzz of the SentencePiece tokenizer on the synthetic vocabulary. Invariants only (no panic; ids in
//! the vocabulary; exact round trip for text without `<`, and without the space marker U+2581, which decodes to a space).
//! Not compared with llama.cpp: the goldens of `spm_synth.rs` do that. Fixed seeds make every run identical.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

/// xorshift64*: a fixed generator so the corpus is the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const ALPHABET: &[&str] = &[
    "a",
    "b",
    "c",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "p",
    "q",
    "r",
    "s",
    "t",
    "e",
    "h",
    " ",
    "  ",
    "\n",
    "\t",
    "\u{e9}",
    "\u{4e2d}",
    "\u{1F600}",
    "\u{301}",
    "\u{2581}",
    "<",
    "/",
    ">",
    "0",
    "\r",
    "\u{a0}",
    "\u{2028}",
];

fn random_text(rng: &mut Rng, max_len: usize, alphabet: &[&str]) -> String {
    let n = 1 + rng.below(max_len);
    (0..n)
        .map(|_| alphabet[rng.below(alphabet.len())])
        .collect()
}

fn tokenizer() -> Tokenizer {
    let p =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tokenizer/spm_synth.gguf");
    Tokenizer::from_gguf(&GgufSet::open(&p).expect("synthetic SPM GGUF")).expect("SPM tokenizer")
}

// covers S02-R043
// covers S02-R038
#[test]
fn random_text_never_panics_and_round_trips_without_angle_brackets() {
    let tok = tokenizer();
    let mut rng = Rng(0x5eed_0293_0001);
    let no_special: Vec<&str> = ALPHABET
        .iter()
        .copied()
        .filter(|s| !s.contains('<') && !s.contains('\u{2581}'))
        .collect();
    for _ in 0..3000 {
        let s = random_text(&mut rng, 40, &no_special);
        for parse in [false, true] {
            let ids = tok
                .encode(&s, parse)
                .unwrap_or_else(|e| panic!("{s:?}: {e}"));
            assert!(
                ids.iter().all(|&i| (i as usize) < tok.vocab_size()),
                "{s:?} -> {ids:?}"
            );
        }
        let ids = tok.encode(&s, true).unwrap();
        // `wx` and `xyz` are USER_DEFINED literals (no `<` needed): text that holds one is a special, and the round trip
        // then has the S02-R038 normalisation, so only the other strings are compared exactly
        if !s.contains("wx") && !s.contains("xyz") {
            assert_eq!(tok.decode(&ids).unwrap(), s, "ids {ids:?}");
        }
    }
}

// covers S02-R043
#[test]
fn random_text_with_specials_and_marks_encodes_and_decodes_without_panic() {
    let tok = tokenizer();
    let mut rng = Rng(0x5eed_0293_0002);
    let texts = [
        "<s>",
        "</s>",
        "<|user|>",
        "<unk>",
        "<unused1>",
        "wx",
        "xyz",
        "<0x41>",
        "\u{2581}",
        "a",
        " ",
        "</",
        "s>",
    ];
    let mut alphabet: Vec<&str> = ALPHABET.to_vec();
    alphabet.extend_from_slice(&texts);
    for _ in 0..3000 {
        let s = random_text(&mut rng, 30, &alphabet);
        for parse in [false, true] {
            let ids = tok
                .encode(&s, parse)
                .unwrap_or_else(|e| panic!("{s:?}: {e}"));
            assert!(ids.iter().all(|&i| (i as usize) < tok.vocab_size()));
            let _ = tok.decode(&ids).expect("every id has a piece");
            let _ = tok.decode_bytes(&ids).expect("bytes");
        }
    }
}

// covers S02-R043
#[test]
fn long_runs_encode_without_error() {
    let tok = tokenizer();
    for s in [
        " ".repeat(3000),
        "a".repeat(5000),
        "\u{e9}".repeat(2000),
        "ab".repeat(2000),
        "</s>".repeat(500),
    ] {
        let ids = tok.encode(&s, true).unwrap();
        assert!(!ids.is_empty());
        if !s.contains('<') && !s.contains('\u{2581}') {
            assert_eq!(tok.decode(&ids).unwrap(), s);
        }
    }
}
