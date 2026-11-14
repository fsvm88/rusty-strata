//! Hostile metadata for the tokenizer built from GGUF (spec S02-R015): every truncation and every seeded or targeted
//! change of a small tokenizer file gives a typed error or a tokenizer that encodes and decodes, never a panic. The
//! byte-level harness is the GGUF crate's (`strata-gguf/tests/common/hostile.rs`, S01-R008).
#![allow(missing_docs)]

#[path = "../../strata-gguf/tests/common/mod.rs"]
mod gguf_common;

use gguf_common::hostile::{Prng, field_values, mutate_once, put};
use gguf_common::{V, write};
use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

const SEEDS: [u64; 3] = [0x70C0_0001, 0x70C0_0002, 0x70C0_BEEF];
const ITERATIONS: usize = 1200;

/// A small valid tokenizer file: `gpt2` with the `qwen35` pre-tokenizer, seven tokens, two merges.
fn base() -> Vec<u8> {
    let tokens = ["a", "b", "ab", "c", "bc", "abc", "<|x|>"];
    let kv = [
        ("tokenizer.ggml.model", V::Str("gpt2")),
        ("tokenizer.ggml.pre", V::Str("qwen35")),
        (
            "tokenizer.ggml.tokens",
            V::Arr(8, tokens.iter().map(|t| V::Str(t)).collect()),
        ),
        (
            "tokenizer.ggml.token_type",
            V::Arr(
                5,
                vec![
                    V::I32(1),
                    V::I32(1),
                    V::I32(1),
                    V::I32(1),
                    V::I32(1),
                    V::I32(1),
                    V::I32(3),
                ],
            ),
        ),
        (
            "tokenizer.ggml.merges",
            V::Arr(8, vec![V::Str("a b"), V::Str("ab c")]),
        ),
    ];
    write(3, &kv, &[], 32)
}

// covers S02-R015
#[test]
fn a_vocabulary_with_too_many_special_literals_is_refused() {
    // every encode scans all special literals over the text; 4097 one-token CONTROLs would make it quadratic
    let tokens: Vec<String> = (0..4097).map(|i| format!("<|s{i}|>")).collect();
    let types = vec![3i32; tokens.len()];
    match Tokenizer::new(tokens, Vec::new(), Some(types), "qwen35") {
        Err(strata_tok::TokError::BadKey { .. }) => {}
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("a vocabulary with 4097 special literals was accepted"),
    }
}

// covers S02-R025
#[test]
fn integer_scores_and_trailing_extra_scores_load_like_llama_cpp() {
    let tokens = ["<unk>", "a", "b"];
    let mut kv = vec![
        ("tokenizer.ggml.model", V::Str("llama")),
        (
            "tokenizer.ggml.tokens",
            V::Arr(8, tokens.iter().map(|t| V::Str(t)).collect()),
        ),
        // llama.cpp casts INT32 scores and ignores extra ones; a converter with whole-number scores used to be refused
        (
            "tokenizer.ggml.scores",
            V::Arr(5, vec![V::I32(0), V::I32(-1), V::I32(-2), V::I32(-3)]),
        ),
        (
            "tokenizer.ggml.token_type",
            V::Arr(5, vec![V::I32(2), V::I32(1), V::I32(1)]),
        ),
    ];
    let bytes = write(3, &kv, &[], 32);
    let set = GgufSet::from_bytes(bytes).expect("the file parses");
    let t = Tokenizer::from_gguf(&set).expect("integer scores and one extra are accepted");
    assert_eq!(t.vocab_size(), 3);
    // a shorter array is still a typed error
    kv[2].1 = V::Arr(5, vec![V::I32(0), V::I32(-1)]);
    let bytes = write(3, &kv, &[], 32);
    let set = GgufSet::from_bytes(bytes).expect("the file parses");
    assert!(Tokenizer::from_gguf(&set).is_err());
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// Builds the tokenizer and, when it builds, runs the calls a request makes. Returns the refusal, if any.
fn touch(bytes: &[u8]) -> Option<String> {
    let set = match GgufSet::from_bytes(bytes.to_vec()) {
        Ok(s) => s,
        Err(e) => return Some(e.to_string()),
    };
    let tok = match Tokenizer::from_gguf(&set) {
        Ok(t) => t,
        Err(e) => return Some(e.to_string()),
    };
    let _ = tok.vocab_size();
    if let Ok(ids) = tok.encode("abc ab <|x|>", true) {
        let _ = tok.decode(&ids);
    }
    for id in 0..tok.vocab_size().min(64) as u32 {
        let _ = tok.token_bytes(id);
    }
    let _ = tok.special_literals();
    None
}

fn check(seed: u64, iter: usize, what: &str, bytes: &[u8]) -> Option<String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| touch(bytes))) {
        Ok(refused) => refused,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!(
                "hostile tokenizer metadata panicked: seed {seed:#x}, iteration {iter}, mutation: {what}: {msg}"
            );
        }
    }
}

/// A small valid SentencePiece file: the `llama` model with scores, control tokens and a space marker.
fn spm_base() -> Vec<u8> {
    let tokens = [
        "<unk>",
        "<s>",
        "</s>",
        "\u{2581}",
        "a",
        "b",
        "c",
        "ab",
        "bc",
        "abc",
        "\u{2581}a",
    ];
    let scores = [
        0.0, 0.0, 0.0, -1.0, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5, -5.0,
    ];
    let types = vec![
        V::I32(2),
        V::I32(3),
        V::I32(3),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
    ];
    let kv = [
        ("tokenizer.ggml.model", V::Str("llama")),
        (
            "tokenizer.ggml.tokens",
            V::Arr(8, tokens.iter().map(|t| V::Str(t)).collect()),
        ),
        (
            "tokenizer.ggml.scores",
            V::Arr(6, scores.iter().map(|s| V::F32(*s)).collect()),
        ),
        ("tokenizer.ggml.token_type", V::Arr(5, types)),
        ("tokenizer.ggml.add_space_prefix", V::Bool(true)),
        ("tokenizer.ggml.bos_token_id", V::U32(1)),
        ("tokenizer.ggml.eos_token_id", V::U32(2)),
    ];
    write(3, &kv, &[], 32)
}

/// A small valid Gemma 4 file: raw characters, `▁` blocks, merges and two byte tokens.
fn gemma4_base() -> Vec<u8> {
    let tokens = [
        "<bos>",
        "\u{2581}",
        "a",
        "b",
        "c",
        "ab",
        "\u{2581}ab",
        "<0xC3>",
        "<0xA9>",
    ];
    let types = vec![
        V::I32(3),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(1),
        V::I32(6),
        V::I32(6),
    ];
    let kv = [
        ("tokenizer.ggml.model", V::Str("gemma4")),
        (
            "tokenizer.ggml.tokens",
            V::Arr(8, tokens.iter().map(|t| V::Str(t)).collect()),
        ),
        ("tokenizer.ggml.token_type", V::Arr(5, types)),
        (
            "tokenizer.ggml.merges",
            V::Arr(8, vec![V::Str("a b"), V::Str("\u{2581} ab")]),
        ),
    ];
    write(3, &kv, &[], 32)
}

// covers S02-R015
#[test]
fn the_base_tokenizer_builds_and_encodes() {
    assert_eq!(touch(&base()), None);
    assert_eq!(touch(&spm_base()), None, "the SentencePiece base builds");
    assert_eq!(touch(&gemma4_base()), None, "the Gemma 4 base builds");
    let set = GgufSet::from_bytes(base()).unwrap();
    let tok = Tokenizer::from_gguf(&set).unwrap();
    let ids = tok.encode("abc", false).unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), "abc");
}

/// The three tokenizer models this file fuzzes, with a name for the failure message.
fn models() -> [(&'static str, Vec<u8>); 3] {
    [
        ("gpt2/qwen35", base()),
        ("llama (SentencePiece)", spm_base()),
        ("gemma4", gemma4_base()),
    ]
}

// covers S02-R015
#[test]
fn truncation_at_every_offset_is_refused_or_read_within_bounds() {
    for (name, good) in models() {
        for n in 0..good.len() {
            check(
                0,
                n,
                &format!("{name}: truncate to {n} of {}", good.len()),
                &good[..n],
            );
        }
    }
}

// covers S02-R015
#[test]
fn seeded_damage_to_the_tokenizer_metadata_never_panics() {
    for (name, good) in models() {
        let whole = (0, good.len());
        for seed in SEEDS {
            let mut rng = Prng::new(seed ^ good.len() as u64);
            for iter in 0..ITERATIONS {
                let mut bytes = good.clone();
                let mut what = Vec::new();
                for _ in 0..1 + rng.below(4) {
                    what.push(mutate_once(&mut rng, &mut bytes, whole));
                }
                check(seed, iter, &format!("{name}: {}", what.join("; ")), &bytes);
            }
        }
    }
}

// covers S02-R015
#[test]
fn hostile_array_counts_and_lengths_in_the_tokenizer_metadata_never_panic() {
    // the counts of the three arrays, found by their first elements: the token list, the token types, the merges
    let good = base();
    let find = |pat: &[u8]| {
        let hits: Vec<usize> = good
            .windows(pat.len())
            .enumerate()
            .filter(|(_, w)| *w == pat)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(hits.len(), 1, "pattern occurs once: {hits:?}");
        hits[0]
    };
    let tokens = find(&cat(&[
        &8u32.to_le_bytes(),
        &7u64.to_le_bytes(),
        &1u64.to_le_bytes(),
        b"a",
    ])) + 4;
    let types = find(&cat(&[&5u32.to_le_bytes(), &7u64.to_le_bytes()])) + 4;
    let merges = find(&cat(&[
        &8u32.to_le_bytes(),
        &2u64.to_le_bytes(),
        &3u64.to_le_bytes(),
        b"a b",
    ])) + 4;
    for (name, at) in [
        ("token count", tokens),
        ("token type count", types),
        ("merge count", merges),
    ] {
        for (i, &v) in field_values(good.len()).iter().enumerate() {
            let mut bytes = good.clone();
            put(&mut bytes, at, v, 8);
            check(0, i, &format!("{name} := {v:#x}"), &bytes);
        }
    }
}

// covers S02-R015
#[test]
fn token_types_outside_the_range_are_undefined_not_wrapped() {
    let kv = |elem: u32, types: Vec<gguf_common::V>| {
        [
            ("tokenizer.ggml.model", gguf_common::V::Str("gpt2")),
            ("tokenizer.ggml.pre", gguf_common::V::Str("qwen35")),
            (
                "tokenizer.ggml.tokens",
                gguf_common::V::Arr(
                    8,
                    vec![gguf_common::V::Str("a"), gguf_common::V::Str("<|x|>")],
                ),
            ),
            (
                "tokenizer.ggml.token_type",
                gguf_common::V::Arr(elem, types),
            ),
            ("tokenizer.ggml.merges", gguf_common::V::Arr(8, vec![])),
        ]
    };
    // a u64 value that wraps to 3 if cast with `as i32` must stay UNDEFINED, not become CONTROL
    let bytes = write(
        3,
        &kv(
            10,
            vec![gguf_common::V::U64(0x1_0000_0003), gguf_common::V::U64(3)],
        ),
        &[],
        32,
    );
    let set = GgufSet::from_bytes(bytes).expect("the container parses");
    let tok = Tokenizer::from_gguf(&set).expect("the tokenizer builds");
    let literals = tok.special_literals();
    let specials: Vec<&str> = literals.iter().map(String::as_str).collect();
    assert_eq!(specials, ["<|x|>"], "only the CONTROL token is special");

    // llama.cpp treats any out-of-range type (including -1) as UNDEFINED instead of refusing the file
    let bytes = write(
        3,
        &kv(5, vec![gguf_common::V::I32(-1), gguf_common::V::I32(1)]),
        &[],
        32,
    );
    let set = GgufSet::from_bytes(bytes).expect("the container parses");
    let tok = Tokenizer::from_gguf(&set).expect("-1 is UNDEFINED, not an error");
    assert!(tok.special_literals().is_empty());
}
