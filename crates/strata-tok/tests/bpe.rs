//! S02 BPE, special tokens, validation, round trip (hermetic mini vocabulary).
#![allow(missing_docs)]

use strata_tok::{TokError, Tokenizer, byte_to_char};

const SPECIAL_CONTROL: &str = "<|im_start|>";
const SPECIAL_USER: &str = "<think>";

/// 256 byte tokens (ids = byte value order of the alphabet by byte), then the extra tokens in order.
fn vocab(extra: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
    v.extend(extra.iter().map(|s| s.to_string()));
    v
}

fn tok(extra: &[&str], merges: &[&str], types: Option<Vec<i32>>) -> Tokenizer {
    Tokenizer::new(
        vocab(extra),
        merges.iter().map(|s| s.to_string()).collect(),
        types,
        "qwen35",
    )
    .unwrap()
}

fn id(t: &Tokenizer, s: &str) -> u32 {
    (0..t.vocab_size() as u32)
        .find(|&i| t.token_bytes(i).unwrap() == s.as_bytes())
        .unwrap()
}

fn with_specials() -> Tokenizer {
    let extra = [
        "he",
        "ll",
        "hell",
        "hello",
        SPECIAL_CONTROL,
        SPECIAL_USER,
        "<think",
        "think>",
    ];
    let merges = ["h e", "l l", "he ll", "hell o"];
    let mut types = vec![1; 256 + extra.len()];
    types[256 + 4] = 3; // control
    types[256 + 5] = 4; // user defined
    tok(&extra, &merges, Some(types))
}

// covers S02-R003
#[test]
fn byte_alphabet_is_gpt2s() {
    assert_eq!(byte_to_char(b'a'), 'a');
    assert_eq!(byte_to_char(b'!'), '!');
    assert_eq!(byte_to_char(0xA1), '\u{a1}');
    assert_eq!(
        byte_to_char(0xAD),
        '\u{143}',
        "0xAD is the 68th shifted byte... see table"
    );
    assert_eq!(byte_to_char(b' '), '\u{120}');
    assert_eq!(byte_to_char(b'\n'), '\u{10a}');
    assert_eq!(byte_to_char(0), '\u{100}');
    let all: std::collections::BTreeSet<char> = (0..=255u8).map(byte_to_char).collect();
    assert_eq!(all.len(), 256);
}

// covers S02-R006
#[test]
fn merges_apply_by_lowest_rank_not_left_to_right() {
    // ranks: "b a" (0) before "a b" (1). "abab" -> a, ba, b (not ab, ab)
    let t = tok(&["ab", "ba"], &["b a", "a b"], None);
    let (a, b, ab, ba) = (id(&t, "a"), id(&t, "b"), id(&t, "ab"), id(&t, "ba"));
    assert_eq!(t.encode("abab", false).unwrap(), vec![a, ba, b]);
    assert_eq!(t.encode("ab", false).unwrap(), vec![ab]);
}

// covers S02-R006
#[test]
fn full_merge_chain() {
    let t = with_specials();
    assert_eq!(t.encode("hello", false).unwrap(), vec![id(&t, "hello")]);
    assert_eq!(t.encode("hell", false).unwrap(), vec![id(&t, "hell")]);
    assert_eq!(
        t.encode("hey", false).unwrap(),
        vec![id(&t, "he"), id(&t, "y")]
    );
}

// covers S02-R006
#[test]
fn long_words_match_a_naive_reference() {
    // > 64 symbols takes the heap path upstream; both must give the naive scan's result
    let extra: Vec<String> = ["aa", "aaa", "aaaa", "ab", "ba", "bb", "abab", "baba"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let merges = [
        "a a", "aa a", "aaa a", "a b", "b a", "b b", "ab ab", "ba ba",
    ];
    let t = Tokenizer::new(
        vocab(&extra.iter().map(String::as_str).collect::<Vec<_>>()),
        merges.iter().map(|s| s.to_string()).collect(),
        None,
        "qwen35",
    )
    .unwrap();
    let ranks: std::collections::HashMap<(String, String), usize> = merges
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let (l, r) = m.split_once(' ').unwrap();
            ((l.into(), r.into()), i)
        })
        .collect();
    let naive = |word: &str| -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(String::from).collect();
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| {
                    ranks
                        .get(&(parts[i].clone(), parts[i + 1].clone()))
                        .map(|&r| (r, i))
                })
                .min();
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        parts
    };
    let mut seed = 12345u64;
    for len in [10usize, 63, 64, 65, 66, 200, 1000] {
        for _ in 0..20 {
            let word: String = (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if seed.is_multiple_of(3) { 'b' } else { 'a' }
                })
                .collect();
            let want: Vec<u32> = naive(&word).iter().map(|p| id(&t, p)).collect();
            assert_eq!(
                t.encode(&word, false).unwrap(),
                want,
                "generator seed 12345, len {len}, word {word}"
            );
        }
    }
}

// covers S02-R002
#[test]
fn validation_errors() {
    let dup = {
        let mut v = vocab(&[]);
        v.push("a".into());
        v
    };
    assert!(matches!(
        Tokenizer::new(dup, vec![], None, "qwen35"),
        Err(TokError::DuplicateToken(_))
    ));
    assert!(matches!(
        Tokenizer::new(vocab(&[]), vec!["a".into()], None, "qwen35"),
        Err(TokError::BadMerge { .. })
    ));
    assert!(matches!(
        Tokenizer::new(vocab(&[]), vec!["a zzz".into()], None, "qwen35"),
        Err(TokError::BadMerge { .. })
    ));
    assert!(matches!(
        Tokenizer::new(vocab(&[]), vec!["a b c".into()], None, "qwen35"),
        Err(TokError::BadMerge { .. })
    ));
}

// covers S02-R001
#[test]
fn unknown_pre_tokenizer_is_an_error() {
    let e = Tokenizer::new(vocab(&[]), vec![], None, "mystery").unwrap_err();
    assert!(
        matches!(e, TokError::UnknownPre(ref p) if p == "mystery"),
        "{e}"
    );
}

// covers S02-R006
#[test]
fn a_merged_symbol_outside_the_vocabulary_falls_back_to_its_bytes() {
    // merge "a b" exists but "ab" is not a token: llama.cpp still merges by rank and emits the byte tokens
    let t = tok(&[], &["a b"], None);
    let (a, b) = (id(&t, "a"), id(&t, "b"));
    assert_eq!(t.encode("ab", false).unwrap(), vec![a, b]);
    // the unknown symbol keeps its length when the piece continues: "abc" -> the failed "ab" merges, then "c"
    let c = id(&t, "c");
    assert_eq!(t.encode("abc", false).unwrap(), vec![a, b, c]);
    // without any merge the ordinary path is unchanged
    let plain = tok(&[], &[], None);
    assert_eq!(plain.encode("ab", false).unwrap(), vec![a, b]);
}

// covers S02-R007
#[test]
fn special_tokens_control_vs_user_defined() {
    let t = with_specials();
    let (cs, us) = (id(&t, SPECIAL_CONTROL), id(&t, SPECIAL_USER));
    let text = format!("{SPECIAL_CONTROL}{SPECIAL_USER}");
    assert_eq!(t.encode(&text, true).unwrap(), vec![cs, us]);
    // without parse_special the control literal is ordinary text, the user-defined one still matches
    let plain = t.encode(&text, false).unwrap();
    assert_eq!(*plain.last().unwrap(), us);
    assert!(!plain.contains(&cs));
    assert!(plain.len() > 2);
}

// covers S02-R007
#[test]
fn special_literals_longest_first_and_near_misses() {
    let t = with_specials();
    let us = id(&t, SPECIAL_USER);
    // "<think>" must win over the shorter vocabulary tokens "<think" / "think>"
    assert_eq!(t.encode("<think>", true).unwrap(), vec![us]);
    assert_eq!(
        t.encode("a<think>b", true).unwrap(),
        vec![id(&t, "a"), us, id(&t, "b")]
    );
    // a near miss is tokenised as ordinary text
    let near = t.encode("<|im_star", true).unwrap();
    assert!(!near.contains(&id(&t, SPECIAL_CONTROL)));
    // text between literals is encoded normally
    assert_eq!(
        t.encode("hello<think>hell", true).unwrap(),
        vec![id(&t, "hello"), us, id(&t, "hell")]
    );
}

// covers S02-R008
#[test]
fn plain_spans_suppress_literal_matches() {
    let t = with_specials();
    let us = id(&t, SPECIAL_USER);
    let text = "x<think>y";
    // byte span of the literal inside the text
    let plain = [(1usize, 8usize)];
    let ids = t.encode_with_plain(text, true, &plain).unwrap();
    assert!(
        !ids.contains(&us),
        "quoted literal must be ordinary text: {ids:?}"
    );
    // a span elsewhere does not matter
    let ids = t.encode_with_plain(text, true, &[(0, 1)]).unwrap();
    assert!(ids.contains(&us));
}

// covers S02-R009
#[test]
fn no_bos_or_eos_is_inserted() {
    let t = with_specials();
    assert_eq!(t.encode("", true).unwrap(), Vec::<u32>::new());
}

// covers S02-R010
#[test]
fn token_bytes_and_range() {
    let t = with_specials();
    assert_eq!(t.token_bytes(id(&t, "hello")).unwrap().as_ref(), b"hello");
    assert_eq!(
        t.token_bytes(id(&t, " ")).unwrap_or_default().as_ref(),
        b" ",
        "space token is the shifted char"
    );
    assert_eq!(
        t.token_bytes(id(&t, SPECIAL_CONTROL)).unwrap().as_ref(),
        SPECIAL_CONTROL.as_bytes()
    );
    assert!(matches!(
        t.token_bytes(t.vocab_size() as u32),
        Err(TokError::BadId(_))
    ));
}

// covers S02-R011
// covers S02-R012
#[test]
fn round_trip_and_lossy_decode() {
    let t = with_specials();
    let mut seed = 99u64;
    for _ in 0..300 {
        let mut s = String::new();
        for _ in 0..(seed % 40) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let cps = [
                0x20u32, 0x61, 0x68, 0x6c, 0xe9, 0x4e16, 0x1f600, 0x0a, 0x0d, 0x301, 0x27,
            ];
            s.push(char::from_u32(cps[(seed % cps.len() as u64) as usize]).unwrap());
        }
        let ids = t.encode(&s, false).unwrap();
        assert_eq!(
            t.decode(&ids).unwrap(),
            s,
            "generator seed 99, round trip of {s:?}"
        );
    }
    // a split multi-byte character decodes to U+FFFD when cut
    let e = "é".as_bytes();
    let half = [t.token_id(&byte_to_char(e[0]).to_string()).unwrap()];
    assert_eq!(t.decode(&half).unwrap(), "\u{FFFD}");
}

// covers S02-R013
#[test]
fn incremental_detokenizer_holds_split_characters() {
    let t = with_specials();
    let e = "é".as_bytes(); // C3 A9
    let (b0, b1) = (
        t.token_id(&byte_to_char(e[0]).to_string()).unwrap(),
        t.token_id(&byte_to_char(e[1]).to_string()).unwrap(),
    );
    let mut d = t.detokenizer();
    assert_eq!(d.push(&t, id(&t, "h")).unwrap(), "h");
    assert!(!d.pending());
    assert_eq!(d.push(&t, b0).unwrap(), "");
    assert!(d.pending());
    assert_eq!(d.push(&t, b1).unwrap(), "é");
    assert!(!d.pending());
    // invalid continuation: replacement char, the next byte is kept
    let mut d = t.detokenizer();
    assert_eq!(d.push(&t, b0).unwrap(), "");
    assert_eq!(d.push(&t, id(&t, "x")).unwrap(), "\u{FFFD}x");
    // a truncated tail is flushed as one replacement char
    let mut d = t.detokenizer();
    d.push(&t, b0).unwrap();
    assert_eq!(d.finish(), "\u{FFFD}");
}

// covers S02-R013
#[test]
fn incremental_equals_full_decode_on_random_byte_streams() {
    let t = with_specials();
    let mut seed = 4242u64;
    for _ in 0..500 {
        let n = (seed % 30) as usize;
        let mut ids = Vec::new();
        for _ in 0..n {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ids.push((seed % 256) as u32); // single-byte tokens: arbitrary (often invalid) UTF-8
        }
        let full = t.decode(&ids).unwrap();
        let mut d = t.detokenizer();
        let mut inc = String::new();
        for &i in &ids {
            inc.push_str(&d.push(&t, i).unwrap());
        }
        inc.push_str(&d.finish());
        assert_eq!(inc, full, "generator seed 4242, ids {ids:?}");
    }
}

// covers S02-R014
#[test]
fn long_single_class_input_is_not_quadratic() {
    let t = tok(&["aa", "aaaa"], &["a a", "aa aa"], None);
    let s = "a".repeat(200_000);
    let start = std::time::Instant::now();
    let ids = t.encode(&s, false).unwrap();
    assert!(!ids.is_empty());
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
}

/// Types for the 256 byte tokens (NORMAL) followed by `n` extra tokens of one type.
fn byte_types(n: usize, ty: i32) -> Vec<i32> {
    vec![1i32; 256]
        .into_iter()
        .chain(std::iter::repeat_n(ty, n))
        .collect()
}

// covers S02-R007
#[test]
fn the_harmony_end_marker_becomes_user_defined() {
    // llama.cpp's post-load workaround: with <|return|> and <|call|> present, <|end|> is not an EOG token and is
    // *retyped* USER_DEFINED, so it matches even without parse_special
    let extra = ["<|return|>", "<|call|>", "<|end|>"];
    let t = tok(&extra, &[], Some(byte_types(extra.len(), 3)));
    let end = 256 + 2;
    assert_eq!(t.encode("<|end|>", false).unwrap(), vec![end]);
    assert!(t.is_special(end));
    // without the harmony pair the marker keeps its CONTROL type (still special, but not always-matched)
    let plain = tok(&["<|end|>"], &[], Some(byte_types(1, 3)));
    assert_ne!(plain.encode("<|end|>", false).unwrap(), vec![256]);
}

// covers S02-R007
#[test]
fn the_gemma4_slash_s_marker_becomes_normal() {
    // with <|tool_response> present, llama.cpp retypes </s> NORMAL: it leaves the special cache entirely, so
    // parse_special no longer turns it into one id
    let extra = ["<|tool_response>", "</s>"];
    let t = tok(&extra, &[], Some(byte_types(extra.len(), 3)));
    let s = 256 + 1;
    assert_eq!(
        t.encode("</s>", true).unwrap(),
        t.encode("</s>", false).unwrap()
    );
    assert_ne!(t.encode("</s>", true).unwrap(), vec![s]);
    assert!(!t.is_special(s), "</s> is NORMAL, not special");
    // a vocabulary without <|tool_response> keeps </s> special
    let plain = tok(&["</s>"], &[], Some(byte_types(1, 3)));
    assert_eq!(plain.encode("</s>", true).unwrap(), vec![256]);
}

// covers S02-R034
#[test]
fn an_unused_bpe_token_decodes_to_nothing() {
    // llama.cpp's BPE piece has no arm for UNUSED (or UNDEFINED): the piece is empty, not the placeholder text (the
    // SPM arm already did this)
    let t = tok(&["<unused0>"], &[], Some(byte_types(1, 5)));
    let unused = 256;
    assert_eq!(&*t.token_bytes(unused).unwrap(), b"");
    assert_eq!(t.decode(&[unused]).unwrap(), "");
    // an UNDEFINED (type 0) token is the same
    let t0 = tok(&["<undefined0>"], &[], Some(byte_types(1, 0)));
    assert_eq!(t0.decode(&[256]).unwrap(), "");
}
