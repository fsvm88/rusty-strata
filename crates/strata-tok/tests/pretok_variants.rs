//! S02-R017 (`qwen2`) and S02-R018 (`llama-bpe`): the hand-written splitters vs the llama.cpp patterns, computed with
//! Python `regex` (`tools/oracle/gen_pretok_variants.py`, fixture `testdata/tokenizer/pretok_variants.json`). No model needed.
//!
//! Also pins the later registry entries that copy one of those patterns: `dbrx`/`smaug-bpe` and `glm4`/`chatglm-bpe` use
//! llama3's regex, `bailingmoe`/`bailingmoe2`/`llada-moe` qwen2's (S02-R050, S02-R051). The fixture is reused, so every
//! case checked against the original pattern also checks the copy.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_tok::{pretokenize_as, registry};

fn fixture() -> serde_json::Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/tokenizer/pretok_variants.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

// covers S02-R017
// covers S02-R018
// covers S02-R047
#[test]
fn splits_match_the_llama_cpp_patterns() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    assert!(cases.len() > 1500, "fixture too small: {}", cases.len());
    for name in ["qwen2", "llama-bpe", "gpt-4o"] {
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<&str> = c[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap())
                .collect();
            let got = pretokenize_as(name, text).unwrap();
            assert_eq!(got, want, "{name} on {text:?}");
        }
    }
}

// covers S02-R017
// covers S02-R018
// covers S02-R047
#[test]
fn registry_regex_is_the_fixture_pattern() {
    let f = fixture();
    for name in ["qwen2", "llama-bpe", "gpt-4o"] {
        let spec = registry().iter().find(|s| s.name == name).unwrap();
        assert_eq!(spec.regex, f["patterns"][name].as_str().unwrap(), "{name}");
    }
}

// covers S02-R017
// covers S02-R018
#[test]
fn hand_checked_splits_and_the_qwen2_vs_qwen35_difference() {
    // qwen2 splits every digit; llama-bpe takes digit runs of up to three
    assert_eq!(
        pretokenize_as("qwen2", "1234").unwrap(),
        ["1", "2", "3", "4"]
    );
    assert_eq!(
        pretokenize_as("llama-bpe", "1234567").unwrap(),
        ["123", "456", "7"]
    );
    // a combining mark is a letter in qwen35 but punctuation in qwen2: the two splits differ
    assert_eq!(
        pretokenize_as("qwen35", "a\u{301}b").unwrap(),
        ["a\u{301}b"]
    );
    assert_eq!(
        pretokenize_as("qwen2", "a\u{301}b").unwrap(),
        ["a", "\u{301}b"]
    );
    // contractions are ASCII case-insensitive in all three
    for name in ["qwen2", "llama-bpe"] {
        assert_eq!(
            pretokenize_as(name, "DON'T").unwrap(),
            ["DON", "'T"],
            "{name}"
        );
    }
    // the qwen35 entry of the registry agrees with the public qwen35 splitter
    let s = "mixed a\u{301} 12 \n\n x";
    assert_eq!(
        pretokenize_as("qwen35", s).unwrap(),
        strata_tok::pretokenize(s)
    );
}

// covers S02-R050
// covers S02-R051
#[test]
fn the_later_registry_entries_split_like_the_patterns_they_copy() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    for c in cases {
        let text = c["text"].as_str().unwrap();
        // dbrx/smaug-bpe and glm4/chatglm-bpe: llama.cpp maps both to the llama3 regex (`llama-vocab.cpp:302-308`,
        // `:406-410`), and neither changes the splitter flags
        for pre in ["dbrx", "smaug-bpe", "glm4", "chatglm-bpe"] {
            assert_eq!(
                pretokenize_as(pre, text).unwrap(),
                pretokenize_as("llama-bpe", text).unwrap(),
                "{pre} on {text:?}"
            );
        }
        // bailingmoe/bailingmoe2/llada-moe: the qwen2-shaped regex (`llama-vocab.cpp:476-483`). Its text differs only
        // in `\s*[\r\n]` against qwen2's `\s*[\r\n]+`, which takes the same whole newline run
        for pre in ["bailingmoe", "bailingmoe2", "llada-moe"] {
            assert_eq!(
                pretokenize_as(pre, text).unwrap(),
                pretokenize_as("qwen2", text).unwrap(),
                "{pre} on {text:?}"
            );
        }
    }
    // the newline-run difference spelled out, including CRLF and a mixed run
    for text in [
        "a \n\n\n b",
        "a\r\n\r\nb",
        "x \n \r\n \n y",
        "\n\n",
        "a \t\n\n",
    ] {
        assert_eq!(
            pretokenize_as("bailingmoe", text).unwrap(),
            pretokenize_as("qwen2", text).unwrap(),
            "{text:?}"
        );
    }
}

// covers S02-R050
// covers S02-R051
#[test]
fn the_copying_registry_entries_keep_llama_cpps_flags() {
    let spec = |name: &str| {
        registry()
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("{name} is in the registry"))
    };
    // llama.cpp's local flags are set before the pre-tokenizer match and only some branches clear them
    // (`llama-vocab.cpp:2156-2160`): dbrx/smaug-bpe and glm4/chatglm-bpe keep ignore_merges=false and clean_spaces=true,
    // and neither sets add_bos; bailingmoe clears clean_spaces and leaves add_bos false
    for name in ["dbrx", "glm4"] {
        let s = spec(name);
        assert!(!s.ignore_merges, "{name}");
        assert!(s.clean_spaces, "{name}");
        assert!(!s.add_bos, "{name}");
    }
    let s = spec("bailingmoe");
    assert!(!s.ignore_merges);
    assert!(!s.clean_spaces);
    assert!(!s.add_bos);
}

/// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` on a run of digits, read off the pattern: the first group is what is left over by threes.
fn by_threes(run: &str) -> Vec<String> {
    let c: Vec<char> = run.chars().collect();
    let (first, rest) = c.split_at((c.len() + 2) % 3 + 1);
    let first = [first.iter().collect()];
    let rest = rest.chunks(3).map(|g| g.iter().collect());
    first.into_iter().chain(rest).collect()
}

// covers S26-R008
#[test]
fn tekken_cuts_digits_from_the_right_whatever_is_around_them() {
    // ASCII, Arabic-Indic and full-width digits, a Roman numeral and a superscript: one to four bytes each
    let digits: Vec<char> = "0٣9９Ⅷ²𝟗1".chars().collect();
    for n in 1..=20 {
        let run: String = digits.iter().cycle().take(n).collect();
        for (before, after) in [
            ("", ""),
            ("ab", "cd"),
            (" ", " "),
            ("-", "."),
            ("\n", "\n"),
            ("é", "\u{301}"),
        ] {
            let text = format!("{before}{run}{after}");
            let got = pretokenize_as("tekken-num3", &text).unwrap();
            assert_eq!(got.concat(), text);
            let from = usize::from(!before.is_empty());
            let want = by_threes(&run);
            assert_eq!(got[from..from + want.len()], want, "{text:?}");
        }
    }
}

// covers S02-R047
// covers S26-R008
#[test]
fn cased_variants_share_their_punctuation_and_whitespace_fallback() {
    for (text, want) in [
        (" !\u{301}\r\n/x", &[" !\u{301}\r\n/", "x"][..]),
        ("!\t", &["!", "\t"]),
    ] {
        for pre in ["gpt-4o", "tekken-num3"] {
            assert_eq!(pretokenize_as(pre, text).unwrap(), want, "{pre} {text:?}");
        }
    }
    let got = pretokenize_as("tekken-num3", "don't").unwrap();
    assert_eq!(got, ["don", "'t"]);
}

// covers S26-R008: with a cost that grows with the square of the run these would take minutes
#[test]
fn a_long_run_of_one_kind_is_cut_in_linear_time() {
    for (unit, what) in [
        ("7", "digits"),
        ("٣", "wide digits"),
        ("7 ", "digits and spaces"),
    ] {
        let text = unit.repeat(1 << 20);
        let got = pretokenize_as("tekken-num3", &text).unwrap();
        assert_eq!(
            got.iter().map(|p| p.len()).sum::<usize>(),
            text.len(),
            "{what}"
        );
    }
}
