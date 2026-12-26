//! Hand-written pre-tokenizers (S02-R004 `qwen35`, S02-R017 `qwen2`, S02-R018 `llama-bpe`), spelled out because the regexes
//! need a lookahead (`\s+(?!\S)`) and backtracking, which the `regex` crate lacks. The pattern text of each entry is in the
//! registry (`registry.rs`), with its llama.cpp source lines.
//!
//! Each splitter is the ordered alternation below; the first alternative that matches at the current position wins:
//! `'s|'t|'re|'ve|'m|'ll|'d` (ASCII case-insensitive) | `[^\r\n\p{L}\p{N}]?LETTER+` | `\p{N}{1,D}` | ` ?[^\s\p{L}\p{N}]+[\r\n]*`
//! (with `\p{M}` also excluded from the punctuation class when `LETTER` includes marks) | `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`.
//! `LETTER` is `\p{L}` or `[\p{L}\p{M}]`; `D` is 1 or 3.

use crate::pretok_seq::{self, Seq};
use crate::unicode::{is_letter, is_mark, is_number, is_space};

/// Which variant of the shared alternation a pre-tokenizer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Variant {
    /// `true`: letter runs are `[\p{L}\p{M}]+` (qwen35). `false`: `\p{L}+` (qwen2, llama-bpe), so a combining mark is punctuation.
    pub(crate) marks_are_letters: bool,
    /// Digits per number pre-token: `\p{N}` is 1 (qwen35, qwen2); `\p{N}{1,3}` is 3 (llama-bpe).
    pub(crate) max_digits: usize,
    /// `true`: the case-aware word alternation of `gpt-4o` (S02-R047); the other fields are then unused.
    pub(crate) gpt4o: bool,
    /// `true`: the case-aware words and right-aligned digit groups of `tekken-num3` (ADR 0057); the other fields are then unused.
    pub(crate) tekken: bool,
    /// Not `Seq::None`: a list of regexes applied in order (the `deepseek-*` pre-tokenizers, S02-R048); the other fields are then unused.
    pub(crate) seq: Seq,
}

/// `qwen35` (S02-R004).
pub(crate) const QWEN35: Variant = Variant {
    marks_are_letters: true,
    max_digits: 1,
    gpt4o: false,
    tekken: false,
    seq: Seq::None,
};

/// `qwen2` (S02-R017): `\p{L}+` letters, single digits.
pub(crate) const QWEN2: Variant = Variant {
    marks_are_letters: false,
    max_digits: 1,
    gpt4o: false,
    tekken: false,
    seq: Seq::None,
};

/// `llama-bpe` (S02-R018): as `qwen2`, but digit runs of up to three.
pub(crate) const LLAMA3: Variant = Variant {
    marks_are_letters: false,
    max_digits: 3,
    gpt4o: false,
    tekken: false,
    seq: Seq::None,
};

/// `gpt-4o` (S02-R047).
pub(crate) const GPT4O: Variant = Variant {
    marks_are_letters: false,
    max_digits: 3,
    gpt4o: true,
    tekken: false,
    seq: Seq::None,
};

/// `tekken-num3` (ADR 0057): Mistral's Tekken words, digits in right-aligned groups of three.
pub(crate) const TEKKEN_NUM3: Variant = Variant {
    marks_are_letters: false,
    max_digits: 3,
    gpt4o: false,
    tekken: true,
    seq: Seq::None,
};

/// `deepseek-llm` (S02-R048).
pub(crate) const DEEPSEEK_LLM: Variant = seq_variant(Seq::Llm);
/// `deepseek-coder` (S02-R048).
pub(crate) const DEEPSEEK_CODER: Variant = seq_variant(Seq::Coder);
/// `deepseek-v3` (S02-R048).
pub(crate) const DEEPSEEK_V3: Variant = seq_variant(Seq::V3);

const fn seq_variant(seq: Seq) -> Variant {
    Variant {
        marks_are_letters: false,
        max_digits: 0,
        gpt4o: false,
        tekken: false,
        seq,
    }
}

impl Variant {
    fn letter(self, c: char) -> bool {
        is_letter(c) || (self.marks_are_letters && is_mark(c))
    }
}

fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Byte length of the longest prefix of `s` whose characters all satisfy `f`.
fn run_len(s: &str, f: impl Fn(char) -> bool) -> usize {
    s.chars().take_while(|&x| f(x)).map(char::len_utf8).sum()
}

/// Number of bytes of the contraction at the start of `s` (`'s 't 're 've 'm 'll 'd`, case-insensitive), or 0.
fn contraction(s: &str) -> usize {
    let b = s.as_bytes();
    if b.first() != Some(&b'\'') {
        return 0;
    }
    let lower = |i: usize| b.get(i).map(u8::to_ascii_lowercase);
    match (lower(1), lower(2)) {
        (Some(b's' | b't' | b'm' | b'd'), _) => 2,
        (Some(b'r'), Some(b'e')) | (Some(b'v'), Some(b'e')) | (Some(b'l'), Some(b'l')) => 3,
        _ => 0,
    }
}

/// Splits `text` into `qwen35` pre-tokens; the pieces concatenate back to `text` (S02-R004).
#[must_use]
pub fn pretokenize(text: &str) -> Vec<&str> {
    split(QWEN35, text)
}

/// Splits `text` with the given variant; the pieces concatenate back to `text`.
pub(crate) fn split(v: Variant, text: &str) -> Vec<&str> {
    if v.seq != Seq::None {
        return pretok_seq::split(v.seq, text);
    }
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        if v.tekken {
            pos += tekken_digits(&text[pos..], &mut out);
            if pos == text.len() {
                break;
            }
        }
        let len = match_at(v, &text[pos..]).max(1);
        out.push(&text[pos..pos + len]);
        pos += len;
    }
    out
}

fn match_at(v: Variant, s: &str) -> usize {
    if v.gpt4o {
        return match_gpt4o(s);
    }
    if v.tekken {
        return match_tekken(s);
    }
    // 1. contractions
    let n = contraction(s);
    if n > 0 {
        return n;
    }
    let mut it = s.chars();
    let Some(c) = it.next() else { return 0 };
    // 2. optional char that is neither newline, letter nor number, then letters
    if !is_nl(c) && !is_letter(c) && !is_number(c) {
        let after = c.len_utf8();
        let run = run_len(&s[after..], |x| v.letter(x));
        if run > 0 {
            return after + run;
        }
        // backtrack: without the optional char the run must start at c itself (possible only for a mark in qwen35)
        if v.letter(c) {
            return run_len(s, |x| v.letter(x));
        }
    } else if v.letter(c) {
        return run_len(s, |x| v.letter(x));
    }
    // 3. up to `max_digits` numbers
    if is_number(c) {
        return s
            .chars()
            .take(v.max_digits)
            .take_while(|&x| is_number(x))
            .map(char::len_utf8)
            .sum();
    }
    // 4. optional space, punctuation run, newlines
    {
        let lead = usize::from(c == ' ');
        let rest = &s[lead..];
        let punct = run_len(rest, |x| !is_space(x) && !v.letter(x) && !is_number(x));
        if punct > 0 {
            let nls = rest[punct..].chars().take_while(|&x| is_nl(x)).count();
            return lead + punct + nls; // \r and \n are one byte each
        }
    }
    // 5-7. whitespace
    if is_space(c) {
        return whitespace(s, c);
    }
    c.len_utf8()
}

/// Alternatives 5-7: `\s*[\r\n]+`, `\s+(?!\S)`, `\s+` at a whitespace character `c` (else one character).
fn whitespace(s: &str, c: char) -> usize {
    if is_space(c) {
        let ws = run_len(s, is_space);
        // 5. \s*[\r\n]+ : up to and including the last newline of the run
        if let Some(last_nl) = s[..ws].rfind(['\r', '\n']) {
            return last_nl + 1;
        }
        // 6. \s+(?!\S): the whole run if followed by end, else all but its last char (if that leaves one)
        if ws == s.len() {
            return ws;
        }
        let last = s[..ws].chars().next_back().map_or(0, char::len_utf8);
        if ws > last {
            return ws - last;
        }
        // 7. \s+
        return ws;
    }
    c.len_utf8()
}

/// `gpt-4o` (S02-R047): the case-aware word alternation of llama.cpp's `LLAMA_VOCAB_PRE_TYPE_GPT4O`, then digit runs of
/// up to three, punctuation runs (a trailing `[\r\n/]*`) and whitespace.
///
/// The two word alternatives are
/// `[^\r\n\p{L}\p{N}]?((?=\p{L})[^a-z])*((?=\p{L})[^A-Z])+(?:'[sS]|...)?` and
/// `[^\r\n\p{L}\p{N}]?((?=\p{L})[^a-z])+((?=\p{L})[^A-Z])*(?:'[sS]|...)?`.
/// With `U` the letters that are not `a-z` and `L` the letters that are not `A-Z`: the first is `U* L+`, the second `U+ L*`,
/// each after an optional prefix character that is not a newline, letter or number. Uppercase ASCII letters are only `U`,
/// lowercase ASCII only `L`, every other letter (caseless scripts, accented letters) both.
pub(crate) fn match_gpt4o(s: &str) -> usize {
    let Some(c) = s.chars().next() else { return 0 };
    let word = word_gpt4o(s);
    if word > 0 {
        return word;
    }
    // numbers: up to three
    if is_number(c) {
        return s
            .chars()
            .take(3)
            .take_while(|&x| is_number(x))
            .map(char::len_utf8)
            .sum();
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*` (marks are punctuation here)
    {
        let lead = usize::from(c == ' ');
        let rest = &s[lead..];
        let punct = run_len(rest, |x| !is_space(x) && !is_letter(x) && !is_number(x));
        if punct > 0 {
            let tail = rest[punct..]
                .chars()
                .take_while(|&x| is_nl(x) || x == '/')
                .count();
            return lead + punct + tail; // `\r`, `\n` and `/` are one byte each
        }
    }
    whitespace(s, c)
}

/// The two case-aware word alternatives of `gpt-4o` with their optional prefix and trailing contraction, or 0.
fn word_gpt4o(s: &str) -> usize {
    word_cased(
        s,
        |c| is_letter(c) && !c.is_ascii_lowercase(),
        |c| is_letter(c) && !c.is_ascii_uppercase(),
        true,
    )
}

/// The two case-aware word alternatives `P? U* L+` and `P? U+ L*` (`P` is a character that is not a newline, letter or
/// number; `U` and `L` are the given predicates, which may overlap), with the contractions after them when `contractions`.
/// Returns the length of the match at the start of `s`, or 0.
fn word_cased(
    s: &str,
    upper: impl Fn(char) -> bool,
    lower: impl Fn(char) -> bool,
    contractions: bool,
) -> usize {
    let Some(c) = s.chars().next() else { return 0 };
    // the body at byte `start`: `U* L+` (greedy `U*` backtracking to the last position where an L can begin) or, when no L
    // is reachable, `U+ L*`; 0 when neither matches
    let body_len = |start: usize| -> usize {
        let body = &s[start..];
        let u_chars: Vec<(usize, char)> =
            body.char_indices().take_while(|&(_, x)| upper(x)).collect();
        let after_u = u_chars.last().map_or(0, |&(i, x)| i + x.len_utf8());
        let found = if body[after_u..].chars().next().is_some_and(&lower) {
            Some(after_u)
        } else {
            u_chars
                .iter()
                .rev()
                .find(|&&(_, x)| lower(x))
                .map(|&(i, _)| i)
        };
        let end = if let Some(at) = found {
            at + run_len(&body[at..], &lower)
        } else if !u_chars.is_empty() {
            after_u + run_len(&body[after_u..], &lower)
        } else {
            return 0;
        };
        let tail = if contractions {
            contraction(&body[end..])
        } else {
            0
        };
        start + end + tail
    };
    // the optional prefix is greedy; when the body fails after it, the match may start at `c` itself if `c` is a cased
    // character that the prefix class also admits (a combining mark)
    if !is_nl(c) && !is_letter(c) && !is_number(c) {
        let n = body_len(c.len_utf8());
        if n > 0 {
            return n;
        }
        if upper(c) || lower(c) {
            return body_len(0);
        }
        return 0;
    }
    body_len(0)
}

/// `Lu | Lt | Lm | Lo | M`: the characters of a Tekken word's upper-case part.
fn tekken_upper(c: char) -> bool {
    crate::unicode::is_upper_cat(c)
        || crate::unicode::is_title(c)
        || crate::unicode::is_modifier(c)
        || crate::unicode::is_other_letter(c)
        || is_mark(c)
}

/// `Ll | Lm | Lo | M`: the characters of a Tekken word's lower-case part.
fn tekken_lower(c: char) -> bool {
    crate::unicode::is_lower_cat(c)
        || crate::unicode::is_modifier(c)
        || crate::unicode::is_other_letter(c)
        || is_mark(c)
}

/// Cuts the digit run at the start of `s` into `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`: groups of three from its right end, so only
/// the first can be shorter. Returns the run's bytes. The run is taken whole: finding its end again for every group makes a
/// long one quadratic.
fn tekken_digits<'a>(s: &'a str, out: &mut Vec<&'a str>) -> usize {
    let digits = s.chars().take_while(|&x| is_number(x)).count();
    let mut group = if digits % 3 == 0 { 3 } else { digits % 3 };
    let (mut from, mut at) = (0, 0);
    for c in s.chars().take(digits) {
        at += c.len_utf8();
        group -= 1;
        if group == 0 {
            out.push(&s[from..at]);
            from = at;
            group = 3;
        }
    }
    at
}

/// `tekken-num3` (ADR 0057): llama.cpp's `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`, the o200k word alternation without contractions,
/// then digits ([`tekken_digits`], which [`split`] has taken before it comes here), punctuation runs with a trailing `[\r\n/]*`,
/// and whitespace.
pub(crate) fn match_tekken(s: &str) -> usize {
    let Some(c) = s.chars().next() else { return 0 };
    let word = word_cased(s, tekken_upper, tekken_lower, false);
    if word > 0 {
        return word;
    }
    {
        let lead = usize::from(c == ' ');
        let rest = &s[lead..];
        let punct = run_len(rest, |x| !is_space(x) && !is_letter(x) && !is_number(x));
        if punct > 0 {
            let tail = rest[punct..]
                .chars()
                .take_while(|&x| is_nl(x) || x == '/')
                .count();
            return lead + punct + tail;
        }
    }
    whitespace(s, c)
}
