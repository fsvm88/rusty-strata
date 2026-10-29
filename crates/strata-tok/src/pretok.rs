//! Hand-written pre-tokenizers (S02-R004 `qwen35`, S02-R017 `qwen2`, S02-R018 `llama-bpe`), spelled out because the regexes
//! need a lookahead (`\s+(?!\S)`) and backtracking, which the `regex` crate lacks. The pattern text of each entry is in the
//! registry (`registry.rs`), with its llama.cpp source lines.
//!
//! Each splitter is the ordered alternation below; the first alternative that matches at the current position wins:
//! `'s|'t|'re|'ve|'m|'ll|'d` (ASCII case-insensitive) | `[^\r\n\p{L}\p{N}]?LETTER+` | `\p{N}{1,D}` | ` ?[^\s\p{L}\p{N}]+[\r\n]*`
//! (with `\p{M}` also excluded from the punctuation class when `LETTER` includes marks) | `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`.
//! `LETTER` is `\p{L}` or `[\p{L}\p{M}]`; `D` is 1 or 3.

use crate::unicode::{is_letter, is_mark, is_number, is_space};

/// Which variant of the shared alternation a pre-tokenizer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Variant {
    /// `true`: letter runs are `[\p{L}\p{M}]+` (qwen35). `false`: `\p{L}+` (qwen2, llama-bpe), so a combining mark is punctuation.
    pub(crate) marks_are_letters: bool,
    /// Digits per number pre-token: `\p{N}` is 1 (qwen35, qwen2); `\p{N}{1,3}` is 3 (llama-bpe).
    pub(crate) max_digits: usize,
}

/// `qwen35` (S02-R004).
pub(crate) const QWEN35: Variant = Variant {
    marks_are_letters: true,
    max_digits: 1,
};

/// `qwen2` (S02-R017): `\p{L}+` letters, single digits.
pub(crate) const QWEN2: Variant = Variant {
    marks_are_letters: false,
    max_digits: 1,
};

/// `llama-bpe` (S02-R018): as `qwen2`, but digit runs of up to three.
pub(crate) const LLAMA3: Variant = Variant {
    marks_are_letters: false,
    max_digits: 3,
};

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
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let len = match_at(v, &text[pos..]).max(1);
        out.push(&text[pos..pos + len]);
        pos += len;
    }
    out
}

fn match_at(v: Variant, s: &str) -> usize {
    // 1. contractions
    let n = contraction(s);
    if n > 0 {
        return n;
    }
    let mut it = s.chars();
    let c = it.next().expect("non-empty");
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
