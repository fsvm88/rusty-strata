//! The `qwen35` pre-tokenizer (S02-R004), hand-written because the regex needs a lookahead and backtracking.
//!
//! Equivalent to this ordered alternation (first match at the current position wins):
//! `'s|'t|'re|'ve|'m|'ll|'d` (ASCII case-insensitive) | `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` | `\p{N}` |
//! ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` | `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`

use crate::unicode::{is_letter, is_mark, is_number, is_space};

fn is_lm(c: char) -> bool {
    is_letter(c) || is_mark(c)
}

fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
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

/// Splits `text` into pre-tokens; the pieces concatenate back to `text`.
#[must_use]
pub fn pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let len = match_at(&text[pos..]);
        debug_assert!(len > 0, "pre-tokenizer must make progress");
        out.push(&text[pos..pos + len.max(1)]);
        pos += len.max(1);
    }
    out
}

fn match_at(s: &str) -> usize {
    // 1. contractions
    let n = contraction(s);
    if n > 0 {
        return n;
    }
    let mut it = s.chars();
    let c = it.next().expect("non-empty");
    // 2. optional non-letter/number/newline char, then letters/marks
    if !is_nl(c) && !is_letter(c) && !is_number(c) {
        let after = c.len_utf8();
        let run: usize = s[after..]
            .chars()
            .take_while(|&x| is_lm(x))
            .map(char::len_utf8)
            .sum();
        if run > 0 {
            return after + run;
        }
        // backtrack: without the optional char the run must start at c itself (only possible for a mark)
        if is_mark(c) {
            return s
                .chars()
                .take_while(|&x| is_lm(x))
                .map(char::len_utf8)
                .sum();
        }
    } else if is_lm(c) {
        return s
            .chars()
            .take_while(|&x| is_lm(x))
            .map(char::len_utf8)
            .sum();
    }
    // 3. one number
    if is_number(c) {
        return c.len_utf8();
    }
    // 4. optional space, punctuation run, newlines
    {
        let lead = usize::from(c == ' ');
        let rest = &s[lead..];
        let punct: usize = rest
            .chars()
            .take_while(|&x| !is_space(x) && !is_lm(x) && !is_number(x))
            .map(char::len_utf8)
            .sum();
        if punct > 0 {
            let nls: usize = rest[punct..].chars().take_while(|&x| is_nl(x)).count();
            return lead + punct + nls; // \r and \n are one byte each
        }
    }
    // 5-7. whitespace
    if is_space(c) {
        let ws: usize = s
            .chars()
            .take_while(|&x| is_space(x))
            .map(char::len_utf8)
            .sum();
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
