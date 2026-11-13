//! The multi-regex pre-tokenizers of llama.cpp (`deepseek-llm`, `deepseek-coder`, `deepseek-v3`; S02-R048).
//!
//! llama.cpp applies a *list* of regexes in order (`unicode_regex_split`): the first regex splits the text into its matches
//! and the text between them (all of a gap stays one piece), the second splits each of those pieces the same way, and so on.
//! Two engine details shape the result and are reproduced here, not the textbook meaning of the patterns:
//!   * a regex that uses `\p{..}` runs on a "collapsed" copy of the text where every non-ASCII code point is replaced by its
//!     category (letter, mark, number, punctuation, symbol, whitespace as `\v`, else "other"); ASCII stays as it is and the
//!     ASCII classes are fixed sets. `\s` there is the C `isspace` set (space, `\t`, `\n`, `\v`, `\f`, `\r`), so U+001C..U+001F are
//!     not whitespace, while any non-ASCII whitespace is;
//!   * a regex without `\p{..}` runs on the code points, where every code point above 0x7F that is whitespace is first
//!     replaced by `\v` (so U+3000 is whitespace, not the punctuation range it appears in).
//!
//! Each pattern is written out below as a matcher returning the length of the match at the start of a string (0 for none).

use crate::unicode::{is_letter, is_mark, is_number, is_punct, is_space, is_symbol};

/// Which list of regexes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seq {
    /// Not a multi-regex pre-tokenizer.
    None,
    /// `deepseek-llm` (6 regexes).
    Llm,
    /// `deepseek-coder` (5 regexes).
    Coder,
    /// `deepseek-v3` (3 regexes).
    V3,
}

/// `\s` of the engine: C `isspace` for ASCII, the reference whitespace class above it.
fn sp(c: char) -> bool {
    if c.is_ascii() {
        matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
    } else {
        is_space(c)
    }
}

fn nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn run(s: &str, f: impl Fn(char) -> bool) -> usize {
    s.chars().take_while(|&c| f(c)).map(char::len_utf8).sum()
}

/// The CJK-ish range regexes: `[一-龥ࠀ-一가-퟿]+` (llm, coder) and `[一-龥぀-ゟ゠-ヿ]+` (v3).
fn cjk_old(u: u32) -> bool {
    matches!(u, 0x800..=0x9fa5 | 0xac00..=0xd7ff)
}

fn cjk_v3(u: u32) -> bool {
    matches!(u, 0x4e00..=0x9fa5 | 0x3040..=0x309f | 0x30a0..=0x30ff)
}

/// `\s?X+`: an optional whitespace character, then a run of `X`.
fn opt_space_run(s: &str, x: impl Fn(char) -> bool) -> usize {
    let Some(c) = s.chars().next() else { return 0 };
    if sp(c) {
        let r = run(&s[c.len_utf8()..], &x);
        if r > 0 {
            return c.len_utf8() + r;
        }
    }
    if x(c) { run(s, &x) } else { 0 }
}

/// `\s*[\r\n]+` then `\s+(?!\S)` then `\s+` at a whitespace character (0 otherwise).
fn whitespace(s: &str) -> usize {
    let ws = run(s, sp);
    if ws == 0 {
        return 0;
    }
    if let Some(last_nl) = s[..ws].rfind(['\r', '\n']) {
        return last_nl + 1;
    }
    if ws == s.len() {
        return ws;
    }
    let last = s[..ws].chars().next_back().map_or(0, char::len_utf8);
    if ws > last { ws - last } else { ws }
}

/// The third `deepseek-v3` regex.
fn v3_words(s: &str) -> usize {
    let Some(c) = s.chars().next() else { return 0 };
    // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    if c.is_ascii() && (is_punct(c) || is_symbol(c)) {
        let r = run(&s[1..], |x| x.is_ascii_alphabetic());
        if r > 0 {
            return 1 + r;
        }
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    let lm = |x: char| is_letter(x) || is_mark(x);
    if !nl(c) && !is_letter(c) && !is_punct(c) && !is_symbol(c) {
        let r = run(&s[c.len_utf8()..], lm);
        if r > 0 {
            return c.len_utf8() + r;
        }
    }
    if lm(c) {
        return run(s, lm);
    }
    // ` ?[\p{P}\p{S}]+[\r\n]*`
    {
        let lead = usize::from(c == ' ');
        let rest = &s[lead..];
        let ps = run(rest, |x| is_punct(x) || is_symbol(x));
        if ps > 0 {
            let tail = rest[ps..].chars().take_while(|&x| nl(x)).count();
            return lead + ps + tail;
        }
    }
    whitespace(s)
}

/// One stage: splits every piece at the matches of `m` (length of the match at the start of a string, 0 for none); text
/// between matches is one piece. `at_end` marks matchers that need to know where the piece ends (`\s+$`).
fn stage<'a>(pieces: Vec<&'a str>, m: &dyn Fn(&str) -> usize) -> Vec<&'a str> {
    let mut out = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let mut gap = 0;
        let mut pos = 0;
        while pos < piece.len() {
            let n = m(&piece[pos..]);
            if n == 0 {
                pos += piece[pos..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            if pos > gap {
                out.push(&piece[gap..pos]);
            }
            out.push(&piece[pos..pos + n]);
            pos += n;
            gap = pos;
        }
        if gap < piece.len() {
            out.push(&piece[gap..]);
        }
    }
    out
}

/// `\s+$`: the trailing whitespace of the piece, as the match of the whole remainder when it is all whitespace.
fn trailing_space(s: &str) -> usize {
    if s.chars().all(sp) { s.len() } else { 0 }
}

/// A class of the code-point (non-collapsed) regexes: code points above 0x7F that are whitespace were replaced by `\v`.
fn wclass(c: char, f: impl Fn(u32) -> bool) -> bool {
    !(!c.is_ascii() && is_space(c)) && f(c as u32)
}

/// The explicit letter class of the first `deepseek-llm` word regex (`A-Za-z` and the listed ranges, `pretok_seq` tests pin it).
fn llm_letter(c: char) -> bool {
    wclass(c, |u| {
        matches!(u, 0x41..=0x5a | 0x61..=0x7a)
            || LLM_LETTERS
                .binary_search_by(|&(lo, hi)| {
                    if u < lo {
                        std::cmp::Ordering::Greater
                    } else if u > hi {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .is_ok()
    })
}

/// The punctuation class of the second `deepseek-llm` regex: `[!-/:-~！-／：-～‘-‟　-。]`.
fn llm_punct(c: char) -> bool {
    wclass(
        c,
        |u| matches!(u, 0x21..=0x2f | 0x3a..=0x7e | 0xff01..=0xff0f | 0xff1a..=0xff5e | 0x2018..=0x201f | 0x3000..=0x3002),
    )
}

/// Splits `text` with the list of regexes `seq`; the pieces concatenate back to `text`.
pub(crate) fn split(seq: Seq, text: &str) -> Vec<&str> {
    let one = if text.is_empty() { vec![] } else { vec![text] };
    let newline = |s: &str| usize::from(s.starts_with(['\r', '\n']));
    match seq {
        Seq::None => one,
        Seq::V3 => {
            // \p{N}{1,3}
            let p = stage(one, &|s| {
                s.chars()
                    .take(3)
                    .take_while(|&c| is_number(c))
                    .map(char::len_utf8)
                    .sum()
            });
            let p = stage(p, &|s| run(s, |c| wclass(c, cjk_v3)));
            stage(p, &v3_words)
        }
        Seq::Llm => {
            let p = stage(one, &newline);
            let p = stage(p, &|s| opt_space_run(s, llm_letter));
            let p = stage(p, &|s| opt_space_run(s, llm_punct));
            let p = stage(p, &trailing_space);
            let p = stage(p, &|s| run(s, |c| wclass(c, cjk_old)));
            stage(p, &|s| run(s, is_number))
        }
        Seq::Coder => {
            let p = stage(one, &newline);
            let p = stage(p, &|s| opt_space_run(s, is_letter));
            let p = stage(p, &|s| opt_space_run(s, is_punct));
            let p = stage(p, &|s| run(s, |c| wclass(c, cjk_old)));
            stage(p, &|s| {
                usize::from(s.chars().next().is_some_and(is_number))
                    * s.chars().next().map_or(0, char::len_utf8)
            })
        }
    }
}

/// The ranges of the explicit letter class in the first `deepseek-llm` word regex beyond `A-Za-z`, sorted (llama-vocab.cpp,
/// `LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM`). Re-derived from that source text by hand and exercised by the
/// `pretok_seq.json` corpus; a standalone test would need the upstream checkout, which is not a test dependency.
const LLM_LETTERS: [(u32, u32); 85] = [
    (0xb5, 0xb5),
    (0xc0, 0xd6),
    (0xd8, 0xf6),
    (0xf8, 0x1ba),
    (0x1bc, 0x1bf),
    (0x1c4, 0x293),
    (0x295, 0x2af),
    (0x370, 0x373),
    (0x376, 0x376),
    (0x377, 0x377),
    (0x37b, 0x37d),
    (0x37f, 0x37f),
    (0x386, 0x386),
    (0x388, 0x38a),
    (0x38c, 0x38c),
    (0x38e, 0x3a1),
    (0x3a3, 0x3f5),
    (0x3f7, 0x481),
    (0x48a, 0x52f),
    (0x531, 0x556),
    (0x10a0, 0x10c5),
    (0x13a0, 0x13f5),
    (0x13f8, 0x13fd),
    (0x1c90, 0x1cba),
    (0x1cbd, 0x1cbf),
    (0x1d00, 0x1d2b),
    (0x1d6b, 0x1d77),
    (0x1d79, 0x1d9a),
    (0x1e00, 0x1f15),
    (0x1f18, 0x1f1d),
    (0x1f20, 0x1f45),
    (0x1f48, 0x1f4d),
    (0x1f50, 0x1f57),
    (0x1f59, 0x1f59),
    (0x1f5b, 0x1f5b),
    (0x1f5d, 0x1f5d),
    (0x1f5f, 0x1f7d),
    (0x1f80, 0x1fb4),
    (0x1fb6, 0x1fbc),
    (0x1fbe, 0x1fbe),
    (0x1fc2, 0x1fc4),
    (0x1fc6, 0x1fcc),
    (0x1fd0, 0x1fd3),
    (0x1fd6, 0x1fdb),
    (0x1fe0, 0x1fec),
    (0x1ff2, 0x1ff4),
    (0x1ff6, 0x1ffc),
    (0x2102, 0x2102),
    (0x2107, 0x2107),
    (0x210a, 0x2113),
    (0x2115, 0x2115),
    (0x2119, 0x211d),
    (0x2124, 0x2124),
    (0x2126, 0x2126),
    (0x2128, 0x2128),
    (0x212a, 0x212d),
    (0x212f, 0x2134),
    (0x2139, 0x2139),
    (0x213c, 0x213f),
    (0x2145, 0x2149),
    (0x214e, 0x214e),
    (0x2183, 0x2183),
    (0x2184, 0x2184),
    (0x2c00, 0x2c7b),
    (0x2c7e, 0x2ce4),
    (0x2ceb, 0x2cee),
    (0x2cf2, 0x2cf2),
    (0x2cf3, 0x2cf3),
    (0xa640, 0xa66d),
    (0xa680, 0xa69b),
    (0xa722, 0xa76f),
    (0xa771, 0xa787),
    (0xa78b, 0xa78e),
    (0xab70, 0xabbf),
    (0xfb00, 0xfb06),
    (0xfb13, 0xfb17),
    (0xff21, 0xff3a),
    (0xff41, 0xff5a),
    (0x10400, 0x1044f),
    (0x104b0, 0x104d3),
    (0x104d8, 0x104fb),
    (0x10c80, 0x10cb2),
    (0x10cc0, 0x10cf2),
    (0x118a0, 0x118df),
    (0x1e900, 0x1e943),
];
