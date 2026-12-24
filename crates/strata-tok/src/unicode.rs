//! Unicode classes used by the pre-tokenizer: `\p{L}`, `\p{M}`, `\p{N}`, `\s` (S02-R005).
//! Tables come from the reference regex engine and are verified against llama.cpp over every code point.

use crate::unicode_case_tables::{LOWER, MODIFIER, OTHER, TITLE, UPPER};
use crate::unicode_tables::{LETTER, MARK, NUMBER, PUNCT, SPACE, SYMBOL};

fn in_ranges(table: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    table
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `\p{L}`
#[must_use]
pub fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        in_ranges(&LETTER, c)
    }
}

/// `\p{M}`
#[must_use]
pub fn is_mark(c: char) -> bool {
    !c.is_ascii() && in_ranges(&MARK, c)
}

/// `\p{N}`
#[must_use]
pub fn is_number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_ranges(&NUMBER, c)
    }
}

/// `\p{P}` (S02-R048; the table is needed by the `deepseek-*` pre-tokenizers only).
#[must_use]
pub fn is_punct(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_punctuation() && !is_symbol(c)
    } else {
        in_ranges(&PUNCT, c)
    }
}

/// `\p{S}` (S02-R048).
#[must_use]
pub fn is_symbol(c: char) -> bool {
    if c.is_ascii() {
        matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~')
    } else {
        in_ranges(&SYMBOL, c)
    }
}

/// `\p{Lu}` (ADR 0057).
#[must_use]
pub fn is_upper_cat(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_uppercase()
    } else {
        in_ranges(&UPPER, c)
    }
}

/// `\p{Ll}` (ADR 0057).
#[must_use]
pub fn is_lower_cat(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_lowercase()
    } else {
        in_ranges(&LOWER, c)
    }
}

/// `\p{Lt}` (ADR 0057).
#[must_use]
pub fn is_title(c: char) -> bool {
    !c.is_ascii() && in_ranges(&TITLE, c)
}

/// `\p{Lm}` (ADR 0057).
#[must_use]
pub fn is_modifier(c: char) -> bool {
    !c.is_ascii() && in_ranges(&MODIFIER, c)
}

/// `\p{Lo}` (ADR 0057).
#[must_use]
pub fn is_other_letter(c: char) -> bool {
    !c.is_ascii() && in_ranges(&OTHER, c)
}

/// `\s` as the reference engine defines it (includes U+001C..U+001F and U+0085).
#[must_use]
pub fn is_space(c: char) -> bool {
    in_ranges(&SPACE, c)
}

/// FNV-1a digest of the class bits of every non-surrogate code point (bit0 L, bit1 M, bit2 N, bit3 space).
#[must_use]
pub fn class_digest() -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for cp in 0..0x11_0000u32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let b = u8::from(is_letter(c))
            | (u8::from(is_mark(c)) << 1)
            | (u8::from(is_number(c)) << 2)
            | (u8::from(is_space(c)) << 3);
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    h
}
