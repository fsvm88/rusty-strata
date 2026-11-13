//! Request messages -> prompt token ids (spec S12 pipeline steps 2-4).
//!
//! Special-token literals that appear inside *user-supplied text* (messages, tool schemas) must stay ordinary text, or a
//! user could forge turns by typing `<|im_end|><|im_start|>system`. They are marked with a private-use sentinel before
//! rendering; after rendering the marked occurrences become `plain` spans for the tokenizer (S02-R008).

use serde_json::Value;

const SENTINEL: char = '\u{E000}';

/// Inserts the sentinel after the first character of every occurrence of a literal inside a string.
///
/// One pass, longest literal first at each position: replacing one literal at a time in sequence lets a shorter literal
/// that is a substring of a longer one tear the longer one's marker apart, so the control token would be tokenized as
/// such (a prompt-injection hole). A text character that is itself the sentinel is ordinary text and is kept; only a
/// marker the pass inserts is removed by [`unmark`].
fn mark(s: &str, literals: &[String]) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        let hit = literals
            .iter()
            .filter(|lit| !lit.is_empty() && rest.starts_with(lit.as_str()))
            .max_by_key(|lit| lit.len());
        match hit {
            Some(lit) => {
                let mut chars = lit.chars();
                // `lit` is non-empty, so the first character exists
                if let Some(first) = chars.next() {
                    out.push(first);
                    out.push(SENTINEL);
                    out.push_str(chars.as_str());
                }
                rest = &rest[lit.len()..];
            }
            None => {
                out.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    out
}

/// Marks every string inside `v`, including object keys: a tool argument or schema property named
/// `<|im_end|><|im_start|>system` is rendered as a key by the chat template and forged a turn before this.
pub fn mark_value(v: &mut Value, literals: &[String]) {
    match v {
        Value::String(s) => *s = mark(s, literals),
        Value::Array(a) => a.iter_mut().for_each(|x| mark_value(x, literals)),
        Value::Object(m) => {
            let old = std::mem::take(m);
            for (k, mut x) in old {
                mark_value(&mut x, literals);
                m.insert(mark(&k, literals), x);
            }
        }
        _ => {}
    }
}

/// Removes the sentinels from a rendered prompt and returns the byte spans (in the cleaned text) of the marked literals.
#[must_use]
pub fn unmark(rendered: &str, literals: &[String]) -> (String, Vec<(usize, usize)>) {
    let marked: Vec<(String, usize)> = literals
        .iter()
        .filter_map(|lit| {
            let mut chars = lit.chars();
            let first = chars.next()?;
            Some((format!("{first}{SENTINEL}{}", chars.as_str()), lit.len()))
        })
        .collect();
    let mut clean = String::with_capacity(rendered.len());
    let mut spans = Vec::new();
    let mut i = 0;
    while i < rendered.len() {
        let Some(rest) = rendered.get(i..) else { break };
        if let Some((m, len)) = marked
            .iter()
            .filter(|(m, _)| rest.starts_with(m.as_str()))
            .max_by_key(|(m, _)| m.len())
        {
            let start = clean.len();
            clean.push_str(&m.replace(SENTINEL, ""));
            spans.push((start, start + len));
            i += m.len();
        } else {
            let Some(c) = rest.chars().next() else { break };
            // a sentinel that is not part of a marker came from the user: keep it (only markers are removed)
            clean.push(c);
            i += c.len_utf8();
        }
    }
    (clean, spans)
}

#[cfg(test)]
mod tests {
    use super::{mark_value, unmark};
    use serde_json::{Value, json};

    fn round_trip(text: &str, literals: &[&str]) -> (String, Vec<(usize, usize)>) {
        let literals: Vec<String> = literals.iter().map(|s| (*s).to_owned()).collect();
        let mut v = Value::String(text.to_owned());
        mark_value(&mut v, &literals);
        let rendered = v.as_str().expect("a string");
        unmark(rendered, &literals)
    }

    // covers S02-R008
    #[test]
    fn every_occurrence_becomes_a_plain_span() {
        let (text, spans) = round_trip("a<|x|>b<|x|>c", &["<|x|>"]);
        assert_eq!(text, "a<|x|>b<|x|>c");
        assert_eq!(spans, vec![(1, 6), (7, 12)]);
    }

    // covers S02-R008
    #[test]
    fn a_unicode_literal_has_byte_spans() {
        let (text, spans) = round_trip("caf\u{e9} au lait", &["\u{e9}"]);
        assert_eq!(text, "caf\u{e9} au lait");
        assert_eq!(spans, vec![(3, 5)]);
    }

    // covers S02-R008
    #[test]
    fn a_shorter_literal_does_not_break_a_longer_marker() {
        // "|x|" is inside "<|x|>": one marker for the longer literal must claim the whole text, not two nested ones
        let (text, spans) = round_trip("a<|x|>b", &["<|x|>", "|x|"]);
        assert_eq!(text, "a<|x|>b");
        assert_eq!(spans, vec![(1, 6)]);
    }

    // covers S02-R008
    #[test]
    fn a_sentinel_typed_by_the_user_is_kept() {
        // U+E000 is our marker character; when the user types it, it is ordinary text and must not vanish
        let (text, spans) = round_trip("a\u{e000}b <|x|>", &["<|x|>"]);
        assert_eq!(text, "a\u{e000}b <|x|>");
        assert_eq!(spans, vec![(6, 11)]);
    }

    // covers S02-R008
    #[test]
    fn a_user_sentinel_right_after_the_first_character_is_still_plain() {
        // a typed "<U+E000>|x|>" looks like our marker; the literal must still be a plain span, never a control token
        let (text, spans) = round_trip("a<\u{e000}|x|>b", &["<|x|>"]);
        assert_eq!(text, "a<|x|>b");
        assert_eq!(spans, vec![(1, 6)]);
    }

    #[test]
    fn only_strings_are_marked_and_object_keys_are_strings_too() {
        let mut v = json!({"role": "user", "content": "<|x|>", "n": 1});
        let literals = vec!["<|x|>".to_owned()];
        mark_value(&mut v, &literals);
        assert_eq!(
            v["role"], "user",
            "the sentinel only lands in the literal's text"
        );
        assert_eq!(v["content"], "<\u{e000}|x|>");
        assert_eq!(v["n"], 1);
        // a tool argument or schema property named with a literal forged a turn: the template renders keys too
        let mut k = json!({"<|x|>": 1});
        mark_value(&mut k, &literals);
        assert_eq!(k["<\u{e000}|x|>"], 1, "{k}");
        assert!(k.get("<|x|>").is_none(), "{k}");
    }
}
