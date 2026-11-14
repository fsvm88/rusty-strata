//! Request messages -> prompt token ids (spec S12 pipeline steps 2-4).
//!
//! Special-token literals that appear inside *user-supplied text* (messages, tool schemas) must stay ordinary text, or a
//! user could forge turns by typing `<|im_end|><|im_start|>system`. They are marked with a private-use sentinel before
//! rendering; after rendering the marked occurrences become `plain` spans for the tokenizer (S02-R008).

use std::collections::HashMap;

use serde_json::Value;

const SENTINEL: char = '\u{E000}';
/// Longest literal the marker tries to match. A real special token is short; a hostile vocabulary entry of megabytes
/// would otherwise make every position of an 8 MiB prompt a megabyte scan.
const MAX_LITERAL_BYTES: usize = 4096;

/// A byte trie over the literals (or over their marked spellings). One build per request: the old scan tested every
/// literal at every position, so a prompt that repeats special text was O(text * literals), i.e. minutes of CPU for a
/// hostile vocabulary with the 4096-literal cap.
struct LitTrie {
    nodes: Vec<HashMap<u8, usize>>,
    /// `(marker bytes, clean bytes)` at a terminal node.
    terminal: Vec<Option<(usize, usize)>>,
}

impl LitTrie {
    fn new<'a>(entries: impl Iterator<Item = (&'a str, usize)>) -> Self {
        let mut t = Self {
            nodes: vec![HashMap::new()],
            terminal: vec![None],
        };
        for (text, clean) in entries {
            if text.is_empty() || text.len() > MAX_LITERAL_BYTES {
                continue;
            }
            let mut node = 0;
            for &b in text.as_bytes() {
                let next = match t.nodes[node].get(&b) {
                    Some(&next) => next,
                    None => {
                        let next = t.nodes.len();
                        t.nodes.push(HashMap::new());
                        t.terminal.push(None);
                        t.nodes[node].insert(b, next);
                        next
                    }
                };
                node = next;
            }
            t.terminal[node] = Some((text.len(), clean));
        }
        t
    }

    /// The longest entry that starts at byte `at`: `(marker bytes, clean bytes)`.
    fn longest(&self, text: &str, at: usize) -> Option<(usize, usize)> {
        let bytes = text.as_bytes();
        let (mut node, mut best, mut j) = (0, None, at);
        while j < bytes.len() {
            let Some(&next) = self.nodes[node].get(&bytes[j]) else {
                break;
            };
            node = next;
            j += 1;
            if let Some(t) = self.terminal[node] {
                best = Some(t);
            }
        }
        best
    }
}

/// Inserts the sentinel after the first character of every occurrence of a literal inside a string.
///
/// One pass, longest literal first at each position: replacing one literal at a time in sequence lets a shorter literal
/// that is a substring of a longer one tear the longer one's marker apart, so the control token would be tokenized as
/// such (a prompt-injection hole). A text character that is itself the sentinel is ordinary text and is kept; only a
/// marker the pass inserts is removed by [`unmark`].
fn mark_with(s: &str, trie: &LitTrie) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        if let Some((n, _)) = trie.longest(s, i) {
            let first = s[i..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&s[i..i + first]);
            out.push(SENTINEL);
            out.push_str(&s[i + first..i + n]);
            i += n;
        } else {
            let len = s[i..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&s[i..i + len]);
            i += len;
        }
    }
    out
}

/// Marks every string inside `v`, including object keys: a tool argument or schema property named
/// `<|im_end|><|im_start|>system` is rendered as a key by the chat template and forged a turn before this.
pub fn mark_value(v: &mut Value, literals: &[String]) {
    let trie = LitTrie::new(literals.iter().map(|l| (l.as_str(), l.len())));
    mark_value_with(v, &trie)
}

fn mark_value_with(v: &mut Value, trie: &LitTrie) {
    match v {
        Value::String(s) => *s = mark_with(s, trie),
        Value::Array(a) => a.iter_mut().for_each(|x| mark_value_with(x, trie)),
        Value::Object(m) => {
            let old = std::mem::take(m);
            for (k, mut x) in old {
                mark_value_with(&mut x, trie);
                m.insert(mark_with(&k, trie), x);
            }
        }
        _ => {}
    }
}

/// Removes the sentinels from a rendered prompt and returns the byte spans (in the cleaned text) of the marked literals.
#[must_use]
pub fn unmark(rendered: &str, literals: &[String]) -> (String, Vec<(usize, usize)>) {
    let entries: Vec<(String, usize)> = literals
        .iter()
        .filter_map(|lit| {
            let mut chars = lit.chars();
            let first = chars.next()?;
            Some((format!("{first}{SENTINEL}{}", chars.as_str()), lit.len()))
        })
        .collect();
    let trie = LitTrie::new(entries.iter().map(|(m, n)| (m.as_str(), *n)));
    let mut clean = String::with_capacity(rendered.len());
    let mut spans = Vec::new();
    let mut i = 0;
    while i < rendered.len() {
        if let Some((m, len)) = trie.longest(rendered, i) {
            let start = clean.len();
            for c in rendered[i..i + m].chars() {
                if c != SENTINEL {
                    clean.push(c);
                }
            }
            spans.push((start, start + len));
            i += m;
        } else {
            let Some(c) = rendered[i..].chars().next() else {
                break;
            };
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
    fn many_literals_and_occurrences_mark_and_unmark_in_one_pass() {
        let literals: Vec<String> = (0..1000).map(|i| format!("<|t{i}|>")).collect();
        let text = "<|t999|>x".repeat(10_000);
        let mut v = Value::String(text.clone());
        mark_value(&mut v, &literals);
        let marked = v.as_str().unwrap();
        assert_eq!(marked.matches('\u{e000}').count(), 10_000);
        let (clean, spans) = unmark(marked, &literals);
        assert_eq!(clean, text);
        assert_eq!(spans.len(), 10_000);
        assert_eq!(spans[0], (0, 8));
        assert_eq!(spans[1], (9, 17));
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
