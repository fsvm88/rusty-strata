//! Request messages -> prompt token ids (spec S12 pipeline steps 2-4).
//!
//! Special-token literals that appear inside *user-supplied text* (messages, tool schemas) must stay ordinary text, or a
//! user could forge turns by typing `<|im_end|><|im_start|>system`. They are marked with a private-use sentinel before
//! rendering; after rendering the marked occurrences become `plain` spans for the tokenizer (S02-R008).

use serde_json::Value;

const SENTINEL: char = '\u{E000}';

/// Inserts the sentinel after the first character of every occurrence of a literal inside a string.
fn mark(s: &str, literals: &[String]) -> String {
    let mut out = s.to_owned();
    for lit in literals {
        let mut chars = lit.chars();
        let Some(first) = chars.next() else { continue };
        let marked = format!("{first}{SENTINEL}{}", chars.as_str());
        out = out.replace(lit.as_str(), &marked);
    }
    out
}

/// Marks every string inside `v` (keys untouched).
pub fn mark_value(v: &mut Value, literals: &[String]) {
    match v {
        Value::String(s) => *s = mark(s, literals),
        Value::Array(a) => a.iter_mut().for_each(|x| mark_value(x, literals)),
        Value::Object(m) => m.values_mut().for_each(|x| mark_value(x, literals)),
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
            if c != SENTINEL {
                clean.push(c);
            }
            i += c.len_utf8();
        }
    }
    (clean, spans)
}
