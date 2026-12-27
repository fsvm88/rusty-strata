//! Splits the model's text into reasoning (`<think>..</think>`) and content, never emitting a partial tag. A reply that *starts* with
//! `[THINK]` (Mistral's form, S27-R012) is split on `[THINK]..[/THINK]` instead.

const CLOSE: &str = "</think>";
const OPEN: &str = "<think>";
const BRACKET_OPEN: &str = "[THINK]";
const BRACKET_CLOSE: &str = "[/THINK]";

/// What a chunk of text is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Inside `<think>`.
    Reasoning,
    /// The answer.
    Content,
}

/// The bytes at the end of `buf` that may be the start of the ASCII `tag`, whose rest has not arrived yet: they cannot be sent on.
pub(crate) fn holdback(buf: &str, tag: &str) -> usize {
    (1..tag.len().min(buf.len() + 1))
        .rev()
        .find(|&k| buf.is_char_boundary(buf.len() - k) && buf.ends_with(&tag[..k]))
        .unwrap_or(0)
}

/// Incremental splitter.
#[derive(Debug)]
pub struct ThinkSplitter {
    reasoning: bool,
    buf: String,
    lead: bool,
    /// Nothing but blanks or a partial `[THINK]` has arrived yet.
    start: bool,
    /// The reply began with `[THINK]`: `[/THINK]` ends its one reasoning part.
    bracket: bool,
}

impl ThinkSplitter {
    /// `thinking`: the prompt already ended with the `<think>` opener, so the output starts as reasoning.
    #[must_use]
    pub fn new(thinking: bool) -> Self {
        Self {
            reasoning: thinking,
            buf: String::new(),
            lead: false,
            start: !thinking,
            bracket: false,
        }
    }

    /// True while the text is inside `<think>` (the reasoning), false once `</think>` has come (or none was opened).
    #[must_use]
    pub fn in_reasoning(&self) -> bool {
        self.reasoning
    }

    /// Feeds text and returns the finished `(kind, text)` pieces in order.
    pub fn push(&mut self, text: &str) -> Vec<(Kind, String)> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        if self.start {
            let head = self.buf.trim_start();
            if let Some(rest) = head.strip_prefix(BRACKET_OPEN) {
                self.buf = rest.to_owned();
                self.bracket = true;
                self.reasoning = true;
            } else if BRACKET_OPEN.starts_with(head) {
                return out;
            }
            self.start = false;
        }
        let close = if self.bracket { BRACKET_CLOSE } else { CLOSE };
        loop {
            if self.reasoning {
                if let Some(i) = self.buf.find(close) {
                    if i > 0 {
                        out.push((Kind::Reasoning, self.buf[..i].to_owned()));
                    }
                    self.buf.drain(..i + close.len());
                    self.reasoning = false;
                    self.lead = true;
                    continue;
                }
                let keep = holdback(&self.buf, close);
                let emit = self.buf.len() - keep;
                if emit > 0 {
                    out.push((Kind::Reasoning, self.buf[..emit].to_owned()));
                    self.buf.drain(..emit);
                }
            } else {
                if self.lead {
                    let trimmed = self.buf.trim_start();
                    if trimmed.is_empty() {
                        self.buf.clear();
                        break;
                    }
                    self.buf = trimmed.to_owned();
                    self.lead = false;
                }
                // a model re-opening <think> after answering: treat the rest as reasoning again. `[THINK]` opens it at the
                // start of a reply only: from here on that tag is a quotation
                let again = (!self.bracket).then(|| self.buf.find(OPEN)).flatten();
                if let Some(i) = again {
                    if i > 0 {
                        out.push((Kind::Content, self.buf[..i].to_owned()));
                    }
                    self.buf.drain(..i + OPEN.len());
                    self.reasoning = true;
                    continue;
                }
                let keep = if self.bracket {
                    0
                } else {
                    holdback(&self.buf, OPEN)
                };
                let emit = self.buf.len() - keep;
                if emit > 0 {
                    out.push((Kind::Content, self.buf[..emit].to_owned()));
                    self.buf.drain(..emit);
                }
            }
            break;
        }
        out
    }

    /// Releases whatever was held at the end of the stream.
    pub fn finish(&mut self) -> Vec<(Kind, String)> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        let kind = if self.reasoning {
            Kind::Reasoning
        } else {
            Kind::Content
        };
        vec![(kind, std::mem::take(&mut self.buf))]
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, ThinkSplitter};

    // covers S27-R012
    #[test]
    fn a_reply_that_starts_with_the_bracket_tag_splits_on_the_bracket_pair() {
        let mut t = ThinkSplitter::new(false);
        let mut got = Vec::new();
        // split inside both tags
        for chunk in ["[THI", "NK]why [/TH", "INK]\n\nanswer <think> literal"] {
            got.extend(t.push(chunk));
        }
        got.extend(t.finish());
        let join = |k: Kind| -> String {
            got.iter()
                .filter(|(x, _)| *x == k)
                .map(|(_, s)| s.as_str())
                .collect()
        };
        assert_eq!(join(Kind::Reasoning), "why ");
        assert_eq!(join(Kind::Content), "answer <think> literal");
    }

    // covers S27-R012
    #[test]
    fn the_bracket_tag_later_in_a_reply_is_plain_text() {
        let mut t = ThinkSplitter::new(false);
        let mut got = t.push("[x] then [THINK] quoted");
        got.extend(t.finish());
        assert!(got.iter().all(|(k, _)| *k == Kind::Content));
        let text: String = got.iter().map(|(_, s)| s.as_str()).collect();
        assert_eq!(text, "[x] then [THINK] quoted");
    }

    // covers S27-R012
    #[test]
    fn a_bracket_tag_quoted_in_the_answer_does_not_open_reasoning_again() {
        for cut in 0..=1 {
            let mut t = ThinkSplitter::new(false);
            let mut got = Vec::new();
            let text = "[THINK]why[/THINK]\n\nThe tag [THINK] opens it, [/THINK] ends it";
            let chunks: Vec<String> = match cut {
                0 => vec![text.into()],
                _ => text.chars().map(String::from).collect(),
            };
            for chunk in &chunks {
                got.extend(t.push(chunk));
            }
            assert!(!t.in_reasoning());
            got.extend(t.finish());
            let join = |k: Kind| -> String {
                let of = got.iter().filter(|(x, _)| *x == k);
                of.map(|(_, s)| s.as_str()).collect()
            };
            assert_eq!(join(Kind::Reasoning), "why");
            let answer = "The tag [THINK] opens it, [/THINK] ends it";
            assert_eq!(join(Kind::Content), answer);
        }
    }

    #[test]
    fn only_the_start_of_a_tag_at_the_very_end_is_held_back() {
        for (buf, held) in [
            ("", 0),
            ("text", 0),
            ("text<", 1),
            ("text<thi", 4),
            ("<think", 6),
            // the whole tag is found, not held back, and a start with something after it is none
            ("<think>", 0),
            ("<thi x", 0),
            ("<<", 1),
            ("<think<", 1),
            // the end of a character of several bytes is no place to cut
            ("\u{e8}", 0),
            ("\u{e8}<t", 2),
        ] {
            assert_eq!(super::holdback(buf, "<think>"), held, "{buf:?}");
        }
    }

    #[test]
    fn a_think_tag_after_content_opens_reasoning() {
        let mut t = ThinkSplitter::new(false);
        let text = "Par \u{3c}think\u{3e} is\u{3c}/think\u{3e} rest";
        let pieces = t.push(text);
        let kinds: Vec<(Kind, &str)> = pieces.iter().map(|(k, s)| (*k, s.as_str())).collect();
        assert_eq!(
            kinds,
            vec![
                (Kind::Content, "Par "),
                (Kind::Reasoning, " is"),
                (Kind::Content, "rest")
            ]
        );
    }
}
