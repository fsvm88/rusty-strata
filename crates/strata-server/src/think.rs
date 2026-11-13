//! Splits the model's text into reasoning (`<think>..</think>`) and content, never emitting a partial tag.

const CLOSE: &str = "</think>";
const OPEN: &str = "<think>";

/// What a chunk of text is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Inside `<think>`.
    Reasoning,
    /// The answer.
    Content,
}

/// Incremental splitter.
#[derive(Debug)]
pub struct ThinkSplitter {
    reasoning: bool,
    buf: String,
    lead: bool,
}

impl ThinkSplitter {
    /// `thinking`: the prompt already ended with the `<think>` opener, so the output starts as reasoning.
    #[must_use]
    pub fn new(thinking: bool) -> Self {
        Self {
            reasoning: thinking,
            buf: String::new(),
            lead: false,
        }
    }

    /// True while the text is inside `<think>` (the reasoning), false once `</think>` has come (or none was opened).
    #[must_use]
    pub fn in_reasoning(&self) -> bool {
        self.reasoning
    }

    fn holdback(buf: &str, tag: &str) -> usize {
        (1..tag.len().min(buf.len() + 1))
            .rev()
            .find(|&k| buf.is_char_boundary(buf.len() - k) && buf.ends_with(&tag[..k]))
            .unwrap_or(0)
    }

    /// Feeds text and returns the finished `(kind, text)` pieces in order.
    pub fn push(&mut self, text: &str) -> Vec<(Kind, String)> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            if self.reasoning {
                if let Some(i) = self.buf.find(CLOSE) {
                    if i > 0 {
                        out.push((Kind::Reasoning, self.buf[..i].to_owned()));
                    }
                    self.buf.drain(..i + CLOSE.len());
                    self.reasoning = false;
                    self.lead = true;
                    continue;
                }
                let keep = Self::holdback(&self.buf, CLOSE);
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
                if let Some(i) = self.buf.find(OPEN) {
                    // a model re-opening <think> after answering: treat the rest as reasoning again
                    if i > 0 {
                        out.push((Kind::Content, self.buf[..i].to_owned()));
                    }
                    self.buf.drain(..i + OPEN.len());
                    self.reasoning = true;
                    continue;
                }
                let keep = Self::holdback(&self.buf, OPEN);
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
