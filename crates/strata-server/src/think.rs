//! Splits the model's text into reasoning (`<think>..</think>`) and content, never emitting a partial tag. A reply that *starts* with
//! `[THINK]` (Mistral's form, S27-R012) is split on `[THINK]..[/THINK]` instead.

const CLOSE: &str = "</think>";
const OPEN: &str = "<think>";
const BRACKET_OPEN: &str = "[THINK]";
const BRACKET_CLOSE: &str = "[/THINK]";
const START: &str = "<|start|>";
const CHANNEL: &str = "<|channel|>";
const MESSAGE: &str = "<|message|>";
/// What ends a Harmony message body. The last two open the next header and stay in the buffer for it.
const ENDS: [&str; 5] = ["<|end|>", "<|return|>", "<|call|>", START, CHANNEL];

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
    /// Set for a reply in the Harmony format (S12a-R016).
    harmony: Option<Harmony>,
    /// The call being read, and those finished since [`ThinkSplitter::take_calls`].
    call: Option<HarmonyCall>,
    calls: Vec<HarmonyCall>,
}

/// A Harmony message addressed to a function (S12a-R017).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarmonyCall {
    /// The function, without its `functions.` namespace.
    pub name: String,
    /// The message body: the arguments, as the model wrote them.
    pub body: String,
    /// The header, body and closing marker, for a call that turns out not to be one.
    pub raw: String,
    /// The closing marker arrived.
    pub closed: bool,
}

/// The recipient of a function call in a Harmony header.
const RECIPIENT: &str = "to=functions.";

/// Where a Harmony reply is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Harmony {
    /// Before a message: its role and channel up to `<|message|>`.
    Header,
    /// Inside the body of a message.
    Body,
    /// Inside the body of a function call, collected whole.
    Call,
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
            harmony: None,
            call: None,
            calls: Vec::new(),
        }
    }

    /// True while the text is inside `<think>` (the reasoning), false once `</think>` has come (or none was opened).
    #[must_use]
    pub fn in_reasoning(&self) -> bool {
        self.reasoning
    }

    /// The function calls read since the last look, in order. A call is not part of the pieces.
    pub fn take_calls(&mut self) -> Vec<HarmonyCall> {
        std::mem::take(&mut self.calls)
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
            } else if head.starts_with(CHANNEL) || head.starts_with(START) {
                self.harmony = Some(Harmony::Header);
                self.reasoning = true;
            } else if head.starts_with(RECIPIENT) {
                // the turn's role is in the prompt: the reply may open with the recipient
                self.harmony = Some(Harmony::Header);
                self.reasoning = true;
            } else if [BRACKET_OPEN, CHANNEL, START, RECIPIENT]
                .iter()
                .any(|tag| tag.starts_with(head))
            {
                return out;
            }
            self.start = false;
        }
        if self.harmony.is_some() {
            self.harmony_messages(&mut out);
            return out;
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

    /// Takes whole Harmony headers and as much body as is certainly not the start of a marker.
    fn harmony_messages(&mut self, out: &mut Vec<(Kind, String)>) {
        loop {
            if self.harmony == Some(Harmony::Header) {
                let Some(at) = self.buf.find(MESSAGE) else {
                    return;
                };
                let header = &self.buf[..at];
                let name = header.rfind(CHANNEL).map_or("", |i| {
                    let rest = &header[i + CHANNEL.len()..];
                    let end = rest.find(|c: char| c.is_whitespace() || c == '<');
                    &rest[..end.unwrap_or(rest.len())]
                });
                self.reasoning = name == "analysis";
                let call = header.find(RECIPIENT).map(|i| {
                    let rest = &header[i + RECIPIENT.len()..];
                    let end = rest.find(|c: char| c.is_whitespace() || c == '<');
                    HarmonyCall {
                        name: rest[..end.unwrap_or(rest.len())].to_owned(),
                        body: String::new(),
                        raw: self.buf[..at + MESSAGE.len()].to_owned(),
                        closed: false,
                    }
                });
                self.buf.drain(..at + MESSAGE.len());
                self.harmony = Some(if call.is_some() {
                    self.reasoning = false;
                    Harmony::Call
                } else {
                    Harmony::Body
                });
                self.call = call;
                continue;
            }
            let kind = if self.reasoning {
                Kind::Reasoning
            } else {
                Kind::Content
            };
            let end = ENDS
                .iter()
                .filter_map(|tag| Some((self.buf.find(tag)?, *tag)))
                .min_by_key(|&(at, _)| at);
            if let Some((at, tag)) = end {
                let opens = tag == START || tag == CHANNEL;
                let taken = if opens { at } else { at + tag.len() };
                if let Some(mut call) = self.call.take() {
                    call.body.push_str(&self.buf[..at]);
                    call.raw.push_str(&call.body);
                    if !opens {
                        call.raw.push_str(tag);
                    }
                    call.closed = tag == "<|call|>";
                    self.calls.push(call);
                } else if at > 0 {
                    out.push((kind, self.buf[..at].to_owned()));
                }
                self.buf.drain(..taken);
                self.harmony = Some(Harmony::Header);
                continue;
            }
            let keep = ENDS.iter().map(|tag| holdback(&self.buf, tag)).max();
            let emit = self.buf.len() - keep.unwrap_or(0);
            if emit > 0 {
                let text = &self.buf[..emit];
                match &mut self.call {
                    Some(call) => call.body.push_str(text),
                    None => out.push((kind, text.to_owned())),
                }
                self.buf.drain(..emit);
            }
            return;
        }
    }

    /// Releases whatever was held at the end of the stream.
    pub fn finish(&mut self) -> Vec<(Kind, String)> {
        // a Harmony header the reply never finished is markup only
        if self.harmony == Some(Harmony::Header) {
            self.buf.clear();
        }
        // a call the reply ended in
        if let Some(mut call) = self.call.take() {
            call.body.push_str(&std::mem::take(&mut self.buf));
            call.raw.push_str(&call.body);
            self.calls.push(call);
        }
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

    /// The reasoning and content text of `reply`, fed whole and then one character at a time (which must agree).
    fn split(reply: &str) -> (String, String) {
        let join = |chunks: Vec<String>| {
            let mut t = ThinkSplitter::new(false);
            let mut got: Vec<(Kind, String)> = chunks.iter().flat_map(|c| t.push(c)).collect();
            got.extend(t.finish());
            let of = |k: Kind| -> String {
                let it = got.iter().filter(|(x, _)| *x == k);
                it.map(|(_, s)| s.as_str()).collect()
            };
            (of(Kind::Reasoning), of(Kind::Content))
        };
        let whole = join(vec![reply.to_owned()]);
        let by_char = join(reply.chars().map(String::from).collect());
        assert_eq!(whole, by_char, "{reply:?}");
        whole
    }

    // covers S12a-R016
    #[test]
    fn harmony_channels_become_reasoning_and_content() {
        let reply = "<|channel|>analysis<|message|>Think <b>.<|end|>\
                     <|start|>assistant<|channel|>final<|message|>The answer.<|return|>";
        assert_eq!(split(reply), ("Think <b>.".into(), "The answer.".into()));
        // a reply cut by the token limit keeps what arrived, without markup
        assert_eq!(
            split("<|channel|>analysis<|message|>half"),
            ("half".into(), String::new())
        );
        let cut = "<|channel|>analysis<|message|>done<|end|><|start|>assistant<|chan";
        assert_eq!(split(cut), ("done".into(), String::new()));
        // the prompt may already hold the start of the turn, or the model may write it
        let reply = "<|start|>assistant<|channel|>final<|message|>Hi<|end|>";
        assert_eq!(split(reply), (String::new(), "Hi".into()));
    }

    // covers S12a-R016, S12a-R017
    #[test]
    fn a_harmony_tool_call_is_collected_in_either_header_order() {
        let after =
            "<|channel|>commentary to=functions.f <|constrain|>json<|message|>{\"a\":1}<|call|>";
        let before = " to=functions.f<|channel|>commentary json<|message|>{\"a\":1}<|call|>";
        for call in [
            after.to_owned(),
            format!("<|start|>assistant{before}"),
            before.trim_start().to_owned(),
        ] {
            for n in [1, 3, 1000] {
                let mut t = ThinkSplitter::new(false);
                let mut pieces = Vec::new();
                let chars: Vec<char> = call.chars().collect();
                for c in chars.chunks(n) {
                    pieces.extend(t.push(&c.iter().collect::<String>()));
                }
                pieces.extend(t.finish());
                let calls = t.take_calls();
                assert!(pieces.is_empty(), "{call}: {pieces:?}");
                assert_eq!(calls.len(), 1, "{call} by {n}");
                assert_eq!(
                    (calls[0].name.as_str(), calls[0].body.as_str()),
                    ("f", "{\"a\":1}")
                );
                assert!(calls[0].closed);
                assert!(
                    calls[0].raw.contains("to=functions.f") && calls[0].raw.ends_with("<|call|>")
                );
            }
        }
    }

    // covers S12a-R016
    #[test]
    fn markup_later_in_an_ordinary_reply_is_plain_text() {
        let reply = "The marker <|channel|> is used by gpt-oss.";
        assert_eq!(split(reply), (String::new(), reply.into()));
        assert_eq!(split("<p>hi</p>"), (String::new(), "<p>hi</p>".into()));
    }
}
