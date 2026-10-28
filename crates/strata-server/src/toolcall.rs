//! Incremental parser for the model's tool-call format (spec S12d):
//! `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`.

use serde_json::{Map, Value};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// What the parser produces.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolEvent {
    /// Answer text.
    Content(String),
    /// A complete call.
    Call {
        /// Function name.
        name: String,
        /// Arguments in source order.
        arguments: Value,
    },
}

/// Streaming parser; feed text deltas, get events.
#[derive(Debug)]
pub struct ToolParser {
    /// tool name -> its `parameters` schema
    schemas: Map<String, Value>,
    buf: String,
    in_call: bool,
    /// whitespace dropped before the current call (restored if the block turns out not to be a call)
    trimmed: String,
}

impl ToolParser {
    /// A parser that knows the declared tools' parameter schemas (for typing values).
    #[must_use]
    pub fn new(schemas: Map<String, Value>) -> Self {
        Self {
            schemas,
            buf: String::new(),
            in_call: false,
            trimmed: String::new(),
        }
    }

    fn holdback(buf: &str) -> usize {
        (1..OPEN.len().min(buf.len() + 1))
            .rev()
            .find(|&k| buf.is_char_boundary(buf.len() - k) && buf.ends_with(&OPEN[..k]))
            .unwrap_or(0)
    }

    /// Feeds text and returns the events that are final.
    pub fn push(&mut self, text: &str) -> Vec<ToolEvent> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            if self.in_call {
                let Some(j) = self.buf.find(CLOSE) else { break };
                let body: String = self.buf.drain(..j).collect();
                self.buf.drain(..CLOSE.len());
                self.in_call = false;
                match self.parse_call(&body) {
                    Some((name, arguments)) => out.push(ToolEvent::Call { name, arguments }),
                    None => out.push(ToolEvent::Content(format!(
                        "{}{OPEN}{body}{CLOSE}",
                        std::mem::take(&mut self.trimmed)
                    ))),
                }
                self.trimmed.clear();
                continue;
            }
            if let Some(i) = self.buf.find(OPEN) {
                let before: String = self.buf.drain(..i).collect();
                self.buf.drain(..OPEN.len());
                let kept = before.trim_end();
                self.trimmed = before[kept.len()..].to_owned();
                if !kept.is_empty() {
                    out.push(ToolEvent::Content(kept.to_owned()));
                }
                self.in_call = true;
                continue;
            }
            // no opener yet: hold back a possible partial opener and any whitespace that might precede a call
            let keep_open = Self::holdback(&self.buf);
            let end = self.buf.len() - keep_open;
            let ws = self.buf[..end].len() - self.buf[..end].trim_end().len();
            let emit = end - ws;
            if emit > 0 {
                out.push(ToolEvent::Content(self.buf.drain(..emit).collect()));
            }
            break;
        }
        out
    }

    /// Ends the stream: held text and a cut call become content.
    pub fn finish(&mut self) -> Vec<ToolEvent> {
        let rest = std::mem::take(&mut self.buf);
        let text = if self.in_call {
            format!("{}{OPEN}{rest}", std::mem::take(&mut self.trimmed))
        } else {
            rest
        };
        self.in_call = false;
        if text.is_empty() {
            Vec::new()
        } else {
            vec![ToolEvent::Content(text)]
        }
    }

    fn parse_call(&self, body: &str) -> Option<(String, Value)> {
        let body = body.trim();
        let rest = body.strip_prefix("<function=")?;
        let gt = rest.find('>')?;
        let name = &rest[..gt];
        if name.is_empty() || name.contains(char::is_whitespace) {
            return None;
        }
        let mut rest = &rest[gt + 1..];
        let props = self.schemas.get(name).and_then(|s| s.get("properties"));
        let mut args = Map::new();
        while let Some(i) = rest.find("<parameter=") {
            rest = &rest[i + "<parameter=".len()..];
            let gt = rest.find('>')?;
            let pname = rest[..gt].to_owned();
            rest = &rest[gt + 1..];
            let (value, after) = match rest.find("</parameter>") {
                Some(end) => (&rest[..end], &rest[end + "</parameter>".len()..]),
                None => match rest.find("</function>") {
                    Some(end) => (&rest[..end], &rest[end..]),
                    None => (rest, ""),
                },
            };
            rest = after;
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let declared = props
                .and_then(|p| p.get(&pname))
                .and_then(|p| p.get("type"))
                .and_then(Value::as_str);
            let v = if declared == Some("string") {
                Value::String(value.to_owned())
            } else {
                serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()))
            };
            args.insert(pname, v);
        }
        Some((name.to_owned(), Value::Object(args)))
    }
}
