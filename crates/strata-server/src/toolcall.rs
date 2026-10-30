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
    /// opt-in `tool_call_recovery` (S12d-R009)
    recover: bool,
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
            recover: false,
        }
    }

    /// Turns on the `tool_call_recovery` forms (S12d-R009): `{"name":..,"arguments":{..}}` inside the wrapper.
    #[must_use]
    pub fn with_recovery(mut self, on: bool) -> Self {
        self.recover = on;
        self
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
                let calls = self.read_block(&body);
                match calls {
                    Some(calls) => out.extend(
                        calls
                            .into_iter()
                            .map(|(name, arguments)| ToolEvent::Call { name, arguments }),
                    ),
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

    /// One block -> its calls. With recovery a block may open as `<parameter=NAME>` (a declared tool) and may hold
    /// several calls; without it only the template form is read.
    fn read_block(&self, body: &str) -> Option<Vec<(String, Value)>> {
        if !self.recover {
            return self.parse_call(body).map(|c| vec![c]);
        }
        let mut rest = body.trim().to_owned();
        if rest.starts_with('{') {
            return self.json_call(&rest).map(|c| vec![c]);
        }
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let text = self.as_function(&rest).unwrap_or_else(|| rest.clone());
            let end = text.find("</function>").map(|i| i + "</function>".len());
            let (one, tail) = text.split_at(end.unwrap_or(text.len()));
            calls.push(self.parse_call(one)?);
            if end.is_none() {
                break;
            }
            rest = tail.trim_start().to_owned();
        }
        (!calls.is_empty()).then_some(calls)
    }

    /// `<parameter=NAME>` of a declared tool at the start of `text` -> the same text opened as `<function=NAME>`.
    fn as_function(&self, text: &str) -> Option<String> {
        let rest = text.strip_prefix("<parameter=")?;
        let name = &rest[..rest.find('>')?];
        self.schemas
            .contains_key(name)
            .then(|| format!("<function={rest}"))
    }

    /// recover: `{"name": N, "arguments"|"parameters": {..} or a JSON string}` of a declared tool.
    fn json_call(&self, body: &str) -> Option<(String, Value)> {
        if !self.recover {
            return None;
        }
        let obj: Value = serde_json::from_str(body.trim()).ok()?;
        let name = obj.get("name")?.as_str()?;
        if !self.schemas.contains_key(name) {
            return None;
        }
        let args = obj.get("arguments").or_else(|| obj.get("parameters"));
        let args = match args {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(Value::String(s)) => serde_json::from_str(s).ok()?,
            Some(v) => v.clone(),
        };
        args.is_object().then(|| (name.to_owned(), args))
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

/// `tool_choice` in any of the three APIs' shapes -> `("auto"|"none"|"required"|"named"|"unknown", name)`.
fn choice_of(choice: Option<&Value>) -> (&'static str, Option<&str>) {
    match choice {
        None | Some(Value::Null) => ("auto", None),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => ("auto", None),
            "none" => ("none", None),
            "required" => ("required", None),
            _ => ("unknown", None),
        },
        Some(Value::Object(o)) => match o.get("type").and_then(Value::as_str) {
            Some("auto") => ("auto", None),
            Some("none") => ("none", None),
            Some("any" | "required") => ("required", None),
            Some("function" | "tool") => {
                let name = o
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| o.get("name").and_then(Value::as_str))
                    .filter(|n| !n.is_empty());
                name.map_or(("unknown", None), |n| ("named", Some(n)))
            }
            _ => ("unknown", None),
        },
        Some(_) => ("unknown", None),
    }
}

/// The text that opens the call a forced `tool_choice` demands (spec S12d-R007); `None` = the model decides.
/// Values that cannot be honoured act as `auto`.
#[must_use]
pub fn forced_opening(choice: Option<&Value>, tools: Option<&[Value]>) -> Option<String> {
    let names: Vec<&str> = tools
        .unwrap_or_default()
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    let (kind, name) = choice_of(choice);
    match (kind, name) {
        ("required", _) if names.len() == 1 => {
            Some(format!("<tool_call>\n<function={}>\n", names[0]))
        }
        ("required", _) if !names.is_empty() => Some("<tool_call>\n<function=".to_owned()),
        ("named", Some(n)) if names.contains(&n) => Some(format!("<tool_call>\n<function={n}>\n")),
        _ => None,
    }
}
