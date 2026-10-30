//! Incremental parser for the model's tool-call format (spec S12d):
//! `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`.

use serde_json::{Map, Value};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const FUNC_START: &str = "<function=";
const FUNC_END: &str = "</function>";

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
    /// markdown state of the answer text emitted so far (S12d-R011)
    code: Code,
    /// a call opened without its `<tool_call>` wrapper is being read (S12d-R011)
    bare: bool,
}

/// Markdown code state of the answer text (S12d-R011): inside a ``` fence, or after an unclosed single backtick.
#[derive(Debug, Clone)]
struct Code {
    fence: bool,
    ticks: bool,
    /// only whitespace so far on the current line
    line_ws: bool,
    /// the current line so far holds only whitespace and backticks (a fence opener may still come)
    head: bool,
    /// backticks at the start of the current line
    run: u8,
}

impl Code {
    fn new() -> Self {
        Self {
            fence: false,
            ticks: false,
            line_ws: true,
            head: true,
            run: 0,
        }
    }

    fn feed(&mut self, text: &str) {
        for c in text.chars() {
            match c {
                '\n' => {
                    self.line_ws = true;
                    self.head = true;
                    self.run = 0;
                }
                '`' => {
                    if !self.fence {
                        self.ticks = !self.ticks;
                    }
                    self.line_ws = false;
                    if self.head {
                        self.run += 1;
                        if self.run == 3 {
                            self.fence = !self.fence;
                            self.ticks = false;
                            self.head = false;
                        }
                    }
                }
                c if c.is_whitespace() => {
                    if self.run > 0 {
                        self.head = false;
                    }
                }
                _ => {
                    self.line_ws = false;
                    self.head = false;
                }
            }
        }
    }

    /// A call opened here would start a line outside code.
    fn open_line_start(&self) -> bool {
        !self.fence && !self.ticks && self.line_ws
    }
}

/// A bare `<function=` candidate (S12d-R011): decided at this position, or the name is still arriving.
enum Bare {
    Found(usize),
    Pending(usize),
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
            code: Code::new(),
            bare: false,
        }
    }

    /// Turns on the `tool_call_recovery` forms (S12d-R009): `{"name":..,"arguments":{..}}` inside the wrapper.
    #[must_use]
    pub fn with_recovery(mut self, on: bool) -> Self {
        self.recover = on;
        self
    }

    fn holdback(buf: &str, lit: &str) -> usize {
        (1..lit.len().min(buf.len() + 1))
            .rev()
            .find(|&k| buf.is_char_boundary(buf.len() - k) && buf.ends_with(&lit[..k]))
            .unwrap_or(0)
    }

    /// Text that is final content: it also advances the code state (S12d-R011).
    fn content(&mut self, text: String) -> ToolEvent {
        self.code.feed(&text);
        ToolEvent::Content(text)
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
                    None => {
                        let text =
                            format!("{}{OPEN}{body}{CLOSE}", std::mem::take(&mut self.trimmed));
                        out.push(self.content(text));
                    }
                }
                self.trimmed.clear();
                continue;
            }
            if self.bare {
                // S12d-R011: the call ends at its </function>; an immediately following stray </tool_call> is dropped
                let Some(e) = self.buf.find(FUNC_END).map(|i| i + FUNC_END.len()) else {
                    break;
                };
                let after = &self.buf[e..];
                let rest = after.trim_start();
                let drop = if rest.starts_with(CLOSE) {
                    after.len() - rest.len() + CLOSE.len()
                } else if CLOSE.starts_with(rest) {
                    break; // the stray closer may still be on its way
                } else {
                    0
                };
                let body: String = self.buf.drain(..e).collect();
                self.buf.drain(..drop);
                out.extend(self.bare_call(body));
                continue;
            }
            let open = self.buf.find(OPEN);
            // S12d-R011: a bare call opens before any wrapped opener
            match self.bare_opener(open.unwrap_or(self.buf.len())) {
                Some(Bare::Found(p)) => {
                    let before: String = self.buf.drain(..p).collect();
                    let kept = before.trim_end();
                    self.trimmed = before[kept.len()..].to_owned();
                    if !kept.is_empty() {
                        out.push(self.content(kept.to_owned()));
                    }
                    self.bare = true;
                    continue;
                }
                Some(Bare::Pending(p)) => {
                    // the whitespace before it stays held: it is dropped only if the call is read
                    let kept = self.buf[..p].trim_end().len();
                    if kept > 0 {
                        let text: String = self.buf.drain(..kept).collect();
                        out.push(self.content(text));
                    }
                    break;
                }
                None => {}
            }
            if let Some(i) = open {
                let before: String = self.buf.drain(..i).collect();
                self.buf.drain(..OPEN.len());
                let kept = before.trim_end();
                self.trimmed = before[kept.len()..].to_owned();
                if !kept.is_empty() {
                    out.push(self.content(kept.to_owned()));
                }
                self.in_call = true;
                continue;
            }
            // no opener yet: hold back a possible partial opener and any whitespace that might precede a call
            let mut keep_open = Self::holdback(&self.buf, OPEN);
            if self.recover {
                keep_open = keep_open.max(Self::holdback(&self.buf, FUNC_START));
            }
            let end = self.buf.len() - keep_open;
            let ws = self.buf[..end].len() - self.buf[..end].trim_end().len();
            let emit = end - ws;
            if emit > 0 {
                let text: String = self.buf.drain(..emit).collect();
                out.push(self.content(text));
            }
            break;
        }
        out
    }

    /// Ends the stream: held text and a cut call become content.
    pub fn finish(&mut self) -> Vec<ToolEvent> {
        if self.bare {
            if let Some(e) = self.buf.find(FUNC_END).map(|i| i + FUNC_END.len()) {
                // a complete bare call: a stray closer right after it is dropped, the rest is content
                let body: String = self.buf.drain(..e).collect();
                let mut out = self.bare_call(body);
                let rest = std::mem::take(&mut self.buf);
                let tail = rest
                    .trim_start()
                    .strip_prefix(CLOSE)
                    .unwrap_or(rest.as_str());
                if !tail.is_empty() {
                    out.push(self.content(tail.to_owned()));
                }
                return out;
            }
            // cut inside a bare call: the text is content, no call (S12d-R005)
            self.bare = false;
            let text = format!(
                "{}{}",
                std::mem::take(&mut self.trimmed),
                std::mem::take(&mut self.buf)
            );
            return vec![ToolEvent::Content(text)];
        }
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

    /// recover (S12d-R011): the first `<function=NAME>` before `limit` that opens a call without its wrapper: at the
    /// start of a line (only whitespace before it) outside code, NAME a declared tool. `Pending` while NAME is still
    /// arriving.
    fn bare_opener(&self, limit: usize) -> Option<Bare> {
        if !self.recover {
            return None;
        }
        let mut from = 0;
        while let Some(k) = self.buf[from..limit].find(FUNC_START) {
            let p = from + k;
            let mut code = self.code.clone();
            code.feed(&self.buf[..p]);
            if code.open_line_start() {
                let rest = &self.buf[p + FUNC_START.len()..];
                match rest.find('>') {
                    Some(gt) if self.schemas.contains_key(&rest[..gt]) => {
                        return Some(Bare::Found(p));
                    }
                    None if !rest.contains(char::is_whitespace) => return Some(Bare::Pending(p)),
                    _ => {}
                }
            }
            from = p + 1;
        }
        None
    }

    /// A call read without its wrapper (S12d-R011); if it does not parse, its text is content.
    fn bare_call(&mut self, body: String) -> Vec<ToolEvent> {
        self.bare = false;
        let lead = std::mem::take(&mut self.trimmed);
        match self.parse_call(&body) {
            Some((name, arguments)) => vec![ToolEvent::Call { name, arguments }],
            None => vec![self.content(format!("{lead}{body}"))],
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
