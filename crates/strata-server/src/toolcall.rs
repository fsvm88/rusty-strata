//! Incremental parser for the model's tool-call format (spec S12d):
//! `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`.

use serde_json::{Map, Value};
use strata_template::py_json;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const FUNC_START: &str = "<function=";
const FUNC_END: &str = "</function>";
const PARAM_START: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";

/// What the parser produces.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolEvent {
    /// Answer text.
    Content(String),
    /// A call; `complete` is false when the output ended inside it (spec S12d-R012 f, S12g-R017).
    Call {
        /// Function name.
        name: String,
        /// Arguments in source order.
        arguments: Value,
        /// Whether the call's block was closed (only a streamed call cut by the end is incomplete).
        complete: bool,
    },
    /// A template-form call has started (spec S12d-R012, streaming only). Its `Args` follow, then its `Call`.
    CallStart {
        /// Function name.
        name: String,
    },
    /// A piece of the started call's arguments JSON, in order (spec S12d-R012, streaming only).
    Args(String),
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
    /// send a call's arguments while it is written (S12d-R012)
    streaming: bool,
    /// the call being streamed, if its start has been sent (S12d-R012)
    stream: Option<Streamed>,
    /// the output has ended: a block the walk cannot close ends at its first `</tool_call>` (S12d-R015 c)
    last: bool,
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
            streaming: false,
            stream: None,
            last: false,
        }
    }

    /// Turns on the streamed call start (spec S12d-R012): `CallStart`, `Args`, then the `Call`. Off by default; a
    /// parser with `tool_call_recovery` on never streams (R012 g).
    #[must_use]
    pub fn with_streaming(mut self, on: bool) -> Self {
        self.streaming = on;
        self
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

    /// True between a streamed call's `CallStart` and its `Call`: the caller must not interleave another
    /// `Out::Call` (every encoder ends the streamed call on the next one, S12d-R013).
    pub(crate) fn in_call(&self) -> bool {
        self.in_call
    }

    /// Feeds text and returns the events that are final.
    pub fn push(&mut self, text: &str) -> Vec<ToolEvent> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            if self.in_call {
                let end = block_end(&self.buf, self.last);
                if self.streaming && !self.recover {
                    self.stream_step(end.unwrap_or(self.buf.len()), &mut out);
                }
                let Some(j) = end else { break };
                let body: String = self.buf.drain(..j).collect();
                self.buf.drain(..CLOSE.len());
                self.in_call = false;
                let calls = self.read_block(&body);
                if let Some(s) = self.stream.take() {
                    Self::end_stream(s, calls, &mut out);
                    self.trimmed.clear();
                    continue;
                }
                match calls {
                    Some(calls) => {
                        out.extend(calls.into_iter().map(|(name, arguments)| ToolEvent::Call {
                            name,
                            arguments,
                            complete: true,
                        }))
                    }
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
                let Some(e) = function_end(&self.buf, false) else {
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

    /// Ends the stream: held text and a cut call become content, except a call already started (S12d-R012 f).
    pub fn finish(&mut self) -> Vec<ToolEvent> {
        let mut out = Vec::new();
        if self.in_call {
            // the output has ended: a block the walk cannot close ends at its first `</tool_call>` (S12d-R015 c)
            self.last = true;
            out = self.push("");
        }
        out.extend(self.finish_cut());
        out
    }

    /// The end of the output, once any block that can close has closed.
    fn finish_cut(&mut self) -> Vec<ToolEvent> {
        if let Some(s) = self.stream.take() {
            self.in_call = false;
            self.trimmed.clear();
            self.buf.clear();
            let closing = s.closing();
            let arguments = serde_json::from_str(&format!("{}{closing}", s.emitted))
                .unwrap_or_else(|_| Value::Object(Map::new()));
            return vec![
                ToolEvent::Args(closing.to_owned()),
                ToolEvent::Call {
                    name: s.name,
                    arguments,
                    complete: false,
                },
            ];
        }
        if self.bare {
            if let Some(e) = function_end(&self.buf, true) {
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
            Some((name, arguments)) => vec![ToolEvent::Call {
                name,
                arguments,
                complete: true,
            }],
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
            let end = function_end(&text, true);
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
        parse_template(&self.schemas, body)
    }
}

/// Where a parameter value ends in `text` (S12d-R015 a): at the first `</parameter>` followed, after whitespace, by
/// `<parameter=` or `</function>`. A `</parameter>` followed by other text is value text. `None`: no end is known yet;
/// with `final_` a `</parameter>` whose follower is still missing (undecided) ends the value too.
fn param_end(text: &str, final_: bool) -> Option<usize> {
    let mut from = 0;
    while let Some(k) = text[from..].find(PARAM_END) {
        let at = from + k;
        let after = text[at + PARAM_END.len()..].trim_start();
        if after.starts_with(PARAM_START) || after.starts_with(FUNC_END) {
            return Some(at);
        }
        if after.is_empty() || PARAM_START.starts_with(after) || FUNC_END.starts_with(after) {
            // undecided: what follows it is not yet known, so nothing after it can be decided
            return final_.then_some(at);
        }
        from = at + 1;
    }
    None
}

/// How the walk of a `<function=` body ended (S12d-R015 b).
enum Walk {
    /// the `</function>` ends here: the index just past it
    Done(usize),
    /// the text is not complete yet
    Wait,
    /// after this index the text is not in the call format
    Junk(usize),
}

/// Walks a `<function=NAME>` body and its parameters (each ends by `param_end`) up to its `</function>` (R015 b).
fn walk_function(text: &str, final_: bool) -> Walk {
    let mut pos = text.len() - text.trim_start().len();
    if !text[pos..].starts_with(FUNC_START) {
        return if FUNC_START.starts_with(&text[pos..]) {
            Walk::Wait
        } else {
            Walk::Junk(pos)
        };
    }
    let Some(gt) = text[pos..].find('>') else {
        return Walk::Wait;
    };
    pos += gt + 1;
    loop {
        let rest = &text[pos..];
        let s = rest.trim_start();
        pos += rest.len() - s.len();
        if s.starts_with(PARAM_START) {
            let Some(gt) = text[pos..].find('>') else {
                return Walk::Wait;
            };
            let value = pos + gt + 1;
            let Some(end) = param_end(&text[value..], final_) else {
                return Walk::Wait;
            };
            pos = value + end + PARAM_END.len();
        } else if s.starts_with(FUNC_END) {
            return Walk::Done(pos + FUNC_END.len());
        } else if s.is_empty() || PARAM_START.starts_with(s) || FUNC_END.starts_with(s) {
            return Walk::Wait;
        } else {
            return Walk::Junk(pos);
        }
    }
}

/// The end (just past its `</function>`) of a `<function=` call at the start of `text` (S12d-R015 b). Where the walk
/// fails (not in the call format, or cut while `final_`), the first `</function>`, as before; `None` while the call is
/// still arriving.
fn function_end(text: &str, final_: bool) -> Option<usize> {
    match walk_function(text, final_) {
        Walk::Done(end) => Some(end),
        Walk::Wait if !final_ => None,
        Walk::Wait | Walk::Junk(_) => text.find(FUNC_END).map(|i| i + FUNC_END.len()),
    }
}

/// Where a block body's `</tool_call>` starts in `text` (S12d-R015 b, c): after the call's `</function>` (found by the
/// walk), or the first `</tool_call>` for a body not in `<function=` form. `None`: not complete yet.
fn call_end(text: &str, final_: bool) -> Option<usize> {
    if !text.trim_start().starts_with(FUNC_START) {
        return if FUNC_START.starts_with(text.trim_start()) {
            None
        } else {
            text.find(CLOSE)
        };
    }
    match walk_function(text, final_) {
        Walk::Done(end) => {
            let rest = &text[end..];
            let t = rest.trim_start();
            if t.starts_with(CLOSE) {
                Some(end + rest.len() - t.len())
            } else if CLOSE.starts_with(t) {
                None
            } else {
                text[end..].find(CLOSE).map(|i| end + i)
            }
        }
        Walk::Wait => None,
        Walk::Junk(at) => text[at..].find(CLOSE).map(|i| at + i),
    }
}

/// The block end for the buffer (S12d-R015 c): `last` is set once the output has ended, and then a block the walk
/// cannot close ends at its first `</tool_call>`.
fn block_end(text: &str, last: bool) -> Option<usize> {
    call_end(text, last).or_else(|| if last { text.find(CLOSE) } else { None })
}

/// Where the text of a string value that is still arriving must be held (S12d-R015 d): at the first `<` that could
/// start `</parameter>` or `</function>`, complete or partial, since either may end the value.
fn value_hold(cur: &str) -> usize {
    cur.match_indices('<')
        .find(|(at, _)| {
            let tail = &cur[*at..];
            [PARAM_END, FUNC_END]
                .iter()
                .copied()
                .any(|t| t.starts_with(tail) || tail.starts_with(t))
        })
        .map_or(cur.len(), |(at, _)| at)
}

/// The template-form call in `body` (S12d-R001), its values typed by the declared `schemas`.
fn parse_template(schemas: &Map<String, Value>, body: &str) -> Option<(String, Value)> {
    let body = body.trim();
    let rest = body.strip_prefix("<function=")?;
    let gt = rest.find('>')?;
    let name = &rest[..gt];
    if name.is_empty() || name.contains(char::is_whitespace) {
        return None;
    }
    let mut rest = &rest[gt + 1..];
    let props = schemas.get(name).and_then(|s| s.get("properties"));
    let mut args = Map::new();
    loop {
        // the parameters are over at the `</function>` that ends them (S12d-R015 b)
        let stop = rest.find(FUNC_END).unwrap_or(rest.len());
        let Some(i) = rest.find(PARAM_START).filter(|&i| i < stop) else {
            break;
        };
        rest = &rest[i + PARAM_START.len()..];
        let gt = rest.find('>')?;
        let pname = rest[..gt].to_owned();
        rest = &rest[gt + 1..];
        // the value ends at its accepted `</parameter>` (R015 a); without one, at the first closer, as a fallback
        let (value, after) = match param_end(rest, true) {
            Some(end) => (&rest[..end], &rest[end + PARAM_END.len()..]),
            None => match rest.find(PARAM_END) {
                Some(end) => (&rest[..end], &rest[end + PARAM_END.len()..]),
                None => match rest.find(FUNC_END) {
                    Some(end) => (&rest[..end], &rest[end..]),
                    None => (rest, ""),
                },
            },
        };
        rest = after;
        let text = is_text(props.and_then(|p| p.get(&pname)));
        args.insert(pname, typed_value(unframe(value), text));
    }
    Some((name.to_owned(), Value::Object(args)))
}

/// What the reasoning stage hands on (spec S12d-R014): reasoning text that goes out, or a call rescued from it.
#[derive(Debug, Clone, PartialEq)]
pub enum ReasonEvent {
    /// Reasoning text, in order.
    Reasoning(String),
    /// A complete call written inside the reasoning that the turn showed was an act (S12d-R014 d).
    Call {
        /// Function name (declared in the request).
        name: String,
        /// Arguments in source order.
        arguments: Value,
    },
}

/// The largest candidate call inside the reasoning, in bytes, from its `<tool_call>` to its `</tool_call>` (S12d-R014
/// c). Upstream's `RCALL_MAX`.
const RCALL_MAX: usize = 32 * 1024;

/// Reasoning rescue (spec S12d-R014, R016): a complete call written inside the reasoning is a real call only if, after
/// it, only whitespace (or more such calls) comes before the end of the reasoning, or the end of a naturally stopped
/// turn. Otherwise it stays reasoning text. Fed the reasoning pieces of `ThinkSplitter`; the first answer piece settles
/// what is held, through [`ReasonCalls::answer_started`].
#[derive(Debug)]
pub struct ReasonCalls {
    /// The answer path's reader (its schemas and `tool_call_recovery`): a candidate is read as the answer is (R016 b)
    reader: ToolParser,
    /// the rule is on: tools are declared (S12d-R014 a)
    on: bool,
    /// reasoning text not yet decided: a candidate call, a partial opener, or whitespace before the next call
    buf: String,
    /// complete candidates waiting for what follows: (raw text, the calls if all are declared and well formed)
    pending: Vec<Candidate>,
    /// markdown state of the reasoning text that went out (S12d-R014 b)
    code: Code,
    /// a reasoning run is open: no answer text has arrived since it started
    open: bool,
    /// the reasoning has ended: a candidate may close by the fallback (S12d-R015 c)
    last: bool,
    /// declared calls delivered from the reasoning (S15-R023), counted per call
    pub rescued: usize,
    /// declared, well-formed calls kept as reasoning text: followed by text, or the turn was cut (S15-R023)
    pub refused: usize,
}

/// A complete candidate in the reasoning: its raw text, and its calls if all are declared and well formed (S12d-R016).
type Candidate = (String, Option<Vec<(String, Value)>>);

/// A candidate's opener at the front of the reasoning text (S12d-R014 b, R016 a).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Opener {
    /// a complete `<tool_call>`, or a declared bare `<function=NAME>` (recovery)
    Whole,
    /// a prefix that may still become one: a partial tag, or a bare name still arriving
    Partial,
}

impl ReasonCalls {
    /// `schemas`: the request's declared tools (name -> `parameters`). With none declared the rule is off.
    #[must_use]
    pub fn new(schemas: Map<String, Value>) -> Self {
        let on = !schemas.is_empty();
        Self {
            reader: ToolParser::new(schemas),
            on,
            buf: String::new(),
            pending: Vec::new(),
            code: Code::new(),
            open: false,
            last: false,
            rescued: 0,
            refused: 0,
        }
    }

    /// With `tool_call_recovery` on, the candidates are read with its forms too (S12d-R016): the JSON in the wrapper,
    /// the `<parameter=NAME>` opener, several calls in one block, and the bare `<function=` form.
    #[must_use]
    pub fn with_recovery(mut self, recover: bool) -> Self {
        self.reader.recover = recover;
        self
    }

    /// Feeds reasoning text and returns what is final.
    pub fn push(&mut self, text: &str) -> Vec<ReasonEvent> {
        let mut out = Vec::new();
        if !self.on {
            self.say(&mut out, text.to_owned());
            return out;
        }
        if !self.open {
            self.open = true;
            self.code = Code::new();
        }
        self.buf.push_str(text);
        self.scan(&mut out);
        out
    }

    /// The answer has started (`</think>` came before it): the reasoning is settled as at its end.
    pub fn answer_started(&mut self) -> Vec<ReasonEvent> {
        let mut out = Vec::new();
        if self.on && self.open {
            self.open = false;
            self.settle(&mut out, true);
        }
        out
    }

    /// The stream ended. `natural`: the engine stopped by itself; a cut turn (length, cancelled) keeps its calls as
    /// reasoning text (S12d-R014 e).
    pub fn finish(&mut self, natural: bool) -> Vec<ReasonEvent> {
        let mut out = Vec::new();
        if self.on && self.open {
            self.open = false;
            self.settle(&mut out, natural);
        }
        out
    }

    /// Reasoning text that goes out; it advances the code state (S12d-R014 b).
    fn say(&mut self, out: &mut Vec<ReasonEvent>, text: String) {
        if text.is_empty() {
            return;
        }
        self.code.feed(&text);
        out.push(ReasonEvent::Reasoning(text));
    }

    /// Whether `text` (at a candidate's position) opens a candidate: a `<tool_call>`, or with recovery a declared bare
    /// `<function=NAME>` (R016 a). The line-start test is the caller's. `text` is not empty.
    fn opener_at(&self, text: &str) -> Option<Opener> {
        if text.starts_with(OPEN) {
            return Some(Opener::Whole);
        }
        if OPEN.starts_with(text) {
            return Some(Opener::Partial);
        }
        if !self.reader.recover {
            return None;
        }
        if let Some(rest) = text.strip_prefix(FUNC_START) {
            return match rest.find('>') {
                Some(gt) if self.reader.schemas.contains_key(&rest[..gt]) => Some(Opener::Whole),
                Some(_) => None,
                None if rest.len() <= RCALL_MAX && !rest.contains(char::is_whitespace) => {
                    Some(Opener::Partial)
                }
                None => None,
            };
        }
        FUNC_START.starts_with(text).then_some(Opener::Partial)
    }

    /// The first opener in `buf` that can start a candidate, with its position: a `<tool_call>` (the caller checks its
    /// line start), or with recovery a bare `<function=` at a line start outside code (R016 a).
    fn first_opener(&self) -> Option<(usize, Opener)> {
        let wrapped = self.buf.find(OPEN);
        if self.reader.recover {
            let limit = wrapped.unwrap_or(self.buf.len());
            let mut from = 0;
            while let Some(k) = self.buf[from..limit].find(FUNC_START) {
                let p = from + k;
                let mut code = self.code.clone();
                code.feed(&self.buf[..p]);
                if code.open_line_start()
                    && let Some(kind) = self.opener_at(&self.buf[p..])
                {
                    return Some((p, kind));
                }
                from = p + 1;
            }
        }
        wrapped.map(|p| (p, Opener::Whole))
    }

    /// Decides as much of `buf` as the text allows.
    fn scan(&mut self, out: &mut Vec<ReasonEvent>) {
        loop {
            if !self.pending.is_empty() {
                // calls wait for what follows: whitespace and more calls keep them, other text makes them quotes
                let ws = self.buf.len() - self.buf.trim_start().len();
                if ws > 0 {
                    let white: String = self.buf.drain(..ws).collect();
                    if let Some(last) = self.pending.last_mut() {
                        last.0.push_str(&white);
                    }
                }
                if self.buf.is_empty() {
                    return;
                }
                // a following candidate needs no line start of its own (S12d-R014 d)
                match self.opener_at(&self.buf) {
                    Some(Opener::Whole) => {}
                    Some(Opener::Partial) => return,
                    None => {
                        self.release(out, false);
                        continue;
                    }
                }
            } else {
                match self.first_opener() {
                    Some((p, kind)) => {
                        let text: String = self.buf.drain(..p).collect();
                        self.say(out, text);
                        if kind == Opener::Partial {
                            return;
                        }
                    }
                    None => {
                        // hold back a partial opener; everything before it is reasoning text
                        let mut keep = ToolParser::holdback(&self.buf, OPEN);
                        if self.reader.recover {
                            keep = keep.max(ToolParser::holdback(&self.buf, FUNC_START));
                        }
                        let emit = self.buf.len() - keep;
                        let text: String = self.buf.drain(..emit).collect();
                        self.say(out, text);
                        return;
                    }
                }
                if !self.code.open_line_start() {
                    // mid-sentence, in a fence or in inline code: a quoted tag, not a call
                    self.refuse_opener(out);
                    continue;
                }
            }
            // buf starts with a candidate (S12d-R014 b, c; R016 a): read it once its block is complete
            let Some((raw_len, body_start, body_end)) = self.candidate_span() else {
                if self.buf.len() > RCALL_MAX {
                    self.refuse_opener(out);
                    continue;
                }
                return;
            };
            if raw_len > RCALL_MAX {
                self.refuse_opener(out);
                continue;
            }
            let calls = self.read(&self.buf[body_start..body_end]);
            let raw: String = self.buf.drain(..raw_len).collect();
            if calls.is_some() || !self.pending.is_empty() {
                self.pending.push((raw, calls));
            } else {
                self.say(out, raw);
            }
        }
    }

    /// The candidate at the front of `buf`: its raw length and the range of its body, or `None` while it is not
    /// complete. A `<tool_call>` block ends by R015 b (or the fallback at the end, R015 c); a bare call ends at its
    /// `</function>`, and a `</tool_call>` after it (after whitespace) is its closer (R016 a).
    fn candidate_span(&self) -> Option<(usize, usize, usize)> {
        if self.buf.starts_with(OPEN) {
            let body_start = OPEN.len();
            let e = block_end(&self.buf[body_start..], self.last)?;
            return Some((body_start + e + CLOSE.len(), body_start, body_start + e));
        }
        let end = function_end(&self.buf, self.last)?;
        let rest = &self.buf[end..];
        let t = rest.trim_start();
        if t.starts_with(CLOSE) {
            return Some((end + (rest.len() - t.len()) + CLOSE.len(), 0, end));
        }
        if !self.last && (t.is_empty() || CLOSE.starts_with(t)) {
            return None; // the closer may still be on its way
        }
        Some((end, 0, end))
    }

    /// A candidate that cannot be a call: its opener is reasoning text and the scan resumes after it. Calls pending
    /// before it are quotes (they were followed by text).
    fn refuse_opener(&mut self, out: &mut Vec<ReasonEvent>) {
        self.release(out, false);
        let n = if self.buf.starts_with(OPEN) {
            OPEN.len()
        } else {
            FUNC_START.len()
        };
        let tag: String = self.buf.drain(..n).collect();
        self.say(out, tag);
    }

    /// The end of the reasoning: a candidate still open is reasoning text; pending calls are acts only when the end is
    /// natural and nothing but whitespace came after them; any other held text is reasoning text too.
    fn settle(&mut self, out: &mut Vec<ReasonEvent>, natural: bool) {
        // the end is known now: a candidate that closes only by the fallback (S12d-R015 c) is read as such
        self.last = true;
        self.scan(out);
        self.last = false;
        if !self.buf.is_empty() && self.opener_at(&self.buf).is_some() {
            self.release(out, false);
        } else if !self.pending.is_empty() {
            let clean = natural && self.buf.is_empty();
            self.release(out, clean);
        }
        let rest = std::mem::take(&mut self.buf);
        self.say(out, rest);
    }

    /// Settles the pending candidates: acts when `deliver`, otherwise their text. Counts per call (S15-R023).
    fn release(&mut self, out: &mut Vec<ReasonEvent>, deliver: bool) {
        for (raw, calls) in std::mem::take(&mut self.pending) {
            match calls {
                Some(calls) if deliver => {
                    self.rescued += calls.len();
                    out.extend(
                        calls
                            .into_iter()
                            .map(|(name, arguments)| ReasonEvent::Call { name, arguments }),
                    );
                }
                Some(calls) => {
                    self.refused += calls.len();
                    self.say(out, raw)
                }
                None => self.say(out, raw),
            }
        }
    }

    /// The calls of a candidate's body, read as the answer path reads a block (R009, R010, R001), if every call in it
    /// is declared and the body parses (S12d-R001, R014 d, R016 b).
    fn read(&self, body: &str) -> Option<Vec<(String, Value)>> {
        let calls = self.reader.read_block(body)?;
        calls
            .iter()
            .all(|(name, _)| self.reader.schemas.contains_key(name))
            .then_some(calls)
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

/// Whether `tool_choice` says that no tools are offered (spec S12d-R007).
pub(crate) fn offers_none(choice: Option<&Value>) -> bool {
    choice_of(choice).0 == "none"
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

/// Whether a parameter is declared as a string by its `schema`.
fn is_text(schema: Option<&Value>) -> bool {
    schema.and_then(|p| p.get("type")).and_then(Value::as_str) == Some("string")
}

/// A parameter's value from its text (S12d-R001): the text of a declared string; of any other the JSON it holds, else the text. The
/// streamed pieces and the final parse both read it here: they must add up to the same arguments.
fn typed_value(raw: &str, text: bool) -> Value {
    (!text)
        .then(|| serde_json::from_str(raw).ok())
        .flatten()
        .unwrap_or_else(|| Value::String(raw.to_owned()))
}

/// The text inside a parameter's `<parameter=..>...</parameter>`: one leading and one trailing newline removed (S12d-R001).
fn unframe(raw: &str) -> &str {
    let v = raw.strip_prefix('\n').unwrap_or(raw);
    v.strip_suffix('\n').unwrap_or(v)
}

/// `text` as the inside of a JSON string, as Python's `json.dumps(ensure_ascii=False)` writes it (per character).
fn json_text(text: &str) -> String {
    let q = py_json::dumps(&Value::String(text.to_owned()), None, false);
    q[1..q.len() - 1].to_owned()
}

/// Where the scanner is in the block of a streamed call (S12d-R012).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Member {
    /// between parameters (text there is skipped, as R001 does)
    Between,
    /// a string-typed value: `value` is where its raw text starts; `done` bytes of its decoded text are sent
    Text { value: usize, done: usize },
    /// a value of another type, sent whole once its `</parameter>` is in; `value` is where its raw text starts
    Raw { value: usize },
    /// the structural `</function>` came: no more parameters
    Done,
}

/// A template-form call whose arguments are being sent as they are written (spec S12d-R012). The JSON text sent so far
/// is always a prefix of the final arguments' JSON, so the rest can be appended when the block closes.
#[derive(Debug)]
struct Streamed {
    name: String,
    /// the tool's `properties` schema: the declared type of each parameter
    props: Value,
    /// the JSON text sent so far, starting with `{`
    emitted: String,
    /// offset in the block up to which the scanner has read (between parameters)
    pos: usize,
    /// the parameter being read
    key: String,
    member: Member,
}

impl Streamed {
    /// The call's start: its `<function=NAME>` is complete at the start of `body` (after whitespace), NAME valid.
    fn start(body: &str, schemas: &Map<String, Value>) -> Option<Self> {
        let rest = body.trim_start().strip_prefix(FUNC_START)?;
        let gt = rest.find('>')?;
        let name = &rest[..gt];
        if name.is_empty() || name.contains(char::is_whitespace) {
            return None;
        }
        let props = schemas
            .get(name)
            .and_then(|s| s.get("properties"))
            .cloned()
            .unwrap_or(Value::Null);
        Some(Self {
            name: name.to_owned(),
            props,
            emitted: "{".to_owned(),
            pos: body.len() - rest.len() + gt + 1,
            key: String::new(),
            member: Member::Between,
        })
    }

    /// What a closed call still needs after the text sent so far (the open string, the object).
    fn closing(&self) -> &'static str {
        if matches!(self.member, Member::Text { .. }) {
            "\"}"
        } else {
            "}"
        }
    }

    /// `, "key": ` (or `"key": ` for the first member) for the parameter being read.
    fn open_member(&self) -> String {
        let sep = if self.emitted.len() == 1 { "" } else { ", " };
        format!(
            "{sep}{}: ",
            py_json::dumps(&Value::String(self.key.clone()), None, false)
        )
    }

    fn declared_string(&self) -> bool {
        is_text(self.props.get(self.key.as_str()))
    }

    fn send(&mut self, out: &mut String, piece: &str) {
        self.emitted.push_str(piece);
        out.push_str(piece);
    }

    /// Reads `body` (the block so far, or the whole block) and returns the JSON text that is now safe to send (S12d-R012,
    /// S12d-R015 d). Text after the structural `</function>` is left to the final parse (R012 e).
    fn advance(&mut self, body: &str) -> String {
        let mut out = String::new();
        loop {
            match self.member {
                Member::Done => break,
                Member::Between => {
                    // a position past the text (a value read across a closer that the block did not keep) waits
                    let Some(rest) = body.get(self.pos..) else {
                        break;
                    };
                    let t = rest.trim_start();
                    let at = self.pos + rest.len() - t.len();
                    if t.starts_with(PARAM_START) {
                        let name_at = at + PARAM_START.len();
                        let Some(gt) = body[name_at..].find('>') else {
                            self.pos = at;
                            break;
                        };
                        self.key = body[name_at..name_at + gt].to_owned();
                        let value = name_at + gt + 1;
                        self.pos = value;
                        if self.declared_string() {
                            let head = format!("{}\"", self.open_member());
                            self.send(&mut out, &head);
                            self.member = Member::Text { value, done: 0 };
                        } else {
                            self.member = Member::Raw { value };
                        }
                    } else if t.starts_with(FUNC_END) {
                        self.member = Member::Done;
                        break;
                    } else if t.is_empty() || PARAM_START.starts_with(t) || FUNC_END.starts_with(t)
                    {
                        self.pos = at;
                        break;
                    } else {
                        // not in the call format: the final parse decides what this call is
                        self.member = Member::Done;
                        break;
                    }
                }
                Member::Raw { value } => {
                    let Some(region) = body.get(value..) else {
                        break;
                    };
                    let Some(e) = param_end(region, false) else {
                        break;
                    };
                    let v = typed_value(unframe(&region[..e]), false);
                    let piece =
                        format!("{}{}", self.open_member(), py_json::dumps(&v, None, false));
                    self.send(&mut out, &piece);
                    self.pos = value + e + PARAM_END.len();
                    self.member = Member::Between;
                }
                Member::Text { value, done } => {
                    let Some(region) = body.get(value..) else {
                        break;
                    };
                    if let Some(e) = param_end(region, false) {
                        // the value is complete: send the rest of its text and close the string
                        let text = unframe(&region[..e]);
                        let rest = text.get(done..).unwrap_or("");
                        let piece = format!("{}\"", json_text(rest));
                        self.send(&mut out, &piece);
                        self.pos = value + e + PARAM_END.len();
                        self.member = Member::Between;
                        continue;
                    }
                    let cur = region.strip_prefix('\n').unwrap_or(region);
                    // a closer may still end the value, and trailing whitespace may be trimmed: both wait
                    let safe = cur[..value_hold(cur)].trim_end().len();
                    if safe > done {
                        let piece = json_text(&cur[done..safe]);
                        self.send(&mut out, &piece);
                        self.member = Member::Text { value, done: safe };
                    }
                    break;
                }
            }
        }
        out
    }
}

impl ToolParser {
    /// Streams the block being read up to `end` (S12d-R012): the start once it is known, then the safe text.
    fn stream_step(&mut self, end: usize, out: &mut Vec<ToolEvent>) {
        let body = &self.buf[..end];
        if self.stream.is_none() {
            let Some(s) = Streamed::start(body, &self.schemas) else {
                return;
            };
            out.push(ToolEvent::CallStart {
                name: s.name.clone(),
            });
            out.push(ToolEvent::Args("{".to_owned()));
            self.stream = Some(s);
        }
        let Some(s) = self.stream.as_mut() else {
            return;
        };
        let text = s.advance(body);
        if !text.is_empty() {
            out.push(ToolEvent::Args(text));
        }
    }

    /// Closes a started call at its `</tool_call>` (S12d-R012 f): the R001 arguments, with the JSON they carry sent as
    /// the rest of the streamed text; if the block no longer reads as a call, the call ends with what was sent.
    fn end_stream(s: Streamed, calls: Option<Vec<(String, Value)>>, out: &mut Vec<ToolEvent>) {
        // without recovery a block is one call (read_block), so the started call is its first and only one
        let arguments = match calls.and_then(|c| c.into_iter().next()) {
            Some((_, arguments)) => {
                let full = py_json::dumps(&arguments, None, false);
                if let Some(rest) = full.strip_prefix(s.emitted.as_str())
                    && !rest.is_empty()
                {
                    out.push(ToolEvent::Args(rest.to_owned()));
                }
                arguments
            }
            None => {
                let closing = s.closing();
                out.push(ToolEvent::Args(closing.to_owned()));
                serde_json::from_str(&format!("{}{closing}", s.emitted))
                    .unwrap_or_else(|_| Value::Object(Map::new()))
            }
        };
        out.push(ToolEvent::Call {
            name: s.name,
            arguments,
            complete: true,
        });
    }
}

#[cfg(test)]
mod value_tests {
    use super::{is_text, typed_value};
    use serde_json::{Value, json};

    // covers S12d-R001
    #[test]
    fn a_value_is_json_unless_it_is_declared_or_only_reads_as_text() {
        for (raw, value) in [
            ("1", json!(1)),
            ("true", json!(true)),
            ("[1, 2]", json!([1, 2])),
            ("null", Value::Null),
            ("\"x\"", json!("x")),
            // not JSON: the text itself
            ("01", json!("01")),
            ("{", json!("{")),
            ("Paris", json!("Paris")),
            ("", json!("")),
        ] {
            assert_eq!(typed_value(raw, false), value, "{raw:?}");
            assert_eq!(
                typed_value(raw, true),
                json!(raw),
                "{raw:?} declared a string"
            );
        }
        assert!(is_text(Some(&json!({"type": "string"}))));
        for schema in [
            json!({"type": "integer"}),
            json!({"type": ["string", "null"]}),
            json!({}),
        ] {
            assert!(!is_text(Some(&schema)), "{schema}");
        }
        assert!(!is_text(None));
    }
}
