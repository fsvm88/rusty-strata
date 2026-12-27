//! Anthropic Messages API (spec S12b): request normalisation, streaming event encoder, and the non-stream fold.

use serde_json::{Map, Value, json};

use crate::Out;
use crate::error::ApiError;
use crate::openai::{ChatRequest, effort_kwargs, parse_sampling, tool_name};
use crate::stop::stop_strings;
use crate::think::Kind;

const BILLING_HEADER: &str = "x-anthropic-billing-header:";

fn find(hay: &[char], needle: &str, from: usize) -> Option<usize> {
    let n: Vec<char> = needle.chars().collect();
    (from..=hay.len().saturating_sub(n.len()))
        .find(|&i| hay.len() >= n.len() && hay[i..i + n.len()] == n[..])
}

/// Claude Code starts its system prompt with a billing header whose `cch=` value changes on every request and whose
/// version's 4th part changes per session. Both are pinned to `f`s so the prompt prefix (and any prefix cache) is stable
/// (spec S12b-R006). Only a header at the very start is touched, and only within its first 160 characters.
#[must_use]
pub fn pin_billing_stamp(system: &str) -> String {
    if !system.starts_with(BILLING_HEADER) {
        return system.to_owned();
    }
    let mut s: Vec<char> = system.chars().collect();
    let hdr = BILLING_HEADER.chars().count();
    if let Some(cch) = find(&s, "cch=", hdr).filter(|&i| i <= 160) {
        let v = cch + 4;
        if let Some(end) = find(&s, ";", v).filter(|&e| e > v && e - v <= 16) {
            s[v..end].fill('f');
        }
    }
    if let Some(cv) = find(&s, "cc_version=", 0).filter(|&i| i <= 160) {
        let v = cv + "cc_version=".len();
        if let Some(end) = find(&s, ";", cv).filter(|&e| v < e && e - v <= 64) {
            let version: String = s[v..end].iter().collect();
            let parts: Vec<&str> = version.split('.').collect();
            if parts.len() > 3 {
                let tail = v + parts[..3].join(".").chars().count() + 1;
                s[tail..end].fill('f');
            }
        }
    }
    s.into_iter().collect()
}

/// The text of a string or of a list of blocks, joined; `other` says what a block of another type (its name) becomes.
fn text_of(
    v: &Value,
    other: impl Fn(&str) -> Result<String, ApiError>,
) -> Result<String, ApiError> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => blocks
            .iter()
            .map(|b| {
                let kind = b.get("type").and_then(Value::as_str);
                match (b.get("text").and_then(Value::as_str), kind) {
                    (Some(text), _) => Ok(text.to_owned()),
                    (None, Some("text")) => Ok(String::new()),
                    (None, kind) => other(kind.unwrap_or("unknown block")),
                }
            })
            .collect(),
        _ => Ok(String::new()),
    }
}

/// The content of a `tool_result`. What is not text is named, not dropped without a word, and not refused: the result stays in the
/// client's history, and each later turn would be refused with it (S12b-R007).
fn result_text(content: Option<&Value>) -> Result<String, ApiError> {
    text_of(content.unwrap_or(&Value::Null), |kind| {
        Ok(format!("[{kind}: not supported by this server, left out]"))
    })
}

fn budget_effort(tokens: &Value) -> Option<Value> {
    let n = tokens.as_i64()?;
    Some(json!(if n < 2048 {
        "low"
    } else if n < 8192 {
        "medium"
    } else {
        "xhigh"
    }))
}

/// Parses and validates a Messages request into the template-level request (spec S12b-R006..R009).
///
/// # Errors
/// [`ApiError`] (400) naming the offending field.
pub fn parse_messages_request(req: &Value) -> Result<ChatRequest, ApiError> {
    let obj = req
        .as_object()
        .ok_or_else(|| ApiError::invalid("send a JSON object"))?;
    let raw = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::invalid("messages: expected a list"))?;
    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = obj.get("system").filter(|v| !v.is_null()) {
        let text = text_of(sys, |kind| {
            Err(ApiError::invalid(format!(
                "system: expected text blocks, not {kind}"
            )))
        })?;
        if !text.is_empty() {
            messages.push(json!({"role": "system", "content": pin_billing_stamp(&text)}));
        }
    }
    for m in raw {
        let m = m
            .as_object()
            .ok_or_else(|| ApiError::invalid("messages: each message must be an object"))?;
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" && role != "assistant" {
            return Err(ApiError::invalid(format!(
                "messages: role must be \"user\" or \"assistant\", not {role:?}"
            )));
        }
        match m.get("content") {
            Some(Value::String(s)) => messages.push(json!({"role": role, "content": s})),
            Some(Value::Array(blocks)) => {
                let (mut text, mut reasoning, mut calls) =
                    (String::new(), String::new(), Vec::new());
                for b in blocks {
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            text.push_str(b.get("text").and_then(Value::as_str).unwrap_or(""))
                        }
                        Some("thinking") => reasoning
                            .push_str(b.get("thinking").and_then(Value::as_str).unwrap_or("")),
                        Some("tool_use") => {
                            // the same normalisation as the OpenAI path (upstream `tool_arguments`): an object is
                            // used as it is, a JSON-object string is parsed, anything else is wrapped
                            let input = crate::openai::tool_arguments(b.get("input"));
                            calls.push(
                                json!({"function": {"name": b.get("name"), "arguments": input}}),
                            );
                        }
                        Some("tool_result") => {
                            // content blocks keep their order: flush the text that precedes the result first, so a
                            // `[text, tool_result]` turn is not rendered as `[tool_result, text]`
                            if !text.is_empty() || !reasoning.is_empty() || !calls.is_empty() {
                                let mut out = Map::new();
                                out.insert("role".into(), json!(role));
                                out.insert("content".into(), json!(text));
                                if !reasoning.is_empty() {
                                    out.insert("reasoning_content".into(), json!(reasoning));
                                }
                                if !calls.is_empty() {
                                    out.insert(
                                        "tool_calls".into(),
                                        Value::Array(std::mem::take(&mut calls)),
                                    );
                                }
                                messages.push(Value::Object(out));
                                text.clear();
                                reasoning.clear();
                                calls.clear();
                            }
                            messages.push(
                                json!({"role": "tool", "content": result_text(b.get("content"))?}),
                            );
                        }
                        Some("image") => {
                            return Err(ApiError::invalid(
                                "images are not supported by this server",
                            ));
                        }
                        _ => return Err(ApiError::invalid("messages: unknown content block type")),
                    }
                }
                if !text.is_empty() || !reasoning.is_empty() || !calls.is_empty() {
                    let mut out = Map::new();
                    out.insert("role".into(), json!(role));
                    out.insert("content".into(), json!(text));
                    if !reasoning.is_empty() {
                        out.insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !calls.is_empty() {
                        out.insert(
                            "tool_calls".into(),
                            Value::Array(std::mem::take(&mut calls)),
                        );
                    }
                    messages.push(Value::Object(out));
                }
            }
            _ => {
                return Err(ApiError::invalid(
                    "messages: content must be a string or a list of blocks",
                ));
            }
        }
    }
    // an empty conversation (or one with no user turn) is a malformed request, not a prompt to bill
    if !messages.iter().any(|m| m["role"] == "user") {
        return Err(ApiError::invalid(
            "messages: there must be at least one user message",
        ));
    }
    let tools = match obj.get("tools") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) if a.is_empty() => None,
        Some(Value::Array(a)) => {
            let mut out = Vec::new();
            for t in a {
                let name = tool_name(t.get("name"))
                    .ok_or_else(|| ApiError::invalid("tools: each tool needs a name"))?;
                let schema = t.get("input_schema").cloned().unwrap_or_else(|| json!({}));
                if !schema.is_object() {
                    return Err(ApiError::invalid(
                        "tools: input_schema must be a JSON schema object",
                    ));
                }
                out.push(json!({"name": name, "description": t.get("description").cloned().unwrap_or_else(|| json!("")), "parameters": schema}));
            }
            Some(out)
        }
        Some(_) => return Err(ApiError::invalid("tools: expected a list")),
    };
    let tools = tools.filter(|_| !crate::toolcall::offers_none(obj.get("tool_choice")));

    let mut kwargs = Map::new();
    let thinking = obj.get("thinking").filter(|v| v.is_object());
    let effort = obj
        .get("output_config")
        .and_then(|c| c.get("effort"))
        .filter(|v| !v.is_null());
    if thinking.and_then(|t| t.get("type")).and_then(Value::as_str) == Some("disabled") {
        kwargs.insert("enable_thinking".into(), json!(false));
    } else if let Some(e) = effort {
        effort_kwargs("output_config.effort", e, &mut kwargs)?;
    } else if let Some(eff) = thinking
        .and_then(|t| t.get("budget_tokens"))
        .and_then(budget_effort)
    {
        kwargs.insert("reasoning_effort".into(), eff);
    }
    let max_new = match obj.get("max_tokens").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| ApiError::invalid("max_tokens: expected an integer"))?;
            (n > 0).then_some(n as usize)
        }
    };
    let force = crate::toolcall::forced_opening(obj.get("tool_choice"), tools.as_deref());
    let (checkpoint, prefix) = crate::openai::cache_hints(req);
    Ok(ChatRequest {
        return_progress: false,
        format: None,
        force,
        messages,
        tools,
        kwargs,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        max_new,
        sampling: parse_sampling(req)?,
        stop: stop_strings(req).map_err(ApiError::invalid)?,
        checkpoint,
        prefix,
    })
}

#[derive(PartialEq, Clone, Copy)]
enum Open {
    Thinking,
    Text,
    ToolUse,
}

/// Turns the generation's pieces into Anthropic stream events (the same events feed streaming and the non-stream fold).
pub struct Encoder {
    id: String,
    model: String,
    prompt_tokens: usize,
    index: i64,
    open: Option<Open>,
    /// a streamed call (spec S12d-R013 a) has its block open and its pieces are being sent
    streamed: bool,
    /// reasoning that arrived while a tool call was open: emitted after the call, so the call's input is never
    /// interrupted by a thinking block (Anthropic allows one open block at a time)
    deferred: String,
}

impl Encoder {
    /// A new encoder; `id` is the `msg_...` id.
    #[must_use]
    pub fn new(id: String, model: String, prompt_tokens: usize) -> Self {
        Self {
            id,
            model,
            prompt_tokens,
            index: -1,
            open: None,
            streamed: false,
            deferred: String::new(),
        }
    }

    /// The `message_start` event.
    #[must_use]
    pub fn start(&self) -> (String, Value) {
        (
            "message_start".into(),
            json!({"type": "message_start", "message": {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": self.prompt_tokens, "output_tokens": 0}}}),
        )
    }

    fn close(&mut self, out: &mut Vec<(String, Value)>) {
        if self.open.take().is_some() {
            out.push((
                "content_block_stop".into(),
                json!({"type": "content_block_stop", "index": self.index}),
            ));
        }
    }

    fn open_block(&mut self, kind: Open, block: Value, out: &mut Vec<(String, Value)>) {
        self.close(out);
        self.index += 1;
        self.open = Some(kind);
        out.push((
            "content_block_start".into(),
            json!({"type": "content_block_start", "index": self.index, "content_block": block}),
        ));
    }

    /// Emits reasoning held back while a tool call was open as its own complete thinking block.
    fn flush_deferred(&mut self, out: &mut Vec<(String, Value)>) {
        if self.deferred.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.deferred);
        self.open_block(
            Open::Thinking,
            json!({"type": "thinking", "thinking": "", "signature": ""}),
            out,
        );
        out.push(("content_block_delta".into(), json!({"type": "content_block_delta", "index": self.index, "delta": {"type": "thinking_delta", "thinking": text}})));
        self.close(out);
    }

    /// Encodes one piece. `call_id` supplies ids for tool calls.
    pub(crate) fn push(
        &mut self,
        o: Out,
        call_id: &mut dyn FnMut() -> String,
    ) -> Vec<(String, Value)> {
        let mut out = Vec::new();
        match o {
            Out::Piece(Kind::Reasoning, t) => {
                if self.open == Some(Open::ToolUse) {
                    // a model that re-opens  thinking inside an argument: keep the call's input contiguous
                    self.deferred.push_str(&t);
                    return out;
                }
                if self.open != Some(Open::Thinking) {
                    self.open_block(
                        Open::Thinking,
                        json!({"type": "thinking", "thinking": "", "signature": ""}),
                        &mut out,
                    );
                }
                out.push(("content_block_delta".into(), json!({"type": "content_block_delta", "index": self.index, "delta": {"type": "thinking_delta", "thinking": t}})));
            }
            Out::Piece(Kind::Content, t) => {
                if self.open != Some(Open::Text) {
                    self.open_block(Open::Text, json!({"type": "text", "text": ""}), &mut out);
                }
                out.push(("content_block_delta".into(), json!({"type": "content_block_delta", "index": self.index, "delta": {"type": "text_delta", "text": t}})));
            }
            Out::CallStart { name } => {
                // spec S12d-R013 a: the block opens as the call starts; its input follows as pieces
                self.open_block(
                    Open::ToolUse,
                    json!({"type": "tool_use", "id": call_id(), "name": name, "input": {}}),
                    &mut out,
                );
                self.streamed = true;
            }
            Out::Args(text) => {
                if self.streamed {
                    out.push((
                        "content_block_delta".into(),
                        json!({"type": "content_block_delta", "index": self.index,
                        "delta": {"type": "input_json_delta", "partial_json": text}}),
                    ));
                }
            }
            // the pieces carried the whole input (spec S12d-R013 a): the block only closes
            Out::Call { .. } if std::mem::take(&mut self.streamed) => {
                self.close(&mut out);
                self.flush_deferred(&mut out);
            }
            Out::Call {
                name, arguments, ..
            } => {
                self.open_block(
                    Open::ToolUse,
                    json!({"type": "tool_use", "id": call_id(), "name": name, "input": {}}),
                    &mut out,
                );
                out.push(("content_block_delta".into(), json!({"type": "content_block_delta", "index": self.index,
                    "delta": {"type": "input_json_delta", "partial_json": strata_template::py_json::dumps(&arguments, None, false)}})));
                self.flush_deferred(&mut out);
            }
            Out::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                stop_sequence,
                ..
            } => {
                self.flush_deferred(&mut out);
                self.close(&mut out);
                let stop_reason = if stop_sequence.is_some() {
                    "stop_sequence"
                } else {
                    match finish {
                        "tool_calls" => "tool_use",
                        "length" => "max_tokens",
                        _ => "end_turn",
                    }
                };
                out.push(("message_delta".into(), json!({"type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                    "usage": {"input_tokens": prompt_tokens, "cache_read_input_tokens": cached_tokens, "output_tokens": completion_tokens}})));
                out.push(("message_stop".into(), json!({"type": "message_stop"})));
            }
            Out::Failed(m) => {
                self.flush_deferred(&mut out);
                self.close(&mut out);
                out.push((
                    "error".into(),
                    json!({"type": "error", "error": {"type": "api_error", "message": m}}),
                ));
            }
        }
        out
    }
}

/// Folds stream events into the non-stream message (upstream `anthropic_collect`).
#[must_use]
pub fn fold_message(events: &[(String, Value)]) -> Value {
    let mut msg = Value::Null;
    let mut blocks: Vec<Value> = Vec::new();
    let mut json_buf: Vec<Option<String>> = Vec::new();
    for (name, e) in events {
        match name.as_str() {
            "message_start" => msg = e["message"].clone(),
            "content_block_start" => {
                blocks.push(e["content_block"].clone());
                json_buf.push(None);
            }
            "content_block_delta" => {
                let (Some(b), Some(buf)) = (blocks.last_mut(), json_buf.last_mut()) else {
                    continue;
                };
                let d = &e["delta"];
                match d["type"].as_str() {
                    Some("text_delta") => {
                        b["text"] = json!(format!(
                            "{}{}",
                            b["text"].as_str().unwrap_or(""),
                            d["text"].as_str().unwrap_or("")
                        ))
                    }
                    Some("thinking_delta") => {
                        b["thinking"] = json!(format!(
                            "{}{}",
                            b["thinking"].as_str().unwrap_or(""),
                            d["thinking"].as_str().unwrap_or("")
                        ))
                    }
                    _ => buf
                        .get_or_insert_with(String::new)
                        .push_str(d["partial_json"].as_str().unwrap_or("")),
                }
            }
            "content_block_stop" => {
                if let Some(Some(buf)) = json_buf.last().cloned() {
                    match serde_json::from_str::<Value>(if buf.is_empty() { "{}" } else { &buf }) {
                        Ok(v) => {
                            if let Some(b) = blocks.last_mut() {
                                b["input"] = v;
                            }
                        }
                        Err(_) => {
                            blocks.pop();
                            json_buf.pop();
                        }
                    }
                }
            }
            "message_delta" => {
                msg["stop_reason"] = e["delta"]["stop_reason"].clone();
                msg["stop_sequence"] = e["delta"]["stop_sequence"].clone();
                if let (Some(u), Some(new)) = (msg["usage"].as_object_mut(), e["usage"].as_object())
                {
                    u.extend(new.clone());
                }
            }
            _ => {}
        }
    }
    msg["content"] = Value::Array(blocks);
    msg
}
