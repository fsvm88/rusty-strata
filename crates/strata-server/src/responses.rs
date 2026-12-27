//! OpenAI Responses API, stateless (spec S12c): request normalisation and the item/event assembler.

use std::collections::HashMap;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use serde_json::{Map, Value, json};

use crate::Out;
use crate::error::ApiError;
use crate::openai::{ChatRequest, effort_kwargs, parse_sampling, tool_name};
use crate::think::Kind;

const ENCRYPTED_PREFIX: &str = "strata.r1:";

/// A request error in the Responses envelope `{"error": {message, type, param, code}}`.
#[derive(Debug)]
pub struct RespError {
    /// HTTP status.
    pub status: StatusCode,
    /// `type`.
    pub kind: &'static str,
    /// Message.
    pub message: String,
    /// Offending parameter.
    pub param: Option<String>,
    /// Machine code.
    pub code: Option<&'static str>,
}

impl RespError {
    fn bad(message: impl Into<String>, param: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
            param: Some(param.into()),
            code: None,
        }
    }
    /// 502 `structured_output_failed` (spec S12e-R009).
    pub(crate) fn structured(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            kind: "structured_output_failed",
            message: message.into(),
            param: None,
            code: Some("structured_output_failed"),
        }
    }
    fn coded(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }
}

impl From<ApiError> for RespError {
    fn from(e: ApiError) -> Self {
        Self {
            status: e.status,
            kind: e.kind,
            message: e.message,
            param: None,
            code: None,
        }
    }
}

impl IntoResponse for RespError {
    fn into_response(self) -> Response {
        (
            self.status,
            axum::Json(json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}})),
        )
            .into_response()
    }
}

/// Template tool name -> (namespace, name, kind) for mapping calls back.
pub type Names = HashMap<String, (Option<String>, String, String)>;

/// What the response needs of the request besides the chat-path request.
pub struct Parsed {
    /// How template tool names map back to Responses items.
    pub names: Names,
    /// `include` asked for `reasoning.encrypted_content`.
    pub encrypted: bool,
    /// The request as sent (echoed in the response object).
    pub echo: Value,
}

fn text_of_parts(content: &Value, param: &str) -> Result<String, RespError> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for (j, part) in parts.iter().enumerate() {
                if let Some(s) = part.as_str() {
                    out.push_str(s);
                    continue;
                }
                let Some(o) = part.as_object() else {
                    return Err(RespError::bad(
                        "expected a content part object",
                        format!("{param}[{j}]"),
                    ));
                };
                let text = |k: &str| o.get(k).and_then(Value::as_str).unwrap_or("");
                match o.get("type").and_then(Value::as_str) {
                    Some(
                        "input_text" | "output_text" | "text" | "summary_text" | "reasoning_text",
                    ) => out.push_str(text("text")),
                    Some("refusal") => out.push_str(text("refusal")),
                    Some("input_image" | "image_url") => {
                        return Err(RespError::bad(
                            "images are not supported by this server",
                            format!("{param}[{j}]"),
                        )
                        .coded("unsupported_parameter"));
                    }
                    _ => {
                        return Err(RespError::bad(
                            "content parts of this type are not supported (text is)",
                            format!("{param}[{j}].type"),
                        )
                        .coded("unsupported_parameter"));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(RespError::bad(
            "expected a string or an array of content parts",
            param,
        )),
    }
}

fn reasoning_text(item: &Value, param: &str) -> Result<String, RespError> {
    let texts: String = item
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|p| {
            matches!(
                p.get("type").and_then(Value::as_str),
                Some("reasoning_text" | "text")
            )
        })
        .filter_map(|p| p.get("text").and_then(Value::as_str))
        .collect();
    if !texts.is_empty() {
        return Ok(texts);
    }
    if let Some(enc) = item
        .get("encrypted_content")
        .and_then(Value::as_str)
        .and_then(|e| e.strip_prefix(ENCRYPTED_PREFIX))
    {
        let damaged = || {
            RespError::bad(
                "this reasoning item's encrypted_content is damaged",
                format!("{param}.encrypted_content"),
            )
            .coded("invalid_encrypted_content")
        };
        let raw = base64::engine::general_purpose::STANDARD
            .decode(enc)
            .map_err(|_| damaged())?;
        let v: Value = serde_json::from_slice(&raw).map_err(|_| damaged())?;
        return v
            .get("text")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(damaged);
    }
    Ok(String::new())
}

/// A stored call's `arguments` as the object the prompt renders (S12c-R005), by the rule of the other APIs.
fn arguments_of(raw: Option<&Value>, param: &str) -> Result<Value, RespError> {
    match raw {
        None | Some(Value::Null | Value::Object(_) | Value::String(_)) => {
            Ok(crate::openai::tool_arguments(raw))
        }
        Some(_) => Err(RespError::bad(
            "function_call arguments must be a JSON string",
            param,
        )),
    }
}

fn tool_output(item: &Value, param: &str) -> Result<String, RespError> {
    match item.get("output") {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(v @ Value::Object(_)) => Ok(strata_template::py_json::dumps(v, None, false)),
        Some(v) => text_of_parts(v, &format!("{param}.output")),
        None => Ok(String::new()),
    }
}

fn call_id_of(m: &Value) -> Option<&str> {
    m.get("_call_id").and_then(Value::as_str)
}

/// Each run of tool messages follows the call order of the assistant turn before it; private ids are dropped.
fn order_tool_results(messages: &mut [Value]) {
    let mut i = 0;
    while i < messages.len() {
        if messages[i]["role"] != "tool" {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < messages.len() && messages[j]["role"] == "tool" {
            j += 1;
        }
        let order: Vec<String> = if i == 0 {
            vec![]
        } else {
            messages[i - 1]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|c| call_id_of(c).map(str::to_owned))
                .collect()
        };
        let rank = |m: &Value| {
            call_id_of(m)
                .and_then(|id| order.iter().position(|o| o == id))
                .unwrap_or(order.len())
        };
        messages[i..j].sort_by_key(rank);
        i = j;
    }
    for m in messages {
        if let Some(o) = m.as_object_mut() {
            o.remove("_call_id");
            if let Some(calls) = o.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for c in calls {
                    if let Some(co) = c.as_object_mut() {
                        co.remove("_call_id");
                    }
                }
            }
        }
    }
}

fn input_messages(req: &Map<String, Value>) -> Result<Vec<Value>, RespError> {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(ins) = req.get("instructions").filter(|v| !v.is_null()) {
        let t = text_of_parts(ins, "instructions")?;
        if !t.is_empty() {
            messages.push(json!({"role": "system", "content": t}));
        }
    }
    let items = match req.get("input") {
        None | Some(Value::Null) => {
            return Err(RespError::bad(
                "input is required: a string or an array of input items",
                "input",
            )
            .coded("missing_required_parameter"));
        }
        Some(Value::String(s)) => vec![json!({"type": "message", "role": "user", "content": s})],
        Some(Value::Array(a)) => a.clone(),
        Some(_) => {
            return Err(RespError::bad(
                "input must be a string or an array of input items",
                "input",
            ));
        }
    };
    let mut thinking = String::new();
    // index in `messages` of the assistant turn the next function_call joins
    let mut open: Option<usize> = None;
    let new_turn = |messages: &mut Vec<Value>, thinking: &mut String, content: String| {
        let mut m = json!({"role": "assistant", "content": content});
        if !thinking.is_empty() {
            m["reasoning_content"] = json!(std::mem::take(thinking));
        }
        messages.push(m);
        messages.len() - 1
    };
    for (i, item) in items.iter().enumerate() {
        let param = format!("input[{i}]");
        let Some(o) = item.as_object() else {
            return Err(RespError::bad("expected an input item object", param));
        };
        let kind = o
            .get("type")
            .and_then(Value::as_str)
            .or(o.contains_key("role").then_some("message"));
        match kind {
            Some("message") => {
                let role = o.get("role").and_then(Value::as_str).unwrap_or("");
                if !matches!(role, "user" | "assistant" | "system" | "developer") {
                    return Err(RespError::bad(
                        format!("unknown message role {role:?}"),
                        format!("{param}.role"),
                    ));
                }
                let content = text_of_parts(
                    o.get("content").unwrap_or(&Value::Null),
                    &format!("{param}.content"),
                )?;
                if role == "assistant" {
                    open = Some(new_turn(&mut messages, &mut thinking, content));
                } else {
                    open = None;
                    thinking.clear();
                    messages.push(json!({"role": if role == "developer" { "system" } else { role }, "content": content}));
                }
            }
            Some("reasoning") => {
                let t = reasoning_text(item, &param)?;
                if !t.is_empty() {
                    if let Some(k) = open {
                        let m = &messages[k];
                        if m.get("tool_calls").is_some()
                            || m["content"].as_str().is_some_and(|c| !c.is_empty())
                        {
                            open = None;
                        }
                    }
                    thinking.push_str(&t);
                }
            }
            Some(k @ ("function_call" | "custom_tool_call")) => {
                let Some(name) = o
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|n| !n.is_empty())
                else {
                    return Err(RespError::bad(
                        "a function_call needs a name",
                        format!("{param}.name"),
                    ));
                };
                let name = match o
                    .get("namespace")
                    .and_then(Value::as_str)
                    .filter(|n| !n.is_empty())
                {
                    Some(ns) => format!("{ns}.{name}"),
                    None => name.to_owned(),
                };
                let args = if k == "function_call" {
                    arguments_of(o.get("arguments"), &format!("{param}.arguments"))?
                } else {
                    json!({"input": o.get("input").and_then(Value::as_str).unwrap_or("")})
                };
                let idx = match open {
                    Some(k) if thinking.is_empty() => k,
                    _ => new_turn(&mut messages, &mut thinking, String::new()),
                };
                open = Some(idx);
                let Some(calls) = messages
                    .get_mut(idx)
                    .and_then(Value::as_object_mut)
                    .map(|m| m.entry("tool_calls").or_insert_with(|| json!([])))
                    .and_then(Value::as_array_mut)
                else {
                    return Err(RespError::bad(
                        "the conversation cannot take a tool call here",
                        param.to_owned(),
                    ));
                };
                calls.push(json!({"function": {"name": name, "arguments": args}, "_call_id": o.get("call_id")}));
            }
            Some("function_call_output" | "custom_tool_call_output") => {
                messages.push(json!({"role": "tool", "content": tool_output(item, &param)?, "_call_id": o.get("call_id")}));
                open = None;
                thinking.clear();
            }
            Some("additional_tools") => {}
            Some("item_reference") => {
                return Err(RespError::bad(
                    "item references need stored responses, and this server keeps none: send the items themselves",
                    param,
                )
                .coded("unsupported_parameter"));
            }
            other => {
                return Err(RespError::bad(
                    format!("input items of type {other:?} are not supported"),
                    format!("{param}.type"),
                )
                .coded("unsupported_parameter"));
            }
        }
    }
    order_tool_results(&mut messages);
    // leading system messages merge; later ones become user messages in place
    let lead = messages
        .iter()
        .take_while(|m| m["role"] == "system")
        .count();
    if lead > 1 {
        let joined = messages[..lead]
            .iter()
            .filter_map(|m| m["content"].as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        messages.splice(..lead, [json!({"role": "system", "content": joined})]);
    }
    for m in messages.iter_mut().skip(1) {
        if m["role"] == "system" {
            m["role"] = json!("user");
        }
    }
    // an empty conversation is a malformed request, not a prompt to bill
    if !messages.iter().any(|m| m["role"] == "user") {
        return Err(RespError::bad(
            "input: there must be at least one user message",
            "input",
        ));
    }
    Ok(messages)
}

fn request_tools(req: &Map<String, Value>) -> Result<(Option<Vec<Value>>, Names), RespError> {
    let mut given: Vec<Value> = match req.get("tools") {
        None | Some(Value::Null) => vec![],
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err(RespError::bad("tools must be an array", "tools")),
    };
    for item in req
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if item.get("type").and_then(Value::as_str) == Some("additional_tools")
            && let Some(extra) = item.get("tools").and_then(Value::as_array)
        {
            given.extend(extra.iter().cloned());
        }
    }
    let mut tools = Vec::new();
    let mut names = Names::new();
    let mut add = |tool: &Value,
                   param: String,
                   ns: Option<&str>,
                   ns_desc: &str|
     -> Result<(), RespError> {
        let Some(name) = tool_name(tool.get("name")) else {
            return Err(RespError::bad(
                "a tool needs a name",
                format!("{param}.name"),
            ));
        };
        let kind = tool
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function");
        let flat = ns.map_or_else(|| name.to_owned(), |n| format!("{n}.{name}"));
        let mut description = tool
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if !ns_desc.is_empty() {
            description = if description.is_empty() {
                ns_desc.to_owned()
            } else {
                format!("{ns_desc}\n\n{description}")
            };
        }
        let params = if kind == "function" {
            tool.get("parameters")
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}))
        } else {
            if let Some(f) = tool.get("format").filter(|f| f["type"] == "grammar")
                && let Some(def) = f.get("definition").and_then(Value::as_str)
            {
                description.push_str(&format!(
                    "\n\nThe input must follow this {} grammar:\n{def}",
                    f.get("syntax").and_then(Value::as_str).unwrap_or("")
                ));
            }
            json!({"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}}, "required": ["input"]})
        };
        tools.push(json!({"name": flat, "description": description, "parameters": params}));
        names.insert(
            flat,
            (ns.map(str::to_owned), name.to_owned(), kind.to_owned()),
        );
        Ok(())
    };
    for (i, tool) in given.iter().enumerate() {
        let param = format!("tools[{i}]");
        match tool.get("type").and_then(Value::as_str) {
            Some("function" | "custom") => add(tool, param, None, "")?,
            Some("namespace") => {
                let ns = tool.get("name").and_then(Value::as_str);
                let desc = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                for (j, m) in tool
                    .get("tools")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .enumerate()
                {
                    if !matches!(
                        m.get("type").and_then(Value::as_str).unwrap_or("function"),
                        "function" | "custom"
                    ) {
                        return Err(RespError::bad(
                            "a namespace holds function tools",
                            format!("{param}.tools[{j}]"),
                        ));
                    }
                    add(m, format!("{param}.tools[{j}]"), ns, desc)?;
                }
            }
            Some(_) => {} // hosted tools: the model cannot run them
            None => {
                return Err(RespError::bad(
                    "a tool needs a type",
                    format!("{param}.type"),
                ));
            }
        }
    }
    if crate::toolcall::offers_none(req.get("tool_choice")) {
        return Ok((None, names));
    }
    Ok(((!tools.is_empty()).then_some(tools), names))
}

/// Parses a Responses request (spec S12c-R001..R009).
///
/// # Errors
/// [`RespError`] in the Responses envelope.
pub fn parse_request(body: &Value) -> Result<(ChatRequest, Parsed), RespError> {
    let obj = body
        .as_object()
        .ok_or_else(|| RespError::bad("send a JSON object", "body"))?;
    for k in [
        "previous_response_id",
        "conversation",
        "background",
        "prompt",
    ] {
        if obj
            .get(k)
            .is_some_and(|v| !v.is_null() && v != &json!(false) && v != &json!(""))
        {
            return Err(RespError::bad(
                format!("this server keeps no responses (stateless): {k} is not supported, send the whole conversation in input"),
                k,
            )
            .coded("unsupported_parameter"));
        }
    }
    let max_new = match obj.get("max_output_tokens").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match v.as_u64().filter(|n| *n >= 1 && !v.is_boolean()) {
            Some(n) => Some(n as usize),
            None => {
                return Err(RespError::bad(
                    "max_output_tokens must be a positive whole number",
                    "max_output_tokens",
                ));
            }
        },
    };
    let reasoning = match obj.get("reasoning").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::Object(o)) => Some(o),
        Some(_) => return Err(RespError::bad("reasoning must be an object", "reasoning")),
    };
    let mut kwargs = Map::new();
    if let Some(e) = reasoning.and_then(|r| r.get("effort")) {
        let field = "reasoning.effort";
        effort_kwargs(field, e, &mut kwargs).map_err(|e| RespError::bad(e.message, field))?;
    }
    let response_format = text_format(obj)?;
    let messages = input_messages(obj)?;
    let (tools, names) = request_tools(obj)?;
    let format = crate::structured::Format::parse(response_format.as_ref(), tools.is_some())
        .map_err(|e| {
            RespError::bad(
                e.message.replace("response_format", "text.format"),
                "text.format",
            )
        })?
        .map(std::sync::Arc::new);
    let encrypted = obj
        .get("include")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| v == "reasoning.encrypted_content"));
    let force = crate::toolcall::forced_opening(obj.get("tool_choice"), tools.as_deref());
    let (checkpoint, prefix) = crate::openai::cache_hints(body);
    let chat = ChatRequest {
        return_progress: false,
        format,
        force,
        messages,
        tools,
        kwargs,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        max_new,
        sampling: parse_sampling(body)?,
        stop: vec![],
        checkpoint,
        prefix,
    };
    Ok((
        chat,
        Parsed {
            names,
            encrypted,
            echo: body.clone(),
        },
    ))
}

/// `text.format` as the chat path's `response_format` (`None`: plain text; spec S12e-R012).
fn text_format(obj: &Map<String, Value>) -> Result<Option<Value>, RespError> {
    let Some(text) = obj.get("text").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(text) = text.as_object() else {
        return Err(RespError::bad("text must be an object", "text"));
    };
    let Some(fmt) = text.get("format").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(fmt) = fmt.as_object() else {
        return Err(RespError::bad(
            "text.format must be an object",
            "text.format",
        ));
    };
    match fmt.get("type").and_then(Value::as_str) {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "json_object"}))),
        Some("json_schema") => {
            let spec: Map<String, Value> = ["name", "schema", "strict", "description"]
                .iter()
                .filter_map(|k| fmt.get(*k).map(|v| ((*k).to_owned(), v.clone())))
                .collect();
            Ok(Some(json!({"type": "json_schema", "json_schema": spec})))
        }
        Some(_) => Err(RespError::bad(
            "text.format.type must be text, json_object or json_schema",
            "text.format.type",
        )),
    }
}

/// Codex's turn metadata: `client_metadata["x-codex-turn-metadata"]` parsed as an object (spec S12c-R013 a).
fn turn_body(body: &Value) -> Option<Value> {
    let raw = body
        .get("client_metadata")?
        .get("x-codex-turn-metadata")?
        .as_str()?;
    let turn: Value = serde_json::from_str(raw).ok()?;
    turn.is_object().then_some(turn)
}

/// Whether `body` is Codex's thread-title turn (spec S12c-R013 a).
#[must_use]
pub fn is_thread_title(body: &Value) -> bool {
    turn_body(body).is_some_and(|t| t["thread_source"] == "thread_title")
}

/// The title Codex asked for (spec S12c-R013 c): the user messages, cut to the schema's 36 characters.
#[must_use]
pub fn title_text(body: &Value) -> String {
    let mut parts: Vec<&str> = Vec::new();
    match body.get("input") {
        Some(Value::String(s)) => parts.push(s),
        Some(Value::Array(items)) => {
            for item in items {
                if item.get("role").and_then(Value::as_str) != Some("user") {
                    continue;
                }
                match item.get("content") {
                    Some(Value::String(s)) => parts.push(s),
                    Some(Value::Array(pieces)) => {
                        for piece in pieces {
                            if let Some(t) = piece.get("text").and_then(Value::as_str) {
                                parts.push(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    let text = parts.join("\n");
    let text = text
        .split_once("User prompt:")
        .map_or(text.as_str(), |(_, after)| after);
    let line = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("Untitled");
    let mut line = line.trim_matches(|c| matches!(c, ' ' | '"' | '\'' | '`'));
    while let Some(c) = line.chars().next_back() {
        if !".。!！?？,，;；:：".contains(c) {
            break;
        }
        line = line[..line.len() - c.len_utf8()].trim_end();
    }
    let title = line.chars().take(36).collect::<String>();
    let title = title.trim_end();
    if title.is_empty() {
        "Untitled".into()
    } else {
        title.into()
    }
}

/// A Codex conversation: its `(session_id, thread_id)` (spec S12c-R014).
type Conversation = (String, String);

/// The kept entry: the conversation and the tools its last non-compaction prompt was rendered with (`None`: none).
type KeptEntry = (Conversation, Option<Vec<Value>>);

/// Codex's turn metadata (spec S12c-R014 a): the `request_kind` and the conversation `(session_id, thread_id)`; each
/// is `None` when the metadata is absent, malformed or lacks it (the conversation needs both ids, non-empty).
fn codex_turn(body: &Value) -> (Option<String>, Option<Conversation>) {
    let Some(turn) = turn_body(body) else {
        return (None, None);
    };
    let part = |k: &str| {
        turn.get(k)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let conversation = match (part("session_id"), part("thread_id")) {
        (Some(session), Some(thread)) => Some((session, thread)),
        _ => None,
    };
    (part("request_kind"), conversation)
}

/// Whether `body` carries tools of its own (spec S12c-R014 b): a `tools` array with at least one entry.
fn carries_tools(body: &Value) -> bool {
    body.get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
}

/// The server's one kept-tools entry (spec S12c-R014): the tools the last non-compaction prompt of one Codex
/// conversation was rendered with, as template JSON, or none when that prompt had none.
#[derive(Debug, Default)]
pub struct KeptTools {
    entry: Option<KeptEntry>,
}

impl KeptTools {
    /// The tools `body`'s prompt is rendered with (spec S12c-R014 b): a fresh copy of the kept tools when `body` is a
    /// Codex `compaction` request of the kept conversation and carries no tools of its own; `None` means render the
    /// request as sent.
    #[must_use]
    pub fn prompt_tools(&self, body: &Value) -> Option<Vec<Value>> {
        let (kind, conversation) = codex_turn(body);
        if kind.as_deref() != Some("compaction") || carries_tools(body) {
            return None;
        }
        let (owner, kept) = self.entry.as_ref()?;
        if conversation.as_ref() != Some(owner) {
            return None;
        }
        kept.clone()
    }

    /// The prompt of `body` was rendered with `tools` and reached the engine (spec S12c-R014 d): a Codex request of
    /// some conversation that is not a compaction keeps those tools for that conversation's compaction. Anything else
    /// (no conversation, a compaction, a thread-title turn) changes nothing.
    pub fn prompt_made(&mut self, body: &Value, tools: Option<&[Value]>) {
        if is_thread_title(body) {
            return;
        }
        let (kind, conversation) = codex_turn(body);
        if kind.as_deref() == Some("compaction") {
            return;
        }
        if let Some(conversation) = conversation {
            self.entry = Some((conversation, tools.map(<[Value]>::to_vec)));
        }
    }
}

/// Builds Responses items and typed events from the generation's pieces.
pub struct Assembler {
    seq: u64,
    response: Value,
    open: Option<usize>,
    names: Names,
    encrypted: bool,
    /// a function call is open and its arguments are being sent as pieces (spec S12d-R013 b)
    streamed: bool,
    /// reasoning that arrived while a function call was open: emitted after the call, so its arguments are never
    /// split by a reasoning item
    deferred: String,
}

fn new_id(prefix: &str, n: u64) -> String {
    format!("{prefix}_{n:024x}")
}

impl Assembler {
    /// A new assembler; `id` is the `resp_...` id.
    #[must_use]
    pub fn new(id: String, created: u64, model: &str, p: &Parsed) -> Self {
        let e = &p.echo;
        let reasoning = e.get("reasoning").filter(|r| r.is_object());
        let response = json!({
            "id": id, "object": "response", "created_at": created, "status": "in_progress", "background": false,
            "error": null, "incomplete_details": null, "instructions": e.get("instructions"),
            "max_output_tokens": e.get("max_output_tokens"), "model": model, "output": [],
            "parallel_tool_calls": e.get("parallel_tool_calls").cloned().unwrap_or(json!(true)),
            "previous_response_id": null,
            "reasoning": {"effort": reasoning.and_then(|r| r.get("effort")), "summary": reasoning.and_then(|r| r.get("summary"))},
            "store": false, "temperature": e.get("temperature"),
            "text": e.get("text").filter(|t| t.is_object()).cloned().unwrap_or(json!({"format": {"type": "text"}})),
            "tool_choice": e.get("tool_choice").cloned().unwrap_or(json!("auto")),
            "tools": e.get("tools").cloned().unwrap_or(json!([])), "top_p": e.get("top_p"),
            "truncation": "disabled", "usage": null, "user": null,
            "metadata": e.get("metadata").cloned().unwrap_or(json!({}))});
        Self {
            seq: 0,
            response,
            open: None,
            names: p.names.clone(),
            encrypted: p.encrypted,
            streamed: false,
            deferred: String::new(),
        }
    }

    /// The request's name for a call of `name`: namespace, short name and kind (`function` or `custom`).
    fn resolve(&self, name: String) -> (Option<String>, String, String) {
        self.names
            .get(&name)
            .cloned()
            .unwrap_or((None, name, "function".into()))
    }

    /// The in-progress `custom_tool_call` or `function_call` item of a call (spec S12c-R005, R007).
    fn call_item(&self, ns: Option<String>, short: String, kind: &str, call_id: String) -> Value {
        let mut item = if kind == "custom" {
            json!({"id": new_id("ctc", self.seq), "type": "custom_tool_call", "status": "in_progress", "call_id": call_id, "name": short, "input": ""})
        } else {
            json!({"id": new_id("fc", self.seq), "type": "function_call", "status": "in_progress", "call_id": call_id, "name": short, "arguments": ""})
        };
        if let Some(ns) = ns {
            item["namespace"] = json!(ns);
        }
        item
    }

    fn event(&mut self, kind: &str, data: Value) -> Value {
        let mut e = json!({"type": kind, "sequence_number": self.seq});
        self.seq += 1;
        if let (Some(eo), Some(d)) = (e.as_object_mut(), data.as_object()) {
            eo.extend(d.clone());
        }
        e
    }

    /// `response.created` and `response.in_progress`.
    pub fn start(&mut self) -> Vec<Value> {
        let r = self.response.clone();
        vec![
            self.event("response.created", json!({"response": r})),
            self.event("response.in_progress", json!({"response": r})),
        ]
    }

    /// The events of a thread-title answer (spec S12c-R013 d): one assistant message carrying `text`.
    pub fn thread_title(&mut self, text: &str) -> Vec<Value> {
        let mut out = self.start();
        self.open_item(
            json!({"id": new_id("msg", self.seq), "type": "message", "status": "in_progress", "role": "assistant", "content": []}),
            &mut out,
        );
        self.append("message", "", text, json!({"logprobs": []}), &mut out);
        self.close("completed", &mut out);
        self.response["usage"] = json!({
            "input_tokens": 0, "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0});
        self.response["status"] = json!("completed");
        let r = self.response.clone();
        out.push(self.event("response.completed", json!({"response": r})));
        out
    }

    #[allow(
        clippy::expect_used,
        reason = "callers only reach item() after open_item() set `open`; the signature returns a reference, not a Result (ADR 0040)"
    )]
    fn item(&mut self) -> &mut Value {
        let i = self.open.expect("an open item");
        &mut self.response["output"][i]
    }

    fn index(&self) -> usize {
        self.response["output"]
            .as_array()
            .map_or(0, Vec::len)
            .saturating_sub(1)
    }

    fn open_item(&mut self, item: Value, out: &mut Vec<Value>) {
        let is_message = item["type"] == "message";
        if let Some(output) = self.response["output"].as_array_mut() {
            output.push(item.clone());
        }
        self.open = Some(self.index());
        let at = self.index();
        out.push(self.event(
            "response.output_item.added",
            json!({"output_index": at, "item": item}),
        ));
        if is_message {
            let part =
                json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []});
            self.item()["content"] = json!([part.clone()]);
            let id = self.item()["id"].clone();
            out.push(self.event(
                "response.content_part.added",
                json!({"item_id": id, "output_index": at, "content_index": 0, "part": part}),
            ));
        }
    }

    fn close(&mut self, status: &str, out: &mut Vec<Value>) {
        let Some(at) = self.open.take() else { return };
        self.response["output"][at]["status"] = json!(status);
        let item = self.response["output"][at].clone();
        let id = item["id"].clone();
        match item["type"].as_str() {
            Some("message") => {
                let part = item["content"][0].clone();
                out.push(self.event("response.output_text.done", json!({"item_id": id, "output_index": at, "content_index": 0, "text": part["text"], "logprobs": []})));
                out.push(self.event("response.content_part.done", json!({"item_id": id, "output_index": at, "content_index": 0, "part": part})));
            }
            Some("reasoning") => {
                let text = item["content"][0]["text"].clone();
                out.push(self.event("response.reasoning_text.done", json!({"item_id": id, "output_index": at, "content_index": 0, "text": text})));
                if self.encrypted {
                    let blob = base64::engine::general_purpose::STANDARD.encode(json!({"text": text}).to_string());
                    self.response["output"][at]["encrypted_content"] = json!(format!("{ENCRYPTED_PREFIX}{blob}"));
                }
            }
            Some("function_call") => out.push(self.event("response.function_call_arguments.done", json!({"item_id": id, "output_index": at, "name": item["name"], "arguments": item["arguments"]}))),
            Some("custom_tool_call") => out.push(self.event("response.custom_tool_call_input.done", json!({"item_id": id, "output_index": at, "input": item["input"]}))),
            _ => {}
        }
        let item = self.response["output"][at].clone();
        out.push(self.event(
            "response.output_item.done",
            json!({"output_index": at, "item": item}),
        ));
    }

    fn append(&mut self, kind: &str, key: &str, delta: &str, extra: Value, out: &mut Vec<Value>) {
        let at = self.index();
        let id = self.item()["id"].clone();
        let slot = if kind == "message" || kind == "reasoning" {
            &mut self.item()["content"][0]["text"]
        } else {
            &mut self.item()[key]
        };
        let mut s = slot.as_str().unwrap_or("").to_owned();
        s.push_str(delta);
        *slot = json!(s);
        let name = match kind {
            "message" => "response.output_text.delta",
            "reasoning" => "response.reasoning_text.delta",
            "function_call" => "response.function_call_arguments.delta",
            _ => "response.custom_tool_call_input.delta",
        };
        let mut data = json!({"item_id": id, "output_index": at, "delta": delta});
        if kind == "message" || kind == "reasoning" {
            data["content_index"] = json!(0);
        }
        if let (Some(d), Some(x)) = (data.as_object_mut(), extra.as_object()) {
            d.extend(x.clone());
        }
        out.push(self.event(name, data));
    }

    /// Emits reasoning held back while a function call was open as its own complete reasoning item.
    fn flush_deferred(&mut self, out: &mut Vec<Value>) {
        if self.deferred.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.deferred);
        self.close("completed", out);
        let id = new_id("rs", self.seq);
        self.open_item(json!({"id": id, "type": "reasoning", "status": "in_progress", "summary": [], "content": [{"type": "reasoning_text", "text": ""}]}), out);
        self.append("reasoning", "", &text, json!({}), out);
        self.close("completed", out);
    }

    /// Encodes one piece; `call_id` supplies `call_...` ids.
    pub(crate) fn push(&mut self, o: Out, call_id: &mut dyn FnMut() -> String) -> Vec<Value> {
        let mut out = Vec::new();
        match o {
            Out::Piece(Kind::Reasoning, t) => {
                if self.open.is_some()
                    && matches!(
                        self.item()["type"].as_str(),
                        Some("function_call") | Some("custom_tool_call")
                    )
                {
                    // a model that re-opens  thinking inside an argument: keep the call's input contiguous
                    self.deferred.push_str(&t);
                    return out;
                }
                if self.open.is_none_or(|_| self.item()["type"] != "reasoning") {
                    self.close("completed", &mut out);
                    let id = new_id("rs", self.seq);
                    self.open_item(json!({"id": id, "type": "reasoning", "status": "in_progress", "summary": [], "content": [{"type": "reasoning_text", "text": ""}]}), &mut out);
                }
                self.append("reasoning", "", &t, json!({}), &mut out);
            }
            Out::Piece(Kind::Content, t) => {
                if self.open.is_none_or(|_| self.item()["type"] != "message") {
                    self.close("completed", &mut out);
                    let id = new_id("msg", self.seq);
                    self.open_item(json!({"id": id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}), &mut out);
                }
                self.append("message", "", &t, json!({"logprobs": []}), &mut out);
            }
            // spec S12d-R013 b: a function call opens as it is written
            Out::CallStart { name } => {
                let (ns, short, kind) = self.resolve(name);
                // a custom tool's input is raw text and is sent whole at its end (R013 c)
                if kind != "custom" {
                    self.close("completed", &mut out);
                    let item = self.call_item(ns, short, &kind, call_id());
                    self.open_item(item, &mut out);
                    self.streamed = true;
                }
            }
            Out::Args(text) => {
                if self.streamed {
                    self.append("function_call", "arguments", &text, json!({}), &mut out);
                }
            }
            // the item carries the pieces already sent; its done events follow (spec S12d-R013 b)
            Out::Call { .. } if std::mem::take(&mut self.streamed) => {
                self.close("completed", &mut out);
                self.flush_deferred(&mut out);
            }
            Out::Call {
                name, arguments, ..
            } => {
                self.close("completed", &mut out);
                let (ns, short, kind) = self.resolve(name);
                let item = self.call_item(ns, short, &kind, call_id());
                self.open_item(item, &mut out);
                if kind == "custom" {
                    let input = arguments
                        .get("input")
                        .and_then(Value::as_str)
                        .map_or_else(|| arguments.to_string(), str::to_owned);
                    self.append("custom_tool_call", "input", &input, json!({}), &mut out);
                } else {
                    let args = strata_template::py_json::dumps(&arguments, None, false);
                    self.append("function_call", "arguments", &args, json!({}), &mut out);
                }
                self.close("completed", &mut out);
                self.flush_deferred(&mut out);
            }
            Out::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                reasoning_tokens,
                ..
            } => {
                let length = finish == "length";
                self.flush_deferred(&mut out);
                self.close(if length { "incomplete" } else { "completed" }, &mut out);
                self.response["usage"] = json!({
                    "input_tokens": prompt_tokens, "input_tokens_details": {"cached_tokens": cached_tokens},
                    "output_tokens": completion_tokens,
                    "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                    "total_tokens": prompt_tokens + completion_tokens});
                let kind = if length {
                    self.response["status"] = json!("incomplete");
                    self.response["incomplete_details"] = json!({"reason": "max_output_tokens"});
                    "response.incomplete"
                } else {
                    self.response["status"] = json!("completed");
                    "response.completed"
                };
                let r = self.response.clone();
                out.push(self.event(kind, json!({"response": r})));
            }
            Out::Failed(m) => out.extend(self.fail("server_error", &m)),
        }
        out
    }

    /// Ends the response as failed with `code`: the reasoning held back while a call was written, if any, then `response.failed`.
    pub fn fail(&mut self, code: &str, message: &str) -> Vec<Value> {
        let mut out = Vec::new();
        // first the open item, and without its done events: a call that was cut off must not look complete
        if let Some(at) = self.open.take() {
            self.response["output"][at]["status"] = json!("incomplete");
        }
        self.flush_deferred(&mut out);
        self.response["status"] = json!("failed");
        self.response["error"] = json!({"code": code, "message": message});
        let r = self.response.clone();
        out.push(self.event("response.failed", json!({"response": r})));
        out
    }
}

#[cfg(test)]
mod argument_tests {
    use super::*;

    // covers S12c-R005
    #[test]
    fn stored_arguments_become_the_same_prompt_as_on_the_other_apis() {
        for raw in [
            "",
            "{\"a\":1}",
            "[1, 2]",
            "3",
            "null",
            "\"x\"",
            "{cut",
            "not json",
        ] {
            let v = json!(raw);
            assert_eq!(
                arguments_of(Some(&v), "p").ok(),
                Some(crate::openai::tool_arguments(Some(&v))),
                "{raw:?}"
            );
        }
        let list = arguments_of(Some(&json!("[1, 2]")), "p").ok();
        assert_eq!(list, Some(json!({"arguments": "[1, 2]"})));
        assert_eq!(arguments_of(None, "p").ok(), Some(json!({})));
        // the field is a JSON string here: another type is a request error, not a conversion
        assert!(arguments_of(Some(&json!([1])), "p").is_err());
        assert!(arguments_of(Some(&json!(3)), "p").is_err());
    }
}

#[cfg(test)]
mod failure_tests {
    use super::*;

    // covers S12d-R013
    #[test]
    fn a_failure_inside_a_call_keeps_the_thinking_and_leaves_the_call_incomplete() {
        let tools = json!([{"type": "function", "name": "f", "parameters": {"type": "object"}}]);
        let body = json!({"input": "hi", "tools": tools});
        let parsed = parse_request(&body).expect("a request").1;
        let mut asm = Assembler::new("resp_1".into(), 0, "m", &parsed);
        let mut events = Vec::new();
        for o in [
            Out::CallStart { name: "f".into() },
            Out::Args("{\"a\": ".into()),
            Out::Piece(Kind::Reasoning, "wait".into()),
            Out::Failed("the device is gone".into()),
        ] {
            events.extend(asm.push(o, &mut || "call_1".into()));
        }
        let last = events.last().expect("events");
        assert_eq!(last["type"], "response.failed");
        let output = last["response"]["output"].as_array().expect("output");
        let states: Vec<_> = output.iter().map(|o| (&o["type"], &o["status"])).collect();
        // a client must not run a call whose arguments were cut off
        let (call, thought) = (json!("function_call"), json!("reasoning"));
        let (cut, whole) = (json!("incomplete"), json!("completed"));
        assert_eq!(states, [(&call, &cut), (&thought, &whole)]);
        assert_eq!(output[1]["content"][0]["text"], "wait");
        let call_done = events
            .iter()
            .any(|e| e["type"] == "response.function_call_arguments.done");
        assert!(!call_done, "{events:?}");
    }
}

#[cfg(test)]
mod effort_tests {
    use super::*;

    // covers S12a-R010
    #[test]
    fn a_bad_effort_is_named_for_what_it_is() {
        let refused = |effort: Value| {
            let body = json!({"input": "hi", "reasoning": {"effort": effort}});
            let e = parse_request(&body).err().expect("refused");
            assert_eq!(e.param.as_deref(), Some("reasoning.effort"));
            e.message
        };
        assert_eq!(
            refused(json!("very high!")),
            "reasoning.effort: expected a short word such as low, medium, high or xhigh, not \"very high!\""
        );
        assert_eq!(refused(json!(3)), "reasoning.effort: expected a string");
    }
}
