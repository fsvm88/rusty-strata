//! OpenAI Chat Completions request handling (spec S12a): validation and normalisation to template messages.

use serde_json::{Map, Value, json};
use strata_engine::sampler::SamplerParams;

use crate::error::ApiError;
use crate::sampling_limits::{Limit, MIN_P, TEMPERATURE, TOP_K, TOP_P};
use crate::stop::stop_strings;

/// A validated chat request.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    /// Template messages.
    pub messages: Vec<Value>,
    /// Template tools (function objects).
    pub tools: Option<Vec<Value>>,
    /// Extra template variables (`enable_thinking`, `reasoning_effort`, ...).
    pub kwargs: Map<String, Value>,
    /// SSE streaming requested.
    pub stream: bool,
    /// Requested completion budget (`None` = the rest of the context).
    pub max_new: Option<usize>,
    /// Sampling.
    pub sampling: SamplerParams,
    /// Stop strings.
    pub stop: Vec<String>,
    /// Text that opens the call a forced `tool_choice` demands (spec S12d-R007).
    pub force: Option<String>,
    /// Send `prompt_progress` chunks while the prompt is read (streaming only, spec S12-R015).
    pub return_progress: bool,
    /// JSON answer format to enforce by validation (spec S12e).
    pub format: Option<std::sync::Arc<crate::structured::Format>>,
    /// Whether the request takes prompt-cache checkpoints (spec S10-R011); `strata_checkpoint: false` turns it off.
    pub checkpoint: bool,
    /// The raw `strata_prefix` field (spec S10-R011), resolved against the rendered prompt in `prepare_request`.
    pub prefix: Option<Value>,
}

/// The prompt-cache request hints every dialect shares (spec S10-R011): only the JSON boolean `false` is the
/// `strata_checkpoint` opt-out (upstream reads it the same way: `is False`), and a null or absent `strata_prefix` is no
/// hint. A present `strata_prefix` of any other shape is resolved, and a malformed one answered as a 400, later.
pub(crate) fn cache_hints(req: &Value) -> (bool, Option<Value>) {
    (
        req.get("strata_checkpoint") != Some(&Value::Bool(false)),
        req.get("strata_prefix").filter(|v| !v.is_null()).cloned(),
    )
}

/// Takes a client's reasoning effort into the template kwargs as it was passed (spec S12a-R010): the API does not decide what
/// `high` or `medium` mean. What a value means for the loaded model is resolved on the model's side
/// (`ChatTemplate::resolve_effort`, in `prepare_request`), from the efforts its template declares.
///
/// A string is trimmed and lower-cased and must be a short word (`[a-z0-9_-]`, 1 to 32 characters: some templates print it into
/// the system prompt); `false` becomes `enable_thinking=false`; null and the empty string are no request; anything else is a 400
/// that names `field`, which each API calls differently.
pub(crate) fn effort_kwargs(
    field: &str,
    v: &Value,
    kwargs: &mut Map<String, Value>,
) -> Result<(), ApiError> {
    match v {
        Value::Null => Ok(()),
        Value::Bool(false) => {
            kwargs.insert("enable_thinking".into(), json!(false));
            Ok(())
        }
        Value::String(s) if s.trim().is_empty() => Ok(()),
        Value::String(s) => {
            let word = s.trim().to_lowercase();
            if word.len() > 32
                || !word
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
            {
                return Err(ApiError::invalid(format!(
                    "{field}: expected a short word such as low, medium, high or xhigh, not {s:?}"
                )));
            }
            kwargs.insert("reasoning_effort".into(), json!(word));
            Ok(())
        }
        _ => Err(ApiError::invalid(format!("{field}: expected a string"))),
    }
}

/// One tool call's `arguments`, normalised the way upstream's `tool_arguments` does (S12d, #510): an object is used as
/// it is; a string is parsed and used when it holds an object; anything else (malformed or cut-off JSON, a list, a
/// number) becomes `{"arguments": <text>}` instead of refusing the conversation.
pub(crate) fn tool_arguments(v: Option<&Value>) -> Value {
    match v {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(object @ Value::Object(_)) => object,
            _ => json!({"arguments": s.clone()}),
        },
        Some(object @ Value::Object(_)) => object.clone(),
        Some(other) => json!({"arguments": strata_template::py_json::dumps(other, None, false)}),
    }
}

/// The `usage` object of a chat completion: `cached` of the `prompt` tokens were not computed again.
pub(crate) fn usage(prompt: usize, completion: usize, cached: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
           "prompt_tokens_details": {"cached_tokens": cached}})
}

/// The name of a declared tool; `None` when it has none, or an empty one that no call could name (S12a-R008, S12b-R008).
pub(crate) fn tool_name(name: Option<&Value>) -> Option<&str> {
    name.and_then(Value::as_str).filter(|n| !n.is_empty())
}

pub(crate) fn number(req: &Value, key: &str) -> Result<Option<f64>, ApiError> {
    match req.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| ApiError::invalid(format!("{key}: expected a number"))),
    }
}

/// Python truthiness of a JSON value (`strata_mcp` is read the way upstream reads it, spec S12g-R021).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// The `content` of one Chat message: a string, null, or an array of content parts. Null and absent become the empty
/// string, as upstream's `_text_of(None)` does. The server is text-only, so only `text` parts are accepted (an array
/// passed to the template would otherwise reach the model as a Python `repr`, and an `image_url` part would be
/// tokenised as megabytes of base64).
fn chat_content(m: &Map<String, Value>) -> Result<Value, ApiError> {
    match m.get("content") {
        None | Some(Value::Null) => Ok(Value::String(String::new())),
        Some(Value::String(s)) => Ok(Value::String(s.clone())),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => {
                        text.push_str(p.get("text").and_then(Value::as_str).ok_or_else(|| {
                            ApiError::invalid(
                                "content parts of type \"text\" need a \"text\" string",
                            )
                        })?)
                    }
                    other => {
                        return Err(ApiError::invalid(format!(
                            "content parts of type {other:?} are not supported by this server"
                        )));
                    }
                }
            }
            Ok(Value::String(text))
        }
        Some(_) => Err(ApiError::invalid(
            "content must be a string or a list of content parts",
        )),
    }
}

/// Parses and validates a chat completions body.
///
/// # Errors
/// [`ApiError`] (400) naming the offending field.
pub fn parse_chat_request(req: &Value) -> Result<ChatRequest, ApiError> {
    let obj = req
        .as_object()
        .ok_or_else(|| ApiError::invalid("send a JSON object"))?;
    // Borrow the array instead of cloning it: the normalised messages below are the only copy of the text the
    // request keeps (a body-sized clone here doubled the per-request memory before the FIFO).
    let parsed;
    let raw: &[Value] = match obj.get("messages") {
        Some(Value::Array(a)) => a.as_slice(),
        // some clients send the messages as a JSON string
        Some(Value::String(s)) => {
            parsed = match serde_json::from_str::<Value>(s) {
                Ok(v) => v,
                Err(_) => return Err(ApiError::invalid("messages: expected a list")),
            };
            match parsed.as_array() {
                Some(a) => a.as_slice(),
                None => return Err(ApiError::invalid("messages: expected a list")),
            }
        }
        _ => return Err(ApiError::invalid("messages: expected a list")),
    };
    let mut messages = Vec::with_capacity(raw.len());
    for (i, m) in raw.iter().enumerate() {
        let m = m
            .as_object()
            .ok_or_else(|| ApiError::invalid("messages: each message must be an object"))?;
        let mut role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if role == "developer" {
            role = "system".into();
        }
        // the chat template takes a system message only at the start (upstream `_late_system_to_user`): every later
        // one, including a second consecutive system message, becomes user text instead of being ignored or refused
        if role == "system" && i > 0 {
            role = "user".into();
        }
        let mut out = Map::new();
        out.insert("role".into(), json!(role));
        out.insert("content".into(), chat_content(m)?);
        if let Some(r) = m
            .get("reasoning_content")
            .filter(|v| v.as_str().is_some_and(|s| !s.is_empty()))
        {
            out.insert("reasoning_content".into(), r.clone());
        }
        if let Some(calls) = m.get("tool_calls").filter(|v| !v.is_null()) {
            let calls = calls
                .as_array()
                .ok_or_else(|| ApiError::invalid("tool_calls must be a list"))?;
            let mut norm = Vec::new();
            for c in calls {
                let f = c.get("function").unwrap_or(c);
                let f = f.as_object().ok_or_else(|| {
                    ApiError::invalid(
                        "tool_calls must be a list of objects (each with a \"function\" object)",
                    )
                })?;
                norm.push(json!({"function": {"name": f.get("name"), "arguments": tool_arguments(f.get("arguments"))}}));
            }
            out.insert("tool_calls".into(), Value::Array(norm));
        }
        messages.push(Value::Object(out));
    }
    // an empty conversation (or one with no user turn) is a malformed request, not a prompt to bill: the check used
    // to be vacuous for `[]` and to accept tool-only histories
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
                let t = t
                    .as_object()
                    .ok_or_else(|| ApiError::invalid("tools: each tool must be an object"))?;
                let f = if t.get("type").and_then(Value::as_str) == Some("function") {
                    match t.get("function") {
                        Some(Value::Object(o)) => o,
                        Some(_) => {
                            return Err(ApiError::invalid(
                                "tools: a function tool needs a \"function\" object",
                            ));
                        }
                        None => t,
                    }
                } else {
                    t
                };
                if tool_name(f.get("name")).is_none() {
                    return Err(ApiError::invalid("tools: each tool needs a name"));
                }
                if f.get("parameters")
                    .is_some_and(|p| !p.is_null() && !p.is_object())
                {
                    return Err(ApiError::invalid(
                        "tools: parameters must be a JSON schema object",
                    ));
                }
                out.push(Value::Object(f.clone()));
            }
            Some(out)
        }
        Some(_) => return Err(ApiError::invalid("tools: expected a list")),
    };
    let tools = tools.filter(|_| !crate::toolcall::offers_none(obj.get("tool_choice")));

    let mut kwargs = Map::new();
    if let Some(v) = obj.get("reasoning_effort").filter(|v| !v.is_null()) {
        effort_kwargs("reasoning_effort", v, &mut kwargs)?;
    } else if let Some(v) = obj.get("reasoning").and_then(|r| r.get("effort")) {
        effort_kwargs("reasoning.effort", v, &mut kwargs)?;
    }
    if let Some(Value::Object(k)) = obj.get("chat_template_kwargs") {
        for (key, v) in k {
            if key == "enable_thinking" && v.as_bool() == Some(false) {
                kwargs.clear();
                kwargs.insert("enable_thinking".into(), json!(false));
            } else if key == "reasoning_effort" && !kwargs.contains_key("enable_thinking") {
                effort_kwargs("chat_template_kwargs.reasoning_effort", v, &mut kwargs)?;
            }
        }
    }

    let max_new = match obj
        .get("max_completion_tokens")
        .filter(|v| !v.is_null())
        .or(obj.get("max_tokens"))
    {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| ApiError::invalid("max_tokens: expected an integer"))?;
            (n > 0).then_some(n as usize) // 0 and -1 mean "the rest of the context"
        }
    };

    let sampling = parse_sampling(req)?;
    let stop = stop_strings(req).map_err(ApiError::invalid)?;
    let force = crate::toolcall::forced_opening(obj.get("tool_choice"), tools.as_deref());
    let format = crate::structured::Format::parse(obj.get("response_format"), tools.is_some())?
        .map(std::sync::Arc::new);
    if format.is_some() && (tools.is_some() || truthy(obj.get("strata_mcp"))) {
        return Err(ApiError::invalid(
            "structured response_format with tools/MCP is not supported",
        ));
    }
    let (checkpoint, prefix) = cache_hints(req);
    Ok(ChatRequest {
        return_progress: obj.get("return_progress").and_then(Value::as_bool) == Some(true),
        format,
        force,
        messages,
        tools,
        kwargs,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        max_new,
        sampling,
        stop,
        checkpoint,
        prefix,
    })
}

/// Sampling parameters shared by the OpenAI and Anthropic request shapes (spec S12a-R006). Absent temperature = greedy.
pub(crate) fn parse_sampling(req: &Value) -> Result<SamplerParams, ApiError> {
    let mut sampling = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let limited = |key: &str, limit: &Limit| match number(req, key)? {
        Some(v) if !(limit.fits)(v) => Err(ApiError::invalid(format!("{key}: {}", limit.allowed))),
        v => Ok(v),
    };
    if let Some(t) = limited("temperature", &TEMPERATURE)? {
        sampling.temperature = t as f32;
    }
    if let Some(p) = limited("top_p", &TOP_P)? {
        sampling.top_p = p as f32;
    }
    if let Some(k) = limited("top_k", &TOP_K)? {
        sampling.top_k = k as i32;
    }
    if let Some(p) = limited("min_p", &MIN_P)? {
        sampling.min_p = p as f32;
    }
    if let Some(r) = number(req, "repetition_penalty")? {
        sampling.penalty_repeat = r as f32;
    }
    if let Some(r) = number(req, "frequency_penalty")? {
        sampling.penalty_freq = r as f32;
    }
    if let Some(r) = number(req, "presence_penalty")? {
        sampling.penalty_present = r as f32;
    }
    let penalised = sampling.penalty_repeat != 1.0
        || sampling.penalty_freq != 0.0
        || sampling.penalty_present != 0.0;
    sampling.penalty_last_n = match number(req, "penalty_last_n")? {
        Some(n) if n > 0.0 => n as i32,
        _ if penalised => 64,
        _ => 0,
    };
    sampling.seed = match number(req, "seed")? {
        Some(s) if s >= 1.0 && s.fract() == 0.0 => s as u64,
        Some(_) => return Err(ApiError::invalid("seed: expected a positive integer")),
        None => std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64 | 1),
    };
    sampling
        .validate()
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    Ok(sampling)
}

#[cfg(test)]
mod tests {
    use super::tool_arguments;
    use serde_json::json;

    #[test]
    fn tool_arguments_match_the_upstream_normalisation() {
        assert_eq!(tool_arguments(None), json!({}));
        assert_eq!(tool_arguments(Some(&json!(null))), json!({}));
        assert_eq!(tool_arguments(Some(&json!(""))), json!({}));
        assert_eq!(tool_arguments(Some(&json!("  "))), json!({}));
        assert_eq!(
            tool_arguments(Some(&json!(r#"{"city":"Paris"}"#))),
            json!({"city": "Paris"})
        );
        assert_eq!(
            tool_arguments(Some(&json!({"city": "Paris"}))),
            json!({"city": "Paris"})
        );
        // malformed or non-object text is wrapped, never left as a bare string (upstream #510)
        assert_eq!(
            tool_arguments(Some(&json!("not json"))),
            json!({"arguments": "not json"})
        );
        assert_eq!(
            tool_arguments(Some(&json!("[1,2]"))),
            json!({"arguments": "[1,2]"})
        );
        assert_eq!(tool_arguments(Some(&json!(42))), json!({"arguments": "42"}));
        assert_eq!(
            tool_arguments(Some(&json!([1, 2]))),
            json!({"arguments": "[1, 2]"}),
            "a non-string non-object uses Python json.dumps separators"
        );
    }

    #[test]
    fn null_or_absent_message_content_is_the_empty_string() {
        let req = json!({"messages": [
            {"role": "user", "content": null},
            {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}
        ]});
        let r = super::parse_chat_request(&req).unwrap();
        assert_eq!(r.messages[0]["content"], json!(""));
        assert_eq!(r.messages[1]["content"], json!(""));
    }
}
