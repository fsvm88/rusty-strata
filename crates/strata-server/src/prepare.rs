use std::sync::Arc;

use serde_json::{Value, json};
use strata_tok::Tokenizer;

use crate::engine::Engine;
use crate::error::ApiError;
use crate::openai::{ChatRequest, parse_chat_request};

use crate::config::ServerConfig;
use crate::prompt;

pub(crate) struct Prepared {
    pub(crate) ids: Vec<u32>,
    pub(crate) thinking: bool,
    pub(crate) force: Option<String>,
    pub(crate) max_new: usize,
    pub(crate) req: ChatRequest,
    /// Resolved `strata_prefix` (spec S10-R011): the prompt length to pin, or `None`.
    pub(crate) pin: Option<usize>,
    /// Filled in by the engine while it reads the prompt.
    pub(crate) prefill: Arc<crate::engine::Prefill>,
}

/// Largest text in one request's messages, tools and template variables. The template render itself refuses 8 MiB of
/// output, so this bounds the input before the marked/rendered copies are made.
const MAX_PROMPT_TEXT: usize = 8 << 20;

/// Bytes of text in a JSON value: strings and object keys (the template can print both).
fn prompt_text_bytes(v: &Value) -> usize {
    match v {
        Value::String(s) => s.len(),
        Value::Array(a) => a
            .iter()
            .fold(0usize, |n, x| n.saturating_add(prompt_text_bytes(x))),
        Value::Object(m) => m.iter().fold(0usize, |n, (k, x)| {
            n.saturating_add(k.len())
                .saturating_add(prompt_text_bytes(x))
        }),
        _ => 0,
    }
}

pub(crate) fn prepare(
    engine: &dyn Engine,
    config: &ServerConfig,
    mut body: Value,
) -> Result<Prepared, ApiError> {
    // the body is parsed from the owned value (the monitor captured its own capped copy), so no full clone is needed
    config.sampling.fill(&mut body);
    prepare_request(
        engine,
        config.fit_max_tokens,
        parse_chat_request(&body)?,
        true,
    )
}

/// Sets the template variables `bos_token` and `eos_token` to the texts of the BOS and EOS tokens, or to empty strings
/// when the metadata has none (S02-R044; llama.cpp `common/chat.cpp` L811-830, L918).
pub fn template_special_vars(tok: &Tokenizer, ctx: &mut Value) {
    let text = |id: Option<u32>| id.and_then(|i| tok.token_text(i)).unwrap_or("").to_owned();
    ctx["bos_token"] = json!(text(tok.bos_id()));
    ctx["eos_token"] = json!(text(tok.eos_id()));
}

/// Tokenizes a rendered prompt (S02-R044). With `add_bos` the prompt gets exactly one BOS id: the template's leading BOS
/// text, when it has one, is removed first (llama.cpp `common/chat.cpp` L959-960), and the id is prepended as
/// `add_special = true` does. Without `add_bos` this is `encode_with_plain(text, true, plain)`.
///
/// # Errors
/// The tokenizer's error (see [`Tokenizer::encode_with_plain`]).
pub fn encode_prompt(
    tok: &Tokenizer,
    text: &str,
    plain: &[(usize, usize)],
) -> Result<Vec<u32>, strata_tok::TokError> {
    let Some(bos) = tok.add_bos_id() else {
        return tok.encode_with_plain(text, true, plain);
    };
    let bos_text = tok.token_text(bos).unwrap_or("");
    let (body, plain) = match text.strip_prefix(bos_text) {
        Some(rest) if !bos_text.is_empty() => {
            let cut = bos_text.len();
            let shifted = plain
                .iter()
                .filter(|&&(_, e)| e > cut)
                .map(|&(a, e)| (a.saturating_sub(cut), e - cut))
                .collect::<Vec<_>>();
            (rest, shifted)
        }
        _ => (text, plain.to_vec()),
    };
    let mut ids = vec![bos];
    ids.extend(tok.encode_with_plain(body, true, &plain)?);
    Ok(ids)
}

/// Renders the template, protects typed special tokens, tokenizes and checks the budget (spec S12 pipeline steps 4-5).
pub(crate) fn prepare_request(
    engine: &dyn Engine,
    fit_max_tokens: bool,
    mut req: ChatRequest,
    enforce_context: bool,
) -> Result<Prepared, ApiError> {
    if let Some(f) = &req.format {
        f.inject(&mut req.messages);
    }
    // Bound the text before the marked/rendered copies below: the template render already refuses 8 MiB of output, so
    // a larger input could only fail later, after holding several copies of it.
    let text = req
        .messages
        .iter()
        .chain(req.tools.iter().flatten())
        .chain(req.kwargs.values())
        .fold(0usize, |n, v| n.saturating_add(prompt_text_bytes(v)));
    if text > MAX_PROMPT_TEXT {
        return Err(ApiError::invalid(format!(
            "the prompt text is {} MiB, over the {} MiB limit",
            text >> 20,
            MAX_PROMPT_TEXT >> 20
        )));
    }
    let tok = engine.tokenizer();
    let literals = tok.special_literals();
    // The marked copy feeds the template; the request keeps its own text (without the private-use markers). The MCP
    // loop appends to `req.messages` and renders again, and an echo/log of the request must not carry U+E000. The
    // originals are moved back into the request at the end, not cloned again.
    let original_messages = std::mem::take(&mut req.messages);
    let mut messages = Value::Array(original_messages.clone());
    prompt::mark_value(&mut messages, &literals);
    let original_tools = req.tools.take();
    let mut tools = original_tools.clone().map(Value::Array);
    if let Some(t) = tools.as_mut() {
        prompt::mark_value(t, &literals);
    }
    let mut ctx = json!({"messages": messages, "tools": tools.unwrap_or(Value::Null), "add_generation_prompt": true});
    template_special_vars(tok, &mut ctx);
    for (k, v) in &req.kwargs {
        ctx[k] = v.clone();
    }
    // what the client's effort means for this model is the template's call (S12a-R010)
    engine.chat_template().resolve_effort(&mut ctx);
    if req.force.is_some() {
        // the server writes the call's opening itself: no thinking first (spec S12d-R008)
        ctx["enable_thinking"] = json!(false);
        ctx.as_object_mut().map(|o| o.remove("reasoning_effort"));
    }
    let rendered = engine.chat_template().render(&ctx).map_err(|e| match e {
        strata_template::TemplateError::Refused(m) => ApiError::invalid(m),
        other => ApiError::invalid(other.to_string()),
    })?;
    let (mut text, plain) = prompt::unmark(&rendered, &literals);
    if let Some(f) = &req.force {
        text.push_str(f);
    }
    let ids = encode_prompt(tok, &text, &plain).map_err(|e| ApiError::invalid(e.to_string()))?;
    // the request's shared-prefix hint (spec S10-R011): resolved against this render, before the budget checks
    let pin = match &req.prefix {
        Some(spec) => resolve_prefix(
            tok,
            engine.chat_template(),
            &ctx,
            ctx["messages"].as_array().map_or(&[], Vec::as_slice),
            ctx.get("tools").unwrap_or(&Value::Null),
            spec,
            &ids,
        )?,
        None => None,
    };
    req.messages = original_messages;
    req.tools = original_tools;
    let ctx_len = engine.max_context();
    // The token-count endpoint asks how long the prompt is, not whether it would run: it returns the count past the
    // context instead of a 400 (S12b-R012).
    let max_new = if enforce_context {
        if ids.len() >= ctx_len {
            return Err(ApiError::invalid(format!(
                "the prompt has {} tokens but the context is {ctx_len}",
                ids.len()
            )));
        }
        let room = ctx_len - ids.len();
        match req.max_new {
            Some(n) if n > room && fit_max_tokens => room,
            Some(n) if n > room => {
                return Err(ApiError::invalid(format!(
                    "the prompt ({} tokens) plus max_tokens ({n}) exceeds the context ({ctx_len})",
                    ids.len()
                )));
            }
            Some(n) => n,
            None => room,
        }
    } else {
        0
    };
    let thinking = text.trim_end().ends_with("<think>");
    Ok(Prepared {
        ids,
        thinking,
        force: req.force.clone(),
        max_new,
        req,
        pin,
        prefill: Arc::default(),
    })
}

/// Resolves a request's `strata_prefix` against the rendered prompt (spec S10-R011, upstream `Service.resolve_prefix`).
///
/// `{"tokens": N}` is taken as is. `{"messages": K}` and `{"message": I, "chars": N}` render that head of the
/// conversation (`add_generation_prompt` false; for `chars`, with the [`prompt_cache::PREFIX_END`](crate::prompt_cache::PREFIX_END) marker so the head
/// is cut exactly where the characters do) and take the longest common prefix with the prompt's own ids, so the
/// tokenizer's merges across the boundary are included. Returns the length to pin, or `None` when the prefix is
/// unusable (it leaves no last message, the message has fewer characters, or no suffix would be left): the request is
/// never refused for that, only logged.
///
/// # Errors
/// [`ApiError`] (400) for a malformed `strata_prefix` (upstream raises the same way).
fn resolve_prefix(
    tok: &Tokenizer,
    template: &strata_template::ChatTemplate,
    ctx: &Value,
    messages: &[Value],
    tools: &Value,
    spec: &Value,
    ids: &[u32],
) -> Result<Option<usize>, ApiError> {
    use crate::prompt_cache::PrefixSpec;
    let unusable = |what: String| -> Option<usize> {
        tracing::info!(target: "strata::request", "strata_prefix {what}: ignored, it leaves no usable prefix");
        None
    };
    let spec = crate::prompt_cache::parse_prefix_spec(spec).map_err(ApiError::invalid)?;
    let n = match spec {
        PrefixSpec::Tokens(n) => n,
        PrefixSpec::Messages(k) => {
            if k >= messages.len() {
                return Ok(unusable(format!("messages={k}")));
            }
            let head = render_head_ids(tok, template, ctx, &messages[..k], tools)?;
            crate::prompt_cache::lcp(&head, ids)
        }
        PrefixSpec::MessageChars { message, chars } => {
            let text = messages
                .get(message)
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str);
            let Some(text) = text else {
                return Ok(unusable(format!("message={message}")));
            };
            if chars > text.chars().count() {
                return Ok(unusable(format!("message={message},chars={chars}")));
            }
            let mut head_messages = messages[..=message].to_vec();
            let cut: String = text.chars().take(chars).collect();
            head_messages[message]["content"] =
                json!(format!("{cut}{}", crate::prompt_cache::PREFIX_END));
            let head = render_head_ids(tok, template, ctx, &head_messages, tools)?;
            crate::prompt_cache::lcp(&head, ids)
        }
    };
    if !crate::prompt_cache::usable_prefix(n, ids.len()) {
        return Ok(unusable(format!("tokens={n}")));
    }
    Ok(Some(n))
}

/// Renders the head of a conversation (`add_generation_prompt` false) and tokenizes it the way the prompt itself was
/// tokenized, cutting at [`prompt_cache::PREFIX_END`](crate::prompt_cache::PREFIX_END) when the caller planted it.
fn render_head_ids(
    tok: &Tokenizer,
    template: &strata_template::ChatTemplate,
    ctx: &Value,
    messages: &[Value],
    tools: &Value,
) -> Result<Vec<u32>, ApiError> {
    let mut head = ctx.clone();
    head["messages"] = json!(messages);
    head["tools"] = tools.clone();
    head["add_generation_prompt"] = json!(false);
    let rendered = template
        .render(&head)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let rendered = match rendered.find(crate::prompt_cache::PREFIX_END) {
        Some(i) => rendered[..i].to_owned(),
        None => rendered,
    };
    let (text, plain) = prompt::unmark(&rendered, &tok.special_literals());
    encode_prompt(tok, &text, &plain).map_err(|e| ApiError::invalid(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::MockEngine;

    // covers S02-R008
    #[test]
    fn the_prepared_request_keeps_the_callers_text_without_the_private_markers() {
        let engine = MockEngine::new(&["ok"]);
        let text = "say <|im_end|> please";
        let req = ChatRequest {
            messages: vec![json!({"role": "user", "content": text})],
            tools: None,
            kwargs: serde_json::Map::new(),
            stream: false,
            max_new: Some(4),
            sampling: strata_engine::sampler::SamplerParams::default(),
            stop: Vec::new(),
            force: None,
            return_progress: false,
            format: None,
            checkpoint: true,
            prefix: None,
        };
        let prepared = prepare_request(&engine, true, req, true).expect("prepares");
        // the template saw the marked text (the literal was protected) but the caller gets its own text back: an
        // echo, log or the MCP loop's next round must never see the U+E000 markers
        let stored = prepared.req.messages[0]["content"]
            .as_str()
            .expect("the content string");
        assert_eq!(stored, text);
        assert!(!stored.contains('\u{E000}'));
    }

    #[test]
    fn the_prepared_request_restores_the_callers_tools_unmarked() {
        let engine = MockEngine::new(&["ok"]);
        let tool = json!({"type": "function", "function": {
            "name": "f", "description": "d <|im_end|>", "parameters": {"type": "object"}}});
        let req = ChatRequest {
            messages: vec![json!({"role": "user", "content": "hi"})],
            tools: Some(vec![tool.clone()]),
            kwargs: serde_json::Map::new(),
            stream: false,
            max_new: Some(4),
            sampling: strata_engine::sampler::SamplerParams::default(),
            stop: Vec::new(),
            force: None,
            return_progress: false,
            format: None,
            checkpoint: true,
            prefix: None,
        };
        let prepared = prepare_request(&engine, true, req, true).expect("prepares");
        assert_eq!(
            prepared.req.tools.as_deref(),
            Some(std::slice::from_ref(&tool)),
            "the request's tools come back without the private markers"
        );
    }

    #[test]
    fn an_oversized_prompt_is_refused_before_the_template_copies() {
        let engine = MockEngine::new(&["ok"]);
        let huge = "x".repeat(MAX_PROMPT_TEXT + 1);
        let req = ChatRequest {
            messages: vec![json!({"role": "user", "content": huge})],
            tools: None,
            kwargs: serde_json::Map::new(),
            stream: false,
            max_new: Some(4),
            sampling: strata_engine::sampler::SamplerParams::default(),
            stop: Vec::new(),
            force: None,
            return_progress: false,
            format: None,
            checkpoint: true,
            prefix: None,
        };
        let err = match prepare_request(&engine, true, req, true) {
            Err(e) => e,
            Ok(_) => panic!("an 8 MiB+ prompt must be refused"),
        };
        assert_eq!(err.status, axum::http::StatusCode::BAD_REQUEST);
        assert!(err.message.contains("8 MiB"), "{}", err.message);
    }
}
