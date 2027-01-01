use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::error::ApiError;

use crate::auth::authorized;
use crate::metrics::OFFLOAD_MODE;
use crate::state::Shared;

pub(crate) async fn health(State(s): State<Shared>) -> Response {
    axum::Json(json!({
        "status": "ok", "max_context": s.engine.max_context(), "model": s.engine.model_name(),
        "images": false, "api_key": s.config.api_key.is_some(), "loaded": s.engine.is_loaded(), "service": "strata",
        // null while unloaded; the rest also null without an offload (S27-R009, S27-R025)
        "device": s.engine.load_info().map(|i| i.device), "offload": s.engine.offload_stats().map(|_| OFFLOAD_MODE),
        "expert_store": s.engine.store_state().map(|x| x.name()),
        // null while the store holds no memory
        "expert_store_size": s.engine.store_memory()
            .map(|m| json!({"experts": m.experts, "mib": m.bytes >> 20, "automatic": m.auto}))
    }))
    .into_response()
}

pub(crate) async fn models(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let mut names = vec![s.engine.model_name()];
    for a in &s.config.aliases {
        if !names.contains(&a.as_str()) {
            names.push(a);
        }
    }
    let loaded = s.engine.is_loaded();
    let data: Vec<Value> = names
        .into_iter()
        .map(|id| {
            let mut m = json!({
                "id": id, "object": "model", "status": {"value": if loaded { "loaded" } else { "unloaded" }},
                "meta": {"n_ctx": s.engine.max_context()},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}
            });
            if id != s.engine.model_name() {
                m["alias_of"] = json!(s.engine.model_name());
            }
            m
        })
        .collect();
    Ok(axum::Json(json!({"object": "list", "data": data})).into_response())
}

pub(crate) async fn status(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let mut v = s.metrics.status();
    // what the monitor page reads (spec S21-R012, upstream `/v1/status`)
    v["model"] = json!(s.engine.model_name());
    v["loaded"] = json!(s.engine.is_loaded());
    // every engine here can load on demand (`Engine::load`), upstream's `auto_load` signal
    v["auto_load"] = json!(true);
    Ok(axum::Json(v).into_response())
}

pub(crate) async fn slots(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let (busy, _) = s.metrics.busy();
    Ok(axum::Json(json!([{"id": 0, "n_ctx": s.engine.max_context(), "is_processing": busy, "n_prompt_tokens": s.metrics.last_prompt_tokens()}])).into_response())
}

pub(crate) async fn props(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if q.get("model")
        .is_some_and(|m| m != s.engine.model_name() && !s.config.aliases.contains(m))
    {
        return Err(ApiError {
            status: axum::http::StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: "model not found".into(),
        });
    }
    let mut p = json!({
        "default_generation_settings": {"n_ctx": s.engine.max_context(), "params": default_sampling(&s), "n_predict": -1},
        "total_slots": 1, "model_alias": s.engine.model_name(), "chat_template": s.engine.chat_template().source(),
        "chat_template_caps": s.caps, "modalities": {"vision": false}, "models_autoload": false, "is_sleeping": false,
        "build_info": format!("Strata (Rust) {}", env!("CARGO_PKG_VERSION")),
        "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate"},
    });
    if let Some(path) = s.engine.model_path() {
        p["model_path"] = json!(path);
    }
    Ok(axum::Json(p).into_response())
}

/// What a chat request that names no sampling value is sampled with: the web app's shared settings, then the configuration, then
/// the built-in values (S13-R009). A seed of -1 is a new one for every request.
fn default_sampling(s: &crate::state::AppState) -> Value {
    let mut body = json!({});
    s.fill_defaults(&mut body, crate::state::ApiKind::OpenAi);
    // a configuration no request can use is refused where the requests are
    let p = crate::openai::parse_sampling(&body).unwrap_or_default();
    // the shortest decimal of the `f32`, so 0.95 is not shown as 0.949999988079071
    let short = |v: f32| v.to_string().parse::<f64>().unwrap_or(0.0);
    json!({"temperature": short(p.temperature), "top_p": short(p.top_p), "top_k": p.top_k, "min_p": short(p.min_p),
        "seed": body.get("seed").cloned().unwrap_or(json!(-1)), "repeat_penalty": short(p.penalty_repeat),
        "presence_penalty": short(p.penalty_present), "frequency_penalty": short(p.penalty_freq), "repeat_last_n": p.penalty_last_n})
}

/// Which features the chat template renders, probed like llama.cpp's capability check.
pub(crate) fn template_caps(t: &strata_template::ChatTemplate) -> Value {
    let render = |messages: Value, tools: Value| {
        t.render(&json!({"messages": messages, "tools": tools, "add_generation_prompt": true}))
            .unwrap_or_default()
    };
    let user = json!({"role": "user", "content": "strata_caps_user"});
    let tools = json!([0, 1].map(|i| json!({"name": format!("strata_caps_call_{i}"), "description": "strata_caps_description", "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}})));
    let supports_tools = {
        let p = render(json!([user.clone()]), tools.clone());
        [
            "strata_caps_call_0",
            "strata_caps_description",
            "<tool_call>",
            "<function=",
        ]
        .iter()
        .all(|m| p.contains(m))
    };
    let calls = |n: usize| {
        let cs: Vec<Value> = (0..n).map(|i| json!({"function": {"name": format!("strata_caps_call_{i}"), "arguments": {"arg": format!("strata_caps_arg_{i}")}}})).collect();
        let mut m = vec![
            user.clone(),
            json!({"role": "assistant", "content": "", "tool_calls": cs}),
        ];
        m.extend(
            (0..n).map(|i| json!({"role": "tool", "content": format!("strata_caps_result_{i}")})),
        );
        m.push(user.clone());
        let p = render(Value::Array(m), tools.clone());
        (0..n).all(|i| {
            p.contains(&format!("strata_caps_arg_{i}"))
                && p.contains(&format!("strata_caps_result_{i}"))
        })
    };
    json!({
        "supports_tools": supports_tools,
        "supports_tool_calls": calls(1),
        "supports_system_role": render(json!([{"role": "system", "content": "strata_caps_system"}, user.clone()]), Value::Null).contains("strata_caps_system"),
        "supports_parallel_tool_calls": calls(2),
        "supports_preserve_reasoning": render(json!([user.clone(), {"role": "assistant", "content": "strata_caps_answer", "reasoning_content": "strata_caps_reasoning"}, user]), Value::Null).contains("strata_caps_reasoning"),
    })
}

/// `GET /mcp`: the hub's servers and tools (spec S12g-R019); with no hub exactly `{"servers": [], "tools": 0}`.
pub(crate) async fn mcp_status(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body = s
        .config
        .mcp
        .as_ref()
        .map_or_else(|| json!({"servers": [], "tools": 0}), |hub| hub.status());
    Ok(axum::Json(body).into_response())
}
