//! HTTP API server over an [`Engine`] (spec S12): OpenAI-compatible chat completions, models and health.

pub mod anthropic;
pub mod cpu;
pub mod device;
pub mod engine;
pub mod error;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod hardware;
#[cfg(feature = "hip")]
pub mod hip;
pub mod hook;
pub mod logging;
pub mod mcp;
pub mod metrics;
pub mod openai;
pub mod prompt;
pub mod prompt_cache;
pub mod reply;
pub mod request_log;
pub mod responses;
pub mod security;
pub mod slots;
pub mod spec_support;
pub mod stop;
pub mod structured;
pub mod think;
pub mod toolcall;
pub mod webapp;

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub use axum::Router;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::StreamExt;
use serde_json::{Value, json};
use strata_tok::Tokenizer;
use tokio::sync::{Mutex, mpsc};
use tokio_stream::wrappers::ReceiverStream;

use crate::engine::{Engine, EngineError, Finish, GenRequest};
use crate::error::ApiError;
use crate::openai::{ChatRequest, parse_chat_request};
use crate::stop::StopMatcher;
use crate::think::{Kind, ThinkSplitter};
use crate::toolcall::{ReasonCalls, ReasonEvent, ToolEvent, ToolParser};

/// Server settings.
#[derive(Clone, Debug, Default)]
pub struct ServerConfig {
    /// Require this key (`Authorization: Bearer` or `x-api-key`).
    pub api_key: Option<String>,
    /// Sampling values for requests that send none (spec S13-R009).
    pub sampling: SamplingDefaults,
    /// Other model names `/v1/models` lists.
    pub aliases: Vec<String>,
    /// Shorten a `max_tokens` that does not fit the context instead of answering 400.
    pub fit_max_tokens: bool,
    /// Read tool calls written as JSON inside `<tool_call>` too (spec S12d-R009).
    pub tool_call_recovery: bool,
    /// Answer Codex's thread-title turns without the engine (spec S12c-R013).
    pub codex_thread_titles: bool,
    /// Unload the model after this long without requests.
    pub idle_unload: Option<std::time::Duration>,
    /// End a request when the engine makes no progress for this long (`None`: wait forever).
    pub engine_silence: Option<std::time::Duration>,
    /// Address the server listens on (decides which host names it answers to; empty = loopback).
    pub bind_host: String,
    /// Extra `Host` names to accept (spec S12h).
    pub allowed_hosts: Vec<String>,
    /// Browser origins allowed to use the API (`*` = all).
    pub cors_origins: Vec<String>,
    /// Origins of pages that front this server.
    pub trusted_origins: Vec<String>,
    /// Directory for session files; `None` disables `/slots/0?action=save|restore` (spec S12f).
    pub slot_save_path: Option<std::path::PathBuf>,
    /// Serve the API monitor page at `/api-monitor` (spec S21-R005; the records it shows exist anyway, S15-R007).
    pub api_monitor: bool,
    /// The per-request records file (spec S23-R019); `None` = no records (the default).
    pub request_log: Option<request_log::RequestLogConfig>,
    /// The config file the `/config` endpoints edit (none: they answer 404).
    pub config_file: Option<Arc<std::sync::Mutex<strata_config::ConfigFile>>>,
    /// Report CPU, memory and GPU readings in `/metrics`, reading files under this root (`/` on a real machine;
    /// `None` = no hardware section, spec S15-R005).
    pub hardware_root: Option<std::path::PathBuf>,
    /// How often hardware is read (default one second).
    pub hardware_every: Option<std::time::Duration>,
    /// The MCP hub, when at least one server is configured (spec S12g); `None` makes `strata_mcp` a no-op.
    pub mcp: Option<Arc<mcp::Hub>>,
}

/// Config-level sampling defaults; `None` = leave the built-in default.
#[derive(Clone, Debug, Default)]
pub struct SamplingDefaults {
    /// Temperature.
    pub temperature: Option<f64>,
    /// Top-p.
    pub top_p: Option<f64>,
    /// Top-k.
    pub top_k: Option<i64>,
    /// Min-p.
    pub min_p: Option<f64>,
    /// Presence penalty.
    pub presence_penalty: Option<f64>,
    /// Frequency penalty.
    pub frequency_penalty: Option<f64>,
    /// Seed.
    pub seed: Option<u64>,
}

impl SamplingDefaults {
    /// Inserts each default the request body does not set.
    fn fill(&self, body: &mut Value) {
        let Some(o) = body.as_object_mut() else {
            return;
        };
        let mut put = |k: &str, v: Option<Value>| {
            if let Some(v) = v.filter(|_| o.get(k).is_none_or(Value::is_null)) {
                o.insert(k.to_owned(), v);
            }
        };
        put("temperature", self.temperature.map(Value::from));
        put("top_p", self.top_p.map(Value::from));
        put("top_k", self.top_k.map(Value::from));
        put("min_p", self.min_p.map(Value::from));
        put("presence_penalty", self.presence_penalty.map(Value::from));
        put("frequency_penalty", self.frequency_penalty.map(Value::from));
        put("seed", self.seed.map(Value::from));
    }
}

struct AppState {
    engine: Arc<dyn Engine>,
    metrics: Arc<metrics::Metrics>,
    caps: Value,
    config: ServerConfig,
    /// One generation at a time (spec S12-R017).
    fifo: Arc<Mutex<()>>,
    counter: AtomicU64,
    /// Names the server answers to (spec S12h-R003).
    host_names: std::collections::HashSet<String>,
    /// Background hardware reader, when asked for.
    hardware: Option<hardware::Sampler>,
    /// The web app's sampling defaults shared with every client (`POST /settings`, spec S21).
    shared: std::sync::Mutex<serde_json::Map<String, Value>>,
    /// The tools a Codex conversation's last prompt was rendered with (spec S12c-R014); one entry, per server.
    kept_prompt_tools: std::sync::Mutex<responses::KeptTools>,
}

type Shared = Arc<AppState>;

/// Builds the router.
pub fn router(engine: Arc<dyn Engine>, config: ServerConfig) -> Router {
    let bind = if config.bind_host.is_empty() {
        "127.0.0.1"
    } else {
        config.bind_host.as_str()
    };
    let pc = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|h| h.trim().to_owned());
    let host_names = security::host_names_for(
        bind,
        &config.allowed_hosts,
        &config.trusted_origins,
        pc.as_deref(),
        &[],
    );
    let metrics = Arc::new(metrics::Metrics::new(
        engine.model_name(),
        engine.max_context(),
    ));
    // the monitor ring and its request capture exist only with `server.api_monitor` (spec S15-R007, S21-R005)
    if config.api_monitor {
        metrics.enable_monitor(metrics::MONITOR_BUDGET);
    }
    // the records file exists only with `[metrics] file`; a bad path warns and the server runs without it (S23-R023)
    if let Some(cfg) = &config.request_log {
        match request_log::RequestLog::start(cfg) {
            Ok(log) => metrics.enable_request_log(log),
            Err(e) => tracing::warn!(target: "strata::request", "{e}"),
        }
    }
    let state = Arc::new(AppState {
        metrics,
        caps: template_caps(engine.chat_template()),
        hardware: config.hardware_root.clone().map(|root| {
            hardware::Sampler::start(
                root,
                config
                    .hardware_every
                    .unwrap_or(std::time::Duration::from_secs(1)),
            )
        }),
        engine,
        config,
        fifo: Arc::new(Mutex::new(())),
        counter: AtomicU64::new(1),
        host_names,
        shared: std::sync::Mutex::default(),
        kept_prompt_tools: std::sync::Mutex::default(),
    });
    if let Some(idle) = state.config.idle_unload.filter(|d| !d.is_zero()) {
        spawn_idle_unloader(Arc::downgrade(&state), idle);
    }
    Router::new()
        .route("/health", get(health))
        .route("/api/health", get(health))
        .route("/metrics", get(metrics_endpoint))
        .route("/api/requests", get(api_requests))
        .route("/", get(index_page))
        .route("/api-monitor", get(monitor_page))
        .route("/web/{name}", get(web_asset))
        .route("/fonts/{name}", get(font_asset))
        .route("/settings", get(settings_view).post(settings_edit))
        .route("/status", get(status))
        .route("/v1/status", get(status))
        .route("/props", get(props))
        .route("/slots", get(slots))
        .route("/slots/{id}", post(slot_action))
        .route("/v1/models", get(models))
        .route("/v1/vram", post(vram))
        .route("/models", get(models))
        .route("/mcp", get(mcp_status))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/load", post(load_model))
        .route("/unload", post(unload_model))
        .route("/v1/load", post(load_model))
        .route("/v1/unload", post(unload_model))
        .route("/config", get(config_view).post(config_edit))
        .route("/v1/responses", post(responses))
        .route(
            "/v1/responses/{id}",
            get(no_stored_responses)
                .delete(no_stored_responses)
                .post(no_stored_responses),
        )
        .fallback(|| async { ApiError::not_found() })
        .layer(axum::middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}

fn authorized(headers: &HeaderMap, state: &AppState) -> Result<(), ApiError> {
    let Some(key) = &state.config.api_key else {
        return Ok(());
    };
    let given = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.get(..7)
                .filter(|p| p.eq_ignore_ascii_case("bearer "))
                .map(|_| v[7..].trim())
        })
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()));
    // constant-time comparison of the bytes
    let ok = given.is_some_and(|g| {
        g.len() == key.len()
            && g.bytes()
                .zip(key.bytes())
                .fold(0u8, |a, (x, y)| a | (x ^ y))
                == 0
    });
    if ok {
        Ok(())
    } else {
        Err(ApiError::unauthorized())
    }
}

async fn health(State(s): State<Shared>) -> Response {
    axum::Json(json!({
        "status": "ok", "max_context": s.engine.max_context(), "model": s.engine.model_name(),
        "images": false, "api_key": s.config.api_key.is_some(), "loaded": s.engine.is_loaded(), "service": "strata"
    }))
    .into_response()
}

async fn models(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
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
            json!({
                "id": id, "object": "model", "status": {"value": if loaded { "loaded" } else { "unloaded" }},
                "meta": {"n_ctx": s.engine.max_context()},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}
            })
        })
        .collect();
    Ok(axum::Json(json!({"object": "list", "data": data})).into_response())
}

/// What the worker sends back.
pub(crate) enum Out {
    Piece(Kind, String),
    Call {
        name: String,
        arguments: Value,
        /// False when the output ended inside the call (spec S12g-R017: the hub must not run it).
        complete: bool,
    },
    /// A streamed call has started (spec S12d-R012); the server mints its id.
    CallStart {
        name: String,
    },
    /// Argument text of the started call (spec S12d-R012).
    Args(String),
    Done {
        finish: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        stop_sequence: Option<String>,
        /// Calls the parser delivered in this generation (MCP ones included).
        calls: usize,
        /// Calls rescued from the reasoning.
        rescued: usize,
        /// Declared calls kept as reasoning text.
        refused: usize,
        /// Draft tokens proposed and accepted (MTP).
        draft_proposed: usize,
        draft_accepted: usize,
        /// The engine stopped because the caller cancelled.
        cancelled: bool,
    },
    Failed(String),
}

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

fn prepare(engine: &dyn Engine, config: &ServerConfig, body: &Value) -> Result<Prepared, ApiError> {
    let mut body = body.clone();
    config.sampling.fill(&mut body);
    prepare_request(engine, config.fit_max_tokens, parse_chat_request(&body)?)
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
) -> Result<Prepared, ApiError> {
    if let Some(f) = &req.format {
        f.inject(&mut req.messages);
    }
    let tok = engine.tokenizer();
    let literals = tok.special_literals();
    // special-token text typed by the user must stay text (spec S12 cluster 2)
    let mut messages = Value::Array(std::mem::take(&mut req.messages));
    prompt::mark_value(&mut messages, &literals);
    let mut tools = req.tools.take().map(Value::Array);
    if let Some(t) = tools.as_mut() {
        prompt::mark_value(t, &literals);
    }
    let mut ctx = json!({"messages": messages, "tools": tools.clone().unwrap_or(Value::Null), "add_generation_prompt": true});
    template_special_vars(tok, &mut ctx);
    for (k, v) in &req.kwargs {
        ctx[k] = v.clone();
    }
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
            messages.as_array().map_or(&[], Vec::as_slice),
            &tools,
            spec,
            &ids,
        )?,
        None => None,
    };
    req.messages = messages.as_array().cloned().unwrap_or_default();
    req.tools = tools.and_then(|t| t.as_array().cloned());
    let ctx_len = engine.max_context();
    if ids.len() >= ctx_len {
        return Err(ApiError::invalid(format!(
            "the prompt has {} tokens but the context is {ctx_len}",
            ids.len()
        )));
    }
    let room = ctx_len - ids.len();
    let max_new = match req.max_new {
        Some(n) if n > room && fit_max_tokens => room,
        Some(n) if n > room => {
            return Err(ApiError::invalid(format!(
                "the prompt ({} tokens) plus max_tokens ({n}) exceeds the context ({ctx_len})",
                ids.len()
            )));
        }
        Some(n) => n,
        None => room,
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
/// conversation (`add_generation_prompt` false; for `chars`, with the [`prompt_cache::PREFIX_END`] marker so the head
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
    tools: &Option<Value>,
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
    if n < 1 || n >= ids.len().saturating_sub(1) {
        return Ok(unusable(format!("tokens={n}")));
    }
    Ok(Some(n))
}

/// Renders the head of a conversation (`add_generation_prompt` false) and tokenizes it the way the prompt itself was
/// tokenized, cutting at [`prompt_cache::PREFIX_END`] when the caller planted it.
fn render_head_ids(
    tok: &Tokenizer,
    template: &strata_template::ChatTemplate,
    ctx: &Value,
    messages: &[Value],
    tools: &Option<Value>,
) -> Result<Vec<u32>, ApiError> {
    let mut head = ctx.clone();
    head["messages"] = json!(messages);
    head["tools"] = tools.clone().unwrap_or(Value::Null);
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

/// Counts a request as queued until it runs; dropping it unrun (client gone while waiting) un-counts it.
pub(crate) struct Ticket {
    metrics: Arc<metrics::Metrics>,
    armed: bool,
    /// When the request joined the queue (the queue-wait histogram, S23-R011).
    queued_at: std::time::Instant,
}

impl Ticket {
    fn new(metrics: &Arc<metrics::Metrics>) -> Self {
        metrics.enqueue();
        Self {
            metrics: metrics.clone(),
            armed: true,
            queued_at: std::time::Instant::now(),
        }
    }
}

impl Ticket {
    /// Hands the metrics over once the request runs (`begin` takes it out of the queue itself).
    fn start(mut self) -> Arc<metrics::Metrics> {
        self.armed = false;
        self.metrics
            .queue_wait(self.queued_at.elapsed().as_secs_f64());
        self.metrics.clone()
    }

    /// Like [`Ticket::start`] for work that is not a generation request (slot operations): the wait is not observed,
    /// so `queue_wait_seconds` counts the same requests as `request_duration_seconds`.
    fn start_unobserved(mut self) {
        self.armed = false;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if self.armed {
            self.metrics.dequeue();
        }
    }
}

/// Marks the prompt-progress record finished when the worker ends, however it ends.
struct FinishOnDrop(Arc<crate::engine::Prefill>);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        self.0.finished.store(true, Ordering::Relaxed);
    }
}

/// The monitor record of one request (spec S15-R007): created from the body as it arrived and finished when the
/// handler returns, whatever path it took (upstream's `finally`). A handler that streams the answer to the client
/// defuses it, because the generation worker finishes the record then.
struct Monitor {
    metrics: Arc<metrics::Metrics>,
    id: u64,
    armed: bool,
}

impl Monitor {
    /// Starts the record of a request to `path`; id 0 when `server.api_monitor` is off (all calls are then no-ops).
    fn begin(s: &AppState, path: &str, body: &Value) -> Self {
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let format = body
            .pointer("/response_format/type")
            .and_then(Value::as_str);
        Self {
            metrics: s.metrics.clone(),
            id: s
                .metrics
                .monitor_begin(path, s.engine.model_name(), body, stream, format),
            armed: true,
        }
    }

    /// The record's id (0 when the monitor is off).
    fn id(&self) -> u64 {
        self.id
    }

    /// The answer's status and JSON body (spec S15-R007).
    fn http(&self, status: u16, body: &Value) {
        self.metrics.monitor_http(self.id, status, body);
    }

    /// An error answer, with the body the client gets.
    fn error(&self, status: u16, body: &Value) {
        self.metrics.monitor_http(self.id, status, body);
    }

    /// The status of a streamed answer (it records no body).
    fn status(&self, status: u16) {
        self.metrics.monitor_status(self.id, status);
    }

    /// Hands the record to the generation worker: it finishes it when the engine ends.
    fn defuse(mut self) {
        self.armed = false;
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        if self.armed {
            self.metrics.monitor_finish(self.id, "completed");
        }
    }
}

/// The keep-alive comment sent while the prompt is read (spec S12-R015).
fn keep_alive() -> KeepAlive {
    KeepAlive::new()
        .interval(std::time::Duration::from_secs(15))
        .text("keep-alive")
}

/// How the tool parser reads a generation: `recover` is the config's `tool_call_recovery`; `stream` sends a call while
/// it is written (spec S12d-R012, R013): on the streaming paths only, never on a non-stream body.
#[derive(Clone, Copy)]
struct CallReading {
    recover: bool,
    stream: bool,
}

/// Who accounts for one generation (spec S12g: a request may run several generations under one record).
enum Accounting {
    /// The generation takes the queue ticket and records the request itself.
    Own(Ticket),
    /// The caller records one request over several generations (the MCP loop).
    Shared {
        metrics: Arc<metrics::Metrics>,
        id: u64,
    },
}

/// The FIFO slot, accounting and cancel flag of one generation.
struct GenRun {
    /// The FIFO slot this generation holds; the MCP loop holds one across all its rounds.
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    accounting: Accounting,
    /// A cancel flag shared with the caller; `None` makes a private one.
    cancel: Option<Arc<AtomicBool>>,
    /// The request's monitor record (spec S15-R007); 0 when the monitor is off.
    monitor: u64,
}

/// Runs the generation on a worker thread and streams processed pieces.
fn spawn_generation(
    engine: Arc<dyn Engine>,
    p: Prepared,
    run: GenRun,
    path: &'static str,
    silence: Option<std::time::Duration>,
    reading: CallReading,
) -> mpsc::Receiver<Out> {
    let (tx, rx) = mpsc::channel::<Out>(64);
    tokio::task::spawn_blocking(move || {
        let GenRun {
            guard,
            accounting,
            cancel: shared_cancel,
            monitor,
        } = run;
        let _guard = guard;
        let _finished = FinishOnDrop(p.prefill.clone());
        // The request span lives on this worker thread for the whole generation (S23-R008); the engines' `prefill` and
        // `decode` spans are its children. It is created here, not inherited from the HTTP task.
        let request_span = tracing::info_span!(target: "strata::request", "request",
            request_id = tracing::field::Empty, path, model = %engine.model_name());
        let _request = request_span.enter();
        let (metrics, mid, own) = match accounting {
            Accounting::Own(ticket) => {
                let metrics = ticket.start();
                let mid = metrics.begin(path, p.ids.len());
                (metrics, mid, true)
            }
            Accounting::Shared { metrics, id } => (metrics, id, false),
        };
        request_span.record("request_id", mid);
        metrics.monitor_running(monitor);
        metrics.attach_prefill(mid, p.prefill.clone());
        let cancel = shared_cancel.unwrap_or_default();
        let progress = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let silent = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        if let Some(limit) = silence.filter(|d| !d.is_zero()) {
            let (cancel, progress, silent, done) = (
                cancel.clone(),
                progress.clone(),
                silent.clone(),
                done.clone(),
            );
            std::thread::spawn(move || {
                let tick = (limit / 4).clamp(
                    std::time::Duration::from_millis(10),
                    std::time::Duration::from_secs(1),
                );
                let (mut seen, mut since) =
                    (progress.load(Ordering::Relaxed), std::time::Instant::now());
                while !done.load(Ordering::Relaxed) {
                    std::thread::sleep(tick);
                    let now = progress.load(Ordering::Relaxed);
                    if now != seen {
                        (seen, since) = (now, std::time::Instant::now());
                    } else if since.elapsed() >= limit {
                        silent.store(true, Ordering::Relaxed);
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            });
        }
        let tok = engine.tokenizer();
        let mut detok = tok.detokenizer();
        let mut think = ThinkSplitter::new(p.thinking);
        let schemas = tool_schemas(p.req.tools.as_deref());
        let mut tools = ToolParser::new(schemas.clone())
            .with_recovery(reading.recover)
            .with_streaming(reading.stream);
        // calls written inside the reasoning (spec S12d-R014)
        let mut reason = ReasonCalls::new(schemas).with_recovery(reading.recover);
        let mut stops = StopMatcher::new(p.req.stop.clone());
        let prompt_tokens = p.ids.len();
        let gen_req = GenRequest {
            ids: p.ids,
            max_new: p.max_new,
            sampling: p.req.sampling,
            progress: progress.clone(),
            prefill: p.prefill.clone(),
            pin: p.pin,
            checkpoint: p.req.checkpoint,
        };
        let mut calls = 0usize;
        let forced = p.force.is_some();
        let send = |o: Out| {
            // what reaches the client is what the monitor keeps (spec S15-R007)
            if let Out::Piece(kind, text) = &o {
                metrics.monitor_capture(monitor, *kind == Kind::Reasoning, text);
            }
            if tx.blocking_send(o).is_err() {
                cancel.store(true, Ordering::Relaxed); // the client went away
            }
        };
        // one event of the tool parser, in order, to the channel
        let deliver = |ev: ToolEvent, stops: &mut StopMatcher, calls: &mut usize| match ev {
            ToolEvent::Content(t) => {
                let t = stops.push(&t);
                if !t.is_empty() {
                    send(Out::Piece(Kind::Content, t));
                }
                if stops.hit.is_some() {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            ToolEvent::Call {
                name,
                arguments,
                complete,
            } => {
                *calls += 1;
                send(Out::Call {
                    name,
                    arguments,
                    complete,
                });
            }
            ToolEvent::CallStart { name } => send(Out::CallStart { name }),
            ToolEvent::Args(text) => send(Out::Args(text)),
        };
        // one reasoning event (S12d-R014): reasoning text, or a call rescued from it (whole, at its settling)
        let reason_event = |ev: ReasonEvent, calls: &mut usize| match ev {
            ReasonEvent::Reasoning(text) => send(Out::Piece(Kind::Reasoning, text)),
            ReasonEvent::Call { name, arguments } => {
                *calls += 1;
                send(Out::Call {
                    name,
                    arguments,
                    complete: true,
                });
            }
        };
        // think pieces -> reasoning rescue (S12d-R014) -> tool parser (content only) -> stop matcher -> channel
        // `answering`: `</think>` has come, so the reasoning has ended even if no answer text follows it yet
        let route = |pieces: Vec<(Kind, String)>,
                     answering: bool,
                     tools: &mut ToolParser,
                     reason: &mut ReasonCalls,
                     stops: &mut StopMatcher,
                     calls: &mut usize| {
            for (kind, text) in pieces {
                if kind == Kind::Reasoning {
                    for ev in reason.push(&text) {
                        reason_event(ev, calls);
                    }
                    continue;
                }
                // the answer has started: the reasoning is settled before its first piece (S12d-R014 h)
                for ev in reason.answer_started() {
                    reason_event(ev, calls);
                }
                for ev in tools.push(&text) {
                    deliver(ev, stops, calls);
                }
            }
            if answering {
                for ev in reason.answer_started() {
                    reason_event(ev, calls);
                }
            }
        };
        if let Some(f) = &p.force {
            // the opening is already in the prompt; the parser reads the reply as the rest of that call
            route(
                vec![(Kind::Content, f.clone())],
                true,
                &mut tools,
                &mut reason,
                &mut stops,
                &mut calls,
            );
        }
        // SentencePiece replies start with the `▁` space; strip at most one (S02-O7) before anything reads the text, so
        // the streamed and collected bodies agree.
        let mut reply_start = reply::ReplyStart::new();
        // a bug in the engine ends this request with an error; it must not wedge the server (spec S13-R005)
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.generate(&gen_req, &cancel, &mut |id| {
                metrics.token(monitor);
                if let Ok(text) = detok.push(tok, id)
                    && !text.is_empty()
                {
                    let pieces = reply_start.filter(think.push(&text));
                    route(
                        pieces,
                        !think.in_reasoning(),
                        &mut tools,
                        &mut reason,
                        &mut stops,
                        &mut calls,
                    );
                }
            })
        }))
        .unwrap_or_else(|panic| {
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Err(EngineError::Failed(format!(
                "the engine failed unexpectedly ({what}); the next request starts again"
            )))
        });
        done.store(true, Ordering::Relaxed);
        if silent.load(Ordering::Relaxed) {
            let m = format!(
                "the engine was silent for {:.0} s; the request was ended",
                silence.map_or(0.0, |d| d.as_secs_f64())
            );
            if own {
                metrics.extras(
                    mid,
                    metrics::Extras {
                        tool_calls: calls,
                        rescued: reason.rescued,
                        refused: reason.refused,
                        forced,
                        ..Default::default()
                    },
                );
                metrics.set_load_info(engine.load_info());
                metrics.end(mid, "error", 0, metrics::Outcome::Error);
                metrics.monitor_http(monitor, 503, &ApiError::server(m.clone()).body());
                metrics.monitor_finish(monitor, "error");
            }
            let _ = tx.blocking_send(Out::Failed(m));
            return;
        }
        match result {
            Ok(stats) => {
                let tail = detok.finish();
                let mut pieces = if tail.is_empty() {
                    Vec::new()
                } else {
                    think.push(&tail)
                };
                pieces.extend(think.finish());
                let answering = !think.in_reasoning();
                route(
                    pieces,
                    answering,
                    &mut tools,
                    &mut reason,
                    &mut stops,
                    &mut calls,
                );
                // a call in the reasoning settles now: an act only on a natural stop (S12d-R014 d, e)
                for ev in reason.finish(matches!(stats.finish, Finish::Stop)) {
                    reason_event(ev, &mut calls);
                }
                // a call cut by the token limit and any held text become content
                for ev in tools.finish() {
                    deliver(ev, &mut stops, &mut calls);
                }
                let by_string = stops.hit.is_some();
                if !by_string {
                    let rest = stops.flush();
                    if !rest.is_empty() {
                        metrics.monitor_capture(monitor, false, &rest);
                        let _ = tx.blocking_send(Out::Piece(Kind::Content, rest));
                    }
                }
                let finish = match (by_string, stats.finish) {
                    (true, _) | (_, Finish::Cancelled) => "stop",
                    (_, Finish::Stop) if calls > 0 => "tool_calls",
                    (_, Finish::Stop) => "stop",
                    (_, Finish::Length) => "length",
                };
                // the client went away while the reply was produced: the engine was cancelled (spec S12-R016)
                let outcome = if tx.is_closed() {
                    metrics::Outcome::Disconnected
                } else {
                    metrics::Outcome::Completed
                };
                // per generation round, so the MCP loop's rounds (not `own`) count too
                metrics.steps(&stats.steps);
                metrics.spec(&stats.steps, stats.draft_proposed, stats.draft_accepted);
                if own {
                    metrics.drafts(mid, stats.draft_proposed, stats.draft_accepted);
                    metrics.extras(
                        mid,
                        metrics::Extras {
                            reused: stats.cached_tokens,
                            first_reused: None,
                            tool_calls: calls,
                            rescued: reason.rescued,
                            refused: reason.refused,
                            forced,
                        },
                    );
                    metrics.set_load_info(engine.load_info());
                    metrics.end(mid, finish, stats.completion_tokens, outcome);
                    metrics.monitor_usage(
                        monitor,
                        prompt_tokens,
                        stats.completion_tokens,
                        stats.cached_tokens,
                    );
                    metrics.monitor_finish(monitor, outcome.as_str());
                }
                let _ = tx.blocking_send(Out::Done {
                    finish,
                    prompt_tokens,
                    completion_tokens: stats.completion_tokens,
                    cached_tokens: stats.cached_tokens,
                    stop_sequence: stops.hit.clone(),
                    calls,
                    rescued: reason.rescued,
                    refused: reason.refused,
                    draft_proposed: stats.draft_proposed,
                    draft_accepted: stats.draft_accepted,
                    cancelled: matches!(stats.finish, Finish::Cancelled),
                });
            }
            Err(e) => {
                if own {
                    metrics.extras(
                        mid,
                        metrics::Extras {
                            tool_calls: calls,
                            rescued: reason.rescued,
                            refused: reason.refused,
                            forced,
                            ..Default::default()
                        },
                    );
                    metrics.set_load_info(engine.load_info());
                    metrics.end(mid, "error", 0, metrics::Outcome::Error);
                    metrics.monitor_http(monitor, 503, &ApiError::server(e.to_string()).body());
                    metrics.monitor_finish(monitor, "error");
                }
                let _ = tx.blocking_send(Out::Failed(e.to_string()));
            }
        }
    });
    rx
}

/// tool name -> its `parameters` schema, for typing argument values.
fn tool_schemas(tools: Option<&[Value]>) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    for t in tools.unwrap_or_default() {
        if let Some(name) = t.get("name").and_then(Value::as_str) {
            m.insert(
                name.to_owned(),
                t.get("parameters").cloned().unwrap_or(Value::Null),
            );
        }
    }
    m
}

fn call_json(index: usize, id: &str, name: &str, arguments: &Value) -> Value {
    json!({"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": strata_template::py_json::dumps(arguments, None, false)}})
}

fn new_hex(state: &AppState, digits: usize) -> String {
    let n = state.counter.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let v = (t.rotate_left(17)
        ^ (u128::from(n).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835)))
        & ((1u128 << (4 * digits.min(31))) - 1);
    format!("{v:0digits$x}")
}

fn new_id(state: &AppState) -> String {
    format!("chatcmpl-{}", new_hex(state, 24))
}

/// Why the MCP opt-in's own-page rule refused a request (spec S12g-R020).
enum McpRefused {
    /// The body is not `application/json`.
    NotJson,
    /// A foreign `Origin` (not the request's `Host`, not a `trusted_origins` entry).
    ForeignOrigin,
}

impl McpRefused {
    /// The refusal in R020's shape.
    fn response(self) -> Response {
        match self {
            Self::NotJson => (
                axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE,
                axum::Json(json!({"error": {"message": "send application/json"}})),
            )
                .into_response(),
            Self::ForeignOrigin => (
                axum::http::StatusCode::FORBIDDEN,
                axum::Json(json!({"error": {"message": "MCP tools can be used only from Strata's own page (or an origin in the config's trusted_origins)"}})),
            )
                .into_response(),
        }
    }
}

/// The MCP opt-in's own-page rule (spec S12g-R020): JSON, and no foreign `Origin`. `cors_origins` and S12h's loopback
/// leniency open nothing here.
fn mcp_own_page(headers: &HeaderMap, s: &AppState) -> Result<(), McpRefused> {
    let ctype = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    if !ctype.starts_with("application/json") {
        return Err(McpRefused::NotJson);
    }
    let origin = headers.get("origin").and_then(|v| v.to_str().ok());
    let host = headers.get("host").and_then(|v| v.to_str().ok());
    if !security::own_page_origin(origin, host, &s.config.trusted_origins) {
        return Err(McpRefused::ForeignOrigin);
    }
    Ok(())
}

async fn chat_completions(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let mut body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    // the monitor record starts from the body as it arrived (spec S15-R007)
    let monitor = Monitor::begin(&s, "/v1/chat/completions", &body);
    s.fill_defaults(&mut body, ApiKind::OpenAi);
    // MCP opt-in (spec S12g-R001): only the JSON boolean `true`, only with a hub. Parsed before the own-page check so
    // R021 is refused before it (and before the engine is loaded).
    if let Some(hub) = s.config.mcp.clone()
        && body.get("strata_mcp") == Some(&Value::Bool(true))
    {
        let mut req = match tokio::task::block_in_place(|| parse_chat_request(&body)) {
            Ok(req) => req,
            Err(e) => {
                monitor.error(e.status.as_u16(), &e.body());
                return Err(e);
            }
        };
        if let Err(refusal) = mcp_own_page(&headers, &s) {
            return Ok(refusal.response());
        }
        hub.wait_ready(std::time::Duration::from_secs(10)).await;
        let own: std::collections::HashSet<String> = req
            .tools
            .iter()
            .flatten()
            .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_owned))
            .collect();
        let extras: Vec<mcp::McpTool> = hub
            .tools()
            .into_iter()
            .filter(|t| !own.contains(&t.route))
            .collect();
        if !extras.is_empty() {
            if req.force.is_some() {
                let e = ApiError::invalid("a forced tool_choice with MCP tools is not supported");
                monitor.error(e.status.as_u16(), &e.body());
                return Err(e);
            }
            req.tools
                .get_or_insert_with(Vec::new)
                .extend(extras.iter().map(mcp::McpTool::template));
            let engine = s.engine.clone();
            let prepared = match tokio::task::block_in_place(|| {
                prepare_request(engine.as_ref(), s.config.fit_max_tokens, req)
            }) {
                Ok(p) => p,
                Err(e) => {
                    monitor.error(e.status.as_u16(), &e.body());
                    return Err(e);
                }
            };
            return chat_completions_mcp(&s, engine, prepared, hub, extras, monitor).await;
        }
        // no MCP tool is routable: the request stays a plain chat (spec S12g-R001)
    }
    let engine = s.engine.clone();
    let prepared = match tokio::task::block_in_place(|| prepare(engine.as_ref(), &s.config, &body))
    {
        Ok(p) => p,
        Err(e) => {
            monitor.error(e.status.as_u16(), &e.body());
            return Err(e);
        }
    };
    let stream = prepared.req.stream;
    let format = prepared.req.format.clone();
    let progress_of = (stream && prepared.req.return_progress).then(|| prepared.prefill.clone());
    let model = s.engine.model_name().to_owned();
    let (id, created) = (
        new_id(&s),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    );
    let ticket = Ticket::new(&s.metrics);
    let guard = s.fifo.clone().lock_owned().await;
    let mut rx = spawn_generation(
        engine,
        prepared,
        GenRun {
            guard: Some(guard),
            accounting: Accounting::Own(ticket),
            cancel: None,
            monitor: monitor.id(),
        },
        "/v1/chat/completions",
        s.config.engine_silence,
        CallReading {
            recover: s.config.tool_call_recovery,
            stream: stream && format.is_none(),
        },
    );
    let chunk = move |delta: Value, finish: Value| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    if stream && format.is_none() {
        let state = s.clone();
        let progress = progress_of.map(|p| {
            // llama.cpp's four fields on a chunk with an empty delta (spec S12-R015 `return_progress`)
            let mut template = chunk(json!({}), Value::Null);
            let started = std::time::Instant::now();
            let mut last = usize::MAX;
            tokio_stream::wrappers::IntervalStream::new(tokio::time::interval(
                std::time::Duration::from_millis(100),
            ))
            .take_while({
                let p = p.clone();
                move |_| std::future::ready(!p.finished.load(Ordering::Relaxed))
            })
            .filter_map(move |_| {
                let total = p.total.load(Ordering::Relaxed);
                let processed = p.processed.load(Ordering::Relaxed);
                // nothing until the engine has said how long the prompt is, and nothing once it is all read
                let report = total > 0 && processed != last && processed < total;
                if report {
                    last = processed;
                    template["prompt_progress"] = json!({"total": total, "cache": p.cached.load(Ordering::Relaxed),
                        "processed": processed, "time_ms": started.elapsed().as_millis() as u64});
                }
                std::future::ready(report.then(|| Ok::<Event, Infallible>(Event::default().data(template.to_string()))))
            })
        });
        let events =
            async_stream_events(rx, chunk, move || format!("call_{}", new_hex(&state, 24)));
        monitor.status(200);
        monitor.defuse();
        if let Some(progress) = progress {
            return Ok(Sse::new(futures_util::stream::select(events, progress))
                .keep_alive(keep_alive())
                .into_response());
        }
        return Ok(Sse::new(events).keep_alive(keep_alive()).into_response());
    }
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut last = None;
    let mut tool_calls: Vec<Value> = Vec::new();
    while let Some(o) = rx.recv().await {
        match o {
            Out::Call {
                name, arguments, ..
            } => {
                tool_calls.push(call_json(
                    tool_calls.len(),
                    &format!("call_{}", new_hex(&s, 24)),
                    &name,
                    &arguments,
                ));
            }
            Out::Piece(Kind::Content, t) => content.push_str(&t),
            Out::Piece(Kind::Reasoning, t) => reasoning.push_str(&t),
            // streamed calls are only enabled for the streaming path (spec S12d-R012)
            Out::CallStart { .. } | Out::Args(_) => {}
            Out::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ..
            } => last = Some((finish, prompt_tokens, completion_tokens, cached_tokens)),
            Out::Failed(m) => return Err(ApiError::server(m)),
        }
    }
    let Some((finish, pt, ct, cached)) = last else {
        let e = ApiError::server("the engine ended without a result");
        monitor.error(e.status.as_u16(), &e.body());
        return Err(e);
    };
    let verdict = format.as_ref().map(|f| f.validate(&content, finish));
    if let Some(v) = &verdict {
        match v {
            Ok(canonical) => content.clone_from(canonical),
            // a stream carries the error as its one event (spec S12e-R009); nothing else was sent
            Err(e) if stream => {
                monitor.http(200, &e.body());
                monitor.defuse();
                let events = vec![
                    Ok::<_, Infallible>(Event::default().data(e.body().to_string())),
                    Ok(Event::default().data("[DONE]")),
                ];
                return Ok(Sse::new(tokio_stream::iter(events)).into_response());
            }
            Err(e) => {
                monitor.error(e.status.as_u16(), &e.body());
                return Err(e.clone());
            }
        }
    }
    if stream {
        // spec S12e-R010: the validated answer arrives whole
        let mut last = chunk(json!({}), json!(finish));
        last["usage"] = json!({"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
            "prompt_tokens_details": {"cached_tokens": cached}});
        let mut deltas = vec![json!({"role": "assistant", "content": ""})];
        if !reasoning.is_empty() {
            deltas.push(json!({"reasoning_content": reasoning}));
        }
        deltas.push(json!({"content": content}));
        let mut events: Vec<Result<Event, Infallible>> = deltas
            .into_iter()
            .map(|d| Ok(Event::default().data(chunk(d, Value::Null).to_string())))
            .collect();
        events.push(Ok(Event::default().data(last.to_string())));
        events.push(Ok(Event::default().data("[DONE]")));
        monitor.status(200);
        monitor.defuse();
        return Ok(Sse::new(tokio_stream::iter(events)).into_response());
    }
    let c = chunk(json!({}), json!(finish));
    let mut message = json!({"role": "assistant", "content": if content.is_empty() { Value::Null } else { json!(content) }});
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    if !tool_calls.is_empty() {
        let calls: Vec<Value> = tool_calls
            .into_iter()
            .map(|mut c| {
                c.as_object_mut().map(|o| o.remove("index"));
                c
            })
            .collect();
        message["tool_calls"] = Value::Array(calls);
    }
    let body = json!({
        "id": c["id"], "object": "chat.completion", "created": c["created"], "model": c["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct, "prompt_tokens_details": {"cached_tokens": cached}}
    });
    monitor.http(200, &body);
    Ok(axum::Json(body).into_response())
}

/// One value the MCP loop sends to the response side (spec S12g-R014).
enum McpOut {
    /// One OpenAI chunk.
    Chunk(Value),
    /// The generation or a re-prepare failed; the response side renders it as a server error.
    Error(String),
}

/// Sends one value; a closed receiver (the client went away) sets the request's cancel flag (spec S12g-R018).
async fn mcp_send(tx: &mpsc::Sender<McpOut>, cancel: &AtomicBool, o: McpOut) -> bool {
    if tx.send(o).await.is_ok() {
        true
    } else {
        cancel.store(true, Ordering::Relaxed);
        false
    }
}

/// One `Out::Call` of a generation read by the MCP loop (spec S12g-R015/R017).
struct McpRoundCall {
    /// Function name (an offered MCP route, or one of the request's own tools).
    name: String,
    /// Parsed arguments (the object the parser produced).
    arguments: Value,
    /// Whether the call's block closed; a cut call gets no `call`/`result` and never runs (R017).
    complete: bool,
    /// The `call_<24 hex>` id announced by a `start` event; a rescued call has none yet.
    id: Option<String>,
}

/// The end of one generation inside the MCP loop.
struct RoundDone {
    finish: &'static str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    stop_sequence: Option<String>,
    calls: usize,
    rescued: usize,
    refused: usize,
    draft_proposed: usize,
    draft_accepted: usize,
    cancelled: bool,
}

/// What the MCP loop needs for one request: one FIFO slot and one metrics record over all its generations.
struct McpRun {
    state: Shared,
    engine: Arc<dyn Engine>,
    hub: Arc<mcp::Hub>,
    extras: Vec<mcp::McpTool>,
    guard: tokio::sync::OwnedMutexGuard<()>,
    metrics: Arc<metrics::Metrics>,
    mid: u64,
    /// The request's monitor record (spec S15-R007); 0 when the monitor is off.
    monitor: u64,
    tx: mpsc::Sender<McpOut>,
    cancel: Arc<AtomicBool>,
    id: String,
    created: u64,
}

/// The client-facing finish after a generation (spec S12g-R015/R017, upstream `openai_chunks`): MCP calls never make a
/// `tool_calls`; the generator's `tool_calls` stands only when every own call of the turn closed, and a stop string
/// keeps `stop`.
fn mcp_finish(
    round: &RoundDone,
    own_started: usize,
    own_completed: usize,
    stream: bool,
) -> &'static str {
    if round.cancelled {
        return "stop";
    }
    if round.finish == "length" {
        return "length";
    }
    if round.stop_sequence.is_some() {
        return "stop";
    }
    let whole = if stream {
        own_started > 0 && own_completed == own_started
    } else {
        own_completed > 0
    };
    if whole { "tool_calls" } else { "stop" }
}

/// Appends one executed round to the conversation (spec S12g-R016).
fn append_round(
    messages: &mut Vec<Value>,
    content: &str,
    reasoning: &str,
    calls: &[&McpRoundCall],
    results: &[String],
) {
    let calls_json: Vec<Value> = calls
        .iter()
        .map(|c| json!({"function": {"name": c.name, "arguments": c.arguments}}))
        .collect();
    let mut assistant = json!({"role": "assistant", "content": content.trim()});
    if !reasoning.trim().is_empty() {
        assistant["reasoning_content"] = json!(reasoning.trim());
    }
    assistant["tool_calls"] = Value::Array(calls_json);
    messages.push(assistant);
    for r in results {
        messages.push(json!({"role": "tool", "content": r}));
    }
}

/// Collects the chunks of a non-stream MCP response into the final body (spec S12g-R014/R016; upstream `openai_collect`).
fn collect_mcp_chunks(chunks: &[Value]) -> Value {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut by_index: std::collections::BTreeMap<u64, Value> = std::collections::BTreeMap::new();
    let mut mcp: Vec<Value> = Vec::new();
    for c in chunks {
        if let Some(x) = c.get("strata_mcp") {
            mcp.push(x.clone());
        }
        let d = &c["choices"][0]["delta"];
        if let Some(s) = d.get("content").and_then(Value::as_str) {
            content.push_str(s);
        }
        if let Some(s) = d.get("reasoning_content").and_then(Value::as_str) {
            reasoning.push_str(s);
        }
        for tc in d
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
        {
            let index = tc
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(by_index.len() as u64);
            let cur = by_index.entry(index).or_insert_with(
                || json!({"id": Value::Null, "type": "function", "function": {"name": "", "arguments": ""}}),
            );
            if let Some(id) = tc.get("id").and_then(Value::as_str) {
                cur["id"] = json!(id);
            }
            if let Some(f) = tc.get("function") {
                for (key, part) in [("name", f.get("name")), ("arguments", f.get("arguments"))] {
                    if let Some(s) = part.and_then(Value::as_str) {
                        let joined = format!("{}{s}", cur["function"][key].as_str().unwrap_or(""));
                        cur["function"][key] = json!(joined);
                    }
                }
            }
        }
    }
    let last = chunks.last().cloned().unwrap_or_else(|| json!({}));
    let mut message = json!({"role": "assistant", "content": if content.is_empty() { Value::Null } else { json!(content) }});
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    let calls: Vec<Value> = by_index.into_values().collect();
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    if !mcp.is_empty() {
        message["strata_mcp"] = Value::Array(mcp);
    }
    json!({
        "id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": last["choices"][0]["finish_reason"]}],
        "usage": last["usage"],
    })
}

/// Sets the request's cancel flag when the response side goes away: a dropped SSE body or a dropped handler future is
/// the client's disconnect (spec S12g-R018).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// The MCP chat path (spec S12g-R014..R018): the hub's tools were offered next to the request's own; the loop reads a
/// generation, executes the completed MCP calls, appends them to the conversation and generates again, up to
/// `max_rounds`. One request, several generations: the FIFO slot and the metrics record stay for the whole loop.
async fn chat_completions_mcp(
    s: &Shared,
    engine: Arc<dyn Engine>,
    prepared: Prepared,
    hub: Arc<mcp::Hub>,
    extras: Vec<mcp::McpTool>,
    monitor: Monitor,
) -> Result<Response, ApiError> {
    let stream = prepared.req.stream;
    let id = new_id(s);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let ticket = Ticket::new(&s.metrics);
    let guard = s.fifo.clone().lock_owned().await;
    let metrics = ticket.start();
    let mid = metrics.begin("/v1/chat/completions", prepared.ids.len());
    // the loop owns the monitor record from here: it finishes it after the last round (spec S15-R007)
    let monitor_id = monitor.id();
    monitor.defuse();
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, mut rx) = mpsc::channel::<McpOut>(64);
    let run = McpRun {
        state: Arc::clone(s),
        engine,
        hub,
        extras,
        guard,
        metrics,
        mid,
        monitor: monitor_id,
        tx,
        cancel: Arc::clone(&cancel),
        id,
        created,
    };
    tokio::spawn(async move { run_mcp_loop(run, prepared).await });
    s.metrics.monitor_running(monitor_id);
    if stream {
        s.metrics.monitor_status(monitor_id, 200);
        // the guard rides in the stream: dropping the body (client gone) sets the cancel flag
        let gone = CancelOnDrop(Arc::clone(&cancel));
        let events = ReceiverStream::new(rx).flat_map(move |o| {
            let _ = &gone;
            let events: Vec<Result<Event, Infallible>> = match o {
                McpOut::Chunk(v) => vec![Ok(Event::default().data(v.to_string()))],
                McpOut::Error(m) => vec![Ok(Event::default()
                    .data(json!({"error": {"type": "server_error", "message": m}}).to_string()))],
            };
            tokio_stream::iter(events)
        });
        let done = tokio_stream::once(Ok::<Event, Infallible>(Event::default().data("[DONE]")));
        return Ok(Sse::new(events.chain(done))
            .keep_alive(keep_alive())
            .into_response());
    }
    // the guard rides in the handler: a dropped request future (client gone) sets the cancel flag
    let _gone = CancelOnDrop(Arc::clone(&cancel));
    let mut chunks = Vec::new();
    while let Some(o) = rx.recv().await {
        match o {
            McpOut::Chunk(v) => chunks.push(v),
            McpOut::Error(m) => {
                let e = ApiError::server(m);
                s.metrics
                    .monitor_http(monitor_id, e.status.as_u16(), &e.body());
                return Err(e);
            }
        }
    }
    let body = collect_mcp_chunks(&chunks);
    s.metrics.monitor_http(monitor_id, 200, &body);
    Ok(axum::Json(body).into_response())
}

/// The loop itself (spec S12g-R014..R018): events go to the client as chunks with an empty delta and a top-level
/// `strata_mcp` field; the loop emits the generation's finish and usage once, in the last chunk.
async fn run_mcp_loop(run: McpRun, mut prepared: Prepared) {
    let McpRun {
        state,
        engine,
        hub,
        extras,
        guard,
        metrics,
        mid,
        monitor,
        tx,
        cancel,
        id,
        created,
    } = run;
    let _guard = guard;
    let stream = prepared.req.stream;
    let rounds_limit = hub.max_rounds();
    let offered: std::collections::HashSet<String> =
        extras.iter().map(|t| t.route.clone()).collect();
    let routes: std::collections::HashMap<String, (String, String)> = extras
        .iter()
        .map(|t| (t.route.clone(), (t.server.clone(), t.tool.clone())))
        .collect();
    let head = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": state.engine.model_name()});
    let chunk = {
        let head = head.clone();
        move |delta: Value, finish: Value| {
            let mut c = head.clone();
            c["choices"] = json!([{"index": 0, "delta": delta, "finish_reason": finish}]);
            c
        }
    };
    let mcp_chunk = {
        let head = head;
        move |event: Value| {
            let mut c = head.clone();
            c["strata_mcp"] = event;
            c
        }
    };
    let call_id_state = Arc::clone(&state);
    let call_id = move || format!("call_{}", new_hex(&call_id_state, 24));
    let mut name_calls = 0usize;
    let mut rounds = 0usize;
    let mut total_completion = 0usize;
    let mut last_prompt = prepared.ids.len();
    let mut last_cached = 0usize;
    // summed over the rounds, like the step times, so one record is consistent (S23-R024)
    let mut sum_cached = 0usize;
    let mut first_cached: Option<usize> = None;
    let mut sum_drafts = (0usize, 0usize);
    let mut tool_calls = 0usize;
    let mut rescued = 0usize;
    let mut refused = 0usize;
    let mut finish: &'static str = "stop";
    let mut error = false;
    let mut first = true;
    'request: loop {
        if first {
            first = false;
            let role = chunk(json!({"role": "assistant", "content": ""}), Value::Null);
            if !mcp_send(&tx, &cancel, McpOut::Chunk(role)).await {
                break 'request;
            }
        }
        let next_req = prepared.req.clone();
        let rx = spawn_generation(
            Arc::clone(&engine),
            prepared,
            GenRun {
                guard: None,
                accounting: Accounting::Shared {
                    metrics: Arc::clone(&metrics),
                    id: mid,
                },
                cancel: Some(Arc::clone(&cancel)),
                monitor,
            },
            "/v1/chat/completions",
            state.config.engine_silence,
            CallReading {
                recover: state.config.tool_call_recovery,
                stream,
            },
        );
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls: Vec<McpRoundCall> = Vec::new();
        let mut pending: std::collections::HashMap<String, std::collections::VecDeque<String>> =
            std::collections::HashMap::new();
        let mut open: Option<String> = None;
        let mut own_started = 0usize;
        let mut own_completed = 0usize;
        let mut round: Option<RoundDone> = None;
        let mut failed: Option<String> = None;
        let mut rx = rx;
        while let Some(o) = rx.recv().await {
            match o {
                Out::Piece(Kind::Content, t) => {
                    content.push_str(&t);
                    if !mcp_send(
                        &tx,
                        &cancel,
                        McpOut::Chunk(chunk(json!({"content": t}), Value::Null)),
                    )
                    .await
                    {
                        break 'request;
                    }
                }
                Out::Piece(Kind::Reasoning, t) => {
                    reasoning.push_str(&t);
                    if !mcp_send(
                        &tx,
                        &cancel,
                        McpOut::Chunk(chunk(json!({"reasoning_content": t}), Value::Null)),
                    )
                    .await
                    {
                        break 'request;
                    }
                }
                Out::CallStart { name } => {
                    if offered.contains(&name) {
                        // the model has started writing a call to an MCP tool (spec S12g-R014)
                        let cid = call_id();
                        pending
                            .entry(name.clone())
                            .or_default()
                            .push_back(cid.clone());
                        let ev = json!({"event": "start", "id": cid, "name": name});
                        if !mcp_send(&tx, &cancel, McpOut::Chunk(mcp_chunk(ev))).await {
                            break 'request;
                        }
                    } else {
                        // an own call stays on the S12d-R012 streaming path
                        own_started += 1;
                        let c = json!({"index": name_calls, "id": call_id(), "type": "function",
                            "function": {"name": name, "arguments": ""}});
                        name_calls += 1;
                        if !mcp_send(
                            &tx,
                            &cancel,
                            McpOut::Chunk(chunk(json!({"tool_calls": [c]}), Value::Null)),
                        )
                        .await
                        {
                            break 'request;
                        }
                    }
                    open = Some(name);
                }
                Out::Args(text) => {
                    // the argument pieces of an MCP call never reach the client (spec S12g-R014)
                    if !open.as_ref().is_some_and(|n| offered.contains(n)) {
                        let c = json!({"index": name_calls.saturating_sub(1), "function": {"arguments": text}});
                        if !mcp_send(
                            &tx,
                            &cancel,
                            McpOut::Chunk(chunk(json!({"tool_calls": [c]}), Value::Null)),
                        )
                        .await
                        {
                            break 'request;
                        }
                    }
                }
                Out::Call {
                    name,
                    arguments,
                    complete,
                } => {
                    let was_open = open.take().is_some();
                    if offered.contains(&name) {
                        let id = pending
                            .get_mut(&name)
                            .and_then(std::collections::VecDeque::pop_front);
                        calls.push(McpRoundCall {
                            name,
                            arguments,
                            complete,
                            id,
                        });
                    } else {
                        if complete {
                            own_completed += 1;
                        }
                        if !was_open {
                            // a call rescued from the reasoning, or a one-shot (non-stream) generation
                            let c = call_json(name_calls, &call_id(), &name, &arguments);
                            name_calls += 1;
                            if !mcp_send(
                                &tx,
                                &cancel,
                                McpOut::Chunk(chunk(json!({"tool_calls": [c]}), Value::Null)),
                            )
                            .await
                            {
                                break 'request;
                            }
                        }
                    }
                }
                Out::Done {
                    finish: f,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    stop_sequence,
                    calls: n,
                    rescued: r,
                    refused: rf,
                    draft_proposed,
                    draft_accepted,
                    cancelled,
                } => {
                    round = Some(RoundDone {
                        finish: f,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        stop_sequence,
                        calls: n,
                        rescued: r,
                        refused: rf,
                        draft_proposed,
                        draft_accepted,
                        cancelled,
                    });
                }
                Out::Failed(m) => failed = Some(m),
            }
        }
        let Some(round) = round else {
            let m = failed.unwrap_or_else(|| "the engine ended without a result".to_owned());
            metrics.monitor_http(monitor, 503, &ApiError::server(m.clone()).body());
            let _ = mcp_send(&tx, &cancel, McpOut::Error(m)).await;
            error = true;
            finish = "error";
            break;
        };
        total_completion += round.completion_tokens;
        last_prompt = round.prompt_tokens;
        last_cached = round.cached_tokens;
        sum_cached += round.cached_tokens;
        first_cached.get_or_insert(round.cached_tokens);
        sum_drafts.0 += round.draft_proposed;
        sum_drafts.1 += round.draft_accepted;
        tool_calls += round.calls;
        rescued += round.rescued;
        refused += round.refused;

        let mcp_calls: Vec<&McpRoundCall> = calls
            .iter()
            .filter(|c| offered.contains(&c.name) && c.complete)
            .collect();
        let own_done = calls
            .iter()
            .filter(|c| !offered.contains(&c.name) && c.complete)
            .count();
        let engine_stop = !round.cancelled && round.finish != "length";
        let mut run_them = !mcp_calls.is_empty() && own_done == 0 && engine_stop;
        if run_them && rounds >= rounds_limit {
            let ev = json!({"event": "limit", "max_rounds": rounds_limit});
            if !mcp_send(&tx, &cancel, McpOut::Chunk(mcp_chunk(ev))).await {
                break 'request;
            }
            run_them = false;
        }
        if !run_them {
            // announced, never run: close them in the client's view (spec S12g-R015 step 4)
            for c in &mcp_calls {
                let cid = c.id.clone().unwrap_or_else(&call_id);
                let ev = json!({"event": "result", "id": cid, "ok": false, "skipped": true,
                    "text": "not run", "chars": 0, "truncated": false, "ms": 0});
                if !mcp_send(&tx, &cancel, McpOut::Chunk(mcp_chunk(ev))).await {
                    break 'request;
                }
            }
            finish = mcp_finish(&round, own_started, own_completed, stream);
            break;
        }
        rounds += 1;
        let mut results: Vec<String> = Vec::with_capacity(mcp_calls.len());
        for c in &mcp_calls {
            let cid = c.id.clone().unwrap_or_else(&call_id);
            let (server, tool) = routes.get(&c.name).map_or(
                (Value::Null, Value::String(c.name.clone())),
                |(server, tool)| (json!(server), json!(tool)),
            );
            let ev = json!({"event": "call", "id": cid, "name": c.name, "server": server, "tool": tool,
                "arguments": c.arguments, "round": rounds});
            if !mcp_send(&tx, &cancel, McpOut::Chunk(mcp_chunk(ev))).await {
                break 'request;
            }
            match hub
                .call(&c.name, c.arguments.clone(), Some(cancel.as_ref()))
                .await
            {
                Ok(r) => {
                    metrics.mcp_call(r.server.as_deref().unwrap_or("unknown"), !r.is_error);
                    let ev = json!({"event": "result", "id": cid, "ok": !r.is_error, "text": r.text,
                        "chars": r.chars, "truncated": r.truncated, "ms": r.ms});
                    results.push(r.text);
                    if !mcp_send(&tx, &cancel, McpOut::Chunk(mcp_chunk(ev))).await {
                        break 'request;
                    }
                }
                // only cancellation comes back as an error (spec S12g-R013/R018): no result, end the loop
                Err(_) => break,
            }
        }
        if cancel.load(Ordering::Relaxed) || results.len() < mcp_calls.len() {
            finish = "stop"; // a cancel maps to stop (spec S12g-R018)
            break;
        }
        let mut next = next_req;
        append_round(
            &mut next.messages,
            &content,
            &reasoning,
            &mcp_calls,
            &results,
        );
        let engine_for_prepare = Arc::clone(&engine);
        let fit = state.config.fit_max_tokens;
        prepared = match tokio::task::block_in_place(|| {
            prepare_request(engine_for_prepare.as_ref(), fit, next)
        }) {
            Ok(p) => p,
            Err(e) => {
                metrics.monitor_http(monitor, e.status.as_u16(), &e.body());
                let _ = mcp_send(&tx, &cancel, McpOut::Error(e.message.clone())).await;
                error = true;
                finish = "error";
                break;
            }
        };
    }
    metrics.drafts(mid, sum_drafts.0, sum_drafts.1);
    metrics.extras(
        mid,
        metrics::Extras {
            reused: sum_cached,
            first_reused: first_cached,
            tool_calls,
            rescued,
            refused,
            forced: false,
        },
    );
    if !error && !tx.is_closed() {
        let mut last = chunk(json!({}), json!(finish));
        last["usage"] = json!({"prompt_tokens": last_prompt, "completion_tokens": total_completion,
            "total_tokens": last_prompt + total_completion,
            "prompt_tokens_details": {"cached_tokens": last_cached}});
        let _ = mcp_send(&tx, &cancel, McpOut::Chunk(last)).await;
    }
    let outcome = if error {
        metrics::Outcome::Error
    } else if tx.is_closed() {
        metrics::Outcome::Disconnected
    } else {
        metrics::Outcome::Completed
    };
    metrics.set_load_info(engine.load_info());
    metrics.end(mid, finish, total_completion, outcome);
    metrics.monitor_usage(monitor, last_prompt, total_completion, last_cached);
    metrics.monitor_finish(monitor, outcome.as_str());
}

fn async_stream_events(
    rx: mpsc::Receiver<Out>,
    chunk: impl Fn(Value, Value) -> Value + Send + 'static,
    mut call_id: impl FnMut() -> String + Send + 'static,
) -> impl futures_util::Stream<Item = Result<Event, Infallible>> {
    let mut n_calls = 0usize;
    // a streamed call (spec S12d-R012) was announced and its pieces sent: its final Call sends nothing more
    let mut open = false;
    let first = chunk(json!({"role": "assistant", "content": ""}), Value::Null);
    let head = tokio_stream::once(Ok(Event::default().data(first.to_string())));
    let body = ReceiverStream::new(rx).flat_map(move |o| {
        let events: Vec<Result<Event, Infallible>> = match o {
            Out::CallStart { name } => {
                open = true;
                let c = json!({"index": n_calls, "id": call_id(), "type": "function", "function": {"name": name, "arguments": ""}});
                n_calls += 1;
                vec![Ok(Event::default().data(chunk(json!({"tool_calls": [c]}), Value::Null).to_string()))]
            }
            Out::Args(text) => {
                let c = json!({"index": n_calls.saturating_sub(1), "function": {"arguments": text}});
                vec![Ok(Event::default().data(chunk(json!({"tool_calls": [c]}), Value::Null).to_string()))]
            }
            Out::Call { .. } if std::mem::take(&mut open) => Vec::new(),
            Out::Call {
                name, arguments, ..
            } => {
                let c = call_json(n_calls, &call_id(), &name, &arguments);
                n_calls += 1;
                vec![Ok(Event::default().data(chunk(json!({"tool_calls": [c]}), Value::Null).to_string()))]
            }
            Out::Piece(Kind::Content, t) => vec![Ok(Event::default().data(chunk(json!({"content": t}), Value::Null).to_string()))],
            Out::Piece(Kind::Reasoning, t) => vec![Ok(Event::default().data(chunk(json!({"reasoning_content": t}), Value::Null).to_string()))],
            Out::Done { finish, prompt_tokens, completion_tokens, cached_tokens, .. } => {
                let mut last = chunk(json!({}), json!(finish));
                last["usage"] = json!({"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens, "prompt_tokens_details": {"cached_tokens": cached_tokens}});
                vec![Ok(Event::default().data(last.to_string())), Ok(Event::default().data("[DONE]"))]
            }
            Out::Failed(m) => vec![
                Ok(Event::default().data(json!({"error": {"type": "server_error", "message": m}}).to_string())),
                Ok(Event::default().data("[DONE]")),
            ],
        };
        tokio_stream::iter(events)
    });
    head.chain(body)
}

/// Serves `app` on `listener` until the process receives Ctrl-C or, on Unix, SIGTERM (what `strata stop` sends), so
/// the process returns normally and the log guard and the record writer flush.
///
/// # Errors
/// I/O errors from the listener.
pub async fn serve(listener: tokio::net::TcpListener, app: Router) -> std::io::Result<()> {
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
}

/// Resolves on Ctrl-C or (Unix) SIGTERM.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

fn new_msg_id(state: &AppState) -> String {
    format!("msg_{}", new_hex(state, 24))
}

/// `POST /v1/messages` (spec S12b).
async fn messages(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let mut body = body;
    let monitor = Monitor::begin(&s, "/v1/messages", &body);
    s.fill_defaults(&mut body, ApiKind::Anthropic);
    let engine = s.engine.clone();
    let prepared = match tokio::task::block_in_place(|| {
        anthropic::parse_messages_request(&body)
            .and_then(|r| prepare_request(engine.as_ref(), s.config.fit_max_tokens, r))
    }) {
        Ok(p) => p,
        Err(e) => {
            monitor.error(e.status.as_u16(), &e.body());
            return Err(e);
        }
    };
    let stream = prepared.req.stream;
    let prompt_tokens = prepared.ids.len();
    let mut enc = anthropic::Encoder::new(
        new_msg_id(&s),
        s.engine.model_name().to_owned(),
        prompt_tokens,
    );
    let ticket = Ticket::new(&s.metrics);
    let guard = s.fifo.clone().lock_owned().await;
    let rx = spawn_generation(
        engine,
        prepared,
        GenRun {
            guard: Some(guard),
            accounting: Accounting::Own(ticket),
            cancel: None,
            monitor: monitor.id(),
        },
        "/v1/messages",
        s.config.engine_silence,
        CallReading {
            recover: s.config.tool_call_recovery,
            // Anthropic has no buffered structured-output path, so the request's `stream` is the whole gate (R013)
            stream,
        },
    );
    let state = s.clone();
    let mut call_id = move || format!("call_{}", new_hex(&state, 24));
    let sse_event =
        |(name, data): (String, Value)| Event::default().event(name).data(data.to_string());
    if stream {
        let head = tokio_stream::once((enc.start(), true));
        let body = ReceiverStream::new(rx).flat_map(move |o| {
            let evs: Vec<((String, Value), bool)> = enc
                .push(o, &mut call_id)
                .into_iter()
                .map(|e| (e, false))
                .collect();
            tokio_stream::iter(evs)
        });
        let events = head
            .chain(body)
            .map(move |(e, _)| Ok::<Event, Infallible>(sse_event(e)));
        monitor.status(200);
        monitor.defuse();
        return Ok(Sse::new(events).keep_alive(keep_alive()).into_response());
    }
    let mut rx = rx;
    let mut events = vec![enc.start()];
    while let Some(o) = rx.recv().await {
        if let Out::Failed(m) = &o {
            return Err(ApiError::server(m.clone()));
        }
        events.extend(enc.push(o, &mut call_id));
    }
    let body = anthropic::fold_message(&events);
    monitor.http(200, &body);
    Ok(axum::Json(body).into_response())
}

/// `POST /v1/messages/count_tokens`: the prompt length the same request would send; the model does not run.
async fn count_tokens(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let mut body = body;
    s.fill_defaults(&mut body, ApiKind::Anthropic);
    let engine = s.engine.clone();
    let n = tokio::task::block_in_place(|| -> Result<usize, ApiError> {
        let mut req = anthropic::parse_messages_request(&body)?;
        req.max_new = None;
        Ok(
            prepare_request(engine.as_ref(), s.config.fit_max_tokens, req)?
                .ids
                .len(),
        )
    })?;
    Ok(axum::Json(json!({"input_tokens": n})).into_response())
}

fn wants_prometheus(headers: &HeaderMap, q: &std::collections::HashMap<String, String>) -> bool {
    let accept = headers
        .get("accept")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    q.get("format").is_some_and(|f| f == "prometheus")
        || accept.contains("openmetrics")
        || accept.contains("text/plain")
}

async fn metrics_endpoint(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if wants_prometheus(&headers, &q) {
        let hardware = s
            .hardware
            .as_ref()
            .map_or(Value::Null, hardware::Sampler::latest);
        s.metrics.set_load_info(s.engine.load_info());
        return Ok((
            [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
            s.metrics.prometheus_with(&hardware),
        )
            .into_response());
    }
    let mut body = s
        .metrics
        .json(q.get("requests").is_some_and(|v| v == "all"));
    if let Some(h) = &s.hardware {
        body["hardware"] = h.latest();
    }
    Ok(axum::Json(body).into_response())
}

/// `GET /api/requests[?id=N]`: the monitor records, newest first, or one in full (spec S15-R007). The whole route is
/// opt-in with `server.api_monitor`, like the page (upstream treats both as one feature); with it off, 404.
async fn api_requests(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if !s.config.api_monitor {
        return Err(ApiError::not_found());
    }
    match q.get("id") {
        None => Ok(axum::Json(json!({
            "requests": s.metrics.monitor_records(), "retention": metrics::RING, "persistent": false,
            "loaded": s.engine.is_loaded(), "auto_load": true,
        }))
        .into_response()),
        Some(id) => s.metrics.monitor_record(id).map_or_else(
            || {
                Err(ApiError {
                    status: axum::http::StatusCode::NOT_FOUND,
                    kind: "not_found_error",
                    message: "request no longer retained".into(),
                })
            },
            |r| Ok(axum::Json(r).into_response()),
        ),
    }
}

async fn status(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let mut v = s.metrics.status();
    // what the monitor page reads (spec S21-R012, upstream `/v1/status`)
    v["model"] = json!(s.engine.model_name());
    v["loaded"] = json!(s.engine.is_loaded());
    // every engine here can load on demand (`Engine::load`), upstream's `auto_load` signal
    v["auto_load"] = json!(true);
    Ok(axum::Json(v).into_response())
}

async fn slots(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let (busy, _) = s.metrics.busy();
    Ok(axum::Json(json!([{"id": 0, "n_ctx": s.engine.max_context(), "is_processing": busy, "n_prompt_tokens": s.metrics.last_prompt_tokens()}])).into_response())
}

async fn props(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if q.get("model").is_some_and(|m| m != s.engine.model_name()) {
        return Err(ApiError {
            status: axum::http::StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: "model not found".into(),
        });
    }
    let mut p = json!({
        "default_generation_settings": {"n_ctx": s.engine.max_context(), "params": {"temperature": 0.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": -1,
            "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_last_n": 0}, "n_predict": -1},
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

/// Which features the chat template renders, probed like llama.cpp's capability check (spec S12-R010).
fn template_caps(t: &strata_template::ChatTemplate) -> Value {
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

/// `GET/DELETE/POST /v1/responses/{id}`: this server stores nothing (spec S12c-R008).
async fn no_stored_responses() -> responses::RespError {
    responses::RespError {
        status: axum::http::StatusCode::NOT_FOUND,
        kind: "not_found_error",
        message: "this server keeps no responses (stateless): send the whole conversation in input"
            .into(),
        param: None,
        code: Some("not_found"),
    }
}

/// `POST /v1/responses` (spec S12c).
fn sse_event(e: &Value) -> Event {
    Event::default()
        .event(e["type"].as_str().unwrap_or("message"))
        .data(e.to_string())
}

/// A finished Responses result that did not run on the engine (spec S12c-R013): SSE or the final body.
/// The error body of a Responses error, as its handler renders it (spec S15-R007 monitor capture).
fn resp_error_body(e: &responses::RespError) -> Value {
    json!({"error": {"message": e.message, "type": e.kind, "param": e.param, "code": e.code}})
}

fn responses_ready(stream: bool, mut events: Vec<Value>) -> Result<Response, responses::RespError> {
    if stream {
        let events = events
            .into_iter()
            .map(move |e| Ok::<Event, Infallible>(sse_event(&e)));
        return Ok(Sse::new(tokio_stream::iter(events)).into_response());
    }
    let done = events
        .pop()
        .ok_or_else(|| ApiError::server("the response has no events"))?;
    Ok(axum::Json(done["response"].clone()).into_response())
}

async fn responses(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, responses::RespError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let engine = s.engine.clone();
    let mut body = body;
    let monitor = Monitor::begin(&s, "/v1/responses", &body);
    s.fill_defaults(&mut body, ApiKind::Responses);
    let (mut chat, parsed) = match tokio::task::block_in_place(|| responses::parse_request(&body)) {
        Ok(v) => v,
        Err(e) => {
            monitor.error(e.status.as_u16(), &resp_error_body(&e));
            return Err(e);
        }
    };
    let stream = chat.stream;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut asm = responses::Assembler::new(
        format!("resp_{}", new_hex(&s, 24)),
        created,
        s.engine.model_name(),
        &parsed,
    );
    if s.config.codex_thread_titles && responses::is_thread_title(&body) {
        let text = json!({"title": responses::title_text(&body)}).to_string();
        // the synthetic answer records its status only (the guard finishes the record, spec S15-R007)
        monitor.status(200);
        if stream {
            monitor.defuse();
        }
        return responses_ready(stream, asm.thread_title(&text));
    }
    // spec S12c-R014: a Codex compaction request of a conversation whose last prompt was kept is rendered with those
    // tools; only the prompt is affected: the parser and the response keep the request's own tools.
    let own_tools = chat.tools.take();
    let kept = {
        let kept = match s.kept_prompt_tools.lock() {
            Ok(kept) => kept,
            Err(poisoned) => poisoned.into_inner(),
        };
        kept.prompt_tools(&body)
    };
    let reused = kept.is_some();
    let shown = kept.or_else(|| own_tools.clone());
    chat.tools = shown.clone();
    let mut prepared = match tokio::task::block_in_place(|| {
        let engine = engine.as_ref();
        let fit = s.config.fit_max_tokens;
        if !reused {
            return prepare_request(engine, fit, chat);
        }
        let mut as_sent = chat.clone();
        as_sent.tools = own_tools.clone();
        match prepare_request(engine, fit, chat) {
            // too long (or otherwise unrenderable) with the kept tools: the request as sent (spec S12c-R014 c)
            Err(_) => prepare_request(engine, fit, as_sent),
            ok => ok,
        }
    }) {
        Ok(p) => p,
        Err(e) => {
            let e: responses::RespError = e.into();
            monitor.error(e.status.as_u16(), &resp_error_body(&e));
            return Err(e);
        }
    };
    if reused {
        prepared.req.tools = own_tools;
    }
    {
        let mut kept = match s.kept_prompt_tools.lock() {
            Ok(kept) => kept,
            Err(poisoned) => poisoned.into_inner(),
        };
        kept.prompt_made(&body, shown.as_deref());
    }
    let format = prepared.req.format.clone();
    let ticket = Ticket::new(&s.metrics);
    let guard = s.fifo.clone().lock_owned().await;
    let mut rx = spawn_generation(
        engine,
        prepared,
        GenRun {
            guard: Some(guard),
            accounting: Accounting::Own(ticket),
            cancel: None,
            monitor: monitor.id(),
        },
        "/v1/responses",
        s.config.engine_silence,
        CallReading {
            recover: s.config.tool_call_recovery,
            // the buffered structured-output replay (S12e-R012) stays one-shot (R013)
            stream: stream && format.is_none(),
        },
    );
    let state = s.clone();
    let mut call_id = move || format!("call_{}", new_hex(&state, 24));
    if let Some(f) = format {
        // spec S12e-R012: buffer, validate, then replay the whole answer (or one failure)
        let mut outs = Vec::new();
        while let Some(o) = rx.recv().await {
            outs.push(o);
        }
        let called = outs.iter().any(|o| matches!(o, Out::Call { .. }));
        let content: String = outs
            .iter()
            .filter_map(|o| match o {
                Out::Piece(Kind::Content, t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        let finish = outs.iter().find_map(|o| match o {
            Out::Done { finish, .. } => Some(*finish),
            _ => None,
        });
        let failure = outs.iter().find_map(|o| match o {
            Out::Failed(m) => Some(m.clone()),
            _ => None,
        });
        let verdict = match (failure, finish) {
            (Some(m), _) => return Err(ApiError::server(m).into()),
            (None, None) => {
                return Err(ApiError::server("the engine ended without a result").into());
            }
            (None, Some(_)) if called => Ok(None),
            (None, Some(fin)) => f.validate(&content, fin).map(Some),
        };
        let mut replay = Vec::new();
        let mut events = asm.start();
        match verdict {
            Err(e) => events.extend(asm.fail("structured_output_failed", &e.message)),
            Ok(canonical) => {
                let mut placed = canonical.is_none();
                for o in outs {
                    match o {
                        Out::Piece(Kind::Content, _) => {
                            if let (false, Some(c)) = (placed, &canonical) {
                                replay.push(Out::Piece(Kind::Content, c.clone()));
                                placed = true;
                            }
                        }
                        other => replay.push(other),
                    }
                }
                for o in replay {
                    events.extend(asm.push(o, &mut call_id));
                }
            }
        }
        if stream {
            let events = events
                .into_iter()
                .map(move |e| Ok::<Event, Infallible>(sse_event(&e)));
            monitor.status(200);
            monitor.defuse();
            return Ok(Sse::new(tokio_stream::iter(events)).into_response());
        }
        let Some(done) = events.pop() else {
            let e: responses::RespError =
                ApiError::server("the engine ended without a result").into();
            monitor.error(e.status.as_u16(), &resp_error_body(&e));
            return Err(e);
        };
        if done["type"] == "response.failed" {
            let e = responses::RespError::structured(
                done["response"]["error"]["message"]
                    .as_str()
                    .unwrap_or_default(),
            );
            monitor.error(e.status.as_u16(), &resp_error_body(&e));
            return Err(e);
        }
        let body = done["response"].clone();
        monitor.http(200, &body);
        return Ok(axum::Json(body).into_response());
    }
    let sse = sse_event;
    if stream {
        let head = tokio_stream::iter(asm.start());
        let body = ReceiverStream::new(rx)
            .flat_map(move |o| tokio_stream::iter(asm.push(o, &mut call_id)));
        let events = head
            .chain(body)
            .map(move |e| Ok::<Event, Infallible>(sse(&e)));
        monitor.status(200);
        monitor.defuse();
        return Ok(Sse::new(events).keep_alive(keep_alive()).into_response());
    }
    let mut last = None;
    while let Some(o) = rx.recv().await {
        if let Out::Failed(m) = &o {
            return Err(ApiError::server(m.clone()).into());
        }
        last = asm.push(o, &mut call_id).pop().or(last);
    }
    let Some(done) = last else {
        let e: responses::RespError = ApiError::server("the engine ended without a result").into();
        monitor.error(e.status.as_u16(), &resp_error_body(&e));
        return Err(e);
    };
    let body = done["response"].clone();
    monitor.http(200, &body);
    Ok(axum::Json(body).into_response())
}

fn config_file(
    s: &AppState,
) -> Result<&Arc<std::sync::Mutex<strata_config::ConfigFile>>, ApiError> {
    s.config
        .config_file
        .as_ref()
        .ok_or_else(ApiError::not_found)
}

/// `GET /config`: the editable settings (spec S13-R004).
async fn config_view(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let f = config_file(&s)?
        .lock()
        .map_err(|_| ApiError::server("config lock poisoned"))?;
    Ok(axum::Json(f.view()).into_response())
}

/// `POST /config` with `{"set": {key: value-or-null}}`: validated whole, saved atomically, used from the next load.
async fn config_edit(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let set = body
        .get("set")
        .and_then(Value::as_object)
        .ok_or_else(|| ApiError::invalid(r#"send {"set": {"<key>": <value or null>, ...}}"#))?;
    let mut f = config_file(&s)?
        .lock()
        .map_err(|_| ApiError::server("config lock poisoned"))?;
    let changed = f.apply(set).map_err(|e| ApiError::invalid(e.to_string()))?;
    if !changed.is_empty() {
        f.save().map_err(|e| ApiError::server(e.to_string()))?;
    }
    let mut v = f.view();
    v["changed"] = json!(changed);
    Ok(axum::Json(v).into_response())
}

/// Which request shape the shared settings are filled into (spec S21-R010).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ApiKind {
    /// `/v1/chat/completions` (the MCP loop included).
    OpenAi,
    /// `/v1/messages` and `/v1/messages/count_tokens`.
    Anthropic,
    /// `/v1/responses`.
    Responses,
}

impl AppState {
    /// Fills the config's and the web app's shared sampling defaults into a request body (spec S13-R009, S21-R010):
    /// the request's own fields win (an explicit `null` is "not set"), then the shared settings, then the config.
    /// The max-tokens and reasoning-effort fills follow upstream's `with_shared` / `_responses_prepare`.
    fn fill_defaults(&self, body: &mut Value, api: ApiKind) {
        let shared = match self.shared.lock() {
            Ok(shared) => shared,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut sampling = self.config.sampling.clone();
        if let Some(v) = shared.get("temperature").and_then(Value::as_f64) {
            sampling.temperature = Some(v);
        }
        if let Some(v) = shared.get("top_p").and_then(Value::as_f64) {
            sampling.top_p = Some(v);
        }
        if let Some(v) = shared.get("top_k").and_then(Value::as_i64) {
            sampling.top_k = Some(v);
        }
        if let Some(v) = shared.get("seed").and_then(Value::as_u64) {
            sampling.seed = Some(v);
        }
        sampling.fill(body);
        let Some(o) = body.as_object_mut() else {
            return;
        };
        if let Some(max) = shared.get("max_tokens") {
            match api {
                ApiKind::Responses => {
                    if o.get("max_output_tokens").is_none_or(Value::is_null) {
                        o.insert("max_output_tokens".into(), max.clone());
                    }
                }
                ApiKind::OpenAi | ApiKind::Anthropic => {
                    let unset = |k: &str| {
                        o.get(k)
                            .is_none_or(|v| v.is_null() || v.as_i64() == Some(0))
                    };
                    if unset("max_tokens") && unset("max_completion_tokens") {
                        o.insert("max_tokens".into(), max.clone());
                    }
                }
            }
        }
        let Some(effort) = shared.get("reasoning_effort").cloned() else {
            return;
        };
        match api {
            ApiKind::OpenAi => {
                let clear = o.get("reasoning_effort").is_none_or(Value::is_null)
                    && o.get("reasoning").is_none_or(Value::is_null)
                    && o.get("chat_template_kwargs")
                        .and_then(Value::as_object)
                        .is_none_or(|k| {
                            !k.contains_key("enable_thinking")
                                && !k.contains_key("reasoning_effort")
                        });
                if clear {
                    o.insert("reasoning_effort".into(), effort);
                }
            }
            ApiKind::Anthropic => {
                if o.get("thinking").is_none_or(Value::is_null)
                    && o.get("output_config").is_none_or(Value::is_null)
                {
                    if effort == "none" {
                        o.insert("thinking".into(), json!({"type": "disabled"}));
                    } else {
                        o.insert("output_config".into(), json!({"effort": effort}));
                    }
                }
            }
            ApiKind::Responses => {
                let unset = match o.get("reasoning") {
                    None | Some(Value::Null) => true,
                    Some(Value::Object(r)) => r.get("effort").is_none_or(Value::is_null),
                    Some(_) => false,
                };
                if unset {
                    let mut reasoning = match o.get("reasoning").cloned() {
                        Some(Value::Object(r)) => r,
                        _ => serde_json::Map::new(),
                    };
                    reasoning.insert("effort".into(), effort);
                    o.insert("reasoning".into(), Value::Object(reasoning));
                }
            }
        }
    }
}

/// `GET /`: the chat page (spec S21-R002).
async fn index_page() -> Response {
    serve_asset(webapp::INDEX, None)
}

/// `GET /api-monitor`: the monitor page, only when `server.api_monitor` is on (spec S21-R005).
async fn monitor_page(State(s): State<Shared>) -> Response {
    if !s.config.api_monitor {
        return ApiError::not_found().into_response();
    }
    serve_asset(webapp::MONITOR, None)
}

/// `GET /web/{name}`: the page's styles, scripts and icon sprite (spec S21-R003).
async fn web_asset(axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    match webapp::web_file(&name) {
        Some(f) => serve_asset(f, Some("no-cache")),
        None => ApiError::not_found().into_response(),
    }
}

/// `GET /fonts/{name}`: the Outfit font files (spec S21-R004).
async fn font_asset(axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    match webapp::font_file(&name) {
        Some(f) => serve_asset(f, Some("max-age=86400")),
        None => ApiError::not_found().into_response(),
    }
}

/// One embedded file as a response (spec S21): its exact bytes and content type, and `Cache-Control` when it has one.
fn serve_asset(f: webapp::File, cache: Option<&'static str>) -> Response {
    let mut res = Response::new(axum::body::Body::from(f.bytes));
    res.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static(f.content_type),
    );
    if let Some(cache) = cache {
        res.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static(cache),
        );
    }
    res
}

/// The body of both `/settings` endpoints (spec S21-R007).
fn shared_body(shared: &serde_json::Map<String, Value>) -> Value {
    json!({"shared": !shared.is_empty(), "defaults": shared})
}

/// `GET /settings`: the web app's sampling defaults shared with every client (spec S21-R007).
async fn settings_view(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let shared = s
        .shared
        .lock()
        .map_err(|_| ApiError::server("settings lock poisoned"))?;
    Ok(axum::Json(shared_body(&shared)).into_response())
}

/// `POST /settings` with `{"defaults": {...}}`; `{"defaults": null}` clears them (spec S21-R008).
async fn settings_edit(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let Some(defaults) = body.get("defaults") else {
        return Err(ApiError::invalid(
            r#"the body must be {"defaults": {...}} to set them, or {"defaults": null} to clear them"#,
        ));
    };
    let cleaned = webapp::clean_shared_defaults(defaults)?;
    let mut shared = s
        .shared
        .lock()
        .map_err(|_| ApiError::server("settings lock poisoned"))?;
    *shared = cleaned;
    Ok(axum::Json(shared_body(&shared)).into_response())
}

/// Whether a generation runs or waits (spec S13-R005: never unload then).
fn busy(s: &AppState) -> bool {
    let (running, queued) = s.metrics.busy();
    running || queued > 0 || s.fifo.try_lock().is_err()
}

/// Frees the model after `idle` without requests; stops when the server state is dropped.
fn spawn_idle_unloader(state: std::sync::Weak<AppState>, idle: std::time::Duration) {
    let tick = (idle / 4).clamp(
        std::time::Duration::from_millis(20),
        std::time::Duration::from_secs(5),
    );
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(tick);
            let Some(s) = state.upgrade() else { return };
            if s.engine.is_loaded() && s.metrics.idle_for() >= idle && !busy(&s) {
                s.engine.unload();
            }
        }
    });
}

/// `GET /mcp`: the hub's servers and tools (spec S12g-R019); with no hub exactly `{"servers": [], "tools": 0}`.
async fn mcp_status(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body = s
        .config
        .mcp
        .as_ref()
        .map_or_else(|| json!({"servers": [], "tools": 0}), |hub| hub.status());
    Ok(axum::Json(body).into_response())
}

/// `POST /v1/vram {reserve_mib}` (S08-R016, ADR 0018 slice 5a): resizes the expert cache to leave `reserve_mib` of VRAM
/// free. The reply is the table of `docs/VRAM_ELASTIC.md`; an engine without an expert cache answers 400 with its reason
/// and stays up. `null` is the reserve the engine started with (0 here: no reserve is kept).
async fn vram(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let reserve_mib = match body.get("reserve_mib") {
        None | Some(Value::Null) => 0u64,
        Some(Value::Number(n)) => {
            let Some(v) = n.as_u64() else {
                return Err(ApiError::invalid(
                    "reserve_mib must be a whole number of MiB, 0 or more",
                ));
            };
            v
        }
        Some(_) => {
            return Err(ApiError::invalid(
                "reserve_mib must be a whole number of MiB, 0 or more",
            ));
        }
    };
    let engine = s.engine.clone();
    let reply = tokio::task::spawn_blocking(move || engine.resize_expert_cache(reserve_mib))
        .await
        .map_err(|e| ApiError::server(e.to_string()))?;
    match reply {
        Ok(v) => Ok(axum::Json(v).into_response()),
        Err(message) => Err(ApiError::invalid(message)),
    }
}

/// `POST /load`: loads the model now.
async fn load_model(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let engine = s.engine.clone();
    tokio::task::spawn_blocking(move || engine.load())
        .await
        .map_err(|e| ApiError::server(e.to_string()))?
        .map_err(|e| ApiError::server(e.to_string()))?;
    Ok(axum::Json(json!({"status": "loaded"})).into_response())
}

/// `POST /unload`: frees the model; 409 `model_busy` while a request runs or waits.
async fn unload_model(State(s): State<Shared>, headers: HeaderMap) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if busy(&s) {
        return Err(ApiError {
            status: axum::http::StatusCode::CONFLICT,
            kind: "model_busy",
            message: "a request is running or waiting; try again when it is done".into(),
        });
    }
    s.engine.unload();
    Ok(axum::Json(json!({"status": "unloaded"})).into_response())
}

fn forbidden(message: String) -> Response {
    ApiError {
        status: axum::http::StatusCode::FORBIDDEN,
        kind: "forbidden",
        message,
    }
    .into_response()
}

fn is_control(path: &str) -> bool {
    matches!(
        path,
        "/load" | "/unload" | "/v1/load" | "/v1/unload" | "/config" | "/settings"
    ) || path.starts_with("/slots")
}

/// Request guard (spec S12h-R006..R008): Host check, Origin and content-type rules, CORS.
/// The one place every request passes (S23-R007): the debug event carries the method, path, status and seconds to the
/// response head (a stream's body continues after it). Never headers, bodies, prompts or keys.
async fn guard(
    State(s): State<Shared>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let (method, path) = (req.method().clone(), req.uri().path().to_owned());
    let began = std::time::Instant::now();
    let metrics = s.metrics.clone();
    let res = guard_checks(State(s), req, next).await;
    metrics.http(&path, res.status().as_u16());
    tracing::debug!(target: "strata::http", %method, path, status = res.status().as_u16(),
        seconds = (began.elapsed().as_secs_f64() * 1e3).round() / 1e3, "http request");
    res
}

async fn guard_checks(
    State(s): State<Shared>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    use axum::http::{Method, StatusCode, header};
    let h = req.headers();
    let host = h
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let origin = h
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let ctype = h
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    let preflight_headers = h
        .get("access-control-request-headers")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let (method, path) = (req.method().clone(), req.uri().path().to_owned());
    let keyed = s.config.api_key.is_some();
    let cfg = &s.config;
    let any_host = cfg.allowed_hosts.iter().any(|x| x == "*");
    if !keyed && !security::host_allowed(host.as_deref(), &s.host_names, any_host) {
        return forbidden(format!(
            "The Host header {:?} is not a name this server answers to (protection against DNS rebinding). \
             List it in allowed_hosts, or set an api_key (requests with a key skip this check).",
            host.unwrap_or_default()
        ));
    }
    let origins: Vec<String> = cfg
        .cors_origins
        .iter()
        .chain(&cfg.trusted_origins)
        .cloned()
        .collect();
    let cors_listed = origin.as_deref().is_some_and(|o| {
        cfg.cors_origins
            .iter()
            .any(|c| c == "*" || c == o.trim_end_matches('/'))
    });
    if method == Method::OPTIONS && path.starts_with("/v1/") {
        let mut b = Response::builder().status(StatusCode::NO_CONTENT);
        if let (true, Some(o)) = (cors_listed, origin.as_deref()) {
            b = b
                .header("access-control-allow-origin", o)
                .header("vary", "Origin")
                .header("access-control-allow-methods", "GET, POST, OPTIONS")
                .header(
                    "access-control-allow-headers",
                    preflight_headers.unwrap_or_else(|| {
                        "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta".into()
                    }),
                )
                .header("access-control-max-age", "600");
        }
        return b.body(axum::body::Body::empty()).unwrap_or_default();
    }
    let control = method == Method::POST && is_control(&path);
    let api = method == Method::POST && path.starts_with("/v1/") && !control;
    if (control || api)
        && !keyed
        && let Some(o) = origin.as_deref()
        && !security::origin_allowed(o, host.as_deref(), &s.host_names, &origins)
    {
        return forbidden(format!(
            "Pages from {o:?} may not use this server without an API key. Set an api_key, or list the origin in cors_origins."
        ));
    }
    let json_needed = control || (api && !keyed && origin.is_some());
    if json_needed && !ctype.starts_with("application/json") {
        return ApiError {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            kind: "invalid_request_error",
            message: "send the request body as application/json".into(),
        }
        .into_response();
    }
    let mut res = next.run(req).await;
    if let (true, Some(o), true) = (cors_listed, origin.as_deref(), path.starts_with("/v1/"))
        && let Ok(v) = o.parse()
    {
        res.headers_mut().insert("access-control-allow-origin", v);
        res.headers_mut()
            .insert("vary", axum::http::HeaderValue::from_static("Origin"));
    }
    res
}

fn slot_error(status: axum::http::StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        axum::Json(
            json!({"error": {"code": status.as_u16(), "message": message.into(), "type": kind}}),
        ),
    )
        .into_response()
}

/// `POST /slots/{id}?action=save|restore` (spec S12f).
async fn slot_action(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    use axum::http::StatusCode;
    authorized(&headers, &s)?;
    let Some(dir) = s.config.slot_save_path.clone() else {
        return Ok(slot_error(
            StatusCode::NOT_IMPLEMENTED,
            "slot save/restore is disabled (set server.slot_save_path in the config)",
        ));
    };
    if id != "0" {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            "this server has one slot: 0",
        ));
    }
    let action = q.get("action").map_or("", String::as_str);
    if action != "save" && action != "restore" {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            "action must be save or restore",
        ));
    }
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let Some(name) = body.get("filename").and_then(Value::as_str) else {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            "filename must be a non-empty string",
        ));
    };
    if let Some(why) = slots::filename_problem(name) {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            format!("filename {why}"),
        ));
    }
    let path = dir.join(name);
    if action == "restore" {
        match std::fs::symlink_metadata(&path) {
            Ok(m) if m.is_file() => {}
            _ => {
                return Ok(slot_error(
                    StatusCode::NOT_FOUND,
                    format!("no saved session named {name}"),
                ));
            }
        }
    } else if let Err(e) = std::fs::create_dir_all(&dir) {
        return Ok(slot_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("cannot use the slot directory: {e}"),
        ));
    }
    // wait for a running request, like any other generation
    let ticket = Ticket::new(&s.metrics);
    let guard = s.fifo.clone().lock_owned().await;
    ticket.start_unobserved();
    let engine = s.engine.clone();
    let started = std::time::Instant::now();
    let save = action == "save";
    let res = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        if save {
            engine.slot_save(&path)
        } else {
            engine.slot_restore(&path)
        }
    })
    .await
    .map_err(|e| ApiError::server(e.to_string()))?;
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    s.metrics
        .slot_op(save, res.is_ok(), res.as_ref().map_or(0, |i| i.tokens));
    Ok(match res {
        Ok(info) if save => axum::Json(json!({"id_slot": 0, "filename": name, "n_saved": info.tokens, "n_written": info.bytes, "timings": {"save_ms": ms}})).into_response(),
        Ok(info) => axum::Json(json!({"id_slot": 0, "filename": name, "n_restored": info.tokens, "n_read": info.bytes, "timings": {"restore_ms": ms}})).into_response(),
        Err(engine::SlotFail::Unsupported(m)) => slot_error(StatusCode::NOT_IMPLEMENTED, m),
        Err(engine::SlotFail::Refused(m)) => slot_error(StatusCode::BAD_REQUEST, m),
        Err(engine::SlotFail::Failed(m)) => slot_error(StatusCode::SERVICE_UNAVAILABLE, m),
    })
}
