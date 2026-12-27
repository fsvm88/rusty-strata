use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::engine::Engine;
use crate::error::ApiError;

use crate::generation::{CancelOnDrop, Monitor, Ticket};
use crate::mcp;
use crate::mcp_loop::run_mcp_loop;
use crate::metrics;
use crate::prepare::Prepared;
use crate::security;
use crate::state::{AppState, Shared, new_id};
use crate::stream::keep_alive;

/// Why the MCP opt-in's own-page rule refused a request (spec S12g-R020).
pub(crate) enum McpRefused {
    /// The body is not `application/json`.
    NotJson,
    /// A foreign `Origin` (not the request's `Host`, not a `trusted_origins` entry).
    ForeignOrigin,
}

impl McpRefused {
    /// The HTTP status this refusal answers with.
    pub(crate) fn status(&self) -> u16 {
        match self {
            Self::NotJson => axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE.as_u16(),
            Self::ForeignOrigin => axum::http::StatusCode::FORBIDDEN.as_u16(),
        }
    }

    /// The refusal's message.
    pub(crate) fn message(&self) -> &'static str {
        match self {
            Self::NotJson => "send application/json",
            Self::ForeignOrigin => {
                "MCP tools can be used only from Strata's own page (or an origin in the config's trusted_origins)"
            }
        }
    }

    /// The refusal in R020's shape.
    pub(crate) fn response(self) -> Response {
        (
            axum::http::StatusCode::from_u16(self.status())
                .unwrap_or(axum::http::StatusCode::FORBIDDEN),
            axum::Json(json!({"error": {"message": self.message()}})),
        )
            .into_response()
    }
}

/// The MCP opt-in's own-page rule (spec S12g-R020): JSON, and no foreign `Origin`. `cors_origins` and S12h's loopback
/// leniency open nothing here.
pub(crate) fn mcp_own_page(headers: &HeaderMap, s: &AppState) -> Result<(), McpRefused> {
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

/// One value the MCP loop sends to the response side (spec S12g-R014).
pub(crate) enum McpOut {
    /// One OpenAI chunk.
    Chunk(Value),
    /// The generation or a re-prepare failed; the response side renders it as a server error.
    Error(String),
}

/// Sends one value; a closed receiver (the client went away) sets the request's cancel flag (spec S12g-R018).
pub(crate) async fn mcp_send(tx: &mpsc::Sender<McpOut>, cancel: &AtomicBool, o: McpOut) -> bool {
    if tx.send(o).await.is_ok() {
        true
    } else {
        cancel.store(true, Ordering::Relaxed);
        false
    }
}

/// One `Out::Call` of a generation read by the MCP loop (spec S12g-R015/R017).
pub(crate) struct McpRoundCall {
    /// Function name (an offered MCP route, or one of the request's own tools).
    pub(crate) name: String,
    /// Parsed arguments (the object the parser produced).
    pub(crate) arguments: Value,
    /// Whether the call's block closed; a cut call gets no `call`/`result` and never runs (R017).
    pub(crate) complete: bool,
    /// The `call_<24 hex>` id announced by a `start` event; a rescued call has none yet.
    pub(crate) id: Option<String>,
}

/// The end of one generation inside the MCP loop.
pub(crate) struct RoundDone {
    pub(crate) finish: &'static str,
    pub(crate) prompt_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) stop_sequence: Option<String>,
    // no `calls`: the loop counts the calls it delivers to the client from `McpRoundCall`s (an MCP call is not one)
    pub(crate) rescued: usize,
    pub(crate) refused: usize,
    pub(crate) draft_proposed: usize,
    pub(crate) draft_accepted: usize,
    pub(crate) cancelled: bool,
}

/// What the MCP loop needs for one request: one FIFO slot and one metrics record over all its generations.
pub(crate) struct McpRun {
    pub(crate) state: Shared,
    pub(crate) engine: Arc<dyn Engine>,
    pub(crate) hub: Arc<mcp::Hub>,
    pub(crate) extras: Vec<mcp::McpTool>,
    pub(crate) guard: tokio::sync::OwnedMutexGuard<()>,
    pub(crate) metrics: Arc<metrics::Metrics>,
    pub(crate) mid: u64,
    /// The request's monitor record (spec S15-R007); 0 when the monitor is off.
    pub(crate) monitor: u64,
    pub(crate) tx: mpsc::Sender<McpOut>,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) id: String,
    pub(crate) created: u64,
}

/// The client-facing finish after a generation (spec S12g-R015/R017, upstream `openai_chunks`): MCP calls never make a
/// `tool_calls`; the generator's `tool_calls` stands only when every own call of the turn closed, and a stop string
/// keeps `stop`.
pub(crate) fn mcp_finish(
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

/// What the loop does after a generation (spec S12g-R015/R017).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoundStep {
    /// Run the generation's completed MCP calls and generate again.
    Run,
    /// As [`Self::Finish`], and say that the round limit is why.
    Limit,
    /// End the reply; the completed MCP calls are closed as skipped.
    Finish,
}

/// Decides the step from the generation's completed calls: `mcp` calls of offered MCP tools, `own` calls of the client's own
/// tools. An own call goes to the client, which has to answer it, so no MCP call beside it runs.
pub(crate) fn round_step(
    mcp: usize,
    own: usize,
    round: &RoundDone,
    rounds: usize,
    limit: usize,
) -> RoundStep {
    if mcp == 0 || own > 0 || round.cancelled || round.finish == "length" {
        RoundStep::Finish
    } else if rounds >= limit {
        RoundStep::Limit
    } else {
        RoundStep::Run
    }
}

/// Appends one executed round to the conversation (spec S12g-R016).
pub(crate) fn append_round(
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

/// The MCP chat path (spec S12g-R014..R018): the hub's tools were offered next to the request's own; the loop reads a
/// generation, executes the completed MCP calls, appends them to the conversation and generates again, up to
/// `max_rounds`. One request, several generations: the FIFO slot and the metrics record stay for the whole loop.
pub(crate) async fn chat_completions_mcp(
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

#[cfg(test)]
mod tests {
    use super::*;

    // covers S12g-R015 S12g-R017
    #[test]
    fn a_round_runs_only_completed_mcp_calls_without_an_own_call() {
        let done = |finish, cancelled| RoundDone {
            finish,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            stop_sequence: None,
            rescued: 0,
            refused: 0,
            draft_proposed: 0,
            draft_accepted: 0,
            cancelled,
        };
        let ok = done("tool_calls", false);
        for (mcp, own, round, rounds, step) in [
            (1, 0, &ok, 0, RoundStep::Run),
            (2, 0, &ok, 1, RoundStep::Run),
            (1, 0, &ok, 2, RoundStep::Limit),
            (1, 1, &ok, 0, RoundStep::Finish),
            // the limit is not the reason when the own call already ends the reply
            (1, 1, &ok, 2, RoundStep::Finish),
            (0, 0, &ok, 0, RoundStep::Finish),
            (0, 1, &ok, 0, RoundStep::Finish),
            (1, 0, &done("length", false), 0, RoundStep::Finish),
            (1, 0, &done("tool_calls", true), 0, RoundStep::Finish),
        ] {
            assert_eq!(
                round_step(mcp, own, round, rounds, 2),
                step,
                "{mcp} {own} {rounds}"
            );
        }
    }
}
