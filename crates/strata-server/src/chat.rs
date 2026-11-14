use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::openai::parse_chat_request;
use crate::think::Kind;

use crate::auth::authorized;
use crate::chat_mcp::{chat_completions_mcp, mcp_own_page};
use crate::generation::{
    Accounting, CallReading, CancelOnDrop, GenRun, Monitor, Out, Ticket, call_json,
    spawn_generation,
};
use crate::mcp;
use crate::prepare::{prepare, prepare_request};
use crate::state::{ApiKind, Shared, new_hex, new_id};
use crate::stream::{async_stream_events, keep_alive};

pub(crate) async fn chat_completions(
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
            // record the security refusal in the monitor, like every other error path
            monitor.error(
                refusal.status(),
                &json!({"error": {"message": refusal.message()}}),
            );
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
                prepare_request(engine.as_ref(), s.config.fit_max_tokens, req, true)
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
    // the client's disconnect must stop the prompt read too, not only the next token write (S12-R016)
    let cancel = Arc::new(AtomicBool::new(false));
    let mut rx = spawn_generation(
        engine,
        prepared,
        GenRun {
            guard: Some(guard),
            accounting: Accounting::Own(ticket),
            cancel: Some(cancel.clone()),
            monitor: monitor.id(),
            defer_success: format.is_some(),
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
        // the guard rides in the event stream: dropping the SSE body (the client went away) sets the cancel flag
        let gone = CancelOnDrop(cancel.clone());
        let events =
            async_stream_events(rx, chunk, move || format!("call_{}", new_hex(&state, 24))).map(
                move |ev| {
                    let _ = &gone;
                    ev
                },
            );
        monitor.status(200);
        monitor.defuse();
        if let Some(progress) = progress {
            return Ok(Sse::new(futures_util::stream::select(events, progress))
                .keep_alive(keep_alive())
                .into_response());
        }
        return Ok(Sse::new(events).keep_alive(keep_alive()).into_response());
    }
    // the buffered path: a dropped handler future (the client went away) sets the flag
    let _gone = CancelOnDrop(cancel);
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
                mid,
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ..
            } => last = Some((mid, finish, prompt_tokens, completion_tokens, cached_tokens)),
            Out::Failed(m) => return Err(ApiError::server(m)),
        }
    }
    let Some((mid, finish, pt, ct, cached)) = last else {
        let e = ApiError::server("the engine ended without a result");
        monitor.error(e.status.as_u16(), &e.body());
        return Err(e);
    };
    let verdict = format.as_ref().map(|f| f.validate(&content, finish));
    // a structured request was not counted at the end of the generation: the handler decides now that it has seen the
    // whole answer (a validation failure is an error, not a success, and the request-log outcome says so). The guard
    // resolves an abandoned handler (client disconnect) as an error.
    let mut deferred = format
        .is_some()
        .then(|| crate::metrics::DeferredOutcome::new(s.metrics.clone(), mid));
    if let Some(guard) = deferred.take() {
        guard.resolve(verdict.as_ref().is_none_or(Result::is_ok));
    }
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
