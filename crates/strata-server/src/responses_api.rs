use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_stream::wrappers::ReceiverStream;

use crate::error::ApiError;
use crate::think::Kind;

use crate::auth::authorized;
use crate::generation::{
    Accounting, CallReading, CancelOnDrop, GenRun, Monitor, Out, Ticket, spawn_generation,
};
use crate::prepare::prepare_request;
pub(crate) use crate::responses;
use crate::state::{ApiKind, Shared, new_hex};
use crate::stream::{keep_alive, sse_event};

/// `GET/DELETE/POST /v1/responses/{id}`: this server stores nothing (spec S12c-R008).
pub(crate) async fn no_stored_responses() -> responses::RespError {
    responses::RespError {
        status: axum::http::StatusCode::NOT_FOUND,
        kind: "not_found_error",
        message: "this server keeps no responses (stateless): send the whole conversation in input"
            .into(),
        param: None,
        code: Some("not_found"),
    }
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

pub(crate) async fn responses(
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
        // The synthetic answer records its status only, and there is no generation worker to finish the record: the
        // guard's drop does it (spec S15-R007). Defusing it here would leave the record `queued` forever.
        monitor.status(200);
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
            return prepare_request(engine, fit, chat, true);
        }
        let mut as_sent = chat.clone();
        as_sent.tools = own_tools.clone();
        match prepare_request(engine, fit, chat, true) {
            // too long (or otherwise unrenderable) with the kept tools: the request as sent (spec S12c-R014 c)
            Err(_) => prepare_request(engine, fit, as_sent, true),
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
    // a call-shaped block is only a tool call when the request declared tools; without them the parser still reads
    // one (it takes an empty schema map), and the structured-output check must not be skipped for it
    let declared_tools = prepared.req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let ticket = Ticket::new(&s.metrics);
    let guard = s.fifo.clone().lock_owned().await;
    // a client that goes away stops the prompt read too, not only the next write (S12-R016)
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
        let _gone = CancelOnDrop(cancel.clone());
        let mut outs = Vec::new();
        while let Some(o) = rx.recv().await {
            outs.push(o);
        }
        let called = declared_tools && outs.iter().any(|o| matches!(o, Out::Call { .. }));
        let mid = outs.iter().find_map(|o| match o {
            Out::Done { mid, .. } => Some(*mid),
            _ => None,
        });
        // resolved below (the drop guard records an abandoned handler as an error)
        let mut deferred =
            mid.map(|id| crate::metrics::DeferredOutcome::new(s.metrics.clone(), id));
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
            (Some(m), _) if stream => {
                // a `stream: true` client that already parses SSE gets the same `response.failed` frame as a
                // validation failure, not a JSON 503 from a stream that never started
                let e: responses::RespError = ApiError::server(m).into();
                let mut events = asm.start();
                events.extend(asm.fail("server_error", &e.message));
                let events = events
                    .into_iter()
                    .map(move |ev| Ok::<Event, Infallible>(sse_event(&ev)));
                monitor.http(200, &resp_error_body(&e));
                return Ok(Sse::new(tokio_stream::iter(events)).into_response());
            }
            (Some(m), _) => return Err(ApiError::server(m).into()),
            (None, None) => {
                return Err(ApiError::server("the engine ended without a result").into());
            }
            (None, Some(_)) if called => Ok(None),
            (None, Some(fin)) => f.validate(&content, fin).map(Some),
        };
        let mut replay = Vec::new();
        let mut events = asm.start();
        let mut structured_error = None;
        match verdict {
            Err(e) => {
                // the worker deferred the success: this validation failure is the request's outcome
                if let Some(guard) = deferred.take() {
                    guard.resolve(false);
                }
                events.extend(asm.fail("structured_output_failed", &e.message));
                structured_error = Some(e);
            }
            Ok(canonical) => {
                if let Some(guard) = deferred.take() {
                    guard.resolve(true);
                }
                let mut placed = false;
                for o in outs {
                    match o {
                        Out::Piece(Kind::Content, _) => match &canonical {
                            // a validated object replaces the model's text, once
                            Some(c) if !placed => {
                                replay.push(Out::Piece(Kind::Content, c.clone()));
                                placed = true;
                            }
                            Some(_) => {}
                            // no canonical form (a tool-calling turn): the model's text is still part of the answer
                            None => replay.push(o),
                        },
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
            if let Some(e) = structured_error {
                // the worker already finished the record as completed, before this handler could validate the
                // buffered answer: set the error body and let `Monitor::drop` finish it as `error` (leaving it
                // armed). `defuse` would keep the stale "completed" state and the success counter (S12e-R012).
                monitor.http(200, &e.body());
            } else {
                monitor.status(200);
                monitor.defuse();
            }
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
        // a worker that died without a `Done` (a panic outside the two catch_unwind blocks) leaves a bare
        // `output_text.delta` as the last event: answering `200 null` would hide the failure
        if done["response"].is_null() {
            let e: responses::RespError =
                ApiError::server("the engine ended without a result").into();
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
        let gone = CancelOnDrop(cancel.clone());
        let body = ReceiverStream::new(rx).flat_map(move |o| {
            let _ = &gone;
            tokio_stream::iter(asm.push(o, &mut call_id))
        });
        let events = head
            .chain(body)
            .map(move |e| Ok::<Event, Infallible>(sse(&e)));
        monitor.status(200);
        monitor.defuse();
        return Ok(Sse::new(events).keep_alive(keep_alive()).into_response());
    }
    // the buffered path: a dropped handler future (the client went away) sets the flag
    let _gone = CancelOnDrop(cancel);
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
    // the same guard as the structured path: a worker that died without a `Done` can leave a bare
    // `output_text.delta` as the last event, and `200 null` would hide the failure
    if done["response"].is_null() {
        let e: responses::RespError = ApiError::server("the engine ended without a result").into();
        monitor.error(e.status.as_u16(), &resp_error_body(&e));
        return Err(e);
    }
    let body = done["response"].clone();
    monitor.http(200, &body);
    Ok(axum::Json(body).into_response())
}
