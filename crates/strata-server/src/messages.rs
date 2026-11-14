use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_stream::wrappers::ReceiverStream;

use crate::error::ApiError;

use crate::anthropic;
use crate::auth::authorized;
use crate::generation::{
    Accounting, CallReading, CancelOnDrop, GenRun, Monitor, Out, Ticket, spawn_generation,
};
use crate::prepare::prepare_request;
use crate::state::{ApiKind, Shared, new_hex, new_msg_id};
use crate::stream::keep_alive;

/// `POST /v1/messages` (spec S12b).
pub(crate) async fn messages(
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
            .and_then(|r| prepare_request(engine.as_ref(), s.config.fit_max_tokens, r, true))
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
    // a client that goes away stops the prompt read too, not only the next write (S12-R016)
    let cancel = Arc::new(AtomicBool::new(false));
    let rx = spawn_generation(
        engine,
        prepared,
        GenRun {
            guard: Some(guard),
            accounting: Accounting::Own(ticket),
            cancel: Some(cancel.clone()),
            monitor: monitor.id(),
            defer_success: false,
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
        // the guard rides in the event stream: dropping the SSE body (the client went away) cancels the generation
        let gone = CancelOnDrop(cancel.clone());
        let body = ReceiverStream::new(rx).flat_map(move |o| {
            let _ = &gone;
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
    // the buffered path: a dropped handler future (the client went away) sets the flag
    let _gone = CancelOnDrop(cancel);
    let mut rx = rx;
    let mut events = vec![enc.start()];
    let mut finished = false;
    while let Some(o) = rx.recv().await {
        match &o {
            Out::Failed(m) => return Err(ApiError::server(m.clone())),
            Out::Done { .. } => finished = true,
            _ => {}
        }
        events.extend(enc.push(o, &mut call_id));
    }
    if !finished {
        // the worker ended without `Done` or `Failed` (a panic outside the catch_unwind regions): answering 200 with
        // an empty message used to hide it; the siblings answer 503 for the same state
        return Err(ApiError::server(
            "the worker ended before the reply was finished",
        ));
    }
    let body = anthropic::fold_message(&events);
    monitor.http(200, &body);
    Ok(axum::Json(body).into_response())
}

/// `POST /v1/messages/count_tokens`: the prompt length the same request would send; the model does not run.
pub(crate) async fn count_tokens(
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
            prepare_request(engine.as_ref(), s.config.fit_max_tokens, req, false)?
                .ids
                .len(),
        )
    })?;
    Ok(axum::Json(json!({"input_tokens": n})).into_response())
}
