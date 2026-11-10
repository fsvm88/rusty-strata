use std::convert::Infallible;

use axum::response::sse::{Event, KeepAlive};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::think::Kind;

use crate::generation::{Out, call_json};

/// The keep-alive comment sent while the prompt is read (spec S12-R015).
pub(crate) fn keep_alive() -> KeepAlive {
    KeepAlive::new()
        .interval(std::time::Duration::from_secs(15))
        .text("keep-alive")
}

pub(crate) fn async_stream_events(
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

/// `POST /v1/responses` (spec S12c).
pub(crate) fn sse_event(e: &Value) -> Event {
    Event::default()
        .event(e["type"].as_str().unwrap_or("message"))
        .data(e.to_string())
}
