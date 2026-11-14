use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::engine::{Engine, EngineError, Finish, GenRequest};
use crate::error::ApiError;
use crate::stop::StopMatcher;
use crate::think::{Kind, ThinkSplitter};
use crate::toolcall::{ReasonCalls, ReasonEvent, ToolEvent, ToolParser};

use crate::metrics;
use crate::prepare::Prepared;
use crate::reply;
use crate::state::AppState;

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
        /// The metrics request id (for a handler that must confirm or reclassify the outcome after validation).
        mid: u64,
        finish: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        stop_sequence: Option<String>,
        /// Calls rescued from the reasoning.
        rescued: usize,
        /// Declared calls kept as reasoning text.
        refused: usize,
        /// Draft tokens proposed and accepted (MTP).
        draft_proposed: usize,
        draft_accepted: usize,
        /// Tokens whose text was delivered as reasoning (`<think>`), for the Responses usage block (S12c).
        reasoning_tokens: usize,
        /// The engine stopped because the caller cancelled.
        cancelled: bool,
    },
    Failed(String),
}

/// Counts a request as queued until it runs; dropping it unrun (client gone while waiting) un-counts it.
pub(crate) struct Ticket {
    metrics: Arc<metrics::Metrics>,
    armed: bool,
    /// When the request joined the queue (the queue-wait histogram, S23-R011).
    queued_at: std::time::Instant,
}

impl Ticket {
    pub(crate) fn new(metrics: &Arc<metrics::Metrics>) -> Self {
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
    pub(crate) fn start(mut self) -> Arc<metrics::Metrics> {
        self.armed = false;
        self.metrics
            .queue_wait(self.queued_at.elapsed().as_secs_f64());
        self.metrics.clone()
    }

    /// Like [`Ticket::start`] for work that is not a generation request (slot operations): the wait is not observed,
    /// so `queue_wait_seconds` counts the same requests as `request_duration_seconds`. The queue count still has to
    /// come down: nothing else calls `begin` for this ticket, and a leaked count turns `busy()` true forever (an
    /// `/unload` then answers 409 and the idle unloader never runs).
    pub(crate) fn start_unobserved(mut self) {
        self.armed = false;
        self.metrics.dequeue();
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if self.armed {
            self.metrics.dequeue();
        }
    }
}

/// Sets a generation's cancel flag when the value is dropped. A handler holds one in its future (non-stream) or in the
/// stream it returns (stream): a client that goes away drops it, so prefill stops even before the first token is sent
/// (spec S12-R016). The MCP loop uses the same guard.
pub(crate) struct CancelOnDrop(pub(crate) Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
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
pub(crate) struct Monitor {
    metrics: Arc<metrics::Metrics>,
    id: u64,
    armed: bool,
}

impl Monitor {
    /// Starts the record of a request to `path`; id 0 when `server.api_monitor` is off (all calls are then no-ops).
    pub(crate) fn begin(s: &AppState, path: &str, body: &Value) -> Self {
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
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The answer's status and JSON body (spec S15-R007).
    pub(crate) fn http(&self, status: u16, body: &Value) {
        self.metrics.monitor_http(self.id, status, body);
    }

    /// An error answer, with the body the client gets.
    pub(crate) fn error(&self, status: u16, body: &Value) {
        self.metrics.monitor_http(self.id, status, body);
    }

    /// The status of a streamed answer (it records no body).
    pub(crate) fn status(&self, status: u16) {
        self.metrics.monitor_status(self.id, status);
    }

    /// Hands the record to the generation worker: it finishes it when the engine ends.
    pub(crate) fn defuse(mut self) {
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

/// How the tool parser reads a generation: `recover` is the config's `tool_call_recovery`; `stream` sends a call while
/// it is written (spec S12d-R012, R013): on the streaming paths only, never on a non-stream body.
#[derive(Clone, Copy)]
pub(crate) struct CallReading {
    pub(crate) recover: bool,
    pub(crate) stream: bool,
}

/// Who accounts for one generation (spec S12g: a request may run several generations under one record).
pub(crate) enum Accounting {
    /// The generation takes the queue ticket and records the request itself.
    Own(Ticket),
    /// The caller records one request over several generations (the MCP loop).
    Shared {
        metrics: Arc<metrics::Metrics>,
        id: u64,
    },
}

/// The FIFO slot, accounting and cancel flag of one generation.
pub(crate) struct GenRun {
    /// The FIFO slot this generation holds; the MCP loop holds one across all its rounds.
    pub(crate) guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    pub(crate) accounting: Accounting,
    /// A cancel flag shared with the caller; `None` makes a private one.
    pub(crate) cancel: Option<Arc<AtomicBool>>,
    /// The request's monitor record (spec S15-R007); 0 when the monitor is off.
    pub(crate) monitor: u64,
    /// The handler validates the answer after the worker ends (structured output): `end` must not count the request as
    /// a success or write its record before the handler calls [`crate::metrics::Metrics::reclassify`].
    pub(crate) defer_success: bool,
}

/// Runs the generation on a worker thread and streams processed pieces.
pub(crate) fn spawn_generation(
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
            defer_success,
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
        // A rescued call is held while the tool parser is inside a streamed call (S12d-R013): every encoder ends
        // the streamed call on the next `Out::Call`, so a foreign call between its `CallStart` and its `Call`
        // would close it mid-argument and then emit the real call a second time.
        let mut held: Vec<(String, Value)> = Vec::new();
        // one reasoning event (S12d-R014): reasoning text, or a call rescued from it (whole, at its settling)
        let reason_event = |ev: ReasonEvent,
                            held: &mut Vec<(String, Value)>,
                            in_call: bool,
                            calls: &mut usize| match ev {
            ReasonEvent::Reasoning(text) => send(Out::Piece(Kind::Reasoning, text)),
            ReasonEvent::Call { name, arguments } => {
                if in_call {
                    held.push((name, arguments));
                    return;
                }
                *calls += 1;
                send(Out::Call {
                    name,
                    arguments,
                    complete: true,
                });
            }
        };
        // releases the calls held while a streamed call was open, in the order they were rescued
        let flush_held = |held: &mut Vec<(String, Value)>, in_call: bool, calls: &mut usize| {
            if in_call {
                return;
            }
            for (name, arguments) in held.drain(..) {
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
                     calls: &mut usize,
                     held: &mut Vec<(String, Value)>| {
            for (kind, text) in pieces {
                if kind == Kind::Reasoning {
                    for ev in reason.push(&text) {
                        reason_event(ev, held, tools.in_call(), calls);
                    }
                    continue;
                }
                // the answer has started: the reasoning is settled before its first piece (S12d-R014 h)
                for ev in reason.answer_started() {
                    reason_event(ev, held, tools.in_call(), calls);
                }
                for ev in tools.push(&text) {
                    deliver(ev, stops, calls);
                }
                // a call rescued while this piece was inside a streamed call is released once it ends
                flush_held(held, tools.in_call(), calls);
            }
            if answering {
                for ev in reason.answer_started() {
                    reason_event(ev, held, tools.in_call(), calls);
                }
                flush_held(held, tools.in_call(), calls);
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
                &mut held,
            );
        }
        // SentencePiece replies start with the `▁` space; strip at most one (S02-O7) before anything reads the text, so
        // the streamed and collected bodies agree.
        let mut reply_start = reply::ReplyStart::new();
        // how many tokens produced reasoning text (the Responses usage block reports it; upstream counts `thinking_n`)
        let mut reasoning_tokens = 0usize;
        // a bug in the engine ends this request with an error; it must not wedge the server (spec S13-R005)
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.generate(&gen_req, &cancel, &mut |id| {
                metrics.token(monitor);
                if let Ok(text) = detok.push(tok, id)
                    && !text.is_empty()
                {
                    let before = think.in_reasoning();
                    let pieces = reply_start.filter(think.push(&text));
                    if before && pieces.iter().any(|(k, _)| *k == Kind::Reasoning) {
                        reasoning_tokens += 1;
                    }
                    route(
                        pieces,
                        !think.in_reasoning(),
                        &mut tools,
                        &mut reason,
                        &mut stops,
                        &mut calls,
                        &mut held,
                    );
                }
            })
        }))
        .unwrap_or_else(|panic| {
            Err(EngineError::Failed(format!(
                "the engine failed unexpectedly ({}); the next request starts again",
                panic_text(&*panic)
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
            // the progress stream stops on this flag: set it before the terminator reaches the client, or a tick
            // that lands in between can emit a `prompt_progress` chunk after `[DONE]` (S12-R015)
            p.prefill.finished.store(true, Ordering::Relaxed);
            let _ = tx.blocking_send(Out::Failed(m));
            return;
        }
        // The reply tail can panic too (detokeniser, parsers, stop matcher). Catch it like the engine, so a bug still
        // ends this request with an error and its accounting, instead of killing the worker without a record
        // (S13-R005).
        let tail = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> Result<(), EngineError> {
                let stats = result?;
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
                    &mut held,
                );
                // a call in the reasoning settles now: an act only on a natural stop (S12d-R014 d, e)
                for ev in reason.finish(matches!(stats.finish, Finish::Stop)) {
                    reason_event(ev, &mut held, tools.in_call(), &mut calls);
                }
                // a call cut by the token limit and any held text become content
                for ev in tools.finish() {
                    deliver(ev, &mut stops, &mut calls);
                }
                // the streamed call has ended (if it was open), so its held rescues go now, before `Done`
                flush_held(&mut held, tools.in_call(), &mut calls);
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
                    if defer_success && outcome == metrics::Outcome::Completed {
                        metrics.end_deferred(mid, finish, stats.completion_tokens);
                    } else {
                        metrics.end(mid, finish, stats.completion_tokens, outcome);
                    }
                    metrics.monitor_usage(
                        monitor,
                        prompt_tokens,
                        stats.completion_tokens,
                        stats.cached_tokens,
                    );
                    metrics.monitor_finish(monitor, outcome.as_str());
                }
                // see the silent path above: the progress stream must be done before the client sees `[DONE]`
                p.prefill.finished.store(true, Ordering::Relaxed);
                let _ = tx.blocking_send(Out::Done {
                    mid,
                    finish,
                    prompt_tokens,
                    completion_tokens: stats.completion_tokens,
                    cached_tokens: stats.cached_tokens,
                    stop_sequence: stops.hit.clone(),
                    rescued: reason.rescued,
                    refused: reason.refused,
                    draft_proposed: stats.draft_proposed,
                    draft_accepted: stats.draft_accepted,
                    reasoning_tokens,
                    cancelled: matches!(stats.finish, Finish::Cancelled),
                });
                Ok(())
            },
        ));
        let failed = match tail {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e.to_string()),
            Err(panic) => Some(format!(
                "the server failed while finishing the reply ({}); the next request starts again",
                panic_text(&*panic)
            )),
        };
        if let Some(m) = failed {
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
            p.prefill.finished.store(true, Ordering::Relaxed);
            let _ = tx.blocking_send(Out::Failed(m));
        }
    });
    rx
}

/// The text a caught panic carries (`panic!` with a string, or the type name), for an error sentence.
fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_owned())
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

pub(crate) fn call_json(index: usize, id: &str, name: &str, arguments: &Value) -> Value {
    json!({"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": strata_template::py_json::dumps(arguments, None, false)}})
}

#[cfg(test)]
mod ticket_tests {
    use std::sync::Arc;

    use super::Ticket;
    use crate::metrics::Metrics;

    #[test]
    fn an_unobserved_ticket_leaves_the_queue() {
        let m = Arc::new(Metrics::new("mock", 1024));
        let t = Ticket::new(&m);
        assert_eq!(m.busy(), (false, 1), "a waiting request is queued");
        t.start_unobserved();
        assert_eq!(m.busy(), (false, 0), "the slot operation took it out");
    }
}
