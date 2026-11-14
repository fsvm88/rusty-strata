use std::sync::Arc;
use std::sync::atomic::Ordering;

use serde_json::{Value, json};

use crate::error::ApiError;
use crate::think::Kind;

use crate::chat_mcp::{
    McpOut, McpRoundCall, McpRun, RoundDone, append_round, mcp_finish, mcp_send,
};
use crate::generation::{Accounting, CallReading, GenRun, Out, call_json, spawn_generation};
use crate::metrics;
use crate::prepare::{Prepared, prepare_request};
use crate::state::new_hex;

/// The loop itself (spec S12g-R014..R018): events go to the client as chunks with an empty delta and a top-level
/// `strata_mcp` field; the loop emits the generation's finish and usage once, in the last chunk.
pub(crate) async fn run_mcp_loop(run: McpRun, mut prepared: Prepared) {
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
                // the MCP loop records one outcome over its rounds; structured validation is not part of this path
                defer_success: false,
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
                            // a call rescued from the reasoning, or a one-shot (non-stream) generation: it never had
                            // a CallStart, so it must count as started here or a complete call would finish as "stop"
                            own_started += 1;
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
                    rescued: r,
                    refused: rf,
                    draft_proposed,
                    draft_accepted,
                    cancelled,
                    ..
                } => {
                    round = Some(RoundDone {
                        finish: f,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        stop_sequence,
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
        metrics.set_prompt_tokens(last_prompt);
        sum_cached += round.cached_tokens;
        first_cached.get_or_insert(round.cached_tokens);
        sum_drafts.0 += round.draft_proposed;
        sum_drafts.1 += round.draft_accepted;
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
        // `totals.tool_calls` is "calls delivered to clients" (S15-R023, S12d): an MCP call is never in
        // `message.tool_calls`, so it must not count here (an incomplete own call is still delivered, as content)
        tool_calls += calls.iter().filter(|c| !offered.contains(&c.name)).count();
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
            prepare_request(engine_for_prepare.as_ref(), fit, next, true)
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
            "prompt_tokens_details": {"cached_tokens": sum_cached}});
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
    metrics.monitor_usage(monitor, last_prompt, total_completion, sum_cached);
    metrics.monitor_finish(monitor, outcome.as_str());
}
