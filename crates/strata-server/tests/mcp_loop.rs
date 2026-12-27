//! S12g stage 2: the chat tool loop, the `strata_mcp` events, `GET /mcp` and the own-page rule — the Rust port of the
//! upstream `serve/test_mcp.py` tests 14-25, over the fake MCP server example and the scripted `MockEngine`.
#![allow(missing_docs)]

mod common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::mcp::{entries, fake, wait_entries, with_log};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::ServerConfig;
use strata_server::engine::{Engine, MockEngine};
use strata_server::mcp::{Hub, McpSettings, ServerSpec};
use strata_server::router;
use tower::ServiceExt;

/// The scripted engine of the upstream `ToolLoop` tests: the scripts are used in turn, the last repeating, and every
/// prompt is recorded. It uses the repo's Qwen template so the tool list, the call and `<tool_response>` render as
/// upstream's chat template does.
fn engine(scripts: &[&str]) -> Arc<MockEngine> {
    let template = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/template/qwen36.jinja"),
    )
    .expect("the qwen36 chat template");
    Arc::new(MockEngine::new(scripts).with_template(&template))
}

/// The upstream `ToolLoop` hub: the fake stdio server plus any extras, 10 s timeout, a 500-char result cap, 2 rounds.
async fn loop_hub(extra: &[ServerSpec], log: &Path) -> Arc<Hub> {
    let mut servers = vec![with_log(fake("fake", &[]), log)];
    servers.extend(extra.iter().cloned());
    let hub = Hub::start(McpSettings {
        timeout: Duration::from_secs(10),
        start_timeout: Duration::from_secs(10),
        max_result_chars: 500,
        max_rounds: 2,
        servers,
    });
    hub.wait_ready(Duration::from_secs(15)).await;
    Arc::new(hub)
}

fn app(engine: Arc<MockEngine>, mcp: Option<Arc<Hub>>, api_key: Option<&str>) -> Router {
    router(
        engine,
        ServerConfig {
            api_key: api_key.map(str::to_owned),
            mcp,
            ..ServerConfig::default()
        },
    )
}

/// The upstream `call_script`: the model's text for one tool call, as Qwen's template asks for it (it closes the
/// ` thinking` the template opened first).
fn call_script(name: &str, params: &[(&str, &str)]) -> String {
    let body: String = params
        .iter()
        .map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"))
        .collect();
    format!(
        "</think>\n\nLet me check.\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
    )
}

fn chat(strata_mcp: bool) -> Value {
    json!({"model": "m", "messages": [{"role": "user", "content": "check it"}],
        "stream": true, "strata_mcp": strata_mcp})
}

fn lookup_tool() -> Value {
    json!([{
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
    }])
}
async fn post(
    a: &Router,
    body: &Value,
    content_type: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, String) {
    let mut req = Request::post("/v1/chat/completions").header("content-type", content_type);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let res = a
        .clone()
        .oneshot(req.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = res.status();
    let text =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    (status, text)
}

async fn get(a: &Router, path: &str, headers: &[(&str, &str)]) -> (StatusCode, Value) {
    let mut req = Request::get(path);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let res = a
        .clone()
        .oneshot(req.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// The parsed SSE chunks of a streamed response.
fn chunks(text: &str) -> Vec<Value> {
    text.split("\n\n")
        .filter_map(|f| f.strip_prefix("data: "))
        .filter(|f| *f != "[DONE]")
        .map(|f| serde_json::from_str(f).expect("a JSON chunk"))
        .collect()
}

fn events(cs: &[Value]) -> Vec<Value> {
    cs.iter()
        .filter_map(|c| c.get("strata_mcp").cloned())
        .collect()
}

fn content_of(cs: &[Value]) -> String {
    cs.iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn prompt(e: &MockEngine, i: usize) -> String {
    let seen = e.seen.lock().unwrap();
    e.tokenizer().decode(&seen[i].ids).unwrap()
}

// covers S12g-R001 S12g-R014 S12g-R015 S12g-R016 (upstream test 14)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_call_then_answer() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[fake("broken", &["--crash-at-start"])], &log).await;
    let e = engine(&[
        &call_script("fake__echo", &[("text", "hello from the tool")]),
        "</think>\n\nThe tool said hello.",
    ]);
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &chat(true),
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let cs = chunks(&text);
    let mcp = events(&cs);
    let kinds: Vec<&str> = mcp.iter().map(|m| m["event"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["start", "call", "result"], "{mcp:?}");
    assert_eq!(mcp[1]["arguments"], json!({"text": "hello from the tool"}));
    assert_eq!(mcp[1]["server"], "fake");
    assert_eq!(mcp[1]["tool"], "echo");
    assert_eq!(mcp[1]["round"], 1);
    assert_eq!(mcp[2]["ok"], true);
    assert_eq!(mcp[2]["text"], "hello from the tool");
    // every event of the call shares one minted id
    let ids: std::collections::HashSet<&str> =
        mcp.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), 1, "{mcp:?}");
    assert_eq!(content_of(&cs), "Let me check.The tool said hello.");
    assert!(
        !cs.iter()
            .any(|c| c["choices"][0]["delta"].get("tool_calls").is_some()),
        "an MCP call is never streamed as tool_calls"
    );
    assert_eq!(cs.last().unwrap()["choices"][0]["finish_reason"], "stop");
    {
        let seen = e.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(
            cs.last().unwrap()["usage"]["prompt_tokens"],
            seen[1].ids.len()
        );
    }
    let first = prompt(&e, 0);
    let second = prompt(&e, 1);
    assert!(first.contains("\"name\": \"fake__echo\""), "{first}");
    assert!(!first.contains("broken__"), "{first}");
    assert!(
        second
            .contains("<function=fake__echo>\n<parameter=text>\nhello from the tool\n</parameter>"),
        "{second}"
    );
    assert!(
        second.contains("<tool_response>\nhello from the tool\n</tool_response>"),
        "{second}"
    );
    hub.close().await;
}

// covers S12g-R017 (upstream test 15)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_the_output_ends_inside_is_not_run() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let script = call_script("fake__echo", &[("text", "hello from the tool")]);
    let cut = &script[..script.find("from the tool").unwrap()];
    let e = engine(&[cut, "</think>\n\nnever"]);
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &chat(true),
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let cs = chunks(&text);
    let mcp = events(&cs);
    let kinds: Vec<&str> = mcp.iter().map(|m| m["event"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["start"], "a cut call only says start: {mcp:?}");
    assert_eq!(e.seen.lock().unwrap().len(), 1, "no second generation");
    assert!(
        !entries(&log)
            .iter()
            .any(|entry| entry.get("call").is_some()),
        "nothing ran: {:?}",
        entries(&log)
    );
    assert_eq!(cs.last().unwrap()["choices"][0]["finish_reason"], "stop");
    hub.close().await;
}

// covers S12g-R014 S12g-R016 (upstream test 16)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_stream_collects_the_events() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[
        &call_script("fake__add", &[("a", "2"), ("b", "3")]),
        "</think>\n\n5.",
    ]);
    let mut body = chat(true);
    body["stream"] = json!(false);
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &body,
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let msg = &v["choices"][0]["message"];
    assert_eq!(msg["content"], "Let me check.5.");
    let mcp = msg["strata_mcp"].as_array().unwrap();
    // a non-stream request has no CallStart: the array begins with `call` (R014, decision Q3)
    let kinds: Vec<&str> = mcp.iter().map(|m| m["event"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["call", "result"], "{mcp:?}");
    assert_eq!(mcp.last().unwrap()["text"], "5");
    assert!(msg.get("tool_calls").is_none(), "{msg}");
    hub.close().await;
}

// covers S12g-R001 S12g-R017 (upstream test 17)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plain_requests_get_no_mcp_tools() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[&call_script("lookup", &[("q", "x")]), "</think>\n\nnever"]);
    let a = app(e.clone(), Some(hub.clone()), None);
    let mut body = chat(false);
    body["tools"] = lookup_tool();
    let (st, text) = post(&a, &body, "application/json", &[]).await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let first = prompt(&e, 0);
    assert!(!first.contains("fake__echo"), "{first}");
    assert!(first.contains("\"name\": \"lookup\""), "{first}");
    let cs = chunks(&text);
    assert!(!cs.iter().any(|c| c.get("strata_mcp").is_some()));
    assert_eq!(
        cs.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls",
        "the own call goes to the client as always"
    );
    assert_eq!(e.seen.lock().unwrap().len(), 1);
    assert!(
        !entries(&log)
            .iter()
            .any(|entry| entry.get("call").is_some()),
        "nothing ran"
    );
    // only the literal true opts in (R001): a truthy string or number is a plain chat
    for value in [json!("yes"), json!(1)] {
        let mut b = body.clone();
        b["strata_mcp"] = value.clone();
        assert_eq!(
            post(&a, &b, "application/json", &[]).await.0,
            StatusCode::OK
        );
        let n = e.seen.lock().unwrap().len();
        let last = prompt(&e, n - 1);
        assert!(!last.contains("fake__echo"), "{value}: {last}");
    }
    hub.close().await;
}

// covers S12g-R011 S12g-R017 (upstream test 18)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn own_tools_still_go_to_the_client() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[&call_script("lookup", &[("q", "x")]), "</think>\n\nnever"]);
    let mut body = chat(true);
    body["tools"] = lookup_tool();
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &body,
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let cs = chunks(&text);
    let calls: Vec<&Value> = cs
        .iter()
        .filter_map(|c| c["choices"][0]["delta"].get("tool_calls"))
        .map(|t| &t[0])
        .collect();
    assert_eq!(calls[0]["function"]["name"], "lookup", "{calls:?}");
    assert_eq!(
        cs.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
    let first = prompt(&e, 0);
    assert!(first.contains("\"name\": \"lookup\""), "{first}");
    assert!(first.contains("\"name\": \"fake__echo\""), "{first}");
    assert_eq!(e.seen.lock().unwrap().len(), 1, "one generation");
    hub.close().await;
}

// covers S12g-R017
// covers S15-R023
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_own_call_beside_an_mcp_call_ends_the_loop() {
    let block = |name: &str, key: &str| {
        format!(
            "<tool_call>\n<function={name}>\n<parameter={key}>\nx\n</parameter>\n</function>\n</tool_call>"
        )
    };
    let (own, mcp) = (block("lookup", "q"), block("fake__echo", "text"));
    for calls in [format!("{own}\n{mcp}"), format!("{mcp}\n{own}")] {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("fake.jsonl");
        let hub = loop_hub(&[], &log).await;
        let e = engine(&[
            &format!("</think>\n\nBoth.\n\n{calls}"),
            "</think>\n\nnever",
        ]);
        let a = app(e.clone(), Some(hub.clone()), None);
        let mut body = chat(true);
        body["tools"] = lookup_tool();
        let (st, text) = post(&a, &body, "application/json", &[]).await;
        assert_eq!(st, StatusCode::OK, "{text}");
        let cs = chunks(&text);
        assert_eq!(e.seen.lock().unwrap().len(), 1, "one generation: {text}");
        let finish = &cs.last().unwrap()["choices"][0]["finish_reason"];
        assert_eq!(finish, "tool_calls", "{text}");
        let kinds: Vec<Value> = events(&cs).iter().map(|e| e["event"].clone()).collect();
        assert_eq!(kinds, ["start", "result"], "announced, never run: {text}");
        assert_eq!(events(&cs)[1]["skipped"], true);
        let (_, m) = get(&a, "/metrics", &[]).await;
        assert_eq!(m["totals"]["tool_calls"], 1, "the own call was delivered");
        hub.close().await;
    }
}

// covers S12g-R015 S12g-R017
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_own_call_rescued_from_the_reasoning_finishes_as_tool_calls() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    // the call ends the reasoning, so it is rescued whole (no CallStart) and never runs
    let script = "Let me check.\n\n<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
    let e = engine(&[script, "never"]);
    let mut body = chat(true);
    body["tools"] = lookup_tool();
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &body,
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let cs = chunks(&text);
    let calls: Vec<&Value> = cs
        .iter()
        .filter_map(|c| c["choices"][0]["delta"].get("tool_calls"))
        .map(|t| &t[0])
        .collect();
    assert_eq!(calls.len(), 1, "one whole call: {text}");
    assert_eq!(calls[0]["function"]["name"], "lookup");
    assert_eq!(
        cs.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls",
        "a complete rescued own call is a tool call, not a plain stop"
    );
    assert_eq!(e.seen.lock().unwrap().len(), 1, "an own call does not run");
    hub.close().await;
}

// covers S12g-R013 S12g-R016 (upstream test 19)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_error_is_a_result() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[&call_script("fake__fail", &[]), "</think>\n\nIt failed."]);
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &chat(true),
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let cs = chunks(&text);
    let mcp = events(&cs);
    let last = mcp.last().unwrap();
    assert_eq!(last["ok"], false);
    assert_eq!(last["text"], "error: it failed on purpose");
    assert!(
        prompt(&e, 1).contains("<tool_response>\nerror: it failed on purpose\n</tool_response>"),
        "{}",
        prompt(&e, 1)
    );
    assert_eq!(cs.last().unwrap()["choices"][0]["finish_reason"], "stop");
    hub.close().await;
}

// covers S12g-R013 S12g-R016 (upstream test 20)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn truncated_for_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[
        &call_script("fake__big", &[("n", "3000")]),
        "</think>\n\nLong.",
    ]);
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &chat(true),
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let second = prompt(&e, 1);
    assert!(
        second.contains(&format!(
            "{}\n\n[... truncated: the tool returned 3,000 characters",
            "y".repeat(500)
        )),
        "{second}"
    );
    assert!(!second.contains(&"y".repeat(501)), "the cap holds");
    hub.close().await;
}

// covers S12g-R015 (upstream test 21)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn max_rounds_limits_the_executed_rounds() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[&call_script("fake__echo", &[("text", "again")])]);
    let (st, text) = post(
        &app(e.clone(), Some(hub.clone()), None),
        &chat(true),
        "application/json",
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let cs = chunks(&text);
    let mcp = events(&cs);
    assert_eq!(
        mcp.iter().filter(|m| m["event"] == "call").count(),
        2,
        "{mcp:?}"
    );
    assert!(
        mcp.contains(&json!({"event": "limit", "max_rounds": 2})),
        "{mcp:?}"
    );
    assert_eq!(mcp.last().unwrap()["skipped"], true, "{mcp:?}");
    assert_eq!(
        e.seen.lock().unwrap().len(),
        3,
        "two rounds, then the limit"
    );
    assert_eq!(cs.last().unwrap()["choices"][0]["finish_reason"], "stop");
    hub.close().await;
}

// covers S23-R024: the rounds of one MCP request merge into one record whose cached tokens are summed
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_record_sums_the_cached_tokens_of_every_round() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[&call_script("fake__echo", &[("text", "again")])]);
    let rec = dir.path().join("metrics.jsonl");
    let a = router(
        e.clone(),
        ServerConfig {
            mcp: Some(hub.clone()),
            request_log: Some(strata_server::request_log::RequestLogConfig {
                path: rec.clone(),
                max_bytes: 1 << 20,
                keep: 1,
            }),
            ..ServerConfig::default()
        },
    );
    let (st, text) = post(&a, &chat(true), "application/json", &[]).await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let (n0, shared) = {
        let seen = e.seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        let lcp = |x: usize| {
            seen[x]
                .ids
                .iter()
                .zip(&seen[x + 1].ids)
                .take_while(|(p, q)| p == q)
                .count()
        };
        (seen[2].ids.len(), lcp(0) + lcp(1))
    };
    assert!(shared > 0);
    let mut lines = String::new();
    for _ in 0..500 {
        lines = std::fs::read_to_string(&rec).unwrap_or_default();
        if lines.lines().count() >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let r: Value = serde_json::from_str(lines.lines().next().expect("one record")).unwrap();
    assert_eq!(r["cached_tokens"], shared, "{r}");
    assert_eq!(
        r["prompt_tokens"], n0,
        "the last round's prompt, as the client sees it: {r}"
    );
    // the final SSE chunk reports the same prompt and cached numbers as the record
    let usage = text
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find_map(|v| v.get("usage").cloned())
        .expect("the final chunk carries usage");
    assert_eq!(usage["prompt_tokens"], r["prompt_tokens"], "{usage}");
    assert_eq!(
        usage["prompt_tokens_details"]["cached_tokens"], r["cached_tokens"],
        "{usage}"
    );
    hub.close().await;
}

// covers S12g-R018 (upstream test 22)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_during_a_tool() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[
        &call_script("fake__sleep", &[("seconds", "8")]),
        "</think>\n\nnever",
    ]);
    let a = app(e.clone(), Some(hub.clone()), None);
    let res = a
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(chat(true).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    // read until the running call is announced, then close the connection (the web app's Stop)
    let mut body = res.into_body();
    let mut text = String::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !text.contains("\"event\":\"call\"") && Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_secs(5), body.frame()).await {
            Ok(Some(Ok(frame))) => {
                text.push_str(&String::from_utf8_lossy(
                    &frame.into_data().unwrap_or_default(),
                ));
            }
            _ => break,
        }
    }
    assert!(text.contains("\"event\":\"call\""), "{text}");
    drop(body);
    let t0 = Instant::now();
    wait_entries(&log, |all| {
        all.iter().any(|entry| entry.get("cancelled").is_some())
    })
    .await;
    assert!(t0.elapsed() < Duration::from_secs(6), "{:?}", t0.elapsed());
    assert_eq!(
        e.seen.lock().unwrap().len(),
        1,
        "the loop does not start another round"
    );
    // the service is not busy once the loop ended
    let mut busy = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while busy && Instant::now() < deadline {
        let (_, v) = get(&a, "/slots", &[]).await;
        busy = v[0]["is_processing"] == true;
        if busy {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    assert!(!busy, "the request ended");
    hub.close().await;
}

// covers S12g-R020 (upstream test 23)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_from_the_app_s_own_page() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&["</think>\n\nhi"]);
    let a = app(e.clone(), Some(hub.clone()), None);
    // a cross-site "simple" request cannot send JSON
    let (st, _) = post(&a, &chat(true), "text/plain", &[]).await;
    assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    // a foreign page must not run tools (the S12h guard answers first without an API key)
    let (st, _) = post(
        &a,
        &chat(true),
        "application/json",
        &[("Origin", "http://evil.example")],
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert!(
        e.seen.lock().unwrap().is_empty(),
        "nothing ran for the refused requests"
    );
    // the server's own page passes: the Origin suffix is the request's Host
    let (st, text) = post(
        &a,
        &chat(true),
        "application/json",
        &[
            ("Origin", "http://127.0.0.1:8080"),
            ("Host", "127.0.0.1:8080"),
        ],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{text}");
    assert_eq!(e.seen.lock().unwrap().len(), 1);
    hub.close().await;
}

// covers S12g-R020
// covers S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_mcp_request_is_recorded_with_its_status() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&["</think>\n\nhi"]);
    let a = router(
        e,
        ServerConfig {
            mcp: Some(hub.clone()),
            api_monitor: true,
            // the S12h guard must let the origin through so the handler's own-page rule is what refuses it
            cors_origins: vec!["http://evil.example".into()],
            ..ServerConfig::default()
        },
    );
    let (st, _) = post(
        &a,
        &chat(true),
        "application/json",
        &[("Origin", "http://evil.example")],
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    let (st, v) = get(&a, "/api/requests", &[]).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let records = v["requests"].as_array().expect("the record list");
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0]["http_status"], 403,
        "the security refusal is in the audit trail: {v}"
    );
    assert_eq!(records[0]["state"], "error");
    hub.close().await;
}

// covers S12g-R019 (upstream test 24)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn get_mcp_reports_the_hub() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[fake("broken", &["--crash-at-start"])], &log).await;
    let e = engine(&["</think>\n\nhi"]);
    let (st, v) = get(&app(e.clone(), Some(hub.clone()), None), "/mcp", &[]).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let servers = v["servers"].as_array().unwrap();
    let by = |name: &str| {
        servers
            .iter()
            .find(|s| s["name"] == name)
            .unwrap_or_else(|| panic!("no server {name}: {v}"))
    };
    assert_eq!(by("fake")["status"], "ready");
    assert_eq!(by("fake")["transport"], "stdio");
    assert_eq!(by("fake")["error"], Value::Null);
    assert!(
        by("fake")["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "fake__echo" && t["tool"] == "echo"),
        "{v}"
    );
    assert_eq!(by("broken")["status"], "failed");
    assert!(
        by("broken")["error"]
            .as_str()
            .unwrap()
            .contains("missing configuration"),
        "{v}"
    );
    assert_eq!(v["tools"], 6, "the routes of the ready server only");
    assert_eq!(v["settings"]["max_rounds"], 2);
    // with an API key, /mcp needs it (R019, decision Q10)
    let keyed = app(e, Some(hub.clone()), Some("k"));
    let (st, body) = get(&keyed, "/mcp", &[]).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["type"], "authentication_error");
    assert_eq!(body["error"]["message"], "missing or wrong API key");
    let (st, _) = get(&keyed, "/mcp", &[("authorization", "Bearer k")]).await;
    assert_eq!(st, StatusCode::OK);
    hub.close().await;
}

// covers S12g-R001 S12g-R019 (upstream test 25)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opt_in_without_servers_is_a_plain_chat() {
    let e = engine(&["</think>\n\nhi"]);
    let a = app(e.clone(), None, None);
    let (st, v) = get(&a, "/mcp", &[]).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v, json!({"servers": [], "tools": 0}));
    let mut body = chat(true);
    body["stream"] = json!(false);
    let (st, text) = post(&a, &body, "application/json", &[]).await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "hi", "{text}");
}

// covers S12g-R021 (decision Q4)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn incompatible_features_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[
        &call_script("fake__echo", &[("text", "from mcp")]),
        "</think>\n\nDone.",
    ]);
    let a = app(e.clone(), Some(hub.clone()), None);
    // structured response_format with a truthy strata_mcp is a 400 before anything runs (with a hub and without one)
    let mut body = chat(true);
    body["response_format"] = json!({"type": "json_object"});
    let (st, text) = post(&a, &body, "application/json", &[]).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap()["error"]["message"],
        "structured response_format with tools/MCP is not supported"
    );
    let no_hub = app(e.clone(), None, None);
    let mut truthy = chat(false);
    truthy["strata_mcp"] = json!("yes");
    truthy["response_format"] = json!({"type": "json_object"});
    let (st, _) = post(&no_hub, &truthy, "application/json", &[]).await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "a truthy value counts with no hub"
    );
    // a forced tool_choice with MCP tools offered is a 400
    let mut body = chat(true);
    body["tool_choice"] = json!("required");
    body["tools"] = lookup_tool();
    let (st, text) = post(&a, &body, "application/json", &[]).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap()["error"]["message"],
        "a forced tool_choice with MCP tools is not supported"
    );
    assert!(e.seen.lock().unwrap().is_empty(), "nothing ran");
    // tool_choice "none" clears the request's own tools, but MCP extras are offered anyway (Q4)
    let mut body = chat(true);
    body["tool_choice"] = json!("none");
    let (st, text) = post(&a, &body, "application/json", &[]).await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let cs = chunks(&text);
    let mcp = events(&cs);
    let kinds: Vec<&str> = mcp.iter().map(|m| m["event"].as_str().unwrap()).collect();
    assert!(kinds.contains(&"result"), "{kinds:?}");
    assert_eq!(content_of(&cs), "Let me check.Done.");
    hub.close().await;
}

// covers S15-R023
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_mcp_call_is_not_a_tool_call_delivered_to_the_client() {
    // `totals.tool_calls` is "calls delivered to clients": an MCP call is executed by the server and never appears in
    // `message.tool_calls`, so it must not count (it used to, once per MCP call)
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = loop_hub(&[], &log).await;
    let e = engine(&[
        &call_script("fake__echo", &[("text", "hello from the tool")]),
        "\u{3c}/think\u{3e}\n\nDone.",
    ]);
    let a = app(e.clone(), Some(hub.clone()), None);
    let (st, text) = post(&a, &chat(true), "application/json", &[]).await;
    assert_eq!(st, StatusCode::OK, "{text}");
    let (st, m) = get(&a, "/metrics", &[]).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        m["totals"]["tool_calls"], 0,
        "an MCP call reached the client: {m}"
    );
    hub.close().await;
}
