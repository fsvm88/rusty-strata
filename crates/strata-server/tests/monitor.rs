//! The monitor's request records (spec S15-R007): the bounded capture of prompt, answer, reasoning and response, the
//! `server.api_monitor` gate, and the fields the monitor page reads from `/api/requests` and `/v1/status`.
#![allow(missing_docs)]

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

/// A chat request through the router; returns the status and the raw body.
async fn post(a: &Router, path: &str, body: &Value) -> (StatusCode, Vec<u8>) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes().to_vec();
    (st, bytes)
}

/// A GET; returns the status and the JSON body (`Null` when it is not JSON).
async fn get(a: &Router, path: &str, key: Option<&str>) -> (StatusCode, Value) {
    let mut req = Request::get(path);
    if let Some(k) = key {
        req = req.header("authorization", format!("Bearer {k}"));
    }
    let res = a
        .clone()
        .oneshot(req.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let st = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (st, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

/// A server with the monitor on, replying `Thought.</think>Hello` to every generation.
fn monitored() -> Router {
    router(
        Arc::new(MockEngine::new(&["Thought.</think>Hello"])),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    )
}

/// One chat request in either dialect and stream mode; returns the body bytes.
async fn chat(a: &Router, api: &str, stream: bool) -> (StatusCode, Vec<u8>) {
    match api {
        "openai" => {
            post(
                a,
                "/v1/chat/completions",
                &json!({"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 64,
                        "stream": stream}),
            )
            .await
        }
        _ => {
            post(
                a,
                "/v1/messages",
                &json!({"model": "mock-model", "max_tokens": 64, "stream": stream,
                        "messages": [{"role": "user", "content": "Say hello."}]}),
            )
            .await
        }
    }
}

// covers S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn nothing_is_kept_and_the_endpoints_are_absent_without_server_api_monitor() {
    let a = router(
        Arc::new(MockEngine::new(&["Thought.</think>Hello"])),
        ServerConfig::default(),
    );
    let (st, _) = chat(&a, "openai", false).await;
    assert_eq!(st, StatusCode::OK, "the request itself works");
    for path in ["/api/requests", "/api/requests?id=1", "/api-monitor"] {
        let (st, v) = get(&a, path, None).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{path}");
        assert_eq!(v["error"]["type"], "not_found_error", "{path}");
    }
}

#[test]
fn the_monitor_keeps_nothing_until_it_is_enabled() {
    use strata_server::metrics::Metrics;
    let m = Metrics::new("mock-model", 1024);
    let id = m.monitor_begin(
        "/v1/chat/completions",
        "mock-model",
        &json!({"x": 1}),
        false,
        None,
    );
    assert_eq!(id, 0, "an id of 0 means nothing was kept");
    m.monitor_capture(0, false, "ignored");
    m.monitor_finish(0, "completed");
    assert!(m.monitor_records().is_empty());
    assert!(m.monitor_record("1").is_none());
}

// covers S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn the_input_the_answer_the_reasoning_and_the_response_are_recorded() {
    let a = monitored();
    for api in ["openai", "anthropic"] {
        for stream in [false, true] {
            let (st, body) = chat(&a, api, stream).await;
            assert_eq!(st, StatusCode::OK, "{api} {stream}");
            let list = get(&a, "/api/requests", None).await.1;
            let summary = &list["requests"][0];
            assert_eq!(summary["state"], "completed", "{api} {stream}: {summary}");
            assert_eq!(summary["http_status"], 200);
            assert_eq!(summary["stream"], stream);
            assert_eq!(
                summary["path"],
                if api == "openai" {
                    "/v1/chat/completions"
                } else {
                    "/v1/messages"
                }
            );
            assert_eq!(summary["model"], "mock-model");
            assert!(
                summary["started_at"].as_f64().unwrap() > 1_700_000_000.0,
                "{summary}"
            );
            // the list form has no bodies (upstream's summary), the detail form does
            for field in ["input", "output", "reasoning", "response"] {
                assert!(summary.get(field).is_none(), "{api} {stream}: {field}");
            }
            let id = summary["id"].as_u64().unwrap();
            let detail = get(&a, &format!("/api/requests?id={id}"), None).await.1;
            assert!(
                detail["input"].as_str().unwrap().contains("Say hello."),
                "{api} {stream}"
            );
            assert!(
                detail["output"].as_str().unwrap().contains("Hello"),
                "{api} {stream}: {detail}"
            );
            assert!(
                detail["reasoning"].as_str().unwrap().contains("Thought."),
                "{api} {stream}: {detail}"
            );
            // OpenAI spells it `completion_tokens`, Anthropic `output_tokens` (the body's own usage wins)
            let completion = detail["usage"]["completion_tokens"]
                .as_u64()
                .or_else(|| detail["usage"]["output_tokens"].as_u64());
            assert!(completion.unwrap_or(0) >= 1, "{api} {stream}: {detail}");
            assert!(detail["wallclock_s"].as_f64().unwrap() >= 0.0, "{detail}");
            for key in detail.as_object().unwrap().keys() {
                assert!(!key.starts_with('_'), "internal key {key} leaked");
            }
            if stream {
                // a stream records no response body (upstream stores none either)
                assert!(detail.get("response").is_none(), "{detail}");
                assert_eq!(detail["http_status"], 200);
                // the mock streams token by token, so the answer is several content deltas; the capture joined
                // them above (detail["output"] == "Hello")
                let text = String::from_utf8_lossy(&body);
                assert!(
                    text.contains("\"content\""),
                    "{api}: the stream carried content deltas"
                );
            } else {
                let captured: Value =
                    serde_json::from_str(detail["response"].as_str().unwrap()).unwrap();
                let reply: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(
                    captured, reply,
                    "{api}: the captured response is the one sent"
                );
            }
        }
    }
}

// covers S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn errors_and_engine_death_end_the_record_as_error() {
    let a = monitored();
    // a request rejected before the engine runs is still recorded, with the API's own error
    let (st, _) = post(
        &a,
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20000}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let list = get(&a, "/api/requests", None).await.1;
    assert_eq!(list["requests"][0]["state"], "error", "{list}");
    assert_eq!(list["requests"][0]["http_status"], 400);
    let id = list["requests"][0]["id"].as_u64().unwrap();
    let detail = get(&a, &format!("/api/requests?id={id}"), None).await.1;
    assert!(
        detail["error"]["message"]
            .as_str()
            .unwrap()
            .contains("exceeds the context"),
        "{detail}"
    );
    assert_eq!(detail["output"], "");
    // an engine that dies mid-request is a server error, never a success
    let engine = MockEngine::new(&["Thought.</think>Hello"]);
    engine.panic_on_next();
    let b = router(
        Arc::new(engine),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    let (st, _) = chat(&b, "openai", false).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    let list = get(&b, "/api/requests", None).await.1;
    assert_eq!(list["requests"][0]["state"], "error", "{list}");
    assert_eq!(list["requests"][0]["http_status"], 503);
    let id = list["requests"][0]["id"].as_u64().unwrap();
    let detail = get(&b, &format!("/api/requests?id={id}"), None).await.1;
    assert!(
        detail["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unexpectedly"),
        "{detail}"
    );
    assert_eq!(detail["output"], "");
}

// covers S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn the_history_is_authorized_and_stores_no_headers() {
    let a = router(
        Arc::new(MockEngine::new(&["Thought.</think>Hello"])),
        ServerConfig {
            api_key: Some("secret".into()),
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    for path in ["/api/requests", "/api/requests?id=1"] {
        assert_eq!(
            get(&a, path, None).await.0,
            StatusCode::UNAUTHORIZED,
            "{path}"
        );
        assert_eq!(
            get(&a, path, Some("wrong")).await.0,
            StatusCode::UNAUTHORIZED,
            "{path}"
        );
    }
    let (st, _) = post(
        &a,
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "Say hello."}]}),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::UNAUTHORIZED,
        "a keyed API call needs the key"
    );
    // the request that ran with the key
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", "Bearer secret")
        .body(Body::from(
            json!({"messages": [{"role": "user", "content": "Say hello."}]}).to_string(),
        ))
        .unwrap();
    let res = a.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let list = get(&a, "/api/requests", Some("secret")).await.1;
    let summary = &list["requests"][0];
    assert!(summary.get("input").is_none() && summary.get("output").is_none());
    let id = summary["id"].as_u64().unwrap();
    let detail = get(&a, &format!("/api/requests?id={id}"), Some("secret"))
        .await
        .1;
    assert!(detail["input"].as_str().unwrap().contains("Say hello."));
    assert!(
        !detail.to_string().contains("secret"),
        "no credential is ever captured: {detail}"
    );
}

// covers S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn the_capture_is_bounded_and_an_evicted_request_is_gone() {
    // a context large enough for a 256 Ki character prompt (one token per byte in the mock)
    let a = router(
        Arc::new(MockEngine::new(&["Thought. Clarke"]).with_context(400_000)),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    let huge = "x".repeat(262_200);
    let (st, _) = post(
        &a,
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": huge}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let list = get(&a, "/api/requests", None).await.1;
    let first = list["requests"][0]["id"].as_u64().unwrap();
    let detail = get(&a, &format!("/api/requests?id={first}"), None).await.1;
    assert_eq!(detail["input_truncated"], true, "the prompt is truncated");
    assert_eq!(
        detail["input"].as_str().unwrap().chars().count(),
        262_144,
        "256 Ki characters are kept"
    );
    // the ring keeps the last 100; the oldest record answers 404
    for i in 0..100 {
        let (st, _) = post(
            &a,
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": format!("filler {i}")}]}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
    }
    let list = get(&a, "/api/requests", None).await.1;
    assert_eq!(list["requests"].as_array().unwrap().len(), 100);
    assert_eq!(list["retention"], 100);
    assert_eq!(list["persistent"], false);
    let (st, v) = get(&a, &format!("/api/requests?id={first}"), None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(v["error"]["message"], "request no longer retained");
}

#[test]
fn capture_is_bounded_per_field_and_the_ring_has_a_byte_budget() {
    use strata_server::metrics::{CAPTURE_CHARS, Metrics};
    let m = Metrics::new("mock-model", 1024);
    m.enable_monitor(1 << 20);
    let id = m.monitor_begin(
        "/v1/chat/completions",
        "mock-model",
        &json!({"messages": []}),
        true,
        Some("json_object"),
    );
    assert_ne!(id, 0);
    m.monitor_capture(id, false, &"y".repeat(CAPTURE_CHARS + 10));
    m.monitor_capture(id, true, "thought");
    m.monitor_usage(id, 3, 2, 1);
    m.monitor_finish(id, "completed");
    let r = m.monitor_record(&id.to_string()).unwrap();
    assert_eq!(
        r["output"].as_str().unwrap().chars().count(),
        CAPTURE_CHARS,
        "one field stops at the cap"
    );
    assert_eq!(r["output_truncated"], true);
    assert_eq!(r["reasoning"], "thought", "another field still fits");
    assert_eq!(r["usage"]["prompt_tokens"], 3);
    assert_eq!(r["state"], "completed");
    assert_eq!(r["response_format"], "json_object");
    assert_eq!(r["stream"], true);

    // a budget smaller than one record evicts the oldest anyway, and always keeps the newest
    let m = Metrics::new("mock-model", 1024);
    m.enable_monitor(8);
    let body = json!({"messages": [{"role": "user", "content": "a body larger than the budget"}]});
    let a = m.monitor_begin("/v1/chat/completions", "mock-model", &body, false, None);
    let b = m.monitor_begin("/v1/chat/completions", "mock-model", &body, false, None);
    let ids: Vec<u64> = m
        .monitor_records()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, vec![b], "the oldest goes first");
    assert!(m.monitor_record(&a.to_string()).is_none());
    assert!(m.monitor_record(&b.to_string()).is_some());
    // an error recorded after the record finished still wins the state (upstream's finally)
    m.monitor_http(b, 502, &json!({"error": {"message": "late"}}));
    assert_eq!(m.monitor_record(&b.to_string()).unwrap()["state"], "error");
}

// covers S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn the_monitor_page_reads_status_activity_and_model() {
    let a = monitored();
    let s = get(&a, "/v1/status", None).await.1;
    assert_eq!(s["model"], "mock-model");
    assert_eq!(s["auto_load"], true);
    assert_eq!(s["activity"]["in_flight"], 0);
    assert_eq!(s["activity"]["requests"], 0);
    let (st, _) = chat(&a, "openai", false).await;
    assert_eq!(st, StatusCode::OK);
    let s = get(&a, "/v1/status", None).await.1;
    assert_eq!(s["activity"]["requests"], 1);
    assert_eq!(s["activity"]["in_flight"], 0, "nothing runs anymore");
    // a busy server counts what runs and what waits
    let engine = MockEngine::new(&["Thought.</think>Hello"]).with_delay(Duration::from_millis(20));
    let b = router(
        Arc::new(engine),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    let (b1, b2) = (b.clone(), b.clone());
    let first = tokio::spawn(async move { chat(&b1, "openai", false).await.0 });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let second = tokio::spawn(async move { chat(&b2, "openai", false).await.0 });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let s = get(&b, "/v1/status", None).await.1;
    assert_eq!(s["activity"]["in_flight"], 2, "{s}");
    assert_eq!(first.await.unwrap(), StatusCode::OK);
    assert_eq!(second.await.unwrap(), StatusCode::OK);
}
