//! S13-R005: lazy load, on-demand load, explicit load/unload, idle unload.
#![allow(missing_docs)]

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::{Engine, MockEngine};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn call(a: &Router, req: Request<Body>) -> (StatusCode, String) {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    (
        st,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
    )
}

async fn get(a: &Router, path: &str) -> (StatusCode, Value) {
    let (s, b) = call(a, Request::get(path).body(Body::empty()).unwrap()).await;
    (s, serde_json::from_str(&b).unwrap_or(Value::Null))
}

async fn post(a: &Router, path: &str, body: &Value) -> (StatusCode, String) {
    call(
        a,
        Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

fn chat() -> Value {
    json!({"messages": [{"role": "user", "content": "hi"}]})
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn lazy_engine_reports_unloaded_and_loads_on_first_request() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]).unloaded());
    let a = router(e.clone(), ServerConfig::default());
    let (_, m) = get(&a, "/v1/models").await;
    assert_eq!(m["data"][0]["status"]["value"], "unloaded");
    assert_eq!(get(&a, "/health").await.1["loaded"], false);
    let (st, b) = post(&a, "/v1/chat/completions", &chat()).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    assert!(e.is_loaded());
    assert_eq!(e.loads.load(Ordering::SeqCst), 1);
    assert_eq!(
        get(&a, "/v1/models").await.1["data"][0]["status"]["value"],
        "loaded"
    );
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn unload_and_load_endpoints() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let a = router(e.clone(), ServerConfig::default());
    let (st, b) = post(&a, "/unload", &json!({})).await;
    assert_eq!(
        (
            st,
            serde_json::from_str::<Value>(&b).unwrap()["status"].clone()
        ),
        (StatusCode::OK, json!("unloaded"))
    );
    assert!(!e.is_loaded());
    // the next request brings it back
    assert_eq!(
        post(&a, "/v1/chat/completions", &chat()).await.0,
        StatusCode::OK
    );
    assert_eq!(e.loads.load(Ordering::SeqCst), 1);
    post(&a, "/unload", &json!({})).await;
    let (st, b) = post(&a, "/load", &json!({})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&b).unwrap()["status"],
        "loaded"
    );
    assert!(e.is_loaded());
}

// covers S13-R005
// covers S12-R017
// covers S12-R014
#[tokio::test(flavor = "multi_thread")]
async fn unload_is_refused_while_a_request_runs() {
    let e = Arc::new(
        MockEngine::new(&["</think>one two three four five"]).with_delay(Duration::from_millis(60)),
    );
    let a = router(e.clone(), ServerConfig::default());
    let running = {
        let a = a.clone();
        tokio::spawn(async move { post(&a, "/v1/chat/completions", &chat()).await })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (st, b) = post(&a, "/unload", &json!({})).await;
    assert_eq!(st, StatusCode::CONFLICT, "{b}");
    assert!(b.contains("model_busy"), "{b}");
    assert!(e.is_loaded());
    assert_eq!(running.await.unwrap().0, StatusCode::OK);
    assert_eq!(post(&a, "/unload", &json!({})).await.0, StatusCode::OK);
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_load_is_a_503_and_leaves_the_engine_unloaded() {
    let e = Arc::new(MockEngine::new(&["ok"]).unloaded().failing_load());
    let a = router(e.clone(), ServerConfig::default());
    let (st, b) = post(&a, "/v1/chat/completions", &chat()).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{b}");
    assert!(b.contains("could not be loaded"), "{b}");
    assert!(!e.is_loaded());
    assert_eq!(
        post(&a, "/load", &json!({})).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn idle_unload_frees_the_model_only_when_nothing_runs() {
    let e = Arc::new(
        MockEngine::new(&["</think>a b c d e f g h"]).with_delay(Duration::from_millis(150)),
    );
    let a = router(
        e.clone(),
        ServerConfig {
            idle_unload: Some(Duration::from_millis(400)),
            ..ServerConfig::default()
        },
    );
    // a request longer than the idle time keeps the model
    assert_eq!(
        post(&a, "/v1/chat/completions", &chat()).await.0,
        StatusCode::OK
    );
    assert!(e.is_loaded(), "unloaded during or right after a request");
    // quiet for longer than the idle time: unloaded
    let mut waited = 0;
    while e.is_loaded() && waited < 40 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        waited += 1;
    }
    assert!(!e.is_loaded(), "idle unload never happened");
    // and it comes back on demand
    assert_eq!(
        post(&a, "/v1/chat/completions", &chat()).await.0,
        StatusCode::OK
    );
    assert_eq!(e.loads.load(Ordering::SeqCst), 1);
}

fn chat_stream() -> Value {
    json!({"messages": [{"role": "user", "content": "hi"}], "stream": true})
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn a_silent_engine_ends_the_request_and_the_server_recovers() {
    let e = Arc::new(MockEngine::new(&["</think>one two three"]).with_stall_after(1));
    let a = router(
        e.clone(),
        ServerConfig {
            engine_silence: Some(Duration::from_millis(300)),
            ..ServerConfig::default()
        },
    );
    let t = std::time::Instant::now();
    let (st, b) = post(&a, "/v1/chat/completions", &chat()).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{b}");
    assert!(b.contains("silent"), "{b}");
    assert!(t.elapsed() < Duration::from_secs(5));
    // the stall was a one-off: the next request is served
    let (st, b) = post(&a, "/v1/chat/completions", &chat()).await;
    assert_eq!(st, StatusCode::OK, "{b}");
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn a_silent_engine_in_a_stream_ends_with_an_error_frame() {
    let e = Arc::new(MockEngine::new(&["</think>one two three"]).with_stall_after(1));
    let a = router(
        e,
        ServerConfig {
            engine_silence: Some(Duration::from_millis(300)),
            ..ServerConfig::default()
        },
    );
    let (st, b) = post(&a, "/v1/chat/completions", &chat_stream()).await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        b.contains("silent") && b.trim_end().ends_with("data: [DONE]"),
        "{b}"
    );
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn slow_but_progressing_requests_are_not_cut() {
    let e = Arc::new(
        MockEngine::new(&["</think>a b c d e f g h"]).with_delay(Duration::from_millis(100)),
    );
    let a = router(
        e,
        ServerConfig {
            engine_silence: Some(Duration::from_millis(400)),
            ..ServerConfig::default()
        },
    );
    let (st, b) = post(&a, "/v1/chat/completions", &chat()).await;
    assert_eq!(st, StatusCode::OK, "{b}");
}
