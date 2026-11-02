//! The endpoint inventory of spec S12-R001: every path the spec lists as implemented is routed, and the ones it
//! lists as not done answer with the generic not-found body.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn send(a: &Router, method: &str, path: &str, body: Option<&Value>) -> (StatusCode, Value) {
    let mut r = Request::builder().method(method).uri(path);
    let b = match body {
        Some(v) => {
            r = r.header("content-type", "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let res = a.clone().oneshot(r.body(b).unwrap()).await.unwrap();
    let st = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (st, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

/// The body of the router's fallback (an unrouted path).
fn is_fallback(v: &Value) -> bool {
    v["error"]["type"] == "not_found_error" && v["error"]["message"] == "not found"
}

// covers S12-R001
#[tokio::test(flavor = "multi_thread")]
async fn every_implemented_endpoint_is_routed_and_the_undone_ones_fall_through() {
    let a = router(
        Arc::new(MockEngine::new(&["</think>ok"])),
        ServerConfig::default(),
    );
    let chat = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4});
    let anthropic = json!({"model": "mock-model", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]});
    let responses = json!({"model": "mock-model", "input": "hi"});
    // (method, path, body, expected status)
    let routed: Vec<(&str, &str, Option<Value>, StatusCode)> = vec![
        ("GET", "/health", None, StatusCode::OK),
        ("GET", "/api/health", None, StatusCode::OK),
        ("GET", "/metrics", None, StatusCode::OK),
        ("GET", "/status", None, StatusCode::OK),
        ("GET", "/v1/status", None, StatusCode::OK),
        ("GET", "/props", None, StatusCode::OK),
        ("GET", "/slots", None, StatusCode::OK),
        (
            "POST",
            "/slots/0?action=erase",
            Some(json!({"filename": "x"})),
            StatusCode::NOT_IMPLEMENTED,
        ),
        ("GET", "/v1/models", None, StatusCode::OK),
        ("GET", "/models", None, StatusCode::OK),
        ("GET", "/mcp", None, StatusCode::OK),
        ("POST", "/v1/chat/completions", Some(chat), StatusCode::OK),
        (
            "POST",
            "/v1/messages",
            Some(anthropic.clone()),
            StatusCode::OK,
        ),
        (
            "POST",
            "/v1/messages/count_tokens",
            Some(anthropic),
            StatusCode::OK,
        ),
        ("POST", "/v1/responses", Some(responses), StatusCode::OK),
        ("GET", "/v1/responses/resp_1", None, StatusCode::NOT_FOUND),
        ("POST", "/unload", Some(json!({})), StatusCode::OK),
        ("POST", "/load", Some(json!({})), StatusCode::OK),
        ("POST", "/v1/unload", Some(json!({})), StatusCode::OK),
        ("POST", "/v1/load", Some(json!({})), StatusCode::OK),
        ("GET", "/", None, StatusCode::OK),
        ("GET", "/web/app.js", None, StatusCode::OK),
        (
            "GET",
            "/fonts/outfit-latin-wght.woff2",
            None,
            StatusCode::OK,
        ),
        ("GET", "/settings", None, StatusCode::OK),
        (
            "POST",
            "/settings",
            Some(json!({"defaults": null})),
            StatusCode::OK,
        ),
        // S08-R016: routed; the mock engine has no expert cache, so the engine's own refusal is a 400
        (
            "POST",
            "/v1/vram",
            Some(json!({"reserve_mib": 0})),
            StatusCode::BAD_REQUEST,
        ),
    ];
    for (method, path, body, want) in routed {
        let (st, v) = send(&a, method, path, body.as_ref()).await;
        assert_eq!(st, want, "{method} {path}: {v}");
        assert!(
            !is_fallback(&v),
            "{method} {path} fell through to the not-found body"
        );
    }
    // listed by the spec but not built yet (S12-R001 status), `/config` without a config file (by design, S13),
    // or the monitor page and its records with `server.api_monitor` off (S21-R005, S15-R007): they answer the
    // same 404 body
    for (method, path) in [
        ("GET", "/config"),
        ("GET", "/api-monitor"),
        ("GET", "/api/requests"),
    ] {
        let (st, v) = send(&a, method, path, None).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{method} {path}");
        assert!(is_fallback(&v), "{method} {path}: {v}");
    }
}
