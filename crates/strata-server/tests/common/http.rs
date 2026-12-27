//! HTTP helpers for the axum router: one-shot calls, JSON posts and SSE event parsing.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

/// A POST with an optional content type and extra headers.
pub fn post_request(
    path: &str,
    body: impl Into<Body>,
    content_type: Option<&str>,
    headers: &[(&str, &str)],
) -> Request<Body> {
    let mut req = Request::post(path);
    if let Some(ty) = content_type {
        req = req.header("content-type", ty);
    }
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    req.body(body.into()).unwrap()
}

/// A JSON POST request.
pub fn json_request(path: &str, body: &Value) -> Request<Body> {
    post_request(path, body.to_string(), Some("application/json"), &[])
}

pub async fn post_responses(a: &Router, body: &Value) -> (StatusCode, String) {
    post(a, "/v1/responses", body).await
}

pub async fn post(a: &Router, path: &str, body: &Value) -> (StatusCode, String) {
    post_with_headers(a, path, body, &[]).await
}

pub async fn post_with_headers(
    a: &Router,
    path: &str,
    body: &Value,
    headers: &[(&str, &str)],
) -> (StatusCode, String) {
    post_with_content_type(a, path, body, "application/json", headers).await
}

pub async fn post_with_content_type(
    a: &Router,
    path: &str,
    body: &Value,
    content_type: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, String) {
    send(
        a,
        post_request(path, body.to_string(), Some(content_type), headers),
    )
    .await
}

pub async fn post_bytes(a: &Router, path: &str, body: &Value) -> (StatusCode, Vec<u8>) {
    send_bytes(a, json_request(path, body)).await
}

pub async fn post_chat_completions(a: &axum::Router, body: &Value) -> (StatusCode, String) {
    post(a, "/v1/chat/completions", body).await
}

pub async fn send(a: &Router, req: Request<Body>) -> (StatusCode, String) {
    let (status, bytes) = send_bytes(a, req).await;
    (status, String::from_utf8(bytes).unwrap())
}

pub async fn send_bytes(a: &Router, req: Request<Body>) -> (StatusCode, Vec<u8>) {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes().to_vec();
    (st, bytes)
}

/// A JSON POST whose reply is decoded as JSON (`Null` when it is not JSON).
pub async fn post_json_value(a: &Router, path: &str, body: &Value) -> (StatusCode, Value) {
    send_json_value(a, json_request(path, body)).await
}

/// A prepared POST whose reply is decoded as JSON (`Null` when it is not JSON).
pub async fn send_json_value(a: &Router, req: Request<Body>) -> (StatusCode, Value) {
    let (st, bytes) = send_bytes(a, req).await;
    (st, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

pub fn app(e: Arc<MockEngine>) -> Router {
    router(e, ServerConfig::default())
}

pub fn events(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter(|f| f.contains("data: "))
        .map(|f| {
            serde_json::from_str(f.lines().find_map(|l| l.strip_prefix("data: ")).unwrap()).unwrap()
        })
        .collect()
}
