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

pub async fn post_responses(a: &Router, body: &Value) -> (StatusCode, String) {
    send(
        a,
        Request::post("/v1/responses")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

pub async fn post(a: &Router, path: &str, body: &Value) -> (StatusCode, String) {
    send(
        a,
        Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

pub async fn post_chat_completions(a: &axum::Router, body: &Value) -> (StatusCode, String) {
    let res = a
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let st = res.status();
    (
        st,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
    )
}

pub async fn send(a: &Router, req: Request<Body>) -> (StatusCode, String) {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    (
        st,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
    )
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
