//! S13-R005: an engine that panics mid-request ends that request with an error and leaves the server usable.
#![allow(missing_docs)]

mod common;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::http::send;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};

async fn chat(a: &Router, stream: bool) -> (StatusCode, String) {
    send(
        a,
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"messages": [{"role": "user", "content": "hi"}], "stream": stream})
                    .to_string(),
            ))
            .unwrap(),
    )
    .await
}

async fn metrics(a: &Router) -> Value {
    let (_, b) = send(a, Request::get("/metrics").body(Body::empty()).unwrap()).await;
    serde_json::from_str(&b).unwrap()
}

// covers S13-R005
#[tokio::test(flavor = "multi_thread")]
async fn a_panicking_engine_fails_one_request_and_the_server_recovers() {
    for stream in [false, true] {
        let e = Arc::new(MockEngine::new(&["</think>fine"]));
        let a = router(e.clone(), ServerConfig::default());
        e.panic_on_next();
        let (st, body) = tokio::time::timeout(Duration::from_secs(10), chat(&a, stream))
            .await
            .expect("the failed request must end, not hang");
        if !stream {
            assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        } else {
            assert!(body.contains("error") || st != StatusCode::OK, "{body}");
        }
        // the failure is not counted as still running, so unload and idle-unload are not blocked
        let m = metrics(&a).await;
        assert_eq!(m["live"]["running"], 0, "{m}");
        let (st, body) = chat(&a, stream).await;
        assert_eq!(st, StatusCode::OK, "next request works: {body}");
        assert!(stream || body.contains("fine"));
        let (st, b) = send(
            &a,
            Request::post("/unload")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{b}");
    }
}
