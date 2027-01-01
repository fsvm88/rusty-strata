//! The inference routes' permit: a streamed answer keeps it until its body is gone (S12h-R010), and a request body that
//! does not arrive within the read deadline is dropped so it cannot keep it (S12-R018).

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::StatusCode;
use serde_json::json;
use strata_server::engine::MockEngine;
use strata_server::{INFERENCE_CONCURRENCY, ServerConfig, router};
use tower::ServiceExt;

fn app(body_read_timeout: Option<Duration>) -> Router {
    router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            body_read_timeout,
            ..ServerConfig::default()
        },
    )
}

fn count_tokens() -> axum::http::Request<Body> {
    common::http::json_request(
        "/v1/messages/count_tokens",
        &json!({"messages": [{"role": "user", "content": "hi"}]}),
    )
}

// covers S12h-R010
#[tokio::test(flavor = "multi_thread")]
async fn an_open_stream_keeps_its_inference_permit() {
    let app = app(None);
    let mut open = Vec::new();
    for _ in 0..INFERENCE_CONCURRENCY {
        let req = common::http::json_request(
            "/v1/chat/completions",
            &json!({"stream": true, "messages": [{"role": "user", "content": "hi"}]}),
        );
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        open.push(res);
    }
    let waiting = app.clone().oneshot(count_tokens());
    tokio::pin!(waiting);
    assert!(
        tokio::time::timeout(Duration::from_millis(300), &mut waiting)
            .await
            .is_err(),
        "every permit is held by an unread stream"
    );
    // a client going away frees its permit
    open.pop();
    let res = tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .expect("a dropped stream frees a permit")
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

/// A body that never sends anything.
fn stalled() -> axum::http::Request<Body> {
    let never = tokio_stream::pending::<Result<Bytes, std::io::Error>>();
    common::http::post_request(
        "/v1/messages/count_tokens",
        Body::from_stream(never),
        Some("application/json"),
        &[],
    )
}

// covers S12-R018
#[tokio::test(flavor = "multi_thread")]
async fn stalled_uploads_are_dropped_and_free_their_permits() {
    let app = app(Some(Duration::from_millis(200)));
    // each task drops its response, as a server that has written it does
    let stalled: Vec<_> = (0..INFERENCE_CONCURRENCY)
        .map(|_| {
            let answer = app.clone().oneshot(stalled());
            tokio::spawn(async move { answer.await.unwrap().status() })
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let res = tokio::time::timeout(Duration::from_secs(10), app.clone().oneshot(count_tokens()))
        .await
        .expect("the stalled uploads time out")
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    for s in stalled {
        let status = tokio::time::timeout(Duration::from_secs(10), s)
            .await
            .unwrap()
            .unwrap();
        assert!(status.is_client_error(), "{status}");
    }
}
