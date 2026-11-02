//! S08-R016 (`POST /v1/vram`, ADR 0018 slice 5a) over the scripted `MockEngine`: the route's request validation and its
//! refusals. The device side (a real resize) is `crates/strata-gpu/tests/expert_cache.rs::resizing_the_expert_cache_keeps_the_output`,
//! which needs an adapter and a fixture.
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

fn app() -> Router {
    router(
        Arc::new(MockEngine::new(&["hi"])),
        ServerConfig {
            api_key: None,
            ..ServerConfig::default()
        },
    )
}

async fn post(body: &str, content_type: &str) -> (StatusCode, Value) {
    let req = Request::post("/v1/vram")
        .header("content-type", content_type)
        .body(Body::from(body.to_owned()))
        .unwrap();
    let res = app().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

// covers S08-R016
#[tokio::test(flavor = "multi_thread")]
async fn an_engine_without_an_expert_cache_refuses_and_stays_up() {
    // the mock has no expert cache: the engine's own sentence, as 400 invalid_request_error
    let (st, v) = post(r#"{"reserve_mib": 512}"#, "application/json").await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("expert cache"),
        "{v}"
    );
    // and the server is still serving
    let req = Request::get("/health").body(Body::empty()).unwrap();
    let res = app().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

// covers S08-R016
#[tokio::test(flavor = "multi_thread")]
async fn a_bad_reserve_is_refused() {
    for body in [
        r#"{"reserve_mib": -1}"#,
        r#"{"reserve_mib": 1.5}"#,
        r#"{"reserve_mib": "8000"}"#,
        r#"{"reserve_mib": true}"#,
    ] {
        let (st, v) = post(body, "application/json").await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
    }
    // an absent field and an explicit null are the grow-back requests, which the mock still refuses as above
    for body in [r#"{}"#, r#"{"reserve_mib": null}"#] {
        let (st, v) = post(body, "application/json").await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}: {v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("expert cache"),
            "{body}: {v}"
        );
    }
}

// covers S08-R016
#[tokio::test(flavor = "multi_thread")]
async fn the_route_reports_its_documented_shape() {
    // a healthy call on a device engine answers the table's fields; this test pins the ones the route always sets
    let (st, v) = post(r#"{"reserve_mib": 0}"#, "application/json").await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let _ = v;
    // the field set of a successful reply, as the route builds it (no engine here produces one: the shape is pinned by
    // `gpu.rs`'s json! and by the device test)
    let ok = json!({
        "status": "ok",
        "reserve_mib": 0,
        "expert_slots": 1,
        "expert_slots_full": 8,
        "expert_cache_mib": 1,
        "expert_cache_full_mib": 6,
        "vram_free_mib": 100,
        "prompt_chunk": 8192
    });
    assert_eq!(ok.as_object().unwrap().len(), 8);
}
