//! Configured model aliases in `GET /v1/models` (S12) and `GET /props?model=` (S15-R020).

mod common;

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};

fn app() -> Router {
    router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            aliases: vec!["other-name".to_owned()],
            ..ServerConfig::default()
        },
    )
}

async fn get(path: &str) -> (StatusCode, serde_json::Value) {
    let req = Request::get(path).body(Body::empty()).unwrap();
    common::http::send_json_value(&app(), req).await
}

#[tokio::test(flavor = "multi_thread")]
async fn an_alias_says_which_model_it_is() {
    let (status, v) = get("/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    assert!(v["data"][0].get("alias_of").is_none(), "{v}");
    assert_eq!(v["data"][1]["id"], "other-name");
    assert_eq!(v["data"][1]["alias_of"], "mock-model");
}

// covers S15-R020
#[tokio::test(flavor = "multi_thread")]
async fn props_answers_for_an_alias_and_not_for_other_names() {
    for (name, want) in [
        ("mock-model", StatusCode::OK),
        ("other-name", StatusCode::OK),
        ("unknown", StatusCode::NOT_FOUND),
    ] {
        let (status, v) = get(&format!("/props?model={name}")).await;
        assert_eq!(status, want, "{name}: {v}");
    }
}
