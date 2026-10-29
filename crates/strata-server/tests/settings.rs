//! S13-R009 and friends: server-side defaults from the configuration.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{SamplingDefaults, ServerConfig, router};
use tower::ServiceExt;

async fn call(a: &Router, req: Request<Body>) -> (StatusCode, String) {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    (
        st,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
    )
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

fn cfg() -> ServerConfig {
    ServerConfig {
        sampling: SamplingDefaults {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(10),
            min_p: Some(0.05),
            seed: Some(42),
            ..Default::default()
        },
        ..ServerConfig::default()
    }
}

// covers S13-R009
#[tokio::test(flavor = "multi_thread")]
async fn config_sampling_fills_what_the_request_leaves_out_on_every_api() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/messages",
            json!({"max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        ("/v1/responses", json!({"input": "hi"})),
    ] {
        let e = Arc::new(MockEngine::new(&["ok"]));
        let a = router(e.clone(), cfg());
        let (st, b) = post(&a, path, &body).await;
        assert_eq!(st, StatusCode::OK, "{path}: {b}");
        let s = e.seen.lock().unwrap().last().unwrap().sampling;
        assert!((s.temperature - 0.7).abs() < 1e-6, "{path}");
        assert!(
            (s.top_p - 0.9).abs() < 1e-6 && s.top_k == 10 && s.seed == 42,
            "{path}"
        );
        assert!((s.min_p - 0.05).abs() < 1e-6, "{path}");
        // the request wins
        let mut over = body.clone();
        over["temperature"] = json!(0.2);
        over["top_k"] = json!(5);
        post(&a, path, &over).await;
        let s = e.seen.lock().unwrap().last().unwrap().sampling;
        assert!(
            (s.temperature - 0.2).abs() < 1e-6 && s.top_k == 5 && (s.top_p - 0.9).abs() < 1e-6,
            "{path}"
        );
    }
}

// covers S13-R009
#[tokio::test(flavor = "multi_thread")]
async fn without_config_the_request_stays_greedy() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    post(
        &router(e.clone(), ServerConfig::default()),
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(e.seen.lock().unwrap()[0].sampling.temperature, 0.0);
}

// covers S13-R001
#[tokio::test(flavor = "multi_thread")]
async fn aliases_are_listed_and_deduplicated() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    let a = router(
        e,
        ServerConfig {
            aliases: vec!["gpt-4".into(), "mock-model".into(), "claude".into()],
            ..ServerConfig::default()
        },
    );
    let (_, b) = call(&a, Request::get("/v1/models").body(Body::empty()).unwrap()).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    let ids: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["mock-model", "gpt-4", "claude"]);
}

// covers S13-R001
#[tokio::test(flavor = "multi_thread")]
async fn fit_max_tokens_shortens_instead_of_refusing() {
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100000});
    let strict = router(
        Arc::new(MockEngine::new(&["ok"]).with_context(512)),
        ServerConfig::default(),
    );
    assert_eq!(
        post(&strict, "/v1/chat/completions", &body).await.0,
        StatusCode::BAD_REQUEST
    );
    let e = Arc::new(MockEngine::new(&["ok"]).with_context(512));
    let fit = router(
        e.clone(),
        ServerConfig {
            fit_max_tokens: true,
            ..ServerConfig::default()
        },
    );
    let (st, b) = post(&fit, "/v1/chat/completions", &body).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let r = e.seen.lock().unwrap()[0].clone();
    assert_eq!(r.ids.len() + r.max_new, 512);
}
