//! Hostile request bodies (hardening pass 10): every HTTP entry point must answer a typed client error, never a 5xx,
//! never a panic, for malformed JSON, wrong types, absurd numbers, invalid UTF-8 and hostile paths. This is the
//! black-box complement to the per-handler unit tests: it covers the extraction and parsing order of every route.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

fn app() -> Router {
    router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default())
}

async fn send(req: Request<Body>) -> (StatusCode, Vec<u8>) {
    let res = app().oneshot(req).await.expect("the router must not panic");
    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), 16 << 20)
        .await
        .expect("the response body must be readable");
    (status, body.to_vec())
}

async fn post(path: &str, body: &[u8]) -> (StatusCode, Vec<u8>) {
    let req = Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_vec()))
        .expect("a request builds");
    send(req).await
}

fn describe(path: &str, body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let text: String = text.chars().take(120).collect();
    format!("POST {path} with {text:?}")
}

/// Bodies that are not (or not a usable) request object.
fn bad_bodies(nested: &str) -> Vec<Vec<u8>> {
    vec![
        Vec::new(),
        b"not json".to_vec(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"\"x\"".to_vec(),
        b"123".to_vec(),
        b"{}".to_vec(),
        b"{\"messages\":null}".to_vec(),
        b"{\"messages\":\"no\"}".to_vec(),
        b"{\"messages\":[]}".to_vec(),
        b"{\"messages\":[{}]}".to_vec(),
        b"{\"messages\":[{\"role\":null,\"content\":null}]}".to_vec(),
        b"{\"messages\":[{\"role\":5,\"content\":7}]}".to_vec(),
        b"{\"model\":5,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}".to_vec(),
        b"{\"stream\":\"yes\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":-1}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1e30}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":18446744073709551615}"
            .to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":-1}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":1e9}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"top_k\":-5}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{}]}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":null}".to_vec(),
        b"{\"input\":{}}".to_vec(),
        b"{\"input\":[{}]}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":[{}]}]}".to_vec(),
        b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"extra\":true}".to_vec(),
        nested.as_bytes().to_vec(),
        vec![0xff, 0xfe, 0x00, 0x7b],
    ]
}

fn assert_not_5xx(path: &str, body: &[u8], status: StatusCode, reply: &[u8]) {
    // 501 is the deliberate "this build/feature does not implement it" answer (e.g. slot save is disabled); any other
    // 5xx from a malformed body is an internal failure, not a client error.
    assert!(
        !status.is_server_error() || status == StatusCode::NOT_IMPLEMENTED,
        "{} answered {status}: {}",
        describe(path, body),
        String::from_utf8_lossy(reply)
    );
}

// covers S12-R014, S12h-R010, ADR 0040
#[tokio::test(flavor = "multi_thread")]
async fn inference_endpoints_never_5xx_on_malformed_bodies() {
    let nested = format!("{{\"messages\":{}", "[".repeat(10_000));
    let bodies = bad_bodies(&nested);
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
    ] {
        for body in &bodies {
            let (status, reply) = post(path, body).await;
            assert_not_5xx(path, body, status, &reply);
        }
        // the clearly invalid bodies are refused, not silently treated as an empty conversation
        for body in [&b""[..], &b"not json"[..], &b"null"[..], &b"{}"[..]] {
            let (status, _) = post(path, body).await;
            assert!(
                status.is_client_error(),
                "{} accepted {:?} with {status}",
                describe(path, body),
                String::from_utf8_lossy(body)
            );
        }
    }
}

// covers S12f, S12h, S21-R007, S08-R016
#[tokio::test(flavor = "multi_thread")]
async fn control_endpoints_never_5xx_on_malformed_bodies() {
    let nested = format!("{{\"set\":{}", "[".repeat(10_000));
    let bodies = bad_bodies(&nested);
    for path in [
        "/settings",
        "/config",
        "/load",
        "/v1/load",
        "/unload",
        "/v1/unload",
        "/v1/vram",
        "/slots/0",
        "/slots/not-a-number",
        "/slots/999999999999999999999999",
    ] {
        for body in &bodies {
            let (status, reply) = post(path, body).await;
            assert_not_5xx(path, body, status, &reply);
        }
    }
}

// covers S12-R014, S01-R006
#[tokio::test(flavor = "multi_thread")]
async fn unknown_routes_and_hostile_asset_names_are_client_errors() {
    for path in [
        "/does-not-exist",
        "/v1/responses/abc",
        "/v1/responses/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        "/web/..%2f..%2fCargo.toml",
        "/web/%2e%2e%2fCargo.toml",
        "/fonts/..%2f..%2fCargo.toml",
        "/fonts/%00",
        "/web/%00",
    ] {
        let req = Request::get(path)
            .body(Body::empty())
            .expect("a request builds");
        let (status, body) = send(req).await;
        assert!(
            !status.is_server_error(),
            "GET {path} answered {status}: {}",
            String::from_utf8_lossy(&body)
        );
        assert_ne!(status, StatusCode::OK, "GET {path} reached a file");
    }
}

// covers S12h-R010
#[tokio::test(flavor = "multi_thread")]
async fn a_large_prompt_is_refused_by_the_text_budget_before_the_template_copies() {
    let text = "x".repeat((8 << 20) + 1);
    for (path, body) in [
        (
            "/v1/chat/completions",
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": text}]}),
        ),
        (
            "/v1/messages",
            serde_json::json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": text}]}),
        ),
        (
            "/v1/responses",
            serde_json::json!({"model": "m", "input": text}),
        ),
    ] {
        let (status, reply) = post(path, body.to_string().as_bytes()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
        assert!(
            String::from_utf8_lossy(&reply).contains("8 MiB"),
            "{path}: {}",
            String::from_utf8_lossy(&reply)
        );
    }
}

// covers S12h-R010
#[tokio::test(flavor = "multi_thread")]
async fn an_inference_body_over_16_mib_is_refused_before_it_is_buffered() {
    let big = vec![b' '; strata_server::INFERENCE_BODY_BYTES + 1];
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
    ] {
        let (status, body) = post(path, &big).await;
        assert_eq!(
            status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "POST {path}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    // a control route still takes the larger body (its handler ignores it)
    let (status, _) = post("/unload", &big).await;
    assert_ne!(status, StatusCode::PAYLOAD_TOO_LARGE);
}

// covers S12h-R010
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn more_inference_requests_than_permits_all_complete() {
    let app = app();
    let body = br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#.to_vec();
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..(strata_server::INFERENCE_CONCURRENCY + 8) {
        let app = app.clone();
        let body = body.clone();
        set.spawn(async move {
            let req = Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .expect("a request builds");
            app.oneshot(req)
                .await
                .expect("the router must not panic")
                .status()
        });
    }
    while let Some(status) = set.join_next().await {
        assert_eq!(status.expect("the task must finish"), StatusCode::OK);
    }
}

// covers S12-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_deeply_nested_body_is_a_400_not_a_stack_overflow() {
    let nested = format!("{}{}", "[".repeat(10_000), "]".repeat(10_000));
    let (status, body) = post("/v1/chat/completions", nested.as_bytes()).await;
    assert!(
        !status.is_server_error(),
        "answered {status}: {}",
        String::from_utf8_lossy(&body)
    );
    // serde_json's own recursion limit rejects the body; the exact 4xx is the extractor's choice.
    assert!(status.is_client_error(), "answered {status}");
}

// covers S12h-R006
#[tokio::test(flavor = "multi_thread")]
async fn a_non_json_content_type_still_gets_a_typed_parse_error() {
    for (path, body) in [
        ("/v1/chat/completions", &b"not json"[..]),
        ("/v1/messages", &b"{\"messages\":[]}"[..]),
        ("/settings", &b"{\"defaults\":5}"[..]),
    ] {
        let req = Request::post(path)
            .header(header::CONTENT_TYPE, "text/plain")
            .body(Body::from(body.to_vec()))
            .expect("a request builds");
        let (status, reply) = send(req).await;
        assert!(
            !status.is_server_error(),
            "POST {path} answered {status}: {}",
            String::from_utf8_lossy(&reply)
        );
    }
}
