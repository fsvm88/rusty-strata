//! S12c-R013: Codex thread-title turns answered without the engine.
#![allow(missing_docs)]

mod common;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::http::{events, post_responses};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::responses::{is_thread_title, title_text};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn get(a: &Router, path: &str) -> (StatusCode, Value) {
    let res = a
        .clone()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let st = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (st, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn app(e: Arc<MockEngine>, titles: bool) -> Router {
    router(
        e,
        ServerConfig {
            codex_thread_titles: titles,
            ..ServerConfig::default()
        },
    )
}

fn title_request(input: Value) -> Value {
    let meta = json!({"thread_source": "thread_title"}).to_string();
    json!({
        "model": "m",
        "instructions": "You are Codex",
        "tools": [],
        "client_metadata": {"x-codex-turn-metadata": meta},
        "input": input,
    })
}

fn ran(e: &MockEngine) -> usize {
    e.seen.lock().unwrap().len()
}

// covers S12c-R013
#[test]
fn title_text_uses_the_user_prompt_line_and_strips_wrapping() {
    let body = json!({"input": [{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "Generate a concise title.\n\nUser prompt:\n  \"`只回四個字然後停：傾印測試`\"  "}]}]});
    assert_eq!(title_text(&body), "只回四個字然後停：傾印測試");
    assert_eq!(
        title_text(&json!({"input": "User prompt:\n  'quoted'  "})),
        "quoted"
    );
}

// covers S12c-R013
#[test]
fn title_text_drops_trailing_punctuation_and_cuts_to_36_characters() {
    assert_eq!(
        title_text(&json!({"input": "User prompt:\nWhat is in a.txt?！。"})),
        "What is in a.txt"
    );
    assert_eq!(
        title_text(&json!({"input": "User prompt:\nA title，；：。！？"})),
        "A title"
    );
    let long = format!("User prompt:\n{}。", "甲".repeat(40));
    assert_eq!(title_text(&json!({"input": long})), "甲".repeat(36));
}

// covers S12c-R013
#[test]
fn title_text_skips_blank_lines_and_defaults_to_untitled() {
    assert_eq!(
        title_text(&json!({"input": "\n\n  \n  A title  \nsecond"})),
        "A title"
    );
    assert_eq!(title_text(&json!({"input": "\n \n"})), "Untitled");
    assert_eq!(title_text(&json!({"input": ""})), "Untitled");
    assert_eq!(title_text(&json!({"input": "User prompt:"})), "Untitled");
    assert_eq!(title_text(&json!({"input": []})), "Untitled");
    assert_eq!(title_text(&json!({})), "Untitled");
}

// covers S12c-R013
#[test]
fn title_text_joins_user_content_parts_only() {
    let body = json!({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": " "},
            {"type": "input_text", "text": "from the parts"}]},
        {"type": "message", "role": "assistant", "content": "not this"},
        {"type": "message", "role": "user", "content": "nor this"}]});
    assert_eq!(title_text(&body), "from the parts");
}

// covers S12c-R013
#[test]
fn detection_reads_only_a_valid_thread_source() {
    let with = |raw: &str| json!({"client_metadata": {"x-codex-turn-metadata": raw}});
    assert!(is_thread_title(&with(
        &json!({"thread_source": "thread_title"}).to_string()
    )));
    assert!(!is_thread_title(&json!({})));
    assert!(!is_thread_title(&json!({"client_metadata": {}})));
    assert!(!is_thread_title(&json!({"client_metadata": {
        "x-codex-turn-metadata": 5
    }})));
    assert!(!is_thread_title(&with("not json")));
    assert!(!is_thread_title(&with(
        &json!([{"thread_source": "thread_title"}]).to_string()
    )));
    assert!(!is_thread_title(&with(
        &json!({"thread_source": "turn"}).to_string()
    )));
}

// covers S12c-R013
#[tokio::test(flavor = "multi_thread")]
async fn a_thread_title_is_answered_without_the_engine() {
    let e = Arc::new(MockEngine::new(&["engine answer"]));
    let a = app(e.clone(), true);
    let (st, body) =
        post_responses(&a, &title_request(json!("User prompt:\nWhat is in a.txt?"))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(ran(&e), 0, "the engine must not run");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "completed");
    assert_eq!(v["output"].as_array().unwrap().len(), 1);
    assert_eq!(v["output"][0]["type"], "message");
    assert_eq!(v["output"][0]["role"], "assistant");
    assert_eq!(v["output"][0]["content"][0]["type"], "output_text");
    let text = v["output"][0]["content"][0]["text"].as_str().unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(text).unwrap(),
        json!({"title": "What is in a.txt"})
    );
    assert_eq!(
        v["usage"],
        json!({"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0},
               "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0},
               "total_tokens": 0})
    );
}

// covers S12c-R013
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_thread_title_has_the_ordinary_event_order() {
    let e = Arc::new(MockEngine::new(&["engine answer"]));
    let a = app(e.clone(), true);
    let mut req = title_request(json!("User prompt:\n只回四個字然後停：傾印測試"));
    req["stream"] = json!(true);
    let (st, body) = post_responses(&a, &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(ran(&e), 0, "the engine must not run");
    let evs = events(&body);
    let types: Vec<&str> = evs.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(
        types,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let delta = evs
        .iter()
        .find(|e| e["type"] == "response.output_text.delta")
        .unwrap();
    assert_eq!(
        delta["delta"],
        json!({"title": "只回四個字然後停：傾印測試"}).to_string()
    );
    assert_eq!(
        evs.last().unwrap()["response"]["usage"],
        json!({"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0},
               "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0},
               "total_tokens": 0})
    );
    assert_eq!(
        evs.iter()
            .map(|e| e["sequence_number"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        (0..9).collect::<Vec<_>>()
    );
}

// covers S12c-R013 S15-R007
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_thread_title_finishes_its_monitor_record() {
    let e = Arc::new(MockEngine::new(&["engine answer"]));
    let a = router(
        e,
        ServerConfig {
            codex_thread_titles: true,
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    let mut req = title_request(json!("User prompt:\nhello"));
    req["stream"] = json!(true);
    let (st, body) = post_responses(&a, &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let (st, v) = get(&a, "/api/requests").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let r = &v["requests"][0];
    assert_eq!(r["state"], "completed", "{v}");
    assert_eq!(r["http_status"], 200, "{v}");
    assert!(
        r["finished_at"].is_u64(),
        "a synthetic answer must not stay queued forever: {v}"
    );
}

// covers S12c-R013
#[tokio::test(flavor = "multi_thread")]
async fn with_the_option_off_the_same_request_reaches_the_engine() {
    let e = Arc::new(MockEngine::new(&["Let me think.</think>\n\nHello!"]));
    let a = app(e.clone(), false);
    let (st, body) = post_responses(&a, &title_request(json!("User prompt:\nhello"))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(ran(&e), 1);
    let v: Value = serde_json::from_str(&body).unwrap();
    let text = v["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "message")
        .unwrap()["content"][0]["text"]
        .clone();
    assert_eq!(text, "Hello!");
}

// covers S12c-R013
#[tokio::test(flavor = "multi_thread")]
async fn an_invalid_thread_title_is_still_a_400() {
    let e = Arc::new(MockEngine::new(&["x"]));
    let a = app(e.clone(), true);
    let meta = json!({"thread_source": "thread_title"}).to_string();
    let (st, body) = post_responses(
        &a,
        &json!({"model": "m", "client_metadata": {"x-codex-turn-metadata": meta}}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["param"], "input");
    assert_eq!(ran(&e), 0);
}

// covers S12c-R013
#[tokio::test(flavor = "multi_thread")]
async fn an_ordinary_request_after_a_title_is_unaffected() {
    let e = Arc::new(MockEngine::new(&["Let me think.</think>\n\nHello!"]));
    let a = app(e.clone(), true);
    let (st, _) = post_responses(&a, &title_request(json!("User prompt:\nA title"))).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ran(&e), 0);
    let (st, body) = post_responses(&a, &json!({"model": "m", "input": "Hi"})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(ran(&e), 1);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "completed");
    assert_eq!(v["output"][1]["content"][0]["text"], "Hello!");
}
