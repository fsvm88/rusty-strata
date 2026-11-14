//! S12-R015: `return_progress` puts llama.cpp-style `prompt_progress` on the stream while the prompt is read.
#![allow(missing_docs)]

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn stream(extra: Value) -> Vec<String> {
    let e = Arc::new(
        MockEngine::new(&["</think>fine"]).with_prefill_steps(5, Duration::from_millis(150)),
    );
    let mut body = json!({"messages": [{"role": "user", "content": "a prompt of some length"}], "stream": true});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    let res = router(e, ServerConfig::default())
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let raw =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

// covers S12-R016
#[tokio::test(flavor = "multi_thread")]
async fn dropping_the_stream_during_prefill_cancels_the_prompt_read() {
    use strata_server::engine::Finish;
    // 50 slices x 100 ms: without cancellation the prompt read takes 5 s after the client is gone
    let e = Arc::new(
        MockEngine::new(&["</think>fine"]).with_prefill_steps(50, Duration::from_millis(100)),
    );
    let res = router(e.clone(), ServerConfig::default())
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "a prompt of some length"}],
                        "stream": true, "return_progress": true})
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    // the SSE body is dropped without a byte read: the guard inside the event stream must set the cancel flag
    drop(res);
    for _ in 0..100 {
        if let Some(st) = *e.last_stats.lock().unwrap() {
            assert_eq!(st.finish, Finish::Cancelled, "the prefill was cancelled");
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "the engine never recorded the cancelled prefill (the client's disconnect was not seen)"
    );
}

// covers S12-R015
#[tokio::test(flavor = "multi_thread")]
async fn progress_chunks_arrive_before_the_answer_and_only_when_asked() {
    let events = stream(json!({"return_progress": true})).await;
    assert_eq!(events.last().unwrap(), "[DONE]", "nothing after [DONE]");
    let json_events: Vec<Value> = events
        .iter()
        .filter(|e| e.starts_with('{'))
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let progress: Vec<&Value> = json_events
        .iter()
        .filter(|e| e.get("prompt_progress").is_some())
        .collect();
    assert!(progress.len() >= 2, "several progress reports: {events:?}");
    let mut last: Option<u64> = None;
    for p in &progress {
        let pp = &p["prompt_progress"];
        assert!(pp["total"].as_u64().unwrap() > 0);
        assert_eq!(pp["cache"], 0);
        let now = pp["processed"].as_u64().unwrap();
        assert!(
            last.is_none_or(|l| now > l),
            "processed only grows: {last:?} -> {now}"
        );
        assert!(pp["processed"].as_u64().unwrap() < pp["total"].as_u64().unwrap());
        assert!(pp["time_ms"].is_u64());
        assert_eq!(
            p["choices"][0]["delta"],
            json!({}),
            "an empty delta, so clients that ignore the field ignore the chunk"
        );
        last = Some(now);
    }
    let first_content = json_events
        .iter()
        .position(|e| {
            e["choices"][0]["delta"]
                .get("content")
                .is_some_and(|c| c != "")
        })
        .unwrap();
    let last_progress = json_events
        .iter()
        .rposition(|e| e.get("prompt_progress").is_some())
        .unwrap();
    assert!(
        last_progress < first_content,
        "progress comes while the prompt is read, before the answer"
    );
    // not asked for: no such field anywhere
    let plain = stream(json!({})).await;
    assert!(
        plain.iter().all(|e| !e.contains("prompt_progress")),
        "{plain:?}"
    );
    // asked for but not streaming: ignored
    let e = Arc::new(MockEngine::new(&["</think>fine"]));
    let res = router(e, ServerConfig::default())
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(json!({"messages": [{"role": "user", "content": "x"}], "return_progress": true}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
}
