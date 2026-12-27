//! S15: metrics, status, props and slots.
#![allow(missing_docs)]

mod common;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::{CALL, REST};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn call(a: &Router, req: Request<Body>) -> (StatusCode, String, Option<String>) {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    let ct = res
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    (
        st,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
        ct,
    )
}

async fn get(
    a: &Router,
    path: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, String, Option<String>) {
    let mut r = Request::get(path);
    for (k, v) in headers {
        r = r.header(*k, *v);
    }
    call(a, r.body(Body::empty()).unwrap()).await
}

async fn chat(a: &Router, text: &str) -> Value {
    let body = json!({"messages": [{"role": "user", "content": text}]});
    let (_, b, _) = call(
        a,
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await;
    serde_json::from_str(&b).unwrap()
}

fn app(script: &[&str]) -> Router {
    router(Arc::new(MockEngine::new(script)), ServerConfig::default())
}

// covers S15-R006
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_request_is_not_counted_as_a_success() {
    let e = Arc::new(MockEngine::new(&["x"]));
    e.panic_on_next();
    let a = router(e, ServerConfig::default());
    let _ = chat(&a, "hi").await;
    let (_, text, _) = get(&a, "/metrics", &[("accept", "text/plain")]).await;
    assert!(
        text.contains(r#"vllm:request_success_total{model_name="mock-model"} 0"#),
        "{text}"
    );
    assert!(
        text.contains(r#"strata:errors_total{model_name="mock-model",kind="engine"} 1"#),
        "{text}"
    );
}

// covers S15-R001
// covers S15-R004
// covers S15-R024
#[tokio::test(flavor = "multi_thread")]
async fn json_metrics_count_each_finished_request_once() {
    let a = app(&["</think>one two three"]);
    let (_, body, ct) = get(&a, "/metrics", &[]).await;
    let m: Value = serde_json::from_str(&body).unwrap();
    assert!(ct.unwrap().starts_with("application/json"));
    assert_eq!(m["engine"]["model"], "mock-model");
    assert_eq!(m["engine"]["max_context"], 4096);
    assert_eq!(m["live"]["state"], "idle");
    assert_eq!(m["totals"]["requests"], 0);
    let r1 = chat(&a, "hello").await;
    let r2 = chat(&a, "hello again").await;
    let m: Value = serde_json::from_str(&get(&a, "/metrics", &[]).await.1).unwrap();
    let t = &m["totals"];
    assert_eq!(t["requests"], 2);
    let p = r1["usage"]["prompt_tokens"].as_u64().unwrap()
        + r2["usage"]["prompt_tokens"].as_u64().unwrap();
    let o = r1["usage"]["completion_tokens"].as_u64().unwrap()
        + r2["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(
        (
            t["prompt_tokens"].as_u64().unwrap(),
            t["output_tokens"].as_u64().unwrap()
        ),
        (p, o)
    );
    // the second prompt opens like the first, so the cache reports reused tokens (S15-R024); no drafts without MTP
    assert!(t["reused"].as_u64().unwrap() > 0, "{t}");
    assert_eq!(
        (t["drafts_offered"].clone(), t["drafts_accepted"].clone()),
        (json!(0), json!(0))
    );
    let reqs = m["requests"].as_array().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["state"], "completed", "newest first");
    assert_eq!(reqs[0]["path"], "/v1/chat/completions");
    assert!(
        m.get("hardware").is_none(),
        "unknown hardware is omitted, never faked"
    );
}

// covers S15-R022
#[tokio::test(flavor = "multi_thread")]
async fn live_state_and_queue_are_visible_while_busy() {
    let long = format!("</think>{}", "x".repeat(300));
    let e = Arc::new(MockEngine::new(&[long.as_str()]).with_delay(Duration::from_millis(10)));
    let a = router(e, ServerConfig::default());
    let body = json!({"messages": [{"role": "user", "content": "hi"}]});
    let mk = || {
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let (a1, a2) = (a.clone(), a.clone());
    let (r1, r2) = (mk(), mk());
    let h1 = tokio::spawn(async move { call(&a1, r1).await.0 });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let h2 = tokio::spawn(async move { call(&a2, r2).await.0 });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let m: Value = serde_json::from_str(&get(&a, "/metrics", &[]).await.1).unwrap();
    assert_eq!(m["live"]["state"], "generating");
    assert_eq!(m["live"]["running"], 1);
    assert_eq!(
        m["live"]["queued"], 1,
        "the second request waits for the first"
    );
    let s: Value = serde_json::from_str(&get(&a, "/status", &[]).await.1).unwrap();
    assert_eq!(s["busy"], true);
    assert_eq!(s["queued"], 1);
    let sl: Value = serde_json::from_str(&get(&a, "/slots", &[]).await.1).unwrap();
    assert_eq!(sl[0]["is_processing"], true);
    assert_eq!(h1.await.unwrap(), StatusCode::OK);
    assert_eq!(h2.await.unwrap(), StatusCode::OK);
    let m: Value = serde_json::from_str(&get(&a, "/metrics", &[]).await.1).unwrap();
    assert_eq!(
        (m["live"]["state"].clone(), m["totals"]["requests"].clone()),
        (json!("idle"), json!(2))
    );
}

// covers S15-R002
#[tokio::test(flavor = "multi_thread")]
async fn prometheus_text_format() {
    let a = app(&["</think>hello there"]);
    chat(&a, "x").await;
    chat(&a, "y").await;
    for headers in [
        vec![("accept", "text/plain")],
        vec![("accept", "application/openmetrics-text; version=1.0.0")],
    ] {
        let (st, text, ct) = get(&a, "/metrics", &headers).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(ct.unwrap(), "text/plain; version=0.0.4; charset=utf-8");
        check_exposition(&text);
    }
    let (_, text, _) = get(&a, "/metrics?format=prometheus", &[]).await;
    check_exposition(&text);
    // JSON stays the default
    assert!(
        get(&a, "/metrics", &[("accept", "*/*")])
            .await
            .1
            .starts_with('{')
    );
}

fn check_exposition(text: &str) {
    let lab = r#"{model_name="mock-model"}"#;
    for name in [
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:request_success_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:num_preemptions_total",
    ] {
        assert!(
            text.contains(&format!("# HELP {name} ")) && text.contains(&format!("# TYPE {name} ")),
            "{name}"
        );
        assert!(
            text.lines()
                .any(|l| l.starts_with(&format!("{name}{lab} "))),
            "{name} sample"
        );
    }
    assert!(text.contains(&format!("vllm:request_success_total{lab} 2")));
    // one HELP and one TYPE per family
    let mut helps = std::collections::HashSet::new();
    for l in text.lines().filter(|l| l.starts_with("# HELP ")) {
        assert!(
            helps.insert(l.split(' ').nth(2).unwrap().to_owned()),
            "duplicate HELP: {l}"
        );
    }
    // histograms: cumulative buckets, +Inf bucket == count, sum present
    for h in [
        "vllm:time_to_first_token_seconds",
        "vllm:inter_token_latency_seconds",
        "vllm:e2e_request_latency_seconds",
    ] {
        assert!(text.contains(&format!("# TYPE {h} histogram")));
        let buckets: Vec<(String, f64)> = text
            .lines()
            .filter(|l| l.starts_with(&format!("{h}_bucket{{")))
            .map(|l| {
                (
                    l.split("le=\"")
                        .nth(1)
                        .unwrap()
                        .split('"')
                        .next()
                        .unwrap()
                        .to_owned(),
                    l.rsplit(' ').next().unwrap().parse().unwrap(),
                )
            })
            .collect();
        assert_eq!(buckets.len(), 23, "{h}: 22 bounds + +Inf");
        assert!(
            buckets.windows(2).all(|w| w[0].1 <= w[1].1),
            "{h} buckets are cumulative"
        );
        assert_eq!(buckets.last().unwrap().0, "+Inf");
        let count: f64 = text
            .lines()
            .find(|l| l.starts_with(&format!("{h}_count{lab} ")))
            .unwrap()
            .rsplit(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(buckets.last().unwrap().1, count);
        assert!(text.contains(&format!("{h}_sum{lab} ")));
    }
    assert!(
        text.contains("le=\"0.001\"") && text.contains("le=\"2560.0\"")
            || text.contains("le=\"2560\"")
    );
    assert!(text.contains("strata:live_state"), "strata families exist");
    assert!(text.ends_with('\n'));
}

// covers S15-R020
// covers S15-R021
#[tokio::test(flavor = "multi_thread")]
async fn props_and_slots() {
    let a = app(&["</think>ok"]);
    let (st, body, _) = get(&a, "/props", &[]).await;
    assert_eq!(st, StatusCode::OK);
    let p: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(p["default_generation_settings"]["n_ctx"], 4096);
    assert!(
        p["default_generation_settings"]["params"]
            .get("temperature")
            .is_some()
    );
    assert_eq!(
        (
            p["total_slots"].clone(),
            p["model_alias"].clone(),
            p["modalities"]["vision"].clone()
        ),
        (json!(1), json!("mock-model"), json!(false))
    );
    assert!(p["chat_template"].as_str().unwrap().contains("im_start"));
    assert!(p["chat_template_caps"].is_object());
    assert_eq!(
        get(&a, "/props?model=mock-model", &[]).await.0,
        StatusCode::OK
    );
    assert_eq!(
        get(&a, "/props?model=other", &[]).await.0,
        StatusCode::NOT_FOUND
    );
    let r = chat(&a, "hello slot").await;
    let sl: Value = serde_json::from_str(&get(&a, "/slots", &[]).await.1).unwrap();
    assert_eq!(sl[0]["id"], 0);
    assert_eq!(sl[0]["n_ctx"], 4096);
    assert_eq!(sl[0]["is_processing"], false);
    assert_eq!(
        sl[0]["n_prompt_tokens"], r["usage"]["prompt_tokens"],
        "kept after the request ends"
    );
}

// covers S15-R003
#[tokio::test(flavor = "multi_thread")]
async fn status_and_authorization() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let a = router(
        e,
        ServerConfig {
            api_key: Some("k".into()),
            ..ServerConfig::default()
        },
    );
    for path in ["/metrics", "/status", "/props", "/slots"] {
        assert_eq!(
            get(&a, path, &[]).await.0,
            StatusCode::UNAUTHORIZED,
            "{path}"
        );
        assert_eq!(
            get(&a, path, &[("authorization", "Bearer k")]).await.0,
            StatusCode::OK,
            "{path}"
        );
    }
    assert_eq!(
        get(&a, "/metrics", &[("accept", "text/plain")]).await.0,
        StatusCode::UNAUTHORIZED
    );
    let s: Value =
        serde_json::from_str(&get(&a, "/status", &[("x-api-key", "k")]).await.1).unwrap();
    assert_eq!(s["busy"], false);
}

// covers S15-R007
// covers S12-R019
#[tokio::test(flavor = "multi_thread")]
async fn the_monitor_keeps_the_last_hundred_requests_and_finds_one_by_id() {
    let a = router(
        Arc::new(MockEngine::new(&["</think>ok"])),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    for i in 0..105 {
        chat(&a, &format!("request {i}")).await;
    }
    let (st, body, _) = get(&a, "/api/requests", &[]).await;
    assert_eq!(st, StatusCode::OK);
    let reqs: Value = serde_json::from_str(&body).unwrap();
    let list = reqs["requests"].as_array().unwrap();
    // 105 requests ran, ids 1..=105: the ring keeps 100, newest first
    assert_eq!(list.len(), 100, "ring bound (RING = 100)");
    assert_eq!(list[0]["id"], 105, "newest first");
    assert_eq!(list[99]["id"], 6, "the five oldest were dropped");
    assert!(list.iter().all(|r| r["state"] == "completed"));
    let all: Value = serde_json::from_str(&get(&a, "/metrics?requests=all", &[]).await.1).unwrap();
    assert_eq!(all["requests"].as_array().unwrap().len(), 100);
    let (st, one, _) = get(&a, "/api/requests?id=6", &[]).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(serde_json::from_str::<Value>(&one).unwrap()["id"], 6);
    let (st, gone, _) = get(&a, "/api/requests?id=5", &[]).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(
        serde_json::from_str::<Value>(&gone).unwrap()["error"]["type"],
        "not_found_error"
    );

    // a configured key guards the monitor like /metrics
    let keyed = router(
        Arc::new(MockEngine::new(&["</think>ok"])),
        ServerConfig {
            api_key: Some("k".into()),
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    assert_eq!(
        get(&keyed, "/api/requests", &[]).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        get(&keyed, "/api/requests", &[("authorization", "Bearer k")])
            .await
            .0,
        StatusCode::OK
    );
}

// covers S12-R019
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_mid_stream_is_recorded_as_disconnected() {
    // a long slow reply: the client reads one frame and drops the response
    let words = vec!["word"; 400].join(" ");
    let engine =
        MockEngine::new(&[&format!("</think>{words}")]).with_delay(Duration::from_millis(10));
    let a = router(
        Arc::new(engine),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    let body = json!({"messages": [{"role": "user", "content": "go"}], "stream": true});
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
    let mut stream = res.into_body();
    let first = stream.frame().await.expect("a first frame").unwrap();
    assert!(first.is_data());
    drop(stream);
    // the engine notices the closed channel on its next piece and stops; the record then turns `disconnected`
    let mut state = String::new();
    for _ in 0..500 {
        let (_, b, _) = get(&a, "/api/requests", &[]).await;
        let v: Value = serde_json::from_str(&b).unwrap();
        state = v["requests"][0]["state"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        // queued/generating are still in flight; wait for a final state
        if !matches!(state.as_str(), "" | "queued" | "generating") {
            let tokens = v["requests"][0]["usage"]["completion_tokens"]
                .as_u64()
                .unwrap();
            assert!(
                tokens < 400,
                "the generation was cut short ({tokens} tokens)"
            );
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(state, "disconnected");
    let m: Value = serde_json::from_str(&get(&a, "/metrics", &[]).await.1).unwrap();
    assert_eq!(m["totals"]["requests"], 1, "counted once, as finished");
}

// covers S06-R016
#[test]
fn spec_decode_counters_add_up_the_drafts_of_finished_requests() {
    use strata_server::metrics::{Metrics, Outcome};
    let m = Metrics::new("mock-model", 1024);
    for (proposed, accepted) in [(5usize, 2usize), (4, 4)] {
        let id = m.begin("/v1/chat/completions", 4);
        m.drafts(id, proposed, accepted);
        m.end(id, "length", 3, Outcome::Completed);
    }
    let text = m.prometheus();
    let lab = r#"{model_name="mock-model"}"#;
    assert!(
        text.lines()
            .any(|l| l == format!("vllm:spec_decode_num_draft_tokens_total{lab} 9")),
        "{text}"
    );
    assert!(
        text.lines()
            .any(|l| l == format!("vllm:spec_decode_num_accepted_tokens_total{lab} 6")),
        "{text}"
    );
}

fn weather_tool() -> Value {
    json!({"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})
}

async fn totals(a: &Router) -> Value {
    let (_, b, _) = get(a, "/metrics", &[]).await;
    serde_json::from_str::<Value>(&b).unwrap()["totals"].clone()
}

// covers S15-R023
#[tokio::test(flavor = "multi_thread")]
async fn tool_call_counters_follow_the_kind_of_each_request() {
    let plain = format!("</think>{CALL}");
    let rescued = format!("Let me check.\n{CALL}\n</think>Checking.");
    let refused = format!("Let me check.\n{CALL} and I will guess.\n</think>It is sunny.");
    let a = router(
        Arc::new(MockEngine::new(&[
            plain.as_str(),
            rescued.as_str(),
            refused.as_str(),
            REST,
        ])),
        ServerConfig::default(),
    );
    let msgs = json!([{"role": "user", "content": "weather?"}]);
    let free = json!({"messages": msgs, "tools": [weather_tool()]});
    let forced = json!({"messages": msgs, "tools": [weather_tool()],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}});
    // (tool_calls, from_reasoning, refused, forced_tool_choice) after each request
    let steps = [
        (free.clone(), json!([1, 0, 0, 0])),
        (free.clone(), json!([2, 1, 0, 0])),
        (free.clone(), json!([2, 1, 1, 0])),
        (forced, json!([3, 1, 1, 1])),
    ];
    for (body, want) in steps {
        let (st, b, _) = call(
            &a,
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{b}");
        let t = totals(&a).await;
        let got = json!([
            t["tool_calls"],
            t["tool_calls_from_reasoning"],
            t["tool_calls_refused"],
            t["forced_tool_choice"]
        ]);
        assert_eq!(got, want, "{t}");
    }
    let (_, text, _) = get(&a, "/metrics", &[("accept", "text/plain")]).await;
    let lab = r#"{model_name="mock-model"}"#;
    for (name, v) in [
        ("strata:totals_tool_calls_total", 3),
        ("strata:totals_tool_calls_from_reasoning_total", 1),
        ("strata:totals_tool_calls_refused_total", 1),
        ("strata:totals_forced_tool_choice_total", 1),
    ] {
        assert!(
            text.lines().any(|l| l == format!("{name}{lab} {v}")),
            "{name}: {text}"
        );
    }
}

// covers S15-R023
// covers S15-R024
#[test]
fn tool_and_cache_counters_reach_json_and_prometheus() {
    use strata_server::metrics::{Extras, Metrics, Outcome};
    let m = Metrics::new("mock-model", 1024);
    let id = m.begin("/v1/chat/completions", 10);
    m.drafts(id, 5, 2);
    m.extras(
        id,
        Extras {
            reused: 4,
            first_reused: None,
            tool_calls: 2,
            rescued: 1,
            refused: 3,
            forced: true,
        },
    );
    m.end(id, "tool_calls", 3, Outcome::Completed);
    let t = m.json(false)["totals"].clone();
    assert_eq!(
        json!([
            t["reused"],
            t["drafts_offered"],
            t["drafts_accepted"],
            t["tool_calls"],
            t["tool_calls_from_reasoning"],
            t["tool_calls_refused"],
            t["forced_tool_choice"]
        ]),
        json!([4, 5, 2, 2, 1, 3, 1])
    );
    let text = m.prometheus();
    let lab = r#"{model_name="mock-model"}"#;
    for line in [
        format!("vllm:prefix_cache_hits_total{lab} 4"),
        format!("strata:totals_tool_calls_refused_total{lab} 3"),
        format!("strata:totals_forced_tool_choice_total{lab} 1"),
    ] {
        assert!(text.lines().any(|l| l == line), "{line}: {text}");
    }
}

/// The value of the sample whose series (name and labels) is `series`, if the text has it.
fn value_of(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .find_map(|l| l.strip_prefix(series)?.strip_prefix(' ')?.parse().ok())
}

// covers S15-R002
#[test]
fn live_gauges_follow_the_json_and_omit_what_is_unknown() {
    use strata_server::metrics::{Metrics, Outcome};
    let lab = r#"model_name="mock-model""#;
    let m = Metrics::new("mock-model", 1024);
    // idle: rates are 0, the one slot is idle, the last record does not exist yet
    let text = m.prometheus();
    assert_eq!(
        value_of(&text, &format!("strata:live_tok_s{{{lab}}}")),
        Some(0.0)
    );
    assert_eq!(
        value_of(&text, &format!("strata:live_prefill_tok_s_mean{{{lab}}}")),
        Some(0.0)
    );
    assert_eq!(
        value_of(&text, &format!("strata:live_slots{{{lab},state=\"idle\"}}")),
        Some(1.0)
    );
    assert!(!text.contains("strata:last_decode_tok_s"), "{text}");
    // reading the prompt: no first token, so no prefill rate yet
    let id = m.begin("/v1/chat/completions", 100);
    let text = m.prometheus();
    assert!(!text.contains("strata:live_prefill_tok_s_mean"), "{text}");
    assert_eq!(
        value_of(
            &text,
            &format!("strata:live_slots{{{lab},state=\"reading\"}}")
        ),
        Some(1.0)
    );
    assert_eq!(
        value_of(&text, &format!("strata:live_slots{{{lab},state=\"idle\"}}")),
        Some(0.0)
    );
    // generating: the prefill rate is prompt tokens over the time to the first token
    m.token(0);
    std::thread::sleep(std::time::Duration::from_millis(5));
    for _ in 0..4 {
        m.token(0);
    }
    let text = m.prometheus();
    let prefill = value_of(&text, &format!("strata:live_prefill_tok_s_mean{{{lab}}}")).unwrap();
    assert!(prefill > 0.0, "{text}");
    assert_eq!(
        value_of(
            &text,
            &format!("strata:live_slots{{{lab},state=\"generating\"}}")
        ),
        Some(1.0)
    );
    // finished: the newest record's decode rate is the last_decode_tok_s gauge, and the idle rate is 0 again
    std::thread::sleep(std::time::Duration::from_millis(5));
    m.end(id, "stop", 5, Outcome::Completed);
    let json = m.json(false);
    let decode = json["requests"][0]["decode_tok_s"]
        .as_f64()
        .expect("decode rate of the finished request");
    assert!(decode > 0.0);
    let text = m.prometheus();
    assert_eq!(
        value_of(&text, &format!("strata:last_decode_tok_s{{{lab}}}")),
        Some(decode)
    );
    assert_eq!(
        value_of(&text, &format!("strata:live_tok_s{{{lab}}}")),
        Some(0.0)
    );
    assert_eq!(
        json["live"]["tok_s"].as_f64(),
        Some(0.0),
        "the JSON rate is 0 once idle"
    );
    // not emitted: no source for them (see the spec, S15-R002)
    assert!(!text.contains("strata:live_prompt_read"), "{text}");
    assert!(!text.contains("strata:last_hit_rate"), "{text}");
}

// covers S15-R002
#[tokio::test(flavor = "multi_thread")]
async fn live_gauges_reach_the_endpoint_after_a_request() {
    let a = app(&["</think>hello there"]);
    chat(&a, "x").await;
    let (_, text, _) = get(&a, "/metrics?format=prometheus", &[]).await;
    for name in [
        "strata:live_tok_s",
        "strata:live_prefill_tok_s_mean",
        "strata:live_slots",
        "strata:last_decode_tok_s",
    ] {
        assert!(text.contains(&format!("# HELP {name} ")), "{name}: {text}");
        assert!(
            text.lines().any(|l| l.starts_with(&format!("{name}{{"))),
            "{name} sample: {text}"
        );
    }
}

fn write_file(root: &std::path::Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

// covers S15-R005
#[tokio::test(flavor = "multi_thread")]
async fn hardware_gauges_are_exported_and_omitted_when_unknown() {
    let lab = r#"model_name="mock-model""#;
    // no hardware_root: not one hardware line, HELP included
    let off = app(&["x"]);
    let text = get(&off, "/metrics?format=prometheus", &[]).await.1;
    for name in [
        "gpu_util",
        "gpu_mem_used_bytes",
        "gpu_temp_celsius",
        "gpu_power_watts",
        "cpu",
        "ram_used_bytes",
        "ram_total_bytes",
    ] {
        assert!(
            !text.contains(&format!("strata:{name}")),
            "{name} without hardware: {text}"
        );
    }
    // an AMD card with busy and VRAM files, no hwmon folder, and /proc: no temperature, power or cpu
    let d = tempfile::tempdir().unwrap();
    let dev = "sys/class/drm/card0/device";
    write_file(d.path(), &format!("{dev}/gpu_busy_percent"), "37\n");
    write_file(
        d.path(),
        &format!("{dev}/mem_info_vram_used"),
        "1073741824\n",
    );
    write_file(
        d.path(),
        &format!("{dev}/mem_info_vram_total"),
        "17179869184\n",
    );
    write_file(
        d.path(),
        "proc/meminfo",
        "MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\n",
    );
    write_file(d.path(), "proc/stat", "cpu  600 0 0 2900 0 0 0 0\n");
    let config = || ServerConfig {
        hardware_root: Some(d.path().to_path_buf()),
        // one reading only: the background reader does not refresh during the test
        hardware_every: Some(Duration::from_secs(3600)),
        ..ServerConfig::default()
    };
    let a = router(Arc::new(MockEngine::new(&["x"])), config());
    let text = get(&a, "/metrics?format=prometheus", &[]).await.1;
    let gpu = format!("{{{lab},gpu=\"0\"}}");
    assert_eq!(
        value_of(&text, &format!("strata:gpu_util{gpu}")),
        Some(37.0),
        "{text}"
    );
    assert_eq!(
        value_of(&text, &format!("strata:gpu_mem_used_bytes{gpu}")),
        Some(1_073_741_824.0)
    );
    assert_eq!(
        value_of(&text, &format!("strata:gpu_mem_total_bytes{gpu}")),
        Some(17_179_869_184.0)
    );
    assert_eq!(
        value_of(&text, &format!("strata:ram_total_bytes{{{lab}}}")),
        Some(67_108_864_000.0)
    );
    assert_eq!(
        value_of(&text, &format!("strata:ram_used_bytes{{{lab}}}")),
        Some(33_554_432_000.0)
    );
    for name in ["gpu_temp_celsius", "gpu_power_watts", "cpu"] {
        assert!(
            !text.contains(&format!("strata:{name}")),
            "{name} is unknown here: {text}"
        );
    }
    // the same card with hwmon temperature (millidegrees) and power (microwatts) files
    write_file(
        d.path(),
        &format!("{dev}/hwmon/hwmon1/temp1_input"),
        "61000\n",
    );
    write_file(
        d.path(),
        &format!("{dev}/hwmon/hwmon1/power1_average"),
        "150000000\n",
    );
    let a = router(Arc::new(MockEngine::new(&["x"])), config());
    let text = get(&a, "/metrics?format=prometheus", &[]).await.1;
    assert_eq!(
        value_of(&text, &format!("strata:gpu_temp_celsius{gpu}")),
        Some(61.0),
        "{text}"
    );
    assert_eq!(
        value_of(&text, &format!("strata:gpu_power_watts{gpu}")),
        Some(150.0),
        "{text}"
    );
    // one HELP and one TYPE per family, also for the hardware families
    assert_eq!(text.matches("# HELP strata:gpu_util ").count(), 1);
}

// covers S15-R002
#[test]
fn live_prompt_read_is_the_running_requests_progress_and_absent_otherwise() {
    use strata_server::engine::Prefill;
    use strata_server::metrics::{Metrics, Outcome};
    let lab = r#"model_name="mock-model""#;
    let m = Metrics::new("mock-model", 1024);
    let p = Arc::new(Prefill::default());
    let id = m.begin("/v1/chat/completions", 10);
    m.attach_prefill(id, p.clone());
    // the engine has not reported the prompt yet: reading, but no progress to show
    assert!(m.json(false)["live"]["prompt_read"].is_null());
    assert!(!m.prometheus().contains("strata:live_prompt_read{"));
    p.start(10, 0);
    p.advance(4);
    assert_eq!(m.json(false)["live"]["prompt_read"], 4);
    assert_eq!(
        value_of(
            &m.prometheus(),
            &format!("strata:live_prompt_read{{{lab}}}")
        ),
        Some(4.0)
    );
    // a cached prefix counts as read: the count runs from token 0
    p.start(10, 6);
    p.advance(8);
    assert_eq!(m.json(false)["live"]["prompt_read"], 8);
    // the first token ends the reading: no progress any more
    m.token(0);
    assert!(m.json(false)["live"]["prompt_read"].is_null());
    assert!(!m.prometheus().contains("strata:live_prompt_read{"));
    m.end(id, "stop", 1, Outcome::Completed);
    // a request whose progress was never attached has none
    let id = m.begin("/v1/chat/completions", 10);
    assert!(m.json(false)["live"]["prompt_read"].is_null());
    m.end(id, "stop", 0, Outcome::Completed);
    assert!(!m.prometheus().contains("strata:live_prompt_read{"));
}

// covers S15-R002
#[tokio::test(flavor = "multi_thread")]
async fn live_prompt_read_shows_while_the_prompt_is_read_without_return_progress() {
    // six prompt steps 250 ms apart: the prompt is read for about 1.5 s before the first token
    let e = Arc::new(
        MockEngine::new(&["</think>fine"]).with_prefill_steps(6, Duration::from_millis(250)),
    );
    let a = router(e, ServerConfig::default());
    let body = json!({"messages": [{"role": "user", "content": "read this prompt slowly"}]});
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let a2 = a.clone();
    let h = tokio::spawn(async move { call(&a2, req).await.0 });
    let (mut json_reads, mut prom_reads) = (Vec::new(), Vec::new());
    let started = std::time::Instant::now();
    while !h.is_finished() && started.elapsed() < Duration::from_secs(20) {
        let m: Value = serde_json::from_str(&get(&a, "/metrics", &[]).await.1).unwrap();
        if let Some(read) = m["live"]["prompt_read"].as_u64() {
            let total = m["live"]["prompt_tokens"].as_u64().unwrap();
            assert!(read <= total, "{read} of {total}");
            json_reads.push(read);
        }
        let text = get(&a, "/metrics?format=prometheus", &[]).await.1;
        if let Some(v) = value_of(&text, r#"strata:live_prompt_read{model_name="mock-model"}"#) {
            prom_reads.push(v);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(h.await.unwrap(), StatusCode::OK);
    assert!(
        json_reads.iter().any(|r| *r > 0),
        "the JSON shows the reading: {json_reads:?}"
    );
    assert!(
        prom_reads.iter().any(|r| *r > 0.0),
        "the gauge shows the reading: {prom_reads:?}"
    );
    // once the request has ended there is no reading: null in JSON, no sample in Prometheus
    let m: Value = serde_json::from_str(&get(&a, "/metrics", &[]).await.1).unwrap();
    assert!(m["live"]["prompt_read"].is_null(), "{m}");
    let text = get(&a, "/metrics?format=prometheus", &[]).await.1;
    assert!(!text.contains("strata:live_prompt_read{"), "{text}");
}

// covers S15-R002
#[test]
fn empty_histograms_render_exact_prometheus_lines() {
    use strata_server::metrics::Metrics;
    let text = Metrics::new("mock-model", 16).prometheus();
    let lab = r#"model_name="mock-model""#;
    for h in [
        "vllm:time_to_first_token_seconds",
        "strata:request_duration_seconds",
    ] {
        assert!(
            text.contains(&format!("# HELP {h} "))
                && text.contains(&format!("# TYPE {h} histogram\n")),
            "{h}\n{text}"
        );
        assert!(
            text.contains(&format!("{h}_bucket{{{lab},le=\"0.001\"}} 0\n"))
                && text.contains(&format!("{h}_bucket{{{lab},le=\"2560\"}} 0\n")),
            "{h}\n{text}"
        );
        assert!(
            text.contains(&format!(
                "{h}_bucket{{{lab},le=\"+Inf\"}} 0\n{h}_sum{{{lab}}} 0.000000\n{h}_count{{{lab}}} 0\n"
            )),
            "{h}\n{text}"
        );
    }
}

// covers S15-R002
#[test]
fn a_model_name_cannot_break_the_exposition() {
    let m = strata_server::metrics::Metrics::new("a\"b\\c\nd", 16);
    let text = m.prometheus();
    let label = r#"{model_name="a\"b\\c\nd"}"#;
    assert!(text.contains(label), "{text}");
    // every line is a comment or a sample: the name's newline did not start one
    assert!(!text.lines().any(|l| l.starts_with('d')), "{text}");
}
