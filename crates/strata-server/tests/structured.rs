//! S12e: structured output over the scripted MockEngine (port of upstream `test_structured.py`).
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::request_log::RequestLogConfig;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn post(app: &Router, body: &Value) -> (StatusCode, String) {
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn object_schema(props: &Value) -> Value {
    let required: Vec<&String> = props.as_object().unwrap().keys().collect();
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

fn story_schema() -> Value {
    object_schema(&json!({
        "title": {"type": "string"},
        "boxes": {"type": "array", "minItems": 1, "items": object_schema(&json!({
            "box": {"type": "integer", "minimum": 1},
            "duration_ms": {"type": "integer", "maximum": 15000}}))}
    }))
}

fn story() -> Value {
    json!({"title": "Photobooth", "boxes": [{"box": 1, "duration_ms": 15000}]})
}

fn format(schema: &Value) -> Value {
    json!({"type": "json_schema", "json_schema": {"name": "story", "strict": true, "schema": schema}})
}

fn request(rf: &Value, extra: &Value) -> Value {
    let mut r = json!({"messages": [{"role": "system", "content": "Write a film plan."},
        {"role": "user", "content": "Photobooth."}],
        "response_format": rf, "chat_template_kwargs": {"enable_thinking": false}});
    for (k, v) in extra.as_object().unwrap() {
        r[k] = v.clone();
    }
    r
}

fn app(script: &str) -> (Arc<MockEngine>, Router) {
    let e = Arc::new(MockEngine::new(&[script]));
    (e.clone(), router(e, ServerConfig::default()))
}

fn sse_events(raw: &str) -> Vec<String> {
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

// covers S12e-R005
// covers S12e-R007
// covers S12e-R010
#[tokio::test(flavor = "multi_thread")]
async fn schema_success_non_stream_and_stream() {
    let text = serde_json::to_string_pretty(&story()).unwrap();
    let (e, a) = app(&text);
    let (st, body) = post(&a, &request(&format(&story_schema()), &json!({}))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let content = v["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(
        content,
        serde_json::to_string(&story()).unwrap(),
        "canonical compact JSON"
    );
    use strata_server::engine::Engine;
    let decoded = e
        .tokenizer()
        .decode(&e.seen.lock().unwrap()[0].ids)
        .unwrap();
    assert!(decoded.contains("OUTPUT FORMAT REQUIREMENT"), "{decoded}");
    assert!(decoded.contains("\"duration_ms\""));
    assert!(decoded.contains("Write a film plan.\n\nOUTPUT FORMAT"));

    let (st, raw) = post(
        &a,
        &request(&format(&story_schema()), &json!({"stream": true})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let events = sse_events(&raw);
    assert_eq!(events.last().unwrap(), "[DONE]");
    let content: String = events
        .iter()
        .filter(|e| e.starts_with('{'))
        .filter_map(|e| serde_json::from_str::<Value>(e).ok())
        .filter_map(|c| {
            c["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(serde_json::from_str::<Value>(&content).unwrap(), story());
}

// covers S12e-R009
// covers S12e-R004
#[tokio::test(flavor = "multi_thread")]
async fn invalid_generation_is_502_and_never_streams_content() {
    let mut extra = story();
    extra["extra"] = json!(true);
    let mut wrong_type = story();
    wrong_type["boxes"][0]["duration_ms"] = json!("15000");
    for script in [
        "## Film Plan - Photobooth".to_owned(),
        r#"{"title":"Only a title"}"#.to_owned(),
        extra.to_string(),
        wrong_type.to_string(),
    ] {
        let (e, a) = app(&script);
        let (st, body) = post(&a, &request(&format(&story_schema()), &json!({}))).await;
        assert_eq!(st, StatusCode::BAD_GATEWAY, "{script}: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "structured_output_failed");
        assert_eq!(v["error"]["type"], "structured_output_failed");
        assert_eq!(e.seen.lock().unwrap().len(), 1, "no retry");
        let (st, raw) = post(
            &a,
            &request(&format(&story_schema()), &json!({"stream": true})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(raw.contains("\"structured_output_failed\""), "{raw}");
        assert!(!raw.contains("\"delta\""), "{raw}");
        assert!(raw.contains("data: [DONE]"));
    }
}

async fn metrics_text(app: &Router) -> String {
    let res = app
        .clone()
        .oneshot(
            Request::get("/metrics?format=prometheus")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn metric_value(text: &str, name: &str, selector: Option<&str>) -> f64 {
    // a counter family with only zero samples is not rendered at all (0 is its meaning)
    text.lines()
        .find(|l| l.starts_with(name) && selector.is_none_or(|s| l.contains(s)))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

// covers S12e-R009
#[tokio::test(flavor = "multi_thread")]
async fn a_validation_failure_is_not_counted_as_a_success() {
    // non-stream: 502
    let (_e, a) = app("## Film Plan - Photobooth");
    let (st, body) = post(&a, &request(&format(&story_schema()), &json!({}))).await;
    assert_eq!(st, StatusCode::BAD_GATEWAY, "{body}");
    let m = metrics_text(&a).await;
    assert_eq!(
        metric_value(&m, "vllm:request_success_total", None),
        0.0,
        "non-stream: {m}"
    );
    assert_eq!(
        metric_value(
            &m,
            "strata:errors_total",
            Some("kind=\"structured_output\""),
        ),
        1.0,
        "non-stream: {m}"
    );

    // stream: the failure is the one SSE event, and the counters agree
    let (_e, a) = app("## Film Plan - Photobooth");
    let (st, raw) = post(
        &a,
        &request(&format(&story_schema()), &json!({"stream": true})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(raw.contains("structured_output_failed"), "{raw}");
    let m = metrics_text(&a).await;
    assert_eq!(
        metric_value(&m, "vllm:request_success_total", None),
        0.0,
        "stream: {m}"
    );
    assert_eq!(
        metric_value(
            &m,
            "strata:errors_total",
            Some("kind=\"structured_output\""),
        ),
        1.0,
        "stream: {m}"
    );

    // a valid structured answer still counts exactly one success
    let (_e, a) = app(&story().to_string());
    let (st, body) = post(&a, &request(&format(&story_schema()), &json!({}))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let m = metrics_text(&a).await;
    assert_eq!(
        metric_value(&m, "vllm:request_success_total", None),
        1.0,
        "{m}"
    );
    assert_eq!(
        metric_value(
            &m,
            "strata:errors_total",
            Some("kind=\"structured_output\""),
        ),
        0.0,
        "{m}"
    );
}

// covers S12e-R009
#[tokio::test(flavor = "multi_thread")]
async fn the_request_log_records_a_validation_failure_as_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metrics.jsonl");
    let logged = |script: &str| {
        let e = Arc::new(MockEngine::new(&[script]));
        router(
            e,
            ServerConfig {
                request_log: Some(RequestLogConfig {
                    path: path.clone(),
                    max_bytes: 1 << 20,
                    keep: 0,
                }),
                ..ServerConfig::default()
            },
        )
    };
    let wait = |want: usize| -> Vec<Value> {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let lines: Vec<Value> = text
                .lines()
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect();
            if lines.len() >= want || std::time::Instant::now() > until {
                return lines;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };

    let a = logged("## Film Plan - Photobooth");
    let (st, body) = post(&a, &request(&format(&story_schema()), &json!({}))).await;
    assert_eq!(st, StatusCode::BAD_GATEWAY, "{body}");
    let lines = wait(1);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0]["outcome"], "error", "{}", lines[0]);
    assert_eq!(lines[0]["path"], "/v1/chat/completions");

    let a = logged(&story().to_string());
    let (st, body) = post(&a, &request(&format(&story_schema()), &json!({}))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let lines = wait(2);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[1]["outcome"], "ok", "{}", lines[1]);
}

// covers S12e-R006
// covers S12e-R007
// covers S12e-R008
#[tokio::test(flavor = "multi_thread")]
async fn object_mode_is_strict_and_extracts_from_fences() {
    let fmt = json!({"type": "json_object"});
    let ok = |s: &str| {
        let s = s.to_owned();
        let fmt = fmt.clone();
        async move {
            let (_, a) = app(&s);
            post(&a, &request(&fmt, &json!({}))).await.0
        }
    };
    assert_eq!(ok(r#"{"answer":4}"#).await, StatusCode::OK);
    for bad in [
        "[]",
        r#"{"x":NaN}"#,
        r#"{"x":1,"x":2}"#,
        r#"{"x":1e999}"#,
        "no json at all",
        r#"{"x":"#,
        r#"{"a":1} trailing {"#,
    ] {
        let expect = if bad.starts_with("{\"a\"") {
            StatusCode::OK
        } else {
            StatusCode::BAD_GATEWAY
        };
        assert_eq!(ok(bad).await, expect, "{bad}");
    }
    for fenced in ["```json\n{}\n```", r#"Here it is: {"answer":4} - done"#] {
        assert_eq!(ok(fenced).await, StatusCode::OK, "{fenced}");
    }
    let (_, a) = app(r#"{"answer":4}"#);
    let (st, body) = post(&a, &request(&fmt, &json!({"max_tokens": 5}))).await;
    assert_eq!(st, StatusCode::BAD_GATEWAY, "{body}");
    assert!(body.contains("incomplete"), "{body}");
    let (_, a) = app("Prose.");
    assert_eq!(
        post(&a, &request(&json!({"type": "text"}), &json!({})))
            .await
            .0,
        StatusCode::OK
    );
}

// covers S12e-R001
// covers S12e-R002
// covers S12e-R003
// covers S12e-R004
// covers S12e-R011
#[tokio::test(flavor = "multi_thread")]
async fn bad_formats_are_400_before_the_engine_runs() {
    let (e, a) = app("{}");
    let local = {
        let mut s = object_schema(&json!({"answer": {"$ref": "#/$defs/n"}}));
        s["$defs"] = json!({"n": {"type": "integer"}});
        s
    };
    let named = |schema: Value| json!({"type": "json_schema", "json_schema": {"name": "x", "schema": schema}});
    let bad = [
        json!([]),
        json!({"type": "unsupported"}),
        json!({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}),
        json!({"type": "json_schema", "json_schema": {"name": "x", "strict": "true", "schema": {"type": "object"}}}),
        json!({"type": "json_schema"}),
        named(json!({"type": "array"})),
        named(json!({"type": ["object", "null"]})),
        named(json!({"type": "object", "properties": {"x": {"type": "invalid"}}})),
        named(json!({"type": "object", "$ref": "https://other.example/schema"})),
    ];
    for rf in &bad {
        let (st, body) = post(&a, &request(rf, &json!({}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{rf}: {body}");
    }
    let tools = json!({"tools": [{"type": "function", "function": {"name": "s", "parameters": {"type": "object"}}}]});
    let (st, _) = post(&a, &request(&format(&story_schema()), &tools)).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(
        e.seen.lock().unwrap().is_empty(),
        "the engine was never asked"
    );
    // a root union of object shapes and a local $ref are fine
    let (_, a) = app(r#"{"answer":4}"#);
    assert_eq!(
        post(&a, &request(&named(local), &json!({}))).await.0,
        StatusCode::OK
    );
    let union =
        named(json!({"anyOf": [{"type": "object"}, {"type": "object", "required": ["z"]}]}));
    assert_eq!(
        post(&a, &request(&union, &json!({}))).await.0,
        StatusCode::OK
    );
}

// covers S12e-R013
#[tokio::test(flavor = "multi_thread")]
async fn props_advertises_structured_output() {
    let (_, a) = app("{}");
    let res = a
        .oneshot(Request::get("/props").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let v: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        v["structured_output"]["formats"],
        json!(["json_object", "json_schema"])
    );
    assert_eq!(v["structured_output"]["method"], "prompt_and_validate");
}

// covers S12e-R002
#[tokio::test(flavor = "multi_thread")]
async fn a_long_local_ref_chain_is_refused_not_a_stack_overflow() {
    // a chain of local `$ref`s is a graph: following it recursively used to overflow the stack on a hostile body
    let mut defs = serde_json::Map::new();
    for i in 0..10_000u32 {
        let v = if i == 9_999 {
            json!({"type": "object"})
        } else {
            json!({"$ref": format!("#/defs/d{}", i + 1)})
        };
        defs.insert(format!("d{i}"), v);
    }
    let schema = json!({"$ref": "#/defs/d0", "defs": defs});
    let (_e, a) = app("");
    let (st, body) = post(&a, &request(&format(&schema), &json!({}))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("only JSON objects"), "{body}");
}
