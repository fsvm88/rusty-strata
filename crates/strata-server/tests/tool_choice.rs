//! S12d-R007/R008: tool_choice forcing across the three APIs.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::{Engine, MockEngine};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn post(e: &Arc<MockEngine>, path: &str, body: &Value) -> (StatusCode, Value) {
    let res = router(e.clone(), ServerConfig::default())
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let st = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (st, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

fn prompt(e: &MockEngine) -> String {
    let ids = e.seen.lock().unwrap().last().unwrap().ids.clone();
    e.tokenizer().decode(&ids).unwrap()
}

const REST: &str = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

fn tool(name: &str) -> Value {
    json!({"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})
}

fn chat(choice: Value, tools: Vec<Value>) -> Value {
    json!({"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "tool_choice": choice})
}

// covers S12d-R007
// covers S12d-R008
#[tokio::test(flavor = "multi_thread")]
async fn named_function_is_forced_in_openai_chat() {
    let e = Arc::new(MockEngine::new(&[REST]));
    let (st, v) = post(
        &e,
        "/v1/chat/completions",
        &chat(
            json!({"type": "function", "function": {"name": "get_weather"}}),
            vec![tool("get_weather"), tool("other")],
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let p = prompt(&e);
    assert!(p.ends_with("<tool_call>\n<function=get_weather>\n"), "{p}");
    assert!(
        p.contains("<think>\n\n</think>"),
        "thinking is off when forcing: {p}"
    );
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    assert_eq!(
        c["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        c["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\": \"Paris\"}"
    );
}

// covers S12d-R007
#[tokio::test(flavor = "multi_thread")]
async fn required_opens_a_call_and_names_the_only_tool() {
    let e = Arc::new(MockEngine::new(&[
        "get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ]));
    let (_, v) = post(
        &e,
        "/v1/chat/completions",
        &chat(json!("required"), vec![tool("get_weather"), tool("other")]),
    )
    .await;
    assert!(
        prompt(&e).ends_with("<tool_call>\n<function="),
        "{}",
        prompt(&e)
    );
    assert_eq!(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    // one tool: it is named, the model cannot pick another
    let e = Arc::new(MockEngine::new(&[REST]));
    let (_, v) = post(
        &e,
        "/v1/chat/completions",
        &chat(json!("required"), vec![tool("get_weather")]),
    )
    .await;
    assert!(prompt(&e).ends_with("<tool_call>\n<function=get_weather>\n"));
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}

// covers S12d-R007
#[tokio::test(flavor = "multi_thread")]
async fn values_that_cannot_be_honoured_act_as_auto() {
    for choice in [
        json!("auto"),
        json!({"type": "function", "function": {"name": "nope"}}),
        json!("weird"),
        json!({"type": "tool"}),
        Value::Null,
    ] {
        let e = Arc::new(MockEngine::new(&["</think>hello"]));
        let (st, v) = post(
            &e,
            "/v1/chat/completions",
            &chat(choice.clone(), vec![tool("get_weather")]),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{choice}: {v}");
        let p = prompt(&e);
        assert!(
            !p.contains("<tool_call>") && !p.contains("<think>\n\n</think>"),
            "{choice}: {p}"
        );
    }
    // required without tools
    let e = Arc::new(MockEngine::new(&["</think>hello"]));
    let (st, _) = post(
        &e,
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "x"}], "tool_choice": "required"}),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!prompt(&e).contains("<tool_call>"));
}

// covers S12d-R007
#[tokio::test(flavor = "multi_thread")]
async fn anthropic_shapes() {
    let tools = json!([{"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}, {"name": "other", "input_schema": {"type": "object"}}]);
    let e = Arc::new(MockEngine::new(&[REST]));
    let body = json!({"max_tokens": 100, "messages": [{"role": "user", "content": "w"}], "tools": tools, "tool_choice": {"type": "tool", "name": "get_weather"}});
    let (st, v) = post(&e, "/v1/messages", &body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert!(prompt(&e).ends_with("<tool_call>\n<function=get_weather>\n"));
    assert_eq!(v["stop_reason"], "tool_use");
    assert_eq!(v["content"][0]["name"], "get_weather");
    let e = Arc::new(MockEngine::new(&[
        "get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>",
    ]));
    let body = json!({"max_tokens": 100, "messages": [{"role": "user", "content": "w"}], "tools": tools, "tool_choice": {"type": "any"}});
    let (_, v) = post(&e, "/v1/messages", &body).await;
    assert!(prompt(&e).ends_with("<function="));
    assert_eq!(v["content"][0]["input"], json!({"city": "Rome"}));
}

// covers S12d-R007
#[tokio::test(flavor = "multi_thread")]
async fn responses_shapes() {
    let tools = json!([{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]);
    let e = Arc::new(MockEngine::new(&[REST]));
    let (st, v) = post(&e, "/v1/responses", &json!({"input": "w", "tools": tools, "tool_choice": {"type": "function", "name": "get_weather"}})).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert!(prompt(&e).ends_with("<tool_call>\n<function=get_weather>\n"));
    assert_eq!(v["output"][0]["type"], "function_call");
    let e = Arc::new(MockEngine::new(&[REST]));
    post(
        &e,
        "/v1/responses",
        &json!({"input": "w", "tools": tools, "tool_choice": "required"}),
    )
    .await;
    assert!(prompt(&e).ends_with("<function=get_weather>\n"));
}

// covers S12d-R007
// covers S12d-R012
#[tokio::test(flavor = "multi_thread")]
async fn a_forced_call_streams_its_start_and_arguments() {
    let e = Arc::new(MockEngine::new(&[REST]));
    let mut req = chat(
        json!({"type": "function", "function": {"name": "get_weather"}}),
        vec![tool("get_weather"), tool("other")],
    );
    req["stream"] = json!(true);
    let res = router(e.clone(), ServerConfig::default())
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let text =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let chunks: Vec<Value> = text
        .split("\n\n")
        .filter_map(|f| f.strip_prefix("data: "))
        .filter(|f| *f != "[DONE]")
        .map(|f| serde_json::from_str(f).unwrap())
        .collect();
    let calls: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"].get("tool_calls"))
        .map(|t| &t[0])
        .collect();
    // the opening is in the prompt, so the start is announced before any model text
    assert_eq!(calls[0]["function"]["name"], "get_weather", "{text}");
    assert_eq!(calls[0]["function"]["arguments"], "");
    let args: String = calls
        .iter()
        .filter_map(|c| c["function"]["arguments"].as_str())
        .collect();
    assert_eq!(args, r#"{"city": "Paris"}"#);
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
}
