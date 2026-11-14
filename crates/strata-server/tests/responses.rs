//! S12c: OpenAI Responses over the scripted MockEngine.
#![allow(missing_docs)]

mod common;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::CALL;
use common::http::{app, events, post_responses, send};
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::router;

/// A template that shows tools, reasoning and tool calls in the prompt.
const RICH: &str = "{%- if tools %}TOOLS:{{ tools | tojson }}{{ '\\n' }}{%- endif %}{%- for m in messages %}<|im_start|>{{ m.role }}{{ '\\n' }}{%- if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{%- endif %}{{ m.content }}{%- for c in m.tool_calls or [] %}CALL {{ c.function.name }} {{ c.function.arguments | tojson }}{%- endfor %}<|im_end|>{{ '\\n' }}{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant{{ '\\n' }}<think>{{ '\\n' }}{%- endif %}";

/// The prompt text the mock engine received last.
fn last_prompt(e: &MockEngine) -> String {
    use strata_server::engine::Engine;
    let ids = e.seen.lock().unwrap().last().unwrap().ids.clone();
    e.tokenizer().decode(&ids).unwrap()
}

// covers S12c-R001
// covers S12c-R010
#[tokio::test(flavor = "multi_thread")]
async fn string_input_gives_reasoning_and_message_items() {
    let e = Arc::new(MockEngine::new(&["Let me think.</think>\n\nHello!"]));
    let (st, body) = post_responses(&app(e), &json!({"model": "m", "input": "Hi"})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "response");
    assert_eq!(v["status"], "completed");
    assert_eq!(v["store"], false);
    assert!(v["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(v["output"][0]["type"], "reasoning");
    assert_eq!(
        v["output"][0]["content"][0],
        json!({"type": "reasoning_text", "text": "Let me think."})
    );
    assert!(v["output"][0].get("encrypted_content").is_none());
    assert_eq!(v["output"][1]["type"], "message");
    assert_eq!(v["output"][1]["role"], "assistant");
    assert_eq!(v["output"][1]["content"][0]["type"], "output_text");
    assert_eq!(v["output"][1]["content"][0]["text"], "Hello!");
    assert!(v["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        v["usage"]["total_tokens"].as_u64().unwrap(),
        v["usage"]["input_tokens"].as_u64().unwrap()
            + v["usage"]["output_tokens"].as_u64().unwrap()
    );
    // the reply starts in the reasoning (the template ends with `<think>`): some, but not all, output tokens are
    // reasoning (`output_tokens_details.reasoning_tokens` used to be a hardcoded 0)
    let reasoning = v["usage"]["output_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .expect("the field is present");
    assert!(
        reasoning > 0 && reasoning < v["usage"]["output_tokens"].as_u64().unwrap(),
        "{reasoning} of {}",
        v["usage"]["output_tokens"]
    );
}

// covers S12c-R001
#[tokio::test(flavor = "multi_thread")]
async fn missing_input_is_a_responses_style_400() {
    let e = Arc::new(MockEngine::new(&["x"]));
    let (st, body) = post_responses(&app(e), &json!({"model": "m"})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["code"], "missing_required_parameter");
    assert_eq!(v["error"]["param"], "input");
    assert_eq!(v["error"]["type"], "invalid_request_error");
}

// covers S12c-R001
#[tokio::test(flavor = "multi_thread")]
async fn an_empty_input_is_a_400_not_a_billed_prompt() {
    let a = app(Arc::new(MockEngine::new(&["x"])));
    for input in [json!([]), json!([{"type": "reasoning", "summary": []}])] {
        let (st, body) = post_responses(&a, &json!({"model": "m", "input": input})).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    }
}

// covers S12c-R002
// covers S12c-R003
#[tokio::test(flavor = "multi_thread")]
async fn instructions_and_developer_merge_into_one_system_message() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    let req = json!({"model": "m", "instructions": "Be brief.", "input": [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Use Rust."}]},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
        {"role": "developer", "content": "Late note"},
        {"role": "user", "content": "Again"}]});
    let (st, body) = post_responses(&app(e.clone()), &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let p = last_prompt(&e);
    assert!(
        p.starts_with(
            "<|im_start|>system\nBe brief.\n\nUse Rust.<|im_end|>\n<|im_start|>user\nHi<|im_end|>"
        ),
        "{p}"
    );
    assert!(p.contains("<|im_start|>assistant\nHello<|im_end|>"), "{p}");
    assert!(p.contains("<|im_start|>user\nLate note<|im_end|>"), "{p}");
    assert_eq!(p.matches("<|im_start|>system").count(), 1, "{p}");
}

// covers S12c-R002
#[tokio::test(flavor = "multi_thread")]
async fn unsupported_content_parts_are_refused_with_their_path() {
    let e = Arc::new(MockEngine::new(&["x"]));
    let a = app(e);
    let (st, body) = post_responses(&a, &json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:x"}]}]})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "unsupported_parameter"
    );
    let (st, body) = post_responses(
        &a,
        &json!({"input": [{"role": "user", "content": [{"type": "input_audio"}]}]}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["param"],
        "input[0].content[0].type"
    );
}

// covers S12c-R004
#[tokio::test(flavor = "multi_thread")]
async fn reasoning_items_return_into_the_prompt_and_round_trip_encrypted() {
    let e = Arc::new(MockEngine::new(&["Pondering.</think>\n\nDone"]).with_template(RICH));
    let a = app(e.clone());
    let (_, body) = post_responses(
        &a,
        &json!({"input": "Hi", "include": ["reasoning.encrypted_content"]}),
    )
    .await;
    let v: Value = serde_json::from_str(&body).unwrap();
    let enc = v["output"][0]["encrypted_content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(enc.starts_with("strata.r1:"));
    // send back only the encrypted form
    let req = json!({"input": [
        {"role": "user", "content": "Hi"},
        {"type": "reasoning", "summary": [], "encrypted_content": enc},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]},
        {"role": "user", "content": "More"}]});
    let (st, body) = post_responses(&a, &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert!(last_prompt(&e).contains("Pondering."));
    // a foreign blob carries nothing; a damaged own blob is an error
    let foreign = json!({"input": [{"type": "reasoning", "summary": [], "encrypted_content": "gAAAA-other"}, {"role": "user", "content": "Q"}]});
    assert_eq!(post_responses(&a, &foreign).await.0, StatusCode::OK);
    let bad = json!({"input": [{"type": "reasoning", "summary": [], "encrypted_content": "strata.r1:!!!"}, {"role": "user", "content": "Q"}]});
    let (st, body) = post_responses(&a, &bad).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "invalid_encrypted_content"
    );
}

// covers S12c-R005
// covers S12c-R006
// covers S12c-R007
#[tokio::test(flavor = "multi_thread")]
async fn function_calls_namespaces_and_ordered_results() {
    let e = Arc::new(MockEngine::new(&["done"]).with_template(RICH));
    let a = app(e.clone());
    let req = json!({
        "tools": [
            {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
            {"type": "namespace", "name": "mcp__srv", "description": "Server tools", "tools": [{"type": "function", "name": "ping", "parameters": {"type": "object", "properties": {}}}]},
            {"type": "web_search"}],
        "input": [
            {"role": "user", "content": "weather?"},
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call", "call_id": "c2", "namespace": "mcp__srv", "name": "ping", "arguments": "not json"},
            {"type": "function_call_output", "call_id": "c2", "output": "pong"},
            {"type": "function_call_output", "call_id": "c1", "output": {"temp": 21}}]});
    let (st, body) = post_responses(&a, &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let p = last_prompt(&e);
    assert!(
        p.contains("get_weather") && p.contains("mcp__srv.ping") && p.contains("Server tools"),
        "{p}"
    );
    assert!(!p.contains("web_search"), "{p}");
    assert!(p.contains("Paris"), "{p}");
    let temp = p.find("\"temp\": 21").expect("c1 result");
    let pong = p.find("pong").expect("c2 result");
    assert!(temp < pong, "results follow call order: {p}");
    // tool_choice none drops the tools
    let (_, _) = post_responses(&a, &json!({"tool_choice": "none", "tools": [{"type": "function", "name": "get_weather"}], "input": "x"})).await;
    assert!(!last_prompt(&e).contains("get_weather"));
}

// covers S12c-R005
// covers S12c-R007
// covers S12c-R010
#[tokio::test(flavor = "multi_thread")]
async fn model_tool_call_becomes_function_call_item() {
    let e = Arc::new(MockEngine::new(&[&format!(
        "</think>\n\nChecking.\n{CALL}"
    )]));
    let req = json!({"input": "weather?", "tools": [{"type": "function", "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]});
    let (st, body) = post_responses(&app(e), &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let out = v["output"].as_array().unwrap();
    let call = out
        .iter()
        .find(|i| i["type"] == "function_call")
        .expect("call item");
    assert_eq!(call["name"], "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
        json!({"city": "Paris"})
    );
    assert!(call["call_id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["status"], "completed");
    assert!(out.iter().any(|i| i["type"] == "message"));
}

// covers S12c-R010
#[tokio::test(flavor = "multi_thread")]
async fn a_tool_call_with_text_format_keeps_the_models_text() {
    // `text.format` + `tools` is legal on this API (unlike OpenAI Chat): the preamble before the call was dropped
    let e = Arc::new(MockEngine::new(&[&format!(
        "</think>\n\nChecking.\n{CALL}"
    )]));
    let req = json!({"input": "weather?", "tools": [{"type": "function", "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "text": {"format": {"type": "json_schema", "name": "n",
            "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}}});
    let (st, body) = post_responses(&app(e), &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let out = v["output"].as_array().unwrap();
    assert!(out.iter().any(|i| i["type"] == "function_call"), "{v}");
    let text = out
        .iter()
        .find(|i| i["type"] == "message")
        .and_then(|m| m["content"][0]["text"].as_str())
        .unwrap_or_default();
    assert!(text.contains("Checking."), "{v}");
}

// covers S12c-R005
// covers S12c-R007
#[tokio::test(flavor = "multi_thread")]
async fn custom_and_namespaced_calls_map_back() {
    let call = "<tool_call>\n<function=mcp__srv.ping>\n</function>\n</tool_call>";
    let e = Arc::new(MockEngine::new(&[&format!("</think>\n\n{call}")]));
    let req = json!({"input": "x", "tools": [{"type": "namespace", "name": "mcp__srv", "tools": [{"type": "function", "name": "ping"}]}]});
    let (_, body) = post_responses(&app(e), &req).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    let c = &v["output"][0];
    assert_eq!(
        (
            c["type"].as_str(),
            c["name"].as_str(),
            c["namespace"].as_str()
        ),
        (Some("function_call"), Some("ping"), Some("mcp__srv"))
    );

    let call = "<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n</parameter>\n</function>\n</tool_call>";
    let e = Arc::new(MockEngine::new(&[&format!("</think>\n\n{call}")]));
    let req = json!({"input": "x", "tools": [{"type": "custom", "name": "apply_patch", "description": "patch"}]});
    let (_, body) = post_responses(&app(e), &req).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["output"][0]["type"], "custom_tool_call");
    assert_eq!(v["output"][0]["input"], "*** Begin Patch");
}

// covers S12c-R008
#[tokio::test(flavor = "multi_thread")]
async fn stateless_refusals() {
    let e = Arc::new(MockEngine::new(&["x"]));
    let a = app(e);
    for (k, v) in [
        ("previous_response_id", json!("resp_1")),
        ("conversation", json!("conv_1")),
        ("background", json!(true)),
        ("prompt", json!({"id": "p"})),
    ] {
        let mut req = json!({"input": "x"});
        req[k] = v;
        let (st, body) = post_responses(&a, &req).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{k}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (v["error"]["code"].as_str(), v["error"]["param"].as_str()),
            (Some("unsupported_parameter"), Some(k))
        );
    }
    let (st, _) = post_responses(
        &a,
        &json!({"input": [{"type": "item_reference", "id": "x"}]}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    for bad in [
        json!({"input": "x", "max_output_tokens": 0}),
        json!({"input": "x", "reasoning": "high"}),
    ] {
        assert_eq!(post_responses(&a, &bad).await.0, StatusCode::BAD_REQUEST);
    }
    for m in ["GET", "DELETE"] {
        let (st, body) = send(
            &a,
            Request::builder()
                .method(m)
                .uri("/v1/responses/resp_1")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{m}");
        assert!(body.contains("keeps no responses"), "{body}");
    }
}

// covers S12c-R009
#[tokio::test(flavor = "multi_thread")]
async fn reasoning_effort_none_disables_thinking() {
    let e = Arc::new(MockEngine::new(&["x"]));
    let (st, _) = post_responses(
        &app(e.clone()),
        &json!({"input": "Hi", "reasoning": {"effort": "none"}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        last_prompt(&e).ends_with("<think>\n\n</think>\n\n"),
        "{}",
        last_prompt(&e)
    );
}

// covers S12c-R010
#[tokio::test(flavor = "multi_thread")]
async fn length_finish_is_incomplete() {
    let e = Arc::new(MockEngine::new(&["</think>\n\nA very long answer indeed"]));
    let (_, body) = post_responses(&app(e), &json!({"input": "Hi", "max_output_tokens": 5})).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "incomplete");
    assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(v["output"][0]["status"], "incomplete");
}

// covers S12c-R011
#[tokio::test(flavor = "multi_thread")]
async fn stream_event_order_and_sequence_numbers() {
    let e = Arc::new(MockEngine::new(&[&format!("Hmm.</think>\n\nHi!\n{CALL}")]));
    let req = json!({"input": "Hi", "stream": true, "tools": [{"type": "function", "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]});
    let (st, body) = post_responses(&app(e), &req).await;
    assert_eq!(st, StatusCode::OK);
    let evs = events(&body);
    let kinds: Vec<&str> = evs.iter().map(|e| e["type"].as_str().unwrap()).collect();
    let pos = |k: &str| {
        kinds
            .iter()
            .position(|x| *x == k)
            .unwrap_or_else(|| panic!("{k} missing in {kinds:?}"))
    };
    assert_eq!(&kinds[..2], ["response.created", "response.in_progress"]);
    assert!(pos("response.output_item.added") < pos("response.reasoning_text.delta"));
    assert!(pos("response.reasoning_text.done") < pos("response.output_text.delta"));
    assert!(pos("response.content_part.added") < pos("response.output_text.delta"));
    assert!(pos("response.output_text.done") < pos("response.content_part.done"));
    assert!(
        pos("response.function_call_arguments.delta")
            < pos("response.function_call_arguments.done")
    );
    assert_eq!(*kinds.last().unwrap(), "response.completed");
    for (i, e) in evs.iter().enumerate() {
        assert_eq!(e["sequence_number"], i, "{e}");
    }
    let done: Vec<&Value> = evs
        .iter()
        .filter(|e| e["type"] == "response.output_item.done")
        .collect();
    assert_eq!(done.len(), 3);
    assert_eq!(done[0]["output_index"], 0);
    assert_eq!(done[2]["item"]["type"], "function_call");
    // the streamed result equals the non-streamed one
    let last = &evs.last().unwrap()["response"];
    assert_eq!(last["output"].as_array().unwrap().len(), 3);
    assert_eq!(last["output"][1]["content"][0]["text"], "Hi!");
}

// covers S12c-R011
#[tokio::test(flavor = "multi_thread")]
async fn stream_length_ends_incomplete() {
    let e = Arc::new(MockEngine::new(&["</think>\n\nA very long answer indeed"]));
    let (_, body) = post_responses(
        &app(e),
        &json!({"input": "Hi", "stream": true, "max_output_tokens": 5}),
    )
    .await;
    let evs = events(&body);
    assert_eq!(evs.last().unwrap()["type"], "response.incomplete");
}

const WEATHER_TOOL: &str = r#"{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}"#;

fn type_of(evs: &[Value], kind: &str) -> Vec<Value> {
    evs.iter().filter(|e| e["type"] == kind).cloned().collect()
}

fn pieces(evs: &[Value]) -> String {
    evs.iter()
        .filter(|e| e["type"] == "response.function_call_arguments.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect()
}

// covers S12d-R013
// covers S12c-R005
#[tokio::test(flavor = "multi_thread")]
async fn streamed_function_call_arguments_are_deltas() {
    let e = Arc::new(MockEngine::new(&[&format!(
        "</think>\n\nChecking.\n{CALL}"
    )]));
    let req = json!({"input": "weather?", "stream": true, "tools": [serde_json::from_str::<Value>(WEATHER_TOOL).unwrap()]});
    let (st, body) = post_responses(&app(e), &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let evs = events(&body);
    let added_at = evs
        .iter()
        .position(|e| {
            e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call"
        })
        .unwrap();
    let added = &evs[added_at]["item"];
    assert_eq!(
        (
            added["name"].clone(),
            added["arguments"].clone(),
            added["status"].clone()
        ),
        (json!("get_weather"), json!(""), json!("in_progress"))
    );
    let call_id = added["call_id"].as_str().unwrap().to_owned();
    assert!(call_id.starts_with("call_"));
    let deltas = type_of(&evs, "response.function_call_arguments.delta");
    assert!(deltas.len() >= 2, "{deltas:?}");
    let args = pieces(&evs);
    assert_eq!(args, r#"{"city": "Paris"}"#);
    // added, then the pieces, then the done events
    let first = evs
        .iter()
        .position(|e| e["type"] == "response.function_call_arguments.delta")
        .unwrap();
    let done_at = evs
        .iter()
        .position(|e| e["type"] == "response.function_call_arguments.done")
        .unwrap();
    assert!(added_at < first && first < done_at);
    assert_eq!(evs[done_at]["arguments"], args);
    let item_done = evs
        .iter()
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "function_call")
        .unwrap();
    assert_eq!(
        (
            item_done["item"]["arguments"].clone(),
            item_done["item"]["call_id"].clone(),
            item_done["item"]["status"].clone()
        ),
        (json!(args), json!(call_id), json!("completed"))
    );
    // the completed response carries the same call, as the non-stream body does
    let last = &evs.last().unwrap()["response"]["output"];
    let call = last
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "function_call")
        .unwrap();
    assert_eq!(
        (call["arguments"].clone(), call["call_id"].clone()),
        (json!(args), json!(call_id))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_a_streamed_response_cancels_generation() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let long = format!("\u{3c}/think\u{3e}{}", "x".repeat(2000));
    let e = Arc::new(MockEngine::new(&[&long]).with_delay(std::time::Duration::from_millis(2)));
    let body = json!({"input": "x", "stream": true});
    let res = app(e.clone())
        .oneshot(
            Request::post("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let mut body = res.into_body();
    let first = body.frame().await.unwrap().unwrap();
    assert!(first.data_ref().is_some());
    drop(body);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if let Some(stats) = *e.last_stats.lock().unwrap() {
            assert_eq!(stats.finish, strata_server::engine::Finish::Cancelled);
            assert!(stats.completion_tokens < 2000, "{stats:?}");
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "generation was not cancelled"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

// covers S12d-R013
#[tokio::test(flavor = "multi_thread")]
async fn a_think_tag_inside_a_streamed_argument_does_not_split_the_call() {
    // the same case as the Anthropic encoder: a reasoning item must not close the function_call item halfway through
    // its arguments
    let script = "\u{3c}/think\u{3e}\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n\"Par \u{3c}think\u{3e} is\u{3c}/think\u{3e}\"\n</parameter>\n</function>\n</tool_call>";
    let e = Arc::new(MockEngine::new(&[script]));
    let req = json!({"input": "weather?", "stream": true, "tools": [serde_json::from_str::<Value>(WEATHER_TOOL).unwrap()]});
    let (st, body) = post_responses(&app(e), &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let evs = events(&body);
    let added_at = evs
        .iter()
        .position(|e| {
            e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call"
        })
        .expect("a function call item");
    let done_at = evs
        .iter()
        .position(|e| e["type"] == "response.function_call_arguments.done")
        .expect("arguments done");
    for (i, e) in evs.iter().enumerate() {
        if e["type"] == "response.output_item.added" && e["item"]["type"] == "reasoning" {
            assert!(
                i < added_at || i > done_at,
                "a reasoning item interrupted the call: {evs:?}"
            );
        }
        if e["type"] == "response.reasoning_text.delta" {
            assert!(i > done_at, "reasoning delta inside the call: {evs:?}");
        }
    }
    let args: Value =
        serde_json::from_str(&pieces(&evs)).expect("the call's arguments are valid JSON");
    assert_eq!(args["city"], "\"Par \"");
    assert!(
        evs.iter()
            .any(|e| e["type"] == "response.reasoning_text.delta" && e["delta"] == " is"),
        "the reasoning text is kept after the call: {evs:?}"
    );
}

// covers S12d-R013
// covers S12c-R007
#[tokio::test(flavor = "multi_thread")]
async fn streamed_custom_input_is_sent_whole_and_namespaces_stay() {
    // a custom tool's input is raw text: it is not streamed as JSON pieces (S12d-R013 c)
    let call = "<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n</parameter>\n</function>\n</tool_call>";
    let e = Arc::new(MockEngine::new(&[&format!("</think>\n\n{call}")]));
    let req = json!({"input": "x", "stream": true, "tools": [{"type": "custom", "name": "apply_patch", "description": "patch"}]});
    let (_, body) = post_responses(&app(e), &req).await;
    let evs = events(&body);
    assert!(pieces(&evs).is_empty(), "{evs:?}");
    let input = type_of(&evs, "response.custom_tool_call_input.delta");
    assert_eq!(input.len(), 1);
    assert_eq!(input[0]["delta"], "*** Begin Patch");

    // a namespaced function tool keeps its namespace on the streamed item (S12c-R005)
    let call = "<tool_call>\n<function=mcp__srv.ping>\n</function>\n</tool_call>";
    let e = Arc::new(MockEngine::new(&[&format!("</think>\n\n{call}")]));
    let req = json!({"input": "x", "stream": true, "tools": [{"type": "namespace", "name": "mcp__srv", "tools": [{"type": "function", "name": "ping"}]}]});
    let (_, body) = post_responses(&app(e), &req).await;
    let evs = events(&body);
    let added = evs
        .iter()
        .find(|e| e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call")
        .unwrap();
    assert_eq!(added["item"]["name"], "ping");
    assert_eq!(added["item"]["namespace"], "mcp__srv");
    // streamed: "{" at the start and "}" at the close (one-shot would send a single "{}" delta)
    assert_eq!(pieces(&evs), "{}");
    assert_eq!(
        type_of(&evs, "response.function_call_arguments.delta").len(),
        2
    );
}

// covers S12d-R013
// covers S12d-R012
#[tokio::test(flavor = "multi_thread")]
async fn streamed_call_cut_by_the_limit_is_incomplete_with_its_arguments() {
    let long = "Paris is ".repeat(40);
    let script = format!(
        "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n{long}\n</parameter>\n</function>\n</tool_call>"
    );
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let req = json!({"input": "weather?", "stream": true, "max_output_tokens": 90,"tools": [serde_json::from_str::<Value>(WEATHER_TOOL).unwrap()]});
    let (_, body) = post_responses(&app(e), &req).await;
    let evs = events(&body);
    assert_eq!(evs.last().unwrap()["type"], "response.incomplete");
    let args = pieces(&evs);
    let parsed: Value = serde_json::from_str(&args).expect("the pieces are JSON");
    let city = parsed["city"].as_str().expect("a string city");
    assert!(!city.is_empty() && long.starts_with(city), "{city:?}");
    let done = type_of(&evs, "response.output_item.done");
    let call = done
        .iter()
        .find(|e| e["item"]["type"] == "function_call")
        .unwrap();
    assert_eq!(call["item"]["arguments"], json!(args));
    // a delivered call ends `completed` even when the response is `incomplete` (spec S12d-R013 e)
    assert_eq!(call["item"]["status"], "completed");
}

// covers S12d-R013
#[tokio::test(flavor = "multi_thread")]
async fn streaming_under_recovery_sends_the_arguments_whole() {
    let cfg = strata_server::ServerConfig {
        tool_call_recovery: true,
        ..Default::default()
    };
    let e = Arc::new(MockEngine::new(&[&format!("</think>\n\n{CALL}")]));
    let req = json!({"input": "weather?", "stream": true, "tools": [serde_json::from_str::<Value>(WEATHER_TOOL).unwrap()]});
    let (_, body) = post_responses(&router(e, cfg), &req).await;
    let evs = events(&body);
    assert_eq!(
        type_of(&evs, "response.function_call_arguments.delta").len(),
        1
    );
    assert_eq!(pieces(&evs), r#"{"city": "Paris"}"#);
}

// covers S12c-R012
// covers S12e-R012
#[tokio::test(flavor = "multi_thread")]
async fn text_format_json_schema_is_validated() {
    let schema =
        json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    let req = |extra: Value| {
        let mut r = json!({"input": "x", "text": {"format": {"type": "json_schema", "name": "n", "schema": schema, "strict": true}}});
        for (k, v) in extra.as_object().unwrap() {
            r[k] = v.clone();
        }
        r
    };
    let a = app(Arc::new(MockEngine::new(&["</think>{\"a\": 1}"])));
    let (st, body) = post_responses(&a, &req(json!({}))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "completed");
    let text = v["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "message")
        .unwrap()["content"][0]["text"]
        .clone();
    assert_eq!(text, "{\"a\":1}");

    let a = app(Arc::new(MockEngine::new(&["</think>{\"a\": \"no\"}"])));
    let (st, body) = post_responses(&a, &req(json!({}))).await;
    assert_eq!(st, StatusCode::BAD_GATEWAY, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "structured_output_failed"
    );
    let (_, body) = post_responses(&a, &req(json!({"stream": true}))).await;
    let evs = events(&body);
    assert_eq!(evs.last().unwrap()["type"], "response.failed");
    assert_eq!(
        evs.last().unwrap()["response"]["error"]["code"],
        "structured_output_failed"
    );
    assert!(
        !evs.iter()
            .any(|e| e["type"] == "response.output_text.delta"),
        "{body}"
    );

    // an engine failure on a `stream: true` structured request is an SSE `response.failed` frame (the same shape as a
    // validation failure), not a JSON 503 from a stream that never started
    let failing = Arc::new(MockEngine::new(&["x"]));
    failing.panic_on_next();
    let (st, body) = post_responses(&app(failing), &req(json!({"stream": true}))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let evs = events(&body);
    assert_eq!(evs.last().unwrap()["type"], "response.failed");
    assert_eq!(
        evs.last().unwrap()["response"]["error"]["code"],
        "server_error"
    );

    // a call-shaped block with no declared tool is not a tool turn: the parser reads one anyway (an empty schema
    // map), and that used to skip validation and answer 200 with a `function_call` item for an undeclared tool
    let call = "\u{3c}tool_call\u{3e}\n\u{3c}function=f\u{3e}\n\u{3c}parameter=a\u{3e}\n1\n\u{3c}/parameter\u{3e}\n\u{3c}/function\u{3e}\n\u{3c}/tool_call\u{3e}";
    let a = app(Arc::new(MockEngine::new(&[&format!(
        "\u{3c}/think\u{3e}{call}"
    )])));
    let (st, body) = post_responses(&a, &req(json!({}))).await;
    assert_eq!(st, StatusCode::BAD_GATEWAY, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "structured_output_failed"
    );

    let (st, _) = post_responses(
        &a,
        &json!({"input": "x", "text": {"format": {"type": "json_schema", "name": "n"}}}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(
        post_responses(
            &a,
            &json!({"input": "x", "text": {"format": {"type": "text"}}})
        )
        .await
        .0,
        StatusCode::OK // plain text is never validated
    );
}

// covers S12e-R012
#[tokio::test(flavor = "multi_thread")]
async fn a_validation_failure_is_an_error_in_the_metrics() {
    let schema =
        json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    let req = json!({"input": "x", "text": {"format": {"type": "json_schema", "name": "n",
        "schema": schema, "strict": true}}});
    let a = app(Arc::new(MockEngine::new(&["</think>{\"a\": \"no\"}"])));
    let (st, body) = post_responses(&a, &req).await;
    assert_eq!(st, StatusCode::BAD_GATEWAY, "{body}");
    let (st, m) = send(
        &a,
        Request::get("/metrics?format=prometheus")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let value = |name: &str, selector: Option<&str>| -> f64 {
        m.lines()
            .find(|l| l.starts_with(name) && selector.is_none_or(|s| l.contains(s)))
            .and_then(|l| l.split_whitespace().last())
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    };
    assert_eq!(value("vllm:request_success_total", None), 0.0, "{m}");
    assert_eq!(
        value("strata:errors_total", Some("kind=\"structured_output\"")),
        1.0,
        "{m}"
    );
}
