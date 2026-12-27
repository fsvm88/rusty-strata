//! S12b: Anthropic Messages over the scripted MockEngine.
#![allow(missing_docs)]

mod common;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::CALL;
use common::http::{app, post_with_headers as post};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::anthropic::pin_billing_stamp;
use strata_server::engine::{Engine, MockEngine};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

fn msg(text: &str) -> Value {
    json!({"model": "claude", "max_tokens": 200, "messages": [{"role": "user", "content": text}]})
}

fn events(body: &str) -> Vec<(String, Value)> {
    body.split("\n\n")
        .filter(|f| !f.is_empty())
        .map(|f| {
            let name = f
                .lines()
                .find_map(|l| l.strip_prefix("event: "))
                .unwrap()
                .to_owned();
            let data = f.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
            (name, serde_json::from_str(data).unwrap())
        })
        .collect()
}

// covers S12b-R001
// covers S12b-R003
#[tokio::test(flavor = "multi_thread")]
async fn non_stream_message_with_thinking_and_text() {
    let e = Arc::new(MockEngine::new(&["Let me think.</think>\n\nHello!"]));
    let (st, body) = post(&app(e), "/v1/messages", &msg("Hi"), &[]).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert!(v["id"].as_str().unwrap().starts_with("msg_") && v["id"].as_str().unwrap().len() == 28);
    assert_eq!(
        v["content"][0],
        json!({"type": "thinking", "thinking": "Let me think.", "signature": ""})
    );
    assert_eq!(v["content"][1], json!({"type": "text", "text": "Hello!"}));
    assert_eq!(v["stop_reason"], "end_turn");
    assert_eq!(v["stop_sequence"], Value::Null);
    assert!(
        v["usage"]["input_tokens"].as_u64().unwrap() > 0
            && v["usage"]["output_tokens"].as_u64().unwrap() > 0
    );
    assert_eq!(v["usage"]["cache_read_input_tokens"], 0);
}

// covers S12b-R002
#[tokio::test(flavor = "multi_thread")]
async fn stream_event_sequence() {
    let e = Arc::new(MockEngine::new(&["Hmm</think>Hello"]));
    let mut b = msg("Hi");
    b["stream"] = json!(true);
    let (st, body) = post(&app(e), "/v1/messages?beta=true", &b, &[]).await;
    assert_eq!(st, StatusCode::OK);
    let ev = events(&body);
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(&names[names.len() - 2..], ["message_delta", "message_stop"]);
    assert_eq!(ev[0].1["message"]["content"], json!([]));
    assert_eq!(ev[0].1["message"]["usage"]["output_tokens"], 0);
    assert!(
        ev[0].1["message"]["usage"]["input_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    // blocks: thinking (start, deltas, stop) then text (start, deltas, stop), indices 0 and 1
    let starts: Vec<&Value> = ev
        .iter()
        .filter(|(n, _)| n == "content_block_start")
        .map(|(_, v)| v)
        .collect();
    assert_eq!(starts.len(), 2);
    assert_eq!(
        starts[0]["content_block"],
        json!({"type": "thinking", "thinking": "", "signature": ""})
    );
    assert_eq!(
        starts[1]["content_block"],
        json!({"type": "text", "text": ""})
    );
    assert_eq!(
        (starts[0]["index"].clone(), starts[1]["index"].clone()),
        (json!(0), json!(1))
    );
    let stops = names.iter().filter(|n| **n == "content_block_stop").count();
    assert_eq!(stops, 2);
    let think: String = ev
        .iter()
        .filter_map(|(_, v)| v["delta"]["thinking"].as_str())
        .collect();
    let text: String = ev
        .iter()
        .filter_map(|(_, v)| v["delta"]["text"].as_str())
        .collect();
    assert_eq!((think.as_str(), text.as_str()), ("Hmm", "Hello"));
    // every stop closes the block that is open, in order: start0 ... stop0 start1 ... stop1
    let order: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| n.starts_with("content_block_s"))
        .collect();
    assert_eq!(
        order,
        [
            "content_block_start",
            "content_block_stop",
            "content_block_start",
            "content_block_stop"
        ]
    );
    let last = &ev[ev.len() - 2].1;
    assert_eq!(last["delta"]["stop_reason"], "end_turn");
    assert!(last["usage"]["output_tokens"].as_u64().unwrap() > 0);
    assert_eq!(last["usage"]["cache_read_input_tokens"], 0);
    assert!(last["usage"]["input_tokens"].as_u64().unwrap() > 0);
}

// covers S12b-R004
#[tokio::test(flavor = "multi_thread")]
async fn tool_use_block_and_stop_reason() {
    let script = format!("</think>Checking.\n\n{CALL}");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let mut b = msg("weather in Paris?");
    b["tools"] = json!([{"name": "get_weather", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]);
    let (_, body) = post(&app(e.clone()), "/v1/messages", &b, &[]).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v["content"][0],
        json!({"type": "text", "text": "Checking."})
    );
    let tu = &v["content"][1];
    assert_eq!(
        (tu["type"].clone(), tu["name"].clone(), tu["input"].clone()),
        (
            json!("tool_use"),
            json!("get_weather"),
            json!({"city": "Paris"})
        )
    );
    assert!(tu["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(v["stop_reason"], "tool_use");
    // streamed: the input arrives as pieces whose concatenation is the same JSON (S12d-R013)
    b["stream"] = json!(true);
    let (_, body) = post(&app(e), "/v1/messages", &b, &[]).await;
    let ev = events(&body);
    assert_eq!(partial_json(&ev), r#"{"city": "Paris"}"#);
    assert_eq!(
        ev.iter()
            .filter(|(n, _)| n == "content_block_start")
            .count(),
        2
    );
    assert_eq!(ev[ev.len() - 2].1["delta"]["stop_reason"], "tool_use");
}

/// The `partial_json` pieces of a stream, concatenated.
fn partial_json(ev: &[(String, Value)]) -> String {
    ev.iter()
        .filter(|(_, v)| v["delta"]["type"] == "input_json_delta")
        .map(|(_, v)| v["delta"]["partial_json"].as_str().unwrap())
        .collect()
}

fn weather_tools(b: &mut Value) {
    b["tools"] = json!([{"name": "get_weather", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]);
}

// covers S12d-R013
// covers S12b-R004
#[tokio::test(flavor = "multi_thread")]
async fn streamed_tool_use_block_gets_its_input_as_pieces() {
    let script = format!("</think>Checking.\n\n{CALL}");
    let mut b = msg("weather in Paris?");
    weather_tools(&mut b);
    b["stream"] = json!(true);
    let (_, body) = post(
        &app(Arc::new(MockEngine::new(&[script.as_str()]))),
        "/v1/messages",
        &b,
        &[],
    )
    .await;
    let ev = events(&body);
    let start = ev
        .iter()
        .position(|(n, v)| n == "content_block_start" && v["content_block"]["type"] == "tool_use")
        .unwrap();
    let block = &ev[start].1["content_block"];
    assert_eq!(block["name"], "get_weather");
    assert_eq!(block["input"], json!({}));
    assert!(block["id"].as_str().unwrap().starts_with("call_"));
    // the pieces come before the block's stop; no second block and no whole-input delta follows
    let pieces: Vec<&(String, Value)> = ev[start + 1..]
        .iter()
        .take_while(|(n, _)| n == "content_block_delta")
        .collect();
    assert!(pieces.len() >= 2, "{pieces:?}");
    assert_eq!(ev[start + 1 + pieces.len()].0, "content_block_stop");
    assert_eq!(partial_json(&ev), r#"{"city": "Paris"}"#);
    assert_eq!(ev[ev.len() - 2].1["delta"]["stop_reason"], "tool_use");
    // the folded stream is the non-stream message (S12b-R001), ids aside
    let plain = {
        b["stream"] = json!(false);
        let (_, body) = post(
            &app(Arc::new(MockEngine::new(&[script.as_str()]))),
            "/v1/messages",
            &b,
            &[],
        )
        .await;
        serde_json::from_str::<Value>(&body).unwrap()
    };
    // the ids are minted per request; everything else is the same
    let folded = strata_server::anthropic::fold_message(&ev);
    assert_eq!(folded["content"][0], plain["content"][0]);
    assert_eq!(folded["content"][1]["name"], plain["content"][1]["name"]);
    assert_eq!(folded["content"][1]["input"], plain["content"][1]["input"]);
    assert_eq!(folded["content"].as_array().unwrap().len(), 2);
    assert_eq!(folded["stop_reason"], plain["stop_reason"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_a_streamed_message_cancels_generation() {
    let long = format!("\u{3c}/think\u{3e}{}", "x".repeat(2000));
    let e = Arc::new(MockEngine::new(&[&long]).with_delay(std::time::Duration::from_millis(2)));
    let mut b = msg("x");
    b["stream"] = json!(true);
    let res = app(e.clone())
        .oneshot(
            Request::post("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(b.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let mut body = res.into_body();
    let first = body.frame().await.unwrap().unwrap();
    assert!(first.data_ref().is_some());
    drop(body); // the client hangs up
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
    // a model that re-opens  think  inside an argument: Anthropic allows one open block, so a thinking block must
    // not close the tool_use block in the middle of its input
    let script = "\u{3c}/think\u{3e}\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n\"Par \u{3c}think\u{3e} is\u{3c}/think\u{3e}\"\n</parameter>\n</function>\n</tool_call>";
    let mut b = msg("weather in Paris?");
    weather_tools(&mut b);
    b["stream"] = json!(true);
    let (_, body) = post(
        &app(Arc::new(MockEngine::new(&[script]))),
        "/v1/messages",
        &b,
        &[],
    )
    .await;
    let ev = events(&body);
    let tool_start = ev
        .iter()
        .position(|(n, v)| n == "content_block_start" && v["content_block"]["type"] == "tool_use")
        .unwrap_or_else(|| panic!("no tool_use block: {ev:?}"));
    let index = ev[tool_start].1["index"].clone();
    let tool_stop = ev
        .iter()
        .enumerate()
        .skip(tool_start + 1)
        .find(|(_, (n, v))| n == "content_block_stop" && v["index"] == index)
        .map(|(i, _)| i)
        .unwrap_or_else(|| panic!("the tool_use block never closed: {ev:?}"));
    for (i, (n, v)) in ev.iter().enumerate() {
        if n == "content_block_start" && v["content_block"]["type"] == "thinking" {
            assert!(
                i < tool_start || i > tool_stop,
                "a thinking block interrupted the call: {ev:?}"
            );
        }
        if n == "content_block_delta" && v["delta"]["type"] == "thinking_delta" {
            assert!(i > tool_stop, "thinking delta inside the call: {ev:?}");
        }
    }
    let args: Value =
        serde_json::from_str(&partial_json(&ev)).expect("the call's input is valid JSON");
    assert_eq!(args["city"], "\"Par \"");
    assert!(
        ev.iter()
            .skip(tool_stop)
            .any(|(n, v)| n == "content_block_delta"
                && v["delta"]["type"] == "thinking_delta"
                && v["delta"]["thinking"] == " is"),
        "the reasoning text is kept after the call: {ev:?}"
    );
}

// covers S12d-R013
// covers S12d-R012
#[tokio::test(flavor = "multi_thread")]
async fn streamed_call_cut_by_the_limit_still_ends_as_a_call() {
    let long = "Paris is ".repeat(40);
    let script = format!(
        "</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\n{long}\n</parameter>\n</function>\n</tool_call>"
    );
    let mut b = msg("weather in Paris?");
    weather_tools(&mut b);
    b["stream"] = json!(true);
    // the mock is byte-level: the call starts about 42 bytes in, the value after its opener (about 60)
    b["max_tokens"] = json!(90);
    let (_, body) = post(
        &app(Arc::new(MockEngine::new(&[script.as_str()]))),
        "/v1/messages",
        &b,
        &[],
    )
    .await;
    let ev = events(&body);
    assert_eq!(ev[ev.len() - 2].1["delta"]["stop_reason"], "max_tokens");
    let args: Value = serde_json::from_str(&partial_json(&ev)).expect("the pieces are JSON");
    let city = args["city"].as_str().expect("a string city");
    assert!(!city.is_empty() && long.starts_with(city), "{city:?}");
    let folded = strata_server::anthropic::fold_message(&ev);
    assert_eq!(folded["content"][0]["input"], args);
}

// covers S12d-R013
#[tokio::test(flavor = "multi_thread")]
async fn streaming_under_recovery_sends_the_input_whole() {
    let script = format!("</think>{CALL}");
    let cfg = strata_server::ServerConfig {
        tool_call_recovery: true,
        ..Default::default()
    };
    let a = strata_server::router(Arc::new(MockEngine::new(&[script.as_str()])), cfg);
    let mut b = msg("weather in Paris?");
    weather_tools(&mut b);
    b["stream"] = json!(true);
    let (_, body) = post(&a, "/v1/messages", &b, &[]).await;
    let ev = events(&body);
    let deltas = ev
        .iter()
        .filter(|(_, v)| v["delta"]["type"] == "input_json_delta")
        .count();
    assert_eq!(deltas, 1);
    assert_eq!(partial_json(&ev), r#"{"city": "Paris"}"#);
}

// covers S12b-R005
#[tokio::test(flavor = "multi_thread")]
async fn stop_reasons() {
    let e = Arc::new(MockEngine::new(&["</think>one two STOP three"]));
    let mut b = msg("x");
    b["stop_sequences"] = json!(["STOP"]);
    let v: Value =
        serde_json::from_str(&post(&app(e.clone()), "/v1/messages", &b, &[]).await.1).unwrap();
    assert_eq!(
        (v["stop_reason"].clone(), v["stop_sequence"].clone()),
        (json!("stop_sequence"), json!("STOP"))
    );
    assert_eq!(v["content"][0]["text"], "one two ");
    let mut b = msg("x");
    b["max_tokens"] = json!(4);
    let v: Value =
        serde_json::from_str(&post(&app(e.clone()), "/v1/messages", &b, &[]).await.1).unwrap();
    assert_eq!(v["stop_reason"], "max_tokens");
    assert_eq!(v["usage"]["output_tokens"], 4);
    let v: Value =
        serde_json::from_str(&post(&app(e), "/v1/messages", &msg("x"), &[]).await.1).unwrap();
    assert_eq!(v["stop_reason"], "end_turn");
}

// covers S12b-R006
#[test]
fn billing_stamp_is_pinned() {
    let s = "x-anthropic-billing-header: cc_version=2.1.170.bf4; cc_entrypoint=sdk-cli; cch=b145e; You are Claude Code.";
    assert_eq!(
        pin_billing_stamp(s),
        "x-anthropic-billing-header: cc_version=2.1.170.fff; cc_entrypoint=sdk-cli; cch=fffff; You are Claude Code."
    );
    // a plain version (3 parts) is kept; only cch changes
    let s = "x-anthropic-billing-header: cc_version=2.1.170; cch=ab12;";
    assert_eq!(
        pin_billing_stamp(s),
        "x-anthropic-billing-header: cc_version=2.1.170; cch=ffff;"
    );
    // only at the very start
    let s = "You are helpful. x-anthropic-billing-header: cch=b145e;";
    assert_eq!(pin_billing_stamp(s), s);
    let s = "no header cch=abcde;";
    assert_eq!(pin_billing_stamp(s), s);
    // values beyond the bounds are left alone
    let long = format!("x-anthropic-billing-header: cch={};", "a".repeat(17));
    assert_eq!(pin_billing_stamp(&long), long);
    assert_eq!(pin_billing_stamp(""), "");
}

// covers S12b-R007
#[tokio::test(flavor = "multi_thread")]
async fn text_before_a_tool_result_keeps_its_order() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let b = json!({"model": "c", "max_tokens": 50,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "first"},
            {"type": "tool_result", "tool_use_id": "t1", "content": "result"}]}]});
    let (st, body) = post(&app(e.clone()), "/v1/messages", &b, &[]).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let seen = e.seen.lock().unwrap();
    let prompt = e.tokenizer().decode(&seen[0].ids).unwrap();
    let roles: Vec<&str> = prompt
        .split("<|im_start|>")
        .skip(1)
        .map(|t| t.split('\n').next().unwrap())
        .collect();
    assert_eq!(&roles[..2], ["user", "tool"], "{prompt}");
}

fn parse_messages(messages: Value) -> Vec<Value> {
    strata_server::anthropic::parse_messages_request(&json!({
        "max_tokens": 5,
        "messages": messages,
    }))
    .expect("valid request")
    .messages
}

fn object_keys(v: &Value) -> Vec<&str> {
    v.as_object().unwrap().keys().map(String::as_str).collect()
}

#[test]
fn pending_fields_flush_as_messages_around_tool_results() {
    let cases = [
        ("empty", "assistant", json!([]), vec![]),
        (
            "empty blocks",
            "assistant",
            json!([{"type": "text", "text": ""}, {"type": "thinking", "thinking": ""}]),
            vec![],
        ),
        (
            "reasoning only",
            "assistant",
            json!([{"type": "thinking", "thinking": "hmm"}]),
            vec![(
                vec!["role", "content", "reasoning_content"],
                json!({"role": "assistant", "content": "", "reasoning_content": "hmm"}),
            )],
        ),
        (
            "call only",
            "assistant",
            json!([{"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "x"}}]),
            vec![(
                vec!["role", "content", "tool_calls"],
                json!({"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "read", "arguments": {"path": "x"}}}
                ]}),
            )],
        ),
        (
            "empty before a result",
            "user",
            json!([{"type": "tool_result", "tool_use_id": "t1", "content": "r"}]),
            vec![(
                vec!["role", "content"],
                json!({"role": "tool", "content": "r"}),
            )],
        ),
        (
            "text on both sides of a result",
            "user",
            json!([
                {"type": "text", "text": "before"},
                {"type": "tool_result", "tool_use_id": "t1", "content": "r"},
                {"type": "text", "text": "after"}
            ]),
            vec![
                (
                    vec!["role", "content"],
                    json!({"role": "user", "content": "before"}),
                ),
                (
                    vec!["role", "content"],
                    json!({"role": "tool", "content": "r"}),
                ),
                (
                    vec!["role", "content"],
                    json!({"role": "user", "content": "after"}),
                ),
            ],
        ),
        (
            "cleared before a result",
            "assistant",
            json!([
                {"type": "thinking", "thinking": "why"},
                {"type": "text", "text": "before"},
                {"type": "tool_use", "id": "t1", "name": "read", "input": {}},
                {"type": "tool_result", "tool_use_id": "t0", "content": "r0"},
                {"type": "text", "text": "after"}
            ]),
            vec![
                (
                    vec!["role", "content", "reasoning_content", "tool_calls"],
                    json!({"role": "assistant", "content": "before", "reasoning_content": "why",
                        "tool_calls": [{"function": {"name": "read", "arguments": {}}}]}),
                ),
                (
                    vec!["role", "content"],
                    json!({"role": "tool", "content": "r0"}),
                ),
                (
                    vec!["role", "content"],
                    json!({"role": "assistant", "content": "after"}),
                ),
            ],
        ),
    ];
    for (name, role, blocks, expected) in cases {
        let mut parsed = parse_messages(json!([
            {"role": "user", "content": "go"},
            {"role": role, "content": blocks}
        ]));
        assert_eq!(
            parsed.remove(0),
            json!({"role": "user", "content": "go"}),
            "{name}"
        );
        assert_eq!(parsed.len(), expected.len(), "{name}");
        for (message, (keys, value)) in parsed.iter().zip(&expected) {
            assert_eq!(object_keys(message).as_slice(), keys.as_slice(), "{name}");
            assert_eq!(message, value, "{name}");
        }
    }
}

// covers S12b-R006
// covers S12b-R007
#[tokio::test(flavor = "multi_thread")]
async fn system_and_message_blocks_become_template_messages() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let b = json!({"model": "c", "max_tokens": 50,
        "system": [{"type": "text", "text": "Be "}, {"type": "text", "text": "brief."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "checking"}, {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Paris"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "sunny"}]}, {"type": "text", "text": "thanks"}]}]});
    let (st, body) = post(&app(e.clone()), "/v1/messages", &b, &[]).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let seen = e.seen.lock().unwrap();
    let prompt = e.tokenizer().decode(&seen[0].ids).unwrap();
    // mock template prints "<|im_start|>{role}\n{content}<|im_end|>\n" for each message, in order
    let roles: Vec<&str> = prompt
        .split("<|im_start|>")
        .skip(1)
        .map(|t| t.split('\n').next().unwrap())
        .collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "tool", "user", "assistant"],
        "{prompt:?}"
    );
    assert!(
        prompt.starts_with("<|im_start|>system\nBe brief.<|im_end|>"),
        "{prompt:?}"
    );
    assert!(
        prompt.contains("<|im_start|>tool\nsunny<|im_end|>"),
        "{prompt:?}"
    );
    assert!(
        prompt.contains("<|im_start|>user\nthanks<|im_end|>"),
        "{prompt:?}"
    );
}

// covers S12b-R006
// covers S12b-R007
#[test]
fn a_tool_result_says_what_was_left_out_of_it() {
    let parse = |system: Value, result: Value| {
        strata_server::anthropic::parse_messages_request(&json!({
            "max_tokens": 5, "system": system,
            "messages": [
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "read", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": result}]}]}))
    };
    let tool = |result: Value| {
        let messages = parse(json!("s"), result).unwrap().messages;
        messages.last().unwrap()["content"].clone()
    };
    let image = json!({"type": "image", "source": {"type": "base64", "data": "AAAA"}});
    let note = "[image: not supported by this server, left out]";
    assert_eq!(tool(json!([image])), note);
    assert_eq!(
        tool(json!([{"type": "text", "text": "a.png "}, image, {"type": "text", "text": " end"}])),
        format!("a.png {note} end")
    );
    assert_eq!(tool(json!("plain")), "plain");
    assert_eq!(tool(json!([{"type": "text", "text": ""}])), "");
    assert_eq!(tool(Value::Null), "");

    // instructions are not something to go on without
    let refused = parse(json!([{"type": "text", "text": "s"}, image]), json!("x"));
    assert!(refused.unwrap_err().message.starts_with("system: "));
}

// covers S12b-R007
// covers S12b-R008
#[tokio::test(flavor = "multi_thread")]
async fn validation_errors() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let a = app(e);
    let bad = [
        json!({"max_tokens": 5}),
        json!({"max_tokens": 5, "messages": "x"}),
        json!({"max_tokens": 5, "messages": []}),
        json!({"max_tokens": 5, "messages": [{"role": "assistant", "content": "no user"}]}),
        json!({"max_tokens": 5, "messages": [{"role": "user"}]}),
        json!({"max_tokens": 5, "messages": [{"role": "robot", "content": "x"}]}),
        json!({"max_tokens": 5, "messages": [{"role": "user", "content": 5}]}),
        json!({"max_tokens": 5, "messages": [{"role": "user", "content": "x"}], "tools": [{"description": "no name"}]}),
        json!({"max_tokens": 5, "messages": [{"role": "user", "content": "x"}], "tools": [{"name": "f", "input_schema": "bad"}]}),
        json!({"max_tokens": 5, "messages": [{"role": "user", "content": "x"}], "temperature": -1}),
        json!({"max_tokens": 5, "messages": [{"role": "user", "content": "x"}], "stop_sequences": "STOP"}),
        json!({"max_tokens": 5, "messages": [{"role": "user", "content": "x"}], "output_config": {"effort": "ludicrous speed!"}}),
    ];
    for b in bad {
        let (st, body) = post(&a, "/v1/messages", &b, &[]).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{b} -> {body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
            "invalid_request_error"
        );
    }
}

// covers S12b-R009
#[tokio::test(flavor = "multi_thread")]
async fn thinking_controls() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    let ends_closed = |e: &Arc<MockEngine>| {
        let seen = e.seen.lock().unwrap();
        e.tokenizer()
            .decode(&seen.last().unwrap().ids)
            .unwrap()
            .ends_with("</think>\n\n")
    };
    let mut b = msg("x");
    b["thinking"] = json!({"type": "disabled"});
    post(&app(e.clone()), "/v1/messages", &b, &[]).await;
    assert!(ends_closed(&e));
    let mut b = msg("x");
    b["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
    let (st, _) = post(&app(e.clone()), "/v1/messages", &b, &[]).await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        !ends_closed(&e),
        "enabled thinking leaves the think block open"
    );
    let mut b = msg("x");
    b["output_config"] = json!({"effort": "low"});
    assert_eq!(
        post(&app(e.clone()), "/v1/messages", &b, &[]).await.0,
        StatusCode::OK
    );
    post(&app(e.clone()), "/v1/messages", &msg("x"), &[]).await;
    assert!(
        !ends_closed(&e),
        "unasked: the template's default (it thinks)"
    );
}

// covers S12b-R010
#[tokio::test(flavor = "multi_thread")]
async fn count_tokens_matches_the_prompt_without_running_the_model() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let b = msg("count my tokens please");
    let (st, body) = post(&app(e.clone()), "/v1/messages/count_tokens", &b, &[]).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let n = serde_json::from_str::<Value>(&body).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(e.seen.lock().unwrap().is_empty(), "the model must not run");
    let v: Value = serde_json::from_str(&post(&app(e), "/v1/messages", &b, &[]).await.1).unwrap();
    assert_eq!(
        v["usage"]["input_tokens"].as_u64().unwrap(),
        n,
        "same prompt as the real request"
    );
    let (st, _) = post(
        &app(Arc::new(MockEngine::new(&["x"]))),
        "/v1/messages/count_tokens",
        &json!({"messages": "bad"}),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

// covers S12b-R010
#[tokio::test(flavor = "multi_thread")]
async fn count_tokens_answers_past_the_context_instead_of_refusing() {
    // counting a long document is the point of the endpoint; only a real request has to fit the context
    let e = Arc::new(MockEngine::new(&["x"]).with_context(64));
    let b = msg(&"a long prompt ".repeat(40));
    let (st, body) = post(&app(e.clone()), "/v1/messages/count_tokens", &b, &[]).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let n = serde_json::from_str::<Value>(&body).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(n > 64, "the count must exceed the 64-token context: {n}");
    assert!(e.seen.lock().unwrap().is_empty(), "the model must not run");
    let (st, _) = post(&app(e), "/v1/messages", &b, &[]).await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "the same prompt is still refused when it would run"
    );
}

// covers S12b-R011
#[tokio::test(flavor = "multi_thread")]
async fn auth_headers() {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let a = router(
        e,
        ServerConfig {
            api_key: Some("k".into()),
            ..ServerConfig::default()
        },
    );
    assert_eq!(
        post(&a, "/v1/messages", &msg("x"), &[]).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        post(
            &a,
            "/v1/messages",
            &msg("x"),
            &[("x-api-key", "k"), ("anthropic-version", "2023-06-01")]
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        post(
            &a,
            "/v1/messages?beta=true",
            &msg("x"),
            &[("authorization", "Bearer k")]
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        post(&a, "/v1/messages/count_tokens", &msg("x"), &[])
            .await
            .0,
        StatusCode::UNAUTHORIZED
    );
}

// covers S12b-R007
#[test]
fn tool_use_inputs_are_normalised_like_openai_arguments() {
    use strata_server::anthropic::parse_messages_request;
    let b = json!({"model": "c", "max_tokens": 10, "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "f", "input": "{\"city\":\"Paris\"}"},
            {"type": "tool_use", "id": "b", "name": "g", "input": "not json"}
        ]}
    ]});
    let r = parse_messages_request(&b).unwrap();
    let calls = r.messages[1]["tool_calls"].as_array().unwrap();
    assert_eq!(calls[0]["function"]["arguments"], json!({"city": "Paris"}));
    assert_eq!(
        calls[1]["function"]["arguments"],
        json!({"arguments": "not json"})
    );
}

// covers S12d-R013
#[tokio::test(flavor = "multi_thread")]
async fn a_call_rescued_inside_a_streamed_argument_waits_for_the_streamed_call() {
    // a model that re-opens  think  inside an argument and writes a complete declared call there: the rescued call
    // must not arrive between the streamed call's start and its end, or the streamed call is closed mid-JSON and
    // then emitted a second time (every encoder ends a streamed call on the next call event)
    let inner = "\u{3c}tool_call\u{3e}\n\u{3c}function=get_weather\u{3e}\n\u{3c}parameter=city\u{3e}\n\"X\"\n\u{3c}/parameter\u{3e}\n\u{3c}/function\u{3e}\n\u{3c}/tool_call\u{3e}";
    let script = format!(
        "\u{3c}/think\u{3e}\n\n\u{3c}tool_call\u{3e}\n\u{3c}function=get_weather\u{3e}\n\u{3c}parameter=city\u{3e}\n\"Par \u{3c}think\u{3e}\n{inner}\n\u{3c}/think\u{3e}\"\n\u{3c}/parameter\u{3e}\n\u{3c}/function\u{3e}\n\u{3c}/tool_call\u{3e}"
    );
    let mut b = msg("weather in Paris?");
    weather_tools(&mut b);
    b["stream"] = json!(true);
    let (_, body) = post(
        &app(Arc::new(MockEngine::new(&[&script]))),
        "/v1/messages",
        &b,
        &[],
    )
    .await;
    let ev = events(&body);
    // every tool_use block's deltas concatenate to valid JSON (a block closed mid-argument would not)
    let mut blocks: Vec<String> = Vec::new();
    for (n, v) in &ev {
        if n == "content_block_start" && v["content_block"]["type"] == "tool_use" {
            blocks.push(String::new());
        }
        if n == "content_block_delta" && v["delta"]["type"] == "input_json_delta" {
            let last = blocks.last_mut().expect("a delta outside a block");
            last.push_str(v["delta"]["partial_json"].as_str().unwrap());
        }
    }
    let parsed: Vec<Value> = blocks
        .iter()
        .map(|s| {
            serde_json::from_str(s).unwrap_or_else(|e| panic!("block input {s:?} is not JSON: {e}"))
        })
        .collect();
    assert_eq!(parsed.len(), 2, "the streamed and the rescued call: {ev:?}");
    assert_eq!(parsed[0]["city"], "\"Par \"");
    assert_eq!(parsed[1]["city"], "\"X\"");
}
