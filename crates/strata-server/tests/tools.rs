//! S12d: tool-call parsing and the OpenAI tool_calls wire shape.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::toolcall::{ToolEvent, ToolParser};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n</tool_call>";

fn schemas() -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("get_weather".into(), json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "code": {"type": "string"}}}));
    m
}

fn run(chunks: &[&str]) -> Vec<ToolEvent> {
    let mut p = ToolParser::new(schemas());
    let mut out = Vec::new();
    for c in chunks {
        out.extend(p.push(c));
    }
    out.extend(p.finish());
    out
}

fn merged(events: Vec<ToolEvent>) -> Vec<ToolEvent> {
    // adjacent content pieces merged, so chunking does not matter
    let mut out: Vec<ToolEvent> = Vec::new();
    for e in events {
        match (out.last_mut(), e) {
            (Some(ToolEvent::Content(a)), ToolEvent::Content(b)) => a.push_str(&b),
            (_, e) => out.push(e),
        }
    }
    out
}

// covers S12d-R001
#[test]
fn parses_a_call_with_typed_arguments() {
    let ev = merged(run(&[&format!("Let me check.\n\n{CALL}")]));
    assert_eq!(ev.len(), 2, "{ev:?}");
    assert_eq!(ev[0], ToolEvent::Content("Let me check.".into()));
    let ToolEvent::Call { name, arguments } = &ev[1] else {
        panic!("{ev:?}")
    };
    assert_eq!(name, "get_weather");
    assert_eq!(arguments["city"], "Paris", "string type stays a string");
    assert_eq!(arguments["days"], 3, "integer is JSON-decoded");
    assert_eq!(
        arguments["opts"],
        json!({"a": [1, 2]}),
        "undeclared type: JSON object decoded"
    );
    assert_eq!(
        arguments.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["city", "days", "opts"],
        "source order"
    );
}

// covers S12d-R001
#[test]
fn values_keep_inner_newlines_and_declared_strings_are_not_decoded() {
    let body = "<tool_call>\n<function=get_weather>\n<parameter=code>\n123\n</parameter>\n<parameter=city>\nline1\nline2\n\n</parameter>\n</function>\n</tool_call>";
    let ev = run(&[body]);
    let ToolEvent::Call { arguments, .. } = &ev[0] else {
        panic!("{ev:?}")
    };
    assert_eq!(arguments["code"], "123", "declared string stays text");
    assert_eq!(
        arguments["city"], "line1\nline2\n",
        "only one trailing newline is removed"
    );
}

// covers S12d-R003
#[test]
fn chunking_does_not_change_the_result() {
    let text = format!("before {CALL} after");
    let whole = merged(run(&[&text]));
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(merged(run(&refs)), whole);
    for step in [2usize, 3, 5, 7, 11] {
        let parts: Vec<String> = text
            .as_bytes()
            .chunks(step)
            .map(|c| String::from_utf8_lossy(c).into_owned())
            .collect();
        // only split on char boundaries: ascii text here
        let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
        assert_eq!(merged(run(&refs)), whole, "step {step}");
    }
    assert_eq!(whole.len(), 3);
    assert_eq!(whole[0], ToolEvent::Content("before".into()));
    assert_eq!(whole[2], ToolEvent::Content(" after".into()));
}

// covers S12d-R003
#[test]
fn partial_openers_are_never_emitted() {
    let mut p = ToolParser::new(schemas());
    // the space before a possible opener is held too (whitespace before a call is dropped), so chunking cannot change the text
    let first = p.push("hello <tool_");
    assert_eq!(first, vec![ToolEvent::Content("hello".into())]);
    let rest = p.push("x is not a call");
    assert_eq!(
        merged(first.into_iter().chain(rest).chain(p.finish()).collect()),
        vec![ToolEvent::Content("hello <tool_x is not a call".into())]
    );
}

// covers S12d-R002
#[test]
fn malformed_blocks_are_content() {
    for bad in [
        "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
        "<tool_call></tool_call>",
        "<tool_call>\nnot a function\n</tool_call>",
        "<tool_call>\n<function=f\n</tool_call>",
    ] {
        let ev = merged(run(&["x ", bad, " y"]));
        assert_eq!(ev, vec![ToolEvent::Content(format!("x {bad} y"))], "{bad}");
    }
}

// covers S12d-R004
#[test]
fn several_calls() {
    let two = format!("{CALL}\n{CALL}");
    let ev = merged(run(&[&two]));
    assert_eq!(
        ev.iter()
            .filter(|e| matches!(e, ToolEvent::Call { .. }))
            .count(),
        2,
        "{ev:?}"
    );
}

// covers S12d-R005
#[test]
fn a_cut_call_is_content() {
    let cut = "ok <tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
    let ev = merged(run(&[cut]));
    assert_eq!(ev, vec![ToolEvent::Content(cut.into())]);
}

async fn post(a: &axum::Router, body: &Value) -> (StatusCode, String) {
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
    let st = res.status();
    (
        st,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
    )
}

fn tools_req(stream: bool) -> Value {
    json!({"messages": [{"role": "user", "content": "weather?"}], "stream": stream, "tools": [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]})
}

// covers S12d-R006
#[tokio::test(flavor = "multi_thread")]
async fn openai_non_stream_tool_calls() {
    let script = format!("</think>Let me check.\n\n{CALL}");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let (st, body) = post(&router(e, ServerConfig::default()), &tools_req(false)).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["content"], "Let me check.");
    let c = &m["tool_calls"][0];
    assert_eq!(c["type"], "function");
    assert!(
        c["id"].as_str().unwrap().starts_with("call_") && c["id"].as_str().unwrap().len() == 29
    );
    assert_eq!(c["function"]["name"], "get_weather");
    assert_eq!(
        c["function"]["arguments"], r#"{"city": "Paris", "days": 3, "opts": {"a": [1, 2]}}"#,
        "Python json.dumps spelling"
    );
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}

// covers S12d-R006
#[tokio::test(flavor = "multi_thread")]
async fn openai_stream_tool_calls() {
    let script = format!("</think>{CALL}");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let (_, text) = post(&router(e, ServerConfig::default()), &tools_req(true)).await;
    let chunks: Vec<Value> = text
        .split("\n\n")
        .filter_map(|f| f.strip_prefix("data: "))
        .filter(|f| *f != "[DONE]")
        .map(|f| serde_json::from_str(f).unwrap())
        .collect();
    let calls: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"].get("tool_calls"))
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0][0]["index"], 0);
    assert_eq!(calls[0][0]["function"]["name"], "get_weather");
    assert!(
        calls[0][0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .contains("Paris")
    );
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
    assert!(
        !text.contains("<tool_call"),
        "the raw tags never reach the client"
    );
}

// covers S12d-R006
// covers S12d-R005
#[tokio::test(flavor = "multi_thread")]
async fn a_call_cut_by_max_tokens_is_not_a_tool_call() {
    let script = format!("</think>{CALL}");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let mut req = tools_req(false);
    req["max_tokens"] = json!(30);
    let (_, body) = post(&router(e, ServerConfig::default()), &req).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert!(v["choices"][0]["message"].get("tool_calls").is_none());
    assert!(
        v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .starts_with("<tool_call>")
    );
}

// covers S12d-R006
#[tokio::test(flavor = "multi_thread")]
async fn tool_results_and_assistant_calls_in_history_are_accepted() {
    let e = Arc::new(MockEngine::new(&["</think>It is sunny."]));
    let req = json!({"messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}]});
    let (st, body) = post(&router(e, ServerConfig::default()), &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["message"]["content"],
        "It is sunny."
    );
}

// covers S12d-R009
#[test]
fn recovery_reads_json_inside_the_wrapper() {
    let run_with = |on: bool, text: &str| {
        let mut p = ToolParser::new(schemas()).with_recovery(on);
        let mut out = p.push(text);
        out.extend(p.finish());
        merged(out)
    };
    let body = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>";
    let want = vec![ToolEvent::Call {
        name: "get_weather".into(),
        arguments: json!({"city": "Rome"}),
    }];
    assert_eq!(run_with(true, body), want);
    // off by default: the block stays content
    assert_eq!(run_with(false, body), vec![ToolEvent::Content(body.into())]);
    // "parameters" alias and arguments as a JSON string
    let alt = "<tool_call>{\"name\":\"get_weather\",\"parameters\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}</tool_call>";
    assert_eq!(
        run_with(true, alt),
        vec![ToolEvent::Call {
            name: "get_weather".into(),
            arguments: json!({"city": "Oslo"})
        }]
    );
    // undeclared tool, non-object arguments, bad JSON: content
    for bad in [
        "<tool_call>{\"name\":\"nope\",\"arguments\":{}}</tool_call>",
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":[1]}</tool_call>",
        "<tool_call>{oops}</tool_call>",
    ] {
        assert_eq!(run_with(true, bad), vec![ToolEvent::Content(bad.into())]);
    }
}

// covers S12d-R010
#[test]
fn recovery_reads_parameter_opener_and_batches() {
    let go = |on: bool, text: &str| {
        let mut p = ToolParser::new(schemas()).with_recovery(on);
        let mut out = p.push(text);
        out.extend(p.finish());
        merged(out)
    };
    let call = |c: &str| ToolEvent::Call {
        name: "get_weather".into(),
        arguments: json!({"city": c}),
    };
    let opener = "<tool_call>\n<parameter=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(go(true, opener), vec![call("Rome")]);
    assert_eq!(go(false, opener), vec![ToolEvent::Content(opener.into())]);
    let one = "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>";
    let two = "<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>";
    let batch = format!("<tool_call>\n{one}\n{two}\n</tool_call>");
    assert_eq!(go(true, &batch), vec![call("Rome"), call("Oslo")]);
    // the template form is unchanged with recovery on
    assert_eq!(go(true, CALL).len(), 1);
    // a declared-tool check: an unknown name in the opener stays content
    let bad = "<tool_call>\n<parameter=nope>\n<parameter=city>\nX\n</parameter>\n</tool_call>";
    assert_eq!(go(true, bad), vec![ToolEvent::Content(bad.into())]);
}

// covers S12d-R011
#[test]
fn recovery_reads_bare_function_calls() {
    let go = |on: bool, chunks: &[&str]| {
        let mut p = ToolParser::new(schemas()).with_recovery(on);
        let mut out = Vec::new();
        for c in chunks {
            out.extend(p.push(c));
        }
        out.extend(p.finish());
        merged(out)
    };
    let call = ToolEvent::Call {
        name: "get_weather".into(),
        arguments: json!({"city": "Paris"}),
    };
    let bare = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";
    let text = format!("Checking.\n{bare}\n</tool_call>");
    let want = vec![ToolEvent::Content("Checking.".into()), call.clone()];
    assert_eq!(go(true, &[&text]), want);
    // one char at a time gives the same events
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(go(true, &refs), want, "chunking must not matter");
    // off by default: the whole text stays content
    assert_eq!(go(false, &[&text]), vec![ToolEvent::Content(text.clone())]);
    // mid-line: not a call
    let mid = format!("Call it as {bare}");
    assert_eq!(go(true, &[&mid]), vec![ToolEvent::Content(mid.clone())]);
    // inside a code fence: not a call
    let fenced = format!("```\n{bare}\n```");
    assert_eq!(
        go(true, &[&fenced]),
        vec![ToolEvent::Content(fenced.clone())]
    );
    // inline code left open: not a call
    let ticked = format!("Use `{bare}");
    assert_eq!(
        go(true, &[&ticked]),
        vec![ToolEvent::Content(ticked.clone())]
    );
    // undeclared name: content
    let other = bare.replace("get_weather", "nope");
    assert_eq!(go(true, &[&other]), vec![ToolEvent::Content(other.clone())]);
    // cut mid-call: content, no call
    let cut = format!("Checking.\n{}", &bare[..30]);
    assert_eq!(go(true, &[&cut]), vec![ToolEvent::Content(cut.clone())]);
}
