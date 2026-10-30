//! S12d-R014: a complete call written inside the reasoning is a real call only if the turn shows it was an act.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Map, Value, json};
use strata_server::engine::MockEngine;
use strata_server::think::{Kind, ThinkSplitter};
use strata_server::toolcall::{ReasonCalls, ReasonEvent};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

fn schemas() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(
        "get_weather".into(),
        json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    );
    m
}

/// What a client sees, in order: reasoning, a call, answer text.
#[derive(Debug, Clone, PartialEq)]
enum Item {
    Reasoning(String),
    Call(String, Value),
    Content(String),
}

fn push_events(evs: Vec<ReasonEvent>, out: &mut Vec<Item>) {
    for ev in evs {
        out.push(match ev {
            ReasonEvent::Reasoning(t) => Item::Reasoning(t),
            ReasonEvent::Call { name, arguments } => Item::Call(name, arguments),
        });
    }
}

/// The routing of the generation loop (`spawn_generation`): reasoning pieces go through `ReasonCalls`, the first answer
/// piece settles the reasoning, and the end of the turn settles what is left.
fn route(kind: Kind, text: String, rc: &mut ReasonCalls, out: &mut Vec<Item>) {
    match kind {
        Kind::Reasoning => push_events(rc.push(&text), out),
        Kind::Content => {
            push_events(rc.answer_started(), out);
            out.push(Item::Content(text));
        }
    }
}

fn merge(items: Vec<Item>) -> Vec<Item> {
    let mut out: Vec<Item> = Vec::new();
    for it in items {
        match (out.last_mut(), it) {
            (Some(Item::Reasoning(a)), Item::Reasoning(b)) => a.push_str(&b),
            (Some(Item::Content(a)), Item::Content(b)) => a.push_str(&b),
            (_, it) => out.push(it),
        }
    }
    out
}

/// `natural`: the engine stopped by itself (false: cut by max tokens or cancelled).
fn run(chunks: &[&str], natural: bool) -> Vec<Item> {
    run_with(chunks, natural, false)
}

/// `recover`: the request's `tool_call_recovery` (S12d-R016).
fn run_with(chunks: &[&str], natural: bool, recover: bool) -> Vec<Item> {
    let mut think = ThinkSplitter::new(true);
    let mut rc = ReasonCalls::new(schemas()).with_recovery(recover);
    let mut out = Vec::new();
    for c in chunks {
        for (kind, text) in think.push(c) {
            route(kind, text, &mut rc, &mut out);
        }
        // `</think>` settles the reasoning even when no answer text follows it (as in lib.rs)
        if !think.in_reasoning() {
            push_events(rc.answer_started(), &mut out);
        }
    }
    for (kind, text) in think.finish() {
        route(kind, text, &mut rc, &mut out);
    }
    push_events(rc.finish(natural), &mut out);
    merge(out)
}

fn get_weather() -> Item {
    Item::Call("get_weather".into(), json!({"city": "Paris"}))
}

// covers S12d-R014
#[test]
fn a_call_before_the_end_of_reasoning_is_rescued() {
    let text = format!("Let me check.\n{CALL}\n</think>Checking.");
    assert_eq!(
        run(&[&text], true),
        vec![
            Item::Reasoning("Let me check.\n".into()),
            get_weather(),
            Item::Content("Checking.".into()),
        ]
    );
}

// covers S12d-R014
#[test]
fn a_call_at_the_end_of_the_turn_is_rescued() {
    let text = format!("Let me check.\n{CALL}\n");
    assert_eq!(
        run(&[&text], true),
        vec![Item::Reasoning("Let me check.\n".into()), get_weather()]
    );
}

// covers S12d-R014
#[test]
fn a_call_before_think_end_is_an_act_even_if_the_turn_is_cut_after_it() {
    // `</think>` ends the reasoning: a cut only matters while the model is still reasoning
    for text in [format!("{CALL}\n</think>"), format!("{CALL}\n</think>\n\n")] {
        assert_eq!(run(&[&text], false), vec![get_weather()], "{text:?}");
    }
}

// covers S12d-R014
#[test]
fn consecutive_calls_are_rescued_in_order() {
    let text = format!("{CALL}\n{CALL}\n</think>ok");
    assert_eq!(
        run(&[&text], true),
        vec![get_weather(), get_weather(), Item::Content("ok".into())]
    );
}

// covers S12d-R014
#[test]
fn a_call_followed_by_text_is_refused() {
    let text = format!("{CALL} and then more</think>ok");
    assert_eq!(
        run(&[&text], true),
        vec![
            Item::Reasoning(format!("{CALL} and then more")),
            Item::Content("ok".into()),
        ]
    );
}

// covers S12d-R014
#[test]
fn a_call_quoted_in_a_code_fence_or_inline_code_is_refused() {
    let fenced = format!("```\n{CALL}\n```\n</think>ok");
    assert_eq!(
        run(&[&fenced], true),
        vec![
            Item::Reasoning(format!("```\n{CALL}\n```\n")),
            Item::Content("ok".into()),
        ]
    );
    let inline = format!("use `{CALL}` here</think>ok");
    assert_eq!(
        run(&[&inline], true),
        vec![
            Item::Reasoning(format!("use `{CALL}` here")),
            Item::Content("ok".into()),
        ]
    );
}

// covers S12d-R014
#[test]
fn an_undeclared_tool_is_never_rescued() {
    let undeclared = CALL.replace("get_weather", "other_tool");
    let text = format!("{undeclared}\n</think>ok");
    assert_eq!(
        run(&[&text], true),
        vec![
            Item::Reasoning(format!("{undeclared}\n")),
            Item::Content("ok".into()),
        ]
    );
}

// covers S12d-R014
#[test]
fn a_cut_turn_keeps_its_calls_and_open_candidates_as_reasoning() {
    let mut rc = ReasonCalls::new(schemas()).with_recovery(false);
    let mut out = Vec::new();
    push_events(rc.push(&format!("hi\n{CALL}\n")), &mut out);
    push_events(rc.finish(false), &mut out);
    assert_eq!(merge(out), vec![Item::Reasoning(format!("hi\n{CALL}\n"))]);

    let mut rc = ReasonCalls::new(schemas()).with_recovery(false);
    let mut out = Vec::new();
    push_events(rc.push("hi\n<tool_call>\n<function=get_weather>"), &mut out);
    push_events(rc.finish(true), &mut out);
    assert_eq!(
        merge(out),
        vec![Item::Reasoning(
            "hi\n<tool_call>\n<function=get_weather>".into()
        )]
    );
}

// covers S12d-R014
// covers S12d-R003
#[test]
fn the_result_does_not_depend_on_chunking() {
    let texts = [
        format!("Let me check.\n{CALL}\n</think>ok"),
        format!("Let me check.\n{CALL}\n"),
        format!("{CALL} and more</think>ok"),
        format!("```\n{CALL}\n```\n</think>ok"),
        format!("{CALL}\n{CALL}\n</think>ok"),
        format!("x <tool_\n{CALL}</think>ok"),
    ];
    for text in &texts {
        let whole = run(&[text], true);
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        assert_eq!(run(&refs, true), whole, "char by char: {text}");
        for step in [3usize, 7] {
            let parts: Vec<String> = text
                .as_bytes()
                .chunks(step)
                .map(|c| String::from_utf8_lossy(c).into_owned())
                .collect();
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            assert_eq!(run(&refs, true), whole, "step {step}: {text}");
        }
    }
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
    json!({"messages": [{"role": "user", "content": "weather?"}], "stream": stream, "tools": [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]})
}

// covers S12d-R014
// covers S12d-R006
#[tokio::test(flavor = "multi_thread")]
async fn a_rescued_call_is_the_message_call_and_finish_is_tool_calls() {
    let script = format!("Let me check.\n{CALL}\n</think>Checking.");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let (st, body) = post(&router(e, ServerConfig::default()), &tools_req(false)).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], "Let me check.\n");
    assert_eq!(m["content"], "Checking.");
    assert_eq!(m["tool_calls"][0]["function"]["name"], "get_weather");
    assert_eq!(
        m["tool_calls"][0]["function"]["arguments"],
        r#"{"city": "Paris"}"#
    );
    assert_eq!(m["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}

// covers S12d-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_call_stays_reasoning_and_finish_is_stop() {
    let script = format!("Let me check.\n{CALL} and I will guess.\n</think>It is sunny.");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let (_, body) = post(&router(e, ServerConfig::default()), &tools_req(false)).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(
        m["reasoning_content"],
        format!("Let me check.\n{CALL} and I will guess.\n")
    );
    assert_eq!(m["content"], "It is sunny.");
    assert!(m.get("tool_calls").is_none(), "{body}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
}

// covers S12d-R014
// covers S12d-R012
#[tokio::test(flavor = "multi_thread")]
async fn a_rescued_call_streams_as_one_whole_call() {
    let script = format!("Let me check.\n{CALL}\n</think>Checking.");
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
        .map(|t| &t[0])
        .collect();
    assert_eq!(
        calls.len(),
        1,
        "one whole call, no start and no pieces: {text}"
    );
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city": "Paris"}"#);
    assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
    let reasoning: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(reasoning, "Let me check.\n");
    assert!(
        !text.contains("<tool_call"),
        "the raw tags never reach the client"
    );
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
}

async fn post_to(a: &axum::Router, path: &str, body: &Value) -> String {
    let res = a
        .clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK, "{path}");
    String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap()
}

// covers S12d-R014
// covers S12d-R013
#[tokio::test(flavor = "multi_thread")]
async fn anthropic_stream_closes_the_thinking_block_before_a_rescued_call() {
    let script = format!("Let me check.\n{CALL}\n</think>Checking.");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let req = json!({"model": "claude", "max_tokens": 200, "stream": true,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"name": "get_weather", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]});
    let body = post_to(&router(e, ServerConfig::default()), "/v1/messages", &req).await;
    let ev: Vec<(String, Value)> = body
        .split("\n\n")
        .filter(|f| !f.is_empty())
        .map(|f| {
            let data = f.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
            (String::new(), serde_json::from_str(data).unwrap())
        })
        .collect();
    let thinking = ev
        .iter()
        .find(|(_, v)| v["content_block"]["type"] == "thinking")
        .expect("a thinking block");
    let think_index = thinking.1["index"].clone();
    let think_stop = ev
        .iter()
        .position(|(_, v)| v["type"] == "content_block_stop" && v["index"] == think_index)
        .unwrap();
    let tool = ev
        .iter()
        .position(|(_, v)| v["content_block"]["type"] == "tool_use")
        .expect("a tool_use block");
    assert!(think_stop < tool, "the thinking block closes first: {body}");
    assert_eq!(ev[tool].1["content_block"]["name"], "get_weather");
    let partial: String = ev
        .iter()
        .filter_map(|(_, v)| v["delta"]["partial_json"].as_str())
        .collect();
    assert_eq!(partial, r#"{"city": "Paris"}"#);
    assert_eq!(ev[ev.len() - 2].1["delta"]["stop_reason"], "tool_use");
    assert!(
        !body.contains("<tool_call"),
        "the raw tags never reach the client"
    );
}

// covers S12d-R014
// covers S12d-R013
#[tokio::test(flavor = "multi_thread")]
async fn responses_stream_completes_the_reasoning_item_before_a_rescued_call() {
    let script = format!("Let me check.\n{CALL}\n</think>Checking.");
    let e = Arc::new(MockEngine::new(&[script.as_str()]));
    let req = json!({"input": "weather?", "stream": true, "tools": [{"type": "function", "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]});
    let body = post_to(&router(e, ServerConfig::default()), "/v1/responses", &req).await;
    let evs: Vec<Value> = body
        .split("\n\n")
        .filter_map(|f| f.lines().find_map(|l| l.strip_prefix("data: ")))
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let reasoning_done = evs
        .iter()
        .position(|v| v["type"] == "response.output_item.done" && v["item"]["type"] == "reasoning")
        .expect("the reasoning item completes");
    let call_added = evs
        .iter()
        .position(|v| {
            v["type"] == "response.output_item.added" && v["item"]["type"] == "function_call"
        })
        .expect("the call item opens");
    assert!(reasoning_done < call_added, "{body}");
    let call_done = evs
        .iter()
        .find(|v| v["type"] == "response.output_item.done" && v["item"]["type"] == "function_call")
        .unwrap();
    assert_eq!(call_done["item"]["status"], "completed");
    assert_eq!(call_done["item"]["name"], "get_weather");
    assert_eq!(call_done["item"]["arguments"], r#"{"city": "Paris"}"#);
    let reasoning: String = evs
        .iter()
        .filter(|v| v["type"] == "response.reasoning_text.delta")
        .filter_map(|v| v["delta"].as_str())
        .collect();
    assert_eq!(reasoning, "Let me check.\n");
    assert!(
        !body.contains("<tool_call"),
        "the raw tags never reach the client"
    );
}

// covers S15-R023
#[test]
fn rescued_and_refused_calls_are_counted() {
    let mut rc = ReasonCalls::new(schemas()).with_recovery(false);
    rc.push(&format!("Let me check.\n{CALL}\n"));
    rc.answer_started();
    assert_eq!((rc.rescued, rc.refused), (1, 0));
    let mut rc = ReasonCalls::new(schemas()).with_recovery(false);
    rc.push(&format!("{CALL} and I will guess.\n"));
    rc.answer_started();
    assert_eq!((rc.rescued, rc.refused), (0, 1));
}

// covers S12d-R015
#[test]
fn a_rescued_call_whose_value_holds_a_tool_call_close_tag_is_read_whole() {
    let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nsee </tool_call> here\n</parameter>\n</function>\n</tool_call>";
    let mut rc = ReasonCalls::new(schemas());
    let mut out = Vec::new();
    route(Kind::Reasoning, call.to_owned(), &mut rc, &mut out);
    route(Kind::Content, "Done.".into(), &mut rc, &mut out);
    assert_eq!(
        merge(out),
        vec![
            Item::Call(
                "get_weather".into(),
                json!({"city": "see </tool_call> here"})
            ),
            Item::Content("Done.".into()),
        ]
    );
}

/// The call forms of R009 to R011, each with the calls it holds (`get_weather`, city Paris; the batch adds Oslo).
fn recovery_forms() -> Vec<(&'static str, String, Vec<Item>)> {
    let paris = get_weather();
    let oslo = Item::Call("get_weather".into(), json!({"city": "Oslo"}));
    vec![
        ("template", CALL.to_owned(), vec![paris.clone()]),
        (
            "json",
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>".into(),
            vec![paris.clone()],
        ),
        (
            "opener",
            "<tool_call>\n<parameter=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
                .into(),
            vec![paris.clone()],
        ),
        (
            "bare",
            "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>".into(),
            vec![paris.clone()],
        ),
        (
            "batch",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n\
             <function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
                .into(),
            vec![paris, oslo],
        ),
    ]
}

// covers S12d-R016
#[test]
fn each_recovery_form_is_rescued_at_think_end() {
    for (name, form, calls) in recovery_forms() {
        let text = format!("Let me check.\n{form}\n</think>Checking.");
        let mut want = vec![Item::Reasoning("Let me check.\n".into())];
        want.extend(calls.clone());
        want.push(Item::Content("Checking.".into()));
        assert_eq!(run_with(&[&text], true, true), want, "{name}");
        // the end of a naturally stopped turn settles it the same way
        let text = format!("Let me check.\n{form}\n");
        let mut want = vec![Item::Reasoning("Let me check.\n".into())];
        want.extend(calls);
        assert_eq!(run_with(&[&text], true, true), want, "{name} at the end");
    }
}

// covers S12d-R016
#[test]
fn a_recovery_form_followed_by_text_is_refused() {
    for (name, form, _) in recovery_forms() {
        let text = format!("{form} and more</think>ok");
        assert_eq!(
            run_with(&[&text], true, true),
            vec![
                Item::Reasoning(format!("{form} and more")),
                Item::Content("ok".into()),
            ],
            "{name}"
        );
    }
}

// covers S12d-R016
#[test]
fn a_recovery_form_quoted_in_a_fence_or_inline_code_is_refused() {
    for (name, form, _) in recovery_forms() {
        let fenced = format!("```\n{form}\n```\n</think>ok");
        assert_eq!(
            run_with(&[&fenced], true, true),
            vec![
                Item::Reasoning(format!("```\n{form}\n```\n")),
                Item::Content("ok".into()),
            ],
            "fenced {name}"
        );
        let inline = format!("use `{form}` here</think>ok");
        assert_eq!(
            run_with(&[&inline], true, true),
            vec![
                Item::Reasoning(format!("use `{form}` here")),
                Item::Content("ok".into()),
            ],
            "inline {name}"
        );
    }
}

// covers S12d-R016
#[test]
fn an_undeclared_name_is_never_rescued_under_recovery() {
    for (name, form, _) in recovery_forms() {
        let undeclared = form.replace("get_weather", "other_tool");
        let text = format!("{undeclared}\n</think>ok");
        assert_eq!(
            run_with(&[&text], true, true),
            vec![
                Item::Reasoning(format!("{undeclared}\n")),
                Item::Content("ok".into()),
            ],
            "{name}"
        );
    }
    // one undeclared call in a batch makes the whole block text
    let mixed = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n<function=other_tool>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        run_with(&[&format!("{mixed}\n</think>ok")], true, true),
        vec![
            Item::Reasoning(format!("{mixed}\n")),
            Item::Content("ok".into())
        ]
    );
}

// covers S12d-R016
#[test]
fn recovery_forms_stay_text_when_recovery_is_off() {
    // the batch is not here: without recovery it reads as one merged template call (S12d-R010)
    for (name, form, _) in recovery_forms()
        .into_iter()
        .filter(|f| ["json", "opener", "bare"].contains(&f.0))
    {
        let text = format!("{form}\n</think>ok");
        assert_eq!(
            run_with(&[&text], true, false),
            vec![
                Item::Reasoning(format!("{form}\n")),
                Item::Content("ok".into())
            ],
            "{name}"
        );
    }
}

// covers S12d-R016
#[test]
fn recovery_forms_mix_in_order() {
    let bare = recovery_forms()[3].1.clone();
    let json_call = recovery_forms()[1].1.clone();
    let opener = recovery_forms()[2].1.clone();
    let text = format!("{bare}\n{json_call}\n{opener}\n</think>ok");
    assert_eq!(
        run_with(&[&text], true, true),
        vec![
            get_weather(),
            get_weather(),
            get_weather(),
            Item::Content("ok".into())
        ]
    );
    // a stray </tool_call> after a bare call belongs to it, and the next call still counts
    let text = format!("{bare}\n</tool_call>\n{CALL}\n</think>ok");
    assert_eq!(
        run_with(&[&text], true, true),
        vec![get_weather(), get_weather(), Item::Content("ok".into())]
    );
}

// covers S12d-R016
#[test]
fn a_batch_is_one_candidate_that_settles_as_its_calls() {
    let batch = recovery_forms()[4].1.clone();
    let paris = get_weather();
    let oslo = Item::Call("get_weather".into(), json!({"city": "Oslo"}));
    assert_eq!(
        run_with(&[&format!("{batch}\n</think>ok")], true, true),
        vec![paris.clone(), oslo.clone(), Item::Content("ok".into())]
    );
    // refused as a whole: both calls are text
    assert_eq!(
        run_with(&[&format!("{batch} x</think>ok")], true, true),
        vec![
            Item::Reasoning(format!("{batch} x")),
            Item::Content("ok".into())
        ]
    );
}

// covers S12d-R016
// covers S15-R023
#[test]
fn recovery_forms_are_counted_per_call() {
    let forms = recovery_forms();
    let mut rc = ReasonCalls::new(schemas()).with_recovery(true);
    rc.push(&format!("{}\n", forms[4].1));
    rc.answer_started();
    assert_eq!((rc.rescued, rc.refused), (2, 0));
    let mut rc = ReasonCalls::new(schemas()).with_recovery(true);
    rc.push(&format!("{} and I will guess.\n", forms[3].1));
    rc.answer_started();
    assert_eq!((rc.rescued, rc.refused), (0, 1));
    let mut rc = ReasonCalls::new(schemas()).with_recovery(true);
    rc.push(&format!("{}\n", forms[1].1));
    rc.answer_started();
    assert_eq!((rc.rescued, rc.refused), (1, 0));
}

// covers S12d-R016
#[test]
fn a_recovery_form_cut_before_think_end_stays_text() {
    let bare = recovery_forms()[3].1.clone();
    assert_eq!(
        run_with(&[&bare], false, true),
        vec![Item::Reasoning(bare.clone())]
    );
    // a bare name still arriving when the reasoning ends is text, not a call
    assert_eq!(
        run_with(&["hi\n<function=get_wea"], true, true),
        vec![Item::Reasoning("hi\n<function=get_wea".into())]
    );
}

// covers S12d-R016
// covers S12d-R014
#[test]
fn the_template_form_reads_the_same_with_recovery_on_and_off() {
    let texts = [
        format!("Let me check.\n{CALL}\n</think>Checking."),
        format!("Let me check.\n{CALL}\n"),
        format!("{CALL} and more</think>ok"),
        format!("```\n{CALL}\n```\n</think>ok"),
        format!("use `{CALL}` here</think>ok"),
        format!("{CALL}\n{CALL}\n</think>ok"),
        format!("{CALL} and I will guess.\n</think>It is sunny."),
    ];
    for text in &texts {
        assert_eq!(
            run_with(&[text], true, true),
            run_with(&[text], true, false),
            "{text:?}"
        );
    }
}

// covers S12d-R016
// covers S12d-R003
#[test]
fn the_recovery_forms_do_not_depend_on_chunking() {
    let forms = recovery_forms();
    let (bare, json_call, opener, batch) = (
        forms[3].1.clone(),
        forms[1].1.clone(),
        forms[2].1.clone(),
        forms[4].1.clone(),
    );
    let texts = [
        format!("Let me check.\n{bare}\n</think>ok"),
        format!("x <tool_\n{json_call}</think>ok"),
        format!("{bare}\n</tool_call>\n{CALL}\n</think>ok"),
        format!("{batch}\n</think>ok"),
        format!("{opener} and more</think>ok"),
        format!("```\n{bare}\n```\n</think>ok"),
        format!("{bare} partial <function=get_wea"),
        format!("{json_call}\n<function=gh"),
    ];
    for text in &texts {
        for natural in [true, false] {
            let whole = run_with(&[text], natural, true);
            let chars: Vec<String> = text.chars().map(String::from).collect();
            let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
            assert_eq!(
                run_with(&refs, natural, true),
                whole,
                "char by char: {text}"
            );
            for step in [3usize, 7] {
                let parts: Vec<String> = text
                    .as_bytes()
                    .chunks(step)
                    .map(|c| String::from_utf8_lossy(c).into_owned())
                    .collect();
                let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
                assert_eq!(run_with(&refs, natural, true), whole, "step {step}: {text}");
            }
        }
    }
}
