//! S12c-R014: Codex compaction prompts are rendered with the conversation's kept tools.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::{Engine, MockEngine};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

/// A prompt whose tool definitions are visible at its start.
const TEMPLATE: &str = "{%- if tools %}TOOLS:{{ tools | tojson }}{{ '\\n' }}{%- endif %}{%- for m in messages %}[{{ m.role }}]{{ m.content }}{%- endfor %}{%- if add_generation_prompt %}[GEN]{%- endif %}";
const GEN: &str = "[GEN]";

/// The mock engine's answer where only the prompt matters.
const ANSWER: &str = "ok";

/// Codex's compaction instruction.
const COMPACT: &str =
    "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary.";

/// Two root conversations `(session_id, thread_id)`.
const A: (&str, &str) = ("019a-a", "019a-a");
const B: (&str, &str) = ("019a-b", "019a-b");

fn app(e: Arc<MockEngine>) -> Router {
    router(e, ServerConfig::default())
}

async fn send(a: &Router, req: Request<Body>) -> (StatusCode, String) {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    (
        st,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
    )
}

async fn post(a: &Router, body: &Value) -> (StatusCode, String) {
    send(
        a,
        Request::post("/v1/responses")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

/// The prompt text the mock engine received last.
fn last_prompt(e: &MockEngine) -> String {
    let ids = e.seen.lock().unwrap().last().unwrap().ids.clone();
    e.tokenizer().decode(&ids).unwrap()
}

/// The prompt token count the mock engine received last.
fn last_tokens(e: &MockEngine) -> usize {
    e.seen.lock().unwrap().last().unwrap().ids.len()
}

fn tools(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

/// Codex 0.160's `client_metadata`: the turn metadata as a JSON string beside the flat keys.
fn meta(kind: &str, conversation: (&str, &str)) -> Value {
    let (session, thread) = conversation;
    let turn = json!({"session_id": session, "thread_id": thread, "request_kind": kind});
    json!({"session_id": session, "thread_id": thread, "x-codex-turn-metadata": turn.to_string()})
}

fn codex(kind: &str, conversation: (&str, &str), tools: &Value, input: Value) -> Value {
    json!({
        "model": "m",
        "instructions": "Be brief",
        "tools": tools,
        "tool_choice": "auto",
        "client_metadata": meta(kind, conversation),
        "input": input,
    })
}

/// A Codex turn carrying `tools` and one user message.
fn turn(conversation: (&str, &str), tools: &Value) -> Value {
    codex(
        "turn",
        conversation,
        tools,
        json!([{"type": "message", "role": "user", "content": "what is in a.txt?"}]),
    )
}

/// A Codex compaction: the conversation again with `tools: []`, as `codex-rs/core/src/compact.rs` sends it.
fn compaction(conversation: (&str, &str), last: &str) -> Value {
    codex(
        "compaction",
        conversation,
        &json!([]),
        json!([
            {"type": "message", "role": "user", "content": "what is in a.txt?"},
            {"type": "message", "role": "user", "content": last}
        ]),
    )
}

const TOOLS: &str = r#"[{"type": "function", "name": "get_weather", "description": "Weather.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]"#;

const OTHER_TOOLS: &str = r#"[{"type": "function", "name": "read_file", "description": "Reads a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]"#;

/// The tool set of the wire scenario: a function, a namespace and a custom tool.
fn codex_tools() -> Value {
    json!([
        {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
        {"type": "namespace", "name": "multi_agent_v1", "description": "Agents.", "tools": [
            {"type": "function", "name": "spawn_agent", "parameters": {"type": "object", "properties": {"message": {"type": "string"}}}}]},
        {"type": "custom", "name": "apply_patch", "description": "Edit files."}
    ])
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_compaction_prompt_starts_as_its_conversations_last_prompt() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, body) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let before = last_prompt(&e);
    assert!(before.contains("get_weather"), "{before}");
    let (st, body) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let shown = last_prompt(&e);
    let head = before
        .strip_suffix(GEN)
        .expect("the turn prompt ends with the generation marker");
    assert!(
        shown.starts_with(head),
        "{shown:?} does not start with {head:?}"
    );
    assert!(shown.contains("get_weather"), "{shown}");
    // the parser and the response use the request's own tools: none
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["tools"], json!([]));
    assert!(
        v["output"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| i["type"] != "function_call")
    );
    // a compaction leaves the entry as it was
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn the_kept_tools_shape_only_the_prompt() {
    let call = "<tool_call>\n<function=multi_agent_v1.spawn_agent>\n<parameter=message>\nhi\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n</parameter>\n</function>\n</tool_call>";
    let e = Arc::new(MockEngine::new(&[call]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, body) = post(&a, &turn(A, &codex_tools())).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let (st, body) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let prompt = last_prompt(&e);
    assert!(prompt.contains("multi_agent_v1.spawn_agent"), "{prompt}");
    assert!(prompt.contains("apply_patch"), "{prompt}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["tools"], json!([]));
    let calls: Vec<(&str, Option<&str>)> = v["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["type"] == "function_call")
        .map(|i| (i["name"].as_str().unwrap(), i["namespace"].as_str()))
        .collect();
    // the request's own tools are none: no namespace, apply_patch is no custom tool
    assert_eq!(
        calls,
        [("multi_agent_v1.spawn_agent", None), ("apply_patch", None)]
    );
    assert!(
        v["output"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| i["type"] != "custom_tool_call")
    );
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn another_conversation_never_gets_these_tools() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = post(&a, &turn(B, &tools(OTHER_TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    // one entry, B's: A reads its prompt again
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    let prompt = last_prompt(&e);
    assert!(!prompt.contains("get_weather") && !prompt.contains("read_file"));
    let (st, _) = post(&a, &compaction(B, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("read_file"));
    // a sub-agent (the root's session, its own thread) and a fork (same prompt cache key): other conversations
    for other in [("019a-b", "019a-sub"), ("019a-fork", "019a-fork")] {
        let (st, _) = post(&a, &compaction(other, COMPACT)).await;
        assert_eq!(st, StatusCode::OK);
        assert!(!last_prompt(&e).contains("read_file"));
    }
    let (st, _) = post(&a, &compaction(B, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("read_file")); // they changed nothing
    // A's turn came last: B reads again
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = post(&a, &compaction(B, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("read_file"));
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn requests_that_are_not_a_codex_compaction_are_rendered_as_sent() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    for req in [
        json!({"model": "m", "input": "another chat"}),
        json!({"model": "m", "input": COMPACT, "prompt_cache_key": "same"}),
    ] {
        let (st, _) = post(&a, &req).await;
        assert_eq!(st, StatusCode::OK);
        assert!(!last_prompt(&e).contains("get_weather"));
    }
    let mut without_meta = compaction(A, COMPACT);
    without_meta["client_metadata"] = json!({});
    let (st, _) = post(&a, &without_meta).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("get_weather"));
    // the entry survived all of them
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("get_weather"));
    // a turn of A without tools is what its compaction follows
    let (st, _) = post(&a, &turn(A, &json!([]))).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn the_compact_prompt_in_a_message_is_not_a_compaction() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    // the compact instruction's words, without Codex saying so
    let quoted = json!({"model": "m", "input": [
        {"type": "message", "role": "user", "content": "what is in a.txt?"},
        {"type": "message", "role": "user", "content": COMPACT}], "tools": []});
    let (st, _) = post(&a, &quoted).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("get_weather"));
    // Codex says it is a turn: as sent
    let mut explained = turn(A, &json!([]));
    explained["input"] = json!([
        {"type": "message", "role": "user", "content": format!("Explain this: {COMPACT}")}]);
    let (st, _) = post(&a, &explained).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_thread_title_turn_does_not_replace_the_kept_tools() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let mut title_turn = turn(("019a-title", "019a-title"), &json!([]));
    let mut turn_meta: Value = serde_json::from_str(
        title_turn["client_metadata"]["x-codex-turn-metadata"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    turn_meta["thread_source"] = json!("thread_title");
    title_turn["client_metadata"]["x-codex-turn-metadata"] = json!(turn_meta.to_string());
    // the thread-title option is off by default here: the request runs, but keeps nothing
    let (st, _) = post(&a, &title_turn).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_custom_compact_prompt_is_a_compaction_when_codex_says_so() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = post(&a, &compaction(A, "Summarize it my way.")).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_compaction_that_sends_its_own_tools_keeps_them() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let own = json!([{"type": "function", "name": "read_file", "parameters": {"type": "object"}}]);
    let mut req = compaction(A, COMPACT);
    req["tools"] = own.clone();
    let (st, body) = post(&a, &req).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let prompt = last_prompt(&e);
    assert!(
        prompt.contains("read_file") && !prompt.contains("get_weather"),
        "{prompt}"
    );
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["tools"], own);
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn without_its_conversation_nothing_is_kept_or_used() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    for m in [
        json!({}),
        json!({"session_id": "019a-a", "thread_id": "019a-a"}), // only the flat keys
        json!({"x-codex-turn-metadata": json!({"request_kind": "turn"}).to_string()}),
        json!({"x-codex-turn-metadata": json!({"request_kind": "turn", "session_id": "019a-a"}).to_string()}),
        json!({"x-codex-turn-metadata": json!({"request_kind": "turn", "thread_id": "019a-a"}).to_string()}),
    ] {
        let mut req = turn(A, &tools(TOOLS));
        req["client_metadata"] = m.clone();
        let (st, body) = post(&a, &req).await;
        assert_eq!(st, StatusCode::OK, "{m}: {body}");
    }
    // none of them kept anything
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("get_weather"));
    // a proper turn keeps, and a compaction without both ids can neither use nor replace it
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let mut half = compaction(A, COMPACT);
    half["client_metadata"] =
        json!({"x-codex-turn-metadata": json!({"request_kind": "compaction"}).to_string()});
    let (st, _) = post(&a, &half).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("get_weather"));
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn malformed_metadata_is_no_error_and_no_reuse() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let valid_ids =
        json!({"request_kind": "compaction", "session_id": "019a-a", "thread_id": "019a-a"});
    for m in [
        json!("x"),
        json!(["x"]),
        json!({"x-codex-turn-metadata": null}),
        json!({"x-codex-turn-metadata": "{not json"}),
        json!({"x-codex-turn-metadata": "[]"}),
        json!({"x-codex-turn-metadata": "\"compaction\""}),
        json!({"x-codex-turn-metadata": valid_ids.clone()}), // an object: not what Codex sends
        json!({"x-codex-turn-metadata": json!({"request_kind": "compaction", "session_id": 1, "thread_id": 1}).to_string()}),
        json!({"x-codex-turn-metadata": json!({"request_kind": "compaction", "session_id": "", "thread_id": ""}).to_string()}),
    ] {
        let mut req = compaction(A, COMPACT);
        req["client_metadata"] = m.clone();
        let (st, body) = post(&a, &req).await;
        assert_eq!(st, StatusCode::OK, "{m}: {body}");
        assert!(!last_prompt(&e).contains("get_weather"), "{m}");
    }
    // A's entry was not touched
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    assert!(last_prompt(&e).contains("get_weather"));
    // a request_kind that is not "compaction" is not a compaction: as sent
    let mut odd = compaction(A, COMPACT);
    odd["client_metadata"] = json!({"x-codex-turn-metadata": json!({"request_kind": ["compaction"], "session_id": "019a-a", "thread_id": "019a-a"}).to_string()});
    let (st, _) = post(&a, &odd).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!last_prompt(&e).contains("get_weather"));
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_compaction_too_long_with_the_kept_tools_is_rendered_as_sent() {
    // measure the as-sent and the kept prompt, with a context that fits only the first
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    let mut plain = compaction(A, COMPACT);
    plain["client_metadata"] = json!({});
    let (st, _) = post(&a, &plain).await;
    assert_eq!(st, StatusCode::OK);
    let plain_prompt = last_prompt(&e);
    let plain_tokens = last_tokens(&e);
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    let kept_tokens = last_tokens(&e);
    assert!(kept_tokens > plain_tokens);
    assert!(last_prompt(&e).contains("get_weather"));
    let ctx = kept_tokens - 1;
    let e2 = Arc::new(
        MockEngine::new(&[ANSWER])
            .with_template(TEMPLATE)
            .with_context(ctx),
    );
    let a2 = app(e2.clone());
    let (st, body) = post(&a2, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let (st, body) = post(&a2, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK, "{body}"); // as without the kept tools, not a context error
    assert_eq!(last_prompt(&e2), plain_prompt);
}

// covers S12c-R014
#[tokio::test(flavor = "multi_thread")]
async fn a_request_that_fails_leaves_the_kept_tools_as_they_were() {
    let e = Arc::new(MockEngine::new(&[ANSWER]).with_template(TEMPLATE));
    let a = app(e.clone());
    let (st, _) = post(&a, &turn(A, &tools(TOOLS))).await;
    assert_eq!(st, StatusCode::OK);
    // B's turn is too long: its prompt never reaches the engine
    let mut b_turn = turn(B, &tools(OTHER_TOOLS));
    b_turn["input"] = json!("x".repeat(20000));
    let (st, body) = post(&a, &b_turn).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    let (st, _) = post(&a, &compaction(A, COMPACT)).await;
    assert_eq!(st, StatusCode::OK);
    let prompt = last_prompt(&e);
    assert!(
        prompt.contains("get_weather") && !prompt.contains("read_file"),
        "{prompt}"
    );
}
