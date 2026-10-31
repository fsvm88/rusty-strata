//! S10-R011: the request hints `strata_checkpoint` and `strata_prefix` (upstream's `ckpt=0` and `pin=N`, the
//! `SharedPrefix` and `CheckpointKey` groups of `serve/test_server.py`). The hints are read from the request body on
//! all three dialects and turn into the engine's `pin` and `checkpoint` fields.
#![allow(missing_docs)]

// the tiny qwen4exp fixture from the engine tests (included from its file, not copied)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value as Json, json};
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::prompt_cache::Schedule;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

/// The ChatML-ish markers of the fixture template (the model's vocabulary is 96 rows, so the special tokens must sit
/// below that in the tokenizer's array).
const MARKER_START: &str = "<|im_start|>";
const MARKER_END: &str = "<|im_end|>";

/// The template the fixture carries.
fn template() -> String {
    format!(
        "{{%- for m in messages %}}{MARKER_START}{{{{ m.role }}}}\n{{{{ m.content }}}}{MARKER_END}\n{{%- endfor %}}{{%- if add_generation_prompt %}}{MARKER_START}assistant\n{{%- endif %}}"
    )
}

/// Writes the tiny qwen4exp fixture: a byte vocabulary with the letters and punctuation the prompts below use, the two
/// ChatML specials and the template.
fn fixture(tag: &str) -> PathBuf {
    use strata_tok::byte_to_char;
    let bytes = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ?-\n0123456789";
    let mut tokens: Vec<Value> = bytes
        .iter()
        .map(|&b| Value::Str(byte_to_char(b).to_string()))
        .collect();
    let mut types = vec![Value::I32(1); tokens.len()];
    for special in [MARKER_START, MARKER_END] {
        tokens.push(Value::Str(special.into()));
        types.push(Value::I32(3)); // CONTROL
    }
    // a plain attention-only model: the document prompts below are longer than the tiny qwen4exp fixture's dense
    // attention window (64 cells)
    let bytes = common::tiny_qwen3moe_opts(
        11,
        &common::Qwen3Opts {
            meta: vec![
                ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
                ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
                ("tokenizer.ggml.merges".into(), Value::Array(Vec::new())),
                ("tokenizer.ggml.token_type".into(), Value::Array(types)),
                ("tokenizer.chat_template".into(), Value::Str(template())),
            ],
            ..common::Qwen3Opts::default()
        },
    );
    let path = std::env::temp_dir().join(format!("strata-hints-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

async fn post(app: &axum::Router, path: &str, body: &Json) -> (StatusCode, Json) {
    let res = app
        .clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or(Json::Null))
}

fn chat_body(content: &str) -> Json {
    json!({
        "model": "m",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "temperature": 0,
    })
}

fn cached(v: &Json) -> u64 {
    v["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("no cached token count: {v}"))
}

// covers S10-R011
#[tokio::test(flavor = "multi_thread")]
async fn only_the_json_boolean_false_opts_a_request_out_of_checkpoints() {
    let path = fixture("ckpt");
    let engine = CpuEngine::open_lazy(&path, "m", 4096).unwrap();
    let app = router(Arc::new(engine), ServerConfig::default());
    // a `strata_checkpoint: false` request leaves no checkpoint behind; `true`, `0` and the field absent behave as ever
    for (i, (field, saved)) in [
        (json!(false), false),
        (json!(true), true),
        (json!(0), true),
        (Json::Null, true),
    ]
    .into_iter()
    .enumerate()
    {
        let prompt = format!("probe number {i}");
        let mut first = chat_body(&prompt);
        if !field.is_null() {
            first["strata_checkpoint"] = field.clone();
        }
        let (st, v) = post(&app, "/v1/chat/completions", &first).await;
        assert_eq!(st, 200, "{field}: {v}");
        let (st, v) = post(&app, "/v1/chat/completions", &chat_body(&prompt)).await;
        assert_eq!(st, 200, "{field}: {v}");
        let got = cached(&v);
        if saved {
            assert!(
                got > 0,
                "{field}: the first request saved a checkpoint: {v}"
            );
        } else {
            assert_eq!(got, 0, "{field}: nothing may have been saved: {v}");
        }
    }
    std::fs::remove_file(&path).unwrap();
}

// covers S10-R011
#[tokio::test(flavor = "multi_thread")]
async fn the_request_hints_are_read_the_same_way_on_all_three_dialects() {
    let path = fixture("dialects");
    let engine = CpuEngine::open_lazy(&path, "m", 4096).unwrap();
    let app = router(Arc::new(engine), ServerConfig::default());
    // Anthropic: the same opt-out on /v1/messages (the cache count is `cache_read_input_tokens` there)
    let anthropic = |extra: Option<Json>| {
        let mut b = json!({
            "model": "m",
            "max_tokens": 1,
            "temperature": 0,
            "messages": [{"role": "user", "content": "anthropic probe"}],
        });
        if let Some(e) = extra {
            b["strata_checkpoint"] = e;
        }
        b
    };
    let (st, v) = post(&app, "/v1/messages", &anthropic(Some(json!(false)))).await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = post(&app, "/v1/messages", &anthropic(None)).await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["usage"]["cache_read_input_tokens"], 0, "{v}");
    // Responses: both hints are accepted (and the pin resolved) on /v1/responses
    let responses = |extra: Option<(&str, Json)>| {
        let mut b = json!({
            "model": "m",
            "input": "responses probe",
            "max_output_tokens": 1,
            "temperature": 0,
        });
        if let Some((k, v)) = extra {
            b[k] = v;
        }
        b
    };
    let (st, v) = post(
        &app,
        "/v1/responses",
        &responses(Some(("strata_prefix", json!({"tokens": 2})))),
    )
    .await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = post(
        &app,
        "/v1/responses",
        &responses(Some(("strata_checkpoint", json!(false)))),
    )
    .await;
    assert_eq!(st, 200, "{v}");
    std::fs::remove_file(&path).unwrap();
}

// covers S10-R011
#[tokio::test(flavor = "multi_thread")]
async fn a_malformed_prefix_is_a_400_and_an_unusable_one_is_only_logged() {
    let path = fixture("spec");
    let engine = CpuEngine::open_lazy(&path, "m", 4096).unwrap();
    let app = router(Arc::new(engine), ServerConfig::default());
    let bad = [
        json!([]),
        json!("pin"),
        json!({}),
        json!({"messages": 0}),
        json!({"messages": "2"}),
        json!({"messages": true}),
        json!({"tokens": 1.5}),
        json!({"tokens": 0}),
        json!({"tokens": true}),
        json!({"x": 1}),
        json!({"messages": 1, "tokens": 2}),
        json!({"message": 1}),
        json!({"chars": 3}),
        json!({"message": -1, "chars": 3}),
    ];
    for spec in bad {
        let mut b = chat_body("hello");
        b["strata_prefix"] = spec.clone();
        let (st, v) = post(&app, "/v1/chat/completions", &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{spec}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{spec}: {v}");
    }
    // well-formed but unusable prefixes: the request is served, the hint is dropped
    let usable = [
        json!({"tokens": 10_000}),               // at or past the last token
        json!({"messages": 3}),                  // leaves no last message (one message here)
        json!({"message": 5, "chars": 3}),       // no such message
        json!({"message": 0, "chars": 100_000}), // more characters than the text has
    ];
    for spec in usable {
        let mut b = chat_body("hello");
        b["strata_prefix"] = spec.clone();
        let (st, v) = post(&app, "/v1/chat/completions", &b).await;
        assert_eq!(st, 200, "{spec}: {v}");
    }
    std::fs::remove_file(&path).unwrap();
}

// covers S10-R011
#[tokio::test(flavor = "multi_thread")]
async fn a_pinned_document_prefix_survives_the_rotation_and_serves_a_new_question() {
    // The document and its question are one message, so no automatic checkpoint (the turn markers and the prompt's
    // end) sits where the shared prefix ends: only the `strata_prefix` pin can serve the second question.
    let doc = "DOC ".repeat(40);
    let case = |hint: bool| {
        let path = fixture("pin");
        let doc = doc.clone();
        async move {
            let engine = CpuEngine::open_lazy(&path, "m", 4096)
                .unwrap()
                .with_prompt_cache(
                    3,
                    1 << 30,
                    Schedule {
                        every: 0,
                        root: 0,
                        ..Schedule::default()
                    },
                );
            let app = router(Arc::new(engine), ServerConfig::default());
            let mut first = chat_body(&format!("{doc}Which word repeats?"));
            if hint {
                first["strata_prefix"] = json!({"message": 0, "chars": 160});
            }
            let (st, v) = post(&app, "/v1/chat/completions", &first).await;
            assert_eq!(st, 200, "{v}");
            // two unrelated questions rotate the three-snapshot cache
            for other in ["alpha", "beta"] {
                let (st, v) = post(&app, "/v1/chat/completions", &chat_body(other)).await;
                assert_eq!(st, 200, "{v}");
            }
            let mut second = chat_body(&format!("{doc}What is the second word?"));
            if hint {
                second["strata_prefix"] = json!({"message": 0, "chars": 160});
            }
            let (st, v) = post(&app, "/v1/chat/completions", &second).await;
            assert_eq!(st, 200, "{v}");
            std::fs::remove_file(&path).unwrap();
            (cached(&v), v["usage"]["prompt_tokens"].as_u64().unwrap())
        }
    };
    let (pinned, _) = case(true).await;
    let (plain, _) = case(false).await;
    assert!(pinned > 0, "the pin served the second question: {pinned}");
    assert_eq!(
        plain, 0,
        "without the hint no checkpoint sits at the document's end"
    );
}
