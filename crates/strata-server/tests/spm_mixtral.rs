//! S02-R044 at the server boundary: a Mixtral file (`general.architecture = llama` with experts) whose tokenizer is the
//! SentencePiece one (`tokenizer.ggml.model = llama`) serves a chat request, and the prompt has exactly one BOS id.
//! The vocabulary is kept under the tiny model's 96 embedding rows (every prompt id must be a row of the model).
#![allow(missing_docs)]

// the tiny random Mixtral fixture from the engine tests (included from its file, not copied)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::{Value as Json, json};
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

/// The SPM vocabulary: `<unk>`, `<s>` (BOS, id 1), `</s>` (EOS, id 2), then the pieces that the prompt `ab` merges into:
/// `▁a` (score -2) and `b`. Without a prefix space or BOS, `ab` would be `a`, `b`; the test counts the difference.
fn vocab() -> Vec<(&'static str, i32, f32)> {
    vec![
        ("<unk>", 2, 0.0),
        ("<s>", 3, 0.0),
        ("</s>", 3, 0.0),
        ("\u{2581}", 1, -1.0),
        ("a", 1, -10.0),
        ("b", 1, -10.0),
        ("\u{2581}a", 1, -2.0),
    ]
}

/// Writes the tiny Mixtral with the SPM tokenizer and the given chat template (`None` leaves the key out).
fn fixture(tag: &str, template: Option<&str>) -> PathBuf {
    let v = vocab();
    let mut meta = vec![
        ("tokenizer.ggml.model".into(), Value::Str("llama".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(v.iter().map(|(t, _, _)| Value::Str((*t).into())).collect()),
        ),
        (
            "tokenizer.ggml.scores".into(),
            Value::Array(v.iter().map(|(_, _, s)| Value::F32(*s)).collect()),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            Value::Array(v.iter().map(|(_, t, _)| Value::I32(*t)).collect()),
        ),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
    ];
    if let Some(t) = template {
        meta.push(("tokenizer.chat_template".into(), Value::Str(t.into())));
    }
    let bytes = common::tiny_mixtral_opts(
        11,
        &common::MixtralOpts {
            meta,
            ..common::MixtralOpts::default()
        },
    );
    let path =
        std::env::temp_dir().join(format!("strata-spm-mx-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

async fn chat(app: &axum::Router, content: &str) -> Json {
    let body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "temperature": 0,
    });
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
    let v: Json = serde_json::from_slice(&bytes).unwrap_or(Json::Null);
    assert_eq!(status, 200, "{v}");
    v
}

// covers S02-R044
// covers S02-R033
#[tokio::test(flavor = "multi_thread")]
async fn the_template_bos_text_becomes_exactly_one_bos_id() {
    // the template starts with `{{ bos_token }}` (= `<s>`): the server removes that text and prepends the BOS id once
    let path = fixture("bos", Some("{{ bos_token }}{{ messages[0].content }}"));
    let engine = CpuEngine::open_lazy(&path, "m", 1024).expect("SPM Mixtral loads");
    let app = router(Arc::new(engine), ServerConfig::default());
    let v = chat(&app, "ab").await;
    std::fs::remove_file(&path).unwrap();
    // BOS, `▁a`, `b`: three ids. Two BOS ids would be four; no BOS would be two.
    assert_eq!(v["usage"]["prompt_tokens"], 3, "{v}");
}

// covers S02-R044
#[tokio::test(flavor = "multi_thread")]
async fn a_template_without_the_bos_variable_still_gets_one_bos() {
    let path = fixture("nobos", Some("{{ messages[0].content }}"));
    let engine = CpuEngine::open_lazy(&path, "m", 1024).expect("SPM Mixtral loads");
    let app = router(Arc::new(engine), ServerConfig::default());
    let v = chat(&app, "ab").await;
    std::fs::remove_file(&path).unwrap();
    assert_eq!(v["usage"]["prompt_tokens"], 3, "{v}");
}

// covers S02-R044
#[test]
fn a_file_without_a_chat_template_is_refused_at_load() {
    // S03-R009 names a configured fallback template, but none exists in the configuration: nothing is invented
    let path = fixture("notpl", None);
    let r = CpuEngine::open_lazy(&path, "m", 1024);
    std::fs::remove_file(&path).unwrap();
    let Err(e) = r else {
        panic!("a GGUF without a chat template must not load");
    };
    assert!(e.to_string().contains("chat template"), "{e}");
}
