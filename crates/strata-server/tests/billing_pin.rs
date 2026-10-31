//! S12b-R006 at the server boundary: the Claude Code billing stamp keeps the whole system prompt reusable across
//! turns. Two turns whose `cch` (and version tail) differ still share the whole prompt, so the conversation cache
//! serves it (`cache_read_input_tokens` = the first turn's prompt length); without the stamp's effect the shared
//! prefix ends where the values diverge.
#![allow(missing_docs)]

// the tiny qwen3moe fixture from the engine tests (included from its file, not copied)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_gguf::Value as GgufValue;
use strata_server::cpu::CpuEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

/// The ChatML-ish markers of the fixture template.
const MARKER_START: &str = "<|im_start|>";
const MARKER_END: &str = "<|im_end|>";

fn template() -> String {
    let t = "{%- for m in messages %}@START@{{ m.role }}\n{{ m.content }}@END@\n{%- endfor %}{%- if add_generation_prompt %}@START@assistant\n{%- endif %}";
    t.replace("@START@", MARKER_START)
        .replace("@END@", MARKER_END)
}

/// Writes the tiny qwen3moe fixture with a byte vocabulary covering the billing header's characters.
fn fixture(tag: &str) -> PathBuf {
    use strata_tok::byte_to_char;
    // letters, digits and ` :;.=_-?` (the header) plus newline and space
    let bytes = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789:;.=_-?\n";
    let mut tokens: Vec<GgufValue> = bytes
        .iter()
        .map(|&b| GgufValue::Str(byte_to_char(b).to_string()))
        .collect();
    let mut types = vec![GgufValue::I32(1); tokens.len()];
    for special in [MARKER_START, MARKER_END] {
        tokens.push(GgufValue::Str(special.into()));
        types.push(GgufValue::I32(3)); // CONTROL
    }
    let bytes = common::tiny_qwen3moe_opts(
        11,
        &common::Qwen3Opts {
            meta: vec![
                ("tokenizer.ggml.model".into(), GgufValue::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), GgufValue::Str("qwen35".into())),
                ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
                ("tokenizer.ggml.merges".into(), GgufValue::Array(Vec::new())),
                ("tokenizer.ggml.token_type".into(), GgufValue::Array(types)),
                ("tokenizer.chat_template".into(), GgufValue::Str(template())),
            ],
            ..common::Qwen3Opts::default()
        },
    );
    let path =
        std::env::temp_dir().join(format!("strata-billing-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

async fn messages(app: &Router, body: &Value) -> (StatusCode, Value) {
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn turn(system: &str, user: &str) -> Value {
    json!({
        "model": "m",
        "max_tokens": 1,
        "temperature": 0,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    })
}

fn header(v: &str, c: &str) -> String {
    format!("x-anthropic-billing-header: cc_version=2.1.170.{v}; cc_entrypoint=sdk-cli; cch={c};\n")
}

// covers S12b-R006
#[tokio::test(flavor = "multi_thread")]
async fn two_turns_with_different_cch_values_share_the_whole_system_prompt() {
    let path = fixture("pinned");
    let engine = CpuEngine::open_lazy(&path, "m", 4096).unwrap();
    let app = router(Arc::new(engine), ServerConfig::default());
    let (sys1, sys2) = (
        format!("{}You are Claude Code.", header("bf4", "b145e")),
        format!("{}You are Claude Code.", header("473", "db3bf")),
    );
    let (st, first) = messages(&app, &turn(&sys1, "fix the bug")).await;
    assert_eq!(st, StatusCode::OK, "{first}");
    let (st, second) = messages(&app, &turn(&sys2, "fix the bug")).await;
    assert_eq!(st, StatusCode::OK, "{second}");
    let prompt = first["usage"]["input_tokens"].as_u64().unwrap();
    let reused = second["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    assert!(prompt > 0, "{first}");
    assert_eq!(
        reused, prompt,
        "the pinned stamps make the two turns the same prompt, so the cache serves all of it: {second}"
    );
    std::fs::remove_file(&path).unwrap();
}

// covers S12b-R006
#[tokio::test(flavor = "multi_thread")]
async fn without_a_header_at_the_very_start_the_diverging_values_cost_the_prefix() {
    let path = fixture("plain");
    let engine = CpuEngine::open_lazy(&path, "m", 4096).unwrap();
    let app = router(Arc::new(engine), ServerConfig::default());
    // the header is not at the start of the system text: nothing is pinned, so the shared prefix ends before `cch`
    let (sys1, sys2) = (
        format!("Hello. {}", header("bf4", "b145e")),
        format!("Hello. {}", header("473", "db3bf")),
    );
    let (st, first) = messages(&app, &turn(&sys1, "fix the bug")).await;
    assert_eq!(st, StatusCode::OK, "{first}");
    let (st, second) = messages(&app, &turn(&sys2, "fix the bug")).await;
    assert_eq!(st, StatusCode::OK, "{second}");
    let prompt = first["usage"]["input_tokens"].as_u64().unwrap();
    let reused = second["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    // the divergence is near the start (the version tail), and the cache holds no checkpoint before it, so nothing of
    // the second prompt is served; the pinned case above is what makes the whole prompt reusable
    assert!(
        reused < prompt,
        "the diverging values cut the reusable prefix short: {second}"
    );
    std::fs::remove_file(&path).unwrap();
}
