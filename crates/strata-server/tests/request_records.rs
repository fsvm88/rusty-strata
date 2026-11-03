//! S23-R019..R025: the per-request records file, end to end through the router and the CPU synthetic engine.
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_gguf::Value as GValue;
use strata_server::cpu::CpuEngine;
use strata_server::engine::MockEngine;
use strata_server::metrics::{Metrics, Outcome};
use strata_server::request_log::{RequestLog, RequestLogConfig};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn call(a: &Router, req: Request<Body>) -> StatusCode {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    let _ = res.into_body().collect().await.unwrap();
    st
}

async fn chat(a: &Router, text: &str) -> StatusCode {
    let body = json!({"messages": [{"role": "user", "content": text}], "max_tokens": 8});
    call(
        a,
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

/// The records file's lines once `want` of them are there (the writer runs on its own thread).
fn wait_lines(path: &Path, want: usize) -> Vec<String> {
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        let lines: Vec<String> = std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect();
        if lines.len() >= want || Instant::now() > until {
            return lines;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn cfg_in(dir: &Path) -> (PathBuf, RequestLogConfig) {
    let path = dir.join("logs/metrics.jsonl");
    (
        path.clone(),
        RequestLogConfig {
            path,
            max_bytes: 100 * 1024 * 1024,
            keep: 5,
        },
    )
}

fn q3_fixture(tag: &str) -> PathBuf {
    let tokens: Vec<GValue> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| GValue::Str((*t).into()))
        .collect();
    let bytes = common::tiny_qwen3moe_opts(
        11,
        &common::Qwen3Opts {
            meta: vec![
                ("tokenizer.ggml.model".into(), GValue::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), GValue::Str("qwen35".into())),
                ("tokenizer.ggml.tokens".into(), GValue::Array(tokens)),
                (
                    "tokenizer.ggml.merges".into(),
                    GValue::Array(vec![GValue::Str("a b".into())]),
                ),
                (
                    "tokenizer.chat_template".into(),
                    GValue::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
                ),
            ],
            ..common::Qwen3Opts::default()
        },
    );
    let path =
        std::env::temp_dir().join(format!("strata-reqrec-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

// covers S23-R019
#[test]
fn records_are_off_by_default_and_the_section_maps_to_the_settings() {
    assert!(ServerConfig::default().request_log.is_none());
    let c = strata_config::Config::from_toml("").unwrap();
    assert!(RequestLogConfig::from_config(&c).is_none());
    let c = strata_config::Config::from_toml("[metrics]\nfile = \"\"\n").unwrap();
    assert!(
        RequestLogConfig::from_config(&c).is_none(),
        "an empty file is off"
    );
    let c = strata_config::Config::from_toml(
        "[metrics]\nfile = \"/x/metrics.jsonl\"\nmax_size_mib = 2\nkeep = 3\n",
    )
    .unwrap();
    let cfg = RequestLogConfig::from_config(&c).unwrap();
    assert_eq!(cfg.path, PathBuf::from("/x/metrics.jsonl"));
    assert_eq!(cfg.max_bytes, 2 * 1024 * 1024);
    assert_eq!(cfg.keep, 3);
    let c = strata_config::Config::from_toml("[metrics]\nfile = \"/x/m.jsonl\"\n").unwrap();
    let cfg = RequestLogConfig::from_config(&c).unwrap();
    assert_eq!(cfg.max_bytes, 100 * 1024 * 1024, "the default is 100 MiB");
    assert_eq!(cfg.keep, 5, "the default is 5 copies");
}

// covers S23-R020, S23-R024
#[tokio::test(flavor = "multi_thread")]
async fn a_finished_request_writes_one_json_line_with_its_fields() {
    let d = tempfile::tempdir().unwrap();
    let (path, cfg) = cfg_in(d.path());
    let model = q3_fixture("e2e");
    let e = Arc::new(CpuEngine::open_lazy(&model, "m", 1024).unwrap());
    let a = router(
        e,
        ServerConfig {
            request_log: Some(cfg),
            ..ServerConfig::default()
        },
    );
    assert_eq!(chat(&a, "ab").await, StatusCode::OK);
    assert_eq!(chat(&a, "abab").await, StatusCode::OK);
    let lines = wait_lines(&path, 2);
    std::fs::remove_file(&model).unwrap();
    assert_eq!(lines.len(), 2, "{lines:?}");
    let recs: Vec<Value> = lines
        .iter()
        .map(|l| serde_json::from_str(l).expect("every line is JSON"))
        .collect();
    for (k, r) in recs.iter().enumerate() {
        assert_eq!(r["request_id"], k as u64 + 1);
        assert_eq!(r["api"], "openai");
        assert_eq!(r["path"], "/v1/chat/completions");
        assert_eq!(r["model"], "m");
        assert_eq!(
            r["device"], "cpu",
            "the device is known without a /metrics scrape"
        );
        assert_eq!(r["outcome"], "ok");
        assert!(r["ts"].as_u64().unwrap() > 1_700_000_000_000, "{r}");
        assert!(r["prompt_tokens"].as_u64().unwrap() > 0);
        assert!(r["completion_tokens"].as_u64().unwrap() > 0);
        let ttft = r["ttft_seconds"].as_f64().unwrap();
        let prefill = r["prefill_seconds"].as_f64().unwrap();
        let total = r["total_seconds"].as_f64().unwrap();
        assert!(prefill > 0.0 && ttft >= prefill && total >= ttft, "{r}");
        assert!(r["decode_seconds"].as_f64().is_some());
        // the CPU engine times its forward pass and the sampler, not the phases inside it
        assert!(r["step_seconds"]["forward"].as_f64().unwrap() > 0.0, "{r}");
        assert!(r["step_seconds"]["sample"].as_f64().unwrap() > 0.0, "{r}");
        assert!(r["step_seconds"].get("layers_device").is_none(), "{r}");
        assert!(
            r.get("layers_on_device").is_none(),
            "the CPU engine has no split: {r}"
        );
    }
    assert!(recs[1]["prompt_tokens"].as_u64() > recs[0]["prompt_tokens"].as_u64());
}

// covers S23-R025
#[tokio::test(flavor = "multi_thread")]
async fn prompts_answers_and_reasoning_never_reach_the_file() {
    let d = tempfile::tempdir().unwrap();
    let (path, cfg) = cfg_in(d.path());
    let a = router(
        Arc::new(MockEngine::new(&["zebra-answer-text"])),
        ServerConfig {
            request_log: Some(cfg),
            ..ServerConfig::default()
        },
    );
    let body = json!({"messages": [{"role": "user", "content": "my-private-question-text"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]});
    let st = call(
        &a,
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let lines = wait_lines(&path, 1);
    assert_eq!(lines.len(), 1);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(!text.contains("my-private-question-text"), "{text}");
    assert!(!text.contains("zebra-answer-text"), "{text}");
    assert!(
        !text.contains("lookup"),
        "tool names are not recorded: {text}"
    );
    // no device for a mock engine: the field is left out, not guessed
    let r: Value = serde_json::from_str(&lines[0]).unwrap();
    assert!(r.get("device").is_none(), "{r}");
    assert_eq!(r["outcome"], "ok");
}

// covers S23-R024
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_request_is_recorded_as_an_error() {
    let d = tempfile::tempdir().unwrap();
    let (path, cfg) = cfg_in(d.path());
    let engine = Arc::new(MockEngine::new(&["unused"]));
    engine.panic_on_next();
    let a = router(
        engine,
        ServerConfig {
            request_log: Some(cfg),
            ..ServerConfig::default()
        },
    );
    let st = chat(&a, "hi").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{st}");
    let lines = wait_lines(&path, 1);
    assert_eq!(lines.len(), 1);
    let r: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(r["outcome"], "error");
    assert_eq!(r["finish_reason"], "error");
    assert!(r.get("prefill_seconds").is_none(), "no token came: {r}");
    assert!(r.get("ttft_seconds").is_none(), "{r}");
    assert!(r.get("decode_tok_s").is_none(), "{r}");
    assert!(r["total_seconds"].as_f64().unwrap() >= 0.0);
}

// covers S23-R020, S23-R024
#[test]
fn the_outcome_names_and_the_absent_first_token_timings() {
    let d = tempfile::tempdir().unwrap();
    let (path, cfg) = cfg_in(d.path());
    let m = Metrics::new("mdl", 1024);
    m.enable_request_log(RequestLog::start(&cfg).unwrap());
    let id = m.begin("/v1/messages", 5);
    m.end(id, "stop", 0, Outcome::Disconnected);
    let lines = wait_lines(&path, 1);
    assert_eq!(lines.len(), 1);
    let r: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(r["request_id"], id);
    assert_eq!(r["api"], "anthropic");
    assert_eq!(r["outcome"], "cancelled");
    assert_eq!(r["prompt_tokens"], 5);
    assert_eq!(r["completion_tokens"], 0);
    assert!(
        r.get("prefill_seconds").is_none() && r.get("decode_seconds").is_none(),
        "{r}"
    );
    assert!(r.get("device").is_none(), "no load yet: {r}");
}

// covers S23-R023
#[tokio::test(flavor = "multi_thread")]
async fn a_bad_path_warns_and_the_server_still_answers() {
    let d = tempfile::tempdir().unwrap();
    let blocker = d.path().join("blocker");
    std::fs::write(&blocker, "x").unwrap();
    let a = router(
        Arc::new(MockEngine::new(&["fine"])),
        ServerConfig {
            request_log: Some(RequestLogConfig {
                path: blocker.join("sub/metrics.jsonl"),
                max_bytes: 1024,
                keep: 5,
            }),
            ..ServerConfig::default()
        },
    );
    assert_eq!(chat(&a, "hi").await, StatusCode::OK);
    assert!(!blocker.join("sub").exists());
}
