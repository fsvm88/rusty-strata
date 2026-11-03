//! S23-R010..R017: the step-stats record, the `strata:` histograms and counters, and their wiring from a request.
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::json;
use strata_gguf::Value as GValue;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, MockEngine, Phase, StepStats};
use strata_server::metrics::Metrics;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn call(a: &Router, req: Request<Body>) -> (StatusCode, String) {
    let res = a.clone().oneshot(req).await.unwrap();
    let st = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (st, String::from_utf8(b.to_vec()).unwrap())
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
    .0
}

async fn prom(a: &Router) -> String {
    call(
        a,
        Request::get("/metrics?format=prometheus")
            .body(Body::empty())
            .unwrap(),
    )
    .await
    .1
}

/// The value of the first sample whose line starts with `series` (name and labels, up to the space).
fn value(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .find_map(|l| l.strip_prefix(series)?.strip_prefix(' ')?.parse().ok())
}

/// The exposition rules the renderer owes: one HELP and one TYPE per family, TYPE directly after HELP, every sample
/// belongs to a declared family (a histogram's `_bucket|_sum|_count` fold to it), values parse, labels are quoted.
fn assert_valid_exposition(text: &str) {
    let mut help: BTreeMap<String, usize> = BTreeMap::new();
    let mut typ: BTreeMap<String, usize> = BTreeMap::new();
    let mut lines = text.lines().peekable();
    while let Some(l) = lines.next() {
        if let Some(rest) = l.strip_prefix("# HELP ") {
            let name = rest.split(' ').next().unwrap().to_owned();
            *help.entry(name.clone()).or_default() += 1;
            let next = lines.peek().copied().unwrap_or_default();
            assert!(
                next.starts_with(&format!("# TYPE {name} ")),
                "TYPE must follow HELP of {name}: {next}"
            );
        } else if let Some(rest) = l.strip_prefix("# TYPE ") {
            *typ.entry(rest.split(' ').next().unwrap().to_owned())
                .or_default() += 1;
        } else if !l.is_empty() {
            let (series, v) = l.rsplit_once(' ').unwrap();
            assert!(v.parse::<f64>().is_ok(), "value of {l}");
            let name = series.split('{').next().unwrap();
            let fam = ["_bucket", "_sum", "_count"]
                .iter()
                .find_map(|s| name.strip_suffix(s).filter(|f| help.contains_key(*f)))
                .unwrap_or(name);
            assert!(help.contains_key(fam), "{l} has no HELP");
            if let Some((_, labels)) = series.split_once('{') {
                assert!(labels.ends_with('}'), "{l}");
                let bare = labels.replace("\\\\", "").replace("\\\"", "");
                assert_eq!(bare.matches('"').count() % 2, 0, "unbalanced quotes: {l}");
            }
        }
    }
    for (n, c) in &help {
        assert_eq!(*c, 1, "HELP of {n} repeated");
        assert_eq!(typ.get(n), Some(&1), "TYPE of {n}");
    }
}

// covers S23-R010
#[test]
fn step_stats_merge_is_additive_and_keeps_absence() {
    let mut a = StepStats::default();
    a.add_phase(Phase::Embed, 1.0);
    a.expert_cache_misses = Some(2);
    let mut b = StepStats::default();
    b.add_phase(Phase::Embed, 2.0);
    b.expert_cache_misses = Some(5);
    b.expert_cache_read_bytes = Some(100);
    a.merge(&b);
    assert_eq!(a.phase(Phase::Embed), Some(3.0));
    assert_eq!(a.expert_cache_misses, Some(7));
    assert_eq!(a.expert_cache_read_bytes, Some(100));
    assert_eq!(a.phase(Phase::Head), None);
    assert_eq!(a.oom_retries, None);
}

// covers S23-R011, S23-R013
#[tokio::test(flavor = "multi_thread")]
async fn a_request_moves_the_histograms_and_counters() {
    let a = router(
        Arc::new(MockEngine::new(&["hello there friend"])),
        ServerConfig::default(),
    );
    let before = prom(&a).await;
    assert_valid_exposition(&before);
    assert_eq!(
        value(
            &before,
            r#"strata:request_duration_seconds_count{model_name="mock-model"}"#
        ),
        Some(0.0)
    );
    assert_eq!(chat(&a, "hi").await, StatusCode::OK);
    assert_eq!(chat(&a, "hi again").await, StatusCode::OK);
    let t = prom(&a).await;
    assert_valid_exposition(&t);
    let lab = r#"{model_name="mock-model"}"#;
    for h in [
        "request_duration_seconds",
        "queue_wait_seconds",
        "prefill_seconds",
        "prefill_tokens_per_second",
    ] {
        assert_eq!(
            value(&t, &format!("strata:{h}_count{lab}")),
            Some(2.0),
            "{h}\n{t}"
        );
    }
    // the rate histograms use their own buckets
    assert!(
        t.contains(r#"strata:decode_tokens_per_second_bucket{model_name="mock-model",le="20000"}"#)
    );
    assert!(
        t.contains(r#"strata:request_duration_seconds_bucket{model_name="mock-model",le="2560"}"#)
    );
    assert_eq!(
        value(
            &t,
            r#"strata:http_requests_total{model_name="mock-model",api="openai",status="2xx"}"#
        ),
        Some(2.0)
    );
    // a request the router refuses counts under its class
    let (st, _) = call(&a, Request::get("/nope").body(Body::empty()).unwrap()).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let t = prom(&a).await;
    assert_eq!(
        value(
            &t,
            r#"strata:http_requests_total{model_name="mock-model",api="other",status="4xx"}"#
        ),
        Some(1.0)
    );
    assert_valid_exposition(&t);
}

// covers S23-R012
#[tokio::test(flavor = "multi_thread")]
async fn an_engine_without_steps_emits_no_phase_series() {
    let a = router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default());
    chat(&a, "hi").await;
    let t = prom(&a).await;
    for absent in [
        "strata:step_seconds_total",
        "strata:layers_on_device",
        "strata:device_lost_total",
        "strata:oom_retries_total",
        "strata:expert_cache_hits_total",
        "strata:kv_bytes",
        "strata:vram_used_bytes",
        "strata:model_info",
    ] {
        assert!(!t.contains(absent), "{absent} must be absent:\n{t}");
    }
}

// covers S23-R012
#[tokio::test(flavor = "multi_thread")]
async fn engine_steps_reach_the_step_counters() {
    let mut s = StepStats::default();
    s.add_phase(Phase::LayersDevice, 0.25);
    s.add_phase(Phase::Head, 0.125);
    s.expert_cache_hits = Some(4);
    s.expert_cache_misses = Some(1);
    s.expert_cache_read_bytes = Some(2048);
    s.layers_on_device = Some(14);
    s.oom_retries = Some(1);
    s.device_lost = Some(true);
    let a = router(
        Arc::new(MockEngine::new(&["ok"]).with_steps(s)),
        ServerConfig::default(),
    );
    chat(&a, "one").await;
    chat(&a, "two").await;
    let t = prom(&a).await;
    assert_valid_exposition(&t);
    let m = r#"model_name="mock-model""#;
    assert_eq!(
        value(
            &t,
            &format!(r#"strata:step_seconds_total{{{m},phase="layers_device"}}"#)
        ),
        Some(0.5)
    );
    assert_eq!(
        value(
            &t,
            &format!(r#"strata:step_seconds_total{{{m},phase="head"}}"#)
        ),
        Some(0.25)
    );
    assert!(!t.contains(r#"phase="embed""#), "unmeasured phase absent");
    assert_eq!(
        value(&t, &format!("strata:expert_cache_hits_total{{{m}}}")),
        Some(8.0)
    );
    assert_eq!(
        value(&t, &format!("strata:expert_cache_misses_total{{{m}}}")),
        Some(2.0)
    );
    assert_eq!(
        value(&t, &format!("strata:expert_cache_read_bytes_total{{{m}}}")),
        Some(4096.0)
    );
    assert_eq!(
        value(&t, &format!("strata:layers_on_device{{{m}}}")),
        Some(14.0)
    );
    assert_eq!(
        value(&t, &format!("strata:oom_retries_total{{{m}}}")),
        Some(2.0)
    );
    // the loss stayed lost across both requests: one event
    assert_eq!(
        value(&t, &format!("strata:device_lost_total{{{m}}}")),
        Some(1.0)
    );
}

// covers S23-R014
#[test]
fn slot_ops_and_reused_tokens_count() {
    let m = Metrics::new("m", 128);
    m.slot_op(true, true, 10);
    m.slot_op(false, true, 7);
    m.slot_op(false, false, 0);
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert_eq!(
        value(
            &t,
            r#"strata:slot_ops_total{model_name="m",op="save",result="ok"}"#
        ),
        Some(1.0)
    );
    assert_eq!(
        value(
            &t,
            r#"strata:slot_ops_total{model_name="m",op="restore",result="ok"}"#
        ),
        Some(1.0)
    );
    assert_eq!(
        value(
            &t,
            r#"strata:slot_ops_total{model_name="m",op="restore",result="error"}"#
        ),
        Some(1.0)
    );
    assert_eq!(
        value(
            &t,
            r#"strata:prompt_cache_reused_tokens_total{model_name="m",kind="slot"}"#
        ),
        Some(7.0)
    );
    assert!(
        !t.contains(r#"kind="checkpoint""#),
        "checkpoint reuse is not wired"
    );
}

// covers S23-R015
#[test]
fn mcp_calls_escape_labels_and_bound_the_servers() {
    let m = Metrics::new("m", 128);
    m.mcp_call("we\"ird\\name", true);
    m.mcp_call("we\"ird\\name", false);
    for n in 0..40 {
        m.mcp_call(&format!("s{n}"), true);
    }
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert!(
        t.contains(
            r#"strata:mcp_calls_total{model_name="m",server="we\"ird\\name",result="ok"} 1"#
        ),
        "{t}"
    );
    let servers: std::collections::BTreeSet<_> = t
        .lines()
        .filter(|l| l.starts_with("strata:mcp_calls_total{"))
        .filter_map(|l| l.split("server=\"").nth(1))
        .collect();
    assert!(servers.len() <= 34, "bounded: {}", servers.len());
    assert!(t.contains(r#"server="other""#));
}

// covers S23-R016
#[test]
fn vram_follows_the_hardware_reading_and_is_absent_without_one() {
    let m = Metrics::new("m", 128);
    assert!(!m.prometheus().contains("strata:vram_"));
    let hw = json!({"gpus": [{"vram_used_bytes": 100.0, "vram_total_bytes": 400.0}, {"busy_percent": 3}]});
    let t = m.prometheus_with(&hw);
    assert_valid_exposition(&t);
    assert_eq!(
        value(&t, r#"strata:vram_used_bytes{model_name="m",gpu="0"}"#),
        Some(100.0)
    );
    assert_eq!(
        value(&t, r#"strata:vram_free_bytes{model_name="m",gpu="0"}"#),
        Some(300.0)
    );
    assert!(!t.contains(r#"strata:vram_used_bytes{model_name="m",gpu="1"}"#));
}

fn q3_fixture(tag: &str) -> std::path::PathBuf {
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
    let path = std::env::temp_dir().join(format!("strata-stepm-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

// covers S23-R012, S23-R017
#[tokio::test(flavor = "multi_thread")]
async fn the_cpu_engine_reports_the_forward_phase_and_its_load() {
    let path = q3_fixture("cpu");
    let e = Arc::new(CpuEngine::open_lazy(&path, "m", 1024).unwrap());
    assert!(e.load_info().is_none(), "nothing before the load");
    let a = router(e, ServerConfig::default());
    assert_eq!(chat(&a, "ab").await, StatusCode::OK);
    let t = prom(&a).await;
    std::fs::remove_file(&path).unwrap();
    assert_valid_exposition(&t);
    let fwd = value(
        &t,
        r#"strata:step_seconds_total{model_name="m",phase="forward"}"#,
    )
    .unwrap_or_else(|| panic!("forward phase missing:\n{t}"));
    assert!(fwd > 0.0, "{fwd}");
    // the CPU wrapper cannot split a pass: no other phase, no device series
    for p in ["embed", "layers_device", "layers_cpu", "head", "sample"] {
        assert!(!t.contains(&format!("phase=\"{p}\"")), "{p}");
    }
    assert!(!t.contains("strata:layers_on_device"));
    assert!(
        t.contains(r#"strata:model_info{model_name="m",arch="qwen3moe",device="cpu"} 1"#),
        "{t}"
    );
    assert!(value(&t, r#"strata:load_seconds{model_name="m"}"#).unwrap() > 0.0);
    assert_eq!(
        value(
            &t,
            r#"strata:request_duration_seconds_count{model_name="m"}"#
        ),
        Some(1.0)
    );
}
