//! The monitoring files in `docs/monitoring/` (a Grafana dashboard, a Prometheus scrape config, a ServiceMonitor; the
//! files are upstream's, MIT) only work when the server exposes the metric names they query (spec S15-R002).
#![allow(missing_docs)]

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::json;
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

const DASHBOARD: &str = include_str!("../../../docs/monitoring/grafana-strata.json");
const PROMETHEUS: &str = include_str!("../../../docs/monitoring/prometheus.yml");
const METRICS_SRC: &str = include_str!("../src/metrics.rs");

/// Metric names the dashboard queries: `vllm:` and `strata:` identifiers, with histogram suffixes folded to the family.
fn queried() -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let bytes = DASHBOARD.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &DASHBOARD[i..];
        if rest.starts_with("vllm:") || rest.starts_with("strata:") {
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'))
                .unwrap_or(rest.len());
            let mut name = rest[..end].to_owned();
            for suffix in ["_bucket", "_count", "_sum"] {
                if let Some(base) = name.strip_suffix(suffix) {
                    name = base.to_owned();
                }
            }
            if name != "vllm:" && name != "strata:" {
                out.insert(name);
            }
            i += end;
        } else {
            i += 1;
        }
    }
    out
}

// covers S15-R002
#[tokio::test(flavor = "multi_thread")]
async fn the_dashboard_queries_only_metrics_the_server_exposes() {
    let a = router(
        Arc::new(MockEngine::new(&["</think>hello there"])),
        ServerConfig::default(),
    );
    let body = json!({"messages": [{"role": "user", "content": "x"}]});
    let r = a
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(r.status().is_success());
    let res = a
        .clone()
        .oneshot(
            Request::get("/metrics?format=prometheus")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let text =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let names = queried();
    assert!(names.len() >= 20, "the dashboard parse found {names:?}");
    // hardware gauges need a hardware root (S15-R005): checked against the source, not this default server
    let hardware = |n: &str| n.starts_with("strata:gpu_") || n.starts_with("strata:ram_");
    // the expert-cache hit rate (S15-R002, S23-R012) needs a device expert cache: the default CPU server has none, so the
    // series is absent here and checked against the source above
    let gap = "strata:last_hit_rate";
    for n in &names {
        if n == gap {
            assert!(!text.contains(n.as_str()), "{n} unexpectedly exposed");
        } else if hardware(n) {
            let short = n.trim_start_matches("strata:");
            assert!(
                METRICS_SRC.contains(short),
                "{n} has no source in metrics.rs"
            );
        } else if n.starts_with("vllm:spec_decode") || n.starts_with("vllm:prefix_cache") {
            assert!(
                METRICS_SRC.contains(n.as_str()),
                "{n} has no source in metrics.rs"
            );
        } else {
            assert!(
                text.lines().any(|l| l.starts_with(&format!("# HELP {n} "))),
                "{n} is not exposed:\n{text}"
            );
        }
    }
}

// covers S15-R002
#[test]
fn the_scrape_config_names_the_metrics_path() {
    assert!(PROMETHEUS.contains("/metrics"), "{PROMETHEUS}");
    assert!(
        PROMETHEUS.contains("format=prometheus")
            || PROMETHEUS.contains("Accept")
            || PROMETHEUS.contains("metrics_path")
    );
}
