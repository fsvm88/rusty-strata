//! S23-R010..R017: the step-stats record, the `strata:` histograms and counters, and their wiring from a request.
#![allow(missing_docs)]

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::json;
use strata_engine::metrics::{CpuPoolCounts, DeviceCounters, HostCacheStats};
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
}

// covers S15-R002, S23-R012
/// `strata:last_hit_rate` is the expert-cache hit rate of the last request (hits / (hits + misses)); it is absent for an
/// engine that counted no routed expert (the CPU server, or a request whose counters were not reported).
#[tokio::test(flavor = "multi_thread")]
async fn the_last_hit_rate_follows_the_expert_cache_counters() {
    let s = StepStats {
        expert_cache_hits: Some(3),
        expert_cache_misses: Some(1),
        ..StepStats::default()
    };
    let a = router(
        Arc::new(MockEngine::new(&["ok"]).with_steps(s)),
        ServerConfig::default(),
    );
    chat(&a, "one").await;
    let t = prom(&a).await;
    assert_valid_exposition(&t);
    let m = r#"model_name="mock-model""#;
    assert_eq!(
        value(&t, &format!("strata:last_hit_rate{{{m}}}")),
        Some(0.75)
    );
    let b = router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default());
    chat(&b, "one").await;
    let t = prom(&b).await;
    assert_valid_exposition(&t);
    assert!(!t.contains("strata:last_hit_rate"), "{t}");
    assert!(!t.contains("strata:expert_cache_"), "{t}");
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
    // no backend reported a checkpoint split: the kind is absent, not zero (S23-R018)
    assert!(!t.contains(r#"kind="checkpoint""#), "{t}");
}

// covers S23-R014
#[test]
fn the_checkpoint_kind_splits_the_reuse_and_the_kinds_sum_to_it() {
    let m = Metrics::new("m", 128);
    m.extras(
        0,
        strata_server::metrics::Extras {
            reused: 10,
            ..Default::default()
        },
    );
    m.steps(&StepStats {
        reused_checkpoint: Some(4),
        ..StepStats::default()
    });
    let t = m.prometheus();
    assert_valid_exposition(&t);
    let kind = |k: &str| {
        value(
            &t,
            &format!(r#"strata:prompt_cache_reused_tokens_total{{model_name="m",kind="{k}"}}"#),
        )
    };
    assert_eq!(
        kind("prefix"),
        Some(6.0),
        "the reuse minus its checkpoint part"
    );
    assert_eq!(kind("checkpoint"), Some(4.0));
}

// covers S23-R018
/// Recurrent state has its own series, so `kv_bytes` stays attention KV only; absent when unreported.
// covers S23-R018
#[test]
fn recurrent_state_bytes_have_their_own_series_by_place() {
    let series = |t: &str, place: &str| {
        value(
            t,
            &format!(r#"strata:recurrent_state_bytes{{model_name="m",place="{place}"}}"#),
        )
    };
    let m = Metrics::new("m", 128);
    m.steps(&StepStats {
        recurrent_device_bytes: Some(20),
        ..StepStats::default()
    });
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert_eq!(series(&t, "device"), Some(20.0), "{t}");
    assert_eq!(series(&t, "host"), None, "{t}");
    assert!(!t.contains("strata:kv_bytes{"), "{t}");

    let m = Metrics::new("m", 128);
    m.steps(&StepStats::default());
    assert!(!m.prometheus().contains("strata:recurrent_state_bytes{"));

    // a level, as `kv_bytes`: the later value wins
    let mut a = StepStats {
        recurrent_host_bytes: Some(5),
        ..StepStats::default()
    };
    a.merge(&StepStats {
        recurrent_host_bytes: Some(3),
        ..StepStats::default()
    });
    a.merge(&StepStats::default());
    assert_eq!(a.recurrent_host_bytes, Some(3));
}

/// The host expert cache and the CPU expert pool: since-load figures take the latest value, the staged figures add up,
/// and nothing is emitted for an engine without them.
// covers S23-R018
#[test]
fn the_host_cache_and_cpu_pool_series_keep_since_load_figures_and_sum_the_staged_ones() {
    let one = |t: &str, name: &str| value(t, &format!(r#"strata:{name}{{model_name="m"}}"#));
    let cache = |hits, staged_bytes, staging_ns| HostCacheStats {
        hits,
        misses: 2,
        resident_bytes: 30,
        soft_bytes: 40,
        staged_bytes,
        staging_ns,
    };
    let pool = |layers| CpuPoolCounts {
        layers,
        routed: 20,
        taken: 5,
        job_ns: 2_000_000_000,
    };
    let m = Metrics::new("m", 128);
    m.steps(&StepStats {
        host_cache: Some(cache(10, 100, 500_000_000)),
        cpu_pool: Some(pool(3)),
        ..StepStats::default()
    });
    m.steps(&StepStats {
        host_cache: Some(cache(15, 50, 500_000_000)),
        cpu_pool: Some(pool(4)),
        ..StepStats::default()
    });
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert_eq!(one(&t, "host_expert_cache_hits_total"), Some(15.0), "{t}");
    assert_eq!(one(&t, "host_expert_cache_misses_total"), Some(2.0), "{t}");
    assert_eq!(
        one(&t, "host_expert_cache_resident_bytes"),
        Some(30.0),
        "{t}"
    );
    assert_eq!(
        one(&t, "host_expert_cache_soft_limit_bytes"),
        Some(40.0),
        "{t}"
    );
    assert_eq!(
        one(&t, "host_expert_cache_staged_bytes_total"),
        Some(150.0),
        "{t}"
    );
    assert_eq!(
        one(&t, "host_expert_cache_staging_seconds_total"),
        Some(1.0),
        "{t}"
    );
    assert_eq!(one(&t, "cpu_pool_layer_steps_total"), Some(4.0), "{t}");
    assert_eq!(one(&t, "cpu_pool_routed_experts_total"), Some(20.0), "{t}");
    assert_eq!(one(&t, "cpu_pool_cpu_experts_total"), Some(5.0), "{t}");
    assert_eq!(one(&t, "cpu_pool_seconds_total"), Some(2.0), "{t}");

    let none = Metrics::new("m", 128);
    none.steps(&StepStats::default());
    let t = none.prometheus();
    assert!(
        !t.contains("strata:host_expert_cache") && !t.contains("strata:cpu_pool"),
        "{t}"
    );
}

/// An unloaded model holds no host cache and runs no CPU pool, so their series go with its load info.
// covers S23-R018
#[test]
fn the_host_cache_and_cpu_pool_series_are_dropped_when_the_model_unloads() {
    let m = Metrics::new("m", 128);
    m.steps(&StepStats {
        host_cache: Some(HostCacheStats::default()),
        cpu_pool: Some(CpuPoolCounts::default()),
        ..StepStats::default()
    });
    assert!(
        m.prometheus()
            .contains("strata:host_expert_cache_resident_bytes")
    );
    m.set_load_info(None);
    let t = m.prometheus();
    assert!(
        !t.contains("strata:host_expert_cache") && !t.contains("strata:cpu_pool"),
        "{t}"
    );
}

/// The counters the engine keeps between requests are read at the scrape; absent ones are not emitted.
// covers S23-R018
#[test]
fn the_engine_counters_are_emitted_only_when_the_engine_has_them() {
    let one = |t: &str, name: &str| value(t, &format!(r#"strata:{name}{{model_name="m"}}"#));
    let m = Metrics::new("m", 128);
    m.set_device_counters(Some(DeviceCounters {
        governor_resizes: Some(0),
        expert_swaps: Some(7),
        device_top_k_steps: None,
    }));
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert_eq!(one(&t, "vram_governor_resizes_total"), Some(0.0), "{t}");
    assert_eq!(one(&t, "expert_swaps_total"), Some(7.0), "{t}");
    assert!(!t.contains("strata:device_top_k_steps_total"), "{t}");
    m.set_device_counters(None);
    let t = m.prometheus();
    assert!(!t.contains("strata:expert_swaps_total"), "{t}");
}

/// `kv_bytes` splits by place: host and device are separate series, a device value alone emits no host series, and a
/// backend that reports neither emits no `kv_bytes` at all (absent, not zero).
#[test]
fn the_kv_bytes_series_splits_by_place_and_is_absent_when_unreported() {
    let kv = |t: &str, place: &str| {
        value(
            t,
            &format!(r#"strata:kv_bytes{{model_name="m",place="{place}"}}"#),
        )
    };
    let m = Metrics::new("m", 128);
    m.steps(&StepStats {
        kv_host_bytes: Some(10),
        kv_device_bytes: Some(20),
        ..StepStats::default()
    });
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert_eq!(kv(&t, "host"), Some(10.0), "{t}");
    assert_eq!(kv(&t, "device"), Some(20.0), "{t}");

    // a later request that reports only the device half replaces it and drops no host value it did not report
    let m = Metrics::new("m", 128);
    m.steps(&StepStats {
        kv_device_bytes: Some(7),
        ..StepStats::default()
    });
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert_eq!(kv(&t, "device"), Some(7.0), "{t}");
    assert_eq!(kv(&t, "host"), None, "no host value was reported: {t}");

    let m = Metrics::new("m", 128);
    m.steps(&StepStats::default());
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert!(
        !t.contains("strata:kv_bytes{"),
        "nothing reported, nothing emitted: {t}"
    );

    // a level, not a sum: the merge keeps the later device value
    let mut a = StepStats {
        kv_device_bytes: Some(5),
        ..StepStats::default()
    };
    a.merge(&StepStats {
        kv_device_bytes: Some(9),
        ..StepStats::default()
    });
    assert_eq!(a.kv_device_bytes, Some(9));
    a.merge(&StepStats::default());
    assert_eq!(
        a.kv_device_bytes,
        Some(9),
        "an unreported value keeps the last one"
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
    common::meta::q3_fixture("strata-stepm", tag)
}

// covers S23-R018
/// `strata:kv_bytes{place="host"}` is the attention KV the last request's sequence held at its end: positive on the CPU
/// engine, and larger after a longer request (the cells written so far grow with the sequence).
#[tokio::test(flavor = "multi_thread")]
async fn the_cpu_engine_reports_the_kv_bytes_of_its_last_sequence() {
    let path = q3_fixture("kv");
    let e = Arc::new(CpuEngine::open_lazy(&path, "m", 1024).unwrap());
    let a = router(e, ServerConfig::default());
    let kv = |t: &str| value(t, r#"strata:kv_bytes{model_name="m",place="host"}"#);
    assert_eq!(chat(&a, "a").await, StatusCode::OK);
    let short = kv(&prom(&a).await).expect("kv bytes after a request");
    // the fixture's vocabulary has no space: the longer prompt is a run of `ab` tokens
    assert_eq!(chat(&a, "abababababab").await, StatusCode::OK);
    let t = prom(&a).await;
    std::fs::remove_file(&path).unwrap();
    assert_valid_exposition(&t);
    let long = kv(&t).expect("kv bytes");
    assert!(short > 0.0, "{short}");
    assert!(long > short, "{long} <= {short}");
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
    // the sampler's time is booked apart from the feed calls
    let smp = value(
        &t,
        r#"strata:step_seconds_total{model_name="m",phase="sample"}"#,
    )
    .unwrap_or_else(|| panic!("sample phase missing:\n{t}"));
    assert!(smp > 0.0, "{smp}");
    // qwen3moe notes embed/layers/head per pass (strata_engine::phases); the device layers stay unreported
    let mut split = 0.0;
    for p in ["embed", "layers_cpu", "head"] {
        split += value(
            &t,
            &format!(r#"strata:step_seconds_total{{model_name="m",phase="{p}"}}"#),
        )
        .unwrap_or_else(|| panic!("{p} phase missing:\n{t}"));
    }
    assert!(split > 0.0);
    assert!(!t.contains("phase=\"layers_device\""));
    assert!(!t.contains("strata:layers_on_device"));
    // phases never exceed the request's wall time (the one request ran alone); forward holds only the unattributed rest
    let wall = value(&t, r#"strata:request_duration_seconds_sum{model_name="m"}"#).unwrap();
    assert!(
        fwd + split + smp <= wall + 1e-6,
        "{fwd} + {split} + {smp} > {wall}"
    );
    assert!(
        t.lines().any(|l| l.starts_with(
            r#"strata:model_info{model_name="m",arch="qwen3moe",device="cpu",quant=""#
        ) && l.ends_with("} 1")),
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

// covers S23-R017: an idle unload drops the model description
#[tokio::test(flavor = "multi_thread")]
async fn unloading_clears_model_info() {
    let path = q3_fixture("cpu_unload");
    let e = Arc::new(CpuEngine::open_lazy(&path, "m", 1024).unwrap());
    let a = router(e.clone(), ServerConfig::default());
    assert_eq!(chat(&a, "ab").await, StatusCode::OK);
    assert!(prom(&a).await.contains("strata:model_info"));
    assert!(e.unload());
    std::fs::remove_file(&path).unwrap();
    assert!(e.load_info().is_none());
    let t = prom(&a).await;
    assert!(
        !t.contains("strata:model_info") && !t.contains("strata:load_seconds"),
        "{t}"
    );
}

// covers S23-R012, S23-R017: the load-time retry count never goes down, across an unload
#[test]
fn oom_retries_stay_monotonic_across_unload_and_reload() {
    let info = |n| strata_server::engine::LoadInfo {
        arch: "qwen3moe".into(),
        device: "vulkan",
        seconds: 1.0,
        quant: None,
        oom_retries: Some(n),
    };
    let m = Metrics::new("m", 128);
    let oom = |m: &Metrics| {
        value(
            &m.prometheus(),
            r#"strata:oom_retries_total{model_name="m"}"#,
        )
    };
    m.set_load_info(Some(info(2)));
    assert_eq!(oom(&m), Some(2.0));
    m.set_load_info(None);
    let t = m.prometheus();
    assert_eq!(oom(&m), Some(2.0), "{t}");
    assert!(!t.contains("strata:model_info"), "{t}");
    // the engine's own total is cumulative over its loads
    m.set_load_info(Some(info(3)));
    assert_eq!(oom(&m), Some(3.0));
}

// covers S23-R011: slot operations wait in the FIFO but are not requests
#[tokio::test(flavor = "multi_thread")]
async fn slot_operations_do_not_count_in_the_queue_wait_histogram() {
    let d = tempfile::tempdir().unwrap();
    let a = router(
        Arc::new(MockEngine::new(&["</think>ok"])),
        ServerConfig {
            slot_save_path: Some(d.path().to_path_buf()),
            ..ServerConfig::default()
        },
    );
    assert_eq!(chat(&a, "hi").await, StatusCode::OK);
    let (st, b) = call(
        &a,
        Request::post("/slots/0?action=save")
            .header("content-type", "application/json")
            .body(Body::from(json!({"filename": "a.bin"}).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let t = prom(&a).await;
    let lab = r#"{model_name="mock-model"}"#;
    for h in ["queue_wait_seconds", "request_duration_seconds"] {
        assert_eq!(
            value(&t, &format!("strata:{h}_count{lab}")),
            Some(1.0),
            "{h}\n{t}"
        );
    }
}

/// A decoder that reports a split: a stand-in for the hybrid device engines.
struct Splitting {
    secs: [f64; 4],
}

impl strata_engine::speculate::Decoder for Splitting {
    type Checkpoint = ();
    fn feed(&mut self, _t: &[u32]) -> Result<Vec<f32>, strata_engine::model::ModelError> {
        std::thread::sleep(std::time::Duration::from_millis(20));
        self.secs = [0.0, 0.004, 0.006, 0.002];
        Ok(vec![0.0])
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, strata_engine::model::ModelError> {
        self.feed(t)
    }
    fn checkpoint(&self) {}
    fn restore(&mut self, (): &()) {}
    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        Some(std::mem::take(&mut self.secs))
    }
}

// covers S23-R010
#[test]
fn a_split_decoder_never_double_counts_phases_and_forward() {
    use strata_engine::speculate::Decoder;
    let mut inner = Splitting {
        secs: [9.0; 4], // gathered before the wrapper: discarded
    };
    let mut steps = StepStats::default();
    let t = std::time::Instant::now();
    {
        let mut timed = strata_server::engine::Timed::new(&mut inner, &mut steps);
        timed.feed(&[1]).unwrap();
        timed.feed_all(&[1, 2]).unwrap();
        timed.note_sample(0.001);
    }
    let wall = t.elapsed().as_secs_f64();
    assert_eq!(
        steps.phase(Phase::Embed),
        None,
        "a zero phase is not measured"
    );
    assert!((steps.phase(Phase::LayersDevice).unwrap() - 0.008).abs() < 1e-9);
    assert!((steps.phase(Phase::LayersCpu).unwrap() - 0.012).abs() < 1e-9);
    assert!((steps.phase(Phase::Head).unwrap() - 0.004).abs() < 1e-9);
    assert_eq!(steps.phase(Phase::Sample), Some(0.001));
    assert_eq!(steps.spec_rounds, Some(1), "one verify window");
    let feeds: f64 = [
        Phase::Embed,
        Phase::LayersDevice,
        Phase::LayersCpu,
        Phase::Head,
        Phase::Forward,
    ]
    .iter()
    .filter_map(|p| steps.phase(*p))
    .sum();
    // the split plus the unattributed rest is the feed time: no second is counted twice
    assert!(feeds <= wall + 1e-6, "{feeds} > {wall}");
    assert!(feeds >= 0.039, "two 20 ms feeds: {feeds}");
    assert!(steps.phase(Phase::Forward).unwrap() > 0.0);
}

/// Series the CPU synthetic engine must expose, and ones it cannot supply (S23-R018).
const CPU_WIRED: [&str; 10] = [
    r#"phase="forward""#,
    // the qwen3moe fixture: the engine notes embed/layers/head per pass (strata_engine::phases)
    r#"phase="embed""#,
    r#"phase="layers_cpu""#,
    r#"phase="head""#,
    r#"phase="sample""#,
    "strata:model_info",
    "strata:load_seconds",
    "strata:http_requests_total",
    r#"kind="checkpoint""#,
    "strata:kv_bytes",
];
const CPU_NOT_WIRED: [&str; 3] = [
    r#"phase="layers_device""#,
    "strata:expert_cache_hits_total",
    "strata:oom_retries_total",
];

// covers S23-R018
#[tokio::test(flavor = "multi_thread")]
async fn the_r018_table_matches_what_the_cpu_engine_serves() {
    let path = q3_fixture("table");
    let e = Arc::new(CpuEngine::open_lazy(&path, "m", 1024).unwrap());
    let a = router(e, ServerConfig::default());
    assert_eq!(chat(&a, "ab").await, StatusCode::OK);
    let t = prom(&a).await;
    std::fs::remove_file(&path).unwrap();
    assert_valid_exposition(&t);
    let spec = include_str!("../../../ai-docs/specs/S23-logging.md");
    let table: Vec<&str> = spec.lines().filter(|l| l.starts_with("| ")).collect();
    for w in CPU_WIRED {
        assert!(t.contains(w), "{w} must be served:\n{t}");
    }
    // a request that does not draft has no drafter series
    assert!(!t.contains("strata:spec_rounds_total"), "{t}");
    for n in CPU_NOT_WIRED {
        assert!(!t.contains(n), "{n} must not be served:\n{t}");
    }
    // the table names each of them on a row that says so (a row may mix states per backend)
    let names = |s: &str| {
        s.trim_start_matches("phase=")
            .trim_matches('"')
            .trim_start_matches("kind=")
            .trim_matches('"')
            .trim_start_matches("strata:")
            .to_owned()
    };
    for w in CPU_WIRED {
        let n = names(w);
        assert!(
            table.iter().any(|r| r.contains(&n) && r.contains("wired")),
            "the S23-R018 table has no wired row for {n}"
        );
    }
    for n in CPU_NOT_WIRED {
        // the table writes the three expert-cache counters as one row
        let n = names(n)
            .trim_end_matches("_total")
            .replace("expert_cache_hits", "expert_cache");
        assert!(
            table.iter().any(|r| r.contains(&n) && r.contains("not")),
            "the S23-R018 table has no not-wired row for {n}"
        );
    }
}

// covers S23-R012, S23-R018
#[test]
fn speculation_is_counted_per_drafter_and_load_retries_show() {
    let m = Metrics::new("m", 128);
    let mtp = StepStats {
        drafter: Some("mtp"),
        spec_rounds: Some(3),
        ..StepStats::default()
    };
    m.spec(&mtp, 9, 6);
    let lookup = StepStats {
        drafter: Some("lookup"),
        spec_rounds: Some(2),
        ..StepStats::default()
    };
    m.spec(&lookup, 0, 0);
    m.spec(&StepStats::default(), 5, 5); // no drafter: nothing recorded
    m.set_load_info(Some(strata_server::engine::LoadInfo {
        arch: "qwen3moe".into(),
        device: "vulkan",
        seconds: 1.5,
        quant: Some("q4k".into()),
        oom_retries: Some(2),
    }));
    let t = m.prometheus();
    assert_valid_exposition(&t);
    assert_eq!(
        value(
            &t,
            r#"strata:spec_rounds_total{model_name="m",drafter="mtp"}"#
        ),
        Some(3.0)
    );
    assert_eq!(
        value(
            &t,
            r#"strata:spec_rounds_total{model_name="m",drafter="lookup"}"#
        ),
        Some(2.0)
    );
    assert_eq!(
        value(
            &t,
            r#"strata:spec_accept_ratio{model_name="m",drafter="mtp"}"#
        ),
        Some(6.0 / 9.0)
    );
    assert!(!t.contains(r#"spec_accept_ratio{model_name="m",drafter="lookup""#));
    assert_eq!(
        value(&t, r#"strata:oom_retries_total{model_name="m"}"#),
        Some(2.0)
    );
    assert!(t.contains(r#"device="vulkan",quant="q4k"} 1"#), "{t}");
}
