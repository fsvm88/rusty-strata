//! S27-R009, S27-R010 at the server boundary, with a mock offload instead of a device: what `/health` and `/metrics` say about
//! it, that unloading lets go of it, and that a device that cannot load refuses the request.
#![allow(missing_docs)]

use strata_testkit as engine_common;

mod common;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::arch::{greedy_run, saves_and_restores_through_the_cpu_engine, tokenizer_meta};
use common::arch::{serve_generates_engine_greedy, write_fixture};
use common::http::{post, send};
use serde_json::{Value, json};
use strata_engine::nemochonk::NemoChonk;
use strata_engine::offload::{MatvecOffload, OffloadStats};
use strata_gguf::{GgmlType, GgufSet};
use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;
use strata_server::offload_device::Offload;
use strata_server::{ServerConfig, router};

/// Holds nothing; counts what it is asked for as products.
struct Mock(AtomicU64);

impl MatvecOffload for Mock {
    fn matvec(
        &self,
        _data: &[u8],
        _ty: GgmlType,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        false
    }

    fn stats(&self) -> OffloadStats {
        OffloadStats {
            products: self.0.load(Ordering::Relaxed),
            failed_calls: 2,
            experts_resident: 5,
            expert_hits: 40,
            expert_misses: 10,
            admissions: 7,
            admission_bytes: 4096,
        }
    }
}

fn fixture(tag: &str) -> PathBuf {
    let meta = tokenizer_meta();
    let extra: Vec<(&str, strata_gguf::Value)> =
        meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    write_fixture(
        &format!("strata-offrep-{tag}"),
        &engine_common::tiny_nemochonk_with(3, &extra),
    )
}

/// An unloaded engine with the mock on `device`, and the mock of its latest load.
fn engine(
    path: &std::path::Path,
    device: &'static str,
) -> (Arc<CpuEngine>, Arc<Mutex<Weak<Mock>>>) {
    let latest = Arc::new(Mutex::new(Weak::new()));
    let seen = latest.clone();
    let e = CpuEngine::open_lazy(path, "m", 1024)
        .unwrap()
        .with_offload(Offload {
            device,
            factory: Arc::new(move |_| {
                let mock = Arc::new(Mock(AtomicU64::new(0)));
                *seen.lock().unwrap() = Arc::downgrade(&mock);
                Ok((mock as Arc<dyn MatvecOffload>, "a mock".into()))
            }),
            guard: None,
        });
    (Arc::new(e), latest)
}

async fn get(a: &Router, path: &str) -> String {
    let (st, b) = send(a, Request::get(path).body(Body::empty()).unwrap()).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    b
}

async fn health(a: &Router) -> Value {
    serde_json::from_str(&get(a, "/health").await).unwrap()
}

async fn prom(a: &Router) -> String {
    get(a, "/metrics?format=prometheus").await
}

async fn chat(a: &Router) -> (StatusCode, String) {
    let body = json!({"messages": [{"role": "user", "content": "ab"}], "max_tokens": 4});
    post(a, "/v1/chat/completions", &body).await
}

/// The value of `strata:offload_{name}`, declared as `kind`.
fn sample(text: &str, name: &str, kind: &str) -> Option<f64> {
    let series = format!("strata:offload_{name}{{model_name=\"m\"}} ");
    let v = text.lines().find_map(|l| l.strip_prefix(series.as_str()))?;
    let typ = format!("# TYPE strata:offload_{name} {kind}");
    assert!(text.lines().any(|l| l == typ), "{typ}:\n{text}");
    Some(v.parse().unwrap())
}

/// The keys `/health` has always had, with their values for these engines.
fn assert_old_keys(h: &Value, loaded: bool) {
    for (k, v) in [
        ("status", json!("ok")),
        ("max_context", json!(1024)),
        ("model", json!("m")),
        ("images", json!(false)),
        ("api_key", json!(false)),
        ("loaded", json!(loaded)),
        ("service", json!("strata")),
    ] {
        assert_eq!(h[k], v, "{k}: {h}");
    }
    // anyone may read it: nothing beside the four new keys (the store's two are tested in `offload_guard.rs`)
    for k in h.as_object().unwrap().keys() {
        let known = [
            "status",
            "max_context",
            "model",
            "images",
            "api_key",
            "loaded",
            "service",
            "device",
            "offload",
            "expert_store",
            "expert_store_size",
        ];
        assert!(known.contains(&k.as_str()), "{k}: {h}");
    }
}

// covers S27-R009
#[tokio::test(flavor = "multi_thread")]
async fn health_names_the_device_and_the_offload_while_the_model_is_loaded() {
    let path = fixture("health");
    for device in ["vulkan"] {
        let (e, _) = engine(&path, device);
        let a = router(e.clone(), ServerConfig::default());
        let h = health(&a).await;
        assert_old_keys(&h, false);
        assert_eq!((&h["device"], &h["offload"]), (&Value::Null, &Value::Null));
        e.load().unwrap();
        let h = health(&a).await;
        assert_old_keys(&h, true);
        assert_eq!(
            (&h["device"], &h["offload"]),
            (&json!(device), &json!("matvec"))
        );
        assert!(e.unload());
        let h = health(&a).await;
        assert_old_keys(&h, false);
        assert_eq!((&h["device"], &h["offload"]), (&Value::Null, &Value::Null));
    }
    // the plain CPU engine
    let e = Arc::new(CpuEngine::load(&path, "m", 1024).unwrap());
    let a = router(e, ServerConfig::default());
    std::fs::remove_file(&path).unwrap();
    let h = health(&a).await;
    assert_old_keys(&h, true);
    assert_eq!((&h["device"], &h["offload"]), (&json!("cpu"), &Value::Null));
}

// covers S27-R009, S27-R010
#[tokio::test(flavor = "multi_thread")]
async fn metrics_carry_the_offload_and_its_counters() {
    let path = fixture("metrics");
    let (e, _) = engine(&path, "vulkan");
    let a = router(e.clone(), ServerConfig::default());
    assert!(!prom(&a).await.contains("offload"), "before the load");
    let (st, b) = chat(&a).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let t = prom(&a).await;
    let info: Vec<&str> = t
        .lines()
        .filter(|l| l.starts_with("strata:model_info{"))
        .collect();
    let want = r#"strata:model_info{model_name="m",arch="nemochonk",device="vulkan",quant="f32",mode="matvec"} 1"#;
    assert_eq!(info, [want]);
    for (name, kind, v) in [
        ("failed_calls_total", "counter", 2.0),
        ("experts_resident", "gauge", 5.0),
        ("expert_hits_total", "counter", 40.0),
        ("expert_misses_total", "counter", 10.0),
        ("expert_admissions_total", "counter", 7.0),
        ("expert_admission_bytes_total", "counter", 4096.0),
    ] {
        assert_eq!(sample(&t, name, kind), Some(v), "{name}:\n{t}");
    }
    // read at the scrape, not kept from the load
    let first = sample(&t, "products_total", "counter").expect("products");
    assert!(first > 0.0);
    assert_eq!(chat(&a).await.0, StatusCode::OK);
    let second = sample(&prom(&a).await, "products_total", "counter").unwrap();
    assert!(second > first, "{first} then {second}");
    assert!(e.unload());
    let t = prom(&a).await;
    assert!(!t.contains("strata:offload_"), "after the unload:\n{t}");

    // an engine without an offload has none of it, and its `model_info` is as before
    let e = Arc::new(CpuEngine::load(&path, "m", 1024).unwrap());
    let a = router(e, ServerConfig::default());
    std::fs::remove_file(&path).unwrap();
    let t = prom(&a).await;
    assert!(!t.contains("strata:offload_"), "{t}");
    let line = r#"strata:model_info{model_name="m",arch="nemochonk",device="cpu",quant="f32"} 1"#;
    assert!(t.lines().any(|l| l == line), "{t}");
}

// covers S27-R009: unloading frees the device memory (the offload that owns it is dropped), and a reload makes a new one
#[tokio::test(flavor = "multi_thread")]
async fn unloading_drops_the_offload() {
    let path = fixture("unload");
    let (e, latest) = engine(&path, "vulkan");
    let a = router(e.clone(), ServerConfig::default());
    for _ in 0..2 {
        assert_eq!(chat(&a).await.0, StatusCode::OK);
        let mock = latest.lock().unwrap().clone();
        assert!(mock.upgrade().is_some(), "gone while loaded");
        // the status endpoints must not keep it alive either
        health(&a).await;
        prom(&a).await;
        assert!(e.unload());
        assert!(mock.upgrade().is_none(), "still there after the unload");
        health(&a).await;
        prom(&a).await;
    }
    std::fs::remove_file(&path).unwrap();
}

// covers S27-R009: no silent serving on the CPU
#[tokio::test(flavor = "multi_thread")]
async fn a_device_that_cannot_load_refuses_the_request() {
    let path = fixture("refuse");
    let e = CpuEngine::open_lazy(&path, "m", 1024)
        .unwrap()
        .with_offload(Offload {
            device: "vulkan",
            factory: Arc::new(|_: &'static GgufSet| Err("Vulkan: no room on the card".into())),
            guard: None,
        });
    let e = Arc::new(e);
    let a = router(e.clone(), ServerConfig::default());
    for _ in 0..2 {
        let (st, b) = chat(&a).await;
        assert!(st.is_server_error(), "{st}: {b}");
        assert!(b.contains("no room on the card"), "{b}");
        assert!(!e.is_loaded());
        let h = health(&a).await;
        assert_old_keys(&h, false);
        assert_eq!((&h["device"], &h["offload"]), (&Value::Null, &Value::Null));
    }
    std::fs::remove_file(&path).unwrap();
}

fn engine_greedy(path: &std::path::Path, n: usize) -> Vec<u32> {
    let set = GgufSet::open(path).unwrap();
    let m = NemoChonk::load(&set).unwrap();
    greedy_run(
        &m,
        &mut m.new_state(),
        &common::generation::PROMPT,
        n,
        |m, st, p| m.forward_batch(st, p).unwrap(),
        |m, st, t| m.forward(st, t).unwrap(),
    )
}

// covers S10-R004, S26-R001, S26-R009: `nemochonk` on the CPU engine, and the server's slot save and restore for it
#[test]
fn a_session_saves_and_restores_through_the_cpu_engine() {
    let path = fixture("slot");
    saves_and_restores_through_the_cpu_engine("strata-offrep", &path, engine_greedy);
    serve_generates_engine_greedy(&fixture("greedy"), engine_greedy);
}

// covers S26-R010, S06-R001: wrong drafts leave the reply of the CPU engine as it is
#[test]
fn rejected_drafts_leave_the_reply() {
    let path = fixture("drafts");
    let plain = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    let drafting = CpuEngine::open_lazy(&path, "m", 1024)
        .unwrap()
        .with_speculation(4);
    let mut windows = 0;
    for pair in [[5u32, 17], [3, 9], [41, 2], [60, 8]] {
        // every token once behind the pair the prompt ends with, so whichever comes first has a draft: what stood behind it there
        let mut ids: Vec<u32> = (0..90)
            .flat_map(|t| [pair[0], pair[1], t, (t * 7 + 1) % 90, (t * 5 + 2) % 90])
            .collect();
        ids.extend(pair);
        let run = |e: &CpuEngine| {
            let mut out = Vec::new();
            let stats = e
                .generate(
                    &common::generation::greedy(16, ids.clone()),
                    &std::sync::atomic::AtomicBool::new(false),
                    &mut |t| out.push(t),
                )
                .unwrap();
            (out, stats)
        };
        let ((want, _), (got, stats)) = (run(&plain), run(&drafting));
        assert_eq!(got, want, "pair {pair:?}");
        windows += stats.steps.spec_rounds.unwrap_or(0);
    }
    std::fs::remove_file(&path).unwrap();
    assert!(windows >= 3, "{windows} windows");
}
