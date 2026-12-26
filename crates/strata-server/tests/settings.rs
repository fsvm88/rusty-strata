//! S13-R009 and friends: server-side defaults from the configuration.
#![allow(missing_docs)]

mod common;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::http::{post, send};
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{SamplingDefaults, ServerConfig, router};

fn cfg() -> ServerConfig {
    ServerConfig {
        sampling: SamplingDefaults {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(10),
            min_p: Some(0.05),
            seed: Some(42),
            ..Default::default()
        },
        ..ServerConfig::default()
    }
}

// covers S13-R009
#[tokio::test(flavor = "multi_thread")]
async fn config_sampling_fills_what_the_request_leaves_out_on_every_api() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/messages",
            json!({"max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        ("/v1/responses", json!({"input": "hi"})),
    ] {
        let e = Arc::new(MockEngine::new(&["ok"]));
        let a = router(e.clone(), cfg());
        let (st, b) = post(&a, path, &body).await;
        assert_eq!(st, StatusCode::OK, "{path}: {b}");
        let s = e.seen.lock().unwrap().last().unwrap().sampling;
        assert!((s.temperature - 0.7).abs() < 1e-6, "{path}");
        assert!(
            (s.top_p - 0.9).abs() < 1e-6 && s.top_k == 10 && s.seed == 42,
            "{path}"
        );
        assert!((s.min_p - 0.05).abs() < 1e-6, "{path}");
        // the request wins
        let mut over = body.clone();
        over["temperature"] = json!(0.2);
        over["top_k"] = json!(5);
        post(&a, path, &over).await;
        let s = e.seen.lock().unwrap().last().unwrap().sampling;
        assert!(
            (s.temperature - 0.2).abs() < 1e-6 && s.top_k == 5 && (s.top_p - 0.9).abs() < 1e-6,
            "{path}"
        );
    }
}

// covers S13-R009
#[tokio::test(flavor = "multi_thread")]
async fn without_config_the_request_stays_greedy() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    post(
        &router(e.clone(), ServerConfig::default()),
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(e.seen.lock().unwrap()[0].sampling.temperature, 0.0);
}

// covers S13-R009: what a model file recommends stands below the configuration, value by value, and nothing a request could not
// ask for is taken
#[test]
fn the_model_files_values_fill_what_the_configuration_leaves_out() {
    use strata_gguf::Value as V;
    let recommended = |pairs: &[(&str, V)]| {
        SamplingDefaults::of_model(|key| pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v))
    };
    // as the real files write them: `f32`, and the shortest decimal is meant
    let (file, refused) = recommended(&[
        ("general.sampling.temp", V::F32(1.0)),
        ("general.sampling.top_p", V::F32(0.95)),
        ("general.sampling.top_k", V::I32(40)),
        ("general.sampling.min_p", V::F32(0.005)),
        ("general.sampling.mirostat", V::I32(2)),
    ]);
    assert!(refused.is_empty(), "{refused:?}");
    assert_eq!(
        (file.temperature, file.top_p, file.top_k, file.min_p),
        (Some(1.0), Some(0.95), Some(40), Some(0.005))
    );
    let config = SamplingDefaults {
        temperature: Some(0.0),
        top_k: Some(10),
        ..SamplingDefaults::default()
    };
    let both = config.or(file);
    assert_eq!(
        (both.temperature, both.top_p, both.top_k, both.min_p),
        (Some(0.0), Some(0.95), Some(10), Some(0.005))
    );
    // each of these in a request is a 400, so as a default it would refuse every request
    for (key, value) in [
        ("general.sampling.temp", V::F32(-1.0)),
        ("general.sampling.temp", V::F32(f32::NAN)),
        ("general.sampling.temp", V::Str("1.0".into())),
        ("general.sampling.top_p", V::F32(0.0)),
        ("general.sampling.top_p", V::F32(1.5)),
        ("general.sampling.top_k", V::I32(0)),
        ("general.sampling.top_k", V::U32(100)),
        ("general.sampling.min_p", V::F32(-0.1)),
    ] {
        let (got, refused) = recommended(&[(key, value.clone())]);
        assert_eq!(refused.len(), 1, "{key} {value:?}");
        assert!(refused[0].contains(key), "{refused:?}");
        assert_eq!(
            (got.temperature, got.top_p, got.top_k, got.min_p),
            (None, None, None, None),
            "{key} {value:?}"
        );
    }
    let (none, refused) = recommended(&[]);
    assert!(none.temperature.is_none() && refused.is_empty());
}

// covers S15-R020: `/props` names what a request without sampling values gets, with and without a configuration
#[tokio::test(flavor = "multi_thread")]
async fn props_name_the_sampling_a_request_gets() {
    let params = async |cfg: ServerConfig| {
        let e = Arc::new(MockEngine::new(&["ok"]));
        let a = router(e.clone(), cfg);
        let get = Request::get("/props").body(Body::empty()).unwrap();
        let (st, body) = send(&a, get).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let hi = json!({"messages": [{"role": "user", "content": "hi"}]});
        post(&a, "/v1/chat/completions", &hi).await;
        let used = e.seen.lock().unwrap()[0].sampling;
        let body: Value = serde_json::from_str(&body).unwrap();
        (body["default_generation_settings"]["params"].clone(), used)
    };
    let want = |temperature: f64, top_p: f64, top_k: i32, min_p: f64, seed: i64| {
        json!({"temperature": temperature, "top_p": top_p, "top_k": top_k, "min_p": min_p, "seed": seed,
            "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_last_n": 0})
    };
    let (said, used) = params(cfg()).await;
    assert_eq!(said, want(0.7, 0.9, 10, 0.05, 42));
    assert_eq!((used.top_p, used.top_k, used.seed), (0.9, 10, 42));
    let (said, used) = params(ServerConfig::default()).await;
    assert_eq!(said, want(0.0, 0.95, 20, 0.0, -1));
    assert_eq!((used.temperature, used.top_p, used.top_k), (0.0, 0.95, 20));
}

// covers S13-R001
#[tokio::test(flavor = "multi_thread")]
async fn aliases_are_listed_and_deduplicated() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    let a = router(
        e,
        ServerConfig {
            aliases: vec!["gpt-4".into(), "mock-model".into(), "claude".into()],
            ..ServerConfig::default()
        },
    );
    let (_, b) = send(&a, Request::get("/v1/models").body(Body::empty()).unwrap()).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    let ids: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["mock-model", "gpt-4", "claude"]);
}

// covers S13-R001
#[tokio::test(flavor = "multi_thread")]
async fn fit_max_tokens_shortens_instead_of_refusing() {
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100000});
    let strict = router(
        Arc::new(MockEngine::new(&["ok"]).with_context(512)),
        ServerConfig::default(),
    );
    assert_eq!(
        post(&strict, "/v1/chat/completions", &body).await.0,
        StatusCode::BAD_REQUEST
    );
    let e = Arc::new(MockEngine::new(&["ok"]).with_context(512));
    let fit = router(
        e.clone(),
        ServerConfig {
            fit_max_tokens: true,
            ..ServerConfig::default()
        },
    );
    let (st, b) = post(&fit, "/v1/chat/completions", &body).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let r = e.seen.lock().unwrap()[0].clone();
    assert_eq!(r.ids.len() + r.max_new, 512);
}

fn with_file(text: &str, key: Option<&str>) -> (tempfile::TempDir, std::path::PathBuf, Router) {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("strata.toml");
    std::fs::write(&p, text).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
    let file = strata_config::ConfigFile::open(&p).unwrap();
    let a = router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            api_key: key.map(str::to_owned),
            config_file: Some(Arc::new(std::sync::Mutex::new(file))),
            ..ServerConfig::default()
        },
    );
    (d, p, a)
}

// covers S13-R004
#[tokio::test(flavor = "multi_thread")]
async fn config_endpoint_views_and_edits_atomically() {
    let (d, p, a) = with_file("# keep\n[sampling]\ntop_k = 20\n", None);
    let (st, b) = send(&a, Request::get("/config").body(Body::empty()).unwrap()).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["file"], "strata.toml");
    assert_eq!(v["keys"].as_array().unwrap().len(), 14);
    // good edit
    let (st, b) = post(
        &a,
        "/config",
        &json!({"set": {"sampling.top_k": 33, "lifecycle.lazy_load": true}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(
        v["changed"],
        json!(["sampling.top_k", "lifecycle.lazy_load"])
    );
    assert!(v["note"].as_str().unwrap().contains("next"));
    let text = std::fs::read_to_string(&p).unwrap();
    assert!(
        text.contains("# keep") && text.contains("top_k = 33") && text.contains("lazy_load = true"),
        "{text}"
    );
    assert!(d.path().join("strata.toml.bak").exists());
    // a bad value changes nothing and answers 400 naming the key
    let (st, b) = post(
        &a,
        "/config",
        &json!({"set": {"sampling.top_k": 1, "sampling.top_p": 5}}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(b.contains("sampling.top_p"), "{b}");
    assert_eq!(std::fs::read_to_string(&p).unwrap(), text);
    // the view reflects the edit
    let (_, b) = send(&a, Request::get("/config").body(Body::empty()).unwrap()).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["keys"][2]["value"], 33);
    // malformed bodies
    for bad in [
        json!({}),
        json!({"set": 3}),
        json!({"set": {}}),
        json!({"set": {"server.api_key": "x"}}),
    ] {
        assert_eq!(
            post(&a, "/config", &bad).await.0,
            StatusCode::BAD_REQUEST,
            "{bad}"
        );
    }
}

// covers S13-R004
#[tokio::test(flavor = "multi_thread")]
async fn config_endpoint_needs_the_key_and_a_file() {
    let (_d, _p, a) = with_file("", Some("k"));
    assert_eq!(
        send(&a, Request::get("/config").body(Body::empty()).unwrap())
            .await
            .0,
        StatusCode::UNAUTHORIZED
    );
    let ok = send(
        &a,
        Request::get("/config")
            .header("authorization", "Bearer k")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(ok.0, StatusCode::OK);
    // a server started without a config file has nothing to edit
    let bare = router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default());
    assert_eq!(
        send(&bare, Request::get("/config").body(Body::empty()).unwrap())
            .await
            .0,
        StatusCode::NOT_FOUND
    );
}

// covers S13-R009
#[tokio::test(flavor = "multi_thread")]
async fn an_explicit_zero_max_tokens_is_the_rest_of_the_context() {
    // a shared default replaces an absent or `null` max_tokens only: `0` (and `-1`) is an explicit "the rest of the
    // context" in the request parsers, so the default must not win
    let e = Arc::new(MockEngine::new(&["ok"]).with_context(4096));
    let a = router(e.clone(), ServerConfig::default());
    let (st, b) = post(&a, "/settings", &json!({"defaults": {"max_tokens": 64}})).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    // no max_tokens: the shared default applies
    let (st, b) = post(
        &a,
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{b}");
    assert_eq!(e.seen.lock().unwrap().last().unwrap().max_new, 64);
    // an explicit 0 means the rest of the context
    let (st, b) = post(
        &a,
        "/v1/chat/completions",
        &json!({"max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{b}");
    let r = e.seen.lock().unwrap().last().unwrap().clone();
    assert!(
        r.max_new > 64,
        "max_tokens 0 took the shared default {}: {}",
        r.max_new,
        r.ids.len() + r.max_new
    );
}
