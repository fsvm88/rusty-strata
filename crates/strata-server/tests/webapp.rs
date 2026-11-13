//! S21: the built-in web app (the embedded upstream assets and their routes) and the `/settings` shared defaults.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::{SamplingDefaults, ServerConfig, router};
use tower::ServiceExt;

/// One request through the router; returns the status, the headers and the raw body.
async fn send(
    a: &Router,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut r = Request::builder().method(method).uri(path);
    for (k, v) in headers {
        r = r.header(*k, *v);
    }
    let b = body.map_or_else(Body::empty, |v| Body::from(v.to_string()));
    let res = a.clone().oneshot(r.body(b).unwrap()).await.unwrap();
    let st = res.status();
    let hs = res.headers().clone();
    let bytes = res.into_body().collect().await.unwrap().to_bytes().to_vec();
    (st, hs, bytes)
}

/// The JSON body of a response.
fn value(b: &[u8]) -> Value {
    serde_json::from_slice(b).unwrap()
}

/// The file on disk behind an embedded asset (the tests run from the crate root).
fn asset(rel: &str) -> Vec<u8> {
    std::fs::read(format!("{}/web/{rel}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// A JSON `POST -> /v1/chat/completions`.
async fn chat(a: &Router, body: &Value) -> StatusCode {
    send(
        a,
        "POST",
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        Some(body),
    )
    .await
    .0
}

/// A JSON `POST -> /settings`.
async fn share(a: &Router, defaults: &Value) -> StatusCode {
    send(
        a,
        "POST",
        "/settings",
        &[("content-type", "application/json")],
        Some(&json!({"defaults": defaults})),
    )
    .await
    .0
}

// covers S21-R001
// covers S21-R002
// covers S21-R003
// covers S21-R004
// covers S21-R005
#[tokio::test(flavor = "multi_thread")]
async fn embedded_assets_are_served_byte_for_byte() {
    let a = router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    for (path, rel, ct, cache) in [
        ("/", "index.html", "text/html; charset=utf-8", None),
        (
            "/api-monitor",
            "monitor.html",
            "text/html; charset=utf-8",
            None,
        ),
        (
            "/web/app.css",
            "app.css",
            "text/css; charset=utf-8",
            Some("no-cache"),
        ),
        (
            "/web/app.js",
            "app.js",
            "text/javascript; charset=utf-8",
            Some("no-cache"),
        ),
        (
            "/web/components.css",
            "components.css",
            "text/css; charset=utf-8",
            Some("no-cache"),
        ),
        (
            "/web/monitor.js",
            "monitor.js",
            "text/javascript; charset=utf-8",
            Some("no-cache"),
        ),
        (
            "/web/sprite.svg",
            "sprite.svg",
            "image/svg+xml",
            Some("no-cache"),
        ),
        (
            "/web/tokens.css",
            "tokens.css",
            "text/css; charset=utf-8",
            Some("no-cache"),
        ),
        (
            "/fonts/outfit-latin-wght.woff2",
            "fonts/outfit-latin-wght.woff2",
            "font/woff2",
            Some("max-age=86400"),
        ),
        (
            "/fonts/outfit-latin-ext-wght.woff2",
            "fonts/outfit-latin-ext-wght.woff2",
            "font/woff2",
            Some("max-age=86400"),
        ),
    ] {
        let (st, hs, body) = send(&a, "GET", path, &[], None).await;
        assert_eq!(st, StatusCode::OK, "{path}");
        assert_eq!(
            hs.get("content-type").unwrap().to_str().unwrap(),
            ct,
            "{path}"
        );
        assert_eq!(
            hs.get("cache-control").map(|v| v.to_str().unwrap()),
            cache,
            "{path}"
        );
        assert_eq!(body, asset(rel), "{path}");
    }
}

// covers S21-R003
// covers S21-R004
#[tokio::test(flavor = "multi_thread")]
async fn only_the_listed_names_are_served_and_nothing_escapes_the_web_directory() {
    let a = router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    for path in [
        "/web/index.html",
        "/web/monitor.html",
        "/web/app",
        "/web/app.txt",
        "/web/monitor.css",
        "/web/../Cargo.toml",
        "/web/%2e%2e/Cargo.toml",
        "/web/..%2fCargo.toml",
        "/web/app.js/",
        "/web//app.js",
        "/web/",
        "/web/..",
        "/web",
        "/index.html",
        "/monitor.html",
        "/fonts/OFL.txt",
        "/fonts/../web/app.js",
        "/fonts/outfit-latin-wght.woff2/",
        "/fonts/app.js",
        "/fonts/",
        "/fonts",
    ] {
        let (st, _, _) = send(&a, "GET", path, &[], None).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{path}");
    }
}

// covers S21-R005
#[tokio::test(flavor = "multi_thread")]
async fn the_monitor_page_needs_server_api_monitor() {
    let off = router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default());
    let (st, _, b) = send(&off, "GET", "/api-monitor", &[], None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(value(&b)["error"]["type"], "not_found_error");
    // the records the page reads are one feature with it: with the key off there are none (S15-R007)
    let (st, _, _) = send(&off, "GET", "/api/requests", &[], None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let on = router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    let (st, _, b) = send(&on, "GET", "/api-monitor", &[], None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(b, asset("monitor.html"));
    let (st, _, b) = send(&on, "GET", "/api/requests", &[], None).await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
}

// covers S21-R007
// covers S21-R008
// covers S21-R009
#[tokio::test(flavor = "multi_thread")]
async fn settings_round_trip_validation_and_clearing() {
    let a = router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default());
    let (st, _, b) = send(&a, "GET", "/settings", &[], None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(value(&b), json!({"shared": false, "defaults": {}}));
    // the page's own save: the values it sends from the drawer
    let defaults = json!({"reasoning_effort": "medium", "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                          "seed": 7, "max_tokens": 64});
    let (st, _, b) = send(
        &a,
        "POST",
        "/settings",
        &[("content-type", "application/json")],
        Some(&json!({"defaults": defaults})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let v = value(&b);
    assert_eq!(v["shared"], true);
    assert_eq!(v["defaults"], defaults);
    let (_, _, b) = send(&a, "GET", "/settings", &[], None).await;
    assert_eq!(value(&b)["defaults"], defaults);
    // a bad value changes nothing and names the key
    for bad in [
        json!({"top_k": 0}),
        json!({"top_p": 5}),
        json!({"reasoning_effort": "max"}),
        json!({"temperature": "warm"}),
        json!({"experimental_speed_projection": 1}),
        json!({"nope": 1}),
    ] {
        let (st, _, b) = send(
            &a,
            "POST",
            "/settings",
            &[("content-type", "application/json")],
            Some(&json!({"defaults": bad})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{bad}");
        assert!(value(&b)["error"]["message"].is_string(), "{bad}");
        let (_, _, b) = send(&a, "GET", "/settings", &[], None).await;
        assert_eq!(value(&b)["defaults"], defaults, "{bad}");
    }
    // a body without `defaults` is refused (upstream's message)
    let (st, _, b) = send(
        &a,
        "POST",
        "/settings",
        &[("content-type", "application/json")],
        Some(&json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(
        value(&b)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("defaults")
    );
    // `null` (what the page sends when the switch goes off) clears
    let (st, _, b) = send(
        &a,
        "POST",
        "/settings",
        &[("content-type", "application/json")],
        Some(&json!({"defaults": null})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(value(&b), json!({"shared": false, "defaults": {}}));
}

// covers S21-R010
#[tokio::test(flavor = "multi_thread")]
async fn shared_settings_fill_the_request_fields_on_every_api() {
    use strata_server::engine::Engine;
    let e = Arc::new(MockEngine::new(&["ok"]).with_template(
        "E={{ reasoning_effort }};{% for m in messages %}{{ m.content }}{% endfor %}",
    ));
    let engine: Arc<dyn Engine> = e.clone();
    let a = router(
        engine,
        ServerConfig {
            sampling: SamplingDefaults {
                temperature: Some(0.7),
                top_p: Some(0.9),
                top_k: Some(10),
                ..Default::default()
            },
            ..ServerConfig::default()
        },
    );
    let shared = json!({"temperature": 0.3, "top_k": 5, "seed": 9, "max_tokens": 7,
                        "reasoning_effort": "medium"});
    assert_eq!(share(&a, &shared).await, StatusCode::OK);
    let last = || {
        let seen = e.seen.lock().unwrap();
        seen.last().expect("a generation").clone()
    };
    let prompt = |g: &strata_server::engine::GenRequest| e.tokenizer().decode(&g.ids).unwrap();

    // OpenAI Chat: the shared values win over the config; the request's own fields still win over the shared ones
    let body = json!({"messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(chat(&a, &body).await, StatusCode::OK);
    let g = last();
    assert!((g.sampling.temperature - 0.3).abs() < 1e-6);
    assert!(
        (g.sampling.top_p - 0.9).abs() < 1e-6,
        "no shared top_p: the config's"
    );
    assert_eq!(g.sampling.top_k, 5);
    assert_eq!(g.sampling.seed, 9);
    assert_eq!(g.max_new, 7);
    assert!(prompt(&g).contains("E=medium;"), "{}", prompt(&g));
    let mut own = body.clone();
    own["temperature"] = json!(0.1);
    own["max_tokens"] = json!(3);
    assert_eq!(chat(&a, &own).await, StatusCode::OK);
    let g = last();
    assert!((g.sampling.temperature - 0.1).abs() < 1e-6);
    assert_eq!(g.max_new, 3);
    assert_eq!(
        g.sampling.top_k, 5,
        "a field the request leaves out is shared"
    );

    // Anthropic Messages: the shared effort fills `output_config`, the way the page's setting reaches the template
    let anth = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let (st, _, b) = send(
        &a,
        "POST",
        "/v1/messages",
        &[("content-type", "application/json")],
        Some(&anth),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let g = last();
    assert_eq!(g.max_new, 7);
    assert!(prompt(&g).contains("E=medium;"), "{}", prompt(&g));

    // Responses: the shared max fills `max_output_tokens`
    let (st, _, b) = send(
        &a,
        "POST",
        "/v1/responses",
        &[("content-type", "application/json")],
        Some(&json!({"model": "m", "input": "hi"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert_eq!(last().max_new, 7);

    // clearing the shared settings brings the config's values back
    assert_eq!(share(&a, &Value::Null).await, StatusCode::OK);
    assert_eq!(chat(&a, &body).await, StatusCode::OK);
    let g = last();
    assert!((g.sampling.temperature - 0.7).abs() < 1e-6);
    assert_eq!(g.sampling.top_k, 10);
    assert!(g.max_new > 7, "the context's room, not the shared 7");
    assert!(prompt(&g).contains("E=;"), "{}", prompt(&g));
}

// covers S21-R008
// covers S12-R012
#[tokio::test(flavor = "multi_thread")]
async fn settings_post_is_own_page_protected() {
    let a = router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default());
    let set = json!({"defaults": {"temperature": 0.5}});
    // a foreign page is refused before anything is stored
    let (st, _, b) = send(
        &a,
        "POST",
        "/settings",
        &[
            ("host", "127.0.0.1:8095"),
            ("origin", "http://evil.example.com"),
        ],
        Some(&set),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{}", String::from_utf8_lossy(&b));
    let (_, _, b) = send(&a, "GET", "/settings", &[], None).await;
    assert_eq!(value(&b)["shared"], false);
    // a plain form POST (not JSON) is refused too
    let (st, _, _) = send(
        &a,
        "POST",
        "/settings",
        &[
            ("host", "127.0.0.1:8095"),
            ("origin", "http://127.0.0.1:8095"),
            ("content-type", "text/plain"),
        ],
        Some(&set),
    )
    .await;
    assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    // the server's own page (Origin equal to the Host it was reached on) passes
    let (st, _, _) = send(
        &a,
        "POST",
        "/settings",
        &[
            ("host", "127.0.0.1:8095"),
            ("origin", "http://127.0.0.1:8095"),
            ("content-type", "application/json"),
        ],
        Some(&set),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (_, _, b) = send(&a, "GET", "/settings", &[], None).await;
    assert_eq!(value(&b)["defaults"], json!({"temperature": 0.5}));
}

// covers S21-R006
#[tokio::test(flavor = "multi_thread")]
async fn settings_is_authorized_but_the_pages_are_not() {
    let keyed = router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            api_key: Some("k".into()),
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    let (st, _, _) = send(&keyed, "GET", "/settings", &[], None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _, _) = send(
        &keyed,
        "GET",
        "/settings",
        &[("authorization", "Bearer k")],
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    // the static pages need no key, as upstream
    for path in [
        "/",
        "/api-monitor",
        "/web/app.js",
        "/fonts/outfit-latin-wght.woff2",
    ] {
        let (st, _, _) = send(&keyed, "GET", path, &[], None).await;
        assert_eq!(st, StatusCode::OK, "{path}");
    }
}

// covers S21-R010
#[tokio::test(flavor = "multi_thread")]
async fn shared_defaults_fill_chat_requests_below_the_request_and_above_the_config() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    let a = router(
        e.clone(),
        ServerConfig {
            sampling: SamplingDefaults {
                temperature: Some(0.5),
                top_k: Some(3),
                ..Default::default()
            },
            ..ServerConfig::default()
        },
    );
    let ask = json!({"messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(chat(&a, &ask).await, StatusCode::OK);
    let s = e.seen.lock().unwrap().last().unwrap().sampling;
    assert!((s.temperature - 0.5).abs() < 1e-6 && s.top_k == 3);
    // "Use for other apps too": shared values replace the config's and add seed and max_tokens
    assert_eq!(
        share(
            &a,
            &json!({"temperature": 0.7, "top_k": 9, "seed": 7, "max_tokens": 64})
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(chat(&a, &ask).await, StatusCode::OK);
    let r = e.seen.lock().unwrap().last().unwrap().clone();
    assert!(
        (r.sampling.temperature - 0.7).abs() < 1e-6,
        "{:?}",
        r.sampling
    );
    assert!(
        r.sampling.top_k == 9 && r.sampling.seed == 7,
        "{:?}",
        r.sampling
    );
    assert_eq!(r.max_new, 64);
    // the request's own fields win
    let over = json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.2,
                      "top_k": 5, "seed": 11, "max_tokens": 8});
    assert_eq!(chat(&a, &over).await, StatusCode::OK);
    let r = e.seen.lock().unwrap().last().unwrap().clone();
    assert!(
        (r.sampling.temperature - 0.2).abs() < 1e-6
            && r.sampling.top_k == 5
            && r.sampling.seed == 11
            && r.max_new == 8
    );
    // clearing brings the config's defaults back
    assert_eq!(share(&a, &Value::Null).await, StatusCode::OK);
    assert_eq!(chat(&a, &ask).await, StatusCode::OK);
    let s = e.seen.lock().unwrap().last().unwrap().sampling;
    assert!((s.temperature - 0.5).abs() < 1e-6 && s.top_k == 3);
}

// covers S21-R013
#[tokio::test(flavor = "multi_thread")]
async fn fields_with_no_backend_are_ignored_not_refused() {
    let e = Arc::new(MockEngine::new(&["ok"]));
    let a = router(e.clone(), ServerConfig::default());
    // the page sends this when it has a speed-projection control vector; this server has none: accepted, ignored
    let body = json!({"messages": [{"role": "user", "content": "hi"}],
                      "experimental_speed_projection": true, "reasoning_budget_tokens": 128});
    assert_eq!(chat(&a, &body).await, StatusCode::OK);
    // the settings endpoint knows both keys too (stored and echoed, never merged into a request)
    assert_eq!(
        share(
            &a,
            &json!({"experimental_speed_projection": true, "reasoning_budget_tokens": 0})
        )
        .await,
        StatusCode::OK
    );
    let (_, _, b) = send(&a, "GET", "/settings", &[], None).await;
    assert_eq!(
        value(&b)["defaults"],
        json!({"experimental_speed_projection": true, "reasoning_budget_tokens": 0})
    );
    assert_eq!(chat(&a, &body).await, StatusCode::OK);
}

/// The `src`/`href` values of an HTML file, each with the tag it sits on (a plain scan: the files are fixed).
fn references(html: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for attr in ["src=\"", "href=\""] {
        let mut rest = html;
        while let Some(i) = rest.find(attr) {
            let tag = rest[..i].rfind('<').map_or("", |j| &rest[j + 1..i]);
            let tag = tag
                .split(|c: char| c.is_whitespace() || c == '>')
                .next()
                .unwrap_or("")
                .to_lowercase();
            let vs = i + attr.len();
            let Some(end) = rest[vs..].find('"') else {
                break;
            };
            out.push((tag, rest[vs..vs + end].to_owned()));
            rest = &rest[vs + end..];
        }
    }
    out
}

// covers S21-R012
#[tokio::test(flavor = "multi_thread")]
async fn the_pages_reference_only_same_origin_assets() {
    let a = router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            api_monitor: true,
            ..ServerConfig::default()
        },
    );
    for (page, rel) in [("/", "index.html"), ("/api-monitor", "monitor.html")] {
        let html = String::from_utf8(asset(rel)).unwrap();
        let refs = references(&html);
        assert!(!refs.is_empty(), "{page}");
        for (tag, reference) in refs {
            if reference.contains("://") || reference.starts_with("//") {
                // a plain navigation link (the project's home page): no asset may be external
                assert_eq!(tag, "a", "{page}: {reference}");
                continue;
            }
            let path = reference.split('#').next().unwrap_or("");
            let path = if path.starts_with('/') {
                path.to_owned()
            } else {
                format!("/{path}")
            };
            let (st, _, _) = send(&a, "GET", &path, &[], None).await;
            assert_eq!(st, StatusCode::OK, "{page} references {reference}");
        }
    }
}

// covers S21-R011
#[tokio::test(flavor = "multi_thread")]
async fn the_page_follows_the_host_guard() {
    let a = router(Arc::new(MockEngine::new(&["ok"])), ServerConfig::default());
    let (st, _, _) = send(&a, "GET", "/", &[("host", "127.0.0.1:8095")], None).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _, b) = send(&a, "GET", "/", &[("host", "evil.example.com")], None).await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert!(
        String::from_utf8_lossy(&b).contains("allowed_hosts"),
        "{}",
        String::from_utf8_lossy(&b)
    );
    // with a key the Host check is off (S12h); the page itself is still served without one
    let keyed = router(
        Arc::new(MockEngine::new(&["ok"])),
        ServerConfig {
            api_key: Some("k".into()),
            ..ServerConfig::default()
        },
    );
    let (st, _, _) = send(&keyed, "GET", "/", &[("host", "evil.example.com")], None).await;
    assert_eq!(st, StatusCode::OK);
}
