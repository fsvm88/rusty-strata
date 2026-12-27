//! S12h: Host/Origin/CORS protection.
#![allow(missing_docs)]

use std::collections::HashSet;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::security::{
    allowed_hosts_of, host_allowed, host_name, host_names_for, origin_allowed, origin_listed,
    own_page_origin,
};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

fn set(a: &[&str]) -> HashSet<String> {
    a.iter().map(|s| (*s).to_owned()).collect()
}

fn local() -> HashSet<String> {
    set(&["localhost", "127.0.0.1", "::1"])
}

// covers S12h-R001
#[test]
fn host_names_are_normalised() {
    assert_eq!(host_name("Example.COM:8080"), "example.com");
    assert_eq!(host_name("localhost"), "localhost");
    assert_eq!(host_name("[::1]:8095"), "::1");
    assert_eq!(host_name("[::1]"), "::1");
    assert_eq!(host_name("strata.example.com."), "strata.example.com");
    for bad in ["", "a:b", "[::1", "[::1]x", "a b", "evil.com/x", "a:"] {
        assert_eq!(host_name(bad), "", "{bad:?}");
    }
}

// covers S12h-R002
#[test]
fn allowed_hosts_entries() {
    assert_eq!(allowed_hosts_of(&[], "").unwrap(), Vec::<String>::new());
    assert_eq!(
        allowed_hosts_of(&["Strata.Example.com".into()], "").unwrap(),
        ["strata.example.com"]
    );
    assert_eq!(
        allowed_hosts_of(
            &[
                "https://a.example.com:8443/x".into(),
                ".example.org".into(),
                "*".into()
            ],
            "box, nas.lan "
        )
        .unwrap(),
        ["a.example.com", ".example.org", "*", "box", "nas.lan"]
    );
    assert_eq!(
        allowed_hosts_of(&["a".into(), "a".into()], "a").unwrap(),
        ["a"]
    );
    for bad in ["bad name", "http://", "a b.example"] {
        assert!(allowed_hosts_of(&[bad.into()], "").is_err(), "{bad}");
    }
}

// covers S12h-R003
#[test]
fn names_follow_the_bind_address() {
    let lan = vec!["192.168.1.20".to_owned()];
    assert_eq!(
        host_names_for("127.0.0.1", &[], &[], Some("pc"), &lan),
        local()
    );
    assert_eq!(
        host_names_for("localhost", &[], &[], Some("pc"), &lan),
        local()
    );
    let open = host_names_for("0.0.0.0", &[], &[], Some("pc"), &lan);
    for n in ["pc", "pc.local", "192.168.1.20", "host.docker.internal"] {
        assert!(open.contains(n), "{n}");
    }
    assert!(!open.contains("0.0.0.0"));
    assert!(host_names_for("10.0.0.7", &[], &[], Some("pc"), &lan).contains("10.0.0.7"));
    let n = host_names_for(
        "127.0.0.1",
        &["strata.example.com".into(), "*".into()],
        &["https://chat.example.net".into()],
        None,
        &[],
    );
    assert!(n.contains("strata.example.com") && n.contains("chat.example.net") && !n.contains("*"));
}

// covers S12h-R004
#[test]
fn host_check() {
    let names = &local() | &set(&["box", ".example.org"]);
    for h in [
        "localhost:8095",
        "LOCALHOST",
        "127.0.0.1:1",
        "[::1]:8095",
        "192.168.1.20:8095",
        "[fe80::1]",
        "app.localhost:8095",
        "",
        "box:8095",
        "a.example.org",
        "example.org:443",
    ] {
        assert!(host_allowed(Some(h), &names, false), "{h}");
    }
    assert!(host_allowed(None, &names, false));
    for h in [
        "evil.example.com",
        "evil.example.com:8095",
        "localhost.evil.com",
        "127.0.0.1.nip.io",
        "box.evil.com",
        "xexample.org",
        "bad host",
        "a:b:c:d:e:f:g:h:i",
    ] {
        assert!(!host_allowed(Some(h), &names, false), "{h}");
    }
    assert!(host_allowed(Some("evil.example.com"), &local(), true));
}

// covers S12h-R005
#[test]
fn origin_check() {
    let names = &local() | &set(&["box"]);
    let chat = vec!["https://chat.example.com".to_owned()];
    for o in [
        "http://127.0.0.1:8095",
        "http://localhost:3000",
        "http://[::1]:3000/",
        "https://box",
        "https://chat.example.com",
        "chrome-extension://abcdef",
        "moz-extension://1234-5678",
        "app://.",
    ] {
        assert!(
            origin_allowed(o, Some("127.0.0.1:8095"), &names, &chat),
            "{o}"
        );
    }
    assert!(
        origin_allowed(
            "http://192.168.1.20:8095",
            Some("192.168.1.20:8095"),
            &names,
            &[]
        ),
        "own page by LAN IP"
    );
    assert!(origin_allowed(
        "https://any.example.com",
        Some("x"),
        &names,
        &["*".to_owned()]
    ));
    for o in [
        "http://evil.example.com",
        "http://1.2.3.4",
        "http://192.168.1.99:8095",
        "null",
        "",
        "http://localhost.evil.com",
        "https://box.evil.com",
        "://x",
    ] {
        assert!(
            !origin_allowed(o, Some("127.0.0.1:8095"), &names, &chat),
            "{o:?}"
        );
    }
}

// covers S12h-R005
// covers S12g-R020
#[test]
fn a_listed_origin_counts_with_a_slash_or_blanks_around_it() {
    let origin = "https://chat.example.com";
    for entry in [
        origin,
        "https://chat.example.com/",
        " https://chat.example.com ",
    ] {
        let list = [entry.to_owned()];
        assert!(origin_listed(origin, &list), "{entry:?}");
        assert!(
            origin_allowed(origin, Some("x"), &local(), &list),
            "{entry:?}"
        );
        assert!(own_page_origin(Some(origin), Some("x"), &list), "{entry:?}");
        let names = host_names_for("127.0.0.1", &[], &list, None, &[]);
        assert!(names.contains("chat.example.com"), "{entry:?}: {names:?}");
    }
    let list = ["https://chat.example.com/".to_owned(), "*".to_owned()];
    // another scheme or host is another origin, and `*` is no origin here: each list decides what it means
    for other in ["http://chat.example.com", "https://chat.example.co", "*x"] {
        assert!(!origin_listed(other, &list), "{other}");
    }
    assert!(!own_page_origin(
        Some("https://evil.example.com"),
        Some("x"),
        &list
    ));
}

fn app(cfg: ServerConfig) -> Router {
    router(Arc::new(MockEngine::new(&["</think>ok"])), cfg)
}

async fn send(
    a: &Router,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> (StatusCode, axum::http::HeaderMap, String) {
    let mut r = Request::builder().method(method).uri(path);
    for (k, v) in headers {
        r = r.header(*k, *v);
    }
    let res = a
        .clone()
        .oneshot(
            r.body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, h) = (res.status(), res.headers().clone());
    (
        st,
        h,
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap(),
    )
}

fn chat() -> Value {
    json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64})
}

const JSON: (&str, &str) = ("content-type", "application/json");

// covers S12h-R006
#[tokio::test(flavor = "multi_thread")]
async fn a_wrong_key_is_refused_before_the_body_is_read() {
    let a = app(ServerConfig {
        api_key: Some("right".into()),
        ..ServerConfig::default()
    });
    // a body that never yields: if the key were checked only inside the handler, axum's `Bytes` extractor would wait
    // for it forever (and an attacker could pin 512 MiB or a worker per request without a key)
    let body = Body::from_stream(tokio_stream::pending::<Result<Vec<u8>, std::io::Error>>());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(JSON.0, JSON.1)
        .header("authorization", "Bearer wrong")
        .body(body)
        .unwrap();
    let res = tokio::time::timeout(std::time::Duration::from_secs(2), a.clone().oneshot(req))
        .await
        .expect("the guard must answer without reading the body")
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    // the public health route still answers without a key
    let (st, _, body) = send(&a, "GET", "/health", &[], None).await;
    assert_eq!(st, StatusCode::OK, "{body}");
}

// covers S12h-R006
#[tokio::test(flavor = "multi_thread")]
async fn a_rebinding_host_is_refused_everywhere_unless_allowed_or_keyed() {
    let a = app(ServerConfig::default());
    for (m, p) in [
        ("GET", "/status"),
        ("GET", "/metrics"),
        ("GET", "/health"),
        ("POST", "/v1/chat/completions"),
        ("OPTIONS", "/v1/models"),
    ] {
        let (st, _, b) = send(&a, m, p, &[("host", "evil.example.com:8080"), JSON], None).await;
        assert_eq!(st, StatusCode::FORBIDDEN, "{m} {p}");
        if m != "OPTIONS" {
            let v: Value = serde_json::from_str(&b).unwrap();
            assert_eq!(v["error"]["type"], "forbidden");
            assert!(
                v["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("allowed_hosts")
                    && b.contains("api_key"),
                "{b}"
            );
        }
    }
    for h in [
        "127.0.0.1:8080",
        "localhost:8080",
        "[::1]:8080",
        "192.168.1.20:8080",
    ] {
        assert_eq!(
            send(&a, "GET", "/status", &[("host", h)], None).await.0,
            StatusCode::OK,
            "{h}"
        );
    }
    assert_eq!(
        send(&a, "GET", "/health", &[], None).await.0,
        StatusCode::OK,
        "no Host header"
    );
    let a = app(ServerConfig {
        allowed_hosts: vec!["strata.example.com".into(), ".home.arpa".into()],
        ..ServerConfig::default()
    });
    assert_eq!(
        send(
            &a,
            "GET",
            "/status",
            &[("host", "strata.example.com")],
            None
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        send(
            &a,
            "GET",
            "/status",
            &[("host", "nas.home.arpa:8095")],
            None
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        send(&a, "GET", "/status", &[("host", "evil.example.com")], None)
            .await
            .0,
        StatusCode::FORBIDDEN
    );
    let a = app(ServerConfig {
        allowed_hosts: vec!["*".into()],
        ..ServerConfig::default()
    });
    assert_eq!(
        send(&a, "GET", "/status", &[("host", "evil.example.com")], None)
            .await
            .0,
        StatusCode::OK
    );
    // trusted origins' hosts are allowed names
    let a = app(ServerConfig {
        trusted_origins: vec!["https://strata.example.com".into()],
        ..ServerConfig::default()
    });
    assert_eq!(
        send(
            &a,
            "GET",
            "/status",
            &[("host", "strata.example.com")],
            None
        )
        .await
        .0,
        StatusCode::OK
    );
    // with a key the Host check is off and the key decides
    let a = app(ServerConfig {
        api_key: Some("s3cret".into()),
        ..ServerConfig::default()
    });
    let tunnel = ("host", "random-words.trycloudflare.com");
    assert_eq!(
        send(&a, "GET", "/status", &[tunnel], None).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        send(
            &a,
            "GET",
            "/status",
            &[tunnel, ("authorization", "Bearer s3cret")],
            None
        )
        .await
        .0,
        StatusCode::OK
    );
}

// covers S12h-R006
// covers S12-R011
#[tokio::test(flavor = "multi_thread")]
async fn cross_site_pages_cannot_use_a_keyless_server() {
    let a = app(ServerConfig::default());
    // curl / SDKs: no Origin, any content type
    for ct in [Some("application/json"), Some("text/plain"), None] {
        let h: Vec<(&str, &str)> = ct.map(|c| ("content-type", c)).into_iter().collect();
        assert_eq!(
            send(&a, "POST", "/v1/chat/completions", &h, Some(&chat()))
                .await
                .0,
            StatusCode::OK,
            "{ct:?}"
        );
    }
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ] {
        for ct in ["text/plain", "application/json"] {
            let (st, _, b) = send(
                &a,
                "POST",
                path,
                &[("content-type", ct), ("origin", "http://evil.example.com")],
                Some(&chat()),
            )
            .await;
            assert_eq!(st, StatusCode::FORBIDDEN, "{path} {ct}");
            assert!(
                b.contains("api_key") && b.contains("evil.example.com"),
                "{b}"
            );
        }
    }
    assert_eq!(
        send(
            &a,
            "POST",
            "/v1/chat/completions",
            &[("content-type", "text/plain"), ("origin", "null")],
            Some(&chat())
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
    for o in [
        "http://127.0.0.1:8080",
        "http://localhost:3000",
        "chrome-extension://abcdef",
    ] {
        assert_eq!(
            send(
                &a,
                "POST",
                "/v1/chat/completions",
                &[JSON, ("origin", o), ("host", "127.0.0.1:8080")],
                Some(&chat())
            )
            .await
            .0,
            StatusCode::OK,
            "{o}"
        );
    }
    // a page sends JSON; text/plain from a page is the cross-site simple-request shape
    assert_eq!(
        send(
            &a,
            "POST",
            "/v1/chat/completions",
            &[
                ("content-type", "text/plain"),
                ("origin", "http://127.0.0.1:8080"),
                ("host", "127.0.0.1:8080")
            ],
            Some(&chat())
        )
        .await
        .0,
        StatusCode::UNSUPPORTED_MEDIA_TYPE
    );
    let a = app(ServerConfig {
        cors_origins: vec!["https://chat.example.com".into()],
        trusted_origins: vec!["https://strata.example.com".into()],
        allowed_hosts: vec!["webui.lan".into()],
        ..ServerConfig::default()
    });
    for o in [
        "https://chat.example.com",
        "https://strata.example.com",
        "http://webui.lan:3000",
    ] {
        assert_eq!(
            send(
                &a,
                "POST",
                "/v1/chat/completions",
                &[JSON, ("origin", o)],
                Some(&chat())
            )
            .await
            .0,
            StatusCode::OK,
            "{o}"
        );
    }
    // with a key the key decides
    let a = app(ServerConfig {
        api_key: Some("s3cret".into()),
        ..ServerConfig::default()
    });
    let h = [
        ("content-type", "text/plain"),
        ("origin", "http://evil.example.com"),
    ];
    assert_eq!(
        send(&a, "POST", "/v1/chat/completions", &h, Some(&chat()))
            .await
            .0,
        StatusCode::UNAUTHORIZED
    );
    let mut h2 = h.to_vec();
    h2.push(("authorization", "Bearer s3cret"));
    assert_eq!(
        send(&a, "POST", "/v1/chat/completions", &h2, Some(&chat()))
            .await
            .0,
        StatusCode::OK
    );
}

// covers S12h-R007
#[tokio::test(flavor = "multi_thread")]
async fn control_endpoints_need_json_from_the_own_page() {
    let a = app(ServerConfig::default());
    for path in ["/unload", "/load", "/v1/unload", "/v1/load"] {
        let form = [("content-type", "application/x-www-form-urlencoded")];
        assert_eq!(
            send(&a, "POST", path, &form, None).await.0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "{path}"
        );
        assert_eq!(
            send(&a, "POST", path, &[], None).await.0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "{path} no type"
        );
        assert_eq!(
            send(
                &a,
                "POST",
                path,
                &[JSON, ("origin", "http://evil.example.com")],
                Some(&json!({}))
            )
            .await
            .0,
            StatusCode::FORBIDDEN,
            "{path}"
        );
    }
    assert_eq!(
        send(&a, "POST", "/unload", &[JSON], Some(&json!({})))
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        send(
            &a,
            "POST",
            "/load",
            &[
                JSON,
                ("origin", "http://127.0.0.1:8080"),
                ("host", "127.0.0.1:8080")
            ],
            Some(&json!({}))
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        send(
            &a,
            "POST",
            "/unload",
            &[JSON, ("host", "rebind.example.com")],
            Some(&json!({}))
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
    // a key does not excuse a form post
    let k = app(ServerConfig {
        api_key: Some("k".into()),
        ..ServerConfig::default()
    });
    assert_eq!(
        send(
            &k,
            "POST",
            "/unload",
            &[
                ("authorization", "Bearer k"),
                ("content-type", "text/plain")
            ],
            None
        )
        .await
        .0,
        StatusCode::UNSUPPORTED_MEDIA_TYPE
    );
}

// covers S12h-R008
// covers S12-R013
#[tokio::test(flavor = "multi_thread")]
async fn cors_headers_for_listed_origins_only() {
    let a = app(ServerConfig {
        cors_origins: vec!["https://chat.example.com".into()],
        ..ServerConfig::default()
    });
    let (st, h, b) = send(
        &a,
        "OPTIONS",
        "/v1/chat/completions",
        &[
            ("origin", "https://chat.example.com"),
            ("access-control-request-headers", "authorization, x-custom"),
        ],
        None,
    )
    .await;
    assert_eq!((st, b.as_str()), (StatusCode::NO_CONTENT, ""));
    assert_eq!(h["access-control-allow-origin"], "https://chat.example.com");
    assert_eq!(h["access-control-allow-methods"], "GET, POST, OPTIONS");
    assert_eq!(h["access-control-allow-headers"], "authorization, x-custom");
    assert_eq!(h["access-control-max-age"], "600");
    let (_, h, _) = send(
        &a,
        "OPTIONS",
        "/v1/models",
        &[("origin", "https://chat.example.com")],
        None,
    )
    .await;
    assert!(
        h["access-control-allow-headers"]
            .to_str()
            .unwrap()
            .contains("anthropic-version")
    );
    // an unlisted origin gets no CORS headers (and cannot use the API)
    let (st, h, _) = send(
        &a,
        "OPTIONS",
        "/v1/models",
        &[("origin", "http://evil.example.com")],
        None,
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    assert!(h.get("access-control-allow-origin").is_none());
    // actual responses carry the origin and Vary
    let (st, h, _) = send(
        &a,
        "POST",
        "/v1/chat/completions",
        &[JSON, ("origin", "https://chat.example.com")],
        Some(&chat()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h["access-control-allow-origin"], "https://chat.example.com");
    assert_eq!(h["vary"], "Origin");
    // not outside /v1
    let (_, h, _) = send(
        &a,
        "GET",
        "/health",
        &[("origin", "https://chat.example.com")],
        None,
    )
    .await;
    assert!(h.get("access-control-allow-origin").is_none());
    let w = app(ServerConfig {
        cors_origins: vec!["*".into()],
        ..ServerConfig::default()
    });
    let (_, h, _) = send(
        &w,
        "GET",
        "/v1/models",
        &[("origin", "https://anything.example")],
        None,
    )
    .await;
    assert_eq!(h["access-control-allow-origin"], "https://anything.example");
}

// covers S12-R012
#[tokio::test(flavor = "multi_thread")]
async fn control_endpoints_only_answer_their_own_page() {
    let a = app(ServerConfig::default());
    // another site's page is refused on every control path, with a JSON body, before anything is done
    for path in [
        "/load",
        "/unload",
        "/v1/load",
        "/v1/unload",
        "/config",
        "/slots/0?action=erase",
    ] {
        let (st, _, body) = send(
            &a,
            "POST",
            path,
            &[
                JSON,
                ("host", "127.0.0.1:8080"),
                ("origin", "http://evil.example.com"),
            ],
            Some(&json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN, "{path}: {body}");
    }
    // the server's own page (Origin equal to the Host it was reached on) is allowed
    let (st, _, body) = send(
        &a,
        "POST",
        "/unload",
        &[
            JSON,
            ("host", "127.0.0.1:8080"),
            ("origin", "http://127.0.0.1:8080"),
        ],
        Some(&json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    // S12h-R005 is looser than strict same-origin: a loopback origin on another port passes as well (recorded here so
    // a change to that rule is a visible decision)
    let (st, _, body) = send(
        &a,
        "POST",
        "/unload",
        &[
            JSON,
            ("host", "127.0.0.1:8080"),
            ("origin", "http://localhost:3000"),
        ],
        Some(&json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    // with an api key the origin rule is not applied (the key is the protection), so a key-holder's page passes
    let k = app(ServerConfig {
        api_key: Some("k".into()),
        ..ServerConfig::default()
    });
    let (st, _, body) = send(
        &k,
        "POST",
        "/unload",
        &[
            JSON,
            ("authorization", "Bearer k"),
            ("origin", "http://evil.example.com"),
        ],
        Some(&json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
}

// covers S12h-R005
#[tokio::test(flavor = "multi_thread")]
async fn an_empty_api_key_authorizes_nothing() {
    let a = app(ServerConfig {
        api_key: Some(String::new()),
        ..ServerConfig::default()
    });
    for headers in [
        vec![],
        vec![("x-api-key", "")],
        vec![("authorization", "Bearer ")],
    ] {
        let (st, _, body) = send(
            &a,
            "POST",
            "/v1/chat/completions",
            &[vec![JSON], headers].concat(),
            Some(&chat()),
        )
        .await;
        assert_eq!(
            st,
            StatusCode::UNAUTHORIZED,
            "an empty key must not match an empty header: {body}"
        );
    }
}

// covers S12h-R010
#[tokio::test(flavor = "multi_thread")]
async fn bodies_past_the_old_two_mib_default_are_read() {
    let a = app(ServerConfig::default());
    // 3 MiB of prompt: the mock's 4096-token context refuses it (400), but only after the body was read; the old
    // implicit limit answered 413 before any handler ran
    let big =
        json!({"messages": [{"role": "user", "content": "a".repeat(3 << 20)}], "max_tokens": 8});
    let (st, _, body) = send(&a, "POST", "/v1/chat/completions", &[JSON], Some(&big)).await;
    assert_ne!(st, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
    assert_eq!(strata_server::MAX_BODY_BYTES, 512 * 1024 * 1024);
}
