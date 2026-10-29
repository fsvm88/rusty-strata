//! S12f / S10-R006: POST /slots/0?action=save|restore.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::slots::filename_problem;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn call(
    a: &Router,
    path: &str,
    headers: &[(&str, &str)],
    body: &Value,
) -> (StatusCode, Value) {
    let mut r = Request::post(path);
    for (k, v) in headers {
        r = r.header(*k, *v);
    }
    let res = a
        .clone()
        .oneshot(r.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let st = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (st, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn post(a: &Router, path: &str, body: &Value) -> (StatusCode, Value) {
    call(a, path, &[("content-type", "application/json")], body).await
}

fn setup(dir: Option<&std::path::Path>) -> (Router, Arc<MockEngine>) {
    let e = Arc::new(MockEngine::new(&["</think>ok"]));
    let a = router(
        e.clone(),
        ServerConfig {
            slot_save_path: dir.map(std::path::Path::to_path_buf),
            ..ServerConfig::default()
        },
    );
    (a, e)
}

async fn chat(a: &Router) {
    let (st, _) = post(
        a,
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "hello"}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
}

// covers S12f-R001
#[tokio::test(flavor = "multi_thread")]
async fn disabled_without_a_save_path_and_validated_before_anything_happens() {
    let (a, _) = setup(None);
    let (st, b) = post(&a, "/slots/0?action=save", &json!({"filename": "a.bin"})).await;
    assert_eq!(st, StatusCode::NOT_IMPLEMENTED, "{b}");
    assert!(
        b["error"]["message"]
            .as_str()
            .unwrap()
            .contains("slot_save_path")
    );
    let d = tempfile::tempdir().unwrap();
    let (a, _) = setup(Some(d.path()));
    assert_eq!(
        post(&a, "/slots/1?action=save", &json!({"filename": "a.bin"}))
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        post(&a, "/slots/0?action=wipe", &json!({"filename": "a.bin"}))
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        post(&a, "/slots/0", &json!({"filename": "a.bin"})).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        post(
            &a,
            "/slots/0?action=restore",
            &json!({"filename": "never.bin"})
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 0);
}

// covers S12f-R002
#[test]
fn file_names_cannot_leave_the_directory() {
    for bad in [
        "../x.bin",
        "/etc/passwd",
        "a/b.bin",
        "",
        ".",
        "..",
        "x\ny.bin",
        "D:escape.bin",
        "C:\\x.bin",
        "a.bin:stream",
        "NUL",
        "nul.txt",
        "CON.bin",
        "com1.x",
        "LPT9",
        "a.bin.",
        "a.bin ",
        ".hidden",
        ".a.bin.tmp",
        "x\x7fy",
        "a*b",
        "a?b",
        "a\"b",
        "a<b",
        "a>b",
        "a|b",
    ] {
        assert!(filename_problem(bad).is_some(), "{bad:?}");
    }
    assert!(filename_problem(&"x".repeat(201)).is_some());
    for good in [
        "a.bin",
        "chat-2026-10-03.bin",
        "a.bin.tmp",
        "consul.bin",
        "nullable",
        "caf\u{e9}.bin",
        "\u{4f1a}\u{8bdd}.bin",
        &"x".repeat(200),
    ] {
        assert_eq!(filename_problem(good), None, "{good}");
    }
}

// covers S12f-R002
#[tokio::test(flavor = "multi_thread")]
async fn bad_file_names_over_http_are_400_and_write_nothing() {
    let d = tempfile::tempdir().unwrap();
    let (a, _) = setup(Some(d.path()));
    chat(&a).await;
    for bad in [
        json!("../x.bin"),
        json!("a/b"),
        json!(""),
        json!(null),
        json!(5),
        json!(["a"]),
        json!(".hidden"),
    ] {
        let (st, b) = post(&a, "/slots/0?action=save", &json!({"filename": bad})).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{bad}: {b}");
    }
    assert_eq!(
        post(&a, "/slots/0?action=save", &json!({})).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 0);
}

// covers S12f-R001
// covers S12f-R003
#[tokio::test(flavor = "multi_thread")]
async fn save_and_restore_answer_like_llama_server() {
    let d = tempfile::tempdir().unwrap();
    let (a, _) = setup(Some(d.path()));
    // nothing to save before any request
    let (st, b) = post(&a, "/slots/0?action=save", &json!({"filename": "a.bin"})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{b}");
    chat(&a).await;
    let (st, b) = post(&a, "/slots/0?action=save", &json!({"filename": "a.bin"})).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    assert_eq!(
        (b["id_slot"].clone(), b["filename"].clone()),
        (json!(0), json!("a.bin"))
    );
    assert!(b["n_saved"].as_u64().unwrap() > 0 && b["n_written"].as_u64().unwrap() > 0);
    assert!(b["timings"]["save_ms"].is_number());
    let f = d.path().join("a.bin");
    assert!(f.is_file());
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::metadata(&f).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(
        std::fs::read_dir(d.path()).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp"))
    );
    let (st, r) = post(&a, "/slots/0?action=restore", &json!({"filename": "a.bin"})).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    assert_eq!(r["n_restored"], b["n_saved"]);
    assert_eq!(r["n_read"], b["n_written"]);
    assert!(r["timings"]["restore_ms"].is_number());
}

// covers S12f-R003
#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_file_is_a_400_with_a_reason_not_a_success() {
    let d = tempfile::tempdir().unwrap();
    let (a, _) = setup(Some(d.path()));
    chat(&a).await;
    post(&a, "/slots/0?action=save", &json!({"filename": "c.bin"})).await;
    std::fs::write(d.path().join("c.bin"), b"garbage").unwrap();
    let (st, b) = post(&a, "/slots/0?action=restore", &json!({"filename": "c.bin"})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{b}");
    assert!(
        b["error"]["message"]
            .as_str()
            .unwrap()
            .contains("fingerprint"),
        "{b}"
    );
    // a link is never followed
    std::os::unix::fs::symlink("/etc/hostname", d.path().join("link.bin")).unwrap();
    let (st, _) = post(
        &a,
        "/slots/0?action=restore",
        &json!({"filename": "link.bin"}),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

// covers S12f-R004
#[tokio::test(flavor = "multi_thread")]
async fn foreign_pages_and_forms_never_reach_the_engine() {
    let d = tempfile::tempdir().unwrap();
    let (a, _) = setup(Some(d.path()));
    chat(&a).await;
    for action in ["save", "restore"] {
        let path = format!("/slots/0?action={action}");
        let body = json!({"filename": "x.bin"});
        let (st, _) = call(
            &a,
            &path,
            &[
                ("content-type", "application/json"),
                ("origin", "http://evil.example.com"),
            ],
            &body,
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN, "{path}");
        assert_eq!(
            call(&a, &path, &[("content-type", "text/plain")], &body)
                .await
                .0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        assert_eq!(
            call(
                &a,
                &path,
                &[("content-type", "application/x-www-form-urlencoded")],
                &body
            )
            .await
            .0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        assert_eq!(
            call(
                &a,
                &path,
                &[
                    ("content-type", "application/json"),
                    ("host", "rebind.example.com")
                ],
                &body
            )
            .await
            .0,
            StatusCode::FORBIDDEN
        );
    }
    assert!(!d.path().join("x.bin").exists());
}
