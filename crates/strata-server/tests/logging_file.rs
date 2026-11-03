//! S23-R004: JSON format and the rotated file sink. One test: the subscriber is global (generation runs on workers).
#![allow(missing_docs)]

use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;
use serde_json::{Value, json};
use strata_server::engine::MockEngine;
use strata_server::logging::{LogConfig, LogFormat, init};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

// covers S23-R004
#[tokio::test(flavor = "multi_thread")]
async fn json_lines_with_request_id_reach_the_file() {
    let d = tempfile::tempdir().unwrap();
    let guard = init(&LogConfig {
        level: Some("info".into()),
        format: LogFormat::Json,
        file: Some(d.path().join("logs/strata.log")),
    });
    let app = router(
        Arc::new(MockEngine::new(&["</think>fine"])),
        ServerConfig::default(),
    );
    let _ = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "my private question"}]})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    drop(guard); // flushes the non-blocking writer
    let files: Vec<_> = std::fs::read_dir(d.path().join("logs")).unwrap().collect();
    assert_eq!(files.len(), 1);
    let path = files[0].as_ref().unwrap().path();
    assert!(
        path.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("strata.log."),
        "{path:?}"
    );
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(!text.contains("my private question"), "{text}");
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{l}: {e}")))
        .collect();
    assert!(!lines.is_empty());
    assert!(
        lines
            .iter()
            .any(|l| l["fields"]["request_id"] == 1 && l["fields"]["message"] == "request started"),
        "{text}"
    );
}
