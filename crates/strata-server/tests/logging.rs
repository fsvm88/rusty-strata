//! S15-R006: one start and one finish line per request, correlated by id, with nothing secret in them.
#![allow(missing_docs)]

use std::io;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::Request;
use serde_json::json;
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Vec<u8>>>);

impl io::Write for Sink {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Sink {
    type Writer = Sink;
    fn make_writer(&'a self) -> Sink {
        self.clone()
    }
}

// covers S15-R006
#[tokio::test(flavor = "multi_thread")]
async fn requests_are_logged_by_id_without_prompts_or_keys() {
    let sink = Sink::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(sink.clone())
        .with_ansi(false)
        .finish();
    // generation runs on worker threads, so the subscriber must be global (this file holds a single test)
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let e = Arc::new(MockEngine::new(&["</think>fine"]));
    e.panic_on_next();
    let app = router(
        e,
        ServerConfig {
            api_key: Some("sk-very-secret-key".into()),
            ..ServerConfig::default()
        },
    );
    for _ in 0..2 {
        let _ = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer sk-very-secret-key")
                    .body(Body::from(
                        json!({"messages": [{"role": "user", "content": "my private question"}]})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
    }
    // the worker logs after the response is built: give it a moment
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    assert!(!text.contains("sk-very-secret-key"), "{text}");
    assert!(!text.contains("my private question"), "{text}");
    let lines: Vec<&str> = text.lines().collect();
    let started = lines
        .iter()
        .filter(|l| l.contains("request started"))
        .count();
    let finished = lines
        .iter()
        .filter(|l| l.contains("request finished"))
        .count();
    let failed = lines
        .iter()
        .filter(|l| l.contains("request failed"))
        .count();
    assert_eq!((started, finished, failed), (2, 1, 1), "{text}");
    assert!(lines.iter().any(|l| l.contains("request_id=1")), "{text}");
}
