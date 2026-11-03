//! S23-R007, S23-R008: the request span wraps the request's events, the http debug event exists, and nothing at
//! trace level carries prompt text, answers or keys. One test: the subscriber is global (generation runs on workers).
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

// covers S23-R007
// covers S23-R008
// covers S23-R009
#[tokio::test(flavor = "multi_thread")]
async fn request_span_http_event_and_privacy_at_trace_level() {
    let sink = Sink::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(sink.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .finish();
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let app = router(
        Arc::new(MockEngine::new(&["</think>the secret answer"])),
        ServerConfig {
            api_key: Some("sk-very-secret-key".into()),
            ..ServerConfig::default()
        },
    );
    let res = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("authorization", "Bearer sk-very-secret-key")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "my private question"}],
                           "tools": [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let _ = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    for secret in [
        "sk-very-secret-key",
        "my private question",
        "the secret answer",
    ] {
        assert!(!text.contains(secret), "{secret} leaked:\n{text}");
    }
    // S23-R008: the finish event is inside the request span, with the id recorded on it
    let finished = text
        .lines()
        .find(|l| l.contains("request finished"))
        .unwrap_or_else(|| panic!("no finish line:\n{text}"));
    assert!(
        finished.contains("request{path=\"/v1/chat/completions\" model=mock-model request_id=1}"),
        "{finished}"
    );
    // S23-R007: one http event with the status
    assert!(
        text.lines().any(|l| l.contains("strata::http")
            && l.contains("http request")
            && l.contains("status=200")
            && l.contains("path=\"/v1/chat/completions\"")),
        "{text}"
    );
}
