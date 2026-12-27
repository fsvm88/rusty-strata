//! S14-R016..R018: `strata monitor`. The seven views on fixture snapshots (the plain renderer the once mode uses and
//! one ratatui draw through `TestBackend`), a live `--once` run against the mock server (including the 401 path), and
//! the argument contract through the real binary.
#![allow(missing_docs)]

use std::sync::Arc;

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::text::Text;
use ratatui::widgets::Paragraph;
use serde_json::json;
use strata_cli::monitor::{Snapshot, View, render, render_text, snapshot_from};

/// A snapshot with every endpoint present, as the server serves them.
fn fixture() -> Snapshot {
    snapshot_from(
        json!({
            "engine": {"model": "Qwen3.6", "max_context": 65536},
            "live": {"state": "generating", "running": 1, "queued": 0, "prompt_tokens": 12, "generated": 34,
                     "prompt_read": 300, "tok_s": 21.5, "prefill_tok_s_mean": 44.0},
            "totals": {"requests": 7, "prompt_tokens": 1200, "output_tokens": 340, "reused": 659,
                       "prompt_ms": 41000, "decode_ms": 16000, "drafts_offered": 0, "drafts_accepted": 0},
            "requests": [
                {"id": 12, "path": "/v1/chat/completions", "state": "completed", "prompt_tokens": 18,
                 "output_tokens": 64, "finish": "stop", "ttft_ms": 220, "decode_ms": 3000,
                 "wallclock_s": 3.4, "decode_tok_s": 21.3},
            ],
        }),
        json!({"busy": true, "queued": 0, "state": "generating", "activity": {"in_flight": 1, "requests": 8},
               "elapsed_s": 1.5, "tokens_per_s": 19.9}),
        Some(json!([
            {"id": 12, "path": "/v1/chat/completions", "state": "completed", "queue_s": 0.001, "wallclock_s": 3.4,
             "http_status": 200, "usage": {"prompt_tokens": 18, "completion_tokens": 64}},
        ])),
        Some(json!([{"id": 0, "state": "idle", "model": "Qwen3.6", "context": 65536}])),
        Some(
            "# HELP strata:requests_total Requests\nstrata:requests_total 7\nvllm:prompt_tokens_total 1200\n"
                .to_string(),
        ),
    )
}

// covers S14-R016
#[test]
fn the_seven_views_render_their_fields_from_a_snapshot() {
    let snap = fixture();
    let url = "http://127.0.0.1:8080";
    // 1 Overview
    let t = render_text(View::Overview, &snap, url, false, 1);
    assert!(
        t.starts_with("strata monitor - Overview (http://127.0.0.1:8080)"),
        "{t}"
    );
    assert!(t.contains("model        Qwen3.6"), "{t}");
    assert!(t.contains("context      65536 tokens"), "{t}");
    assert!(t.contains("requests     7"), "{t}");
    assert!(t.contains("reused       659 prompt tokens"), "{t}");
    // 2 Live
    let t = render_text(View::Live, &snap, url, false, 1);
    assert!(t.contains("running      1   queued 0"), "{t}");
    assert!(
        t.contains("tok/s        live 21.5   prefill mean 44.0"),
        "{t}"
    );
    assert!(
        t.contains("in flight    1 (requests 8, state generating)"),
        "{t}"
    );
    assert!(t.contains("elapsed 1.5 s"), "{t}");
    // 3 Requests: a table with the ring's row
    let t = render_text(View::Requests, &snap, url, false, 1);
    assert!(t.contains("/v1/chat/completions"), "{t}");
    assert!(t.contains("220ms"), "{t}");
    assert!(t.contains("21.3"), "{t}");
    // 4 Records: the row, and the note when the endpoint is off
    let t = render_text(View::Records, &snap, url, false, 1);
    assert!(t.contains("completed"), "{t}");
    assert!(t.contains("200"), "{t}");
    assert!(t.contains("18"), "{t}");
    let off = snapshot_from(snap.metrics.clone(), snap.status.clone(), None, None, None);
    let t = render_text(View::Records, &off, url, false, 1);
    assert!(t.contains("server.api_monitor=true"), "{t}");
    // 5 Slots
    let t = render_text(View::Slots, &snap, url, false, 1);
    assert!(t.contains("Qwen3.6"), "{t}");
    assert!(t.contains("65536"), "{t}");
    // 6 Metrics: comments dropped, values kept
    let t = render_text(View::Metrics, &snap, url, false, 1);
    assert!(t.contains("strata:requests_total 7"), "{t}");
    assert!(t.contains("vllm:prompt_tokens_total 1200"), "{t}");
    assert!(!t.contains("# HELP"), "{t}");
    // 7 Server: the URL, the key presence and the key map; never the key
    let t = render_text(View::Server, &snap, url, true, 2);
    assert!(t.contains("url          http://127.0.0.1:8080"), "{t}");
    assert!(t.contains("api key      presented (not shown)"), "{t}");
    assert!(t.contains("refresh      every 2 s"), "{t}");
    assert!(t.contains("q quit  1-7/Tab view"), "{t}");
    let t = render_text(View::Server, &snap, url, false, 1);
    assert!(t.contains("api key      none"), "{t}");
    // the ratatui path the TUI draws: the same lines through a paragraph and a test backend
    let mut term = Terminal::new(TestBackend::new(80, 20)).unwrap();
    term.draw(|f| {
        f.render_widget(
            Paragraph::new(Text::from(render(View::Overview, &snap, url, false, 1))),
            f.area(),
        );
    })
    .unwrap();
    let drawn: String = term
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(
        drawn.contains("model"),
        "the ratatui draw shows the lines: {drawn}"
    );
    assert!(drawn.contains("Qwen3.6"), "{drawn}");
    // the view keys
    assert_eq!(View::ALL.len(), 7);
    assert_eq!(View::Overview.next(), View::Live);
    assert_eq!(View::Overview.previous(), View::Server);
    assert_eq!(View::parse(3).unwrap(), View::Requests);
    assert!(View::parse(0).unwrap_err().contains("views 1 to 7"));
    assert!(View::parse(8).unwrap_err().contains("views 1 to 7"));
}

/// The mock server of the CLI tests (a real `strata_server` router over a `MockEngine`).
fn serve_mock(key: Option<&str>) -> String {
    let engine = Arc::new(strata_server::engine::MockEngine::new(&[]));
    let app = strata_server::router(
        engine,
        strata_server::ServerConfig {
            api_key: key.map(str::to_owned),
            ..strata_server::ServerConfig::default()
        },
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let l = tokio::net::TcpListener::from_std(listener).unwrap();
                let _ = strata_server::serve(l, app).await;
            });
    });
    url
}

fn run_monitor(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_strata"))
        .arg("monitor")
        .args(args)
        .output()
        .unwrap()
}

// covers S14-R017
#[test]
fn a_once_run_prints_a_snapshot_from_the_mock_server() {
    let url = serve_mock(None);
    // the default view (Overview) on a live server
    let out = run_monitor(&["--url", &url, "--once"]);
    assert!(out.status.success(), "{:?}", out);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("strata monitor - Overview"), "{text}");
    assert!(text.contains("model"), "{text}");
    assert!(text.contains("context"), "{text}");
    // the Prometheus view: the parsed families of the live server
    let out = run_monitor(&["--url", &url, "--once", "--view", "6"]);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("strata:") || text.contains("vllm:"), "{text}");
    // the records view on a server with the monitor off says so instead of failing
    let out = run_monitor(&["--url", &url, "--once", "--view", "4"]);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("server.api_monitor=true"), "{text}");
    // --output json is one object
    let out = run_monitor(&["--url", &url, "--once", "--output", "json"]);
    assert!(out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(v["metrics"]["engine"]["model"].is_string());
    assert!(v["status"]["state"].is_string());
    // --host/--port assemble the same URL
    let port = url.rsplit(':').next().unwrap();
    let out = run_monitor(&["--host", "127.0.0.1", "--port", port, "--once"]);
    assert!(out.status.success(), "{:?}", out);
    // a server with a key: the wrong key is a 401 and exit 1, the right one succeeds
    let url = serve_mock(Some("sk-test-key-1234"));
    let out = run_monitor(&["--url", &url, "--once", "--api-key", "wrong"]);
    assert!(!out.status.success());
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("401"), "{err}");
    let out = run_monitor(&["--url", &url, "--once", "--api-key", "sk-test-key-1234"]);
    assert!(out.status.success(), "{:?}", out);
    // an unreachable server is one plain sentence and exit 1
    let out = run_monitor(&["--url", "http://127.0.0.1:1", "--once"]);
    assert!(!out.status.success());
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(
        err.contains("GET http://127.0.0.1:1/metrics failed"),
        "{err}"
    );
}

// covers S14-R018
#[test]
fn the_monitor_arguments_are_checked() {
    let out = run_monitor(&["--view", "9", "--once"]);
    assert_eq!(out.status.code(), Some(2), "{:?}", out);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("views 1 to 7"), "{err}");
    let out = run_monitor(&["--interval", "0", "--once"]);
    assert_eq!(out.status.code(), Some(2), "{:?}", out);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("at least once per second"), "{err}");
    let out = run_monitor(&["--output", "xml", "--once"]);
    assert_eq!(out.status.code(), Some(2), "{:?}", out);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("--output must be human or json"), "{err}");
}
