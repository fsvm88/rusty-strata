//! S14-R026: `strata bench --url` against a real `strata_server` router over a `MockEngine` on loopback. No model file
//! and no device is involved.
#![allow(missing_docs)]

use std::process::{Command, Output};
use std::sync::Arc;

use strata_server::engine::MockEngine;

/// A loopback server over a `MockEngine` that replies with `script` (cycling), optionally keyed.
fn serve_mock(script: &[&str], key: Option<&str>) -> String {
    let engine = Arc::new(MockEngine::new(script));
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

fn bench(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_strata"))
        .arg("bench")
        .args(args)
        .output()
        .unwrap()
}

// covers S14-R026
#[test]
fn bench_url_times_the_server_per_request_over_http() {
    let url = serve_mock(
        &["Strata answers this short fixed reply for the bench."],
        None,
    );
    let o = bench(&[
        "--url",
        &url,
        "--prompt-tokens",
        "24",
        "--gen",
        "4",
        "--reps",
        "2",
        "--output",
        "json",
    ]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["mode"], "url");
    assert_eq!(v["reps"], 2);
    // sequential requests on an idle server: every record is ours
    assert_eq!(v["attributed_reps"], 2, "{v}");
    assert!(v["kv_window"].is_null());
    for r in v["rep_details"].as_array().unwrap() {
        assert_eq!(r["attribution"], "ours", "{r}");
        assert!(r["prompt_tokens"].as_u64().unwrap() > 0, "{r}");
        assert!(r["output_tokens"].as_u64().unwrap() > 0, "{r}");
        assert!(r["client_ttft_s"].as_f64().is_some(), "{r}");
    }
    // the server's clock has whole-millisecond resolution and the mock answers in well under a millisecond, so the
    // rates may legitimately be null here (a zero TTFT has no rate); only the presence of the fields is checked
    assert!(v["ttft_s"].is_object(), "{v}");
    assert!(
        v.get("prefill_tok_s").is_some() && v.get("decode_tok_s").is_some(),
        "{v}"
    );
    let notes = v["notes"].as_array().unwrap();
    assert!(
        notes
            .iter()
            .any(|n| n.as_str().unwrap().starts_with("KV window: not reported")),
        "{notes:?}"
    );
    let human = bench(&[
        "--url",
        &url,
        "--prompt-tokens",
        "24",
        "--gen",
        "4",
        "--reps",
        "1",
    ]);
    assert_eq!(human.status.code(), Some(0));
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("over HTTP"), "{text}");
    assert!(text.contains("prefill"), "{text}");
}

// covers S14-R026
#[test]
fn bench_url_sends_the_key_and_a_wrong_key_is_one_plain_error() {
    let url = serve_mock(&["keyed reply"], Some("sk-bench-test-1234"));
    let o = bench(&[
        "--url", &url, "--gen", "2", "--reps", "1", "--output", "json",
    ]);
    assert_eq!(o.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(v["error"].as_str().unwrap().contains("HTTP 401"), "{v}");
    let o = bench(&[
        "--url",
        &url,
        "--api-key",
        "sk-bench-test-1234",
        "--gen",
        "2",
        "--reps",
        "1",
        "--output",
        "json",
    ]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
}

// covers S14-R026
#[test]
fn an_unreachable_server_is_one_sentence_and_exit_1() {
    // Port 1 is privileged: the sibling tests' servers (ephemeral ports, unprivileged) cannot take it, so the connect is
    // refused deterministically. (Binding port 0 and dropping the listener raced with them: the freed port could be
    // reused by another test's server, which answered 401.)
    let url = "http://127.0.0.1:1".to_string();
    let o = bench(&["--url", &url, "--reps", "1", "--output", "json"]);
    assert_eq!(o.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(v["error"].as_str().unwrap().contains("failed"), "{v}");
}

// covers S14-R026
#[test]
fn the_url_mode_arguments_are_checked_before_any_request() {
    let cases: [(&[&str], i32, &str); 5] = [
        (
            &["--url", "http://127.0.0.1:9", "--threads", "2"],
            2,
            "in-process engine",
        ),
        (
            &["--url", "http://127.0.0.1:9", "--device", "cpu"],
            2,
            "in-process engine",
        ),
        (&["--url", "ftp://127.0.0.1:9"], 2, "http:// or https://"),
        (&[], 2, "give --model PATH"),
        (&["--model", "m.gguf", "--api-key", "k"], 2, "--url mode"),
    ];
    for (args, code, want) in cases {
        let o = bench(args);
        assert_eq!(o.status.code(), Some(code), "{args:?}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains(want), "{args:?}: {err}");
    }
    // --model and --url are two modes
    let o = bench(&["--model", "m.gguf", "--url", "http://127.0.0.1:9"]);
    assert_eq!(o.status.code(), Some(2));
}
