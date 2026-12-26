//! S14: `strata serve` through the real binary (spec `ai-docs/specs/S14-cli.md`). The config-resolution table and the
//! startup path were only exercised by refusals (the MCP `strata_start` test uses a broken model); this starts a real
//! server on a free port with a tiny synthetic model and serves one chat request.
#![allow(missing_docs)]

// the tiny random Mixtral fixture from the shared test crate (`strata-testkit`)
use strata_testkit as common;

use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use strata_gguf::Value as GgufValue;

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    drop(l);
    port
}

/// The SPM vocabulary: `<unk>`, `<s>` (BOS), `</s>` (EOS), the pieces the prompt `ab` merges into, then filler
/// pieces up to the model's 96 embedding rows, so every id a greedy step can pick decodes to a non-empty token.
fn vocab() -> Vec<(String, i32, f32)> {
    let mut v = vec![
        ("<unk>".to_owned(), 2, 0.0),
        ("<s>".to_owned(), 3, 0.0),
        ("</s>".to_owned(), 3, 0.0),
        ("\u{2581}".to_owned(), 1, -1.0),
        ("a".to_owned(), 1, -10.0),
        ("b".to_owned(), 1, -10.0),
        ("\u{2581}a".to_owned(), 1, -2.0),
    ];
    for i in v.len()..common::N_VOCAB {
        v.push((format!("t{i}"), 1, -10.0));
    }
    v
}

/// Writes the tiny Mixtral with the SPM tokenizer and a template that renders the user's text, so `ab` encodes to
/// exactly BOS + `▁a` + `b` (all ids inside the model's 96 embedding rows).
fn fixture(dir: &Path) -> std::path::PathBuf {
    fixture_with(dir, Vec::new())
}

/// [`fixture`] with more metadata.
fn fixture_with(dir: &Path, more: Vec<(String, GgufValue)>) -> std::path::PathBuf {
    let v = vocab();
    let mut meta = vec![
        (
            "tokenizer.ggml.model".into(),
            GgufValue::Str("llama".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(
                v.iter()
                    .map(|(t, _, _)| GgufValue::Str(t.clone()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.scores".into(),
            GgufValue::Array(v.iter().map(|(_, _, s)| GgufValue::F32(*s)).collect()),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(v.iter().map(|(_, t, _)| GgufValue::I32(*t)).collect()),
        ),
        ("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(1)),
        ("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(2)),
        (
            "tokenizer.chat_template".into(),
            GgufValue::Str("{{ messages[0].content }}".into()),
        ),
    ];
    meta.extend(more);
    let bytes = common::tiny_mixtral_opts(
        11,
        &common::MixtralOpts {
            meta,
            ..common::MixtralOpts::default()
        },
    );
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("tiny-mixtral.gguf");
    std::fs::write(&path, bytes).unwrap();
    path
}

/// A serving child with its own temp root; dropped (killed) at the end of every test, including on panic.
struct Server {
    child: Child,
    port: u16,
    log: Arc<Mutex<String>>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    /// Spawns `strata serve` with the small model and waits for `/health` (up to 30 s). The port and context come from
    /// `--set` on purpose: that is the override path in `cmd::serve`, and it must reach the real server.
    fn start(root: &tempfile::TempDir, model: &Path) -> Self {
        let port = free_port();
        let args = [
            "serve".to_owned(),
            "--model".to_owned(),
            model.display().to_string(),
            "--name".to_owned(),
            "smoke".to_owned(),
            "--api-key".to_owned(),
            "secret".to_owned(),
            "--set".to_owned(),
            format!("server.port={port}"),
            "--set".to_owned(),
            "model.context=192".to_owned(),
        ];
        let mut server = Self::spawn(root, port, &args);
        server.wait_ready("smoke", 192);
        server
    }

    /// As [`Self::start`], with every setting from a config file (the other resolution path in `cmd::serve`).
    fn start_from_config(root: &tempfile::TempDir, config: &Path, port: u16) -> Self {
        let args = [
            "serve".to_owned(),
            "--config".to_owned(),
            config.display().to_string(),
        ];
        let mut server = Self::spawn(root, port, &args);
        server.wait_ready("cfg", 192);
        server
    }

    fn spawn(root: &tempfile::TempDir, port: u16, args: &[String]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_strata"))
            .args(args)
            .env("HOME", root.path().join("home"))
            .env("XDG_DATA_HOME", root.path().join("data"))
            .env("XDG_RUNTIME_DIR", root.path().join("run"))
            .env("XDG_CONFIG_HOME", root.path().join("config"))
            .env_remove("STRATA_API_KEY")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn strata serve");
        let stderr = child.stderr.take().expect("piped stderr");
        let log = Arc::new(Mutex::new(String::new()));
        let sink = Arc::clone(&log);
        std::thread::spawn(move || {
            let mut s = String::new();
            let _ = std::io::BufReader::new(stderr).read_to_string(&mut s);
            *sink.lock().unwrap() = s;
        });
        Self { child, port, log }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    fn wait_ready(&mut self, model: &str, context: u64) {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Ok(body) = get(&self.url("/health")) {
                let v: Value = serde_json::from_str(&body).expect("health is JSON");
                assert_eq!(v["service"], "strata", "{v}");
                assert_eq!(v["status"], "ok", "{v}");
                assert_eq!(v["model"], model, "{v}");
                assert_eq!(v["max_context"], context, "{v}");
                assert_eq!(v["api_key"], true, "{v}");
                return;
            }
            if let Ok(Some(status)) = &mut self.child.try_wait() {
                panic!(
                    "strata serve exited with {status}; stderr:\n{}",
                    self.log.lock().unwrap()
                );
            }
            assert!(
                Instant::now() < deadline,
                "the server did not answer /health; stderr:\n{}",
                self.log.lock().unwrap()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn get(url: &str) -> Result<String, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .into();
    let body = agent
        .get(url)
        .call()
        .map_err(|e| format!("GET {url}: {e}"))?
        .into_body();
    let mut text = String::new();
    body.into_reader()
        .read_to_string(&mut text)
        .map_err(|e| format!("GET {url}: {e}"))?;
    Ok(text)
}

fn get_auth(url: &str, key: &str) -> Result<(u16, String), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .into();
    let res = agent
        .get(url)
        .header("authorization", format!("Bearer {key}"))
        .call();
    match res {
        Ok(res) => {
            let status = res.status().as_u16();
            let mut text = String::new();
            res.into_body()
                .into_reader()
                .read_to_string(&mut text)
                .map_err(|e| format!("GET {url}: {e}"))?;
            Ok((status, text))
        }
        Err(ureq::Error::StatusCode(code)) => Ok((code, String::new())),
        Err(e) => Err(format!("GET {url}: {e}")),
    }
}

fn chat(port: u16, model: &str) -> Value {
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .into();
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 1,
        "temperature": 0,
    });
    let res = agent
        .post(&url)
        .header("content-type", "application/json")
        .header("authorization", "Bearer secret")
        .send(body.to_string())
        .expect("chat request");
    let mut text = String::new();
    res.into_body()
        .into_reader()
        .read_to_string(&mut text)
        .expect("chat body");
    serde_json::from_str(&text).expect("chat answer is JSON")
}

// covers S14 (serve startup, config overrides, auth and one chat round trip)
#[test]
fn serve_starts_from_overrides_and_answers_an_authenticated_request() {
    let root = tempfile::tempdir().unwrap();
    let model = fixture(&root.path().join("models"));
    let server = Server::start(&root, &model);

    // no key: 401; the key: the model list
    let (code, _) = get_auth(&server.url("/v1/models"), "wrong").unwrap();
    assert_eq!(code, 401, "a wrong key is refused");
    let (code, body) = get_auth(&server.url("/v1/models"), "secret").unwrap();
    assert_eq!(code, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][0]["id"], "smoke", "{v}");

    let answer = chat(server.port, "smoke");
    let choices = answer["choices"].as_array().expect("choices");
    assert_eq!(choices.len(), 1, "{answer}");
    let content = answer["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("a message with string content: {answer}"));
    assert!(!content.is_empty(), "the generated token decodes: {answer}");
    assert_eq!(answer["model"], "smoke", "{answer}");
    assert!(
        answer["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 1,
        "{answer}"
    );
}

// covers S13-R009: the served model file's own sampling values are the defaults, below the configuration
#[test]
fn serve_takes_the_sampling_values_of_the_model_file() {
    let root = tempfile::tempdir().unwrap();
    let model = fixture_with(
        &root.path().join("models"),
        vec![
            ("general.sampling.temp".into(), GgufValue::F32(1.0)),
            ("general.sampling.min_p".into(), GgufValue::F32(0.005)),
            ("general.sampling.top_k".into(), GgufValue::I32(0)),
        ],
    );
    let params = |server: &Server| -> Value {
        let (code, body) = get_auth(&server.url("/props"), "secret").unwrap();
        assert_eq!(code, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        v["default_generation_settings"]["params"].clone()
    };
    let p = params(&Server::start(&root, &model));
    // the file's top_k is none a request could ask for: the built-in one stays, and requests are answered
    assert_eq!(
        (&p["temperature"], &p["min_p"], &p["top_k"]),
        (&json!(1.0), &json!(0.005), &json!(20)),
        "{p}"
    );

    let port = free_port();
    let config = root.path().join("greedy.toml");
    std::fs::write(
        &config,
        format!(
            "[model]\npath = {:?}\ncontext = 192\nname = \"cfg\"\n\n[server]\nport = {port}\napi_key = \"secret\"\n\n[sampling]\ntemperature = 0.0\n",
            model.display().to_string()
        ),
    )
    .unwrap();
    let p = params(&Server::start_from_config(&root, &config, port));
    assert_eq!(
        (&p["temperature"], &p["min_p"]),
        (&json!(0.0), &json!(0.005)),
        "{p}"
    );
}

// covers S13-R002 (the config file path of the resolution table)
#[test]
fn serve_reads_the_model_port_key_and_context_from_a_config_file() {
    let root = tempfile::tempdir().unwrap();
    let model = fixture(&root.path().join("models"));
    let port = free_port();
    let config = root.path().join("strata.toml");
    std::fs::write(
        &config,
        format!(
            "[model]\npath = {:?}\ncontext = 192\nname = \"cfg\"\n\n[server]\nport = {port}\napi_key = \"secret\"\n",
            model.display().to_string()
        ),
    )
    .unwrap();
    let server = Server::start_from_config(&root, &config, port);
    let (code, body) = get_auth(&server.url("/v1/models"), "secret").unwrap();
    assert_eq!(code, 200, "{body}");
    let answer = chat(server.port, "cfg");
    assert_eq!(answer["model"], "cfg", "{answer}");
}

// A smoke check that the process is reachable through a plain TCP connect before the HTTP probes: a bind failure is
// the one startup error that would otherwise look like a slow load.
#[test]
fn the_free_port_is_not_left_bound_by_the_probe() {
    let port = free_port();
    assert!(TcpStream::connect(("127.0.0.1", port)).is_err());
}

/// Kills the launched server's recorded pid if a test panics before `launch --stop`.
struct StopOnDrop {
    dir: std::path::PathBuf,
    port: u16,
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        let path = self.dir.join(format!("launch-{}.json", self.port));
        if let Ok(text) = std::fs::read_to_string(path)
            && let Ok(v) = serde_json::from_str::<Value>(&text)
            && let Some(pid) = v["pid"].as_u64()
        {
            // the workspace forbids `unsafe` in tests: use the standard `kill` utility for the cleanup
            let _ = Command::new("kill").arg("-9").arg(pid.to_string()).status();
        }
    }
}

fn strata(args: &[&str], root: &tempfile::TempDir) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_strata"))
        .args(args)
        .env("HOME", root.path().join("home"))
        .env("XDG_DATA_HOME", root.path().join("data"))
        .env("XDG_RUNTIME_DIR", root.path().join("run"))
        .env("XDG_CONFIG_HOME", root.path().join("config"))
        .env_remove("STRATA_API_KEY")
        .output()
        .expect("run strata")
}

// covers S14-R002/R003 (launch, status and stop through the real binary)
#[test]
fn launch_records_status_and_stop_stops_the_server() {
    let root = tempfile::tempdir().unwrap();
    let model = fixture(&root.path().join("models"));
    let port = free_port();
    let dir = root.path().join("state");
    let dir_text = dir.display().to_string();
    let port_text = port.to_string();
    let _guard = StopOnDrop {
        dir: dir.clone(),
        port,
    };
    let started = strata(
        &[
            "launch",
            "--model",
            &model.display().to_string(),
            "--port",
            &port_text,
            "--access",
            "local",
            "--no-api-key",
            "--state-dir",
            &dir_text,
            "--output",
            "json",
        ],
        &root,
    );
    assert!(
        started.status.success(),
        "launch failed: {}\n{}",
        String::from_utf8_lossy(&started.stdout),
        String::from_utf8_lossy(&started.stderr)
    );
    let v: Value = serde_json::from_slice(&started.stdout).expect("launch JSON");
    assert_eq!(v["ok"], true, "{v}");
    assert_eq!(v["url"], format!("http://127.0.0.1:{port}"), "{v}");
    assert!(v["pid"].as_u64().is_some(), "{v}");
    let health: Value =
        serde_json::from_str(&get(&format!("http://127.0.0.1:{port}/health")).unwrap())
            .expect("health JSON");
    assert_eq!(health["service"], "strata", "{health}");

    let status = strata(
        &[
            "launch",
            "--status",
            "--state-dir",
            &dir_text,
            "--output",
            "json",
        ],
        &root,
    );
    assert!(status.status.success());
    let v: Value = serde_json::from_slice(&status.stdout).expect("status JSON");
    assert_eq!(v["running"], true, "{v}");
    assert_eq!(v["servers"][0]["port"], port, "{v}");
    assert!(v["servers"][0]["model"].as_str().is_some(), "{v}");

    let stopped = strata(
        &[
            "launch",
            "--stop",
            "--port",
            &port_text,
            "--state-dir",
            &dir_text,
            "--output",
            "json",
        ],
        &root,
    );
    assert!(
        stopped.status.success(),
        "stop failed: {}",
        String::from_utf8_lossy(&stopped.stderr)
    );
    let v: Value = serde_json::from_slice(&stopped.stdout).expect("stop JSON");
    assert_eq!(v["stopped"][0], port, "{v}");
    // the server is gone
    let deadline = Instant::now() + Duration::from_secs(20);
    while TcpStream::connect(("127.0.0.1", port)).is_ok() {
        assert!(
            Instant::now() < deadline,
            "the launched server did not stop"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

// covers S14-R002
#[test]
fn a_serving_child_owns_its_listening_port() {
    let root = tempfile::tempdir().unwrap();
    let model = fixture(&root.path().join("models"));
    let s = Server::start(&root, &model);
    let pid = s.child.id();
    assert!(
        strata_cli::launch::child_listens_on(pid, s.port),
        "the serving child must own the listening socket on its port"
    );
    assert!(
        !strata_cli::launch::child_listens_on(pid, free_port()),
        "an unrelated port is not owned"
    );
}

// covers S14-R002
#[test]
fn a_squatter_during_the_model_load_does_not_make_launch_report_early_success() {
    let root = tempfile::tempdir().unwrap();
    let model = fixture(&root.path().join("models"));
    let port = free_port();
    let dir = root.path().join("state");
    let dir_text = dir.display().to_string();
    let port_text = port.to_string();
    let _guard = StopOnDrop {
        dir: dir.clone(),
        port,
    };
    // The hook runs inside the serve child before the model loads. It binds the launch port and answers `/health`
    // like a Strata server for three seconds: the old readiness loop reported success immediately and handed the user
    // an API key and URL for this process; the ownership check waits for the child's own listener.
    let hook = root.path().join("squat.sh");
    let script = r#"#!/bin/sh
python3 - <<'PY'
import socket, time
port = PORT
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", port))
s.listen(8)
s.settimeout(0.1)
body = b'{"service":"strata"}'
end = time.time() + 3
while time.time() < end:
    try:
        c, _ = s.accept()
    except socket.timeout:
        continue
    try:
        c.recv(4096)
        c.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: "
                  + str(len(body)).encode() + b"\r\nconnection: close\r\n\r\n" + body)
    finally:
        c.close()
PY
"#
    .replace("PORT", &port.to_string());
    std::fs::write(&hook, script).unwrap();
    let cfg = root.path().join("squat.toml");
    std::fs::write(
        &cfg,
        format!(
            "[lifecycle]\nbefore_load = [\"sh\", \"{}\"]\n",
            hook.display()
        ),
    )
    .unwrap();
    let t0 = Instant::now();
    let started = strata(
        &[
            "launch",
            "--model",
            &model.display().to_string(),
            "--port",
            &port_text,
            "--access",
            "local",
            "--no-api-key",
            "--state-dir",
            &dir_text,
            "--config",
            &cfg.display().to_string(),
            "--output",
            "json",
        ],
        &root,
    );
    let elapsed = t0.elapsed();
    assert!(
        started.status.success(),
        "launch failed: {}\n{}",
        String::from_utf8_lossy(&started.stdout),
        String::from_utf8_lossy(&started.stderr)
    );
    assert!(
        elapsed >= Duration::from_secs(2),
        "launch reported success while the hook still held the port: {elapsed:?}"
    );
    let v: Value = serde_json::from_slice(&started.stdout).expect("launch JSON");
    assert_eq!(v["ok"], true, "{v}");
    let health: Value =
        serde_json::from_str(&get(&format!("http://127.0.0.1:{port}/health")).unwrap())
            .expect("health JSON");
    assert_eq!(health["service"], "strata", "{health}");
}
