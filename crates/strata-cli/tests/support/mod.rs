//! Shared fixture for the S14 command tests: a tiny random `qwen35moe` GGUF that the reference CPU engine loads and
//! generates from, built by the engine's own hermetic fixture writer (`strata-testkit`, `tiny_model_bytes`).
#![allow(dead_code, missing_docs)]

pub use strata_testkit as engine_fixture;

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value};

/// A GPT-2 style tokenizer with 96 tokens and a chat template.
fn tokenizer() -> Vec<(&'static str, Value)> {
    // the 96 printable ASCII bytes, in the byte-level mapping the tokenizer uses, so ASCII text encodes
    let tokens = (32..32 + engine_fixture::N_VOCAB as u8)
        .map(|b| Value::Str(strata_tok::byte_to_char(b).to_string()))
        .collect();
    vec![
        ("tokenizer.ggml.model", Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Value::Str("qwen2".into())),
        ("tokenizer.ggml.tokens", Value::Array(tokens)),
        ("tokenizer.ggml.merges", Value::Array(Vec::new())),
        (
            "tokenizer.chat_template",
            Value::Str(strata_server::engine::MOCK_TEMPLATE.into()),
        ),
    ]
}

/// Writes a tiny `nemochonk` into `dir` as `name`: with matrices in `Q8_0`, which the matvec offloads take, or all in `F32`,
/// which they refuse before they open a device (S27-R009).
pub fn tiny_nemochonk(dir: &std::path::Path, name: &str, quantised: bool) -> PathBuf {
    let bytes = if quantised {
        engine_fixture::tiny_nemochonk_mxfp4_with(5, &tokenizer())
    } else {
        engine_fixture::tiny_nemochonk_with(5, &tokenizer())
    };
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// Writes the tiny model (Q8_0 weights, a GPT-2 style tokenizer with 96 tokens) into `dir` as `name`.
pub fn tiny_model(dir: &std::path::Path, name: &str, seed: u64) -> PathBuf {
    let mut meta = vec![
        ("context_length", Value::U32(256)),
        (
            "rope.dimension_sections",
            Value::Array([1, 1, 1, 1].iter().map(|&s| Value::I32(s)).collect()),
        ),
    ];
    meta.extend(tokenizer());
    let bytes = engine_fixture::tiny_model_with(seed, &meta);
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// A loopback server over a `MockEngine` that replies with `script` (cycling), optionally keyed.
pub fn serve_mock(script: &[&str], key: Option<&str>) -> String {
    let engine = std::sync::Arc::new(strata_server::engine::MockEngine::new(script));
    let app = strata_server::router(
        engine,
        strata_server::ServerConfig {
            api_key: key.map(str::to_owned),
            ..strata_server::ServerConfig::default()
        },
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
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

/// Serves `body` on 127.0.0.1 for every request until the test process exits.
pub fn serve_http(body: Vec<u8>) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/m.gguf", l.local_addr().unwrap());
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { return };
            let mut r = BufReader::new(s.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
            }
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            let _ = s.write_all(&body);
        }
    });
    url
}

/// A metadata-only `qwen35moe` file with one small tensor, for launch-plan tests that never load its weights.
pub fn tiny_metadata_model(dir: &std::path::Path) -> PathBuf {
    let meta = vec![
        (
            "general.architecture".to_owned(),
            Value::Str("qwen35moe".into()),
        ),
        ("general.name".to_owned(), Value::Str("tiny".into())),
    ];
    let ts = vec![TensorSpec {
        name: "a".into(),
        dims: vec![32],
        ty: GgmlType::F32,
        data: vec![0; 128],
    }];
    let p = dir.join("tiny.gguf");
    std::fs::write(&p, write_gguf(&meta, &ts, 32)).unwrap();
    p
}

/// What one run of the `strata` binary printed and returned.
pub struct Run {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Runs the built `strata` binary with its home, data, config and runtime directories under `home`, and with every
/// `STRATA_*` variable removed from its environment, so no test reads the developer's models, config or state. A child
/// that is still running after 60 s is killed and the test fails. `LLVM_PROFILE_FILE` and the rest of the environment
/// are inherited unchanged.
pub fn strata_in(home: &std::path::Path, args: &[&str]) -> Run {
    strata_with(home, args, &[])
}

/// [`strata_in`] with the environment variables `env` besides.
pub fn strata_with(home: &std::path::Path, args: &[&str], env: &[(&str, &str)]) -> Run {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_strata"));
    cmd.args(args)
        .env("HOME", home)
        .env("XDG_DATA_HOME", home.join("data"))
        .env("XDG_CONFIG_HOME", home.join("cfg"))
        .env("XDG_RUNTIME_DIR", home.join("run"))
        .envs(env.iter().copied())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, _) in std::env::vars() {
        if k.starts_with("STRATA_") {
            cmd.env_remove(k);
        }
    }
    let mut child = cmd.spawn().expect("spawn strata");
    let mut out = child.stdout.take().unwrap();
    let mut err = child.stderr.take().unwrap();
    let t_out = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = out.read_to_string(&mut s);
        s
    });
    let t_err = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = err.read_to_string(&mut s);
        s
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let status = loop {
        if let Some(st) = child.try_wait().expect("wait strata") {
            break st;
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("strata {args:?} still running after 60 s");
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    Run {
        code: status.code().unwrap_or(-1),
        stdout: t_out.join().unwrap(),
        stderr: t_err.join().unwrap(),
    }
}
