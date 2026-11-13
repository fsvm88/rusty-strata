//! `strata models list|catalog|pull` and `strata doctor` through the real binary (spec S14-R010, S14-R013, S16-R004):
//! argument and error paths, the output shapes, and the default directories. Synthetic fixtures and loopback only.
#![allow(missing_docs)]

mod support;

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};

use strata_config::Config;
use support::strata_in;

/// A throwaway home: `data/`, `cfg/` and `run/` under it are the XDG directories the binary is pointed at.
fn home() -> tempfile::TempDir {
    let h = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(h.path().join("data")).unwrap();
    h
}

/// Serves `body` on 127.0.0.1 for every request until the test process exits.
fn serve_forever(body: Vec<u8>) -> String {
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

/// A port nothing listens on: bound, then released.
fn closed_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

fn path_arg(p: &Path) -> String {
    p.to_str().unwrap().to_owned()
}

// covers S14-R010
#[test]
fn models_list_finds_the_model_in_an_install_dir_in_both_outputs() {
    let h = home();
    let install = h.path().join("install");
    std::fs::create_dir_all(&install).unwrap();
    let model = support::tiny_model(&install, "tiny.gguf", 3);
    let size = std::fs::metadata(&model).unwrap().len();

    let r = strata_in(
        h.path(),
        &["models", "list", "--install-dir", &path_arg(&install)],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stdout.contains("tiny"), "{}", r.stdout);
    assert!(r.stdout.contains("tiny.gguf"), "{}", r.stdout);

    let r = strata_in(
        h.path(),
        &[
            "models",
            "list",
            "--install-dir",
            &path_arg(&install),
            "--output",
            "json",
        ],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    let v: serde_json::Value = serde_json::from_str(r.stdout.trim()).unwrap();
    assert_eq!(v["ok"], true);
    let models = v["models"].as_array().unwrap();
    assert_eq!(models.len(), 1, "{v}");
    assert_eq!(models[0]["path"], path_arg(&model).as_str());
    assert_eq!(models[0]["size_bytes"], size);
}

// covers S14-R010
#[test]
fn models_list_searches_extra_dirs_and_says_so_when_nothing_is_found() {
    let h = home();
    let extra = h.path().join("extra");
    std::fs::create_dir_all(&extra).unwrap();
    support::tiny_model(&extra, "extra-model.gguf", 4);

    // no install dir: the data directory's models folder (empty here), then `--dir`
    let r = strata_in(h.path(), &["models", "list", "--dir", &path_arg(&extra)]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stdout.contains("extra-model"), "{}", r.stdout);

    let r = strata_in(h.path(), &["models", "list"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(
        r.stdout,
        "No models found. Put a .gguf file in the models folder or pass --dir.\n"
    );
    let r = strata_in(h.path(), &["models", "list", "--output", "json"]);
    assert_eq!(r.stdout.trim(), r#"{"ok":true,"models":[]}"#);
    let r = strata_in(h.path(), &["models", "list", "--output", "xml"]);
    assert_eq!(r.code, 2);
    assert!(
        r.stderr.contains("error: --output must be human or json"),
        "{}",
        r.stderr
    );
}

// covers S16-R006
#[test]
fn models_catalog_prints_one_row_per_entry_with_the_placeholders() {
    let h = home();
    let cat = h.path().join("catalog.toml");
    std::fs::write(
        &cat,
        r#"
[[model]]
name = "tiny"
url = "https://example.org/tiny.gguf"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
size_bytes = 1048576
license = "Apache-2.0"
license_url = "https://www.apache.org/licenses/LICENSE-2.0"
arch = "qwen35moe"

[[model]]
name = "Other"
url = "https://example.org/other.gguf"
file = "other-q4.gguf"
"#,
    )
    .unwrap();
    let r = strata_in(
        h.path(),
        &["models", "catalog", "--catalog", &path_arg(&cat)],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    let rows: Vec<&str> = r.stdout.lines().collect();
    assert_eq!(
        rows,
        [
            format!(
                "{:<28} {:<10} {:>9}  {}",
                "tiny", "qwen35moe", "1 MiB", "Apache-2.0"
            ),
            format!(
                "{:<28} {:<10} {:>9}  {}",
                "Other", "-", "-", "license not stated"
            ),
        ]
    );

    let r = strata_in(
        h.path(),
        &[
            "models",
            "catalog",
            "--catalog",
            &path_arg(&cat),
            "--output",
            "json",
        ],
    );
    let v: serde_json::Value = serde_json::from_str(r.stdout.trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["models"].as_array().unwrap().len(), 2);
    assert_eq!(v["models"][1]["name"], "Other");

    // an explicit catalog that does not exist is a usage error (exit 2), a default one is simply empty
    let missing = h.path().join("nope.toml");
    let r = strata_in(
        h.path(),
        &["models", "catalog", "--catalog", &path_arg(&missing)],
    );
    assert_eq!(r.code, 2, "{}", r.stdout);
    assert!(r.stderr.contains("nope.toml"), "{}", r.stderr);
    let r = strata_in(h.path(), &["models", "catalog", "--output", "xml"]);
    assert_eq!(r.code, 2);
    assert!(r.stderr.contains("--output must be human or json"));
}

// covers S16-R004
#[test]
fn models_pull_refuses_bad_targets_before_any_download() {
    let h = home();
    let dir = h.path().join("dl");
    let empty_cat = h.path().join("empty.toml");
    std::fs::write(&empty_cat, "").unwrap();
    let one_cat = h.path().join("one.toml");
    std::fs::write(
        &one_cat,
        "[[model]]\nname = \"tiny\"\nurl = \"https://example.org/tiny.gguf\"\n\n[[model]]\nname = \"Other\"\nurl = \"https://example.org/other.gguf\"\n",
    )
    .unwrap();
    let dir_s = path_arg(&dir);

    // a name neither a catalog entry nor an address: the empty catalog is said so
    let r = strata_in(
        h.path(),
        &["models", "pull", "nope", "--catalog", &path_arg(&empty_cat)],
    );
    assert_eq!(r.code, 2);
    assert!(
        r.stderr
            .contains("\"nope\" is not an address and not in the catalog (the catalog is empty)"),
        "{}",
        r.stderr
    );

    // a non-empty catalog lists its names instead
    let r = strata_in(
        h.path(),
        &["models", "pull", "nope", "--catalog", &path_arg(&one_cat)],
    );
    assert_eq!(r.code, 2);
    assert!(
        r.stderr.contains("not in the catalog (tiny, Other)"),
        "{}",
        r.stderr
    );

    // plain http is allowed only to this computer: a usage error, nothing created
    let r = strata_in(
        h.path(),
        &[
            "models",
            "pull",
            "http://example.com/a.gguf",
            "--dir",
            &dir_s,
        ],
    );
    assert_eq!(r.code, 2);
    assert!(
        r.stderr.contains(
            "http://example.com/a.gguf: use an https:// address (plain http only to this computer)"
        ),
        "{}",
        r.stderr
    );
    assert!(!dir.exists(), "a refused address creates no directory");

    let r = strata_in(
        h.path(),
        &[
            "models",
            "pull",
            "https://example.org/a.gguf",
            "--output",
            "xml",
        ],
    );
    assert_eq!(r.code, 2);
    assert!(r.stderr.contains("--output must be human or json"));
}

// covers S16-R004
#[test]
fn models_pull_from_an_address_writes_into_dir_and_reports_it_in_both_outputs() {
    let h = home();
    let body: Vec<u8> = (0..5000u32).map(|i| (i % 253) as u8).collect();
    let url = serve_forever(body.clone());
    let dir = h.path().join("dl");
    let dir_s = path_arg(&dir);

    let r = strata_in(
        h.path(),
        &[
            "models", "pull", &url, "--dir", &dir_s, "--name", "got.gguf",
        ],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    // no license for a direct address: nothing before the download line
    assert_eq!(
        r.stdout,
        format!("downloaded {}\n", dir.join("got.gguf").display())
    );
    assert_eq!(std::fs::read(dir.join("got.gguf")).unwrap(), body);
    assert!(
        r.stderr.contains("100%"),
        "progress on stderr: {}",
        r.stderr
    );

    // the same pull again: the file exists, which is refused with its path
    let r = strata_in(
        h.path(),
        &[
            "models", "pull", &url, "--dir", &dir_s, "--name", "got.gguf",
        ],
    );
    assert_eq!(r.code, 1);
    assert!(
        r.stderr.contains("error: ") && r.stderr.contains("got.gguf"),
        "{}",
        r.stderr
    );

    // JSON: one object with the path and the (empty) licence list
    let url2 = serve_forever(body.clone());
    let r = strata_in(
        h.path(),
        &[
            "models",
            "pull",
            &url2,
            "--dir",
            &dir_s,
            "--name",
            "json.gguf",
            "--output",
            "json",
        ],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    let v: serde_json::Value = serde_json::from_str(r.stdout.trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["path"], path_arg(&dir.join("json.gguf")).as_str());
    assert_eq!(v["licenses"], serde_json::json!([]));
    assert!(
        !r.stderr.contains("100%"),
        "json output prints no progress: {}",
        r.stderr
    );
}

// covers S16-R004
#[test]
fn models_pull_without_dir_downloads_into_the_data_models_folder() {
    let h = home();
    let body = vec![7u8; 1024];
    let url = serve_forever(body.clone());
    let r = strata_in(
        h.path(),
        &["models", "pull", &url, "--name", "default.gguf"],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    let expected: PathBuf = h.path().join("data/strata/models/default.gguf");
    assert_eq!(
        r.stdout,
        format!("downloaded {}\n", expected.display()),
        "the default is the first search directory"
    );
    assert_eq!(std::fs::read(&expected).unwrap(), body);
}

// covers S16-R004
#[test]
fn models_pull_checksum_mismatch_is_a_failure_and_keeps_no_file() {
    let h = home();
    let url = serve_forever(vec![1u8; 2048]);
    let dir = h.path().join("dl");
    let bad = "0".repeat(64);
    let r = strata_in(
        h.path(),
        &[
            "models",
            "pull",
            &url,
            "--dir",
            &path_arg(&dir),
            "--name",
            "bad.gguf",
            "--sha256",
            &bad,
        ],
    );
    assert_eq!(r.code, 1, "{}", r.stdout);
    // the progress line and the error share stderr: the error is what the download says it is
    assert!(
        r.stderr
            .contains(&format!("error: sha256 mismatch: expected {bad}, got ")),
        "{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("the download was deleted"),
        "{}",
        r.stderr
    );
    assert!(
        !dir.join("bad.gguf").exists(),
        "a file that fails its hash is not left behind"
    );
}

// covers S14-R013
#[test]
fn a_bare_split_model_name_counts_every_shard() {
    let h = home();
    let a = support::tiny_model(h.path(), "big-00001-of-00002.gguf", 5);
    let b = support::tiny_model(h.path(), "big-00002-of-00002.gguf", 6);
    let total = std::fs::metadata(&a).unwrap().len() + std::fs::metadata(&b).unwrap().len();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_strata"))
        .current_dir(h.path())
        .args([
            "doctor",
            "--model",
            "big-00001-of-00002.gguf",
            "--output",
            "json",
        ])
        .env("HOME", h.path())
        .env("XDG_DATA_HOME", h.path().join("data"))
        .env("XDG_CONFIG_HOME", h.path().join("cfg"))
        .env("XDG_RUNTIME_DIR", h.path().join("run"))
        .output()
        .unwrap();
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(
        v["models"][0]["size_bytes"], total,
        "a bare name must be resolved before grouping: {v}"
    );
}

// covers S14-R013
#[test]
fn doctor_reports_the_machine_and_checks_a_named_model() {
    let h = home();
    let port = closed_port();
    let port_s = port.to_string();
    let r = strata_in(h.path(), &["doctor", "--port", &port_s]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let lines: Vec<&str> = r.stdout.lines().collect();
    assert!(lines.iter().any(|l| l.starts_with("CPU: ")), "{}", r.stdout);
    assert!(
        lines.iter().any(|l| l.starts_with("Memory: ")),
        "{}",
        r.stdout
    );
    assert!(
        lines.iter().any(|l| l.starts_with("Engine: ")),
        "{}",
        r.stdout
    );
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("Port: ") && !l.contains("already in use")),
        "a port nothing listens on is free: {}",
        r.stdout
    );

    let r = strata_in(h.path(), &["doctor", "--port", &port_s, "--output", "json"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let v: serde_json::Value = serde_json::from_str(r.stdout.trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["port_free"], true, "{}", r.stdout);
    assert!(v["cpu"]["threads"].as_u64().unwrap() >= 1, "{}", r.stdout);
    assert_eq!(
        v["models"],
        serde_json::json!([]),
        "the sandbox has no models"
    );

    let r = strata_in(h.path(), &["doctor", "--output", "xml"]);
    assert_eq!(r.code, 2);
    assert!(r.stderr.contains("--output must be human or json"));

    // a named model: the file is sized and the report says so
    let install = h.path().join("install");
    std::fs::create_dir_all(&install).unwrap();
    let model = support::tiny_model(&install, "fit.gguf", 5);
    let r = strata_in(
        h.path(),
        &["doctor", "--model", &path_arg(&model), "--port", &port_s],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(
        r.stdout.contains("fit.gguf"),
        "the checked model is named: {}",
        r.stdout
    );

    let missing = install.join("missing.gguf");
    let r = strata_in(
        h.path(),
        &["doctor", "--model", &path_arg(&missing), "--port", &port_s],
    );
    assert_eq!(r.code, 1);
    assert!(
        r.stderr.contains("error: ") && r.stderr.contains("No such file"),
        "{}",
        r.stderr
    );
}

/// The sample is the one `strata-config`'s import tests use for `model_name` and `codex_thread_titles`.
// covers S13-R002
#[test]
fn config_import_prints_the_toml_and_refuses_to_overwrite() {
    let h = home();
    let up = h.path().join("upstream.json");
    std::fs::write(&up, r#"{"model_name": "m", "codex_thread_titles": true}"#).unwrap();
    let up_s = path_arg(&up);

    let r = strata_in(h.path(), &["config", "import", &up_s]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let c = Config::from_toml(&r.stdout).unwrap_or_else(|e| panic!("{e}\n{}", r.stdout));
    assert_eq!(c.model.name.as_deref(), Some("m"));
    assert!(c.server.codex_thread_titles);

    let out = h.path().join("imported.toml");
    let r = strata_in(
        h.path(),
        &["config", "import", &up_s, "--output", &path_arg(&out)],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stdout.is_empty(), "the file is the output: {}", r.stdout);
    assert!(
        r.stderr.contains(&format!("wrote {}", out.display())),
        "{}",
        r.stderr
    );
    assert_eq!(std::fs::read_to_string(&out).unwrap(), {
        let r2 = strata_in(h.path(), &["config", "import", &up_s]);
        r2.stdout
    });
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::metadata(&out).unwrap().permissions().mode() & 0o777,
        0o600,
        "the imported file may hold a key, so it is private"
    );

    // an existing file is never overwritten
    let r = strata_in(
        h.path(),
        &["config", "import", &up_s, "--output", &path_arg(&out)],
    );
    assert_eq!(r.code, 2);
    assert!(r.stderr.contains("(will not overwrite)"), "{}", r.stderr);

    let r = strata_in(
        h.path(),
        &["config", "import", &path_arg(&h.path().join("absent.json"))],
    );
    assert_eq!(r.code, 1);
    assert!(r.stderr.contains("No such file"), "{}", r.stderr);
}
