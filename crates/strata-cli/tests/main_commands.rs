//! Argument and output paths of `strata serve|generate|assets|launch|connect|update` through the real binary (spec S14).
//! Every case here stops before a server binds or a device is opened: the checks run first, and the fixtures are
//! synthetic. Each run is sandboxed by `support::strata_in`.
#![allow(missing_docs)]

mod support;

use std::net::TcpListener;
use std::path::Path;

use support::strata_in;

fn home() -> tempfile::TempDir {
    let h = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(h.path().join("data")).unwrap();
    h
}

fn p(path: &Path) -> String {
    path.to_str().unwrap().to_owned()
}

/// A port nothing listens on: bound, then released.
fn closed_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

// covers S14-R011
#[test]
fn serve_refuses_bad_settings_before_it_opens_the_model() {
    let h = home();
    // a model file that does not exist: none of these checks reads it, so each one is reported instead
    let model = p(&h.path().join("absent.gguf"));
    let cases: [(&[&str], &str); 5] = [
        (
            &["--kv", "bogus"],
            "error: unknown KV format \"bogus\"; choose f32, f16, int8, q4_0 or k8v4",
        ),
        (
            &["--prefill", "nope"],
            "error: unknown prefill setting \"nope\"; choose auto or a whole number of tokens",
        ),
        (
            &["--cpu-set", "bogus"],
            "error: --cpu-set \"bogus\": use ccd, ccd-smt or none",
        ),
        (
            &["--device", "bogus"],
            "error: --device: unknown device \"bogus\": choose cpu, gpu, auto, hip or vulkan",
        ),
        (&["--threads", "0"], "error: threads must be at least 1"),
    ];
    for (extra, want) in cases {
        let mut args = vec!["serve", "--model", &model];
        args.extend_from_slice(extra);
        let r = strata_in(h.path(), &args);
        assert_eq!(r.code, 2, "{extra:?}: {}", r.stderr);
        assert!(
            r.stderr.contains(want),
            "{extra:?} should say {want:?}:\n{}",
            r.stderr
        );
        assert!(r.stdout.is_empty(), "{extra:?}: no stdout: {}", r.stdout);
    }
}

// covers S14-R011
#[test]
fn serve_without_a_model_is_a_usage_error_and_a_bad_override_is_not() {
    let h = home();
    let r = strata_in(h.path(), &["serve"]);
    assert_eq!(r.code, 2);
    assert!(
        r.stderr
            .contains("error: no model: pass --model or set model.path in the config"),
        "{}",
        r.stderr
    );

    // a `--set` without `=` fails in the config layer, which is exit 1 (not the usage code 2): pinned as it is
    let r = strata_in(
        h.path(),
        &[
            "serve",
            "--model",
            &p(&h.path().join("absent.gguf")),
            "--set",
            "server.port",
        ],
    );
    assert_eq!(r.code, 1);
    assert!(
        r.stderr
            .contains("error: --set \"server.port\": expected KEY=VALUE"),
        "{}",
        r.stderr
    );

    // an MCP config file that is missing is an operation failure (exit 1), before the model is opened
    let missing = h.path().join("no-mcp.json");
    let r = strata_in(
        h.path(),
        &[
            "serve",
            "--model",
            &p(&h.path().join("absent.gguf")),
            "--mcp-config",
            &p(&missing),
        ],
    );
    assert_eq!(r.code, 1);
    assert!(r.stderr.contains("no-mcp.json"), "{}", r.stderr);
}

#[test]
fn generate_prints_the_reply_and_fails_a_chat_prompt_the_tiny_vocabulary_cannot_encode() {
    let h = home();
    let model = support::tiny_model(h.path(), "gen.gguf", 21);
    let m = p(&model);
    let plain = strata_in(
        h.path(),
        &[
            "generate",
            "--model",
            &m,
            "--prompt",
            "hi",
            "--n",
            "3",
            "--verbose",
        ],
    );
    assert_eq!(plain.code, 0, "{}", plain.stderr);
    // one line on stdout: the reply and its newline
    assert!(plain.stdout.ends_with('\n'), "{:?}", plain.stdout);
    assert_eq!(plain.stdout.matches('\n').count(), 1, "{:?}", plain.stdout);
    assert!(
        plain.stderr.contains("prompt tokens ("),
        "verbose names the prompt tokens: {}",
        plain.stderr
    );
    assert!(
        plain.stderr.contains("3 generated"),
        "verbose counts the generated tokens: {}",
        plain.stderr
    );
    assert!(
        plain.stderr.contains("tok/s after the first"),
        "{}",
        plain.stderr
    );

    // greedy with the default sampler: the same reply every time
    let again = strata_in(
        h.path(),
        &["generate", "--model", &m, "--prompt", "hi", "--n", "3"],
    );
    assert_eq!(again.stdout, plain.stdout);
    assert!(
        again.stderr.is_empty(),
        "no verbose output: {}",
        again.stderr
    );

    // with --chat the template adds its special tokens, and this fixture's 96-token vocabulary has none of them: the
    // prompt cannot be encoded, an operation error (exit 1) that names the BPE problem. Pinned as it is.
    let chat = strata_in(
        h.path(),
        &[
            "generate",
            "--model",
            &m,
            "--prompt",
            "hi",
            "--chat",
            "--n",
            "2",
            "--verbose",
        ],
    );
    assert_eq!(chat.code, 1, "{}", chat.stdout);
    assert!(
        chat.stderr
            .starts_with("error: BPE produced a token outside the vocabulary"),
        "{}",
        chat.stderr
    );
    assert!(
        chat.stdout.is_empty(),
        "no reply is printed: {:?}",
        chat.stdout
    );

    let r = strata_in(
        h.path(),
        &[
            "generate",
            "--model",
            &p(&h.path().join("absent.gguf")),
            "--prompt",
            "hi",
        ],
    );
    assert_eq!(r.code, 1);
    assert!(r.stderr.contains("absent.gguf"), "{}", r.stderr);
}

// covers S16-R007
#[test]
fn assets_stats_writes_nothing_and_a_full_run_writes_both_files() {
    let h = home();
    let model = support::tiny_model(h.path(), "assets.gguf", 22);
    let m = p(&model);
    let out = h.path().join("assets-out");

    let r = strata_in(
        h.path(),
        &["assets", "--model", &m, "--out", &p(&out), "--stats"],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stdout.starts_with("draft vocab: "), "{}", r.stdout);
    assert!(
        r.stdout.trim_end().ends_with("of a 96 vocabulary"),
        "the tiny vocabulary is 96 tokens: {}",
        r.stdout
    );
    assert!(!out.exists(), "--stats writes no files");

    let r = strata_in(h.path(), &["assets", "--model", &m, "--out", &p(&out)]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let lines: Vec<&str> = r.stdout.lines().collect();
    assert!(lines[0].starts_with("draft vocab: "), "{}", r.stdout);
    assert!(
        lines[1].starts_with(&format!("wrote {}", out.join("draft_vocab.bin").display())),
        "{}",
        r.stdout
    );
    assert!(
        lines[2].starts_with(&format!(
            "wrote {}",
            out.join("expert-profile.bin").display()
        )),
        "{}",
        r.stdout
    );
    assert!(
        lines[2].ends_with("(4 layers x 8 experts, every pair ranked in index order)"),
        "the fixture has 4 blocks of 8 experts: {}",
        lines[2]
    );
    assert!(out.join("draft_vocab.bin").is_file());
    assert!(out.join("expert-profile.bin").is_file());

    // an unknown script name is refused by the tokenizer side (an operation failure, exit 1)
    let r = strata_in(
        h.path(),
        &[
            "assets",
            "--model",
            &m,
            "--out",
            &p(&out),
            "--stats",
            "--add",
            "no-such-script",
        ],
    );
    assert_eq!(r.code, 1);
    assert!(r.stderr.starts_with("error: "), "{}", r.stderr);

    // a corpus file that is not there
    let r = strata_in(
        h.path(),
        &[
            "assets",
            "--model",
            &m,
            "--out",
            &p(&out),
            "--corpus",
            &p(&h.path().join("no-corpus.txt")),
        ],
    );
    assert_eq!(r.code, 1);
    // the I/O error from reading the corpus does not name the file it could not read: pinned as it is
    assert!(
        r.stderr.contains("No such file or directory"),
        "{}",
        r.stderr
    );
}

// covers S14-R007
#[test]
fn launch_state_commands_report_an_idle_machine() {
    let h = home();
    let state = h.path().join("state");
    let presets = h.path().join("presets");
    let st = p(&state);
    let pr = p(&presets);

    let r = strata_in(
        h.path(),
        &["launch", "--list-presets", "--presets-dir", &pr],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(
        r.stdout,
        "No presets saved. Use --save-preset NAME with a launch.\n"
    );

    let r = strata_in(h.path(), &["launch", "--status", "--state-dir", &st]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout, "No server is running.\n");

    let r = strata_in(h.path(), &["launch", "--stop", "--state-dir", &st]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout, "Nothing was running.\n");

    let r = strata_in(h.path(), &["launch", "--show-key", "--state-dir", &st]);
    assert_eq!(r.code, 1);
    assert!(
        r.stderr
            .contains("error: no running server with an API key"),
        "{}",
        r.stderr
    );

    // a model that is not a file is refused before anything is started
    let r = strata_in(
        h.path(),
        &[
            "launch",
            "--model",
            &p(&h.path().join("absent.gguf")),
            "--plan",
            "--state-dir",
            &st,
        ],
    );
    assert_eq!(r.code, 2);
    assert!(
        r.stderr
            .contains("is not a file; `strata models list` shows what is installed"),
        "{}",
        r.stderr
    );
}

// covers S14-R014
// covers S14-R015
#[test]
fn connect_lists_apps_and_refuses_what_it_cannot_do() {
    let h = home();
    let r = strata_in(h.path(), &["connect"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let first = r.stdout.lines().next().unwrap();
    assert_eq!(
        first,
        format!(
            "{:<12} {}",
            "opencode", "OpenCode: provider block for opencode.jsonc"
        )
    );
    assert_eq!(r.stdout.lines().count(), 8);

    let r = strata_in(h.path(), &["connect", "opencode", "--output", "xml"]);
    assert_eq!(r.code, 2);
    assert!(r.stderr.contains("--output must be human or json"));

    let r = strata_in(h.path(), &["connect", "vim"]);
    assert_eq!(r.code, 2);
    assert!(
        r.stderr
            .starts_with("error: unknown app \"vim\"; choose one of: opencode, claude-code"),
        "{}",
        r.stderr
    );

    // an app with no known settings file: --write and --check are refused, plain print is allowed
    let r = strata_in(h.path(), &["connect", "omp", "--write", "--yes"]);
    assert_eq!(r.code, 2);
    assert!(
        r.stderr.contains("connect omp --write is not implemented"),
        "{}",
        r.stderr
    );
    let r = strata_in(h.path(), &["connect", "omp", "--check"]);
    assert_eq!(r.code, 2);
    assert!(
        r.stderr.contains("connect omp --check is not implemented"),
        "{}",
        r.stderr
    );

    let r = strata_in(
        h.path(),
        &[
            "connect",
            "opencode",
            "--key-env",
            "STRATA_TEST_NOT_SET_ANYWHERE",
        ],
    );
    assert_eq!(r.code, 2);
    assert!(
        r.stderr
            .contains("--key-env: the variable STRATA_TEST_NOT_SET_ANYWHERE is not set"),
        "{}",
        r.stderr
    );

    let r = strata_in(h.path(), &["connect", "claude-code", "--write", "--yes"]);
    assert_eq!(r.code, 2);
    assert!(
        r.stderr.contains(
            "claude-code has no config file to write; set the environment variables instead"
        ),
        "{}",
        r.stderr
    );
}

// covers S14-R007
#[test]
fn presets_are_listed_as_json_and_deleting_a_missing_one_says_so() {
    let h = home();
    let presets = h.path().join("presets");
    let pr = p(&presets);

    let r = strata_in(
        h.path(),
        &[
            "launch",
            "--list-presets",
            "--presets-dir",
            &pr,
            "--output",
            "json",
        ],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout.trim(), r#"{"ok":true,"presets":[]}"#);

    let r = strata_in(
        h.path(),
        &["launch", "--delete-preset", "nope", "--presets-dir", &pr],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout, "No preset named nope.\n");

    let r = strata_in(
        h.path(),
        &[
            "launch",
            "--delete-preset",
            "nope",
            "--presets-dir",
            &pr,
            "--output",
            "json",
        ],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert_eq!(r.stdout.trim(), r#"{"ok":true,"deleted":false}"#);
}

// covers S14-R009
#[test]
fn connect_json_carries_the_settings_with_the_key_masked_and_names_what_it_wrote() {
    let h = home();
    let r = strata_in(
        h.path(),
        &[
            "connect",
            "claude-code",
            "--key",
            "sk-json-456",
            "--output",
            "json",
        ],
    );
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(
        !r.stdout.contains("sk-json-456"),
        "the key is masked in JSON too: {}",
        r.stdout
    );
    let v: serde_json::Value = serde_json::from_str(r.stdout.trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["app"], "claude-code");
    assert_eq!(v["written"], false);
    assert_eq!(v["backups"], serde_json::json!([]));
    assert!(v["env"].is_object(), "{}", r.stdout);
    assert!(v["notes"].is_array(), "{}", r.stdout);

    // OpenCode's file is written under HOME, and the JSON says so and names the file
    let w = strata_in(
        h.path(),
        &[
            "connect", "opencode", "--write", "--yes", "--output", "json",
        ],
    );
    assert_eq!(w.code, 0, "{}", w.stderr);
    let v: serde_json::Value = serde_json::from_str(w.stdout.trim()).unwrap();
    assert_eq!(v["written"], true);
    let path = h.path().join(".config/opencode/opencode.jsonc");
    assert_eq!(v["files"][0]["path"], path.to_str().unwrap());
    assert!(path.is_file());
}

// covers S14-R009
#[test]
fn connect_masks_the_key_unless_asked_and_writes_and_refuses_overwrites() {
    let h = home();
    let masked = strata_in(
        h.path(),
        &["connect", "claude-code", "--key", "sk-secret-123"],
    );
    assert_eq!(masked.code, 0, "{}", masked.stderr);
    assert!(
        !masked.stdout.contains("sk-secret-123"),
        "the key is masked: {}",
        masked.stdout
    );
    assert!(masked.stdout.contains("export "), "{}", masked.stdout);

    let shown = strata_in(
        h.path(),
        &[
            "connect",
            "claude-code",
            "--key",
            "sk-secret-123",
            "--show-key",
        ],
    );
    assert!(
        shown.stdout.contains("sk-secret-123"),
        "--show-key prints it: {}",
        shown.stdout
    );

    // OpenCode's file goes under HOME: written once, then refused without a yes (stdin is empty here)
    let target = h.path().join(".config/opencode/opencode.jsonc");
    let w = strata_in(h.path(), &["connect", "opencode", "--write", "--yes"]);
    assert_eq!(w.code, 0, "{}", w.stderr);
    assert!(
        w.stdout
            .starts_with(&format!("# {} (written)\n", target.display())),
        "{}",
        w.stdout
    );
    assert!(target.is_file());
    let first = std::fs::read_to_string(&target).unwrap();

    let w = strata_in(h.path(), &["connect", "opencode", "--write"]);
    assert_eq!(w.code, 2, "{}", w.stdout);
    assert!(w.stderr.contains("already exists"), "{}", w.stderr);
    assert!(w.stderr.contains("[y/N]"), "{}", w.stderr);
    assert!(w.stderr.contains("nothing written"), "{}", w.stderr);
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        first,
        "unchanged"
    );

    let w = strata_in(h.path(), &["connect", "opencode", "--write", "--yes"]);
    assert_eq!(w.code, 0, "{}", w.stderr);
    assert!(
        w.stdout.contains("# previous file kept as "),
        "the old file is kept as a backup: {}",
        w.stdout
    );
}

// covers S14-R009
#[test]
fn connect_check_reports_each_probe_and_fails_when_the_server_is_down() {
    let h = home();
    let url = format!("http://127.0.0.1:{}", closed_port());
    let r = strata_in(
        h.path(),
        &[
            "connect",
            "opencode",
            "--check",
            "--check-timeout",
            "1",
            "--url",
            &url,
        ],
    );
    assert_eq!(r.code, 1, "{}", r.stdout);
    let lines: Vec<&str> = r.stdout.lines().collect();
    assert!(lines.len() >= 2, "{}", r.stdout);
    assert!(lines[0].starts_with("FAIL prompt"), "{}", r.stdout);
    assert!(
        lines[0].contains(&format!("could not reach {url}")),
        "{}",
        r.stdout
    );
    assert!(
        r.stderr
            .contains("error: prompt check failed: could not reach"),
        "{}",
        r.stderr
    );

    let r = strata_in(
        h.path(),
        &[
            "connect",
            "opencode",
            "--check",
            "--check-timeout",
            "1",
            "--url",
            &url,
            "--output",
            "json",
        ],
    );
    assert_eq!(r.code, 1);
    // two JSON lines: the check report, then the error object `main` prints for a failed operation
    let mut lines = r.stdout.lines();
    let report: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["checked_server"], url.as_str());
    let checks = report["checks"].as_array().unwrap();
    assert_eq!(checks.len(), 2, "{}", r.stdout);
    assert_eq!(checks[0]["name"], "prompt");
    assert_eq!(checks[0]["ok"], false);
    let err: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert_eq!(err["ok"], false);
    assert!(
        err["error"].as_str().unwrap().contains("could not reach"),
        "{}",
        r.stdout
    );
    assert!(lines.next().is_none(), "nothing else: {}", r.stdout);
}

// covers S14-R025
#[test]
fn update_without_a_release_reports_status_in_both_outputs() {
    let h = home();
    let prefix = h.path().join("prefix");
    let pre = p(&prefix);

    let r = strata_in(h.path(), &["update", "--prefix", &pre]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(
        r.stdout.contains(&format!("install prefix {pre}\n")),
        "{}",
        r.stdout
    );
    assert!(
        r.stdout
            .contains(&format!("installed release at {pre}: none recorded")),
        "{}",
        r.stdout
    );
    assert!(r.stdout.contains("live launches: none"), "{}", r.stdout);
    assert!(
        r.stdout
            .contains("no release given: pass --dist DIR or --from PATH"),
        "{}",
        r.stdout
    );

    let r = strata_in(h.path(), &["update", "--prefix", &pre, "--output", "json"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let v: serde_json::Value = serde_json::from_str(r.stdout.trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["prefix"], pre.as_str());
    assert_eq!(v["installed"], serde_json::Value::Null);
    assert_eq!(v["release"], serde_json::Value::Null);
    assert_eq!(v["live_launches"], serde_json::json!([]));
    assert_eq!(v["applied"], false);
    assert_eq!(v["running"], env!("CARGO_PKG_VERSION"));

    let r = strata_in(h.path(), &["update", "--prefix", &pre, "--output", "xml"]);
    assert_eq!(r.code, 2);
    assert!(r.stderr.contains("--output must be human or json"));
}

// covers S14-R025
#[test]
fn update_from_an_empty_dist_or_a_missing_tarball_fails_without_touching_the_prefix() {
    let h = home();
    let prefix = h.path().join("prefix");
    let dist = h.path().join("dist");
    std::fs::create_dir_all(&dist).unwrap();

    let r = strata_in(
        h.path(),
        &[
            "update",
            "--prefix",
            &p(&prefix),
            "--dist",
            &p(&dist),
            "--yes",
        ],
    );
    assert_eq!(r.code, 1, "{}", r.stdout);
    assert!(
        r.stderr.contains(&format!(
            "error: no strata-*-linux.tar.gz in {}",
            dist.display()
        )),
        "{}",
        r.stderr
    );
    assert!(!prefix.exists(), "nothing is installed");

    let r = strata_in(
        h.path(),
        &[
            "update",
            "--prefix",
            &p(&prefix),
            "--from",
            &p(&h.path().join("missing.tar.gz")),
        ],
    );
    assert_eq!(r.code, 1, "{}", r.stdout);
    assert!(r.stderr.starts_with("error: "), "{}", r.stderr);
    assert!(!prefix.exists());
}

// covers S25-R008
#[test]
fn dspark_is_refused_with_a_device_engine_in_serve_and_bench() {
    let h = home();
    let model = p(&h.path().join("absent.gguf"));
    let drafter = p(&h.path().join("absent-drafter.gguf"));
    for device in ["gpu", "hip", "auto"] {
        let r = strata_in(
            h.path(),
            &[
                "serve", "--model", &model, "--dspark", &drafter, "--device", device,
            ],
        );
        assert_eq!(r.code, 2, "serve {device}: {}", r.stderr);
        assert!(
            r.stderr.contains("--dspark runs on the CPU engine") && r.stderr.contains(device),
            "serve {device}: {}",
            r.stderr
        );
        let r = strata_in(
            h.path(),
            &[
                "bench", "--model", &model, "--dspark", &drafter, "--device", device,
            ],
        );
        assert_eq!(r.code, 2, "bench {device}: {}", r.stderr);
        assert!(
            r.stderr.contains("--dspark runs on the CPU engine") && r.stderr.contains(device),
            "bench {device}: {}",
            r.stderr
        );
    }
}
