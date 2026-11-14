//! S14-R001 (`launch --plan` changes nothing) and S14-R005 (context spellings, parallel, mtp), through the binary.
#![allow(missing_docs)]

use std::process::Command;

use strata_cli::launch::parse_context;
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value};

fn tiny_model(dir: &std::path::Path) -> std::path::PathBuf {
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

fn launch(args: &[&str], state: &std::path::Path) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_strata"))
        .arg("launch")
        .args(args)
        .arg("--state-dir")
        .arg(state)
        .output()
        .unwrap();
    (
        o.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

// covers S14-R005
#[test]
fn context_accepts_tokens_and_ki_spellings() {
    assert_eq!(parse_context("8192"), Ok(8192));
    for (text, want) in [
        ("32k", 32_768),
        ("64K", 65_536),
        ("128k", 131_072),
        ("256k", 262_144),
        (" 4k ", 4096),
    ] {
        assert_eq!(parse_context(text), Ok(want), "{text}");
    }
    for bad in [
        "",
        "0",
        "0k",
        "k",
        "-1",
        "1.5k",
        "big",
        "99999999999999999999",
        "9999999999k",
    ] {
        assert!(parse_context(bad).is_err(), "{bad:?} must be refused");
    }
}

// covers S14-R001
// covers S14-R005
#[test]
fn plan_reports_the_choices_and_changes_nothing() {
    let d = tempfile::tempdir().unwrap();
    let model = tiny_model(d.path());
    let state = d.path().join("state");
    let m = model.to_str().unwrap();
    let (code, out, err) = launch(
        &[
            "--model",
            m,
            "--plan",
            "--output",
            "json",
            "--context",
            "64k",
            "--kv",
            "int8",
            "--lookup-draft",
            "4",
            "--gumbel",
            "--port",
            "18555",
        ],
        &state,
    );
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["context"], 65_536);
    assert_eq!(
        (
            v["kv"].as_str(),
            v["lookup_draft"].as_u64(),
            v["parallel"].as_u64()
        ),
        (Some("int8"), Some(4), Some(1))
    );
    assert_eq!(v["gumbel"], true);
    assert_eq!(v["port"], 18_555);
    assert_eq!(v["download_bytes"], 0);
    assert_eq!(v["action"], "start");
    // nothing was started, written or locked
    assert!(
        !state.exists() || std::fs::read_dir(&state).unwrap().count() == 0,
        "state dir untouched"
    );
    assert_eq!(
        std::fs::read_dir(d.path()).unwrap().count(),
        1 + usize::from(state.exists()),
        "no other files"
    );
    // the human form says the same things
    let (code, out, _) = launch(&["--model", m, "--plan", "--context", "32k"], &state);
    assert_eq!(code, 0);
    assert!(
        out.contains("context 32768")
            && out.contains("kv f32")
            && out.contains("gumbel off")
            && out.contains("parallel 1")
            && out.contains("nothing is downloaded"),
        "{out}"
    );
}

// covers S14-R005
#[test]
fn unsupported_choices_are_usage_errors_that_say_why() {
    let d = tempfile::tempdir().unwrap();
    let model = tiny_model(d.path());
    let m = model.to_str().unwrap();
    for (extra, needle) in [
        (&["--parallel", "2"][..], "one request at a time"),
        (&["--parallel", "0"], "one request at a time"),
        (&["--mtp", "on"], "no such file"),
        (&["--mtp", "maybe"], "no such file"),
        (&["--context", "lots"], "not a number of tokens"),
        (&["--context", "0"], "out of range"),
    ] {
        let mut args = vec!["--model", m, "--plan"];
        args.extend(extra);
        let (code, _, err) = launch(&args, &d.path().join("s"));
        assert_eq!(code, 2, "{extra:?}: {err}");
        assert!(err.contains(needle), "{extra:?}: {err}");
    }
}

// covers S14-R005
#[test]
fn mtp_names_a_draft_file_and_the_plan_says_which_source_drafts() {
    let d = tempfile::tempdir().unwrap();
    let model = tiny_model(d.path());
    let m = model.to_str().unwrap();
    let mtp = d.path().join("mtp-q2_0.gguf");
    std::fs::write(&mtp, b"not read by --plan").unwrap();
    let state = d.path().join("state");
    let (code, out, err) = launch(
        &[
            "--model",
            m,
            "--plan",
            "--output",
            "json",
            "--mtp",
            mtp.to_str().unwrap(),
        ],
        &state,
    );
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        (
            v["draft_source"].as_str(),
            v["lookup_draft"].as_u64(),
            v["mtp"].as_str(),
        ),
        (Some("mtp"), Some(3), mtp.to_str()),
        "with a draft file and no length, MTP drafts up to 3 tokens"
    );
    let (code, out, _) = launch(
        &[
            "--model",
            m,
            "--plan",
            "--output",
            "json",
            "--mtp",
            mtp.to_str().unwrap(),
            "--lookup-draft",
            "0",
        ],
        &state,
    );
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        v["lookup_draft"].as_u64(),
        Some(0),
        "an explicit 0 turns drafting off"
    );
}

// covers S13-R010
#[test]
fn threads_flag_is_reported_by_the_plan_and_zero_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let m = tiny_model(dir.path());
    let m = m.to_str().unwrap();
    let state = dir.path().join("state");
    let (code, out, err) = launch(
        &[
            "--model",
            m,
            "--plan",
            "--output",
            "json",
            "--threads",
            "3",
            "--port",
            "18556",
        ],
        &state,
    );
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["threads"].as_u64(), Some(3));

    let (code, out, _) = launch(
        &[
            "--model", m, "--plan", "--output", "json", "--port", "18557",
        ],
        &state,
    );
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert!(v["threads"].is_null(), "unset means auto: {v}");

    let (code, _, err) = launch(
        &["--model", m, "--plan", "--threads", "0", "--port", "18558"],
        &state,
    );
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--threads 0"), "{err}");
}

// covers S14-R005
#[test]
fn the_plan_honours_the_config_and_set_context_instead_of_the_default() {
    let dir = tempfile::tempdir().unwrap();
    let m = tiny_model(dir.path());
    let cfg = dir.path().join("config.toml");
    std::fs::write(&cfg, "[model]\ncontext = 32768\n").unwrap();
    let state = dir.path().join("state");
    let (code, out, err) = launch(
        &[
            "--model",
            m.to_str().unwrap(),
            "--config",
            cfg.to_str().unwrap(),
            "--plan",
            "--output",
            "json",
        ],
        &state,
    );
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["context"], 32_768, "the config's model.context is used");

    let (code, out, err) = launch(
        &[
            "--model",
            m.to_str().unwrap(),
            "--config",
            cfg.to_str().unwrap(),
            "--set",
            "model.context=16384",
            "--plan",
            "--output",
            "json",
        ],
        &state,
    );
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["context"], 16_384, "--set wins over the file");

    let (code, out, err) = launch(
        &[
            "--model",
            m.to_str().unwrap(),
            "--config",
            cfg.to_str().unwrap(),
            "--set",
            "model.context=16384",
            "--context",
            "8k",
            "--plan",
            "--output",
            "json",
        ],
        &state,
    );
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["context"], 8192, "the flag wins over both");
}

// covers S14-R006
#[test]
fn the_plan_reports_a_config_supplied_api_key() {
    let dir = tempfile::tempdir().unwrap();
    let m = tiny_model(dir.path());
    let cfg = dir.path().join("config.toml");
    std::fs::write(&cfg, "[server]\napi_key = \"config-key\"\n").unwrap();
    let state = dir.path().join("state");
    let plan = |extra: &[&str]| {
        let mut args = vec![
            "--model",
            m.to_str().unwrap(),
            "--config",
            cfg.to_str().unwrap(),
            "--plan",
            "--output",
            "json",
        ];
        args.extend_from_slice(extra);
        let (code, out, err) = launch(&args, &state);
        assert_eq!(code, 0, "{err}");
        serde_json::from_str::<serde_json::Value>(out.trim()).unwrap()
    };
    // `serve` resolves this key, so the launch plan (and the run state, `--show-key`, the MCP stop guard) must see it
    assert_eq!(plan(&[])["api_key"], true);
    // an explicit refusal still wins over the config
    assert_eq!(plan(&["--no-api-key"])["api_key"], false);
}

// covers S14-R005
#[test]
fn serve_refuses_zero_context_before_loading_anything() {
    let dir = tempfile::tempdir().unwrap();
    let m = tiny_model(dir.path());
    for context in ["0", "1073741825"] {
        let o = Command::new(env!("CARGO_BIN_EXE_strata"))
            .args([
                "serve",
                "--model",
                m.to_str().unwrap(),
                "--context",
                context,
                "--port",
                "18559",
            ])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(2), "{context}: {err}");
        assert!(err.contains("--context"), "{context}: {err}");
    }
}

// covers S13-R010
#[test]
fn serve_refuses_zero_threads_before_loading_anything() {
    let dir = tempfile::tempdir().unwrap();
    let m = tiny_model(dir.path());
    let o = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "serve",
            "--model",
            m.to_str().unwrap(),
            "--threads",
            "0",
            "--port",
            "18559",
        ])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("at least 1"), "{err}");
}
