//! S06 Part B's tuning switches at the CLI: `--spec-min-p`'s range check, the numeric environment variables' typed
//! errors, and the launch plan reporting the flag it would forward.
#![allow(missing_docs)]

use std::process::Command;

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

fn run(args: &[&str], env: &[(&str, &str)]) -> (i32, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_strata"));
    c.args(args);
    for (k, v) in env {
        c.env(k, v);
    }
    let o = c.output().unwrap();
    (
        o.status.code().unwrap_or(-1),
        format!(
            "{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        ),
    )
}

// covers S06-R016
#[test]
fn serve_refuses_a_min_p_outside_the_unit_interval() {
    // the value is validated before any device work, and the message names the flag and the range
    let d = tempfile::tempdir().unwrap();
    let model = tiny_model(d.path());
    let m = model.to_str().unwrap();
    let (code, out) = run(
        &["serve", "--model", m, "--spec-min-p", "1.5", "--port", "0"],
        &[],
    );
    assert_eq!(code, 2, "a usage error: {out}");
    assert!(out.contains("--spec-min-p 1.5"), "{out}");
    assert!(out.contains("0..=1"), "{out}");
    let (code, out) = run(
        &["serve", "--model", m, "--spec-min-p=-0.1", "--port", "0"],
        &[],
    );
    assert_eq!(code, 2, "{out}");
    assert!(out.contains("--spec-min-p"), "{out}");
}

// covers S06-R016
#[test]
fn the_numeric_speculation_variables_are_typed() {
    // STRATA_SPEC_MIN_TEMP / STRATA_SPEC_PROB_DT parse as finite numbers; anything else is a config error naming the
    // variable, before the engine starts
    let d = tempfile::tempdir().unwrap();
    let model = tiny_model(d.path());
    let m = model.to_str().unwrap();
    for var in ["STRATA_SPEC_MIN_TEMP", "STRATA_SPEC_PROB_DT"] {
        let (code, out) = run(&["serve", "--model", m, "--port", "0"], &[(var, "abc")]);
        assert_eq!(code, 1, "{var}: {out}");
        assert!(out.contains(var), "{var}: {out}");
        assert!(out.contains("expected a number"), "{var}: {out}");
    }
}

// covers S06-R016
#[test]
fn the_launch_plan_reports_the_min_p_floor() {
    let d = tempfile::tempdir().unwrap();
    let model = tiny_model(d.path());
    let m = model.to_str().unwrap();
    let state = d.path().join("state");
    let out = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "launch",
            "--model",
            m,
            "--plan",
            "--output",
            "json",
            "--spec-min-p",
            "0.4",
            "--state-dir",
        ])
        .arg(&state)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
    let v: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim()).unwrap();
    assert_eq!(v["spec_min_p"].as_f64(), Some(0.4), "{v}");
}
