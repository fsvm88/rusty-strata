//! Rope scaling at the CLI boundary (spec S20-R007): the flags are parsed and range-checked before any model
//! work, and a scaled `generate` run reaches the engine.
#![allow(missing_docs)]

// the tiny random qwen3moe fixture from the engine tests (included from its file, not copied)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::process::Command;

use strata_gguf::Value;

fn run(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args(args)
        .output()
        .unwrap();
    (
        o.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

/// The tiny qwen3moe model with a tokenizer (the CLI needs one), written to a unique temp file. The vocabulary
/// covers every id the tiny random head can emit, so the decoded text shows the greedy tokens.
fn fixture(dir: &std::path::Path) -> std::path::PathBuf {
    let mut tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    tokens.extend((4..common::N_VOCAB).map(|i| Value::Str(format!("x{i}"))));
    let bytes = common::tiny_qwen3moe_opts(
        11,
        &common::Qwen3Opts {
            meta: vec![
                ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
                ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
                (
                    "tokenizer.ggml.merges".into(),
                    Value::Array(vec![Value::Str("a b".into())]),
                ),
                (
                    "tokenizer.chat_template".into(),
                    Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
                ),
            ],
            ..common::Qwen3Opts::default()
        },
    );
    let path = dir.join("tiny-q3-rope.gguf");
    std::fs::write(&path, bytes).unwrap();
    path
}

// covers S20-R007
#[test]
fn invalid_rope_knobs_are_refused_before_any_model_work() {
    let dir = tempfile::tempdir().unwrap();
    // not a GGUF file: the rope validation must run before the model is opened
    let bogus = dir.path().join("no.gguf");
    std::fs::write(&bogus, b"not a gguf").unwrap();
    let b = bogus.to_str().unwrap();
    let cases: [(&[&str], &str); 8] = [
        (&["serve", "--rope-scale", "0.5"], "rope scale"),
        (&["serve", "--rope-scale", "nan"], "rope scale"),
        (&["serve", "--rope-scaling", "yarn4"], "--rope-scaling"),
        (&["serve", "--rope-freq-base", "1"], "frequency base"),
        (&["serve", "--yarn-orig-ctx", "0"], "context"),
        (&["serve", "--yarn-attn-factor", "0"], "attention factor"),
        (
            &["generate", "--rope-scale", "0.5", "--prompt", "a"],
            "rope scale",
        ),
        (
            &["generate", "--rope-scaling", "bogus", "--prompt", "a"],
            "--rope-scaling",
        ),
    ];
    for (args, needle) in cases {
        let mut all: Vec<&str> = args.to_vec();
        all.extend(["--model", b]);
        let (code, _out, err) = run(&all);
        assert_eq!(code, 2, "{all:?}: {err}");
        assert!(err.contains(needle), "{all:?}: want {needle:?} in {err}");
    }
}

// covers S20-R007
#[test]
fn generate_applies_the_rope_flags_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let model = fixture(dir.path());
    let m = model.to_str().unwrap();
    let common_args = ["--model", m, "--prompt", "ab", "--n", "8"];
    let mut unscaled: Vec<&str> = vec!["generate"];
    unscaled.extend(common_args);
    let (code, plain, err) = run(&unscaled);
    assert_eq!(code, 0, "{err}");
    assert!(
        !plain.trim().is_empty(),
        "the unscaled run must emit text; stdout {plain:?}, stderr {err}"
    );

    let mut scaled: Vec<&str> = vec!["generate"];
    scaled.extend(common_args);
    scaled.extend(["--rope-scaling", "yarn", "--rope-scale", "2"]);
    let (code, yarn, err) = run(&scaled);
    assert_eq!(code, 0, "{err}");
    assert!(!yarn.trim().is_empty(), "the scaled run must emit text");
    assert_ne!(
        plain, yarn,
        "yarn factor 2 must change the tiny model's greedy text"
    );

    // an explicit `none` is the unscaled run, text for text
    let mut opted_out: Vec<&str> = vec!["generate"];
    opted_out.extend(common_args);
    opted_out.extend(["--rope-scaling", "none"]);
    let (code, none, err) = run(&opted_out);
    assert_eq!(code, 0, "{err}");
    assert_eq!(plain, none, "explicit none must be the unscaled text");
}
