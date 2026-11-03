//! S14-R024: `strata tune` (the selection and the parsers with fake results; the real command runs child `bench`
//! processes on the tiny synthetic model).
#![allow(missing_docs)]

mod support;

use std::process::Command;

use strata_cli::tune::{
    self, Candidate, Outcome, best, candidates, default_threads, parse_child, parse_prefill_list,
    parse_threads, sweep,
};

fn cand(threads: usize, prefill: &str) -> Candidate {
    Candidate {
        threads,
        prefill: prefill.into(),
    }
}

fn bench_json(decode: f64, prefill: f64) -> String {
    serde_json::json!({
        "ok": true,
        "decode_tok_s": {"median": decode, "min": decode, "max": decode},
        "prefill_tok_s": {"median": prefill, "min": prefill, "max": prefill},
    })
    .to_string()
}

// covers S14-R024
#[test]
fn the_thread_and_prefill_lists_are_parsed_and_checked() {
    assert_eq!(parse_threads("8, 1,4,4").unwrap(), vec![1, 4, 8]);
    assert!(parse_threads("0").unwrap_err().contains("outside 1 to 256"));
    assert!(
        parse_threads("300")
            .unwrap_err()
            .contains("outside 1 to 256")
    );
    assert!(parse_threads("two").unwrap_err().contains("not a number"));
    assert!(parse_threads(" , ").unwrap_err().contains("at least one"));
    assert_eq!(
        parse_prefill_list("AUTO,256,auto").unwrap(),
        vec!["auto".to_owned(), "256".to_owned()]
    );
    assert!(parse_prefill_list("0").unwrap_err().contains("--prefill"));
    assert_eq!(default_threads(8), vec![1, 4, 8]);
    assert_eq!(default_threads(1), vec![1]);
    assert_eq!(default_threads(3), vec![1, 3]);
}

// covers S14-R024
#[test]
fn every_thread_and_prefill_pair_is_a_candidate_in_order() {
    let c = candidates(&[1, 2], &["auto".into(), "64".into()]);
    assert_eq!(
        c,
        vec![
            cand(1, "auto"),
            cand(1, "64"),
            cand(2, "auto"),
            cand(2, "64")
        ]
    );
}

// covers S14-R024
#[test]
fn the_child_output_is_read_and_its_refusal_is_kept() {
    assert_eq!(
        parse_child(&bench_json(12.5, 40.0)).unwrap(),
        (Some(12.5), Some(40.0))
    );
    assert!(parse_child("not json").unwrap_err().contains("not JSON"));
    let refused = r#"{"ok": false, "error": "the model is not a GGUF"}"#;
    assert_eq!(parse_child(refused).unwrap_err(), "the model is not a GGUF");
}

// covers S14-R024
#[test]
fn the_best_candidate_has_the_highest_decode_rate_and_ties_go_to_fewer_threads() {
    let mk = |t: usize, p: &str, d: Option<f64>| Outcome {
        candidate: cand(t, p),
        decode_tok_s: d,
        prefill_tok_s: Some(1.0),
        error: None,
    };
    let outcomes = vec![
        mk(1, "auto", Some(5.0)),
        mk(4, "auto", Some(9.0)),
        mk(2, "auto", Some(9.0)),
        mk(8, "auto", None),
    ];
    let b = best(&outcomes).unwrap();
    assert_eq!(b.candidate, cand(2, "auto"));
    // a failed candidate never wins, and nothing to recommend is None
    let failed = vec![Outcome {
        candidate: cand(1, "auto"),
        decode_tok_s: None,
        prefill_tok_s: None,
        error: Some("boom".into()),
    }];
    assert!(best(&failed).is_none());
}

// covers S14-R024
#[test]
fn a_sweep_records_a_failing_candidate_and_goes_on() {
    let cands = vec![cand(1, "auto"), cand(2, "auto"), cand(4, "auto")];
    let mut seen = Vec::new();
    let outcomes = sweep(&cands, &mut |c| {
        seen.push(c.threads);
        match c.threads {
            2 => Err("child exited 1".into()),
            t => Ok(bench_json(t as f64, 1.0)),
        }
    });
    assert_eq!(seen, vec![1, 2, 4], "every candidate is measured");
    assert_eq!(outcomes[1].error.as_deref(), Some("child exited 1"));
    assert_eq!(best(&outcomes).unwrap().candidate.threads, 4);
    let v = tune::to_json("m.gguf", &outcomes);
    assert_eq!(v["ok"], true);
    assert_eq!(v["written"], false);
    assert_eq!(v["recommended"]["threads"], 4);
    assert_eq!(v["candidates"][1]["error"], "child exited 1");
    let text = tune::render_human("m.gguf", &outcomes);
    assert!(text.contains("recommended: --threads 4 --prefill auto"));
    assert!(text.contains("nothing was written"));
    assert!(text.contains("model.threads = 4"));
    assert!(text.contains("model.prefill = \"auto\""));
}

// covers S14-R024
#[test]
fn the_printed_config_lines_are_accepted_by_the_config_parser() {
    // a numeric prefill is printed bare: the field table refuses a quoted number
    let outcomes = vec![Outcome {
        candidate: cand(2, "256"),
        decode_tok_s: Some(9.0),
        prefill_tok_s: Some(1.0),
        error: None,
    }];
    let text = tune::render_human("m.gguf", &outcomes);
    let config: String = text
        .lines()
        .filter_map(|l| {
            let t = l
                .trim_start()
                .strip_prefix("config:")
                .unwrap_or(l.trim_start())
                .trim();
            (t.starts_with("model.threads =") || t.starts_with("model.prefill ="))
                .then(|| format!("{t}\n"))
        })
        .collect();
    // the printed lines are root-level dotted keys: valid TOML as they stand
    let toml = config;
    let cfg = strata_config::Config::from_toml(&toml).unwrap_or_else(|e| panic!("{toml}: {e}"));
    assert_eq!(cfg.model.threads, Some(2));
    assert_eq!(
        cfg.model.prefill.as_ref().map(|p| p.spelling()),
        Some("256".to_owned())
    );
}

// covers S14-R024
#[test]
fn the_bench_arguments_of_a_candidate_are_the_json_form() {
    let args = tune::bench_args("m.gguf", &cand(3, "128"), 256, 64, 2);
    let joined = args.join(" ");
    assert!(joined.starts_with("bench --model m.gguf --threads 3 --prefill 128"));
    assert!(joined.ends_with("--reps 2 --output json"));
}

// covers S14-R024
#[test]
fn the_real_command_measures_child_processes_and_recommends_one() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_model(dir.path(), "tiny.gguf", 11);
    let out = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "tune",
            "--model",
            model.to_str().unwrap(),
            "--threads",
            "1,2",
            "--prefill",
            "auto",
            "--prompt-tokens",
            "8",
            "--gen",
            "4",
            "--reps",
            "1",
            "--output",
            "json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout is only JSON");
    assert_eq!(v["ok"], true);
    assert_eq!(v["candidates"].as_array().unwrap().len(), 2);
    assert!(v["recommended"]["threads"].as_u64().is_some());
    assert_eq!(v["written"], false);
}

// covers S14-R024
#[test]
fn the_real_command_exits_1_when_no_candidate_runs() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("broken.gguf");
    std::fs::write(&model, b"not a GGUF").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "tune",
            "--model",
            model.to_str().unwrap(),
            "--threads",
            "1",
            "--output",
            "human",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("nothing to recommend") || err.contains("no candidate"),
        "{err}"
    );
    assert!(err.contains("error:"), "{err}");
}

// covers S14-R024
#[test]
fn the_real_command_refuses_a_missing_model_as_a_usage_error() {
    let out = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args(["tune", "--model", "/nonexistent/strata-tune-test.gguf"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("no such file"));
}
