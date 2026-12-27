//! S14-R024: `strata tune` (the selection and the parsers with fake results; the real command runs child `bench`
//! processes on the tiny synthetic model).
#![allow(missing_docs)]

mod support;

use std::process::Command;

use strata_cli::tune::{
    self, Asked, Candidate, Edit, Outcome, best, candidates, check_config, config_edits,
    device_built, parse_child, parse_devices, parse_kv_resident_list, parse_prefill_list,
    parse_threads, physical_cores, sweep, utc_stamp, write_config,
};

/// Both keys asked for: the write may touch `device.kind` and the window.
const ALL: Asked = Asked {
    device: true,
    window: true,
};

fn cand(threads: usize, prefill: &str) -> Candidate {
    Candidate {
        threads,
        cpu_set: None,
        prefill: prefill.into(),
        device: "cpu".into(),
        kv_resident: None,
    }
}

fn dev(threads: usize, device: &str, kv: Option<usize>) -> Candidate {
    Candidate {
        threads,
        cpu_set: None,
        prefill: "auto".into(),
        device: device.into(),
        kv_resident: kv,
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
}

// covers S14-R024
#[test]
fn every_thread_and_prefill_pair_is_a_candidate_in_order() {
    let c = candidates(
        &[(1, None), (2, None)],
        &["auto".into(), "64".into()],
        &["cpu".into()],
        &[None],
    );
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
        engine: None,
        decode_tok_s: d,
        prefill_tok_s: Some(1.0),
        expert_store: None,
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
        engine: None,
        decode_tok_s: None,
        prefill_tok_s: None,
        expert_store: None,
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
    let v = tune::to_json("m.gguf", &outcomes, None);
    assert_eq!(v["ok"], true);
    assert_eq!(v["written"], false);
    assert_eq!(v["recommended"]["threads"], 4);
    assert_eq!(v["recommended"]["device"], "cpu");
    assert!(v["recommended"]["kv_resident"].is_null());
    assert_eq!(v["candidates"][1]["error"], "child exited 1");
    let text = tune::render_human("m.gguf", &outcomes, None, Asked::default());
    assert!(text.contains("recommended: --threads 4 --cpu-set none --prefill auto --device cpu"));
    assert!(text.contains("nothing was written"));
    assert!(text.contains("model.threads = 4"));
    assert!(text.contains("model.prefill = \"auto\""));
}

/// The `config:` block of the human report, as a config file.
fn printed_config(text: &str) -> String {
    text.lines()
        .skip_while(|l| !l.starts_with("config:"))
        .map(|l| l.strip_prefix("config:").unwrap_or(l))
        .take_while(|l| l.starts_with(' '))
        .filter(|l| l.contains(" = "))
        .map(|l| format!("{}\n", l.trim()))
        .collect()
}

// covers S14-R024
#[test]
fn the_printed_config_lines_set_what_write_sets() {
    let asked = Asked {
        device: true,
        window: true,
    };
    // a numeric prefill is printed bare: the field table refuses a quoted number
    for (cpu_set, prefill, window) in [
        (None, "256", Some(4096)),
        (Some("ccd".to_owned()), "auto", None),
    ] {
        let mut c = cand(2, prefill);
        (c.cpu_set, c.kv_resident) = (cpu_set, window);
        let outcomes = vec![Outcome {
            candidate: c.clone(),
            engine: None,
            decode_tok_s: Some(9.0),
            prefill_tok_s: Some(1.0),
            expert_store: None,
            error: None,
        }];
        let toml = printed_config(&tune::render_human("m.gguf", &outcomes, None, asked));
        // root-level dotted keys: valid TOML as they stand
        let cfg = strata_config::Config::from_toml(&toml).unwrap_or_else(|e| panic!("{toml}: {e}"));
        assert_eq!(cfg.model.threads, Some(2));
        let unpinned = c.cpu_set.is_none();
        assert!(toml.contains(if unpinned {
            "model.cpu_set = \"none\"\n"
        } else {
            "model.cpu_set = \"ccd\"\n"
        }));
        assert_eq!(
            cfg.model.prefill.map(|p| p.spelling()).as_deref(),
            Some(prefill)
        );
        assert_eq!(cfg.device.kv_resident, window);
    }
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

// covers S14-R024
#[test]
fn devices_and_windows_are_parsed_and_only_built_kinds_are_offered() {
    assert_eq!(
        parse_devices("cpu,hip,CPU", false, true, false).unwrap(),
        vec!["cpu".to_owned(), "hip".to_owned()]
    );
    // a device this build lacks is refused with the feature to build with, not skipped silently
    let e = parse_devices("cpu,gpu", false, true, false).unwrap_err();
    assert!(e.contains("--features gpu"), "{e}");
    assert!(
        device_built("auto", false, false, false)
            .unwrap_err()
            .contains("none of")
    );
    assert!(device_built("auto", true, false, false).is_ok());
    // the Vulkan engine (ADR 0047) is a kind of its own and makes `auto` possible
    assert!(device_built("auto", false, false, true).is_ok());
    let e = device_built("vulkan", true, true, false).unwrap_err();
    assert!(e.contains("--features vulkan"), "{e}");
    assert_eq!(
        parse_devices("vulkan", false, false, true).unwrap(),
        vec!["vulkan".to_owned()]
    );
    assert!(
        parse_devices("tpu", true, true, true)
            .unwrap_err()
            .contains("--device")
    );
    assert_eq!(
        parse_kv_resident_list("off, 512,512").unwrap(),
        vec![None, Some(512)]
    );
    assert!(
        parse_kv_resident_list("0")
            .unwrap_err()
            .contains("at least 1 cell")
    );
    assert!(
        parse_kv_resident_list("many")
            .unwrap_err()
            .contains("off or a number")
    );
}

// covers S14-R024
#[test]
fn a_window_is_only_paired_with_a_device_and_the_bench_gets_the_flags() {
    let c = candidates(
        &[(1, None)],
        &["auto".into()],
        &["cpu".into(), "gpu".into()],
        &[None, Some(256)],
    );
    assert_eq!(
        c,
        vec![
            cand(1, "auto"),
            dev(1, "gpu", None),
            dev(1, "gpu", Some(256))
        ]
    );
    let args = tune::bench_args("m.gguf", &dev(2, "gpu", Some(256)), 8, 4, 1).join(" ");
    assert!(args.contains("--device gpu"), "{args}");
    assert!(args.contains("--kv-resident 256"), "{args}");
    let plain = tune::bench_args("m.gguf", &cand(2, "auto"), 8, 4, 1).join(" ");
    assert!(
        plain.contains("--device cpu") && !plain.contains("--kv-resident"),
        "{plain}"
    );
}

// covers S14-R024
#[test]
fn the_backup_stamp_is_utc_and_calendar_correct() {
    use std::time::{Duration, UNIX_EPOCH};
    assert_eq!(
        utc_stamp(UNIX_EPOCH + Duration::from_secs(1_000_000_000)),
        "20010909-014640"
    );
    // 2024-02-29 00:00:00 UTC, a leap day
    assert_eq!(
        utc_stamp(UNIX_EPOCH + Duration::from_secs(1_709_164_800)),
        "20240229-000000"
    );
    assert_eq!(utc_stamp(UNIX_EPOCH), "19700101-000000");
}

const CONFIG: &str = "# my strata settings: keep this comment\n[model]\nthreads = 2\n\n[device]\nvram_reserve_mib = 700\n";

// covers S14-R024
#[test]
fn write_keeps_a_timestamped_backup_and_the_comments_and_other_keys() {
    use std::time::{Duration, UNIX_EPOCH};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    std::fs::write(&path, CONFIG).unwrap();
    check_config(&path).unwrap();
    let now = UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let edits = config_edits(&dev(4, "gpu", None), ALL);
    let w = write_config(&path, &edits, now).unwrap();
    assert!(w.changed);
    let backup = w.backup.clone().unwrap();
    assert!(
        backup.ends_with("config.toml.bak-20010909-014640"),
        "{backup:?}"
    );
    assert_eq!(
        std::fs::read_to_string(&backup).unwrap(),
        CONFIG,
        "the backup is the old file"
    );
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(
        text.contains("# my strata settings: keep this comment"),
        "{text}"
    );
    assert!(text.contains("vram_reserve_mib = 700"), "{text}");
    let cfg = strata_config::Config::from_toml(&text).unwrap();
    assert_eq!(cfg.model.threads, Some(4));
    assert_eq!(cfg.device.kind.as_deref(), Some("gpu"));
    assert_eq!(
        cfg.model.prefill.as_ref().map(|p| p.spelling()),
        Some("auto".to_owned())
    );
    assert!(cfg.device.kv_resident.is_none());

    // a second write of the same values changes nothing and keeps no second backup
    let again = write_config(&path, &edits, now).unwrap();
    assert!(!again.changed);
    assert!(again.backup.is_none());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);

    // a window is written, and a backup name that is taken gets a numbered suffix
    std::fs::write(dir.path().join("config.toml.bak-20010909-014641"), b"taken").unwrap();
    let later = UNIX_EPOCH + Duration::from_secs(1_000_000_001);
    let w = write_config(&path, &config_edits(&dev(4, "gpu", Some(512)), ALL), later).unwrap();
    assert!(
        w.backup
            .unwrap()
            .ends_with("config.toml.bak-20010909-014641.1")
    );
    let cfg = strata_config::Config::from_toml(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(cfg.device.kv_resident, Some(512));
}

// covers S14-R024
#[test]
fn a_config_the_parser_refuses_is_not_written_and_gets_no_backup() {
    use std::time::SystemTime;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    std::fs::write(&path, CONFIG).unwrap();
    let bad = vec![Edit::Str("device.kind", "tpu".into())];
    let e = write_config(&path, &bad, SystemTime::now()).unwrap_err();
    assert!(
        e.contains("does not validate") && e.contains("nothing was written"),
        "{e}"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), CONFIG);
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .map(|d| d.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        vec!["config.toml".to_owned()],
        "no backup and no temp file"
    );
    // a missing or broken file is named before any measuring
    assert!(
        check_config(&dir.path().join("none.toml"))
            .unwrap_err()
            .contains("--config")
    );
    std::fs::write(dir.path().join("broken.toml"), "model = [").unwrap();
    assert!(check_config(&dir.path().join("broken.toml")).is_err());
}

// covers S14-R024
#[test]
fn the_real_command_refuses_the_device_and_write_flags_before_any_child() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    std::fs::write(&model, b"not read").unwrap();
    let m = model.to_str().unwrap();
    let run = |extra: &[&str]| {
        let mut args = vec!["tune", "--model", m];
        args.extend_from_slice(extra);
        Command::new(env!("CARGO_BIN_EXE_strata"))
            .args(args)
            .output()
            .unwrap()
    };
    let mut cases: Vec<(&[&str], &str)> = vec![
        (&["--write"], "--write needs --config"),
        (&["--kv-resident", "256"], "needs a device other than cpu"),
        (
            &["--vram-budget-mib", "4096"],
            "needs a device other than cpu",
        ),
        (&["--device", "tpu"], "--device"),
    ];
    // without the gpu feature `--device gpu` is refused up front; `scripts/ci.sh` also runs with it, where the
    // device kind is built in and the case does not apply (the child would then fail at the GGUF open instead)
    if !cfg!(feature = "gpu") {
        cases.push((&["--device", "gpu"], "--features gpu"));
    }
    for (args, want) in cases {
        let o = run(args);
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains(want), "{args:?}: {err}");
    }
    let cfg = dir.path().join("config.toml");
    std::fs::write(&cfg, "model = [").unwrap();
    let o = run(&["--write", "--config", cfg.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(std::fs::read_to_string(&cfg).unwrap(), "model = [");
}

// covers S14-R024
#[test]
fn the_real_command_writes_the_recommendation_with_a_backup() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_model(dir.path(), "tiny.gguf", 11);
    let cfg = dir.path().join("config.toml");
    std::fs::write(&cfg, CONFIG).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "tune",
            "--model",
            model.to_str().unwrap(),
            "--threads",
            "1",
            "--prefill",
            "auto",
            "--prompt-tokens",
            "8",
            "--gen",
            "4",
            "--reps",
            "1",
            "--write",
            "--config",
            cfg.to_str().unwrap(),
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
    assert_eq!(v["written"], true);
    let backup = v["backup"].as_str().unwrap();
    assert_eq!(std::fs::read_to_string(backup).unwrap(), CONFIG);
    let text = std::fs::read_to_string(&cfg).unwrap();
    let parsed = strata_config::Config::from_toml(&text).unwrap();
    assert_eq!(parsed.model.threads, Some(1));
    // no --device was given, so the config's device.kind (absent in CONFIG) is not written
    assert!(parsed.device.kind.is_none(), "{text}");
    assert!(text.contains("keep this comment"));
}

// covers S14-R024
#[test]
fn a_threads_only_write_keeps_the_device_kind_and_the_window_of_the_config() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_model(dir.path(), "tiny.gguf", 13);
    let cfg = dir.path().join("config.toml");
    let gpu_config = "[model]\nthreads = 2\n\n[device]\nkind = \"gpu\"\nkv_resident = 512\n";
    std::fs::write(&cfg, gpu_config).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "tune",
            "--model",
            model.to_str().unwrap(),
            "--threads",
            "1",
            "--prefill",
            "auto",
            "--prompt-tokens",
            "8",
            "--gen",
            "4",
            "--reps",
            "1",
            "--write",
            "--config",
            cfg.to_str().unwrap(),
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
    let text = std::fs::read_to_string(&cfg).unwrap();
    let parsed = strata_config::Config::from_toml(&text).unwrap();
    assert_eq!(
        parsed.model.threads,
        Some(1),
        "the swept setting is written"
    );
    assert_eq!(parsed.device.kind.as_deref(), Some("gpu"), "{text}");
    assert_eq!(parsed.device.kv_resident, Some(512), "{text}");
}

/// covers S14-R024
#[test]
fn physical_cores_is_unknown_or_within_the_logical_count() {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    if let Some(p) = physical_cores() {
        assert!((1..=logical).contains(&p), "{p} of {logical}");
    }
}

// covers S14-R024, S27-R011: `auto` is what was asked for and what is recommended; what ran is said beside it
#[test]
fn a_candidate_on_auto_shows_the_engine_that_ran() {
    let cands = [
        dev(8, "auto", None),
        dev(4, "auto", None),
        dev(2, "auto", None),
    ];
    let outcomes = sweep(&cands, &mut |c| match c.threads {
        8 => Ok(bench_json(9.0, 1.0).replacen('{', "{\"engine\": \"vulkan\", ", 1)),
        4 => Ok(bench_json(5.0, 1.0).replacen('{', "{\"engine\": \"cpu\", ", 1)),
        _ => Err("child exited 1".into()),
    });
    let v = tune::to_json("m.gguf", &outcomes, None);
    for (i, engine) in [Some("vulkan"), Some("cpu"), None].into_iter().enumerate() {
        let c = &v["candidates"][i];
        assert_eq!(c["device"], "auto", "{c}");
        assert_eq!(c.get("engine"), Some(&serde_json::json!(engine)), "{c}");
    }
    assert_eq!(v["recommended"]["device"], "auto");
    let text = tune::render_human("m.gguf", &outcomes, None, ALL);
    let rows: Vec<&str> = text.lines().filter(|l| l.contains(" auto ")).collect();
    assert!(rows[0].contains("vulkan"), "{text}");
    assert!(rows[1].contains("cpu"), "{text}");
    assert!(text.contains("--device auto"), "{text}");
    let edits = config_edits(&best(&outcomes).unwrap().candidate, ALL);
    assert!(edits.contains(&Edit::Str("device.kind", "auto".into())));
}
