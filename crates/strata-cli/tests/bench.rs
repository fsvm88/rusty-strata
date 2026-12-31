//! S14-R019..R023: `strata bench` (the measurement library over `MockEngine`, and the real binary on a tiny synthetic
//! `qwen35moe` file loaded by the reference CPU engine).
#![allow(missing_docs)]

mod support;

use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use strata_cli::bench::{
    self, Plan, Settings, WINDOW_TOKENS, decode_tok_s, prefill_tok_s, summarize, window_rates,
    window_summary,
};
use strata_engine::offload::StoreState;
use strata_server::engine::{
    Engine, EngineError, GenRequest, GenStats, MockEngine, Phase, StepStats,
};
use strata_template::ChatTemplate;
use strata_tok::Tokenizer;

fn settings(draft_len: usize) -> Settings {
    Settings {
        model: "mock".into(),
        threads: None,
        prefill: "auto".into(),
        kv: "f32".into(),
        draft_len,
        load_s: 0.0,
        engine: "cpu".into(),
        kv_resident: None,
        note: None,
    }
}

fn mock(delay_us: u64) -> MockEngine {
    let text = "abcdefghijklmnopqrstuvwxyz0123456789 ".repeat(8);
    let mut m = MockEngine::new(&[text.as_str()]);
    m.delay = std::time::Duration::from_micros(delay_us);
    m
}

/// `MockEngine` with the draft, phase and stop fields the mock does not fill in (the bench reads them).
struct Scripted {
    inner: MockEngine,
    proposed: usize,
    accepted: usize,
    drafter: Option<&'static str>,
    windows: Option<u64>,
    phase: Option<f64>,
    stop_after: Option<usize>,
}

impl Engine for Scripted {
    fn model_name(&self) -> &str {
        "scripted"
    }
    fn max_context(&self) -> usize {
        4096
    }
    fn tokenizer(&self) -> &Tokenizer {
        self.inner.tokenizer()
    }
    fn chat_template(&self) -> &ChatTemplate {
        self.inner.chat_template()
    }
    fn generate(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        let mut st = self.inner.generate(req, cancel, on_token)?;
        if let Some(n) = self.stop_after {
            st.completion_tokens = st.completion_tokens.min(n);
        }
        st.draft_proposed = self.proposed;
        st.draft_accepted = self.accepted;
        let mut steps = StepStats {
            drafter: self.drafter,
            spec_rounds: self.windows,
            ..StepStats::default()
        };
        if let Some(s) = self.phase {
            steps.add_phase(Phase::LayersCpu, s);
        }
        st.steps = steps;
        Ok(st)
    }
}

fn scripted(proposed: usize, accepted: usize, drafter: Option<&'static str>) -> Scripted {
    Scripted {
        inner: mock(0),
        proposed,
        accepted,
        drafter,
        windows: Some(2),
        phase: None,
        stop_after: None,
    }
}

// covers S14-R020
#[test]
fn summaries_and_rates_follow_the_definitions() {
    let odd = summarize(&[3.0, 1.0, 2.0]).unwrap();
    assert_eq!((odd.median, odd.min, odd.max), (2.0, 1.0, 3.0));
    let even = summarize(&[4.0, 1.0, 2.0, 3.0]).unwrap();
    assert_eq!(even.median, 2.5);
    assert!(summarize(&[]).is_none());
    // prefill: tokens read over time to the first token
    assert_eq!(prefill_tok_s(100, 2.0), Some(50.0));
    assert_eq!(prefill_tok_s(0, 2.0), None);
    // decode: (produced - 1) over (total - ttft); no rate with fewer than two tokens
    assert_eq!(decode_tok_s(5, 0.1, 0.5), Some(10.0));
    assert_eq!(decode_tok_s(1, 0.1, 0.5), None);
    assert_eq!(decode_tok_s(5, 0.5, 0.5), None);
}

// covers S14-R019
#[test]
fn the_plan_ranges_are_checked_with_a_sentence() {
    let ok = Plan {
        prompt_tokens: 1,
        gen_tokens: 2,
        reps: 1,
    };
    assert!(ok.validate().is_ok());
    let bad = |p: usize, g: usize, r: usize| {
        Plan {
            prompt_tokens: p,
            gen_tokens: g,
            reps: r,
        }
        .validate()
        .unwrap_err()
    };
    assert!(bad(0, 2, 1).contains("--prompt-tokens"));
    assert!(bad(1, 1, 1).contains("--gen must be at least 2"));
    assert!(bad(1, 2, 0).contains("--reps"));
    assert!(bad(1, 2, 21).contains("--reps"));
    assert!(bad(usize::MAX, 2, 1).contains("too large"));
}

// covers S14-R020
#[test]
fn each_prompt_has_exactly_the_asked_length_and_differs_between_repetitions() {
    let m = mock(0);
    let a = bench::prompt_ids(&m, 0, 37).unwrap();
    let b = bench::prompt_ids(&m, 1, 37).unwrap();
    assert_eq!(a.len(), 37);
    assert_eq!(b.len(), 37);
    assert_ne!(a[0], b[0], "repetitions must not share a prefix");
    // a prompt longer than the bench text is cycled, not cut short
    assert_eq!(bench::prompt_ids(&m, 0, 5000).unwrap().len(), 5000);
}

// covers S14-R020
#[test]
fn a_run_times_every_repetition_and_reports_both_rates() {
    let m = mock(200);
    let plan = Plan {
        prompt_tokens: 16,
        gen_tokens: 6,
        reps: 3,
    };
    let rep = bench::run(&m, &plan, settings(0)).unwrap();
    assert_eq!(rep.reps.len(), 3);
    assert!(rep.reps.iter().all(|r| r.prompt_tokens == 16));
    assert!(
        rep.reps
            .iter()
            .all(|r| r.ttft_s > 0.0 && r.total_s >= r.ttft_s)
    );
    let decode = rep.decode().expect("six tokens give a decode rate");
    assert!(decode.median > 0.0 && decode.min <= decode.median && decode.median <= decode.max);
    assert!(rep.prefill().is_some());
    // the mock's prefix reuse is accounted for: the reported cache count is what the engine said
    let sum: usize = rep.reps.iter().map(|r| r.stats.cached_tokens).sum();
    assert_eq!(rep.cached_tokens(), sum);
    // each request is a fresh greedy request with the cache checkpoints off
    let seen = m.seen.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert!(seen.iter().all(|r| !r.checkpoint && r.max_new == 6));
}

// covers S14-R021
#[test]
fn drafts_are_summed_and_acceptance_is_null_without_a_drafter() {
    let plan = Plan {
        prompt_tokens: 8,
        gen_tokens: 4,
        reps: 2,
    };
    let rep = bench::run(&scripted(4, 3, Some("mtp")), &plan, settings(3)).unwrap();
    let (drafter, proposed, accepted, windows) = rep.drafts();
    assert_eq!(drafter, Some("mtp"));
    assert_eq!((proposed, accepted, windows), (8, 6, Some(4)));
    assert_eq!(rep.acceptance(), Some(0.75));
    let v = rep.to_json();
    assert_eq!(v["draft"]["acceptance"], 0.75);
    assert!(rep.render_human().contains("75.0% acceptance"));

    let none = bench::run(&scripted(0, 0, None), &plan, settings(0)).unwrap();
    assert_eq!(none.acceptance(), None);
    assert!(none.to_json()["draft"]["acceptance"].is_null());
    assert!(none.render_human().contains("none (no drafter)"));
}

// covers S14-R022
#[test]
fn the_kv_window_is_null_and_the_engine_phases_are_summed() {
    let plan = Plan {
        prompt_tokens: 8,
        gen_tokens: 4,
        reps: 2,
    };
    let eng = Scripted {
        phase: Some(0.25),
        ..scripted(0, 0, None)
    };
    let rep = bench::run(&eng, &plan, settings(0)).unwrap();
    let v = rep.to_json();
    assert!(v["kv_window"].is_null());
    assert_eq!(v["phases"]["layers_cpu"], 0.5);
    assert!(
        v["phases"].get("embed").is_none(),
        "unmeasured phases are absent"
    );
    assert!(
        rep.notes()
            .iter()
            .any(|n| n.starts_with("KV window: not measured"))
    );
}

// covers S14-R022
#[test]
fn a_device_run_with_a_window_names_the_engine_and_the_window() {
    let plan = Plan {
        prompt_tokens: 8,
        gen_tokens: 4,
        reps: 2,
    };
    let s = Settings {
        engine: "vulkan".into(),
        kv_resident: Some(256),
        note: Some("device engine: 12 layers on the device".into()),
        ..settings(0)
    };
    let rep = bench::run(&scripted(0, 0, None), &plan, s).unwrap();
    let v = rep.to_json();
    assert_eq!(v["engine"], "vulkan");
    assert_eq!(v["kv_window"]["cells"], 256);
    let notes = rep.notes();
    assert!(
        notes
            .iter()
            .any(|n| n.starts_with("KV window: 256 cells on the vulkan engine")),
        "{notes:?}"
    );
    assert!(notes.iter().any(|n| n.contains("12 layers on the device")));
    assert!(
        !notes
            .iter()
            .any(|n| n.starts_with("KV window: not measured"))
    );
    // a device run without a window keeps the full cache and says so
    let full = bench::run(
        &scripted(0, 0, None),
        &plan,
        Settings {
            engine: "vulkan".into(),
            ..settings(0)
        },
    )
    .unwrap();
    assert!(full.to_json()["kv_window"].is_null());
    assert!(
        full.notes()
            .iter()
            .any(|n| n == "KV window: none (the vulkan engine keeps its full cache)")
    );
}

// covers S14-R019
#[test]
fn the_device_flags_are_checked_before_any_engine_is_built() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_model(dir.path(), "tiny.gguf", 7);
    let m = model.to_str().unwrap();
    let run = |extra: &[&str]| {
        let mut args = vec!["bench", "--model", m];
        args.extend_from_slice(extra);
        Command::new(env!("CARGO_BIN_EXE_strata"))
            .args(args)
            .output()
            .unwrap()
    };
    let cases: [(&[&str], &str); 6] = [
        (&["--device", "tpu"], "--device"),
        (&["--vram-budget-mib", "4096"], "uses no VRAM"),
        (&["--expert-cache-mib", "0"], "experts on the card"),
        (&["--device", "cpu", "--kv-resident", "4"], "device-only"),
        (&["--kv-resident", "4"], "--device vulkan or auto"),
        (
            &["--device", "vulkan", "--kv-resident", "0"],
            "at least 1 cell",
        ),
    ];
    for (args, want) in cases {
        let o = run(args);
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains(want), "{args:?}: {err}");
    }
}

// covers S14-R020
#[test]
fn a_short_stop_and_cached_tokens_are_reported_as_notes() {
    let plan = Plan {
        prompt_tokens: 8,
        gen_tokens: 6,
        reps: 1,
    };
    let eng = Scripted {
        stop_after: Some(2),
        ..scripted(0, 0, None)
    };
    let rep = bench::run(&eng, &plan, settings(0)).unwrap();
    assert!(rep.decode().is_some(), "two tokens still give a rate");
    assert!(
        rep.notes()
            .iter()
            .any(|n| n.contains("stopped after 2 of 6"))
    );
    // one token only: no decode rate, and the JSON says null
    let eng1 = Scripted {
        stop_after: Some(1),
        ..scripted(0, 0, None)
    };
    let rep1 = bench::run(&eng1, &plan, settings(0)).unwrap();
    assert!(rep1.decode().is_none());
    assert!(rep1.to_json()["decode_tok_s"].is_null());
}

// covers S14-R023
#[test]
fn the_json_has_the_documented_fields_and_the_human_report_names_each_number() {
    let plan = Plan {
        prompt_tokens: 8,
        gen_tokens: 4,
        reps: 2,
    };
    let rep = bench::run(&mock(100), &plan, settings(0)).unwrap();
    let v = rep.to_json();
    for key in [
        "ok",
        "model",
        "engine",
        "prompt_tokens",
        "gen_tokens",
        "reps",
        "load_s",
        "threads",
        "prefill",
        "kv",
        "prefill_tok_s",
        "decode_tok_s",
        "ttft_s",
        "draft",
        "kv_window",
        "phases",
        "cached_tokens",
        "notes",
        "rep_details",
    ] {
        assert!(v.get(key).is_some(), "missing {key}: {v}");
    }
    assert_eq!(v["engine"], "cpu");
    assert_eq!(v["reps"], 2);
    assert_eq!(v["rep_details"].as_array().unwrap().len(), 2);
    let text = rep.render_human();
    for word in [
        "prefill",
        "decode",
        "ttft",
        "draft",
        "KV window: not measured",
    ] {
        assert!(text.contains(word), "{word} missing from {text}");
    }
}

// covers S14-R019
#[test]
fn the_real_binary_runs_bench_on_a_tiny_synthetic_model() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_model(dir.path(), "tiny.gguf", 7);
    let out = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "bench",
            "--model",
            model.to_str().unwrap(),
            "--prompt-tokens",
            "8",
            "--gen",
            "4",
            "--reps",
            "2",
            "--output",
            "json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout: {} stderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout is only JSON");
    assert_eq!(v["ok"], true);
    assert_eq!(v["engine"], "cpu");
    assert_eq!(v["reps"], 2);
    // the prompt cache is off for the bench, so the real engine reuses nothing (S14-R020)
    assert_eq!(v["cached_tokens"], 0);
    assert!(v["kv_window"].is_null());
    assert!(v["load_s"].as_f64().unwrap() >= 0.0);
}

// covers S14-R019
#[test]
fn bench_refuses_bad_arguments_with_exit_2() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_model(dir.path(), "tiny.gguf", 7);
    let m = model.to_str().unwrap();
    let run = |extra: &[&str]| {
        let mut args = vec!["bench", "--model", m];
        args.extend_from_slice(extra);
        Command::new(env!("CARGO_BIN_EXE_strata"))
            .args(args)
            .output()
            .unwrap()
    };
    let cases: [(&[&str], &str); 6] = [
        (&["--gen", "1"], "--gen must be at least 2"),
        (&["--reps", "0"], "--reps"),
        (&["--kv-resident", "4"], "device-only"),
        (&["--kv", "bogus"], "--kv"),
        (&["--prefill", "0"], "--prefill"),
        (
            &["--prompt-tokens", "8", "--gen", "4", "--context", "4"],
            "--context 4",
        ),
    ];
    for (args, want) in cases {
        let o = run(args);
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains(want), "{args:?}: {err}");
    }
    let o = run(&["--output", "xml"]);
    assert_eq!(o.status.code(), Some(2));
}

// covers S14-R019
#[test]
fn bench_reports_a_model_that_does_not_open_as_one_sentence() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("not-a-model.gguf");
    std::fs::write(&model, b"this is not a GGUF file").unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args([
            "bench",
            "--model",
            model.to_str().unwrap(),
            "--output",
            "json",
        ])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).expect("json error object");
    assert_eq!(v["ok"], false);
    assert!(v["error"].as_str().is_some_and(|s| !s.is_empty()));
}

// covers S14-R027
#[test]
fn decode_windows_are_whole_32_token_windows_after_the_first_token() {
    assert_eq!(WINDOW_TOKENS, 32);
    // token i at i * 10 ms, then token 33.. at 20 ms steps: window 0 at 100 tok/s, window 1 at 50 tok/s
    let mut t: Vec<f64> = (0..=32).map(|i| f64::from(i) * 0.01).collect();
    t.extend((1..=32).map(|i| 0.32 + f64::from(i) * 0.02));
    assert_eq!(t.len(), 65);
    let r = window_rates(&t, 32);
    assert_eq!(r.len(), 2);
    assert!(
        (r[0] - 100.0).abs() < 1e-9 && (r[1] - 50.0).abs() < 1e-9,
        "{r:?}"
    );
    // a partial last window is dropped; 32 tokens (31 after the first) make no window
    assert_eq!(window_rates(&t[..64], 32).len(), 1);
    assert!(window_rates(&t[..32], 32).is_empty());
    assert!(window_rates(&[], 32).is_empty());
    // a window whose clock did not move is skipped, not infinite
    assert!(window_rates(&[0.0; 33], 32).is_empty());
}

// covers S14-R027
#[test]
fn the_window_summary_is_the_median_and_the_nearest_rank_p10() {
    let xs: Vec<f64> = (1..=20).rev().map(f64::from).collect();
    let s = window_summary(&xs).unwrap();
    assert_eq!((s.count, s.median, s.p10), (20, 10.5, 2.0));
    let s = window_summary(&[7.0]).unwrap();
    assert_eq!((s.count, s.median, s.p10), (1, 7.0, 7.0));
    let s = window_summary(&(1..=11).map(f64::from).collect::<Vec<_>>()).unwrap();
    assert_eq!((s.median, s.p10), (6.0, 2.0));
    assert!(window_summary(&[]).is_none());
}

// covers S14-R027
#[test]
fn a_run_reports_pooled_decode_windows_in_both_outputs() {
    let plan = Plan {
        prompt_tokens: 8,
        gen_tokens: 70,
        reps: 2,
    };
    let rep = bench::run(&mock(200), &plan, settings(0)).unwrap();
    assert!(rep.reps.iter().all(|r| r.token_times.len() == 70));
    let w = rep
        .windows()
        .expect("70 tokens make two windows a repetition");
    assert_eq!(w.count, 4);
    assert!(w.p10 > 0.0 && w.p10 <= w.median);
    let v = rep.to_json();
    assert_eq!(v["decode_windows"]["tokens"], 32);
    assert_eq!(v["decode_windows"]["count"], 4);
    let text = rep.render_human();
    assert!(
        text.contains("windows  median")
            && text.contains("p10")
            && text.contains("4 windows of 32 tokens"),
        "{text}"
    );
    // too short for one window: null and n/a
    let short = Plan {
        prompt_tokens: 8,
        gen_tokens: 6,
        reps: 1,
    };
    let rep = bench::run(&mock(0), &short, settings(0)).unwrap();
    assert!(rep.windows().is_none());
    assert!(rep.to_json()["decode_windows"].is_null());
    assert!(rep.render_human().contains("windows  n/a"));
}

/// An engine whose expert store is in the next of `states` after each repetition.
struct Storing(Scripted, Vec<StoreState>, AtomicUsize);

impl Engine for Storing {
    fn model_name(&self) -> &str {
        self.0.model_name()
    }
    fn max_context(&self) -> usize {
        self.0.max_context()
    }
    fn tokenizer(&self) -> &Tokenizer {
        self.0.tokenizer()
    }
    fn chat_template(&self) -> &ChatTemplate {
        self.0.chat_template()
    }
    fn generate(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        self.2.fetch_add(1, Ordering::Relaxed);
        self.0.generate(req, cancel, on_token)
    }
    fn store_state(&self) -> Option<StoreState> {
        let done = self.2.load(Ordering::Relaxed);
        self.1.get(done.checked_sub(1)?).copied()
    }
}

// covers S14-R023: the rates are mixed also when the store has come back by the end
#[test]
fn a_store_lost_in_any_repetition_is_a_note() {
    use StoreState::{Dropped, On};
    let plan = Plan {
        prompt_tokens: 8,
        gen_tokens: 4,
        reps: 3,
    };
    for (states, lost) in [([On, Dropped, On], true), ([On, On, On], false)] {
        let engine = Storing(scripted(0, 0, None), states.to_vec(), AtomicUsize::new(0));
        let rep = bench::run(&engine, &plan, settings(0)).unwrap();
        let v = rep.to_json();
        assert_eq!(v["expert_store"]["state"], "on", "{v}");
        let said = rep
            .notes()
            .iter()
            .any(|n| n.starts_with("expert store: dropped"));
        assert_eq!(said, lost, "{states:?}: {:?}", rep.notes());
    }
}
