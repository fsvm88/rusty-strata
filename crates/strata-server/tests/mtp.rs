//! The MTP draft layer through the CPU engine (spec S06-R016): the text with `--mtp` equals the text without drafts,
//! drafts are really proposed, and a wrong file or model is refused at configuration or load time, never by a panic.
#![allow(missing_docs)]

// the synthetic engine fixtures (tiny qwen4exp and qwen35moe models, MTP draft files)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use common::{MtpFixture, tiny_mtp_file};
use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenRequest, Prefill};

/// The tiny qwen4exp model with a tokenizer and chat template, written to a file unique to `tag`.
fn main_fixture(tag: &str) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = common::tiny_qwen4_with(
        11,
        &[
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("qwen35".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            (
                "tokenizer.ggml.merges",
                Value::Array(vec![Value::Str("a b".into())]),
            ),
            (
                "tokenizer.chat_template",
                Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
            ),
        ],
    );
    let path =
        std::env::temp_dir().join(format!("strata-mtpsrv-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

fn prompt(seed: u32) -> Vec<u32> {
    (0..14u32)
        .map(|i| (i * 29 + seed * 11 + 5) % common::N_VOCAB as u32)
        .collect()
}

/// One request on `e`, cold or not; returns the text.
fn run_text(e: &CpuEngine, ids: Vec<u32>, sampling: SamplerParams, max_new: usize) -> Vec<u32> {
    let req = GenRequest {
        ids,
        max_new,
        sampling,
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    };
    let mut out = Vec::new();
    e.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
        .unwrap();
    out
}

fn greedy() -> SamplerParams {
    SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    }
}

fn sampled(seed: u64) -> SamplerParams {
    SamplerParams {
        temperature: 0.9,
        top_k: 20,
        seed,
        ..SamplerParams::default()
    }
}

fn open(main: &Path, drafts: usize) -> CpuEngine {
    CpuEngine::open_lazy(main, "m", 1024)
        .unwrap()
        .with_speculation(drafts)
}

// covers S06-R016
#[test]
fn text_with_the_mtp_drafter_equals_text_without_drafts() {
    let main = main_fixture("eq");
    let mtp = tiny_mtp_file("srv-eq", 5, &MtpFixture::default());
    let plain = open(&main, 0);
    let with = open(&main, 3).with_mtp(&mtp).unwrap();
    for (ids, params) in [
        (prompt(1), greedy()),
        (prompt(2), sampled(9)),
        (prompt(3), sampled(123)),
    ] {
        let want = run_text(&plain, ids.clone(), params, 16);
        assert_eq!(want.len(), 16, "the plain run emits the whole budget");
        let got = run_text(&with, ids, params, 16);
        assert_eq!(got, want);
        let stats = with
            .last_mtp
            .lock()
            .unwrap()
            .expect("the MTP drafter was the draft source");
        assert!(stats.proposed > 0, "non-vacuous: {stats:?}");
    }
    assert!(
        plain.last_mtp.lock().unwrap().is_none(),
        "no MTP drafter without --mtp"
    );
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R016
#[test]
fn a_request_with_mtp_reads_the_prompt_from_the_start() {
    // the prefix snapshots carry no residual rows, so a cache hit would leave the drafter without its cells: with MTP
    // on, the second identical request reuses nothing
    let main = main_fixture("nocache");
    let mtp = tiny_mtp_file("srv-nocache", 5, &MtpFixture::default());
    let e = open(&main, 3).with_mtp(&mtp).unwrap();
    let ids = prompt(4);
    let first = run_text(&e, ids.clone(), greedy(), 8);
    let second = run_text(&e, ids, greedy(), 8);
    assert_eq!(first, second);
    assert_eq!(e.last_reused.load(std::sync::atomic::Ordering::Relaxed), 0);
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R016
#[test]
fn zero_drafts_means_no_mtp_drafter_even_with_a_file() {
    let main = main_fixture("zero");
    let mtp = tiny_mtp_file("srv-zero", 5, &MtpFixture::default());
    let e = open(&main, 0).with_mtp(&mtp).unwrap();
    let got = run_text(&e, prompt(5), greedy(), 8);
    assert_eq!(got.len(), 8);
    assert!(e.last_mtp.lock().unwrap().is_none());
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R016
#[test]
fn a_file_that_is_not_a_draft_file_is_refused_at_configuration() {
    let main = main_fixture("notdraft");
    let err = open(&main, 3).with_mtp(&main).err().expect("refused");
    let msg = err.to_string();
    assert!(msg.contains("not a draft source"), "{msg}");
    assert!(msg.contains("mtp.*"), "{msg}");
    let _ = std::fs::remove_file(&main);
}

/// The tiny qwen4exp model with the draft head embedded in the same file (S17-R006), tokenizer included.
fn embedded_fixture(tag: &str) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = common::tiny_qwen4_embedded_with(
        11,
        &[
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("qwen35".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            (
                "tokenizer.ggml.merges",
                Value::Array(vec![Value::Str("a b".into())]),
            ),
            (
                "tokenizer.chat_template",
                Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
            ),
        ],
        &MtpFixture::default(),
    );
    let path =
        std::env::temp_dir().join(format!("strata-mtpsrv-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

// covers S17-R006
#[test]
fn an_embedded_head_is_the_draft_source_without_the_mtp_flag() {
    // the model file carries `mtp.*` itself: with drafting on and no `--mtp`, it is its own draft source
    let main = embedded_fixture("embedded");
    let plain = open(&main, 0);
    let with = open(&main, 3);
    for (ids, params) in [
        (prompt(1), greedy()),
        (prompt(2), sampled(9)),
        (prompt(3), sampled(123)),
    ] {
        let want = run_text(&plain, ids.clone(), params, 16);
        assert_eq!(want.len(), 16, "the plain run emits the whole budget");
        let got = run_text(&with, ids, params, 16);
        assert_eq!(got, want, "the embedded head leaves the text alone");
        let stats = with
            .last_mtp
            .lock()
            .unwrap()
            .expect("the embedded head was the draft source");
        assert!(stats.proposed > 0, "non-vacuous: {stats:?}");
    }
    // drafting off (0 drafts): the head stays unused
    let quiet = open(&main, 0);
    let got = run_text(&quiet, prompt(1), greedy(), 4);
    assert_eq!(got.len(), 4);
    assert!(quiet.last_mtp.lock().unwrap().is_none());
    let _ = std::fs::remove_file(&main);
}

// covers S17-R006
#[test]
fn a_head_carrying_model_file_is_accepted_as_an_explicit_mtp_file() {
    // `--mtp <the main file>` is the same source as the automatic embedded path
    let main = embedded_fixture("embflag");
    let e = open(&main, 3).with_mtp(&main).unwrap();
    let got = run_text(&e, prompt(4), greedy(), 8);
    assert_eq!(got.len(), 8);
    let stats = e
        .last_mtp
        .lock()
        .unwrap()
        .expect("the head-carrying file was accepted");
    assert!(stats.proposed > 0, "non-vacuous: {stats:?}");
    let _ = std::fs::remove_file(&main);
}

// covers S06-R016
/// The tiny qwen35moe model with a tokenizer, so that it opens: `--mtp` must refuse it.
fn qwen35_fixture() -> Vec<u8> {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    common::tiny_model_with(
        17,
        &[
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("qwen35".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            (
                "tokenizer.ggml.merges",
                Value::Array(vec![Value::Str("a b".into())]),
            ),
            (
                "tokenizer.chat_template",
                Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
            ),
        ],
    )
}

// covers S06-R016
#[test]
fn mtp_needs_a_qwen4exp_model() {
    let qwen35 = std::env::temp_dir().join(format!("strata-mtpsrv-35-{}.gguf", std::process::id()));
    std::fs::write(&qwen35, qwen35_fixture()).unwrap();
    let mtp = tiny_mtp_file("srv-35", 5, &MtpFixture::default());
    let err = open(&qwen35, 3).with_mtp(&mtp).err().expect("refused");
    assert!(err.to_string().contains("qwen4exp"), "{err}");
    let _ = std::fs::remove_file(&qwen35);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R016
#[test]
fn a_draft_file_that_does_not_bind_is_a_load_error_not_a_panic() {
    let main = main_fixture("bind");
    let fx = MtpFixture {
        reshape: Some(("mtp.fc_hidden.weight", vec![64, 32])),
        ..MtpFixture::default()
    };
    let mtp = tiny_mtp_file("srv-bind", 5, &fx);
    let e = open(&main, 3).with_mtp(&mtp).unwrap();
    let err = Engine::load(&e).expect_err("a mis-shaped draft file must not load");
    assert!(err.to_string().contains("mtp.fc_hidden.weight"), "{err}");
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R016
#[test]
fn generate_reports_the_drafts_it_proposed_and_kept() {
    let main = main_fixture("stats");
    let mtp = tiny_mtp_file("srv-stats", 6, &MtpFixture::default());
    let req = |ids: Vec<u32>| GenRequest {
        ids,
        max_new: 16,
        sampling: greedy(),
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    };
    let with = open(&main, 3).with_mtp(&mtp).unwrap();
    let st = with
        .generate(&req(prompt(4)), &AtomicBool::new(false), &mut |_| {})
        .unwrap();
    let s = with
        .last_mtp
        .lock()
        .unwrap()
        .expect("the MTP drafter was the draft source");
    assert!(st.draft_proposed > 0, "non-vacuous: {st:?}");
    assert_eq!(st.draft_proposed, s.proposed);
    assert_eq!(st.draft_accepted, s.accepted);
    assert!(st.draft_accepted <= st.draft_proposed);
    // draft_ns also counts the prefill catch-up (S06-R017), so this holds even without a draft round
    assert!(s.draft_ns > 0, "the draft work was timed");

    let plain = open(&main, 0);
    let st0 = plain
        .generate(&req(prompt(4)), &AtomicBool::new(false), &mut |_| {})
        .unwrap();
    assert_eq!((st0.draft_proposed, st0.draft_accepted), (0, 0));
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R017
#[test]
fn chunked_prefill_with_mtp_holds_at_most_one_residual_row_and_keeps_the_text() {
    // the prompt (14 tokens) takes several prefill passes of 3: each pass's residual rows go into the MTP cache at
    // once, so the drafter never holds more than one row, and the text is the one an unchunked prefill gives
    let main = main_fixture("chunk");
    let mtp = tiny_mtp_file("srv-chunk", 5, &MtpFixture::default());
    let whole = open(&main, 3).with_mtp(&mtp).unwrap();
    let chunked = open(&main, 3).with_mtp(&mtp).unwrap().with_prefill(3);
    for ids in [prompt(6), prompt(7)] {
        let want = run_text(&whole, ids.clone(), greedy(), 12);
        let got = run_text(&chunked, ids, greedy(), 12);
        assert_eq!(got, want);
        let s = chunked
            .last_mtp
            .lock()
            .unwrap()
            .expect("the MTP drafter was the draft source");
        assert!(s.proposed > 0, "non-vacuous: {s:?}");
        assert!(
            s.peak_rows <= 3,
            "held {} rows with 3-token passes",
            s.peak_rows
        );
    }
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R016, S16-R007
#[test]
fn a_draft_vocab_subset_does_not_change_the_mtp_text() {
    // the asset's format (a little-endian i32 id list) and the subset masking: the text is the same with and without
    // the subset, and the drafter still proposes
    let main = main_fixture("dvocab");
    let mtp = tiny_mtp_file("srv-dvocab", 5, &MtpFixture::default());
    let subset = strata_tok::DraftVocab::from_ids((0..common::N_VOCAB as u32).step_by(2).collect());
    let path = std::env::temp_dir().join(format!("strata-draftvocab-{}.bin", std::process::id()));
    std::fs::write(&path, subset.to_bytes()).unwrap();
    let plain = open(&main, 3).with_mtp(&mtp).unwrap();
    let masked = open(&main, 3)
        .with_mtp(&mtp)
        .unwrap()
        .with_mtp_draft_vocab(&path)
        .unwrap();
    for ids in [prompt(6), prompt(7)] {
        let a = run_text(&plain, ids.clone(), greedy(), 16);
        let b = run_text(&masked, ids, greedy(), 16);
        assert_eq!(a, b, "the subset must not change the text");
        let stats = masked.last_mtp.lock().unwrap().expect("the drafter ran");
        assert!(stats.proposed > 0, "non-vacuous: {stats:?}");
    }
    // a file the model cannot express is a load error, not a broken drafter
    let bad =
        std::env::temp_dir().join(format!("strata-draftvocab-bad-{}.bin", std::process::id()));
    std::fs::write(
        &bad,
        strata_tok::DraftVocab::from_ids(vec![i32::MAX as u32]).to_bytes(),
    )
    .unwrap();
    let err = open(&main, 3)
        .with_mtp(&mtp)
        .unwrap()
        .with_mtp_draft_vocab(&bad)
        .err()
        .expect("out-of-vocabulary id refused");
    assert!(err.to_string().contains("outside the vocabulary"), "{err}");
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&bad);
}

// covers S06-R016
#[test]
fn the_adaptive_draft_length_does_not_change_the_text() {
    // S06 Part B: the synthetic drafts are mostly rejected, so the adaptive window proposes fewer tokens than the fixed
    // one while the text stays plain decoding's (draft-only policy, S06-R001).
    let main = main_fixture("adaptive");
    let mtp = tiny_mtp_file("srv-adaptive", 5, &MtpFixture::default());
    let plain = open(&main, 0);
    let fixed = open(&main, 4).with_mtp(&mtp).unwrap();
    let adaptive = open(&main, 4)
        .with_mtp(&mtp)
        .unwrap()
        .with_adaptive_draft(true);
    for ids in [prompt(21), prompt(22)] {
        let want = run_text(&plain, ids.clone(), greedy(), 24);
        assert_eq!(want.len(), 24, "the plain run emits the whole budget");
        let a = run_text(&fixed, ids.clone(), greedy(), 24);
        let b = run_text(&adaptive, ids, greedy(), 24);
        assert_eq!(a, want, "the fixed window's text is plain decoding's");
        assert_eq!(b, want, "the adaptive window's text is plain decoding's");
        let fixed_stats = fixed
            .last_mtp
            .lock()
            .unwrap()
            .expect("the fixed drafter ran");
        let adaptive_stats = adaptive
            .last_mtp
            .lock()
            .unwrap()
            .expect("the adaptive drafter ran");
        assert!(
            adaptive_stats.proposed > 0,
            "non-vacuous: {adaptive_stats:?}"
        );
        assert!(
            adaptive_stats.proposed < fixed_stats.proposed,
            "the low acceptance must shorten the window: adaptive {} vs fixed {}",
            adaptive_stats.proposed,
            fixed_stats.proposed
        );
        assert!(adaptive_stats.accepted <= adaptive_stats.proposed);
    }
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}

// covers S06-R016
#[test]
fn the_min_p_gate_reaches_the_engine_drafter() {
    // S06 Part B: --spec-min-p reaches the engine's MTP drafter; a floor no softmax probability can reach stops every
    // chain, and the text stays plain decoding's either way (draft-only).
    let main = main_fixture("minp");
    let mtp = tiny_mtp_file("srv-minp", 5, &MtpFixture::default());
    let plain = open(&main, 0);
    let opened = open(&main, 4).with_mtp(&mtp).unwrap();
    let gated =
        open(&main, 4)
            .with_mtp(&mtp)
            .unwrap()
            .with_mtp_tuning(strata_engine::mtp::MtpTuning {
                min_p: 1.0,
                ..Default::default()
            });
    for ids in [prompt(31), prompt(32)] {
        let want = run_text(&plain, ids.clone(), greedy(), 16);
        let a = run_text(&opened, ids.clone(), greedy(), 16);
        let b = run_text(&gated, ids, greedy(), 16);
        assert_eq!(a, want, "without the gate the text is plain decoding's");
        assert_eq!(b, want, "with the gate the text is plain decoding's");
        let open_stats = opened.last_mtp.lock().unwrap().expect("the drafter ran");
        assert!(open_stats.proposed > 0, "non-vacuous: {open_stats:?}");
        let gated_stats = gated.last_mtp.lock().unwrap().expect("the drafter ran");
        assert_eq!(
            gated_stats.proposed, 0,
            "a min_p of 1.0 admits no draft: {gated_stats:?}"
        );
    }
    let _ = std::fs::remove_file(&main);
    let _ = std::fs::remove_file(&mtp);
}
