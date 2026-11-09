//! S17f-R011 at the server boundary: the CPU engine loads a `deepseek2` file, generates the same greedy tokens as the engine's
//! own loop, refuses MTP with a plain message and refuses session files (the slot format has no MLA cache layout, S17f-U3). The
//! tokenizer is the gpt2 test vocabulary of the other fixtures.
#![allow(missing_docs)]

// the tiny random Deepseek2 fixture from the engine tests (included from its file, not copied; tokenizer keys added
// through its `meta` hook)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::deepseek2::Deepseek2;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::sampler::SamplerParams;
use strata_gguf::{GgufSet, Value};
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenRequest, Prefill};

const PROMPT: [u32; 6] = [5, 17, 3, 9, 41, 2];

fn greedy(max_new: usize, ids: Vec<u32>) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

/// Writes the tiny deepseek2 model, with a tokenizer and chat template (the CPU engine needs both), to a unique file.
fn fixture(tag: &str) -> PathBuf {
    fixture_with(tag, false)
}

fn fixture_with(tag: &str, dsa: bool) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = common::tiny_deepseek2_opts(
        11,
        &common::Deepseek2Opts {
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
            dsa,
            ..common::Deepseek2Opts::default()
        },
    );
    let path =
        std::env::temp_dir().join(format!("strata-ds2srv-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The greedy continuation computed by the engine alone (no server, no cache, no chunking beyond the prompt).
fn engine_greedy(path: &Path, n: usize) -> Vec<u32> {
    let set = GgufSet::open(path).unwrap();
    let m = Deepseek2::load(&set).unwrap();
    let mut st = m.new_state();
    let mut logits = m.forward_batch(&mut st, &PROMPT).unwrap();
    let mut out = Vec::new();
    for _ in 0..n {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        out.push(best as u32);
        logits = m.forward(&mut st, best as u32).unwrap();
    }
    out
}

// covers S17f-R011
#[test]
fn serve_generates_the_engine_greedy_tokens() {
    let path = fixture("gen");
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    let mut out = Vec::new();
    e.generate(
        &greedy(6, PROMPT.to_vec()),
        &AtomicBool::new(false),
        &mut |t| out.push(t),
    )
    .unwrap();
    let want = engine_greedy(&path, 6);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(out.len(), 6, "the fixture must generate a full reply");
    assert_eq!(out, want);
}

// covers S17f-R011
#[test]
fn mtp_is_refused_for_deepseek2_with_a_message() {
    let path = fixture("refuse");
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    let mtp_msg = match e.with_mtp(&path) {
        Err(err) => err.to_string(),
        Ok(_) => panic!("--mtp must be refused for deepseek2"),
    };
    std::fs::remove_file(&path).unwrap();
    assert!(mtp_msg.contains("qwen4exp"), "{mtp_msg}");
}

// covers S17f-R011
#[test]
fn sessions_are_refused_with_a_sentence_not_saved_wrongly() {
    let path = fixture("slot");
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    e.generate(
        &greedy(2, PROMPT.to_vec()),
        &AtomicBool::new(false),
        &mut |_| {},
    )
    .unwrap();
    let slot = std::env::temp_dir().join(format!("strata-ds2srv-slot-{}.bin", std::process::id()));
    let err = e
        .slot_save(&slot)
        .expect_err("a deepseek2 session must be refused");
    let text = format!("{err:?}");
    assert!(text.contains("deepseek2") && text.contains("MLA"), "{text}");
    assert!(!slot.exists(), "nothing is written");
    std::fs::remove_file(&path).unwrap();
}

// covers S17g-R011
#[test]
fn v32_serves_the_engine_greedy_tokens_and_refuses_sessions() {
    // a prompt longer than the indexer's top_k (3), so the sparse path runs
    let path = fixture_with("dsa", true);
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    let mut out = Vec::new();
    e.generate(
        &greedy(6, PROMPT.to_vec()),
        &AtomicBool::new(false),
        &mut |t| out.push(t),
    )
    .unwrap();
    let want = engine_greedy(&path, 6);
    assert_eq!(out.len(), 6);
    assert_eq!(out, want);
    let slot = std::env::temp_dir().join(format!("strata-ds32srv-slot-{}.bin", std::process::id()));
    assert!(
        e.slot_save(&slot).is_err(),
        "sessions are refused like deepseek2"
    );
    assert!(!slot.exists());
    std::fs::remove_file(&path).unwrap();
}

/// The tiny deepseek4 model with the same tokenizer and template as [`fixture`].
fn fixture_v4(tag: &str) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = common::tiny_deepseek4_opts(
        13,
        &common::Deepseek4Opts {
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
            ..common::Deepseek4Opts::default()
        },
    );
    let path =
        std::env::temp_dir().join(format!("strata-ds4srv-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

// covers S17h-R011
#[test]
fn v4_serves_the_engine_greedy_tokens_and_refuses_sessions_and_mtp() {
    // a prompt of 150 tokens: past the first 4-ratio blocks and the window, and one 128-ratio block
    let path = fixture_v4("gen");
    let prompt: Vec<u32> = (0..150u32).map(|i| (i * 7 + 3) % 90).collect();
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    let mut out = Vec::new();
    e.generate(
        &greedy(5, prompt.clone()),
        &AtomicBool::new(false),
        &mut |t| out.push(t),
    )
    .unwrap();
    // the engine alone
    let set = GgufSet::open(&path).unwrap();
    let m = Deepseek4::load(&set).unwrap();
    let mut st = m.new_state();
    let mut logits = m.forward_batch(&mut st, &prompt).unwrap();
    let mut want = Vec::new();
    for _ in 0..5 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        want.push(best as u32);
        logits = m.forward(&mut st, best as u32).unwrap();
    }
    assert_eq!(out.len(), 5);
    assert_eq!(out, want);
    let slot = std::env::temp_dir().join(format!("strata-ds4srv-slot-{}.bin", std::process::id()));
    let err = e
        .slot_save(&slot)
        .expect_err("a deepseek4 session must be refused");
    assert!(format!("{err:?}").contains("deepseek4"), "{err:?}");
    assert!(!slot.exists());
    assert!(e.with_mtp(&path).is_err(), "--mtp is refused");
    drop(set);
    std::fs::remove_file(&path).unwrap();
}
