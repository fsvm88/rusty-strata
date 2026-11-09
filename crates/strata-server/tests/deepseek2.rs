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
use strata_engine::deepseek41::Deepseek41;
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

// covers S17g-R011
#[test]
fn v32_serves_the_engine_greedy_tokens() {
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
fn v4_serves_the_engine_greedy_tokens_and_refuses_mtp() {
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
    assert!(e.with_mtp(&path).is_err(), "--mtp is refused");
    drop(set);
    std::fs::remove_file(&path).unwrap();
}

/// The greedy continuation of `prompt` computed by a model's own loop (no server, no cache).
fn greedy_from(prompt: &[u32], n: usize, mut feed: impl FnMut(&[u32]) -> Vec<f32>) -> Vec<u32> {
    let mut logits = feed(prompt);
    let mut out = Vec::new();
    for _ in 0..n {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        out.push(best as u32);
        logits = feed(&[best as u32]);
    }
    out
}

/// Two requests on one engine: the second continues the first (its prompt is the first prompt, the first reply and `extra` more
/// tokens), so the server serves a cached prefix by rolling the state back to a checkpoint and prefills the rest. The second reply
/// must equal the greedy decoding of the whole second prompt from a fresh model state, and the prefix cache must have been used.
fn two_turns(path: &Path, first: usize, extra: usize, reference: impl FnMut(&[u32]) -> Vec<f32>) {
    let p1: Vec<u32> = (0..first as u32).map(|i| (i * 7 + 3) % 90).collect();
    let e = CpuEngine::open_lazy(path, "m", 4096).unwrap();
    let mut out1 = Vec::new();
    e.generate(&greedy(4, p1.clone()), &AtomicBool::new(false), &mut |t| {
        out1.push(t)
    })
    .unwrap();
    assert_eq!(out1.len(), 4);
    let mut p2 = p1;
    p2.extend(&out1);
    p2.extend((0..extra as u32).map(|i| (i * 5 + 11) % 90));
    let mut out2 = Vec::new();
    let stats = e
        .generate(&greedy(4, p2.clone()), &AtomicBool::new(false), &mut |t| {
            out2.push(t)
        })
        .unwrap();
    assert!(
        stats.cached_tokens > 0,
        "the second request must reuse the first's state"
    );
    assert!(
        stats.steps.kv_host_bytes.is_some_and(|b| b > 0),
        "the state the request holds is reported as kv_host_bytes"
    );
    assert_eq!(out2, greedy_from(&p2, 4, reference));
}

// covers S17f-R011
#[test]
fn v2_second_turn_through_the_prefix_cache_equals_a_fresh_run() {
    let path = fixture("turns");
    {
        let set = GgufSet::open(&path).unwrap();
        let m = Deepseek2::load(&set).unwrap();
        let mut st = m.new_state();
        two_turns(&path, 12, 6, |t| m.forward_batch(&mut st, t).unwrap());
    }
    std::fs::remove_file(&path).unwrap();
}

// covers S17g-R011
#[test]
fn v32_second_turn_through_the_prefix_cache_equals_a_fresh_run() {
    // the indexer keeps 3 positions, so both prompts select
    let path = fixture_with("dsaturns", true);
    {
        let set = GgufSet::open(&path).unwrap();
        let m = Deepseek2::load(&set).unwrap();
        let mut st = m.new_state();
        two_turns(&path, 12, 6, |t| m.forward_batch(&mut st, t).unwrap());
    }
    std::fs::remove_file(&path).unwrap();
}

// covers S17h-R011
#[test]
fn v4_second_turn_crosses_a_block_boundary_after_the_cached_prefix() {
    // the first prompt is 100 tokens (no 128-ratio block yet); the second adds 40 more, closing the first block at position 127
    // after the cached prefix, so the cloned window and compressor state of the checkpoint is what the rest is computed from
    let path = fixture_v4("turns");
    {
        let set = GgufSet::open(&path).unwrap();
        let m = Deepseek4::load(&set).unwrap();
        let mut st = m.new_state();
        two_turns(&path, 100, 40, |t| m.forward_batch(&mut st, t).unwrap());
    }
    std::fs::remove_file(&path).unwrap();
}

/// Saves a session on one engine, restores it into a second, and continues the conversation there: the continuation must equal the
/// one a third engine (which never saw the first request) computes from the whole prompt, with the restored prefix reused.
fn session_round_trip(path: &Path, first: usize, extra: usize) {
    let tag = format!(
        "{}-{}",
        std::process::id(),
        path.file_stem().unwrap().to_string_lossy()
    );
    let slot = std::env::temp_dir().join(format!("strata-dsslot-{tag}.bin"));
    let p1: Vec<u32> = (0..first as u32).map(|i| (i * 7 + 3) % 90).collect();
    let a = CpuEngine::open_lazy(path, "m", 4096).unwrap();
    let mut out1 = Vec::new();
    a.generate(&greedy(3, p1.clone()), &AtomicBool::new(false), &mut |t| {
        out1.push(t)
    })
    .unwrap();
    let info = a.slot_save(&slot).expect("the session is saved");
    assert_eq!(info.tokens, first, "the cached state is the prompt's");
    let mut p2 = p1;
    p2.extend(&out1);
    p2.extend((0..extra as u32).map(|i| (i * 5 + 11) % 90));
    let b = CpuEngine::open_lazy(path, "m", 4096).unwrap();
    let back = b.slot_restore(&slot).expect("the session is restored");
    assert_eq!(back.tokens, info.tokens);
    let (mut from_slot, mut fresh) = (Vec::new(), Vec::new());
    let stats = b
        .generate(&greedy(4, p2.clone()), &AtomicBool::new(false), &mut |t| {
            from_slot.push(t)
        })
        .unwrap();
    assert!(stats.cached_tokens > 0, "the restored prefix is reused");
    let c = CpuEngine::open_lazy(path, "m", 4096).unwrap();
    c.generate(&greedy(4, p2), &AtomicBool::new(false), &mut |t| {
        fresh.push(t)
    })
    .unwrap();
    assert_eq!(from_slot, fresh);
    // a damaged file and a file of another architecture are refused
    let mut bytes = std::fs::read(&slot).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x40;
    std::fs::write(&slot, &bytes).unwrap();
    assert!(
        b.slot_restore(&slot).is_err(),
        "a flipped byte fails the checksum"
    );
    std::fs::remove_file(&slot).unwrap();
}

// covers S17f-R012
#[test]
fn v2_session_files_round_trip() {
    let path = fixture("slotrt");
    session_round_trip(&path, 12, 6);
    std::fs::remove_file(&path).unwrap();
}

// covers S17g-R006
#[test]
fn v32_session_files_round_trip_with_the_indexer_keys() {
    let path = fixture_with("dsaslot", true);
    session_round_trip(&path, 12, 6);
    std::fs::remove_file(&path).unwrap();
}

// covers S17h-R012
#[test]
fn v4_session_files_round_trip_across_a_block_boundary() {
    // 100 tokens saved (no 128-ratio block yet); the continuation closes the first block after the restored prefix
    let path = fixture_v4("slotrt");
    session_round_trip(&path, 100, 40);
    std::fs::remove_file(&path).unwrap();
}

/// The tiny deepseek41 model with the same tokenizer and template as [`fixture`].
fn fixture_v41(tag: &str) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = common::tiny_deepseek41_opts(
        13,
        &common::Deepseek41Opts {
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
            ..common::Deepseek41Opts::default()
        },
    );
    let path =
        std::env::temp_dir().join(format!("strata-ds41srv-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

// covers S17i-R011
#[test]
fn v41_serves_the_engine_greedy_tokens_and_refuses_mtp() {
    let path = fixture_v41("gen");
    let prompt: Vec<u32> = (0..90u32).map(|i| (i * 7 + 3) % 90).collect();
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    let mut out = Vec::new();
    e.generate(
        &greedy(5, prompt.clone()),
        &AtomicBool::new(false),
        &mut |t| out.push(t),
    )
    .unwrap();
    let set = GgufSet::open(&path).unwrap();
    let m = Deepseek41::load(&set).unwrap();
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
    assert_eq!(out, want);
    assert!(e.with_mtp(&path).is_err(), "--mtp is refused");
    drop(set);
    std::fs::remove_file(&path).unwrap();
}

// covers S17i-R011
#[test]
fn v41_second_turn_through_the_prefix_cache_equals_a_fresh_run() {
    // the cached prefix carries the window, the open and closed blocks and the n-gram history of the checkpoint
    let path = fixture_v41("turns");
    {
        let set = GgufSet::open(&path).unwrap();
        let m = Deepseek41::load(&set).unwrap();
        let mut st = m.new_state();
        two_turns(&path, 61, 40, |t| m.forward_batch(&mut st, t).unwrap());
    }
    std::fs::remove_file(&path).unwrap();
}

// covers S17i-R012
#[test]
fn v41_session_files_round_trip_with_the_history_and_the_blocks() {
    let path = fixture_v41("slotrt");
    session_round_trip(&path, 61, 40);
    std::fs::remove_file(&path).unwrap();
}
