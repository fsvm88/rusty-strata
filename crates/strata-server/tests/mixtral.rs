//! S17d-R010 at the server boundary: the CPU engine loads a Mixtral file (`general.architecture = llama` with experts),
//! generates the same greedy tokens as the engine's own loop, and refuses what this architecture does not have (MTP, slot
//! files) with a plain message. The tokenizer is the gpt2 test vocabulary of the other fixtures: real Mixtral files use
//! the SPM tokenizer, which this engine cannot load yet (spec S17d-U7).
#![allow(missing_docs)]

// the tiny random Mixtral fixture from the engine tests (included from its file, not copied; tokenizer keys added
// through its `meta` hook)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::mixtral::Mixtral;
use strata_engine::sampler::SamplerParams;
use strata_gguf::{GgufSet, Value};
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenRequest, Prefill, SlotFail};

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
    }
}

/// Writes the tiny Mixtral model, with a tokenizer and chat template (the CPU engine needs both), to a unique file.
fn fixture(tag: &str) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = common::tiny_mixtral_opts(
        11,
        &common::MixtralOpts {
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
            ..common::MixtralOpts::default()
        },
    );
    let path = std::env::temp_dir().join(format!("strata-mxsrv-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The greedy continuation computed by the engine alone (no server, no cache, no chunking beyond the prompt).
fn engine_greedy(path: &Path, n: usize) -> Vec<u32> {
    let set = GgufSet::open(path).unwrap();
    let m = Mixtral::load(&set).unwrap();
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

// covers S17d-R010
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

// covers S17d-R010
#[test]
fn mtp_and_slot_files_are_refused_for_mixtral_with_a_message() {
    let path = fixture("refuse");
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    let mtp_msg = match e.with_mtp(&path) {
        Err(err) => err.to_string(),
        Ok(_) => panic!("--mtp must be refused for mixtral"),
    };
    assert!(
        mtp_msg.contains("qwen4exp") && mtp_msg.contains("llama"),
        "{mtp_msg}"
    );

    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    e.generate(
        &greedy(2, PROMPT.to_vec()),
        &AtomicBool::new(false),
        &mut |_| {},
    )
    .unwrap();
    let slot = std::env::temp_dir().join(format!("strata-mxsrv-slot-{}.bin", std::process::id()));
    let refused = match e.slot_save(&slot) {
        Err(SlotFail::Refused(msg)) => msg,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("slot save must be refused for mixtral"),
    };
    std::fs::remove_file(&path).unwrap();
    assert!(refused.contains("mixtral"), "{refused}");
    assert!(!slot.exists());
}

// covers S17d-R010
#[test]
fn slot_restore_is_refused_for_mixtral_with_a_message() {
    let path = fixture("restore");
    let e = CpuEngine::open_lazy(&path, "m", 1024).unwrap();
    // any readable file: the refusal is about the architecture, not the content
    let slot = std::env::temp_dir().join(format!("strata-mxsrv-rslot-{}.bin", std::process::id()));
    std::fs::write(&slot, b"not a slot file").unwrap();
    let refused = match e.slot_restore(&slot) {
        Err(SlotFail::Refused(msg)) => msg,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("slot restore must be refused for mixtral"),
    };
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(&slot).unwrap();
    assert!(refused.contains("mixtral"), "{refused}");
}
