//! Gumbel-max sampling through the CPU engine (spec S05-R010): the same seed gives the same text, greedy decoding is
//! unchanged, and the flag reaches the draw.
#![allow(missing_docs)]

// the tiny random qwen4exp fixture from the engine tests (same fixture as prefill_chunk.rs)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenRequest, Prefill};

/// Writes the tiny qwen4exp fixture (with tokenizer and chat template) to a file unique to `tag`.
fn fixture(tag: &str) -> PathBuf {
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
        std::env::temp_dir().join(format!("strata-gumbel-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

fn prompt() -> Vec<u32> {
    (0..12u32)
        .map(|i| (i * 37 + 5) % common::N_VOCAB as u32)
        .collect()
}

/// Generates 12 tokens from a fresh engine (so no prefix cache is shared between calls).
fn generate(path: &Path, gumbel: bool, sampling: SamplerParams) -> Vec<u32> {
    let e = CpuEngine::open_lazy(path, "m", 1024)
        .unwrap()
        .with_gumbel(gumbel);
    let req = GenRequest {
        ids: prompt(),
        max_new: 12,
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

fn sampled(seed: u64) -> SamplerParams {
    SamplerParams {
        temperature: 0.9,
        seed,
        ..SamplerParams::default()
    }
}

// covers S05-R010
#[test]
fn gumbel_with_the_same_seed_gives_the_same_text_on_two_runs() {
    let path = fixture("det");
    let first = generate(&path, true, sampled(7));
    let second = generate(&path, true, sampled(7));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(first.len(), 12, "the fixture must generate a full reply");
    assert_eq!(first, second, "same seed, same flag, same text");
}

// covers S05-R010
#[test]
fn greedy_output_is_the_same_with_gumbel_on_and_off() {
    let path = fixture("greedy");
    let greedy = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let off = generate(&path, false, greedy);
    let on = generate(&path, true, greedy);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(off.len(), 12);
    assert_eq!(on, off, "greedy decoding ignores the Gumbel flag");
}

// covers S05-R010
#[test]
fn the_flag_changes_the_draw_for_some_seed() {
    // the engine must hand the flag to the sampler: over several seeds the Gumbel and Philox texts must differ
    let path = fixture("flag");
    let differ = (1..=8u64)
        .any(|seed| generate(&path, true, sampled(seed)) != generate(&path, false, sampled(seed)));
    std::fs::remove_file(&path).unwrap();
    assert!(differ, "Gumbel-max never differed from the Philox draw");
}
