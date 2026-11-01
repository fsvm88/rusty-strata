//! Probabilistic draft acceptance (spec S06-R021) reaches the CPU engine's decode loop through `with_accept` (spec
//! S13-R011): greedy text is unchanged, and sampled text differs for some seed, which only happens when the mode is
//! applied to the drafts.
#![allow(missing_docs)]

// the tiny random qwen4exp fixture from the engine tests (same fixture as gumbel.rs)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::DraftAccept;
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
        std::env::temp_dir().join(format!("strata-accept-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// A periodic prompt: its trigrams repeat, so the lookup drafter has something to propose.
fn prompt() -> Vec<u32> {
    [3u32, 7, 11]
        .iter()
        .cycle()
        .take(12)
        .map(|t| t % common::N_VOCAB as u32)
        .collect()
}

/// Generates 40 tokens from a fresh engine with up to three prompt-lookup drafts per step; `accept` `None` leaves
/// the engine's default in place.
fn generate(path: &Path, accept: Option<DraftAccept>, sampling: SamplerParams) -> Vec<u32> {
    let mut e = CpuEngine::open_lazy(path, "m", 1024)
        .unwrap()
        .with_speculation(3);
    if let Some(a) = accept {
        e = e.with_accept(a);
    }
    let req = GenRequest {
        ids: prompt(),
        max_new: 40,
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

/// Sampling at a low temperature: the tiny model then repeats itself, so prompt-lookup drafts occur (at 0.9 none
/// did in 40 tokens, and both modes gave the same text).
fn sampled(seed: u64) -> SamplerParams {
    SamplerParams {
        temperature: 0.2,
        seed,
        ..SamplerParams::default()
    }
}

// covers S13-R011
#[test]
fn greedy_text_is_the_same_under_both_acceptance_modes() {
    let path = fixture("greedy");
    let greedy = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let exact = generate(&path, Some(DraftAccept::Exact), greedy);
    let prob = generate(&path, Some(DraftAccept::Prob), greedy);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(exact.len(), 40, "the fixture must generate a full reply");
    assert_eq!(prob, exact, "greedy decoding always uses exact match");
}

// covers S13-R011
#[test]
fn probabilistic_mode_reaches_the_decode_loop() {
    // the random stream differs under Prob (separate uniforms), so over several seeds the texts must differ
    let path = fixture("reach");
    let differ = (1..=16u64).any(|seed| {
        generate(&path, Some(DraftAccept::Exact), sampled(seed))
            != generate(&path, Some(DraftAccept::Prob), sampled(seed))
    });
    std::fs::remove_file(&path).unwrap();
    assert!(
        differ,
        "Prob never differed from Exact: the mode did not reach the drafts"
    );
}

// covers S13-R011
// covers S06-R020
#[test]
fn coupled_mode_keeps_the_seeded_text_with_lookup_drafts() {
    // a lookup draft has nothing to sample (S06-R020): Coupled behaves exactly as Exact on this engine's drafts
    let path = fixture("coupled");
    for seed in 1..=8u64 {
        let exact = generate(&path, Some(DraftAccept::Exact), sampled(seed));
        let coupled = generate(&path, Some(DraftAccept::Coupled), sampled(seed));
        assert_eq!(coupled, exact, "seed {seed}");
    }
    std::fs::remove_file(&path).unwrap();
}

// covers S13-R011
#[test]
fn the_default_is_exact() {
    let path = fixture("default");
    let default = (1..=4u64)
        .map(|seed| generate(&path, None, sampled(seed)))
        .collect::<Vec<_>>();
    let exact = (1..=4u64)
        .map(|seed| generate(&path, Some(DraftAccept::Exact), sampled(seed)))
        .collect::<Vec<_>>();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        default, exact,
        "an engine without with_accept decodes as Exact"
    );
}
