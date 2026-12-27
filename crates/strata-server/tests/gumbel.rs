//! Gumbel-max sampling through the CPU engine (spec S05-R010): the same seed gives the same text, greedy decoding is
//! unchanged, and the flag reaches the draw.
#![allow(missing_docs)]

// the tiny random qwen4exp fixture from the engine tests (same fixture as prefill_chunk.rs)
mod common;
use strata_testkit as kit;

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use strata_engine::sampler::SamplerParams;
use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;

/// Writes the tiny qwen4exp fixture (with tokenizer and chat template) to a file unique to `tag`.
fn fixture(tag: &str) -> PathBuf {
    common::arch::qwen4_fixture(&format!("strata-gumbel-{tag}"))
}

fn prompt() -> Vec<u32> {
    (0..12u32)
        .map(|i| (i * 37 + 5) % kit::N_VOCAB as u32)
        .collect()
}

/// Generates 12 tokens from a fresh engine (so no prefix cache is shared between calls).
fn generate(path: &Path, gumbel: bool, sampling: SamplerParams) -> Vec<u32> {
    let e = CpuEngine::open_lazy(path, "m", 1024)
        .unwrap()
        .with_gumbel(gumbel);
    let req = common::generation::request(prompt(), 12, sampling);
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
