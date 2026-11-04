//! S23-R012 on the server's device engine: the expert-cache counters of a request, through `GpuBackedEngine`, on a synthetic
//! `qwen3moe` file with three layers and one of them on the device. Built only with `--features gpu`; skips with a printed
//! note without an adapter or with `STRATA_TEST_GPU=0`.
#![cfg(feature = "gpu")]
#![allow(missing_docs)]

// the synthetic fixture writer of strata-gpu, compiled unchanged
#[path = "../../strata-gpu/tests/common/mod.rs"]
mod gpu_common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use gpu_common::fixture::{self, Cfg, Family};
use strata_engine::sampler::SamplerParams;
use strata_gguf::Value as GgufValue;
use strata_gpu::Split;
use strata_server::engine::{Engine, GenRequest, GenStats, Prefill};
use strata_server::gpu::{GpuBackedEngine, GpuOptions};

fn device_or_skip(test: &str) -> bool {
    if std::env::var("STRATA_TEST_GPU").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_GPU=0");
        return false;
    }
    match strata_gpu::Gpu::new(false) {
        Ok(Some(_)) => true,
        Ok(None) => {
            eprintln!("SKIP {test}: no wgpu adapter on this machine");
            false
        }
        Err(e) => {
            eprintln!("SKIP {test}: {e}");
            false
        }
    }
}

/// The byte-level tokenizer keys: one token per byte.
fn tokenizer_meta() -> Vec<(String, GgufValue)> {
    let tokens: Vec<GgufValue> = (0..=255u8)
        .map(|b| GgufValue::Str(strata_tok::byte_to_char(b).to_string()))
        .collect();
    vec![
        ("tokenizer.ggml.model".into(), GgufValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), GgufValue::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
        ("tokenizer.ggml.merges".into(), GgufValue::Array(Vec::new())),
        (
            "tokenizer.chat_template".into(),
            GgufValue::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
        ),
    ]
}

fn request(ids: Vec<u32>, max_new: usize) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            seed: 1,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

fn generate(e: &dyn Engine, r: &GenRequest) -> GenStats {
    let mut out = Vec::new();
    e.generate(r, &AtomicBool::new(false), &mut |t| out.push(t))
        .unwrap()
}

// covers S23-R012
/// With no expert resident, every routed expert of the one device layer is a miss: a request counts `per-token feeds x
/// top_k` misses and no hit. On this single-layer path the per-token feeds are the last prompt token and the decode feeds
/// (the last generated token is not fed); the chunked prompt read (`prefill_prefix_host`) is not counted (S23-R018).
/// The counters are per request: the second request's counts are its own, not the sum.
#[test]
fn the_expert_cache_counts_per_request_and_resets_between_them() {
    let name = "the_expert_cache_counts_per_request_and_resets_between_them";
    if !device_or_skip(name) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let cfg = Cfg {
        vocab: 256,
        extra_meta: tokenizer_meta(),
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 1)
    };
    let top_k = cfg.k as u64;
    let path = dir.path().join("synthetic-qwen3moe-3l.gguf");
    std::fs::write(&path, fixture::write(&cfg)).unwrap();
    let e = GpuBackedEngine::open(
        &path,
        "m",
        64,
        GpuOptions {
            split: Split::Layers(1),
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 0,
            // zero bytes: no expert of the last device layer is resident
            expert_cache_bytes: Some(0),
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    )
    .expect("device engine with an empty expert cache");
    let counted = |prompt: Vec<u32>| {
        let s = generate(&e, &request(prompt, 4));
        // the last prompt token is fed per token, and the decode feeds every generated token but the last: completion
        // tokens in all
        let fed = s.completion_tokens as u64;
        (s.steps.expert_cache_hits, s.steps.expert_cache_misses, fed)
    };
    let (h1, m1, fed1) = counted(vec![10, 11, 12, 13, 14]);
    assert_eq!(h1, Some(0), "no expert is resident: no hit");
    assert_eq!(m1, Some(fed1 * top_k), "fed tokens x top_k misses");
    let (h2, m2, fed2) = counted(vec![40, 41, 42]);
    assert_eq!(h2, Some(0));
    assert_eq!(
        m2,
        Some(fed2 * top_k),
        "the second request counts its own feeds, not the sum"
    );
}
