//! Prefill chunk size as a runtime setting (spec S09-R002): parsing, and that a generation request gives the same
//! tokens whatever the chunk size.
#![allow(missing_docs)]

// the tiny random qwen4exp fixture from the engine tests (included from its file, not copied; tokenizer keys added
// through its `extra` hook)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::cpu::{CpuEngine, DEFAULT_PREFILL_CHUNK, parse_prefill};
use strata_server::engine::{Engine, GenRequest, Prefill};

// covers S09-R002
#[test]
fn prefill_setting_parses_auto_and_whole_numbers_and_rejects_the_rest() {
    assert_eq!(parse_prefill("auto"), Ok(DEFAULT_PREFILL_CHUNK));
    assert_eq!(parse_prefill(" AUTO "), Ok(DEFAULT_PREFILL_CHUNK));
    assert_eq!(DEFAULT_PREFILL_CHUNK, 64);
    assert_eq!(parse_prefill("1"), Ok(1));
    assert_eq!(parse_prefill("512"), Ok(512));
    for zero in ["0", "00"] {
        let e = parse_prefill(zero).expect_err(zero);
        assert!(e.contains("at least 1"), "{e}");
    }
    for garbage in ["", "-3", "2.5", "64k", "fast", "autos"] {
        let e = parse_prefill(garbage).expect_err(garbage);
        assert!(e.contains("auto or a whole number"), "{garbage}: {e}");
    }
}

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

// covers S09-R002
#[test]
fn a_request_gives_identical_tokens_for_chunk_sizes_1_and_64() {
    // The tiny qwen4exp fixture, plus the tokenizer and chat template a CPU engine needs to load (the fixture has
    // none). Its dense-exact window is indexer_top_k - 1 = 63 cells (no compress ratios), so prompt + reply stay
    // under that: chunk 1 is 40 passes, chunk 64 is one pass. Multi-pass chunking is covered by synthetic4.rs.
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
        std::env::temp_dir().join(format!("strata-prefill-chunk-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let prompt: Vec<u32> = (0..40u32)
        .map(|i| (i * 37 + 5) % common::N_VOCAB as u32)
        .collect();
    let run = |chunk: usize| {
        let e = CpuEngine::open_lazy(&path, "m", 1024)
            .unwrap()
            .with_prefill(chunk);
        let req = greedy(8, prompt.clone());
        let mut out = Vec::new();
        e.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .unwrap();
        (out, req.progress.load(Ordering::Relaxed))
    };
    let (one, passes_1) = run(1);
    let (sixty_four, passes_64) = run(64);
    std::fs::remove_file(&path).unwrap();
    assert!(
        !one.is_empty(),
        "the fixture must generate something to compare"
    );
    assert_eq!(one, sixty_four, "chunk size must not change the text");
    // the setting is in effect: chunk 1 reports one progress step per prompt token, chunk 64 only one for the prompt
    assert!(passes_1 >= 40, "chunk 1 progress {passes_1}");
    assert!(passes_64 < 40, "chunk 64 progress {passes_64}");
}
