//! Shared fixture for the S14 command tests: a tiny random `qwen35moe` GGUF that the reference CPU engine loads and
//! generates from, built by the engine's own hermetic fixture writer (`strata-engine/tests/common`).
#![allow(dead_code, missing_docs)]

#[path = "../../../strata-engine/tests/common/mod.rs"]
pub mod engine_fixture;

use std::path::PathBuf;

use strata_gguf::Value;

/// Writes the tiny model (Q8_0 weights, a GPT-2 style tokenizer with 96 tokens) into `dir` as `name`.
pub fn tiny_model(dir: &std::path::Path, name: &str, seed: u64) -> PathBuf {
    // the 96 printable ASCII bytes, in the byte-level mapping the tokenizer uses, so ASCII text encodes
    let tokens = (32..32 + engine_fixture::N_VOCAB as u8)
        .map(|b| Value::Str(strata_tok::byte_to_char(b).to_string()))
        .collect();
    let bytes = engine_fixture::tiny_model_with(
        seed,
        &[
            ("context_length", Value::U32(256)),
            (
                "rope.dimension_sections",
                Value::Array([1, 1, 1, 1].iter().map(|&s| Value::I32(s)).collect()),
            ),
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("qwen2".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            ("tokenizer.ggml.merges", Value::Array(Vec::new())),
            (
                "tokenizer.chat_template",
                Value::Str(strata_server::engine::MOCK_TEMPLATE.into()),
            ),
        ],
    );
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}
