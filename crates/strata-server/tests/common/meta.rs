//! Tokenizer metadata of the synthetic GGUF fixtures, and the chat-template markers of the prompt-cache tests.

use std::path::PathBuf;

use strata_gguf::Value;

/// The tokenizer keys the CPU engine and the device engine both read: byte-level, one token per byte.
pub fn byte_tokenizer_meta() -> Vec<(String, Value)> {
    let tokens: Vec<Value> = (0..=255u8)
        .map(|b| Value::Str(strata_tok::byte_to_char(b).to_string()))
        .collect();
    vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
        ("tokenizer.ggml.merges".into(), Value::Array(Vec::new())),
        (
            "tokenizer.chat_template".into(),
            Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
        ),
    ]
}

pub fn sized_tokenizer_meta(vocab: usize) -> Vec<(String, Value)> {
    let tokens: Vec<Value> = (0..vocab).map(|i| Value::Str(format!("t{i}"))).collect();
    vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
        ("tokenizer.ggml.merges".into(), Value::Array(Vec::new())),
        (
            "tokenizer.chat_template".into(),
            Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
        ),
    ]
}

/// The small `qwen3moe` fixture used by the request-record and step-metric tests. `prefix` keeps each suite's temp names distinct.
pub fn q3_fixture(prefix: &str, tag: &str) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = strata_testkit::tiny_qwen3moe_opts(
        11,
        &strata_testkit::Qwen3Opts {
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
            ..strata_testkit::Qwen3Opts::default()
        },
    );
    let path = std::env::temp_dir().join(format!("{prefix}-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The ChatML-ish markers of the fixture template.
pub const MARKER_START: &str = "<|im_start|>";

pub const MARKER_END: &str = "<|im_end|>";
