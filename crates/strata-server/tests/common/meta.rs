//! Tokenizer metadata of the synthetic GGUF fixtures, and the chat-template markers of the prompt-cache tests.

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

/// The ChatML-ish markers of the fixture template.
pub const MARKER_START: &str = "<|im_start|>";

pub const MARKER_END: &str = "<|im_end|>";
