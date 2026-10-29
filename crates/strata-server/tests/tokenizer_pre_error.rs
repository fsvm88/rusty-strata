//! S02-R016 at the server: a GGUF whose `tokenizer.ggml.pre` is not in the registry fails to load, and the error the
//! server reports names the value and lists the supported pre-tokenizers.
#![allow(missing_docs)]

use strata_gguf::{Value, writer::write_gguf};
use strata_server::cpu::CpuEngine;
use strata_tok::{SUPPORTED_PRE, byte_to_char};

// covers S02-R016
#[test]
fn unsupported_pre_fails_the_load_naming_it_and_the_supported_ones() {
    let dir = std::env::temp_dir().join(format!("strata-pre-error-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("nonsense_pre.gguf");
    let tokens: Vec<Value> = (0..=255u8)
        .map(|b| Value::Str(byte_to_char(b).to_string()))
        .collect();
    let kv = vec![
        (
            "general.architecture".to_owned(),
            Value::Str("qwen35moe".into()),
        ),
        ("tokenizer.ggml.model".to_owned(), Value::Str("gpt2".into())),
        (
            "tokenizer.ggml.pre".to_owned(),
            Value::Str("nonsense".into()),
        ),
        ("tokenizer.ggml.tokens".to_owned(), Value::Array(tokens)),
        ("tokenizer.ggml.merges".to_owned(), Value::Array(vec![])),
    ];
    std::fs::write(&path, write_gguf(&kv, &[], 32)).unwrap();
    let msg = match CpuEngine::open_lazy(&path, "test", 128) {
        Ok(_) => panic!("an unsupported pre-tokenizer must not load"),
        Err(e) => e.to_string(),
    };
    assert!(msg.contains("\"nonsense\""), "{msg}");
    for name in SUPPORTED_PRE {
        assert!(msg.contains(name), "message must list {name}: {msg}");
    }
    let _ = std::fs::remove_file(&path);
}
