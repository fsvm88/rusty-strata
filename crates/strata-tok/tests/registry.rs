//! S17-R005 (tokenizer registry, first stage): `Tokenizer::from_gguf` dispatches on `tokenizer.ggml.model` and `pre`.
//! Only `gpt2` + `qwen35` is implemented; anything else must fail with a typed error that names the offending value.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};

use strata_gguf::{GgufSet, Value, writer::write_gguf};
use strata_tok::{TokError, Tokenizer, byte_to_char};

/// Writes a minimal GGUF with the tokenizer keys (256 byte tokens, no merges) to a file unique to `tag`.
fn gguf_with(tag: &str, model: &str, pre: Option<&str>) -> PathBuf {
    let tokens: Vec<Value> = (0..=255u8)
        .map(|b| Value::Str(byte_to_char(b).to_string()))
        .collect();
    let mut kv = vec![
        (
            "tokenizer.ggml.model".to_owned(),
            Value::Str(model.to_owned()),
        ),
        ("tokenizer.ggml.tokens".to_owned(), Value::Array(tokens)),
        ("tokenizer.ggml.merges".to_owned(), Value::Array(vec![])),
    ];
    if let Some(pre) = pre {
        kv.push(("tokenizer.ggml.pre".to_owned(), Value::Str(pre.to_owned())));
    }
    let dir = std::env::temp_dir().join(format!("strata-tok-registry-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{tag}.gguf"));
    std::fs::write(&path, write_gguf(&kv, &[], 32)).unwrap();
    path
}

fn load(path: &Path) -> Result<Tokenizer, TokError> {
    let set = GgufSet::open(path).expect("synthetic GGUF opens");
    Tokenizer::from_gguf(&set)
}

// covers S17-R005
#[test]
fn supported_gpt2_qwen35_builds_and_encodes() {
    let p = gguf_with("supported", "gpt2", Some("qwen35"));
    let t = load(&p).expect("gpt2 + qwen35 is the supported pair");
    assert_eq!(t.encode("a", false).unwrap(), vec![97]);
    let _ = std::fs::remove_file(&p);
}

// covers S17-R005
#[test]
fn unknown_pre_is_a_typed_error_naming_it() {
    let p = gguf_with("unknown_pre", "gpt2", Some("llama3"));
    let e = load(&p).expect_err("llama3 is not implemented yet");
    assert!(
        matches!(e, TokError::UnknownPre(ref s) if s == "llama3"),
        "{e:?}"
    );
    let msg = e.to_string();
    assert!(
        msg.contains("llama3") && msg.contains("qwen35"),
        "message must name the value and the supported one: {msg}"
    );
    let _ = std::fs::remove_file(&p);
}

// covers S17-R005
#[test]
fn unknown_model_is_a_typed_error_naming_it() {
    let p = gguf_with("unknown_model", "llama", Some("qwen35"));
    let e = load(&p).expect_err("SPM (llama) tokenizers are not implemented yet");
    assert!(
        matches!(e, TokError::UnsupportedModel(ref s) if s == "llama"),
        "{e:?}"
    );
    let _ = std::fs::remove_file(&p);
}
