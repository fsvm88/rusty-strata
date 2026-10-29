//! S02-R016 / S17-R005: `Tokenizer::from_gguf` dispatches on `tokenizer.ggml.model` and `pre` through the registry.
//! Every registry name and alias builds; any other `pre` must fail with a typed error that names the value and lists the
//! supported ones.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};

use strata_gguf::{GgufSet, Value, writer::write_gguf};
use strata_tok::{SUPPORTED_PRE, TokError, Tokenizer, byte_to_char, pretokenize_as, registry};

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
// covers S02-R016
#[test]
fn supported_gpt2_qwen35_builds_and_encodes() {
    let p = gguf_with("supported", "gpt2", Some("qwen35"));
    let t = load(&p).expect("gpt2 + qwen35 is supported");
    assert_eq!(t.encode("a", false).unwrap(), vec![97]);
    let _ = std::fs::remove_file(&p);
}

// covers S02-R016
#[test]
fn registry_lists_exactly_the_supported_names() {
    let names: Vec<&str> = registry().iter().map(|s| s.name).collect();
    assert_eq!(names, SUPPORTED_PRE);
}

// covers S02-R016
// covers S02-R017
// covers S02-R018
#[test]
fn every_registry_name_and_alias_builds_from_gguf() {
    for spec in registry() {
        for pre in std::iter::once(spec.name).chain(spec.aliases.iter().copied()) {
            let p = gguf_with(&format!("ok_{pre}"), "gpt2", Some(pre));
            load(&p).unwrap_or_else(|e| panic!("{pre}: {e}"));
            let _ = std::fs::remove_file(&p);
        }
    }
}

// covers S02-R016
#[test]
fn unknown_pre_is_a_typed_error_naming_it_and_listing_the_supported_ones() {
    let p = gguf_with("unknown_pre", "gpt2", Some("deepseek-llm"));
    let e = load(&p).expect_err("deepseek-llm is not in the registry");
    assert!(
        matches!(e, TokError::UnknownPre(ref s) if s == "deepseek-llm"),
        "{e:?}"
    );
    let msg = e.to_string();
    assert!(msg.contains("deepseek-llm"), "{msg}");
    for name in SUPPORTED_PRE {
        assert!(msg.contains(name), "message must list {name}: {msg}");
    }
    assert!(matches!(
        pretokenize_as("deepseek-llm", "x"),
        Err(TokError::UnknownPre(_))
    ));
    let _ = std::fs::remove_file(&p);
}

// covers S02-R016
// covers S02-R039
#[test]
fn unknown_model_is_a_typed_error_naming_it() {
    let p = gguf_with("unknown_model", "bert", Some("qwen35"));
    let e = load(&p).expect_err("only gpt2 and llama are supported");
    assert!(
        matches!(e, TokError::UnsupportedModel(ref s) if s == "bert"),
        "{e:?}"
    );
    let msg = e.to_string();
    assert!(msg.contains("gpt2") && msg.contains("llama"), "{msg}");
    let _ = std::fs::remove_file(&p);
}
