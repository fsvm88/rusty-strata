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
    let p = gguf_with("unknown_pre", "gpt2", Some("jina-v2-de"));
    let e = load(&p).expect_err("jina-v2-de is not in the registry");
    assert!(
        matches!(e, TokError::UnknownPre(ref s) if s == "jina-v2-de"),
        "{e:?}"
    );
    let msg = e.to_string();
    assert!(msg.contains("jina-v2-de"), "{msg}");
    for name in SUPPORTED_PRE {
        assert!(msg.contains(name), "message must list {name}: {msg}");
    }
    assert!(matches!(
        pretokenize_as("jina-v2-de", "x"),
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

/// The same minimal GGUF as [`gguf_with`] plus a BOS id and `add_bos_token = true`.
fn gguf_with_bos(tag: &str, pre: &str) -> PathBuf {
    let tokens: Vec<Value> = (0..=255u8)
        .map(|b| Value::Str(byte_to_char(b).to_string()))
        .collect();
    let kv = vec![
        (
            "tokenizer.ggml.model".to_owned(),
            Value::Str("gpt2".to_owned()),
        ),
        ("tokenizer.ggml.tokens".to_owned(), Value::Array(tokens)),
        ("tokenizer.ggml.merges".to_owned(), Value::Array(vec![])),
        ("tokenizer.ggml.pre".to_owned(), Value::Str(pre.to_owned())),
        ("tokenizer.ggml.bos_token_id".to_owned(), Value::U32(5)),
    ];
    let dir = std::env::temp_dir().join(format!("strata-tok-registry-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{tag}.gguf"));
    std::fs::write(&path, write_gguf(&kv, &[], 32)).unwrap();
    path
}

// covers S02-R049
#[test]
fn glm4_splits_as_llama_bpe_and_names_both_spellings() {
    let text = "Hello, world! 12345 it's  x\n\nñ 汉字";
    let want = pretokenize_as("llama-bpe", text).unwrap();
    for name in ["glm4", "chatglm-bpe"] {
        assert_eq!(pretokenize_as(name, text).unwrap(), want, "{name}");
    }
    let spec = registry().iter().find(|s| s.name == "glm4").unwrap();
    assert_eq!(spec.aliases, ["chatglm-bpe"]);
    // llama.cpp keeps the defaults for this type: no ignore_merges, clean_up_tokenization_spaces on
    assert!(!spec.ignore_merges && spec.clean_spaces && !spec.add_bos);
}

// covers S02-R049
#[test]
fn the_bos_id_is_kept_and_the_add_bos_default_follows_the_pre_tokenizer() {
    // glm4: the file's BOS is kept (llama.cpp's key loop runs after the type's `special_bos_id = NULL`); the BPE
    // default for this type adds no BOS
    let p = gguf_with_bos("bos_glm4", "glm4");
    let t = load(&p).unwrap();
    assert_eq!(t.bos_id(), Some(5));
    assert_eq!(t.add_bos_id(), None);
    // llama-bpe adds BOS by default even without `tokenizer.ggml.add_bos_token` (`llama-vocab.cpp:2185`)
    let p2 = gguf_with_bos("bos_llama", "llama-bpe");
    let t2 = load(&p2).unwrap();
    assert_eq!(t2.bos_id(), Some(5));
    assert_eq!(t2.add_bos_id(), Some(5));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(&p2);
}

// covers S02-R016
// covers S02-R053
#[test]
fn qwen4_is_qwen35_splitting_with_ignore_merges_and_no_space_cleanup() {
    let spec = registry()
        .iter()
        .find(|s| s.name == "qwen4")
        .expect("qwen4 is registered (llama.cpp #33626)");
    assert!(spec.ignore_merges);
    assert!(!spec.clean_spaces);
    assert!(!spec.add_bos);
    for text in [
        "Hello, world!  It's 2026.\n\n",
        "naïve café\u{301}x",
        "  a\tb\r\nc",
        "日本語123",
    ] {
        assert_eq!(
            pretokenize_as("qwen4", text).unwrap(),
            pretokenize_as("qwen35", text).unwrap(),
            "{text:?}"
        );
    }
    let p = gguf_with("qwen4", "gpt2", Some("qwen4"));
    load(&p).expect("gpt2 + qwen4 builds");
    let _ = std::fs::remove_file(&p);
}
