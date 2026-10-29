//! Draft-head detection (S17-R006): MTP drafting only where the GGUF carries a draft head, otherwise prompt lookup.
//! Synthetic fixtures only: a tiny qwen4exp model, a tiny qwen35moe model, a sibling draft file, and a qwen4exp model
//! whose own tensors include `mtp.*`.
#![allow(missing_docs)]
mod common;

use common::{MtpFixture, tiny_model_file, tiny_mtp_file, tiny_qwen4_file};
use strata_engine::mtp::draft_head_report;
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, GgufSet, Value};

/// A qwen4exp-like GGUF whose only tensor is `name` (F32, 2x2): enough for the name-based detection.
fn gguf_with_tensor(tag: &str, arch: &str, name: &str) -> std::path::PathBuf {
    let kv = vec![("general.architecture".to_owned(), Value::Str(arch.into()))];
    let tensors = vec![TensorSpec {
        name: name.to_owned(),
        dims: vec![2, 2],
        ty: GgmlType::F32,
        data: vec![0u8; 16],
    }];
    let path = std::env::temp_dir().join(format!(
        "strata-drafthead-{tag}-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, write_gguf(&kv, &tensors, 32)).unwrap();
    path
}

#[test]
fn a_qwen4exp_model_with_a_sibling_draft_file_has_a_draft_head() {
    // covers S17-R006
    let main_path = tiny_qwen4_file("dh_sibling", 41);
    let mtp_path = tiny_mtp_file("dh_sibling", 41, &MtpFixture::default());
    let main = GgufSet::open(&main_path).unwrap();
    let sibling = GgufSet::open(&mtp_path).unwrap();
    assert_eq!(main.get_str("general.architecture"), Some("qwen4exp"));
    let r = draft_head_report(&main, Some(&sibling));
    assert!(r.sibling && !r.embedded && r.available(), "{r:?}");
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&mtp_path);
}

#[test]
fn a_qwen4exp_model_with_no_head_is_prompt_lookup_only() {
    // covers S17-R006
    let main_path = tiny_qwen4_file("dh_none", 43);
    let main = GgufSet::open(&main_path).unwrap();
    // no sibling given
    assert!(!draft_head_report(&main, None).available());
    // a sibling that is not a draft file (the main model itself) does not count
    let r = draft_head_report(&main, Some(&main));
    assert!(!r.available(), "{r:?}");
    let _ = std::fs::remove_file(&main_path);
}

#[test]
fn a_model_of_another_architecture_has_no_draft_head_even_with_a_draft_file() {
    // covers S17-R006
    let main_path = tiny_model_file("dh_other", 47, false);
    let mtp_path = tiny_mtp_file("dh_other", 47, &MtpFixture::default());
    let main = GgufSet::open(&main_path).unwrap();
    let sibling = GgufSet::open(&mtp_path).unwrap();
    assert_eq!(main.get_str("general.architecture"), Some("qwen35moe"));
    assert!(!draft_head_report(&main, Some(&sibling)).available());
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&mtp_path);
}

#[test]
fn mtp_tensors_inside_a_qwen4exp_model_are_a_draft_head() {
    // covers S17-R006
    let embedded = gguf_with_tensor("emb", "qwen4exp", "mtp.fc_embedding.weight");
    let plain = gguf_with_tensor("plain", "qwen4exp", "blk.0.attn_q.weight");
    let other_arch = gguf_with_tensor("arch", "qwen35moe", "mtp.fc_embedding.weight");
    let e = GgufSet::open(&embedded).unwrap();
    let p = GgufSet::open(&plain).unwrap();
    let o = GgufSet::open(&other_arch).unwrap();
    let r = draft_head_report(&e, None);
    assert!(r.embedded && r.available(), "{r:?}");
    assert!(!draft_head_report(&p, None).available());
    assert!(!draft_head_report(&o, None).available());
    for path in [embedded, plain, other_arch] {
        let _ = std::fs::remove_file(path);
    }
}
