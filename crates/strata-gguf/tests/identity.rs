//! S16-R002 model identity and S16-R005 integrity.
#![allow(missing_docs)]

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, GgufSet, Value};

fn build(tokens: &[&str], layers: u32, second_ty: GgmlType, name: &str) -> Vec<u8> {
    let mut meta = vec![
        (
            "general.architecture".to_owned(),
            Value::Str("qwen35moe".into()),
        ),
        ("general.name".to_owned(), Value::Str(name.into())),
        ("qwen35moe.block_count".to_owned(), Value::U32(layers)),
        (
            "tokenizer.ggml.tokens".to_owned(),
            Value::Array(tokens.iter().map(|t| Value::Str((*t).into())).collect()),
        ),
    ];
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    let second = match second_ty {
        GgmlType::F32 => (GgmlType::F32, vec![0u8; 128]),
        _ => (GgmlType::Q8_0, vec![0u8; 34]),
    };
    let ts = vec![
        TensorSpec {
            name: "a".into(),
            dims: vec![32],
            ty: GgmlType::F32,
            data: vec![0; 128],
        },
        TensorSpec {
            name: "b".into(),
            dims: vec![32],
            ty: second.0,
            data: second.1,
        },
    ];
    write_gguf(&meta, &ts, 32)
}

fn open(bytes: &[u8]) -> (tempfile::TempDir, GgufSet) {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("m.gguf");
    std::fs::write(&p, bytes).unwrap();
    let s = GgufSet::open(&p).unwrap();
    (d, s)
}

// covers S16-R002
#[test]
fn model_id_is_stable_and_each_part_reacts_only_to_its_input() {
    let base = build(&["a", "b"], 4, GgmlType::Q8_0, "one");
    let (_d1, s1) = open(&base);
    let (_d2, s2) = open(&base);
    assert_eq!(s1.model_id(), s2.model_id(), "same file, same id");
    // a different display name changes nothing: identity is about what the engine computes with
    let (_d, renamed) = open(&build(&["a", "b"], 4, GgmlType::Q8_0, "two"));
    assert_eq!(s1.model_id(), renamed.model_id());
    let id = s1.model_id();
    assert_eq!(id.arch, "qwen35moe");
    assert!(
        [&id.hparams, &id.tokenizer, &id.quants]
            .iter()
            .all(|p| p.len() == 16),
        "{id}"
    );
    let (_d, hp) = open(&build(&["a", "b"], 5, GgmlType::Q8_0, "one"));
    let h = hp.model_id();
    assert_ne!(h.hparams, id.hparams);
    assert_eq!((&h.tokenizer, &h.quants), (&id.tokenizer, &id.quants));
    let (_d, tk) = open(&build(&["a", "c"], 4, GgmlType::Q8_0, "one"));
    assert_ne!(tk.model_id().tokenizer, id.tokenizer);
    assert_eq!(
        (&tk.model_id().hparams, &tk.model_id().quants),
        (&id.hparams, &id.quants)
    );
    let (_d, qm) = open(&build(&["a", "b"], 4, GgmlType::F32, "one"));
    assert_ne!(qm.model_id().quants, id.quants);
    assert_eq!(
        (&qm.model_id().hparams, &qm.model_id().tokenizer),
        (&id.hparams, &id.tokenizer)
    );
    assert_ne!(s1.model_id().to_string(), qm.model_id().to_string());
}

// covers S16-R005
#[test]
fn a_truncated_file_is_refused_before_it_can_crash_the_engine() {
    let full = build(&["a", "b"], 4, GgmlType::Q8_0, "one");
    let (_d, ok) = open(&full);
    ok.check_complete().unwrap();
    let (_d, cut) = open(&full[..full.len() - 40]);
    let e = cut.check_complete().unwrap_err().to_string();
    assert!(
        e.contains('b') && e.contains("outside"),
        "names the tensor that is cut: {e}"
    );
}
