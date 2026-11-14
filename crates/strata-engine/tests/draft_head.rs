//! Draft-head detection (S17-R006): MTP drafting only where the GGUF carries a draft head, otherwise prompt lookup.
//! Synthetic fixtures only: a tiny qwen4exp model, a tiny qwen35moe model, a sibling draft file, and a qwen4exp model
//! whose own tensors include `mtp.*`.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{
    MtpFixture, tiny_model_file, tiny_mtp_file, tiny_qwen4_embedded_file, tiny_qwen4_file,
};
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::{MtpDrafter, draft_head_report};
use strata_engine::speculate::Drafter;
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

/// Feeds one fresh drafter bound to `set` the prompt's residual rows, the prompt tokens and the first sampled token
/// (`next`, as the decode loop observes it before proposing), and returns its first proposal.
fn first_draft(
    set: &GgufSet,
    model: &Qwen4Exp<'_>,
    rows: &[f32],
    prompt: &[u32],
    next: u32,
    max: usize,
) -> (Vec<u32>, (Vec<f32>, Vec<f32>)) {
    let mut d = MtpDrafter::load(set, model).expect("a head-carrying file must bind");
    d.observe_residuals(rows);
    for &t in prompt {
        d.observe(t);
    }
    d.observe(next);
    let drafts = d.propose(max);
    (drafts, d.cache_values())
}

// covers S17-R006
#[test]
fn an_embedded_head_binds_from_the_main_file_and_drafts_like_its_sibling() {
    let seed = 53;
    let fx = MtpFixture::default();
    let main_path = tiny_qwen4_file("dh_emb", seed);
    let sib_path = tiny_mtp_file("dh_emb", seed, &fx);
    let emb_path = tiny_qwen4_embedded_file("dh_emb", seed, &fx);
    let main = GgufSet::open(&main_path).unwrap();
    let sib = GgufSet::open(&sib_path).unwrap();
    let emb = GgufSet::open(&emb_path).unwrap();
    let report = draft_head_report(&emb, None);
    assert!(report.embedded && report.available(), "{report:?}");
    let model = Qwen4Exp::load(&main).unwrap();
    let prompt = [5u32, 17, 3, 90, 41, 41];
    let mut st = model.new_state();
    let (_, rows) = model.forward_batch_residuals(&mut st, &prompt).unwrap();
    for max in [1, 3] {
        let (from_sibling, sib_cache) = first_draft(&sib, &model, &rows, &prompt, 7, max);
        let (from_embedded, emb_cache) = first_draft(&emb, &model, &rows, &prompt, 7, max);
        assert!(
            !from_sibling.is_empty(),
            "max_draft {max}: the sibling drafts"
        );
        assert_eq!(
            from_embedded, from_sibling,
            "max_draft {max}: the embedded head drafts what its sibling file does"
        );
        assert_eq!(
            emb_cache, sib_cache,
            "max_draft {max}: the caches agree bit for bit"
        );
    }
    // control: a draft file from another seed drafts differently (the equality above is not vacuous)
    let other_path = tiny_mtp_file("dh_emb_other", seed + 1, &fx);
    let other = GgufSet::open(&other_path).unwrap();
    let (a, _) = first_draft(&sib, &model, &rows, &prompt, 7, 3);
    let (b, _) = first_draft(&other, &model, &rows, &prompt, 7, 3);
    assert_ne!(a, b, "different weights must draft differently");
    drop(model);
    for p in [main_path, sib_path, emb_path, other_path] {
        let _ = std::fs::remove_file(p);
    }
}
