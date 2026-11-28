//! Real-file slot round trips (spec S10-R004/R006, S17b-R009, S04): set the environment variable, run by hand in
//! release, one file at a time:
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf \
//!     cargo test --release -p strata-engine --test slotfile_real -- --ignored --nocapture
//! STRATA_REAL_QWEN4EXP=/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
//!     cargo test --release -p strata-engine --test slotfile_real -- --ignored --nocapture
//! ```
//!
//! Each test loads the model, reads a prompt, saves the session through a file, drops the model, loads it again, restores
//! the file and continues; the continuation must equal the one computed before the save, bit for bit.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};

use strata_engine::model4::Qwen4Exp;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

/// Token ids that are valid in both real vocabularies (they only need to be < `n_vocab`).
const PROMPT: [u32; 8] = [760, 3253, 1196, 760, 3253, 1196, 760, 3253];
/// Continuation length compared after the restore.
const NEXT: usize = 4;

fn real_path(test: &str, var: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(var) {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: {var} is not set");
        None
    }
}

fn open(path: &Path) -> GgufSet {
    let set = GgufSet::open(path).expect("open the real file");
    set.check_complete().expect("the file is complete");
    set
}

/// The greedy continuation of `n` tokens from `logits`, feeding the chosen token back each time.
fn greedy(mut logits: Vec<f32>, n: usize, mut step: impl FnMut(u32) -> Vec<f32>) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        out.push(best as u32);
        logits = step(best as u32);
    }
    out
}

fn temp_slot(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("strata-real-slot-{tag}-{}.bin", std::process::id()))
}

// covers S10-R004
// covers S10-R006
// covers S17b-R009
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release"]
fn real_qwen3moe_session_survives_a_save_reload_restore() {
    let Some(path) = real_path(
        "real_qwen3moe_session_survives_a_save_reload_restore",
        "STRATA_REAL_QWEN3MOE",
    ) else {
        return;
    };
    let slot_path = temp_slot("q3");
    let (id, want) = {
        let set = open(&path);
        let m = Qwen3Moe::load(&set).expect("load qwen3moe");
        let id = set.model_id().to_string();
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &PROMPT).expect("read the prompt");
        let bytes = Slot::encode_qwen3(&id, &PROMPT, &st, &logits);
        std::fs::write(&slot_path, &bytes).expect("write the slot");
        println!(
            "qwen3moe: {} prompt tokens, slot {} bytes, model {id}",
            PROMPT.len(),
            bytes.len()
        );
        let want = greedy(logits, NEXT, |t| m.forward(&mut st, t).expect("continue"));
        drop(m);
        drop(set);
        (id, want)
    };
    let bytes = std::fs::read(&slot_path).expect("read the slot back");
    let set = open(&path);
    let m = Qwen3Moe::load(&set).expect("load qwen3moe again");
    let back = Slot::decode(&bytes, &id).expect("decode the slot");
    assert_eq!(back.ids, PROMPT);
    let logits = back.logits.clone();
    let mut st = back.into_qwen3(&m).expect("bind the slot to the model");
    // the restored state re-encodes to the same bytes (the encoding is canonical)
    assert_eq!(Slot::encode_qwen3(&id, &PROMPT, &st, &logits), bytes);
    let first = want[0];
    let logits = m.forward(&mut st, first).expect("first continuation token");
    let got = greedy(logits, NEXT - 1, |t| {
        m.forward(&mut st, t).expect("continue")
    });
    let mut got_all = vec![first];
    got_all.extend(got);
    assert_eq!(
        got_all, want,
        "the restored session must resume identically"
    );
    println!("qwen3moe: continuation {want:?} equal after the reload");
    drop(m);
    drop(set);
    std::fs::remove_file(&slot_path).expect("remove the slot");
}

// covers S10-R004
// covers S10-R006
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN4EXP; run by hand, release"]
fn real_qwen4exp_session_survives_a_save_reload_restore() {
    let Some(path) = real_path(
        "real_qwen4exp_session_survives_a_save_reload_restore",
        "STRATA_REAL_QWEN4EXP",
    ) else {
        return;
    };
    let slot_path = temp_slot("q4");
    let (id, want) = {
        let set = open(&path);
        let m = Qwen4Exp::load(&set).expect("load qwen4exp");
        let id = set.model_id().to_string();
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &PROMPT).expect("read the prompt");
        let bytes = Slot::encode_qwen4(&id, &PROMPT, &st, &logits);
        std::fs::write(&slot_path, &bytes).expect("write the slot");
        println!(
            "qwen4exp: {} prompt tokens, slot {} bytes",
            PROMPT.len(),
            bytes.len()
        );
        let want = greedy(logits, NEXT, |t| {
            m.forward(&mut st, t, None).expect("continue")
        });
        drop(m);
        drop(set);
        (id, want)
    };
    let bytes = std::fs::read(&slot_path).expect("read the slot back");
    let set = open(&path);
    let m = Qwen4Exp::load(&set).expect("load qwen4exp again");
    let back = Slot::decode(&bytes, &id).expect("decode the slot");
    assert_eq!(back.ids, PROMPT);
    let logits = back.logits.clone();
    let mut st = back.into_qwen4(&m).expect("bind the slot to the model");
    assert_eq!(Slot::encode_qwen4(&id, &PROMPT, &st, &logits), bytes);
    let first = want[0];
    let logits = m
        .forward(&mut st, first, None)
        .expect("first continuation token");
    let got = greedy(logits, NEXT - 1, |t| {
        m.forward(&mut st, t, None).expect("continue")
    });
    let mut got_all = vec![first];
    got_all.extend(got);
    assert_eq!(
        got_all, want,
        "the restored session must resume identically"
    );
    println!("qwen4exp: continuation {want:?} equal after the reload");
    drop(m);
    drop(set);
    std::fs::remove_file(&slot_path).expect("remove the slot");
}
