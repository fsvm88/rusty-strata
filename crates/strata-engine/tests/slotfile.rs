//! S10-R004/R006: session snapshots as files.
#![allow(missing_docs)]
mod common;

use strata_engine::model::Qwen35Moe;
use strata_engine::slotfile::{Slot, SlotError};
use strata_gguf::GgufSet;

const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 8, 63, 2, 77];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S10-R004
#[test]
fn a_saved_session_resumes_bit_identically_after_a_round_trip() {
    for quantised in [false, true] {
        let path = common::tiny_model_file("slot", 21, quantised);
        let set = GgufSet::open(&path).unwrap();
        let m = Qwen35Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &PROMPT).unwrap();
        let bytes = Slot::encode_qwen35(&id, &PROMPT, &st, &logits);
        let back = Slot::decode(&bytes, &id).unwrap();
        assert_eq!(back.ids, PROMPT);
        assert_eq!(bits(&back.logits), bits(&logits));
        let mut resumed = back.into_qwen35(&m).unwrap();
        // continuing from the restored state equals continuing from the original
        let a = m.forward(&mut resumed, 3, None).unwrap();
        let b = m.forward(&mut st, 3, None).unwrap();
        assert_eq!(bits(&a), bits(&b), "quantised {quantised}");
        drop(m);
        drop(set);
        std::fs::remove_file(path).unwrap();
    }
}

// covers S10-R006
#[test]
fn damaged_foreign_and_mismatched_files_are_refused_precisely() {
    let path = common::tiny_model_file("slot2", 22, false);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let id = set.model_id().to_string();
    let mut st = m.new_state();
    let logits = m.forward_batch(&mut st, &PROMPT).unwrap();
    let bytes = Slot::encode_qwen35(&id, &PROMPT, &st, &logits);
    // another model
    assert!(matches!(
        Slot::decode(&bytes, "qwen35moe:0:0:0"),
        Err(SlotError::WrongModel { .. })
    ));
    let e = Slot::decode(&bytes, "other").unwrap_err().to_string();
    assert!(e.contains("fingerprint"), "{e}");
    // a flipped byte anywhere is caught by the checksum
    for at in [0, 20, bytes.len() / 2, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[at] ^= 0x40;
        assert!(Slot::decode(&bad, &id).is_err(), "byte {at}");
    }
    // truncation and garbage
    assert!(matches!(
        Slot::decode(&bytes[..bytes.len() - 5], &id),
        Err(SlotError::Damaged(_))
    ));
    assert!(matches!(
        Slot::decode(b"not a session", &id),
        Err(SlotError::Damaged(_))
    ));
    assert!(matches!(Slot::decode(&[], &id), Err(SlotError::Damaged(_))));
    // a state of the wrong shape for this model (other layer count) is refused even with a valid checksum
    let mut shorter = st.clone();
    shorter.layers.pop();
    let odd = Slot::encode_qwen35(&id, &PROMPT, &shorter, &logits);
    let back = Slot::decode(&odd, &id).unwrap();
    assert!(back.into_qwen35(&m).is_err());
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}
