//! S10-R004/R006: session snapshots as files.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::mixtral::Mixtral;
use strata_engine::model::Qwen35Moe;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::slotfile::{Slot, SlotError};
use strata_gguf::GgufSet;

const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 8, 63, 2, 77];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Saves `$m`'s session, restores it with `$into`, continues one token on both sides, and compares the re-encoded
/// state. The encode kind and the binding are passed so each architecture uses its own (S17b-R009, S17c-R010,
/// S17d-R010).
macro_rules! round_trip {
    ($m:expr, $id:expr, $encode:path, $into:path) => {{
        let m = &$m;
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &PROMPT).unwrap();
        let bytes = $encode(&$id, &PROMPT, &st, &logits);
        let back = Slot::decode(&bytes, &$id).unwrap();
        assert_eq!(back.ids, PROMPT);
        assert_eq!(bits(&back.logits), bits(&logits));
        let mut resumed = $into(back, m).unwrap();
        // the restored state re-encodes to the same bytes (the encoding is canonical)
        assert_eq!($encode(&$id, &PROMPT, &resumed, &logits), bytes);
        let a = m.forward(&mut resumed, 3).unwrap();
        let b = m.forward(&mut st, 3).unwrap();
        assert_eq!(bits(&a), bits(&b));
    }};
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
fn a_state_with_a_partial_kv_row_is_damaged() {
    // a session file is user input: a K array that is not a whole number of rows used to be quantised into a phantom
    // cell (Q4 `len()` counts whole rows) or panic later in `to_f32` (Int8)
    let path = common::tiny_qwen3moe_file("slot-partial-row", 23);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen3Moe::load(&set).unwrap();
    let id = set.model_id().to_string();
    let mut st = m.new_state();
    let logits = m.forward_batch(&mut st, &PROMPT).unwrap();
    let row = m.hp.head_dim * m.hp.n_head_kv;
    let strata_engine::model::LayerState::Attn(c) = &mut st.layers[0] else {
        panic!("the first layer is attention");
    };
    let mut short = c.k.to_f32();
    short.pop();
    c.format = strata_engine::attention::KvFormat::Int8;
    c.k = strata_engine::attention::KvStore::from_f32(c.format, &short, row);
    c.v = strata_engine::attention::KvStore::from_f32(c.format, &short, row);
    let bytes = Slot::encode_qwen3(&id, &PROMPT, &st, &logits);
    let back = Slot::decode(&bytes, &id).unwrap();
    assert!(matches!(back.into_qwen3(&m), Err(SlotError::Damaged(_))));
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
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

// covers S17b-R009
#[test]
fn qwen3moe_sessions_round_trip() {
    let path = common::tiny_qwen3moe_file("slot-q3", 31);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen3Moe::load(&set).unwrap();
    let id = set.model_id().to_string();
    round_trip!(m, id, Slot::encode_qwen3, Slot::into_qwen3);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S17c-R010
#[test]
fn qwen2moe_sessions_round_trip() {
    let path = common::tiny_qwen2moe_file("slot-q2", 32);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen2Moe::load(&set).unwrap();
    let id = set.model_id().to_string();
    round_trip!(m, id, Slot::encode_qwen2, Slot::into_qwen2);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S19-R103
#[test]
fn the_model_free_binding_checks_the_same_shape() {
    let path = common::tiny_qwen3moe_file("slot-shape", 37);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen3Moe::load(&set).unwrap();
    let id = set.model_id().to_string();
    let mut st = m.new_state();
    let logits = m.forward_batch(&mut st, &PROMPT).unwrap();
    let bytes = Slot::encode_qwen3(&id, &PROMPT, &st, &logits);
    let (n, hd, nkv) = (m.hp.n_layer, m.hp.head_dim, m.hp.n_head_kv);
    // the model-free binding (the device engines') accepts the same state
    let bound = Slot::decode(&bytes, &id)
        .unwrap()
        .into_qwen3_shape(n, hd, nkv)
        .unwrap();
    assert_eq!(bound.pos as usize, PROMPT.len());
    assert_eq!(bound.layers.len(), n);
    // a wrong layer count or cell width is refused precisely
    match Slot::decode(&bytes, &id)
        .unwrap()
        .into_qwen3_shape(n + 1, hd, nkv)
    {
        Err(SlotError::Mismatch(e)) if e.contains("layers") => {}
        _ => panic!("a wrong layer count must be refused"),
    }
    match Slot::decode(&bytes, &id)
        .unwrap()
        .into_qwen3_shape(n, hd, nkv + 1)
    {
        Err(SlotError::Mismatch(e)) if e.contains("layer 0") => {}
        _ => panic!("a wrong cell width must be refused"),
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S17d-R010
#[test]
fn mixtral_sessions_round_trip() {
    let path = common::tiny_mixtral_file("slot-mx", 33);
    let set = GgufSet::open(&path).unwrap();
    let m = Mixtral::load(&set).unwrap();
    let id = set.model_id().to_string();
    round_trip!(m, id, Slot::encode_mixtral, Slot::into_mixtral);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S17b-R009, S17c-R010, S17d-R010
#[test]
fn a_slot_of_another_architecture_is_refused_by_kind() {
    let p3 = common::tiny_qwen3moe_file("slot-kind3", 34);
    let s3 = GgufSet::open(&p3).unwrap();
    let m3 = Qwen3Moe::load(&s3).unwrap();
    let p2 = common::tiny_qwen2moe_file("slot-kind2", 35);
    let s2 = GgufSet::open(&p2).unwrap();
    let m2 = Qwen2Moe::load(&s2).unwrap();
    let pm = common::tiny_mixtral_file("slot-kindmx", 36);
    let sm = GgufSet::open(&pm).unwrap();
    let mm = Mixtral::load(&sm).unwrap();
    // a qwen3 state sealed under another model's fingerprint passes the checksum and the model check, and is refused
    // on the kind byte alone
    let mut st = m3.new_state();
    let logits = m3.forward_batch(&mut st, &PROMPT).unwrap();
    for (id, into) in [
        (s2.model_id().to_string(), 0),
        (sm.model_id().to_string(), 1),
    ] {
        let bytes = Slot::encode_qwen3(&id, &PROMPT, &st, &logits);
        let back = Slot::decode(&bytes, &id).unwrap();
        let r = if into == 0 {
            back.into_qwen2(&m2)
        } else {
            back.into_mixtral(&mm)
        };
        assert!(
            matches!(r, Err(SlotError::Mismatch(ref e)) if e.contains("architecture")),
            "kind {into}"
        );
    }
    drop(mm);
    drop(sm);
    drop(m2);
    drop(s2);
    drop(m3);
    drop(s3);
    for p in [p3, p2, pm] {
        std::fs::remove_file(p).unwrap();
    }
}
