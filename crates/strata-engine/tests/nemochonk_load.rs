//! S26-R002: what a `nemochonk` file says about its blocks decides what runs; a file that lacks a part of it is refused by name.
#![allow(missing_docs)]

use strata_engine::nemochonk::{NemoChonk, dense_tensors};
use strata_gguf::Value;
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::{tiny_nemochonk_q8, tiny_nemochonk_with};

fn error(bytes: &[u8]) -> Option<String> {
    let mut got = None;
    with_bytes(bytes, |set| {
        got = NemoChonk::load(set).err().map(|e| e.to_string())
    });
    got
}

/// The file with the tensor `name` under another name of the same length.
fn without(name: &str) -> Vec<u8> {
    let mut bytes = tiny_nemochonk_with(3, &[]);
    let at = bytes
        .windows(name.len())
        .position(|w| w == name.as_bytes())
        .unwrap();
    bytes[at + name.len() - 1] = b'X';
    bytes
}

// covers S26-R002: blocks 0 and 5 have a dense FFN, 2 to 4 experts, 1 has none
#[test]
fn a_block_that_lacks_its_ffn_is_refused() {
    assert_eq!(error(&tiny_nemochonk_with(3, &[])), None);
    for il in [0, 2, 3, 4, 5] {
        let name = format!("blk.{il}.ffn_norm.weight");
        let e = error(&without(&name)).expect("a missing tensor");
        assert!(e.contains(&name), "{e}");
    }
}

// covers S26-R002
#[test]
fn an_ffn_the_metadata_does_not_name_is_refused() {
    let none = Value::Array([0u32, 0, 0, 0, 0, 48].map(Value::U32).to_vec());
    let e = error(&tiny_nemochonk_with(3, &[("feed_forward_length", none)])).expect("a refusal");
    assert!(e.contains("blk.0.ffn_norm.weight"), "{e}");
}

// covers S26-R002: llama.cpp takes one draft layer at most, and something before it
#[test]
fn a_wrong_count_of_draft_layers_is_refused() {
    let with = |n: u32| {
        error(&tiny_nemochonk_with(
            3,
            &[("nextn_predict_layers", Value::U32(n))],
        ))
    };
    assert_eq!((with(0), with(1)), (None, None));
    for n in [2, 6, 7, u32::MAX] {
        let e = with(n).expect("a refusal");
        assert!(e.contains("nextn_predict_layers"), "{e}");
    }
    let one = [
        ("block_count", Value::U32(1)),
        ("nextn_predict_layers", Value::U32(1)),
    ];
    let e = error(&tiny_nemochonk_with(3, &one)).expect("a refusal");
    assert!(e.contains("nextn_predict_layers"), "{e}");
}

// covers S26-R002
#[test]
fn expert_weights_of_a_wrong_kind_are_refused() {
    for (key, bad) in [
        ("expert_weights_norm", Value::U32(1)),
        ("expert_weights_scale", Value::Bool(true)),
        ("expert_weights_scale", Value::F32(f32::NAN)),
        ("ssm.decay_min", Value::F32(f32::NEG_INFINITY)),
    ] {
        let e = error(&tiny_nemochonk_with(3, &[(key, bad)])).expect("a refusal");
        assert!(e.contains(key), "{e}");
    }
}

// covers S27-R006: a device holds what the engine multiplies by, not the draft layer behind it
#[test]
fn a_draft_layer_is_not_offered_to_a_device() {
    let mut bytes = tiny_nemochonk_q8(3);
    let names = |bytes: &[u8]| {
        let mut names = Vec::new();
        with_bytes(bytes, |set| {
            names = dense_tensors(set).into_iter().map(|t| t.name).collect()
        });
        names
    };
    let all = names(&bytes);
    assert!(all.iter().any(|n| n.starts_with("blk.5.")));
    // a block past the count: the same file with its first block's `ffn_up` renamed to one of block 9
    let (from, to) = (b"blk.0.ffn_up.weight", b"blk.9.ffn_up.weight");
    let at = bytes.windows(from.len()).position(|w| w == from).unwrap();
    bytes[at..at + to.len()].copy_from_slice(to);
    let left = names(&bytes);
    assert_eq!(left.len(), all.len() - 1);
    assert!(!left.iter().any(|n| n.starts_with("blk.9.")));
}
