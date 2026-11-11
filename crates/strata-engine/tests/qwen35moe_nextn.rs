//! A `qwen35moe` file with a next-token-prediction (MTP) block, as Ornith-1.5 ships (`block_count` 41,
//! `nextn_predict_layers = 1`): the trunk is the first 40 blocks, the nextn block is not bound as a layer
//! (queue item Q0b; before the fix the load failed with `missing tensor blk.40.attn_qkv.weight`).
#![allow(missing_docs)]

#[path = "common/device/mod.rs"]
mod device;

use device::qwen4::Kinds4;
use device::qwen35::{Cfg35, write};
use strata_engine::model::Qwen35Moe;
use strata_gguf::{GgmlType, GgufSet, Value};

fn set(nextn: bool) -> GgufSet {
    let c = Cfg35 {
        nextn,
        ..Cfg35::base(41, Kinds4::a(), GgmlType::Bf16)
    };
    GgufSet::from_bytes(write(&c)).expect("gguf")
}

// covers S17-R003
#[test]
fn the_nextn_block_is_not_a_trunk_layer() {
    let with = set(true);
    assert_eq!(with.get_u64("qwen35moe.block_count"), Some(5));
    assert!(with.tensor_info("blk.4.nextn.eh_proj.weight").is_some());
    let m = Qwen35Moe::load(&with).expect("loads with the nextn block present");
    assert_eq!(m.hp.n_layer, 4);
    assert_eq!(m.layer_plan().layers.len(), 4);
    // the same trunk without the extra block binds identically
    let plain = set(false);
    let without = Qwen35Moe::load(&plain).expect("plain file");
    assert_eq!(without.hp.n_layer, 4);
}

// covers S17-R003
#[test]
fn a_nextn_count_without_its_tensors_keeps_every_block() {
    // llama.cpp drops the count when the tensors are absent: `block_count` stays the trunk.
    let mut c = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    c.extra_meta
        .push(("qwen35moe.nextn_predict_layers".to_owned(), Value::U32(1)));
    let file = GgufSet::from_bytes(write(&c)).unwrap();
    let m = Qwen35Moe::load(&file).expect("loads");
    assert_eq!(m.hp.n_layer, 4);
}
