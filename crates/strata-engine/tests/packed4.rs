//! S04-R071..R073: the Qwen4-35B-A3B packing of the qwen4exp GGUF (fused linear-layer and hyper-connection tensors, the MTP block as the
//! last layer of the main file) loads as the same model as the unpacked tensors and gives bit-identical logits.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 2];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn logits(path: &std::path::Path) -> (usize, Vec<u32>) {
    let set = GgufSet::open(path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut st = m.new_state();
    let last = PROMPT
        .iter()
        .map(|&t| m.forward(&mut st, t, None).unwrap())
        .last()
        .unwrap();
    (m.hp.n_layer, bits(&last))
}

// covers S04-R071
// covers S04-R072
// covers S04-R073
#[test]
fn the_packed_model_is_the_unpacked_model() {
    let plain = common::tiny_qwen4_file("pk-plain", 11);
    let packed = common::tiny_qwen4_packed_file("pk", 11);
    let (np, lp) = logits(&plain);
    let (nk, lk) = logits(&packed);
    std::fs::remove_file(plain).unwrap();
    std::fs::remove_file(packed).unwrap();
    assert_eq!(np, 4);
    assert_eq!(nk, 4, "block_count 5 minus nextn_predict_layers 1");
    assert_eq!(
        lp, lk,
        "fused tensors and the ignored MTP block change nothing"
    );
}

// covers S04-R072
#[test]
fn a_fused_tensor_of_the_wrong_height_is_refused() {
    let (meta, mut ts) = common::tiny_qwen4_packed_parts(11, &[]);
    let t = ts
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_qkv_gate.weight")
        .unwrap();
    // one row too few: the split would run past the data
    t.dims[1] -= 1;
    let row = (t.dims[0] * 4) as usize;
    t.data.truncate(t.data.len() - row);
    let bytes = strata_gguf::writer::write_gguf(&meta, &ts, 32);
    let path = std::env::temp_dir().join(format!("strata-pk-bad-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let err = Qwen4Exp::load(&set).err().map(|e| e.to_string());
    drop(set);
    std::fs::remove_file(path).unwrap();
    let err = err.expect("a short fused tensor must be refused");
    assert!(err.contains("attn_qkv_gate"), "{err}");
}
