//! The MTP block inside the Qwen4-35B-A3B main file (`blk.{n_layer}.*` plus `nextn.*`, S06-R030) binds as a draft head and runs
//! a cell: finite logits over the vocabulary, and the same input twice gives the same output.
#![allow(missing_docs)]

use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::{MtpDrafter, draft_head_report};
use strata_gguf::GgufSet;
use strata_testkit::tiny_qwen4_packed_file;

// covers S06-R030
#[test]
fn the_in_file_mtp_block_is_a_draft_head() {
    let path = tiny_qwen4_packed_file("nextn", 21);
    let set = GgufSet::open(&path).unwrap();
    assert!(
        draft_head_report(&set, None).embedded,
        "a qwen4exp file with the nextn block carries its own head"
    );
    let main = Qwen4Exp::load(&set).unwrap();
    assert_eq!(main.hp.n_layer, 4);
    let mut d = MtpDrafter::load(&set, &main).expect("bind blk.4 + nextn.*");
    let dh = main.hp.hc * main.hp.n_embd;
    let res: Vec<f32> = (0..dh).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
    let a = d.cell(0, &res, 5).expect("cell");
    assert_eq!(a.logits.len(), main.hp.n_vocab);
    assert_eq!(a.residual.len(), dh);
    assert!(a.logits.iter().all(|v| v.is_finite()));
    let mut d2 = MtpDrafter::load(&set, &main).unwrap();
    let b = d2.cell(0, &res, 5).unwrap();
    assert_eq!(a, b, "deterministic");
    // a different next token changes the draft
    let mut d3 = MtpDrafter::load(&set, &main).unwrap();
    let c = d3.cell(0, &res, 6).unwrap();
    assert_ne!(a.logits, c.logits);
}
