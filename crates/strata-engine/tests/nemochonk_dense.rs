//! S27-R006: the matrices a device offload holds for `nemochonk`.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::nemochonk::{self, NemoChonk};

// covers S27-R006
#[test]
fn the_dense_set_is_every_q8_0_product_matrix_and_nothing_else() {
    with_bytes(&common::tiny_nemochonk_q8(3), |set| {
        NemoChonk::load(set).unwrap();
        let t = nemochonk::dense_tensors(set);
        let names: Vec<&str> = t.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&"output.weight"));
        for want in [
            "blk.0.attn_q.weight",
            "blk.0.attn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.2.indexer.attn_k.weight",
            "blk.2.ffn_up_shexp.weight",
        ] {
            assert!(names.contains(&want), "{want} missing");
        }
        for d in &t {
            assert!(!d.name.contains("_exps") && d.name != "token_embd.weight");
            let info = set.tensor_info(&d.name).unwrap();
            assert_eq!(info.ty, strata_gguf::GgmlType::Q8_0, "{}", d.name);
            assert_eq!((d.cols as u64, d.rows as u64), (info.dims[0], info.dims[1]));
        }
        // the latent projection stays on the CPU with the router and the experts (S27-R006)
        assert!(!names.iter().any(|n| n.ends_with("ffn_latent_down.weight")));
        // the router, the indexer's head weights and a latent too narrow for Q8_0 stay F32 on the CPU
        assert!(!names.iter().any(|n| n.ends_with("ffn_gate_inp.weight")));
        assert!(!names.iter().any(|n| n.ends_with("ffn_latent_up.weight")));
    });
}

// covers S27-R006
#[test]
fn an_f32_file_has_no_dense_set() {
    with_bytes(&common::tiny_nemochonk_with(3, &[]), |set| {
        assert!(nemochonk::dense_tensors(set).is_empty());
    });
}
