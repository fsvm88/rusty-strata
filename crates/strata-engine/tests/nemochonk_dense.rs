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

// covers S27-R018, S27-R019: what a backend's store is compared with at the load
#[test]
fn the_expert_kinds_are_the_distinct_pairs_of_the_moe_blocks() {
    use strata_gguf::GgmlType::{self, F16, F32, Mxfp4};
    let kinds = |bytes: &[u8]| {
        with_bytes(bytes, |set| {
            NemoChonk::load(set).unwrap();
            nemochonk::expert_kinds(set)
        })
    };
    assert_eq!(kinds(&common::tiny_nemochonk_q8(3)), [(F32, F32)]);
    assert_eq!(kinds(&common::tiny_nemochonk_mxfp4(3)), [(Mxfp4, Mxfp4)]);
    // `up` and `down` apart
    let down = |n: &str| -> GgmlType { if n.contains("down") { F16 } else { Mxfp4 } };
    let bytes = common::tiny_nemochonk_experts(3, &down);
    assert_eq!(kinds(&bytes), [(Mxfp4, F16)]);
    // one block unlike the others, in block order: 2, 3 and 4 have experts
    let last = |n: &str| -> GgmlType { if n.starts_with("blk.4.") { F32 } else { Mxfp4 } };
    let bytes = common::tiny_nemochonk_experts(3, &last);
    assert_eq!(kinds(&bytes), [(Mxfp4, Mxfp4), (F32, F32)]);
}

// covers S27-R027
#[test]
fn expert_stacks_keep_gguf_block_indices_and_validated_shapes() {
    with_bytes(&common::tiny_nemochonk_mxfp4(3), |set| {
        assert_eq!(nemochonk::profile_dimensions(set).unwrap(), (6, 8));
        let stacks = nemochonk::expert_stacks(set).unwrap();
        assert_eq!(
            stacks
                .iter()
                .map(|(block, _, _)| *block)
                .collect::<Vec<_>>(),
            [2, 3, 4]
        );
        for (block, up, down) in stacks {
            assert_eq!((up.rows, up.cols, up.n), (32, 32, 8));
            assert_eq!((down.rows, down.cols, down.n), (32, 32, 8));
            assert_eq!(up.ty, strata_gguf::GgmlType::Mxfp4);
            assert_eq!(down.ty, strata_gguf::GgmlType::Mxfp4);
            assert_eq!(
                up.data.as_ptr(),
                set.tensor_data(&format!("blk.{block}.ffn_up_exps.weight"))
                    .unwrap()
                    .as_ptr()
            );
            assert_eq!(
                down.data.as_ptr(),
                set.tensor_data(&format!("blk.{block}.ffn_down_exps.weight"))
                    .unwrap()
                    .as_ptr()
            );
        }
    });
}

// covers S27-R027
#[test]
fn expert_stacks_refuses_a_metadata_tensor_shape_mismatch_by_name() {
    let bytes =
        common::tiny_nemochonk_mxfp4_with(3, &[("moe_latent_size", strata_gguf::Value::U32(16))]);
    with_bytes(&bytes, |set| {
        let error = nemochonk::expert_stacks(set)
            .map(|_| ())
            .expect_err("the mismatched metadata must be refused")
            .to_string();
        assert!(error.contains("ffn_up_exps.weight"), "{error}");
    });
}

// covers S27-R027
#[test]
fn expert_stacks_refuses_routed_blocks_with_zero_experts() {
    let bytes =
        common::tiny_nemochonk_mxfp4_with(3, &[("expert_count", strata_gguf::Value::U32(0))]);
    with_bytes(&bytes, |set| {
        let error = nemochonk::expert_stacks(set)
            .map(|_| ())
            .expect_err("zero experts with routed blocks must be refused")
            .to_string();
        assert!(error.contains("expert_count"), "{error}");
    });
}
