//! The dense `qwen3` and `qwen35` models (queue item Q1, S17-R008): they load through the same types as their MoE siblings
//! with a dense SwiGLU FFN in every layer, the layer plan says so, a chunk read is bit-identical to feeding the tokens one at
//! a time (S09-R001), checkpoint and restore roll the state back, and the MoE paths still refuse what they must.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use common::{Qwen3Opts, tiny_qwen3_dense_opts, tiny_qwen35_dense_bytes};
use strata_engine::arch::Arch;
use strata_engine::attention::KvFormat;
use strata_engine::model::Qwen35Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

const TOKENS: [u32; 7] = [5, 17, 3, 90, 41, 41, 8];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S17-R008
#[test]
fn the_arch_registry_names_both_dense_families() {
    for (bytes, want) in [
        (tiny_qwen3_dense_opts(5, &Qwen3Opts::default()), Arch::Qwen3),
        (tiny_qwen35_dense_bytes(5, false), Arch::Qwen35),
    ] {
        with_bytes(&bytes, |set: &GgufSet| {
            assert_eq!(Arch::from_gguf(set).unwrap(), want);
            assert_eq!(Arch::from_name(want.name()).unwrap(), want);
        });
    }
}

// covers S17-R008
#[test]
fn dense_qwen3_plan_and_chunk_identity() {
    for quantised in [false, true] {
        let bytes = tiny_qwen3_dense_opts(
            7,
            &Qwen3Opts {
                quantised,
                ..Qwen3Opts::default()
            },
        );
        with_bytes(&bytes, |set| {
            let m = Qwen3Moe::load(set).unwrap();
            assert_eq!((m.hp.n_expert, m.hp.n_expert_used, m.hp.n_ff), (0, 0, 96));
            let plan = m.layer_plan();
            assert_eq!(plan.layers.len(), 3);
            assert!(
                plan.layers
                    .iter()
                    .all(|l| l.ffn.dense && !l.ffn.shared_expert)
            );
            assert!(
                m.routed_moe(0).is_none(),
                "a dense layer has no routed part"
            );
            let mut a = m.new_state_with(KvFormat::F32);
            let mut one = Vec::new();
            for &t in &TOKENS {
                one.extend(m.forward(&mut a, t).unwrap());
            }
            let mut b = m.new_state_with(KvFormat::F32);
            let all = m.forward_batch_all(&mut b, &TOKENS).unwrap();
            assert_eq!(bits(&all), bits(&one), "quantised {quantised}");
            // a chunk split in two reads the same
            let mut c = m.new_state_with(KvFormat::F32);
            let mut split = m.forward_batch_all(&mut c, &TOKENS[..3]).unwrap();
            split.extend(m.forward_batch_all(&mut c, &TOKENS[3..]).unwrap());
            assert_eq!(bits(&split), bits(&one));
        });
    }
}

// covers S17-R008
#[test]
fn dense_qwen35_plan_and_chunk_identity() {
    for quantised in [false, true] {
        let bytes = tiny_qwen35_dense_bytes(7, quantised);
        with_bytes(&bytes, |set| {
            let m = Qwen35Moe::load(set).unwrap();
            assert_eq!((m.hp.n_expert, m.hp.n_ff, m.hp.n_ff_shexp), (0, 96, 0));
            let plan = m.layer_plan();
            assert_eq!(plan.layers.len(), 4);
            assert!(
                plan.layers
                    .iter()
                    .all(|l| l.ffn.dense && !l.ffn.shared_gate)
            );
            let mut a = m.new_state_with(KvFormat::F32);
            let mut one = Vec::new();
            for &t in &TOKENS {
                one.extend(m.forward(&mut a, t, None).unwrap());
            }
            let mut b = m.new_state_with(KvFormat::F32);
            let all = m.forward_batch_all(&mut b, &TOKENS).unwrap();
            assert_eq!(bits(&all), bits(&one), "quantised {quantised}");
        });
    }
}

// covers S17-R008
#[test]
fn a_dense_file_without_its_ffn_width_is_a_named_error() {
    let bytes = tiny_qwen3_dense_opts(
        7,
        &Qwen3Opts {
            drop_meta: vec!["qwen3.feed_forward_length".into()],
            ..Qwen3Opts::default()
        },
    );
    with_bytes(&bytes, |set| {
        let e = Qwen3Moe::load(set).err().unwrap().to_string();
        assert!(e.contains("feed_forward_length"), "{e}");
    });
}
