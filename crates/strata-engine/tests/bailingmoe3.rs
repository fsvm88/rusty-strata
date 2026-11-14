//! `bailingmoe3` (spec S17-R010) on a tiny random model: the hyperparameters and layer kinds, a batch read equal to feeding the
//! tokens one at a time, a session slot that resumes bit for bit, the checkpoint rollback, and the named refusals.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use common::tiny_bailingmoe3_with;
use strata_engine::arch::Arch;
use strata_engine::attention::KvFormat;
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::model::LayerState;
use strata_engine::slotfile::Slot;
use strata_gguf::Value;

const TOKENS: [u32; 7] = [5, 17, 3, 90, 41, 41, 8];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S17-R010
#[test]
fn the_model_loads_with_its_layer_kinds_and_hyperparameters() {
    with_bytes(&tiny_bailingmoe3_with(7, &[]), |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Bailingmoe3);
        let m = BailingMoe3::load(set).unwrap();
        assert_eq!((m.hp.n_layer, m.hp.n_head, m.hp.head_dim), (4, 4, 16));
        assert_eq!((m.hp.n_expert, m.hp.n_groups, m.hp.n_group_used), (8, 2, 1));
        assert!(m.hp.sigmoid_gating && m.hp.weights_norm && m.hp.weights_scale == 2.5);
        assert_eq!(
            (0..4).map(|il| m.is_kda(il)).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        let st = m.new_state();
        assert!(matches!(st.layers[0], LayerState::Linear(_)));
        assert!(matches!(st.layers[3], LayerState::Attn(_)));
        assert_eq!(m.cache_row_width(), 32 + 8);
    });
}

// covers S17-R010
#[test]
fn a_batch_read_equals_feeding_one_token_at_a_time_and_the_cache_has_the_documented_shape() {
    with_bytes(&tiny_bailingmoe3_with(7, &[]), |set| {
        let m = BailingMoe3::load(set).unwrap();
        let mut a = m.new_state_with(KvFormat::F32);
        let mut one = Vec::new();
        for &t in &TOKENS {
            one.extend(m.forward(&mut a, t).unwrap());
        }
        let mut b = m.new_state_with(KvFormat::F32);
        let all = m.forward_batch_all(&mut b, &TOKENS).unwrap();
        assert_eq!(bits(&all), bits(&one));
        let mut c = m.new_state_with(KvFormat::F32);
        let last = m.forward_batch(&mut c, &TOKENS).unwrap();
        assert_eq!(bits(&last), bits(&one[one.len() - m.hp.n_vocab..]));
        // the MLA layer holds one latent row per token, the delta-attention layers a fixed-size state
        let LayerState::Attn(cache) = &c.layers[3] else {
            panic!("layer 3 is MLA")
        };
        assert_eq!(cache.k.len(), TOKENS.len() * m.cache_row_width());
        assert!(cache.v.is_empty());
        let LayerState::Linear(s0) = &c.layers[0] else {
            panic!("layer 0 is delta attention")
        };
        assert_eq!(s0.s.len(), 4 * 16 * 16);
        assert_eq!(s0.conv.len(), 3 * (4 - 1) * 64);
    });
}

// covers S17-R010
#[test]
fn a_session_slot_resumes_bit_for_bit() {
    with_bytes(&tiny_bailingmoe3_with(7, &[]), |set| {
        let m = BailingMoe3::load(set).unwrap();
        let mut a = m.new_state_with(KvFormat::F32);
        let logits = m.forward_batch(&mut a, &TOKENS[..4]).unwrap();
        let bytes = Slot::encode_bailingmoe3("m", &TOKENS[..4], &a, &logits);
        let slot = Slot::decode(&bytes, "m").unwrap();
        let mut b = slot.into_bailingmoe3(&m).unwrap();
        let want = m.forward_batch(&mut a, &TOKENS[4..]).unwrap();
        let got = m.forward_batch(&mut b, &TOKENS[4..]).unwrap();
        assert_eq!(bits(&got), bits(&want));
        // another architecture's slot is refused
        let other = Slot::encode_qwen3("m", &TOKENS[..4], &a, &logits);
        let err = Slot::decode(&other, "m")
            .unwrap()
            .into_bailingmoe3(&m)
            .err()
            .unwrap();
        assert!(err.to_string().contains("another architecture"), "{err}");
    });
}

// covers S17-R010
#[test]
fn malformed_files_are_named_errors() {
    // the per-layer kv-head array is what marks the delta-attention layers
    let scalar = tiny_bailingmoe3_with(7, &[("attention.head_count_kv", Value::U32(1))]);
    with_bytes(&scalar, |set| {
        let e = BailingMoe3::load(set).err().unwrap().to_string();
        assert!(
            e.contains("head_count_kv") && e.contains("per-layer"),
            "{e}"
        );
    });
    let cases: Vec<(&str, Value, &str)> = vec![
        ("kda.gate_lower_bound", Value::F32(0.5), "gate_lower_bound"),
        ("expert_gating_func", Value::U32(7), "expert_gating_func"),
        (
            "expert_group_used_count",
            Value::U32(5),
            "expert_group_count",
        ),
        ("ssm.conv_kernel", Value::U32(1), "conv_kernel"),
        ("attention.key_length_mla", Value::U32(8), "key_length_mla"),
        ("kda.safe_gate", Value::Bool(false), "safe_gate"),
        // a hostile head_count * key_length is a typed error, not an overflow panic in the validation
        (
            "attention.head_count",
            Value::U64(u64::MAX - 1),
            "overflows",
        ),
    ];
    for (k, v, want) in cases {
        let bytes = tiny_bailingmoe3_with(7, &[(k, v)]);
        with_bytes(&bytes, |set| {
            let e = BailingMoe3::load(set).err().unwrap().to_string();
            assert!(e.contains(want), "{k}: {e}");
        });
    }
}
