//! `granitehybrid` and `nemotron_h_moe` (spec S17-R011) on tiny random models: hyperparameters and layer kinds, a batch read
//! equal to feeding the tokens one at a time, a session slot that resumes bit for bit, and the named refusals.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use common::{tiny_granitehybrid_with, tiny_nemotron_h_with};
use strata_engine::arch::{Arch, ArchError};
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::model::LayerState;
use strata_engine::nemotron_h::NemotronH;
use strata_engine::slotfile::Slot;
use strata_gguf::Value;

const TOKENS: [u32; 7] = [5, 17, 3, 90, 41, 41, 8];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S17-R011
#[test]
fn a_nemotron_slot_with_a_dropped_attention_cache_is_refused() {
    use strata_engine::attention::{KvCache, KvFormat};
    use strata_engine::slotfile::SlotError;
    with_bytes(&tiny_nemotron_h_with(7, &[]), |set| {
        let m = NemotronH::load(set).unwrap();
        let mut live = m.new_state();
        let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
        let il = (0..m.hp.n_layer)
            .find(|&i| m.is_attention(i))
            .expect("the fixture has an attention layer");
        let LayerState::Attn(c) = &mut live.layers[il] else {
            panic!("an attention-layer state is a cache");
        };
        *c = KvCache::new(KvFormat::F32);
        let bytes = Slot::encode_nemotron_h("m", &TOKENS[..4], &live, &logits);
        let err = match Slot::decode(&bytes, "m").unwrap().into_nemotron_h(&m) {
            Err(e) => e,
            Ok(_) => panic!("an empty cache for a real attention layer must be refused"),
        };
        assert!(matches!(err, SlotError::Mismatch(_)), "{err}");
    });
}

// covers S17-R011
#[test]
fn granitehybrid_loads_with_its_layer_kinds_and_scales() {
    with_bytes(&tiny_granitehybrid_with(7, &[]), |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Granitehybrid);
        let m = GraniteHybrid::load(set).unwrap();
        assert_eq!(
            (m.hp.n_layer, m.hp.n_head, m.hp.n_head_kv, m.hp.head_dim),
            (4, 4, 2, 16)
        );
        assert!(!m.hp.rope && m.hp.attention_scale == 0.05);
        assert_eq!(
            (m.hp.embedding_scale, m.hp.residual_scale, m.hp.logit_scale),
            (3.0, 0.3, 2.0)
        );
        assert_eq!(
            (0..4).map(|il| m.is_mamba(il)).collect::<Vec<_>>(),
            [true, true, false, true]
        );
        let st = m.new_state();
        assert!(matches!(st.layers[0], LayerState::Linear(_)));
        assert!(matches!(st.layers[2], LayerState::Attn(_)));
    });
}

// covers S17-R011
#[test]
fn nemotron_h_loads_with_its_block_kinds() {
    with_bytes(&tiny_nemotron_h_with(7, &[]), |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::NemotronHMoe);
        let m = NemotronH::load(set).unwrap();
        assert_eq!((m.hp.n_layer, m.hp.n_expert, m.hp.n_expert_used), (6, 8, 2));
        assert!(m.hp.weights_norm && m.hp.weights_scale == 2.5 && !m.hp.rope);
        assert_eq!(
            (0..6).map(|il| m.is_mamba(il)).collect::<Vec<_>>(),
            [true, false, false, true, false, false]
        );
    });
}

// covers S17-R011
#[test]
fn a_batch_read_equals_one_token_at_a_time_and_a_slot_resumes_bit_for_bit() {
    with_bytes(&tiny_granitehybrid_with(7, &[]), |set| {
        let m = GraniteHybrid::load(set).unwrap();
        let mut a = m.new_state();
        let mut one = Vec::new();
        for &t in &TOKENS {
            one.extend(m.forward(&mut a, t).unwrap());
        }
        let mut b = m.new_state();
        assert_eq!(
            bits(&m.forward_batch_all(&mut b, &TOKENS).unwrap()),
            bits(&one)
        );
        // a slot taken after four tokens continues like the live state
        let mut live = m.new_state();
        let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
        let bytes = Slot::encode_granitehybrid("m", &TOKENS[..4], &live, &logits);
        let mut restored = Slot::decode(&bytes, "m")
            .unwrap()
            .into_granitehybrid(&m)
            .unwrap();
        assert_eq!(
            bits(&m.forward_batch(&mut restored, &TOKENS[4..]).unwrap()),
            bits(&m.forward_batch(&mut live, &TOKENS[4..]).unwrap())
        );
        // a quantised cache keeps one scale row per `n_head_kv * head_dim` row: restoring it with one head's width
        // re-quantises every kv head with head 0's scale and silently changes the text
        use strata_engine::attention::KvFormat;
        for kv in [KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
            let mut live = m.new_state_with(kv);
            let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
            let bytes = Slot::encode_granitehybrid("m", &TOKENS[..4], &live, &logits);
            let mut restored = Slot::decode(&bytes, "m")
                .unwrap()
                .into_granitehybrid(&m)
                .unwrap();
            assert_eq!(
                bits(&m.forward_batch(&mut restored, &TOKENS[4..]).unwrap()),
                bits(&m.forward_batch(&mut live, &TOKENS[4..]).unwrap()),
                "{kv:?}"
            );
        }
    });
    with_bytes(&tiny_nemotron_h_with(7, &[]), |set| {
        let m = NemotronH::load(set).unwrap();
        let mut a = m.new_state();
        let mut one = Vec::new();
        for &t in &TOKENS {
            one.extend(m.forward(&mut a, t).unwrap());
        }
        let mut b = m.new_state();
        assert_eq!(
            bits(&m.forward_batch_all(&mut b, &TOKENS).unwrap()),
            bits(&one)
        );
        let mut live = m.new_state();
        let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
        let bytes = Slot::encode_nemotron_h("m", &TOKENS[..4], &live, &logits);
        let mut restored = Slot::decode(&bytes, "m")
            .unwrap()
            .into_nemotron_h(&m)
            .unwrap();
        assert_eq!(
            bits(&m.forward_batch(&mut restored, &TOKENS[4..]).unwrap()),
            bits(&m.forward_batch(&mut live, &TOKENS[4..]).unwrap())
        );
        // another family's slot is refused
        let other = Slot::encode_qwen3("m", &TOKENS[..4], &live, &logits);
        let e = Slot::decode(&other, "m")
            .unwrap()
            .into_nemotron_h(&m)
            .err()
            .unwrap();
        assert!(e.to_string().contains("another architecture"), "{e}");
    });
}

// covers S17-R011
#[test]
fn malformed_files_are_named_errors_and_the_architecture_guard_holds() {
    let scalar = tiny_granitehybrid_with(7, &[("attention.head_count_kv", Value::U32(2))]);
    with_bytes(&scalar, |set| {
        let e = GraniteHybrid::load(set).err().unwrap().to_string();
        assert!(
            e.contains("head_count_kv") && e.contains("per-layer"),
            "{e}"
        );
    });
    for (k, v, want) in [
        ("ssm.inner_size", Value::U32(130), "ssm.inner_size"),
        ("ssm.conv_kernel", Value::U32(1), "conv_kernel"),
        ("expert_used_count", Value::U32(9), "expert_used_count"),
    ] {
        with_bytes(&tiny_granitehybrid_with(7, &[(k, v)]), |set| {
            let e = GraniteHybrid::load(set).err().unwrap().to_string();
            assert!(e.contains(want), "{k}: {e}");
        });
    }
    // a hostile head_count * key_length is a typed error, not an overflow panic in the validation
    with_bytes(
        &tiny_granitehybrid_with(
            7,
            &[
                ("attention.head_count", Value::U64(u64::MAX - 1)),
                ("attention.key_length", Value::U32(16)),
            ],
        ),
        |set| {
            let e = GraniteHybrid::load(set).err().unwrap().to_string();
            assert!(e.contains("overflows"), "{e}");
        },
    );
    with_bytes(
        &tiny_nemotron_h_with(7, &[("expert_group_count", Value::U32(2))]),
        |set| {
            let e = NemotronH::load(set).err().unwrap().to_string();
            assert!(e.contains("expert groups"), "{e}");
        },
    );
    with_bytes(
        &tiny_nemotron_h_with(
            7,
            &[
                ("attention.head_count", Value::U64(u64::MAX - 1)),
                ("attention.key_length", Value::U32(16)),
            ],
        ),
        |set| {
            let e = NemotronH::load(set).err().unwrap().to_string();
            assert!(e.contains("overflows"), "{e}");
        },
    );
    // the wrong architecture is a typed error from each loader
    with_bytes(&tiny_nemotron_h_with(7, &[]), |set| {
        assert!(GraniteHybrid::load(set).is_err());
        assert!(matches!(
            Arch::from_name("nemotron_h_moe"),
            Ok(Arch::NemotronHMoe)
        ));
        assert!(matches!(
            Arch::from_name("nope"),
            Err(ArchError::Unsupported { .. })
        ));
    });
}

// covers S17-R012
#[test]
fn lfm2moe_loads_batches_and_resumes_from_a_slot() {
    use common::tiny_lfm2moe_with;
    use strata_engine::lfm2::Lfm2Moe;
    with_bytes(&tiny_lfm2moe_with(7, &[]), |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Lfm2Moe);
        let m = Lfm2Moe::load(set).unwrap();
        assert_eq!((m.hp.n_layer, m.hp.l_cache, m.hp.n_dense_lead), (4, 3, 1));
        assert_eq!(
            (0..4).map(|il| m.is_conv(il)).collect::<Vec<_>>(),
            [true, true, false, true]
        );
        let mut a = m.new_state();
        let mut one = Vec::new();
        for &t in &TOKENS {
            one.extend(m.forward(&mut a, t).unwrap());
        }
        let mut b = m.new_state();
        assert_eq!(
            bits(&m.forward_batch_all(&mut b, &TOKENS).unwrap()),
            bits(&one)
        );
        let mut live = m.new_state();
        let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
        let bytes = Slot::encode_lfm2("m", &TOKENS[..4], &live, &logits);
        let mut restored = Slot::decode(&bytes, "m").unwrap().into_lfm2(&m).unwrap();
        assert_eq!(
            bits(&m.forward_batch(&mut restored, &TOKENS[4..]).unwrap()),
            bits(&m.forward_batch(&mut live, &TOKENS[4..]).unwrap())
        );
        // as for granitehybrid: the quantised row width is the whole `n_head_kv * head_dim` cell
        use strata_engine::attention::KvFormat;
        for kv in [KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
            let mut live = m.new_state_with(kv);
            let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
            let bytes = Slot::encode_lfm2("m", &TOKENS[..4], &live, &logits);
            let mut restored = Slot::decode(&bytes, "m").unwrap().into_lfm2(&m).unwrap();
            assert_eq!(
                bits(&m.forward_batch(&mut restored, &TOKENS[4..]).unwrap()),
                bits(&m.forward_batch(&mut live, &TOKENS[4..]).unwrap()),
                "{kv:?}"
            );
        }
    });
    // the per-layer kv-head array marks the convolution layers; a scalar is refused by name, as are bad widths
    for (k, v, want) in [
        ("attention.head_count_kv", Value::U32(2), "per-layer"),
        ("shortconv.l_cache", Value::U32(1), "l_cache"),
        ("expert_gating_func", Value::U32(4), "expert_gating_func"),
        ("expert_used_count", Value::U32(9), "expert_used_count"),
        (
            "rope.dimension_count",
            Value::U32(4),
            "whole head is rotated",
        ),
    ] {
        with_bytes(&tiny_lfm2moe_with(7, &[(k, v)]), |set| {
            let e = Lfm2Moe::load(set).err().unwrap().to_string();
            assert!(e.contains(want), "{k}: {e}");
        });
    }
    // a hostile head_count * key_length is a typed error, not an overflow panic in the validation
    with_bytes(
        &tiny_lfm2moe_with(
            7,
            &[
                ("attention.head_count", Value::U64(u64::MAX - 1)),
                ("attention.key_length", Value::U32(16)),
            ],
        ),
        |set| {
            let e = Lfm2Moe::load(set).err().unwrap().to_string();
            assert!(e.contains("overflows"), "{e}");
        },
    );
}

// covers S17-R013
#[test]
fn a_gemma4_slot_with_more_layers_is_a_mismatch_not_a_panic() {
    use strata_engine::attention::{KvCache, KvFormat};
    use strata_engine::gemma4::Gemma4;
    use strata_engine::model::SeqState;
    use strata_engine::slotfile::SlotError;
    with_bytes(&common::tiny_gemma4_with(7, &[]), |set| {
        let m = Gemma4::load(set).unwrap();
        let mut live = m.new_state();
        let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
        let mut layers = live.layers.clone();
        layers.push(LayerState::Attn(KvCache::new(KvFormat::F32)));
        let longer = SeqState {
            pos: live.pos,
            layers,
        };
        let bytes = Slot::encode_gemma4("m", &TOKENS[..4], &longer, &logits);
        let err = match Slot::decode(&bytes, "m").unwrap().into_gemma4(&m) {
            Err(e) => e,
            Ok(_) => panic!("a slot with more layers than the model must be refused"),
        };
        assert!(matches!(err, SlotError::Mismatch(_)), "{err}");
    });
}

// covers S17-R013
#[test]
fn gemma4_loads_batches_and_resumes_from_a_slot() {
    use common::tiny_gemma4_with;
    use strata_engine::gemma4::Gemma4;
    with_bytes(&tiny_gemma4_with(7, &[]), |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Gemma4);
        let m = Gemma4::load(set).unwrap();
        assert_eq!(
            (m.hp.n_layer, m.hp.head_dim, m.hp.head_dim_swa, m.hp.window),
            (4, 32, 16, 4)
        );
        assert_eq!(
            (0..4).map(|il| m.is_swa(il)).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        let mut a = m.new_state();
        let mut one = Vec::new();
        for &t in &TOKENS {
            one.extend(m.forward(&mut a, t).unwrap());
        }
        let mut b = m.new_state();
        assert_eq!(
            bits(&m.forward_batch_all(&mut b, &TOKENS).unwrap()),
            bits(&one)
        );
        let mut live = m.new_state();
        let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
        let bytes = Slot::encode_gemma4("m", &TOKENS[..4], &live, &logits);
        let mut restored = Slot::decode(&bytes, "m").unwrap().into_gemma4(&m).unwrap();
        assert_eq!(
            bits(&m.forward_batch(&mut restored, &TOKENS[4..]).unwrap()),
            bits(&m.forward_batch(&mut live, &TOKENS[4..]).unwrap())
        );
        // a quantised cache keeps one scale row per layer width: a restore that re-quantises every layer with one
        // global width silently corrupts the SWA layers (their head size differs)
        use strata_engine::attention::KvFormat;
        for kv in [KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
            let mut live = m.new_state_with(kv);
            let logits = m.forward_batch(&mut live, &TOKENS[..4]).unwrap();
            let bytes = Slot::encode_gemma4("m", &TOKENS[..4], &live, &logits);
            let mut restored = Slot::decode(&bytes, "m").unwrap().into_gemma4(&m).unwrap();
            assert_eq!(
                bits(&m.forward_batch(&mut restored, &TOKENS[4..]).unwrap()),
                bits(&m.forward_batch(&mut live, &TOKENS[4..]).unwrap()),
                "{kv:?}"
            );
        }
        // rope scaling is the default and nothing else is accepted
        assert!(m.rope_scaling() == strata_engine::rope::RopeScaling::default());
    });
    // features the engine does not run are refused by name; bad widths too
    for (k, v, want) in [
        (
            "embedding_length_per_layer_input",
            Value::U32(8),
            "per-layer embeddings",
        ),
        ("attention.shared_kv_layers", Value::U32(1), "shared KV"),
        ("feed_forward_length", Value::U32(0), "feed_forward_length"),
        ("expert_used_count", Value::U32(9), "expert_used_count"),
        (
            "rope.dimension_count_swa",
            Value::U32(7),
            "rope.dimension_count_swa",
        ),
    ] {
        with_bytes(&tiny_gemma4_with(7, &[(k, v)]), |set| {
            let e = Gemma4::load(set).err().unwrap().to_string();
            assert!(e.contains(want), "{k}: {e}");
        });
    }
    // a hostile head_count * head width is a typed error, not an overflow panic in the validation
    with_bytes(
        &tiny_gemma4_with(
            7,
            &[
                ("attention.head_count", Value::U64(u64::MAX - 1)),
                ("attention.key_length", Value::U32(32)),
                ("attention.key_length_swa", Value::U32(16)),
            ],
        ),
        |set| {
            let e = Gemma4::load(set).err().unwrap().to_string();
            assert!(e.contains("overflows"), "{e}");
        },
    );
}

// covers S17-R011, S24-R029
#[test]
fn nemotron_h_chunked_batches_equal_one_token_at_a_time_bit_for_bit() {
    // the batched forward (the MoE blocks as grouped `matmul`s, chunks of 64 prompt tokens) must give the one-token path's logits and state
    with_bytes(&tiny_nemotron_h_with(7, &[]), |set| {
        let m = NemotronH::load(set).unwrap();
        let toks: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % 32).collect();
        let mut a = m.new_state();
        let mut last = Vec::new();
        for &t in &toks {
            last = m.forward(&mut a, t).unwrap();
        }
        let mut b = m.new_state();
        assert_eq!(bits(&m.forward_batch(&mut b, &toks).unwrap()), bits(&last));
        assert_eq!(a.pos, b.pos);
        // the states continue identically
        for &t in &[5u32, 9, 1] {
            assert_eq!(
                bits(&m.forward(&mut a, t).unwrap()),
                bits(&m.forward(&mut b, t).unwrap())
            );
        }
    });
}

// covers S17-R013, S24-R029
#[test]
fn gemma4_chunked_batches_equal_one_token_at_a_time_bit_for_bit() {
    // the batched forward (the routed experts as grouped `matmul`s, chunks of 64 prompt tokens) must give the one-token path's logits and state,
    // for the fused and the separate gate/up experts and with the per-expert output scale
    use common::tiny_gemma4_with;
    use strata_engine::gemma4::Gemma4;
    with_bytes(&tiny_gemma4_with(7, &[]), |set| {
        let m = Gemma4::load(set).unwrap();
        let toks: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % 32).collect();
        let mut a = m.new_state();
        let mut last = Vec::new();
        for &t in &toks {
            last = m.forward(&mut a, t).unwrap();
        }
        let mut b = m.new_state();
        assert_eq!(bits(&m.forward_batch(&mut b, &toks).unwrap()), bits(&last));
        assert_eq!(a.pos, b.pos);
        for &t in &[5u32, 9, 1] {
            assert_eq!(
                bits(&m.forward(&mut a, t).unwrap()),
                bits(&m.forward(&mut b, t).unwrap())
            );
        }
    });
}

// covers S17-R011, S24-R030
#[test]
fn granitehybrid_and_lfm2moe_chunked_batches_equal_one_token_at_a_time_bit_for_bit() {
    // the batched forward (grouped routed experts and batched Mamba / short-convolution projections, chunks of 64 prompt tokens) must give the
    // one-token path's logits and state
    use common::tiny_lfm2moe_with;
    use strata_engine::lfm2::Lfm2Moe;
    let toks: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % 32).collect();
    with_bytes(&tiny_granitehybrid_with(7, &[]), |set| {
        let m = GraniteHybrid::load(set).unwrap();
        let mut a = m.new_state();
        let mut last = Vec::new();
        for &t in &toks {
            last = m.forward(&mut a, t).unwrap();
        }
        let mut b = m.new_state();
        assert_eq!(bits(&m.forward_batch(&mut b, &toks).unwrap()), bits(&last));
        for &t in &[5u32, 9, 1] {
            assert_eq!(
                bits(&m.forward(&mut a, t).unwrap()),
                bits(&m.forward(&mut b, t).unwrap())
            );
        }
    });
    with_bytes(&tiny_lfm2moe_with(7, &[]), |set| {
        let m = Lfm2Moe::load(set).unwrap();
        let mut a = m.new_state();
        let mut last = Vec::new();
        for &t in &toks {
            last = m.forward(&mut a, t).unwrap();
        }
        let mut b = m.new_state();
        assert_eq!(bits(&m.forward_batch(&mut b, &toks).unwrap()), bits(&last));
        for &t in &[5u32, 9, 1] {
            assert_eq!(
                bits(&m.forward(&mut a, t).unwrap()),
                bits(&m.forward(&mut b, t).unwrap())
            );
        }
    });
}
