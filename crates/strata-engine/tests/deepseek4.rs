//! DeepSeek V4 (`deepseek4`, spec S17h) on a tiny random model: hyperparameters, tensor binding, unsupported features, chunk
//! invariance, checkpoint and restore, the window and compressor behaviour.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{Deepseek4Opts, N_VOCAB};
use strata_engine::attention::KvFormat;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::model::{LayerState, ModelError, SeqState};
use strata_engine::slotfile::{Slot, SlotError};
use strata_gguf::{GgufSet, Value};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A deterministic token stream.
fn tokens(n: usize) -> Vec<u32> {
    let mut s = 12345u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % N_VOCAB as u64) as u32
        })
        .collect()
}

fn with_bytes<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("strata-ds4t-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

fn with_model<R>(bytes: &[u8], f: impl FnOnce(&Deepseek4) -> R) -> R {
    with_bytes("m", bytes, |set| f(&Deepseek4::load(set).unwrap()))
}

fn load_error(opts: &Deepseek4Opts) -> String {
    let bytes = common::tiny_deepseek4_opts(5, opts);
    with_bytes("err", &bytes, |set| match Deepseek4::load(set) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    })
}

fn meta(k: &str, v: Value) -> Deepseek4Opts {
    Deepseek4Opts {
        meta: vec![(k.to_owned(), v)],
        ..Deepseek4Opts::default()
    }
}

// covers S17h-R001
#[test]
fn hyperparameters_load() {
    let bytes = common::tiny_deepseek4_opts(1, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let hp = &m.hp;
        assert_eq!((hp.n_layer, hp.n_embd, hp.n_head), (6, 64, 4));
        assert_eq!((hp.head_dim, hp.rope, hp.nope()), (64, 16, 48));
        assert_eq!(
            (hp.q_lora, hp.o_groups, hp.o_lora, hp.n_swa),
            (32, 2, 16, 16)
        );
        assert_eq!(hp.ratios, vec![0, 4, 128, 4, 128, 0]);
        assert_eq!(
            (hp.indexer.n_head, hp.indexer.head_dim, hp.indexer.top_k),
            (2, 64, 8)
        );
        assert_eq!(
            (hp.hc_mult, hp.hc_sinkhorn_iters, hp.hash_layers),
            (4, 3, 2)
        );
        assert_eq!(hp.swiglu_clamp_exp, vec![2.0, 0.0, 1.5, 0.0, 3.0, 0.0]);
        // the shexp clamp defaults to the routed one
        assert_eq!(hp.swiglu_clamp_shexp, hp.swiglu_clamp_exp);
        assert_eq!(
            (hp.n_expert, hp.n_expert_used, hp.n_expert_shared),
            (8, 2, 1)
        );
        assert!(hp.expert_weights_norm);
    });
}

// covers S17h-R001
#[test]
fn missing_keys_and_invalid_values_are_named_errors() {
    for key in [
        "block_count",
        "embedding_length",
        "attention.head_count",
        "attention.key_length",
        "rope.dimension_count",
        "attention.q_lora_rank",
        "attention.output_group_count",
        "attention.output_lora_rank",
        "attention.sliding_window",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "attention.compress_ratios",
        "attention.compress_rope_freq_base",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "expert_shared_count",
        "expert_weights_scale",
        "expert_weights_norm",
        "expert_gating_func",
        "swiglu_clamp_exp",
        "hash_layer_count",
        "hyper_connection.count",
        "hyper_connection.sinkhorn_iterations",
        "hyper_connection.epsilon",
        "rope.freq_base",
        "attention.layer_norm_rms_epsilon",
    ] {
        let e = load_error(&Deepseek4Opts {
            drop_meta: vec![format!("deepseek4.{key}")],
            ..Deepseek4Opts::default()
        });
        assert!(e.contains(&format!("deepseek4.{key}")), "{key}: {e}");
    }
    for (key, v, needle) in [
        ("attention.sliding_window", Value::U32(0), "zero"),
        ("attention.indexer.top_k", Value::U32(0), "zero"),
        ("rope.dimension_count", Value::U32(15), "even"),
        (
            "rope.dimension_count",
            Value::U32(64),
            "below attention.key_length",
        ),
        ("attention.indexer.key_length", Value::U32(8), "below rope"),
        ("attention.output_group_count", Value::U32(3), "multiple"),
        ("expert_used_count", Value::U32(9), "exceeds expert_count"),
        ("hash_layer_count", Value::U32(7), "exceeds block_count"),
        ("hyper_connection.count", Value::U32(2), "4 streams"),
        ("expert_gating_func", Value::U32(2), "sqrt-softplus"),
        ("attention.value_length", Value::U32(32), "differs"),
        (
            "attention.compress_ratios",
            Value::Array(vec![Value::U32(0); 3]),
            "shorter",
        ),
        (
            "attention.compress_ratios",
            Value::Array(
                [0u32, 4, 8, 4, 128, 0]
                    .iter()
                    .map(|&r| Value::U32(r))
                    .collect(),
            ),
            "only 0, 4 and 128",
        ),
        // a hostile head_count * key_length is a typed error, not an overflow panic in the validation
        (
            "attention.head_count",
            Value::U64(u64::MAX - 1),
            "overflows",
        ),
    ] {
        let e = load_error(&meta(key, v));
        assert!(e.contains(needle), "{key}: {e}");
    }
}

// covers S17h-R002
#[test]
fn missing_tensors_and_bad_shapes_are_named_errors() {
    for t in [
        "blk.3.attn_sinks.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.2.hc_ffn_scale.weight",
        "blk.1.attn_compressor_ape.weight",
        "blk.4.attn_compressor_norm.weight",
        "blk.3.indexer.proj.weight",
        "blk.1.indexer_compressor_gate.weight",
        "blk.0.ffn_gate_tid2eid.weight",
        "blk.2.exp_probs_b.bias",
        "blk.5.attn_output_a.weight",
        "output_hc_fn.weight",
        "output_hc_scale.weight",
    ] {
        let e = load_error(&Deepseek4Opts {
            omit: vec![t.to_owned()],
            ..Deepseek4Opts::default()
        });
        assert!(e.contains(t), "{t}: {e}");
    }
}

// covers S17h-R003
#[test]
fn unsupported_tensors_are_refused() {
    for t in [
        "blk.1.ffn_gate_up_exps.weight",
        "blk.2.ffn_exp_probs_b_vl.bias",
        "blk.0.rope_freqs.weight",
        "blk.3.ffn_down_exps.scale",
        "blk.6.nextn.eh_proj.weight",
    ] {
        let e = load_error(&Deepseek4Opts {
            extra: vec![(t.to_owned(), vec![4])],
            ..Deepseek4Opts::default()
        });
        assert!(e.contains(t) || e.contains("next-token"), "{t}: {e}");
    }
}

// covers S17h-R004
#[test]
fn a_hash_table_entry_outside_the_experts_is_refused() {
    let e = load_error(&Deepseek4Opts {
        bad_hash: true,
        ..Deepseek4Opts::default()
    });
    assert!(
        e.contains("ffn_gate_tid2eid") && e.contains("expert id 9"),
        "{e}"
    );
}

// covers S17h-R005
#[test]
fn chunks_and_single_tokens_are_bit_identical() {
    let bytes = common::tiny_deepseek4_opts(2, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let toks = tokens(140);
        let mut a = m.new_state_with(KvFormat::F32);
        let mut last = Vec::new();
        let mut all = Vec::new();
        for &t in &toks {
            last = m.forward(&mut a, t).unwrap();
            all.extend(bits(&last));
        }
        let mut b = m.new_state_with(KvFormat::F32);
        let l = m.forward_batch(&mut b, &toks).unwrap();
        assert_eq!(bits(&l), bits(&last));
        let mut c = m.new_state_with(KvFormat::F32);
        let rows = m.forward_batch_all(&mut c, &toks).unwrap();
        assert_eq!(bits(&rows), all);
        // two chunks equal one
        let mut d = m.new_state_with(KvFormat::F32);
        m.forward_batch(&mut d, &toks[..61]).unwrap();
        let l2 = m.forward_batch(&mut d, &toks[61..]).unwrap();
        assert_eq!(bits(&l2), bits(&last));
        assert_eq!((a.pos, b.pos, c.pos, d.pos), (140, 140, 140, 140));
    });
}

// covers S17h-R005
#[test]
fn any_prefill_block_size_gives_the_same_bits() {
    let bytes = common::tiny_deepseek4_opts(2, &Deepseek4Opts::default());
    with_bytes("blk", &bytes, |set| {
        let toks = tokens(140);
        let reference = {
            let m = Deepseek4::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            let mut all = Vec::new();
            for &t in &toks {
                all.extend(bits(&m.forward(&mut st, t).unwrap()));
            }
            all
        };
        for rows in [1usize, 7, 64, 256] {
            let mut m = Deepseek4::load(set).unwrap();
            m.set_prefill_rows(rows);
            let mut st = m.new_state_with(KvFormat::F32);
            let got = m.forward_batch_all(&mut st, &toks).unwrap();
            assert_eq!(bits(&got), reference, "block of {rows} rows");
        }
    });
}

// covers S17h-R006
#[test]
fn checkpoint_and_restore_roll_back_the_window_and_the_compressors() {
    let bytes = common::tiny_deepseek4_opts(3, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let toks = tokens(200);
        let mut st = m.new_state_with(KvFormat::F32);
        m.forward_batch(&mut st, &toks[..130]).unwrap(); // past the first 128-block, mid-way through a 4-block
        let ck = st.checkpoint();
        let bytes_at_ck = st.bytes();
        let first: Vec<Vec<u32>> = toks[130..]
            .iter()
            .map(|&t| bits(&m.forward(&mut st, t).unwrap()))
            .collect();
        assert!(st.bytes() > bytes_at_ck, "more blocks were pooled");
        st.restore(&ck);
        assert_eq!((st.pos, st.bytes()), (130, bytes_at_ck));
        let again: Vec<Vec<u32>> = toks[130..]
            .iter()
            .map(|&t| bits(&m.forward(&mut st, t).unwrap()))
            .collect();
        assert_eq!(first, again);
    });
}

// covers S17h-R007
#[test]
fn the_window_bounds_the_raw_keys_and_blocks_appear_at_each_ratio() {
    let bytes = common::tiny_deepseek4_opts(4, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let layer_bytes = |st: &SeqState, il: usize| match &st.layers[il] {
            LayerState::Dsv4(l) => l.bytes(),
            _ => panic!("deepseek4 layers hold Dsv4 state"),
        };
        let toks = tokens(260);
        let mut st = m.new_state_with(KvFormat::F32);
        // layer 0 (ratio 0): only the window, so its state stops growing at 16 rows of 64 floats
        m.forward_batch(&mut st, &toks[..16]).unwrap();
        assert_eq!(layer_bytes(&st, 0), 16 * 64 * 4);
        m.forward_batch(&mut st, &toks[16..100]).unwrap();
        assert_eq!(layer_bytes(&st, 0), 16 * 64 * 4);
        // layer 1 (ratio 4, indexer) at 100 positions: the window, the last 8 pooling rows of 256 floats (4 + 4 positions of the
        // overlap) for the attention compressor and again for the indexer, and 25 blocks of 64 floats for each
        assert_eq!(layer_bytes(&st, 1), (16 * 64 + 2 * (8 * 256 + 25 * 64)) * 4);
        // layer 2 (ratio 128): window + 100 pooling rows of 64 + 64 floats, no block yet
        assert_eq!(layer_bytes(&st, 2), (16 * 64 + 100 * 128) * 4);
        m.forward_batch(&mut st, &toks[100..127]).unwrap();
        assert_eq!(layer_bytes(&st, 2), (16 * 64 + 127 * 128) * 4);
        // position 127 completes the first block (64 floats)
        m.forward_batch(&mut st, &toks[127..128]).unwrap();
        assert_eq!(layer_bytes(&st, 2), (16 * 64 + 128 * 128 + 64) * 4);
        // past 2 * 128 positions the oldest pooling rows are dropped: 256 rows kept, 2 blocks
        m.forward_batch(&mut st, &toks[128..260]).unwrap();
        assert_eq!(layer_bytes(&st, 2), (16 * 64 + 256 * 128 + 2 * 64) * 4);
    });
}

#[test]
fn smoke_runs_past_a_compressed_block() {
    let bytes = common::tiny_deepseek4_opts(1, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let mut st = m.new_state_with(KvFormat::F32);
        let toks = tokens(300);
        let mut last = Vec::new();
        for &t in &toks {
            last = m.forward(&mut st, t).unwrap();
        }
        assert_eq!(last.len(), N_VOCAB);
        assert!(last.iter().all(|v| v.is_finite()));
    });
}

// covers S17h-R005
#[test]
fn a_bad_token_consumes_nothing() {
    let bytes = common::tiny_deepseek4_opts(1, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let mut st = m.new_state_with(KvFormat::F32);
        assert!(matches!(
            m.forward(&mut st, N_VOCAB as u32),
            Err(ModelError::BadToken(_))
        ));
        assert!(matches!(
            m.forward_batch(&mut st, &[1, 2, N_VOCAB as u32]),
            Err(ModelError::BadToken(_))
        ));
        assert!(matches!(
            m.forward_batch(&mut st, &[]),
            Err(ModelError::EmptyBatch)
        ));
        assert_eq!(st.pos, 0);
    });
}

// covers S17h-R012
#[test]
fn a_session_file_restores_the_state_bit_exactly_and_inconsistent_state_is_refused() {
    let bytes = common::tiny_deepseek4_opts(6, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let toks = tokens(160);
        let mut st = m.new_state_with(KvFormat::F32);
        let logits = m.forward_batch(&mut st, &toks[..140]).unwrap(); // past the first 128-ratio block
        let file = Slot::encode_deepseek4("id", &toks[..140], &st, &logits);
        let slot = Slot::decode(&file, "id").unwrap();
        assert_eq!((slot.ids.len(), bits(&slot.logits)), (140, bits(&logits)));
        let mut back = slot.into_deepseek4(m).unwrap();
        assert_eq!((back.pos, back.bytes()), (st.pos, st.bytes()));
        for &t in &toks[140..] {
            let a = m.forward(&mut st, t).unwrap();
            let b = m.forward(&mut back, t).unwrap();
            assert_eq!(bits(&a), bits(&b));
        }
        // a state that is not what `pos` positions leave (here: 30 claimed, 20 run) is refused with the layer and the reason
        let mut short = m.new_state_with(KvFormat::F32);
        m.forward_batch(&mut short, &toks[..20]).unwrap();
        short.pos = 30;
        let file = Slot::encode_deepseek4("id", &toks[..30], &short, &logits);
        let Err(e) = Slot::decode(&file, "id").unwrap().into_deepseek4(m) else {
            panic!("an inconsistent state must be refused")
        };
        assert!(
            matches!(&e, SlotError::Mismatch(t) if t.contains("layer 1") && t.contains("pooling rows")),
            "{e}"
        );
        // another architecture's file, another model's id, and a position that disagrees with the prompt
        let file = Slot::encode_deepseek4("id", &toks[..140], &st, &logits);
        assert!(matches!(
            Slot::decode(&file, "other"),
            Err(SlotError::WrongModel { .. })
        ));
        let gpt = Slot::encode_gptoss(
            "id",
            &[],
            &SeqState {
                pos: 0,
                layers: vec![],
            },
            &[],
        );
        assert!(matches!(
            Slot::decode(&gpt, "id").unwrap().into_deepseek4(m),
            Err(SlotError::Mismatch(_))
        ));
        let file = Slot::encode_deepseek4("id", &toks[..139], &st, &logits);
        assert!(matches!(
            Slot::decode(&file, "id").unwrap().into_deepseek4(m),
            Err(SlotError::Mismatch(_))
        ));
    });
}

// covers S25-R002
#[test]
fn taps_leave_the_logits_alone_and_are_the_stream_means() {
    let bytes = common::tiny_deepseek4_opts(5, &Deepseek4Opts::default());
    with_model(&bytes, |m| {
        let toks = tokens(9);
        let n_layer = m.hp.n_layer;
        let e = m.hp.n_embd;
        let mut plain = m.new_state();
        let want = m.forward_batch_all(&mut plain, &toks).unwrap();
        // taps of the first layer's input, a middle layer's input and the last layer's output, in a non-sorted order
        let layers = [n_layer, 0, 3];
        let mut st = m.new_state();
        let (got, taps) = m.forward_batch_taps(&mut st, &toks, &layers, true).unwrap();
        assert_eq!(
            bits(&got),
            bits(&want),
            "the logits are forward_batch_all's"
        );
        assert_eq!(taps.len(), toks.len() * layers.len() * e);
        for (i, &t) in toks.iter().enumerate() {
            let row = &taps[i * layers.len() * e..(i + 1) * layers.len() * e];
            // the input of layer 0 is the embedding repeated over the streams: its mean is the embedding row itself
            let emb = m.embed(t).unwrap();
            assert_eq!(bits(&row[e..2 * e]), bits(&emb[..e]), "tap 0 of token {i}");
            assert!(row.iter().all(|v| v.is_finite()));
            assert_ne!(
                bits(&row[..e]),
                bits(&row[e..2 * e]),
                "the last output is not the embedding"
            );
        }
        // the same taps whatever the chunking: one token at a time, and a different block size
        let mut one = m.new_state();
        let mut per_token = Vec::new();
        for &t in &toks {
            per_token.extend(
                m.forward_batch_taps(&mut one, &[t], &layers, false)
                    .unwrap()
                    .1,
            );
        }
        assert_eq!(bits(&per_token), bits(&taps), "taps are chunk-invariant");
        // an id above the layer count is refused before anything is consumed
        let mut bad = m.new_state();
        let e = m.forward_batch_taps(&mut bad, &toks, &[n_layer + 1], false);
        assert!(matches!(e, Err(ModelError::Hparam(_))), "{e:?}");
        assert_eq!(bad.pos, 0);
    });
}
