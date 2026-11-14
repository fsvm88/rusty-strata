//! DeepSeek V4.1 (`deepseek41`, spec S17i) on a tiny random model: hyperparameters, tensor binding, unsupported features, chunk
//! invariance, checkpoint and restore, the rows each layer keeps, the n-gram history and session files.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{Deepseek41Opts, N_VOCAB};
use strata_engine::attention::KvFormat;
use strata_engine::deepseek41::Deepseek41;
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
    let path = std::env::temp_dir().join(format!(
        "strata-ds41t-{tag}-{}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

fn with_model<R>(bytes: &[u8], f: impl FnOnce(&Deepseek41) -> R) -> R {
    with_bytes("m", bytes, |set| f(&Deepseek41::load(set).unwrap()))
}

fn load_error(opts: &Deepseek41Opts) -> String {
    let bytes = common::tiny_deepseek41_opts(5, opts);
    with_bytes("err", &bytes, |set| match Deepseek41::load(set) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    })
}

fn meta(k: &str, v: Value) -> Deepseek41Opts {
    Deepseek41Opts {
        meta: vec![(k.to_owned(), v)],
        ..Deepseek41Opts::default()
    }
}

fn model_bytes() -> Vec<u8> {
    common::tiny_deepseek41_opts(7, &Deepseek41Opts::default())
}

// covers S17i-R001
#[test]
fn hyperparameters_load() {
    with_model(&model_bytes(), |m| {
        let hp = &m.hp;
        assert_eq!(
            (hp.n_layer, hp.n_embd, hp.n_head, hp.head_dim),
            (6, 64, 4, 64)
        );
        assert_eq!(hp.ratios, [0, 2, 2, 1, 1, 0]);
        // the latest kv / index source at or before each compressed layer
        assert_eq!(hp.kv_src, [-1, 1, 1, 3, 3, -1]);
        assert_eq!(hp.topk_src, [-1, 1, 1, 3, 4, -1]);
        let c = hp.cand.expect("candidate selection");
        assert_eq!((c.src, c.top_k_blocks, c.block_size), (3, 3, 2));
        let g = hp.engram.as_ref().expect("engram");
        assert_eq!((g.layers.clone(), g.n_gram, g.cols()), (vec![1, 3], 3, 4));
        assert_eq!(g.pad, 2);
    });
}

// covers S17i-R001
#[test]
fn a_file_without_the_optional_parts_loads() {
    for o in [
        Deepseek41Opts {
            no_engram: true,
            ..Deepseek41Opts::default()
        },
        Deepseek41Opts {
            no_cand: true,
            ..Deepseek41Opts::default()
        },
    ] {
        let bytes = common::tiny_deepseek41_opts(9, &o);
        with_model(&bytes, |m| {
            let mut st = m.new_state();
            let logits = m.forward_batch(&mut st, &tokens(20)).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            assert_eq!(m.hp.engram.is_some(), !o.no_engram);
            assert_eq!(m.hp.cand.is_some(), !o.no_cand);
        });
    }
}

// covers S17i-R001
#[test]
fn missing_keys_and_invalid_values_are_named_errors() {
    for key in [
        "attention.kv_source_layers",
        "attention.indexer.source_layers",
        "attention.indexer.top_k",
        "attention.compress_ratios",
        "ple.heads_per_ngram",
        "engram.token_map",
    ] {
        let e = load_error(&Deepseek41Opts {
            drop_meta: vec![format!("deepseek41.{key}")],
            ..Deepseek41Opts::default()
        });
        assert!(e.contains(key), "{key}: {e}");
    }
    let bad: [(&str, Value, &str); 9] = [
        ("expert_gating_func", Value::U32(2), "sqrt-softplus"),
        ("hyper_connection.count", Value::U32(2), "4 streams"),
        ("hash_layer_count", Value::U32(1), "hash"),
        ("attention.value_length", Value::U32(48), "value_length"),
        (
            "attention.compress_ratios",
            Value::Array(
                [0u32, 2, 2, 1, 4, 0]
                    .iter()
                    .map(|&v| Value::U32(v))
                    .collect(),
            ),
            "ratio",
        ),
        (
            "attention.kv_source_layers",
            Value::Array(vec![Value::U32(1), Value::U32(9)]),
            "out of range",
        ),
        (
            "attention.kv_source_layers",
            Value::Array(vec![Value::U32(0), Value::U32(3)]),
            "ratio 0",
        ),
        (
            "attention.indexer.candidate_source_layer",
            Value::I32(2),
            "index source",
        ),
        ("ple.ngram_size", Value::U32(9), "inconsistent"),
    ];
    for (k, v, needle) in bad {
        let e = load_error(&meta(k, v));
        assert!(e.contains(needle), "{k}: {e}");
    }
}

// covers S17i-R001
#[test]
fn absurd_candidate_groups_are_errors_not_panics() {
    // (candidate_top_k_blocks - 1) * candidate_block_size used to overflow with a hostile pair: a debug build panicked
    // in `validate`, a release build wrapped the comparison. Both are typed errors now.
    for (key, v) in [
        (
            "attention.indexer.candidate_top_k_blocks",
            Value::U64(u64::MAX),
        ),
        (
            "attention.indexer.candidate_block_size",
            Value::U64(u64::MAX),
        ),
    ] {
        let e = load_error(&meta(key, v));
        assert!(e.contains("overflows"), "{key}: {e}");
    }
}

// covers S17i-R002
#[test]
fn missing_tensors_and_bad_shapes_are_named_errors() {
    for name in [
        "blk.1.attn_compressor_kv.weight",
        "blk.1.attn_compressor_gate.weight",
        "blk.3.indexer.attn_k.weight",
        "blk.4.indexer.proj.weight",
        "blk.1.engram_kv.weight",
        "per_layer_token_embd.weight",
        "blk.2.exp_probs_b.bias",
    ] {
        let e = load_error(&Deepseek41Opts {
            omit: vec![name.to_owned()],
            ..Deepseek41Opts::default()
        });
        assert!(e.contains(name), "{name}: {e}");
    }
    // a wrong shape names the tensor
    let e = load_error(&Deepseek41Opts {
        omit: vec!["blk.3.attn_kv.weight".into()],
        extra: vec![("blk.3.attn_kv.weight".into(), vec![64, 63])],
        ..Deepseek41Opts::default()
    });
    assert!(e.contains("blk.3.attn_kv.weight"), "{e}");
}

// covers S17i-R003
#[test]
fn unsupported_tensors_are_refused() {
    for name in [
        "blk.2.ffn_gate_up_exps.weight",
        "blk.1.ffn_gate_tid2eid.weight",
        "blk.0.rope_freqs.weight",
        "blk.3.attn_compressor_ape.weight",
        "blk.6.nextn.eh_proj.weight",
    ] {
        let e = load_error(&Deepseek41Opts {
            extra: vec![(name.to_owned(), vec![4])],
            ..Deepseek41Opts::default()
        });
        assert!(
            e.contains("unsupported") || e.contains("not part"),
            "{name}: {e}"
        );
    }
}

// covers S17i-R005
#[test]
fn chunks_and_single_tokens_are_bit_identical() {
    let toks = tokens(60);
    with_model(&model_bytes(), |m| {
        let mut one = m.new_state_with(KvFormat::F32);
        let mut want = Vec::new();
        for &t in &toks {
            want.push(m.forward(&mut one, t).unwrap());
        }
        let mut st = m.new_state();
        let all = m.forward_batch_all(&mut st, &toks).unwrap();
        for (i, w) in want.iter().enumerate() {
            assert_eq!(
                bits(&all[i * N_VOCAB..(i + 1) * N_VOCAB]),
                bits(w),
                "row {i}"
            );
        }
        // the same chunk split in two, and the last row alone
        let mut st = m.new_state();
        m.forward_batch(&mut st, &toks[..23]).unwrap();
        let last = m.forward_batch(&mut st, &toks[23..]).unwrap();
        assert_eq!(bits(&last), bits(want.last().unwrap()));
        assert_eq!(st.pos as usize, toks.len());
    });
}

// covers S17i-R005
#[test]
fn a_bad_token_consumes_nothing() {
    with_model(&model_bytes(), |m| {
        let mut st = m.new_state();
        assert!(matches!(
            m.forward_batch(&mut st, &[1, N_VOCAB as u32, 2]),
            Err(ModelError::BadToken(t)) if t as usize == N_VOCAB
        ));
        assert!(matches!(
            m.forward_batch(&mut st, &[]),
            Err(ModelError::EmptyBatch)
        ));
        assert_eq!(st.pos, 0);
    });
}

// covers S17i-R006
#[test]
fn checkpoint_and_restore_roll_back_every_part_of_the_state() {
    let toks = tokens(90);
    with_model(&model_bytes(), |m| {
        let mut st = m.new_state();
        m.forward_batch(&mut st, &toks[..40]).unwrap();
        let ck = st.checkpoint();
        let first = m.forward_batch(&mut st, &toks[40..]).unwrap();
        st.restore(&ck);
        assert_eq!(st.pos, 40);
        // the n-gram history comes back with the rest: the continuation is bit-identical
        let again = m.forward_batch(&mut st, &toks[40..]).unwrap();
        assert_eq!(bits(&first), bits(&again));
        // and a fresh run of all 90 agrees
        let mut fresh = m.new_state();
        let all = m.forward_batch(&mut fresh, &toks).unwrap();
        assert_eq!(bits(&all), bits(&first));
    });
}

// covers S17i-R007
#[test]
fn layers_keep_the_window_the_blocks_and_the_history_they_should() {
    with_model(&model_bytes(), |m| {
        let mut st = m.new_state();
        m.forward_batch(&mut st, &tokens(45)).unwrap();
        let widths = (m.layer_shape(1).raw, m.layer_shape(1).row);
        assert_eq!(widths, (64, 64 + 32));
        for (il, l) in st.layers.iter().enumerate() {
            let LayerState::Dsv41(l) = l else {
                panic!("a deepseek41 layer")
            };
            let f = l.to_flat();
            let sh = m.layer_shape(il);
            // the window is capped at 16 rows
            assert_eq!(f.raw.len(), 16 * sh.raw, "layer {il} window");
            // only kv sources own blocks: 45 positions make 22 blocks at ratio 2 (layer 1) and 45 at ratio 1 (layer 3)
            let blocks = match il {
                1 => 22,
                3 => 45,
                _ => 0,
            };
            assert_eq!(f.rows.len(), blocks * sh.row, "layer {il} blocks");
            // layer 1 pools 45 mod 2 = 1 open position
            let open = if il == 1 { 1 } else { 0 };
            assert_eq!(f.pend_kv.len(), open * sh.raw, "layer {il} open block");
            // only layer 0 keeps the previous tokens: 3-grams need 2
            assert_eq!(f.hist.len(), if il == 0 { 2 } else { 0 });
        }
    });
}

// covers S17i-R012
#[test]
fn a_session_file_restores_the_state_bit_exactly_and_inconsistent_state_is_refused() {
    let toks = tokens(80);
    with_model(&model_bytes(), |m| {
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &toks[..51]).unwrap();
        let bytes = Slot::encode_deepseek41("model-x", &toks[..51], &st, &logits);
        let slot = Slot::decode(&bytes, "model-x").unwrap();
        assert_eq!(slot.ids, &toks[..51]);
        let mut back = slot.into_deepseek41(m).unwrap();
        assert_eq!(back.pos, 51);
        let a = m.forward_batch(&mut st, &toks[51..]).unwrap();
        let b = m.forward_batch(&mut back, &toks[51..]).unwrap();
        assert_eq!(bits(&a), bits(&b));
        // another model's file, damage and a state that does not add up are refused
        assert!(matches!(
            Slot::decode(&bytes, "model-y"),
            Err(SlotError::WrongModel { .. })
        ));
        let mut bad_state: SeqState = st.clone();
        if let LayerState::Dsv41(l) = &mut bad_state.layers[3] {
            let f = l.to_flat();
            let mut f2 = f.clone();
            f2.rows.truncate(f.rows.len() - 1);
            assert!(
                strata_engine::deepseek41::Dsv41Layer::from_flat(
                    &f2,
                    m.layer_shape(3),
                    m.hp.n_swa,
                    st.pos,
                    m.hp.n_vocab
                )
                .is_err()
            );
        } else {
            panic!("a deepseek41 layer");
        }
    });
}

// covers S17i-R008
#[test]
fn a_rope_scaling_override_changes_the_compressing_layers_only_after_the_window() {
    let toks = tokens(40);
    let yarn = common::tiny_deepseek41_opts(
        7,
        &Deepseek41Opts {
            meta: vec![
                ("rope.scaling.type".into(), Value::Str("yarn".into())),
                ("rope.scaling.factor".into(), Value::F32(4.0)),
                (
                    "rope.scaling.original_context_length".into(),
                    Value::U32(64),
                ),
            ],
            ..Deepseek41Opts::default()
        },
    );
    let run = |bytes: &[u8]| {
        with_model(bytes, |m| {
            let mut st = m.new_state();
            m.forward_batch_all(&mut st, &toks).unwrap()
        })
    };
    let (a, b) = (run(&model_bytes()), run(&yarn));
    // position 0 attends to itself only (rotation 0): identical; later positions differ
    assert_eq!(bits(&a[..N_VOCAB]), bits(&b[..N_VOCAB]));
    assert_ne!(bits(&a[39 * N_VOCAB..]), bits(&b[39 * N_VOCAB..]));
}

// covers S17i-R005
#[test]
fn a_chunk_longer_than_the_internal_block_is_bit_identical_to_token_by_token() {
    // 230 tokens cross the internal block of 64 rows three times; the window (16), the indexer selection (3 rows), the candidate
    // groups and the n-gram history all work across the block boundaries
    let toks = tokens(230);
    let bytes = model_bytes();
    // the block size is a plain setting: any value gives the same bits
    for rows in [1usize, 7, 64, 256] {
        with_bytes("blk", &bytes, |set| {
            let mut m = Deepseek41::load(set).unwrap();
            m.set_prefill_rows(rows);
            chunk_matches_tokens(&m, &toks, rows);
        });
    }
}

fn chunk_matches_tokens(m: &Deepseek41, toks: &[u32], rows: usize) {
    {
        let mut one = m.new_state();
        let mut want = Vec::new();
        for &t in toks {
            want.push(m.forward(&mut one, t).unwrap());
        }
        for split in [vec![230usize], vec![100, 130], vec![1, 63, 64, 65, 37]] {
            let mut st = m.new_state();
            let mut at = 0;
            for n in split {
                let rows = m.forward_batch_all(&mut st, &toks[at..at + n]).unwrap();
                for k in 0..n {
                    assert_eq!(
                        bits(&rows[k * N_VOCAB..(k + 1) * N_VOCAB]),
                        bits(&want[at + k]),
                        "row {}",
                        at + k
                    );
                }
                at += n;
            }
            let a = m.forward(&mut one.clone(), 5).unwrap();
            let b = m.forward(&mut st, 5).unwrap();
            assert_eq!(bits(&a), bits(&b), "the continuation (block {rows})");
        }
    }
}
