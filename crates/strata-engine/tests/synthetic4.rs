//! Behaviour of the qwen4exp engine on a tiny random model: loading, determinism, state independence.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::attention::KvFormat;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 2];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn with_model<R>(f: impl FnOnce(&Qwen4Exp) -> R) -> R {
    let path = common::tiny_qwen4_file("syn4", 11);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let r = f(&m);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
    r
}

/// A hostile `ple.*` value must be a typed load error, not an underflow in `new_state` or an overflow in `validate`.
#[test]
fn hostile_ple_hyperparameters_are_errors_not_panics() {
    use strata_gguf::Value;
    for (i, (key, value, needle)) in [
        ("ple.conv_kernel", Value::U32(0), "conv_kernel"),
        ("ple.heads_per_ngram", Value::U64(u64::MAX), "overflows"),
        ("ple.conv_kernel", Value::U64(1 << 40), "too large"),
    ]
    .into_iter()
    .enumerate()
    {
        let bytes = common::tiny_qwen4_ple_with(31, &[(key, value)]);
        let path = std::env::temp_dir().join(format!(
            "strata-ple-hostile-{}-{i}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let set = GgufSet::open(&path).unwrap();
        let got = Qwen4Exp::load(&set).err().map(|e| e.to_string());
        drop(set);
        std::fs::remove_file(&path).unwrap();
        let e = got.unwrap_or_else(|| panic!("{key} must be refused"));
        assert!(e.to_lowercase().contains(needle), "{key}: {e}");
    }
}

#[test]
fn loads_and_runs_deterministically() {
    with_model(|m| {
        assert_eq!(
            (m.hp.n_layer, m.hp.hc, m.hp.n_vocab),
            (4, 2, common::N_VOCAB)
        );
        let run = || {
            let mut st = m.new_state();
            PROMPT
                .iter()
                .map(|&t| m.forward(&mut st, t, None).unwrap())
                .last()
                .unwrap()
        };
        let (a, b) = (run(), run());
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!(bits(&a), bits(&b));
        // history matters
        let mut st = m.new_state();
        let c = [1u32, 2]
            .iter()
            .map(|&t| m.forward(&mut st, t, None).unwrap())
            .last()
            .unwrap();
        assert_ne!(bits(&a), bits(&c));
        // a rejected token leaves the state alone
        let mut st = m.new_state();
        assert!(m.forward(&mut st, common::N_VOCAB as u32, None).is_err());
        let before = st.pos;
        assert_eq!(before, 0);
    });
}

// covers S07-R004
#[test]
fn compact_kv_formats_keep_qwen4exp_close_and_small() {
    with_model(|m| {
        let run = |kv| {
            let mut st = m.new_state_with(kv);
            let l = PROMPT
                .iter()
                .map(|&t| m.forward(&mut st, t, None).unwrap())
                .last()
                .unwrap();
            (l, st.bytes())
        };
        let (l32, b32) = run(KvFormat::F32);
        let (l8, b8) = run(KvFormat::Int8);
        assert!(b8 < b32, "{b8} < {b32}");
        let num: f64 = l32
            .iter()
            .zip(&l8)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum();
        let den: f64 = l32.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!((num / den).sqrt() < 5e-2);
    });
}

fn load_with(extra: &[(&str, strata_gguf::Value)]) -> Result<Vec<bool>, String> {
    let path = std::env::temp_dir().join(format!(
        "strata-tiny4-ext-{}-{}.gguf",
        std::process::id(),
        extra.len()
    ));
    std::fs::write(&path, common::tiny_qwen4_with(11, extra)).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = Qwen4Exp::load(&set)
        .map(|m| m.hp.recurrent.clone())
        .map_err(|e| e.to_string());
    std::fs::remove_file(path).unwrap();
    r
}

// covers S04-R002
#[test]
fn layer_kinds_follow_the_array_or_the_interval() {
    use strata_gguf::Value;
    // default interval 4: every fourth layer attends
    assert_eq!(load_with(&[]).unwrap(), [true, true, true, false]);
    // an explicit array wins over the interval (layer 3 stays attention so the tensors still fit)
    let arr = |v: [bool; 4]| Value::Array(v.iter().map(|b| Value::Bool(*b)).collect());
    assert_eq!(
        load_with(&[("attention.recurrent_layers", arr([true, true, true, false]))]).unwrap(),
        [true, true, true, false]
    );
    assert_eq!(
        load_with(&[
            ("full_attention_interval", Value::U32(2)),
            ("attention.recurrent_layers", arr([true, true, true, false]))
        ])
        .unwrap(),
        [true, true, true, false],
        "the array beats the interval"
    );
    // a zero interval is an error, not a division by zero
    let err = load_with(&[("full_attention_interval", Value::U32(0))]).unwrap_err();
    assert!(err.contains("full_attention_interval"), "{err}");
}

// covers S09-R001
#[test]
fn chunked_prefill_is_bit_identical_to_token_by_token() {
    with_model(|m| {
        let mut seq = m.new_state();
        let want = PROMPT
            .iter()
            .map(|&t| m.forward(&mut seq, t, None).unwrap())
            .last()
            .unwrap();
        for split in [vec![9], vec![4, 5], vec![1, 3, 2, 3], vec![1; 9]] {
            let mut st = m.new_state();
            let mut at = 0;
            let mut got = Vec::new();
            for n in &split {
                got = m.forward_batch(&mut st, &PROMPT[at..at + n]).unwrap();
                at += n;
            }
            assert_eq!(bits(&got), bits(&want), "chunks {split:?}");
            assert_eq!(st.pos, seq.pos);
            // the state left behind continues exactly like the sequential one
            let (mut a, mut b) = (st.clone(), seq.clone());
            assert_eq!(
                bits(&m.forward(&mut a, 7, None).unwrap()),
                bits(&m.forward(&mut b, 7, None).unwrap()),
                "continuation after {split:?}"
            );
        }
    });
}

// covers S09-R001
#[test]
fn bad_batches_are_rejected_without_touching_the_state() {
    let path = common::tiny_qwen4_file("bad4", 11);
    let set = GgufSet::open(&path).unwrap();
    let mut m = Qwen4Exp::load(&set).unwrap();
    // an all-dense file has no context cap (`usize::MAX`); pin one so the over-budget refusal is constructible
    m.hp.dense_limit = 8;
    let mut st = m.new_state();
    m.forward_batch(&mut st, &[1, 2, 3]).unwrap();
    let before = st.clone();
    assert!(matches!(
        m.forward_batch(&mut st, &[]),
        Err(strata_engine::model::ModelError::EmptyBatch)
    ));
    assert!(matches!(
        m.forward_batch(&mut st, &[4, common::N_VOCAB as u32]),
        Err(strata_engine::model::ModelError::BadToken(_))
    ));
    let too_many = vec![1u32; 8];
    assert!(matches!(
        m.forward_batch(&mut st, &too_many),
        Err(strata_engine::model::ModelError::Unsupported(_))
    ));
    assert_eq!(st.pos, before.pos);
    assert_eq!(st.bytes(), before.bytes());
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S09-R001
#[test]
fn chunked_prefill_with_a_ple_block_is_bit_identical_too() {
    let path = std::env::temp_dir().join(format!("strata-tiny4-ple-{}.gguf", std::process::id()));
    std::fs::write(&path, common::tiny_qwen4_ple_bytes(13)).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    assert!(m.hp.ple.is_some());
    let mut seq = m.new_state();
    let want = PROMPT
        .iter()
        .map(|&t| m.forward(&mut seq, t, None).unwrap())
        .last()
        .unwrap();
    assert!(want.iter().all(|x| x.is_finite()));
    for split in [vec![9], vec![4, 5], vec![2, 1, 4, 2], vec![1; 9]] {
        let mut st = m.new_state();
        let mut at = 0;
        let mut got = Vec::new();
        for n in &split {
            got = m.forward_batch(&mut st, &PROMPT[at..at + n]).unwrap();
            at += n;
        }
        assert_eq!(bits(&got), bits(&want), "chunks {split:?}");
        assert_eq!(st.prev, seq.prev, "n-gram context carried across chunks");
        let (mut a, mut b) = (st.clone(), seq.clone());
        assert_eq!(
            bits(&m.forward(&mut a, 7, None).unwrap()),
            bits(&m.forward(&mut b, 7, None).unwrap()),
            "continuation after {split:?}"
        );
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S04-R001
#[test]
fn a_ple_slot_with_an_alien_or_extra_ngram_history_is_refused() {
    use strata_engine::slotfile::{Slot, SlotError};
    let path = std::env::temp_dir().join(format!("strata-ple-slot-{}.gguf", std::process::id()));
    std::fs::write(&path, common::tiny_qwen4_ple_bytes(13)).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let id = set.model_id().to_string();
    let mut st = m.new_state();
    let logits = m.forward_batch(&mut st, &PROMPT).unwrap();
    let refuse = |st: &_| {
        let bytes = Slot::encode_qwen4(&id, &PROMPT, st, &logits);
        match Slot::decode(&bytes, &id).unwrap().into_qwen4(&m) {
            Err(e) => e,
            Ok(_) => panic!("a state outside the n-gram invariant must be refused"),
        }
    };
    // the live state round-trips
    let bytes = Slot::encode_qwen4(&id, &PROMPT, &st, &logits);
    assert!(Slot::decode(&bytes, &id).unwrap().into_qwen4(&m).is_ok());
    // more history than `ngram - 1` (a crafted file must not make `advance` do O(n) work per token)
    let mut too_long = st.clone();
    too_long.prev.push(1);
    assert!(matches!(refuse(&too_long), SlotError::Mismatch(_)));
    // a negative or out-of-vocabulary entry
    let mut alien = st.clone();
    *alien.prev.last_mut().unwrap() = -3;
    assert!(matches!(refuse(&alien), SlotError::Mismatch(_)));
    let mut alien = st.clone();
    *alien.prev.last_mut().unwrap() = m.hp.n_vocab as i64;
    assert!(matches!(refuse(&alien), SlotError::Mismatch(_)));
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S09-R003
#[test]
fn only_the_last_position_gets_logits_unless_asked() {
    with_model(|m| {
        let nv = m.hp.n_vocab;
        let mut a = m.new_state();
        assert_eq!(
            m.forward_batch(&mut a, &PROMPT).unwrap().len(),
            nv,
            "one row for a prompt chunk"
        );
        let mut b = m.new_state();
        assert_eq!(
            m.forward_batch_all(&mut b, &PROMPT).unwrap().len(),
            PROMPT.len() * nv
        );
    });
}

// covers the Q1 PLE streamer (ai-docs/research/qwen4exp-ssd-queue.md)
#[test]
fn the_ple_row_streamer_keeps_the_embeddings_identical() {
    use strata_engine::model4::PleStream;

    let path = std::env::temp_dir().join(format!("strata-ple-stream-{}.gguf", std::process::id()));
    std::fs::write(&path, common::tiny_qwen4_ple_bytes(13)).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let plain = Qwen4Exp::load_with(&set, PleStream::off()).unwrap();
    let streamed = Qwen4Exp::load_with(
        &set,
        PleStream {
            enabled: true,
            cache_mib: 1,
        },
    )
    .unwrap();
    // the server's default: streamed, no row cache (every row a read, the token's rows read in parallel)
    let uncached = Qwen4Exp::load_with(
        &set,
        PleStream {
            enabled: true,
            cache_mib: 0,
        },
    )
    .unwrap();
    assert!(plain.hp.ple.is_some());
    assert!(plain.ple_cache_stats().is_none());
    let mut plain_state = plain.new_state();
    let mut streamed_state = streamed.new_state();
    let mut uncached_state = uncached.new_state();
    let mut rows = 0u64;
    for &t in &PROMPT {
        let a = plain.ple_embedding_for(&plain_state, t).unwrap();
        let b = streamed.ple_embedding_for(&streamed_state, t).unwrap();
        let c = uncached.ple_embedding_for(&uncached_state, t).unwrap();
        assert_eq!(bits(&a), bits(&b), "token {t}");
        assert_eq!(bits(&a), bits(&c), "token {t}, no row cache");
        rows += 4; // `heads_per_ngram = 2` for both n = 2 and n = 3
        plain.advance(&mut plain_state, t);
        streamed.advance(&mut streamed_state, t);
        uncached.advance(&mut uncached_state, t);
    }
    let (hits, misses) = streamed.ple_cache_stats().unwrap();
    assert_eq!(hits + misses, rows);
    assert!(misses > 0, "the first row of every token is a miss");
    assert_eq!(
        uncached.ple_cache_stats(),
        Some((0, rows)),
        "every row read"
    );
    drop(plain);
    drop(streamed);
    drop(uncached);
    drop(set);
    std::fs::remove_file(path).unwrap();
}
