//! Engine behaviour on a tiny random qwen35moe model: determinism and chunk invariance (S09-R001, S07-R001).
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::attention::KvFormat;
use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const PROMPT: [u32; 11] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 77, 30];

fn with_model<R>(quantised: bool, f: impl FnOnce(&Qwen35Moe) -> R) -> R {
    let path = common::tiny_model_file("syn", 7, quantised);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let r = f(&m);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
    r
}

// covers S04-R001
#[test]
fn loads_and_produces_finite_deterministic_logits() {
    for quantised in [false, true] {
        with_model(quantised, |m| {
            assert_eq!(
                (m.hp.n_layer, m.hp.n_vocab, m.hp.n_expert),
                (4, common::N_VOCAB, 8)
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
            assert_eq!(
                bits(&a),
                bits(&b),
                "same input, same bits (quantised={quantised})"
            );
            // different history gives different logits
            let mut st = m.new_state();
            let c = [1u32, 2, 3]
                .iter()
                .map(|&t| m.forward(&mut st, t, None).unwrap())
                .last()
                .unwrap();
            assert_ne!(bits(&a), bits(&c));
        });
    }
}

// covers S04-R001
#[test]
fn rejects_bad_tokens_and_wrong_architecture() {
    with_model(false, |m| {
        let mut st = m.new_state();
        assert!(m.forward(&mut st, common::N_VOCAB as u32, None).is_err());
        assert_eq!(st.pos, 0, "a rejected token leaves the state untouched");
    });
    let mut bytes = common::tiny_model_bytes(3, false);
    let at = bytes.windows(9).position(|w| w == b"qwen35moe").unwrap();
    bytes[at..at + 9].copy_from_slice(b"qwen35xyz");
    let path = common::tiny_model_file("arch", 99, false);
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    assert!(matches!(
        Qwen35Moe::load(&set),
        Err(strata_engine::model::ModelError::Arch(_))
    ));
    std::fs::remove_file(path).unwrap();
}

// covers S09-R001
// covers S07-R001
#[test]
fn chunked_prefill_is_bit_identical_to_token_by_token() {
    for quantised in [false, true] {
        with_model(quantised, |m| {
            // reference: one token at a time
            let mut seq = m.new_state();
            let mut seq_logits = Vec::new();
            for &t in &PROMPT {
                seq_logits.push(m.forward(&mut seq, t, None).unwrap());
            }
            let follow = [12u32, 55];
            let mut seq_next = Vec::new();
            for &t in &follow {
                seq_next.push(m.forward(&mut seq, t, None).unwrap());
            }
            for chunks in [
                vec![11],
                vec![1; 11],
                vec![2, 3, 6],
                vec![5, 1, 5],
                vec![10, 1],
                vec![4, 4, 3],
            ] {
                let mut st = m.new_state();
                let mut at = 0;
                let mut last = Vec::new();
                for n in &chunks {
                    last = m.forward_batch(&mut st, &PROMPT[at..at + n]).unwrap();
                    at += n;
                }
                assert_eq!(
                    bits(&last),
                    bits(&seq_logits[10]),
                    "chunks {chunks:?} (quantised={quantised})"
                );
                assert_eq!(st.pos, 11);
                // the state after a chunked prefill continues exactly like the sequential one
                for (i, &t) in follow.iter().enumerate() {
                    let next = m.forward(&mut st, t, None).unwrap();
                    assert_eq!(
                        bits(&next),
                        bits(&seq_next[i]),
                        "continuation {i} after chunks {chunks:?}"
                    );
                }
            }
        });
    }
}

// covers S09-R001
#[test]
fn empty_batch_is_an_error_and_state_is_untouched() {
    with_model(false, |m| {
        let mut st = m.new_state();
        assert!(m.forward_batch(&mut st, &[]).is_err());
        assert!(
            m.forward_batch(&mut st, &[1, common::N_VOCAB as u32])
                .is_err(),
            "a bad token anywhere rejects the whole batch"
        );
        assert_eq!(st.pos, 0);
    });
}

// covers S07-R004
#[test]
fn f16_kv_cache_changes_numbers_slightly() {
    with_model(false, |m| {
        let run = |kv| {
            let mut st = m.new_state_with(kv);
            PROMPT
                .iter()
                .map(|&t| m.forward(&mut st, t, None).unwrap())
                .last()
                .unwrap()
        };
        let (a, b) = (run(KvFormat::F32), run(KvFormat::F16));
        assert_ne!(bits(&a), bits(&b));
        let num: f64 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum();
        let den: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!((num / den).sqrt() < 5e-2, "f16 KV must stay close to f32");
    });
}

// covers S17-R003
#[test]
fn bad_hyperparameters_are_errors_not_panics() {
    with_model(false, |m| {
        m.hp.validate().unwrap();
        type Mutate = fn(&mut strata_engine::model::Hparams);
        let cases: [(&str, Mutate); 6] = [
            ("full_attention_interval", |h| h.full_attention_interval = 0),
            ("head_count_kv", |h| h.n_head_kv = 0),
            ("multiple of head_count_kv", |h| h.n_head_kv = h.n_head + 1),
            ("exceeds expert_count", |h| h.n_expert_used = h.n_expert + 1),
            ("rope.dimension_count", |h| h.n_rot = h.head_dim + 2),
            ("positive and finite", |h| h.eps = f32::NAN),
        ];
        for (needle, mutate) in cases {
            let mut hp = m.hp.clone();
            mutate(&mut hp);
            let err = hp.validate().unwrap_err().to_string();
            assert!(err.contains(needle), "{needle}: {err}");
        }
    });
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    with_model(false, |m| {
        let _ = strata_engine::phases::take();
        let mut st = m.new_state();
        assert!(m.forward_batch(&mut st, &[common::N_VOCAB as u32]).is_err());
        assert_eq!(
            strata_engine::phases::take(),
            [0.0; 3],
            "a refused pass notes nothing"
        );
        m.forward_batch(&mut st, &PROMPT).unwrap();
        let [embed, layers, head] = strata_engine::phases::take();
        assert!(
            embed > 0.0 && layers > 0.0 && head > 0.0,
            "{embed} {layers} {head}"
        );
        assert_eq!(strata_engine::phases::take(), [0.0; 3], "take clears");
    });
}
