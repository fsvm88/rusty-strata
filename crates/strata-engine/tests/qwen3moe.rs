//! `qwen3moe` (spec S17b) on a tiny random model: hyperparameters, tensor binding, unsupported features, chunk
//! invariance, checkpoint and restore, KV formats, quantised weights.
#![allow(missing_docs)]
mod common;

use common::{N_VOCAB, Qwen3Opts};
use strata_engine::attention::KvFormat;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::qwen3moe::{Qwen3Moe, Qwen3MoeHparams};
use strata_gguf::{GgufSet, Value};

const PROMPT: [u32; 11] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 30, 7];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Writes `bytes` to a temp file, opens it and runs `f` on it; the file is removed afterwards.
fn with_bytes<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("strata-q3-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

/// The error text of loading `opts`, panicking if the load succeeds.
fn load_error(opts: &Qwen3Opts) -> String {
    let bytes = common::tiny_qwen3moe_opts(5, opts);
    with_bytes("err", &bytes, |set| match Qwen3Moe::load(set) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    })
}

fn meta(k: &str, v: Value) -> Qwen3Opts {
    Qwen3Opts {
        meta: vec![(k.to_owned(), v)],
        ..Qwen3Opts::default()
    }
}

/// Runs `f` on the model loaded from `bytes`.
fn with_model<R>(bytes: &[u8], f: impl FnOnce(&Qwen3Moe) -> R) -> R {
    with_bytes("m", bytes, |set| {
        let m = Qwen3Moe::load(set).unwrap();
        f(&m)
    })
}

/// Logits after each token, fed one at a time.
fn token_by_token(m: &Qwen3Moe, st: &mut SeqState, toks: &[u32]) -> Vec<Vec<f32>> {
    toks.iter().map(|&t| m.forward(st, t).unwrap()).collect()
}

// covers S17b-R001
#[test]
fn hyperparameters_load_with_the_documented_defaults() {
    let bytes = common::tiny_qwen3moe_bytes(3);
    with_model(&bytes, |m| {
        assert_eq!(
            m.hp,
            Qwen3MoeHparams {
                n_layer: 3,
                n_embd: 64,
                n_head: 4,
                n_head_kv: 2,
                head_dim: 16,
                n_expert: 8,
                n_expert_used: 2,
                n_ff_exp: 32,
                rope_base: 10_000.0,
                eps: 1e-6,
                n_vocab: N_VOCAB,
            }
        );
    });
}

// covers S17b-R001
#[test]
fn missing_keys_and_invalid_values_are_named_errors() {
    let key = |k: &str| Qwen3Opts {
        drop_meta: vec![k.to_owned()],
        ..Qwen3Opts::default()
    };
    let e = load_error(&key("qwen3moe.block_count"));
    assert!(e.contains("qwen3moe.block_count"), "{e}");
    let e = load_error(&key("qwen3moe.attention.layer_norm_rms_epsilon"));
    assert!(e.contains("layer_norm_rms_epsilon"), "{e}");

    let cases: Vec<(Qwen3Opts, &str)> = vec![
        (
            meta("expert_used_count", Value::U32(9)),
            "expert_used_count",
        ),
        (meta("expert_count", Value::U32(0)), "expert_count is zero"),
        (meta("attention.head_count_kv", Value::U32(3)), "multiple"),
        (
            meta("attention.value_length", Value::U32(8)),
            "value_length",
        ),
        (
            meta("rope.dimension_count", Value::U32(8)),
            "rope.dimension_count",
        ),
        (meta("rope.freq_base", Value::F32(0.0)), "rope base"),
        (
            Qwen3Opts {
                meta: vec![
                    ("attention.key_length".into(), Value::U32(15)),
                    ("attention.value_length".into(), Value::U32(15)),
                    ("rope.dimension_count".into(), Value::U32(15)),
                ],
                ..Qwen3Opts::default()
            },
            "must be even",
        ),
    ];
    for (opts, want) in cases {
        let e = load_error(&opts);
        assert!(e.contains(want), "want {want:?} in {e}");
    }
    // the wrong architecture is refused by name
    // the found name is qwen35moe, so the supported list is what this checks: it must name every family
    let other = common::tiny_model_bytes(3, false);
    with_bytes("arch", &other, |set| {
        let e = Qwen3Moe::load(set).err().unwrap().to_string();
        let names: Vec<&str> = strata_engine::arch::Arch::ALL
            .iter()
            .map(|a| a.name())
            .collect();
        assert!(
            e.contains("\"qwen35moe\"") && e.contains(&names.join(", ")),
            "{e}"
        );
    });
}

// covers S17b-R003
#[test]
fn unsupported_features_are_refused_not_ignored() {
    let cases: Vec<(Qwen3Opts, &str)> = vec![
        (
            meta(
                "expert_feed_forward_length",
                Value::Array(vec![Value::U32(32)]),
            ),
            "per-layer",
        ),
        (
            meta("rope.scaling.type", Value::Str("yarn2".into())),
            "rope.scaling.type",
        ),
        (
            Qwen3Opts {
                extra: vec![("blk.0.attn_qkv.weight".into(), vec![64, 96])],
                ..Qwen3Opts::default()
            },
            "fused QKV",
        ),
        (
            Qwen3Opts {
                extra: vec![("blk.1.attn_q.bias".into(), vec![64])],
                ..Qwen3Opts::default()
            },
            "attention biases",
        ),
        (
            Qwen3Opts {
                extra: vec![("blk.2.ffn_gate_shexp.weight".into(), vec![64, 32])],
                ..Qwen3Opts::default()
            },
            "shared expert",
        ),
    ];
    for (opts, want) in cases {
        let e = load_error(&opts);
        assert!(e.contains(want), "want {want:?} in {e}");
    }
}

// covers S17b-R002
#[test]
fn tensor_missing_and_shape_errors_name_the_tensor() {
    let e = load_error(&Qwen3Opts {
        omit: vec!["blk.1.attn_q.weight".into()],
        ..Qwen3Opts::default()
    });
    assert!(e.contains("blk.1.attn_q.weight"), "{e}");

    let e = load_error(&Qwen3Opts {
        omit: vec!["output_norm.weight".into()],
        ..Qwen3Opts::default()
    });
    assert!(e.contains("output_norm.weight"), "{e}");

    let e = load_error(&Qwen3Opts {
        dims: vec![("blk.0.attn_output.weight".into(), vec![32, 64])],
        ..Qwen3Opts::default()
    });
    assert!(
        e.contains("blk.0.attn_output.weight") && e.contains("[32, 64]"),
        "{e}"
    );
    // the error is the typed shape variant
    let bytes = common::tiny_qwen3moe_opts(
        5,
        &Qwen3Opts {
            dims: vec![("blk.2.ffn_norm.weight".into(), vec![32])],
            ..Qwen3Opts::default()
        },
    );
    with_bytes("shape", &bytes, |set| {
        assert!(matches!(
            Qwen3Moe::load(set).err(),
            Some(ModelError::Shape { .. })
        ));
    });
}

// covers S17b-R002
#[test]
fn tied_embeddings_load_and_run_without_an_output_tensor() {
    let bytes = common::tiny_qwen3moe_opts(
        9,
        &Qwen3Opts {
            omit: vec!["output.weight".into()],
            ..Qwen3Opts::default()
        },
    );
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        let logits = m.forward(&mut st, PROMPT[0]).unwrap();
        assert_eq!(logits.len(), N_VOCAB);
        assert!(logits.iter().all(|x| x.is_finite()));
    });
}

// covers S17b-R005
#[test]
fn any_partition_into_chunks_is_bit_identical_to_token_by_token() {
    let bytes = common::tiny_qwen3moe_bytes(21);
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        let rows = token_by_token(m, &mut st, &PROMPT);
        for parts in [
            vec![1usize; PROMPT.len()],
            vec![2, 5, 4],
            vec![11],
            vec![3, 8],
            vec![4, 4, 3],
        ] {
            assert_eq!(parts.iter().sum::<usize>(), PROMPT.len());
            // whole-sequence rows in one chunk
            let mut st = m.new_state();
            let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
            let want: Vec<u32> = rows.iter().flat_map(|r| bits(r)).collect();
            assert_eq!(bits(&all), want, "forward_batch_all over the whole prompt");

            // chunks: the last row of each chunk is the logits after that chunk's last token
            let mut st = m.new_state();
            let mut at = 0;
            let mut got = Vec::new();
            for n in &parts {
                let chunk = &PROMPT[at..at + n];
                // the rows are taken from a copy made before this chunk advances the state
                let all = m.forward_batch_all(&mut st.clone(), chunk).unwrap();
                let last = m.forward_batch(&mut st, chunk).unwrap();
                got.push(bits(&last));
                assert_eq!(
                    bits(&all[(n - 1) * N_VOCAB..]),
                    bits(&rows[at + n - 1]),
                    "forward_batch_all last row, chunks {parts:?}"
                );
                at += n;
            }
            assert_eq!(st.pos as usize, PROMPT.len());
            assert_eq!(got.last().unwrap(), &bits(&rows[PROMPT.len() - 1]));
            assert_eq!(
                got,
                parts
                    .iter()
                    .scan(0usize, |acc, n| {
                        *acc += n;
                        Some(bits(&rows[*acc - 1]))
                    })
                    .collect::<Vec<_>>(),
                "every chunk's last logits, chunks {parts:?}"
            );
        }
    });
}

// covers S17b-R006
#[test]
fn checkpoint_restore_replays_bit_identically_and_a_rejected_token_changes_nothing() {
    let bytes = common::tiny_qwen3moe_bytes(33);
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        token_by_token(m, &mut st, &PROMPT[..5]);
        let ck = st.checkpoint();
        let first = token_by_token(m, &mut st, &PROMPT[5..]);
        st.restore(&ck);
        assert_eq!(st.pos, 5);
        let again = token_by_token(m, &mut st, &PROMPT[5..]);
        assert_eq!(
            first.iter().map(|r| bits(r)).collect::<Vec<_>>(),
            again.iter().map(|r| bits(r)).collect::<Vec<_>>()
        );
        // a bad token is refused before anything is consumed
        let before = st.pos;
        assert!(matches!(
            m.forward(&mut st, N_VOCAB as u32),
            Err(ModelError::BadToken(_))
        ));
        assert!(matches!(
            m.forward_batch(&mut st, &[1, N_VOCAB as u32]),
            Err(ModelError::BadToken(_))
        ));
        assert!(matches!(
            m.forward_batch(&mut st, &[]),
            Err(ModelError::EmptyBatch)
        ));
        assert_eq!(st.pos, before);
    });
}

// covers S17b-R007
#[test]
fn every_kv_format_runs_finite_deterministic_and_chunk_invariant() {
    let bytes = common::tiny_qwen3moe_bytes(44);
    with_model(&bytes, |m| {
        for kv in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            let run = || {
                let mut st = m.new_state_with(kv);
                token_by_token(m, &mut st, &PROMPT)
            };
            let (a, b) = (run(), run());
            let last = a.last().unwrap();
            assert!(last.iter().all(|x| x.is_finite()), "{kv:?} finite");
            assert_eq!(
                a.iter().map(|r| bits(r)).collect::<Vec<_>>(),
                b.iter().map(|r| bits(r)).collect::<Vec<_>>(),
                "{kv:?} deterministic"
            );
            let mut st = m.new_state_with(kv);
            let chunked = m.forward_batch(&mut st, &PROMPT).unwrap();
            assert_eq!(bits(&chunked), bits(last), "{kv:?} chunk invariant");
        }
    });
}

// covers S17b-R008
#[test]
fn quantised_weights_load_and_stay_chunk_invariant() {
    let bytes = common::tiny_qwen3moe_opts(
        55,
        &Qwen3Opts {
            quantised: true,
            ..Qwen3Opts::default()
        },
    );
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        let rows = token_by_token(m, &mut st, &PROMPT);
        assert!(rows.iter().all(|r| r.iter().all(|x| x.is_finite())));
        let mut st = m.new_state();
        let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
        let want: Vec<u32> = rows.iter().flat_map(|r| bits(r)).collect();
        assert_eq!(bits(&all), want);
    });
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    let bytes = common::tiny_qwen3moe_bytes(5);
    with_model(&bytes, |m| {
        let _ = strata_engine::phases::take();
        let mut st = m.new_state();
        assert!(m.forward_batch(&mut st, &[N_VOCAB as u32]).is_err());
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
        // the hooks change no number: the same pass on a fresh state gives the same logits
        let mut a = m.new_state();
        let x = m.forward_batch(&mut a, &PROMPT).unwrap();
        let mut b = m.new_state();
        let y = m.forward_batch(&mut b, &PROMPT).unwrap();
        assert_eq!(bits(&x), bits(&y));
    });
}
