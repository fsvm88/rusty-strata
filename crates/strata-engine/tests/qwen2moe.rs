//! `qwen2moe` (spec S17c) on a tiny random model: hyperparameters and fallbacks, tensor binding, unsupported features,
//! optional biases, chunk invariance, checkpoint and restore, KV formats, quantised weights, and the unnormalised router.
#![allow(missing_docs)]
mod common;

use common::{N_VOCAB, Qwen2Opts};
use strata_engine::arch::Arch;
use strata_engine::attention::KvFormat;
use strata_engine::linear::Matrix;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::moe::{
    ExpertSet, MoeWeights, expert_ffn_add, moe_forward_with, shared_expert_add, top_k,
};
use strata_engine::ops::softmax;
use strata_engine::qwen2moe::{Qwen2Moe, Qwen2MoeHparams};
use strata_gguf::{GgmlType, GgufSet, Value};

const PROMPT: [u32; 11] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 30, 7];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Writes `bytes` to a temp file, opens it and runs `f` on it; the file is removed afterwards.
fn with_bytes<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("strata-q2-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

/// The error text of loading `opts`, panicking if the load succeeds.
fn load_error(opts: &Qwen2Opts) -> String {
    let bytes = common::tiny_qwen2moe_opts(5, opts);
    with_bytes("err", &bytes, |set| match Qwen2Moe::load(set) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    })
}

fn meta(k: &str, v: Value) -> Qwen2Opts {
    Qwen2Opts {
        meta: vec![(k.to_owned(), v)],
        ..Qwen2Opts::default()
    }
}

/// Runs `f` on the model loaded from `bytes`.
fn with_model<R>(bytes: &[u8], f: impl FnOnce(&Qwen2Moe) -> R) -> R {
    with_bytes("m", bytes, |set| {
        let m = Qwen2Moe::load(set).unwrap();
        f(&m)
    })
}

/// Logits after each token, fed one at a time.
fn token_by_token(m: &Qwen2Moe, st: &mut SeqState, toks: &[u32]) -> Vec<Vec<f32>> {
    toks.iter().map(|&t| m.forward(st, t).unwrap()).collect()
}

// covers S17c-R001
#[test]
fn hyperparameters_load_with_the_documented_defaults() {
    let bytes = common::tiny_qwen2moe_bytes(3);
    with_model(&bytes, |m| {
        assert_eq!(
            m.hp,
            Qwen2MoeHparams {
                n_layer: 3,
                n_embd: 64,
                n_head: 4,
                n_head_kv: 2,
                head_dim: 16,
                n_expert: 8,
                n_expert_used: 2,
                n_ff_exp: 32,
                n_ff_shexp: 64,
                rope_base: 10_000.0,
                eps: 1e-6,
                n_vocab: N_VOCAB,
            }
        );
    });
}

// covers S17c-R001
#[test]
fn shared_and_routed_widths_fall_back_as_in_the_reference() {
    // no shared width: feed_forward_length (96) is the fallback, so the shared tensors are 96 wide in this file
    let wide = |name: &str, dims: Vec<u64>| (name.to_owned(), dims);
    let bytes = common::tiny_qwen2moe_opts(
        3,
        &Qwen2Opts {
            drop_meta: vec!["qwen2moe.expert_shared_feed_forward_length".into()],
            dims: (0..3)
                .flat_map(|il| {
                    [
                        wide(&format!("blk.{il}.ffn_gate_shexp.weight"), vec![64, 96]),
                        wide(&format!("blk.{il}.ffn_up_shexp.weight"), vec![64, 96]),
                        wide(&format!("blk.{il}.ffn_down_shexp.weight"), vec![96, 64]),
                    ]
                })
                .collect(),
            ..Qwen2Opts::default()
        },
    );
    with_model(&bytes, |m| assert_eq!(m.hp.n_ff_shexp, 96));
    // no routed width: feed_forward_length / expert_used_count (96 / 2 = 48), so the expert tensors are 48 wide
    let bytes = common::tiny_qwen2moe_opts(
        3,
        &Qwen2Opts {
            drop_meta: vec!["qwen2moe.expert_feed_forward_length".into()],
            dims: (0..3)
                .flat_map(|il| {
                    [
                        wide(&format!("blk.{il}.ffn_gate_exps.weight"), vec![64, 48, 8]),
                        wide(&format!("blk.{il}.ffn_up_exps.weight"), vec![64, 48, 8]),
                        wide(&format!("blk.{il}.ffn_down_exps.weight"), vec![48, 64, 8]),
                    ]
                })
                .collect(),
            ..Qwen2Opts::default()
        },
    );
    with_model(&bytes, |m| assert_eq!(m.hp.n_ff_exp, 48));
    // neither width key: an error naming the missing key
    let e = load_error(&Qwen2Opts {
        drop_meta: vec![
            "qwen2moe.expert_shared_feed_forward_length".into(),
            "qwen2moe.feed_forward_length".into(),
        ],
        ..Qwen2Opts::default()
    });
    assert!(e.contains("qwen2moe.feed_forward_length"), "{e}");
}

// covers S17c-R001
#[test]
fn missing_keys_and_invalid_values_are_named_errors() {
    let key = |k: &str| Qwen2Opts {
        drop_meta: vec![k.to_owned()],
        ..Qwen2Opts::default()
    };
    let e = load_error(&key("qwen2moe.block_count"));
    assert!(e.contains("qwen2moe.block_count"), "{e}");
    let e = load_error(&key("qwen2moe.attention.layer_norm_rms_epsilon"));
    assert!(e.contains("layer_norm_rms_epsilon"), "{e}");

    let cases: Vec<(Qwen2Opts, &str)> = vec![
        (
            meta("expert_used_count", Value::U32(9)),
            "expert_used_count",
        ),
        (meta("expert_count", Value::U32(0)), "expert_count is zero"),
        (
            meta("expert_shared_feed_forward_length", Value::U32(0)),
            "expert_shared_feed_forward_length is zero",
        ),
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
        // 4 heads of 8 is 32, not the embedding width 64: the square projections of the reference do not hold
        (
            Qwen2Opts {
                meta: vec![
                    ("attention.key_length".into(), Value::U32(8)),
                    ("attention.value_length".into(), Value::U32(8)),
                    ("rope.dimension_count".into(), Value::U32(8)),
                ],
                ..Qwen2Opts::default()
            },
            "must equal embedding_length",
        ),
        // 64 heads of width 1 keep n_head * head_dim = 64, so only the odd rotated width is wrong
        (
            Qwen2Opts {
                meta: vec![
                    ("attention.head_count".into(), Value::U32(64)),
                    ("attention.key_length".into(), Value::U32(1)),
                    ("attention.value_length".into(), Value::U32(1)),
                    ("rope.dimension_count".into(), Value::U32(1)),
                ],
                ..Qwen2Opts::default()
            },
            "must be even",
        ),
    ];
    for (opts, want) in cases {
        let e = load_error(&opts);
        assert!(e.contains(want), "want {want:?} in {e}");
    }
    // a file of another family is refused by name, with the supported list (S17-R001)
    let other = common::tiny_model_bytes(3, false);
    with_bytes("arch", &other, |set| {
        let e = Qwen2Moe::load(set).err().unwrap().to_string();
        let names: Vec<&str> = Arch::ALL.iter().map(|a| a.name()).collect();
        assert!(
            e.contains("\"qwen35moe\"") && e.contains(&names.join(", ")),
            "{e}"
        );
    });
}

// covers S17c-R001
#[test]
fn the_registry_resolves_qwen2moe_exactly() {
    assert_eq!(Arch::from_name("qwen2moe").unwrap(), Arch::Qwen2Moe);
    assert_eq!(Arch::Qwen2Moe.name(), "qwen2moe");
    assert!(Arch::from_name("qwen2").is_err());
}

// covers S17c-R003
#[test]
fn unsupported_features_are_refused_not_ignored() {
    let cases: Vec<(Qwen2Opts, &str)> = vec![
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
            Qwen2Opts {
                extra: vec![("blk.0.attn_qkv.weight".into(), vec![64, 96])],
                ..Qwen2Opts::default()
            },
            "fused QKV",
        ),
        (
            Qwen2Opts {
                extra: vec![("blk.1.attn_output.bias".into(), vec![64])],
                ..Qwen2Opts::default()
            },
            "blk.1.attn_output.bias",
        ),
        (
            Qwen2Opts {
                extra: vec![("blk.2.attn_q_norm.weight".into(), vec![16])],
                ..Qwen2Opts::default()
            },
            "blk.2.attn_q_norm.weight",
        ),
    ];
    for (opts, want) in cases {
        let e = load_error(&opts);
        assert!(e.contains(want), "want {want:?} in {e}");
    }
}

// covers S17c-R002
#[test]
fn tensor_missing_and_shape_errors_name_the_tensor() {
    let e = load_error(&Qwen2Opts {
        omit: vec!["blk.1.attn_q.weight".into()],
        ..Qwen2Opts::default()
    });
    assert!(e.contains("blk.1.attn_q.weight"), "{e}");

    let e = load_error(&Qwen2Opts {
        omit: vec!["output_norm.weight".into()],
        ..Qwen2Opts::default()
    });
    assert!(e.contains("output_norm.weight"), "{e}");

    let e = load_error(&Qwen2Opts {
        dims: vec![("blk.0.attn_output.weight".into(), vec![32, 64])],
        ..Qwen2Opts::default()
    });
    assert!(
        e.contains("blk.0.attn_output.weight") && e.contains("[32, 64]"),
        "{e}"
    );
    // the error is the typed shape variant
    let bytes = common::tiny_qwen2moe_opts(
        5,
        &Qwen2Opts {
            dims: vec![("blk.2.ffn_norm.weight".into(), vec![32])],
            ..Qwen2Opts::default()
        },
    );
    with_bytes("shape", &bytes, |set| {
        assert!(matches!(
            Qwen2Moe::load(set).err(),
            Some(ModelError::Shape { .. })
        ));
    });
}

// covers S17c-R002
#[test]
fn the_output_tensor_is_required_and_its_absence_is_named() {
    // the reference has no tied-embedding fallback for qwen2moe (S17c-U8)
    let e = load_error(&Qwen2Opts {
        omit: vec!["output.weight".into()],
        ..Qwen2Opts::default()
    });
    assert!(e.contains("output.weight"), "{e}");
}

// covers S17c-R002
#[test]
fn each_projection_bias_is_optional_on_its_own() {
    // all three biases gone, then one at a time: each file loads and runs finite logits
    let variants: Vec<Vec<&str>> = vec![
        vec![
            "blk.0.attn_q.bias",
            "blk.1.attn_k.bias",
            "blk.2.attn_v.bias",
        ],
        vec![
            "blk.0.attn_q.bias",
            "blk.0.attn_k.bias",
            "blk.0.attn_v.bias",
        ],
        vec!["blk.1.attn_k.bias"],
    ];
    for omit in variants {
        let bytes = common::tiny_qwen2moe_opts(
            14,
            &Qwen2Opts {
                omit: omit.iter().map(|s| (*s).to_owned()).collect(),
                ..Qwen2Opts::default()
            },
        );
        with_model(&bytes, |m| {
            let mut st = m.new_state();
            let rows = token_by_token(m, &mut st, &PROMPT[..4]);
            assert!(
                rows.iter().all(|r| r.iter().all(|x| x.is_finite())),
                "{omit:?}"
            );
        });
    }
}

// covers S17c-R005
#[test]
fn any_partition_into_chunks_is_bit_identical_to_token_by_token() {
    let bytes = common::tiny_qwen2moe_bytes(21);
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

// covers S17c-R006
#[test]
fn checkpoint_restore_replays_bit_identically_and_a_rejected_token_changes_nothing() {
    let bytes = common::tiny_qwen2moe_bytes(33);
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

// covers S17c-R007
#[test]
fn every_kv_format_runs_finite_deterministic_and_chunk_invariant() {
    let bytes = common::tiny_qwen2moe_bytes(44);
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

// covers S17c-R008
#[test]
fn quantised_weights_load_and_stay_chunk_invariant() {
    let bytes = common::tiny_qwen2moe_opts(
        55,
        &Qwen2Opts {
            quantised: true,
            ..Qwen2Opts::default()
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

/// Layer 0's MoE weights, built from the F32 tensors of `set` with the public MoE types (the model's own layers are
/// private). Only valid for the unquantised fixture.
fn layer0_moe(set: &GgufSet) -> MoeWeights<'_> {
    let data = |n: &str| set.tensor_data(&format!("blk.0.{n}")).unwrap();
    let mat = |n: &str, cols: usize, rows: usize| {
        Matrix::new(data(n), GgmlType::F32, rows, cols).unwrap()
    };
    let exps = |n: &str, cols: usize, rows: usize, count: usize| {
        ExpertSet::new(data(n), GgmlType::F32, rows, cols, count).unwrap()
    };
    let inp: Vec<f32> = data("ffn_gate_inp_shexp.weight")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    MoeWeights {
        router: mat("ffn_gate_inp.weight", 64, 8),
        gate: exps("ffn_gate_exps.weight", 64, 32, 8),
        up: exps("ffn_up_exps.weight", 64, 32, 8),
        down: exps("ffn_down_exps.weight", 32, 64, 8),
        sh_gate: mat("ffn_gate_shexp.weight", 64, 64),
        sh_up: mat("ffn_up_shexp.weight", 64, 64),
        sh_down: mat("ffn_down_shexp.weight", 64, 64),
        sh_gate_inp: inp,
    }
}

// covers S17c-R009
#[test]
fn the_selected_router_weights_are_the_unnormalised_probabilities() {
    let bytes = common::tiny_qwen2moe_bytes(7);
    with_bytes("router", &bytes, |set| {
        let w = layer0_moe(set);
        let x: Vec<f32> = (0..64)
            .map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.2)
            .collect();
        let mut probs = vec![0f32; 8];
        w.router.matvec(&x, &mut probs);
        softmax(&mut probs);
        let sel = top_k(&probs, 2);
        let raw: f32 = sel.iter().map(|&e| probs[e]).sum();
        assert!(
            raw < 0.999,
            "the selected probabilities must not already sum to one: {raw}"
        );
        // expected: the selected experts weighted by their raw probabilities, plus the gated shared expert
        let mut want = vec![0f32; 64];
        for &e in &sel {
            expert_ffn_add(&w, e, &x, probs[e], &mut want);
        }
        shared_expert_add(&w, &x, &mut want);
        let mut got = vec![0f32; 64];
        moe_forward_with(&w, &x, 2, false, &mut got, &mut |_, _| {});
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "unnormalised routing differs by {worst}");
        // the normalised variant (qwen3moe's arithmetic) is a different result: the flag is not ignored
        let mut norm = vec![0f32; 64];
        moe_forward_with(&w, &x, 2, true, &mut norm, &mut |_, _| {});
        let apart = norm
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            apart > 1e-3,
            "normalised and unnormalised routing agree: {apart}"
        );
    });
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    let bytes = common::tiny_qwen2moe_bytes(5);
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
