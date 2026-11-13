//! `qwen3moe` (spec S17b) on a tiny random model: hyperparameters, tensor binding, unsupported features, chunk
//! invariance, checkpoint and restore, KV formats, quantised weights.
#![allow(missing_docs)]
mod common;

use common::moe_engine::{self, PROMPT, meta, with_bytes};
use common::moe_trio::{self, impl_engine};
use common::{N_VOCAB, Qwen3Opts};
use strata_engine::model::ModelError;
use strata_engine::qwen3moe::{Qwen3Moe, Qwen3MoeHparams};
use strata_gguf::{GgufSet, Value};

/// The arch adapter: the model type and its load, for the shared checks of `common::moe_engine`.
struct Qwen3MoeArch;

impl moe_trio::Arch for Qwen3MoeArch {
    type Model<'a> = Qwen3Moe<'a>;
    const LABEL: &'static str = "qwen3moe";
    fn load<'a>(set: &'a GgufSet) -> Result<Qwen3Moe<'a>, ModelError> {
        Qwen3Moe::load(set)
    }
}

impl_engine!(Qwen3Moe);

/// The error text of loading `opts`, panicking if the load succeeds.
fn load_error(opts: &Qwen3Opts) -> String {
    moe_engine::load_error::<Qwen3MoeArch>(&common::tiny_qwen3moe_opts(5, opts))
}

/// Runs `f` on the model loaded from `bytes`.
fn with_model<R>(bytes: &[u8], f: impl FnOnce(&Qwen3Moe) -> R) -> R {
    moe_engine::with_model::<Qwen3MoeArch, R>(bytes, f)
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
                n_ff: 0,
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
        // a hostile head_count * key_length is a typed error, not an overflow panic in the validation
        (
            Qwen3Opts {
                meta: vec![
                    ("attention.head_count".into(), Value::U64(u64::MAX - 1)),
                    ("attention.key_length".into(), Value::U32(16)),
                    ("attention.value_length".into(), Value::U32(16)),
                    ("rope.dimension_count".into(), Value::U32(16)),
                ],
                ..Qwen3Opts::default()
            },
            "overflows",
        ),
    ];
    for (opts, want) in cases {
        let e = load_error(&opts);
        assert!(e.contains(want), "want {want:?} in {e}");
    }
    // the wrong architecture is refused by name
    // the found name is qwen35moe, so the supported list is what this checks: it must name every family
    let other = common::tiny_model_bytes(3, false);
    with_bytes(&other, |set| {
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
    with_bytes(&bytes, |set| {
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
    moe_engine::any_chunking_is_bit_identical::<Qwen3MoeArch>(&common::tiny_qwen3moe_bytes(21));
}

// covers S17b-R006
#[test]
fn checkpoint_restore_replays_bit_identically_and_a_rejected_token_changes_nothing() {
    moe_engine::checkpoint_restore_is_bit_identical::<Qwen3MoeArch>(&common::tiny_qwen3moe_bytes(
        33,
    ));
}

// covers S17b-R007
#[test]
fn every_kv_format_runs_finite_deterministic_and_chunk_invariant() {
    moe_engine::every_kv_format_is_finite_deterministic_and_chunk_invariant::<Qwen3MoeArch>(
        &common::tiny_qwen3moe_bytes(44),
    );
}

// covers S17b-R008
#[test]
fn quantised_weights_load_and_stay_chunk_invariant() {
    moe_engine::quantised_weights_stay_chunk_invariant::<Qwen3MoeArch>(
        &common::tiny_qwen3moe_opts(
            55,
            &Qwen3Opts {
                quantised: true,
                ..Qwen3Opts::default()
            },
        ),
    );
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    moe_engine::batch_pass_notes_its_phases::<Qwen3MoeArch>(&common::tiny_qwen3moe_bytes(5));
}
