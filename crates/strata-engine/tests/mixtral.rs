//! Mixtral (`llama` with experts, spec S17d) on a tiny random model: hyperparameters, the dense-llama refusal, tensor
//! binding, unsupported features, optional QKV biases, chunk invariance, checkpoint and restore, KV formats, quantised
//! weights, and the renormalised router.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::{self, meta, with_bytes};
use common::moe_trio;
use common::{MixtralOpts, N_VOCAB};
use strata_engine::arch::{Arch, ArchError};
use strata_engine::linear::Matrix;
use strata_engine::mixtral::{Mixtral, MixtralHparams, is_routed_expert_tensor, per_expert_name};
use strata_engine::model::ModelError;
use strata_engine::moe::{ExpertSet, RoutedMoe, moe_forward_routed_with, top_k};
use strata_gguf::{GgmlType, GgufSet, Value};

/// The arch adapter: the model type and its load, for the shared checks of `common::moe_engine`.
struct MixtralArch;

impl moe_trio::Arch for MixtralArch {
    type Model<'a> = Mixtral<'a>;
    const LABEL: &'static str = "mixtral";
    fn load<'a>(set: &'a GgufSet) -> Result<Mixtral<'a>, ModelError> {
        Mixtral::load(set)
    }
}

/// The error text of loading `opts`, panicking if the load succeeds.
fn load_error(opts: &MixtralOpts) -> String {
    moe_engine::load_error::<MixtralArch>(&common::tiny_mixtral_opts(5, opts))
}

/// Runs `f` on the model loaded from `bytes`.
fn with_model<R>(bytes: &[u8], f: impl FnOnce(&Mixtral) -> R) -> R {
    moe_engine::with_model::<MixtralArch, R>(bytes, f)
}

// covers S17d-R001
#[test]
fn hyperparameters_load_with_the_documented_defaults() {
    let bytes = common::tiny_mixtral_bytes(3);
    with_model(&bytes, |m| {
        assert_eq!(
            m.hp,
            MixtralHparams {
                n_layer: 3,
                n_embd: 64,
                n_head: 4,
                n_head_kv: 2,
                head_dim: 16,
                n_expert: 8,
                n_expert_used: 2,
                n_ff: 32,
                rope_base: 10_000.0,
                eps: 1e-6,
                n_vocab: N_VOCAB,
            }
        );
    });
}

// covers S17d-R001
#[test]
fn a_dense_llama_is_a_typed_error_and_never_runs_as_mixtral() {
    // no expert_count key, and expert_count = 0: both are the dense llama
    for opts in [
        MixtralOpts {
            drop_meta: vec!["llama.expert_count".into()],
            ..MixtralOpts::default()
        },
        meta("expert_count", Value::U32(0)),
    ] {
        let bytes = common::tiny_mixtral_opts(5, &opts);
        with_bytes(&bytes, |set| {
            assert_eq!(Arch::from_gguf(set), Err(ArchError::DenseLlama));
            let msg = Mixtral::load(set).err().unwrap().to_string();
            assert!(msg.contains("dense llama not supported yet"), "{msg}");
        });
    }
    let e = ArchError::DenseLlama.to_string();
    assert!(
        e.contains("dense llama not supported yet") && e.contains("\"llama\""),
        "{e}"
    );
    for a in Arch::ALL {
        assert!(e.contains(a.name()), "{} is missing: {e}", a.name());
    }
}

// covers S17d-R001
#[test]
fn the_registry_resolves_a_llama_with_experts_to_mixtral() {
    let bytes = common::tiny_mixtral_bytes(3);
    with_bytes(&bytes, |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Mixtral);
    });
    assert_eq!(Arch::Mixtral.name(), "llama");
    // the name alone never resolves llama (it needs the file)
    assert!(Arch::from_name("llama").is_err());
    // the other families are unchanged by the file-based entry point
    let q2 = common::tiny_qwen2moe_bytes(3);
    with_bytes(&q2, |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Qwen2Moe);
    });
}

// covers S17d-R001
#[test]
fn missing_keys_and_invalid_values_are_named_errors() {
    let key = |k: &str| MixtralOpts {
        drop_meta: vec![k.to_owned()],
        ..MixtralOpts::default()
    };
    let e = load_error(&key("llama.block_count"));
    assert!(e.contains("llama.block_count"), "{e}");
    let e = load_error(&key("llama.attention.layer_norm_rms_epsilon"));
    assert!(e.contains("layer_norm_rms_epsilon"), "{e}");
    // the expert width comes from feed_forward_length: without it the load names it
    let e = load_error(&key("llama.feed_forward_length"));
    assert!(e.contains("feed_forward_length"), "{e}");
    // a per-layer (array) head count is refused by name, not read as its first element
    let e = load_error(&meta(
        "attention.head_count",
        Value::Array(vec![Value::U32(4)]),
    ));
    assert!(e.contains("attention.head_count"), "{e}");

    let cases: Vec<(MixtralOpts, &str)> = vec![
        (
            meta("expert_used_count", Value::U32(9)),
            "expert_used_count",
        ),
        (
            meta("expert_used_count", Value::U32(0)),
            "expert_used_count is zero",
        ),
        (
            meta("feed_forward_length", Value::U32(0)),
            "feed_forward_length is zero",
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
        (
            MixtralOpts {
                meta: vec![
                    ("attention.head_count".into(), Value::U32(64)),
                    ("attention.key_length".into(), Value::U32(1)),
                    ("attention.value_length".into(), Value::U32(1)),
                    ("rope.dimension_count".into(), Value::U32(1)),
                ],
                ..MixtralOpts::default()
            },
            "must be even",
        ),
        // a hostile head_count * key_length is a typed error, not an overflow panic in the validation
        (
            MixtralOpts {
                meta: vec![
                    ("attention.head_count".into(), Value::U64(u64::MAX - 1)),
                    ("attention.key_length".into(), Value::U32(16)),
                    ("attention.value_length".into(), Value::U32(16)),
                    ("rope.dimension_count".into(), Value::U32(16)),
                ],
                ..MixtralOpts::default()
            },
            "overflows",
        ),
    ];
    for (opts, want) in cases {
        let e = load_error(&opts);
        assert!(e.contains(want), "want {want:?} in {e}");
    }
}

// covers S17d-R002
#[test]
fn tensor_missing_and_shape_errors_name_the_tensor() {
    let e = load_error(&MixtralOpts {
        omit: vec!["blk.1.attn_q.weight".into()],
        ..MixtralOpts::default()
    });
    assert!(e.contains("blk.1.attn_q.weight"), "{e}");

    let e = load_error(&MixtralOpts {
        omit: vec!["blk.0.ffn_gate_exps.weight".into()],
        ..MixtralOpts::default()
    });
    assert!(e.contains("blk.0.ffn_gate_exps.weight"), "{e}");

    let e = load_error(&MixtralOpts {
        dims: vec![("blk.0.attn_output.weight".into(), vec![32, 64])],
        ..MixtralOpts::default()
    });
    assert!(
        e.contains("blk.0.attn_output.weight") && e.contains("[32, 64]"),
        "{e}"
    );
    let bytes = common::tiny_mixtral_opts(
        5,
        &MixtralOpts {
            dims: vec![("blk.2.ffn_norm.weight".into(), vec![32])],
            ..MixtralOpts::default()
        },
    );
    with_bytes(&bytes, |set| {
        assert!(matches!(
            Mixtral::load(set).err(),
            Some(ModelError::Shape { .. })
        ));
    });
}

// covers S17d-R002
#[test]
fn each_projection_bias_is_optional_on_its_own() {
    moe_engine::each_bias_is_optional_on_its_own::<MixtralArch>(common::tiny_mixtral_opts);
}

// covers S17d-R003
#[test]
fn unsupported_features_are_refused_not_ignored() {
    let cases: Vec<(MixtralOpts, &str)> = vec![
        (
            meta("rope.scaling.type", Value::Str("yarn2".into())),
            "rope.scaling.type",
        ),
        (
            MixtralOpts {
                extra: vec![("blk.0.attn_qkv.weight".into(), vec![64, 96])],
                ..MixtralOpts::default()
            },
            "fused QKV",
        ),
        (
            MixtralOpts {
                extra: vec![("blk.1.attn_output.bias".into(), vec![64])],
                ..MixtralOpts::default()
            },
            "blk.1.attn_output.bias",
        ),
        (
            MixtralOpts {
                extra: vec![("blk.2.attn_q_norm.weight".into(), vec![16])],
                ..MixtralOpts::default()
            },
            "blk.2.attn_q_norm.weight",
        ),
        (
            MixtralOpts {
                extra: vec![("blk.0.rope_freqs.weight".into(), vec![8])],
                ..MixtralOpts::default()
            },
            "blk.0.rope_freqs.weight",
        ),
        (
            MixtralOpts {
                extra: vec![("blk.0.ffn_gate_shexp.weight".into(), vec![64, 32])],
                ..MixtralOpts::default()
            },
            "blk.0.ffn_gate_shexp.weight",
        ),
        (
            MixtralOpts {
                extra: vec![("blk.0.ffn_down_exps.scale".into(), vec![8])],
                ..MixtralOpts::default()
            },
            "blk.0.ffn_down_exps.scale",
        ),
        (
            MixtralOpts {
                extra: vec![("blk.0.attn_k.scale".into(), vec![1])],
                ..MixtralOpts::default()
            },
            "blk.0.attn_k.scale",
        ),
        (
            meta("expert_weights_norm", Value::Bool(false)),
            "expert_weights_norm",
        ),
        (
            meta("expert_weights_scale", Value::F32(0.5)),
            "expert_weights_scale",
        ),
        (
            meta("expert_gating_func", Value::U32(2)),
            "expert_gating_func",
        ),
    ];
    for (opts, want) in cases {
        let e = load_error(&opts);
        assert!(e.contains(want), "want {want:?} in {e}");
    }
    // the declared defaults are accepted: renormalised, scale 0, softmax gate
    let bytes = common::tiny_mixtral_opts(
        5,
        &MixtralOpts {
            meta: vec![
                ("expert_weights_norm".into(), Value::Bool(true)),
                ("expert_weights_scale".into(), Value::F32(0.0)),
                ("expert_gating_func".into(), Value::U32(1)),
            ],
            ..MixtralOpts::default()
        },
    );
    with_model(&bytes, |m| assert_eq!(m.hp.n_expert_used, 2));
}

// covers S17d-R005
#[test]
fn any_partition_into_chunks_is_bit_identical_to_token_by_token() {
    moe_engine::any_chunking_is_bit_identical::<MixtralArch>(&common::tiny_mixtral_bytes(21));
}

// covers S17d-R006
#[test]
fn checkpoint_restore_replays_bit_identically_and_a_rejected_token_changes_nothing() {
    moe_engine::checkpoint_restore_is_bit_identical::<MixtralArch>(&common::tiny_mixtral_bytes(33));
}

// covers S17d-R007
#[test]
fn every_kv_format_runs_finite_deterministic_and_chunk_invariant() {
    moe_engine::every_kv_format_is_finite_deterministic_and_chunk_invariant::<MixtralArch>(
        &common::tiny_mixtral_bytes(44),
    );
}

// covers S17d-R013
#[test]
fn the_per_expert_layout_gives_the_stacked_layouts_logits_bit_for_bit() {
    let logits = |bytes: &[u8]| {
        with_model(bytes, |m| {
            let mut st = m.new_state();
            moe_engine::token_by_token(m, &mut st, &moe_engine::PROMPT)
        })
    };
    let bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
        rows.iter()
            .map(|r| r.iter().map(|x| x.to_bits()).collect())
            .collect()
    };
    for quantised in [false, true] {
        let stacked = common::tiny_mixtral_opts(
            57,
            &MixtralOpts {
                quantised,
                ..MixtralOpts::default()
            },
        );
        let split = common::tiny_mixtral_opts(
            57,
            &MixtralOpts {
                quantised,
                per_expert: true,
                ..MixtralOpts::default()
            },
        );
        // the split file really has per-expert tensors and no stacks
        with_bytes(&split, |set| {
            assert!(set.tensor_info("blk.2.ffn_down.7.weight").is_some());
            assert!(set.tensor_info("blk.2.ffn_down_exps.weight").is_none());
        });
        assert_eq!(
            bits(&logits(&split)),
            bits(&logits(&stacked)),
            "per-expert layout (quantised: {quantised}) must equal the stacked layout bit for bit"
        );
    }
}

// covers S17d-R013
#[test]
fn a_per_expert_layout_with_a_missing_expert_tensor_names_it() {
    // a whole projection missing
    let e = load_error(&MixtralOpts {
        per_expert: true,
        omit: vec!["blk.1.ffn_up_exps.weight".to_owned()],
        ..MixtralOpts::default()
    });
    assert!(e.contains("blk.1.ffn_up.0.weight"), "{e}");
    // single experts, the first gate and a middle down expert
    for name in ["blk.1.ffn_gate.0.weight", "blk.2.ffn_down.5.weight"] {
        let e = load_error(&MixtralOpts {
            per_expert: true,
            omit: vec![name.to_owned()],
            ..MixtralOpts::default()
        });
        assert!(e.contains(name), "{e}");
    }
}

// covers S17d-R013
#[test]
fn a_file_with_both_layouts_is_refused_by_name() {
    let e = load_error(&MixtralOpts {
        extra: vec![("blk.0.ffn_gate.0.weight".to_owned(), vec![64, 32])],
        ..MixtralOpts::default()
    });
    assert!(e.contains("both the stacked experts"), "{e}");
    assert!(e.contains("blk.0.ffn_gate_exps.weight"), "{e}");
}

// covers S17d-R013
#[test]
fn the_per_expert_layout_is_bit_identical_through_the_batch_path() {
    let bytes = common::tiny_mixtral_opts(
        58,
        &MixtralOpts {
            per_expert: true,
            ..MixtralOpts::default()
        },
    );
    moe_engine::any_chunking_is_bit_identical::<MixtralArch>(&bytes);
}

// covers S17d-R008
#[test]
fn quantised_weights_load_and_stay_chunk_invariant() {
    moe_engine::quantised_weights_stay_chunk_invariant::<MixtralArch>(&common::tiny_mixtral_opts(
        55,
        &MixtralOpts {
            quantised: true,
            ..MixtralOpts::default()
        },
    ));
}

/// Layer 0's routed MoE weights from the F32 tensors of `set` (the model's own layers are private).
fn layer0_routed(set: &GgufSet) -> RoutedMoe<'_> {
    let data = |n: &str| set.tensor_data(&format!("blk.0.{n}")).unwrap();
    let mat = |n: &str, cols: usize, rows: usize| {
        Matrix::new(data(n), GgmlType::F32, rows, cols).unwrap()
    };
    let exps = |n: &str, cols: usize, rows: usize, count: usize| {
        ExpertSet::new(data(n), GgmlType::F32, rows, cols, count).unwrap()
    };
    RoutedMoe {
        router: mat("ffn_gate_inp.weight", 64, 8),
        gate: exps("ffn_gate_exps.weight", 64, 32, 8),
        up: exps("ffn_up_exps.weight", 64, 32, 8),
        down: exps("ffn_down_exps.weight", 32, 64, 8),
    }
}

/// The F32 values of tensor `name` in `set`.
fn f32s(set: &GgufSet, name: &str) -> Vec<f64> {
    set.tensor_data(name)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f64::from(f32::from_le_bytes(*c)))
        .collect()
}

// covers S17d-R009
#[test]
fn the_selected_router_weights_are_renormalised_to_sum_to_one() {
    let bytes = common::tiny_mixtral_bytes(7);
    with_bytes(&bytes, |set| {
        let r = layer0_routed(set);
        let x: Vec<f32> = (0..64)
            .map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.2)
            .collect();
        // independent f64 expectation from the raw tensors: softmax over the router, top-2, weights divided by their sum,
        // SwiGLU per selected expert
        let rw = f32s(set, "blk.0.ffn_gate_inp.weight");
        let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let logits: Vec<f64> = (0..8)
            .map(|e| (0..64).map(|c| rw[e * 64 + c] * x64[c]).sum())
            .collect();
        let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
        let ex: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        let probs: Vec<f64> = ex.iter().map(|v| v / z).collect();
        let mut idx: Vec<usize> = (0..8).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        let sel = &idx[..2];
        let sum: f64 = sel.iter().map(|&e| probs[e]).sum();
        assert!(
            sum < 0.999,
            "the raw selected probabilities must not sum to one: {sum}"
        );
        let gate = f32s(set, "blk.0.ffn_gate_exps.weight");
        let up = f32s(set, "blk.0.ffn_up_exps.weight");
        let down = f32s(set, "blk.0.ffn_down_exps.weight");
        let mut want = vec![0f64; 64];
        for &e in sel {
            let w = probs[e] / sum;
            // gate and up: [n_embd=64 cols, n_ff=32 rows] per expert, down: [32 cols, 64 rows]
            let g: Vec<f64> = (0..32)
                .map(|i| {
                    (0..64)
                        .map(|c| gate[e * 32 * 64 + i * 64 + c] * x64[c])
                        .sum()
                })
                .collect();
            let u: Vec<f64> = (0..32)
                .map(|i| (0..64).map(|c| up[e * 32 * 64 + i * 64 + c] * x64[c]).sum())
                .collect();
            let h: Vec<f64> = g
                .iter()
                .zip(&u)
                .map(|(a, b)| a / (1.0 + (-a).exp()) * b)
                .collect();
            for (o, out) in want.iter_mut().enumerate() {
                let d: f64 = (0..32).map(|i| down[e * 64 * 32 + o * 32 + i] * h[i]).sum();
                *out += w * d;
            }
        }
        let mut got = vec![0f32; 64];
        moe_forward_routed_with(&r, &x, 2, true, &mut got, &mut |_, _| {});
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0f64, f64::max);
        assert!(
            worst < 1e-5,
            "renormalised routing differs from the f64 expectation by {worst}"
        );
        // the unnormalised variant is a different result: the flag is not ignored
        let mut raw = vec![0f32; 64];
        moe_forward_routed_with(&r, &x, 2, false, &mut raw, &mut |_, _| {});
        let apart = raw
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            apart > 1e-3,
            "normalised and unnormalised routing agree: {apart}"
        );
        // the selection itself is the library's top_k on the probabilities
        let probs32: Vec<f32> = probs.iter().map(|&p| p as f32).collect();
        assert_eq!(top_k(&probs32, 2), sel.to_vec());
    });
}

/// The values of tensor `name` dequantised to f64, whatever its storage type.
fn dequant(set: &GgufSet, name: &str) -> Vec<f64> {
    let info = set.tensor_info(name).unwrap();
    let n: usize = info.dims.iter().product::<u64>() as usize;
    let mut out = vec![0f32; n];
    strata_gguf::dequantize_row(info.ty, set.tensor_data(name).unwrap(), &mut out).unwrap();
    out.into_iter().map(f64::from).collect()
}

// covers S17d-R008
#[test]
fn q8_matvec_is_close_to_the_f64_dot_product_of_the_dequantised_weights() {
    // The integer kernel quantises the activations (8-bit), so one matvec is not exact; measured 0.3-0.5% of the largest
    // output on this fixture (attention and expert matrices). The guard is 1%, the kernel precision and not the model drift
    // (which is the open finding of S17d-R008 in mixtral_reference.rs).
    use strata_engine::linear::Matrix;
    let bytes = common::tiny_mixtral_opts(
        55,
        &MixtralOpts {
            quantised: true,
            ..MixtralOpts::default()
        },
    );
    with_bytes(&bytes, |set| {
        let x: Vec<f32> = (0..64)
            .map(|i| ((i * 29 % 17) as f32 - 8.0) / 8.0)
            .collect();
        let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let info = set.tensor_info("blk.0.attn_q.weight").unwrap();
        assert_eq!(info.ty, GgmlType::Q8_0);
        let w = dequant(set, "blk.0.attn_q.weight");
        let m = Matrix::new(
            set.tensor_data("blk.0.attn_q.weight").unwrap(),
            info.ty,
            64,
            64,
        )
        .unwrap();
        let mut y = vec![0f32; 64];
        m.matvec(&x, &mut y);
        let want: Vec<f64> = (0..64)
            .map(|r| (0..64).map(|c| w[r * 64 + c] * x64[c]).sum())
            .collect();
        let scale = want.iter().fold(0f64, |a, v| a.max(v.abs()));
        let worst = y
            .iter()
            .zip(&want)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0f64, f64::max);
        assert!(
            worst / scale < 0.01,
            "Q8_0 matvec error {} of the largest output",
            worst / scale
        );

        // an expert of the Q8_0 gate stack: expert 5 is rows 5*32..5*32+32
        let info = set.tensor_info("blk.0.ffn_gate_exps.weight").unwrap();
        let we = dequant(set, "blk.0.ffn_gate_exps.weight");
        let ex = strata_engine::moe::ExpertSet::new(
            set.tensor_data("blk.0.ffn_gate_exps.weight").unwrap(),
            info.ty,
            32,
            64,
            8,
        )
        .unwrap();
        let mut ye = vec![0f32; 32];
        ex.get(5).matvec(&x, &mut ye);
        let want: Vec<f64> = (0..32)
            .map(|r| (0..64).map(|c| we[5 * 32 * 64 + r * 64 + c] * x64[c]).sum())
            .collect();
        let scale = want.iter().fold(0f64, |a, v| a.max(v.abs()));
        let worst = ye
            .iter()
            .zip(&want)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0f64, f64::max);
        assert!(
            worst / scale < 0.01,
            "expert Q8_0 matvec error {} of the largest output",
            worst / scale
        );
    });
}

// covers S17d-R001
#[test]
fn a_malformed_expert_count_is_the_moe_family_and_its_load_names_the_key() {
    // present but not an integer: the file is not a dense llama, so the registry says Mixtral and the load names the key
    let bytes = common::tiny_mixtral_opts(
        5,
        &MixtralOpts {
            meta: vec![("expert_count".into(), Value::Str("eight".into()))],
            ..MixtralOpts::default()
        },
    );
    with_bytes(&bytes, |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Mixtral);
        let e = Mixtral::load(set).err().unwrap().to_string();
        assert!(e.contains("llama.expert_count"), "{e}");
    });
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    moe_engine::batch_pass_notes_its_phases::<MixtralArch>(&common::tiny_mixtral_bytes(5));
}

// covers S17d-R018
#[test]
fn routed_expert_tensors_are_told_from_fixed_ones_in_both_layouts() {
    for name in [
        "blk.3.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.bias",
        "blk.3.ffn_gate.7.weight",
        "blk.31.ffn_up.0.weight",
        "blk.0.ffn_down.255.weight",
    ] {
        assert!(is_routed_expert_tensor(name), "{name}");
    }
    for name in [
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.attn_q.weight",
        "token_embd.weight",
        "output.weight",
    ] {
        assert!(!is_routed_expert_tensor(name), "{name}");
    }
    assert_eq!(
        per_expert_name("blk.2.ffn_up_exps.weight", 5).as_deref(),
        Some("blk.2.ffn_up.5.weight")
    );
    assert_eq!(per_expert_name("blk.2.ffn_gate_inp.weight", 5), None);
}

// covers S17d-R014, S17d-R015
/// The device parity fixture itself, on the CPU: it loads, its logits are finite, and its per-expert file is the
/// stacked file bit for bit.
#[test]
fn the_q2_k_device_fixture_runs_and_both_layouts_agree() {
    use common::device::fixture::{Cfg, write};
    let mut cfg = Cfg::mixtral_q2k(3);
    let tokens = [7u32, 19, 3, 42];
    let logits = |cfg: &Cfg| -> Vec<Vec<f32>> {
        with_model(&write(cfg), |m| {
            let mut st = m.new_state();
            tokens
                .iter()
                .map(|&t| m.forward(&mut st, t).unwrap())
                .collect()
        })
    };
    let split = logits(&cfg);
    cfg.per_expert = false;
    let stacked = logits(&cfg);
    assert_eq!(split, stacked);
    for row in &split {
        assert!(row.iter().all(|v| v.is_finite()));
        let max = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(max > 1e-3 && max < 1e4, "logit scale {max}");
    }
}
