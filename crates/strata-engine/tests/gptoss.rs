//! `gpt-oss` (spec S17e) on a tiny random model: hyperparameters and their defaults, tensor binding, unsupported features,
//! the sliding-window pattern, chunk invariance, checkpoint and restore, KV formats, MXFP4 experts, and the routing rule.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{GptOssOpts, N_VOCAB};
use strata_engine::attention::KvFormat;
use strata_engine::gptoss::{GptOss, swiglu_oai};
use strata_engine::model::{ModelError, SeqState};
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
        std::env::temp_dir().join(format!("strata-go-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

fn load_error(opts: &GptOssOpts) -> String {
    let bytes = common::tiny_gptoss_opts(5, opts);
    with_bytes("err", &bytes, |set| match GptOss::load(set) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    })
}

fn meta(k: &str, v: Value) -> GptOssOpts {
    GptOssOpts {
        meta: vec![(k.to_owned(), v)],
        ..GptOssOpts::default()
    }
}

fn with_model<R>(bytes: &[u8], f: impl FnOnce(&GptOss) -> R) -> R {
    with_bytes("m", bytes, |set| f(&GptOss::load(set).unwrap()))
}

fn token_by_token(m: &GptOss, st: &mut SeqState, toks: &[u32]) -> Vec<Vec<f32>> {
    toks.iter().map(|&t| m.forward(st, t).unwrap()).collect()
}

// covers S17e-R001
#[test]
fn hyperparameters_load_with_the_documented_defaults() {
    let bytes = common::tiny_gptoss_opts(1, &GptOssOpts::default());
    with_model(&bytes, |m| {
        let hp = &m.hp;
        assert_eq!(
            (hp.n_layer, hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim),
            (4, 64, 4, 2, 16)
        );
        assert_eq!((hp.n_expert, hp.n_expert_used, hp.n_ff_exp), (8, 2, 32));
        assert_eq!((hp.n_swa, hp.n_vocab), (4, N_VOCAB));
        assert_eq!(hp.expert_weights_scale, 0.0);
        assert_eq!(hp.rope_base, 10000.0);
    });
    // the head width defaults to n_embd / n_head, the rope base to 10000, the kv heads to the query heads
    let o = GptOssOpts {
        drop_meta: [
            "attention.key_length",
            "attention.value_length",
            "rope.dimension_count",
            "attention.head_count_kv",
            "rope.freq_base",
        ]
        .iter()
        .map(|k| format!("gpt-oss.{k}"))
        .collect(),
        ..GptOssOpts::default()
    };
    // with head_dim 16 and 4 heads the default is 64/4 = 16, so the tiny tensors still bind except the kv ones
    let bytes = common::tiny_gptoss_opts(1, &o);
    with_bytes("def", &bytes, |set| {
        let e = GptOss::load(set).err().map(|e| e.to_string());
        // kv heads default to 4 and the k/v tensors are 2 heads wide: a named shape error, not a silent run
        assert!(
            e.as_deref().unwrap_or("").contains("attn_k.weight"),
            "{e:?}"
        );
    });
}

// covers S17e-R001
#[test]
fn missing_keys_and_invalid_values_are_named_errors() {
    for key in [
        "block_count",
        "embedding_length",
        "attention.head_count",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "attention.sliding_window",
        "attention.layer_norm_rms_epsilon",
    ] {
        let e = load_error(&GptOssOpts {
            drop_meta: vec![format!("gpt-oss.{key}")],
            ..GptOssOpts::default()
        });
        assert!(e.contains(&format!("gpt-oss.{key}")), "{key}: {e}");
    }
    for (key, v, needle) in [
        ("expert_used_count", Value::U32(9), "exceeds"),
        ("attention.head_count", Value::U32(3), "multiple"),
        (
            "attention.sliding_window",
            Value::U32(0),
            "sliding_window is zero",
        ),
        (
            "attention.layer_norm_rms_epsilon",
            Value::F32(0.0),
            "epsilon",
        ),
        ("rope.freq_base", Value::F32(f32::NAN), "rope base"),
        ("attention.value_length", Value::U32(8), "value_length"),
        ("rope.dimension_count", Value::U32(8), "dimension_count"),
        // a hostile head_count * key_length is a typed error, not an overflow panic in the validation
        (
            "attention.head_count",
            Value::U64(u64::MAX - 1),
            "overflows",
        ),
        // the per-expert bias widths multiply expert_count
        ("expert_count", Value::U64(u64::MAX), "overflows"),
    ] {
        let e = load_error(&meta(key, v));
        assert!(e.contains(needle), "{key}: {e}");
    }
    let e = load_error(&GptOssOpts {
        drop_meta: vec!["general.architecture".into()],
        ..GptOssOpts::default()
    });
    assert!(e.contains("architecture"), "{e}");
}

// covers S17e-R002
#[test]
fn tensor_missing_and_shape_errors_name_the_tensor() {
    for name in [
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "blk.1.attn_norm.weight",
        "blk.1.post_attention_norm.weight",
        "blk.2.attn_sinks.weight",
        "blk.0.attn_output.bias",
        "blk.3.ffn_gate_inp.bias",
        "blk.0.ffn_gate_exps.bias",
        "blk.0.ffn_up_exps.bias",
        "blk.0.ffn_down_exps.bias",
        "blk.2.ffn_down_exps.weight",
    ] {
        let e = load_error(&GptOssOpts {
            omit: vec![name.to_owned()],
            ..GptOssOpts::default()
        });
        assert!(e.contains(name), "{name}: {e}");
    }
}

// covers S17e-R002
#[test]
fn the_qkv_biases_are_optional_each_on_its_own() {
    for name in [
        "blk.0.attn_q.bias",
        "blk.1.attn_k.bias",
        "blk.2.attn_v.bias",
    ] {
        let bytes = common::tiny_gptoss_opts(
            9,
            &GptOssOpts {
                omit: vec![name.to_owned()],
                ..GptOssOpts::default()
            },
        );
        with_model(&bytes, |m| {
            let mut st = m.new_state();
            let rows = token_by_token(m, &mut st, &PROMPT[..4]);
            assert!(
                rows.iter().all(|r| r.iter().all(|v| v.is_finite())),
                "{name}"
            );
        });
    }
}

// covers S17e-R003
#[test]
fn unsupported_features_are_refused_not_ignored() {
    for name in [
        "blk.1.attn_qkv.weight",
        "blk.0.attn_q_norm.weight",
        "blk.2.ffn_gate_up_exps.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.rope_freqs.weight",
        "blk.3.ffn_up_exps.scale",
    ] {
        let e = load_error(&GptOssOpts {
            extra: vec![(name.to_owned(), vec![4])],
            ..GptOssOpts::default()
        });
        assert!(e.contains(name) && e.contains("unsupported"), "{name}: {e}");
    }
    let e = load_error(&meta(
        "expert_feed_forward_length",
        Value::Array(vec![Value::U32(32); 4]),
    ));
    assert!(e.contains("per-layer"), "{e}");
    let e = load_error(&meta(
        "attention.sliding_window_pattern",
        Value::Array(vec![Value::Bool(true); 4]),
    ));
    assert!(e.contains("per-layer array"), "{e}");
    let e = load_error(&meta("rope.freq_base_swa", Value::F32(1234.0)));
    assert!(e.contains("rope.freq_base_swa"), "{e}");
    // the same base is accepted (llama.cpp reads the key and uses it for the windowed layers)
    let bytes = common::tiny_gptoss_opts(1, &meta("rope.freq_base_swa", Value::F32(10000.0)));
    with_model(&bytes, |m| assert_eq!(m.hp.rope_base, 10000.0));
}

// covers S17e-R005
#[test]
fn the_window_pattern_defaults_to_every_other_layer_and_follows_the_numeric_key() {
    let bytes = common::tiny_gptoss_opts(1, &GptOssOpts::default());
    with_model(&bytes, |m| {
        // llama.cpp set_swa_pattern(2, dense_first = false): il % 2 < 1 is windowed
        assert_eq!(m.hp.swa, vec![true, false, true, false]);
    });
    for (n, want) in [
        (3u32, vec![true, true, false, true]),
        (1, vec![false; 4]),
        (0, vec![true; 4]),
        (4, vec![true, true, true, false]),
    ] {
        let bytes =
            common::tiny_gptoss_opts(1, &meta("attention.sliding_window_pattern", Value::U32(n)));
        with_model(&bytes, |m| assert_eq!(m.hp.swa, want, "pattern {n}"));
    }
}

// covers S17e-R004
#[test]
fn the_window_changes_the_logits_only_once_the_context_outgrows_it() {
    let tokens = &PROMPT[..9];
    let run = |window: u32| {
        let bytes =
            common::tiny_gptoss_opts(3, &meta("attention.sliding_window", Value::U32(window)));
        with_model(&bytes, |m| {
            let mut st = m.new_state();
            token_by_token(m, &mut st, tokens)
        })
    };
    let (w4, w9, w100) = (run(4), run(9), run(100));
    // a window at least as long as the context sees everything: 9 and 100 give the same bits
    assert_eq!(
        w9.iter().map(|r| bits(r)).collect::<Vec<_>>(),
        w100.iter().map(|r| bits(r)).collect::<Vec<_>>()
    );
    // positions 0..=3 fit inside a window of 4: identical; position 4 is the first that loses a cell
    for p in 0..4 {
        assert_eq!(bits(&w4[p]), bits(&w100[p]), "position {p}");
    }
    assert_ne!(
        bits(&w4[4]),
        bits(&w100[4]),
        "position 4 must see the window"
    );
}

// covers S17e-R004
#[test]
fn the_sink_joins_the_softmax_denominator_and_keeps_no_weight() {
    use strata_engine::ops::{softmax, softmax_with_sink};
    let scores = [0.3f32, -1.2, 2.0, 0.7, -0.4, 1.1, 0.0, 0.9, -2.5, 1.6, 0.2];
    // a sink far below every score takes no mass: the plain softmax
    let (mut a, mut b) = (scores, scores);
    softmax(&mut a);
    softmax_with_sink(&mut b, -1.0e9);
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-7, "{x} {y}");
    }
    // a sink at logit s adds exp(s - max) to the denominator: the weights sum to 1 - sink_weight
    for s in [-2.0f32, 0.0, 1.0, 3.5] {
        let mut w = scores;
        softmax_with_sink(&mut w, s);
        let max = scores.iter().copied().fold(f32::MIN, f32::max).max(s);
        let denom: f64 = scores
            .iter()
            .map(|&x| f64::from(x - max).exp())
            .sum::<f64>()
            + f64::from(s - max).exp();
        let sink_weight = f64::from(s - max).exp() / denom;
        let sum: f64 = w.iter().map(|&x| f64::from(x)).sum();
        assert!((sum - (1.0 - sink_weight)).abs() < 1e-6, "sink {s}: {sum}");
    }
    // a huge sink absorbs the row
    let mut w = scores;
    softmax_with_sink(&mut w, 80.0);
    assert!(w.iter().all(|&x| x < 1e-30));
}

// covers S17e-R008
#[test]
fn any_partition_into_chunks_is_bit_identical_to_token_by_token() {
    let bytes = common::tiny_gptoss_opts(21, &GptOssOpts::default());
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        let rows = token_by_token(m, &mut st, &PROMPT);
        for parts in [
            vec![1usize; PROMPT.len()],
            vec![2, 5, 4],
            vec![11],
            vec![3, 8],
        ] {
            let mut st = m.new_state();
            let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
            let want: Vec<u32> = rows.iter().flat_map(|r| bits(r)).collect();
            assert_eq!(bits(&all), want, "forward_batch_all over the whole prompt");
            let mut st = m.new_state();
            let mut at = 0;
            for n in &parts {
                let last = m.forward_batch(&mut st, &PROMPT[at..at + n]).unwrap();
                assert_eq!(bits(&last), bits(&rows[at + n - 1]), "chunks {parts:?}");
                at += n;
            }
            assert_eq!(st.pos as usize, PROMPT.len());
        }
    });
}

// covers S17e-R009
#[test]
fn checkpoint_restore_replays_bit_identically_and_a_rejected_token_changes_nothing() {
    let bytes = common::tiny_gptoss_opts(33, &GptOssOpts::default());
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

// covers S17e-R009
#[test]
fn every_kv_format_runs_finite_deterministic_and_chunk_invariant() {
    let bytes = common::tiny_gptoss_opts(8, &GptOssOpts::default());
    with_model(&bytes, |m| {
        for kv in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            let run = |chunks: &[usize]| {
                let mut st = m.new_state_with(kv);
                let mut at = 0;
                let mut last = Vec::new();
                for n in chunks {
                    last = m.forward_batch(&mut st, &PROMPT[at..at + n]).unwrap();
                    at += n;
                }
                bits(&last)
            };
            let a = run(&[11]);
            assert_eq!(a, run(&[11]), "{kv:?} deterministic");
            assert_eq!(a, run(&[4, 7]), "{kv:?} chunk invariant");
            assert!(
                f32::from_bits(a[0]).is_finite()
                    && a.iter().all(|b| f32::from_bits(*b).is_finite())
            );
        }
    });
}

// covers S17e-R006
#[test]
fn mxfp4_experts_load_run_and_stay_chunk_invariant() {
    let bytes = common::tiny_gptoss_opts(
        55,
        &GptOssOpts {
            mxfp4: true,
            ..GptOssOpts::default()
        },
    );
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        let rows = token_by_token(m, &mut st, &PROMPT);
        assert!(rows.iter().all(|r| r.iter().all(|v| v.is_finite())));
        let mut st = m.new_state();
        let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
        assert_eq!(
            bits(&all),
            rows.iter().flat_map(|r| bits(r)).collect::<Vec<_>>()
        );
    });
}

// covers S17e-R006
#[test]
fn the_selected_weights_are_a_softmax_over_the_selected_router_logits() {
    let bytes = common::tiny_gptoss_opts(6, &GptOssOpts::default());
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        let mut seen = Vec::new();
        m.forward_traced(&mut st, 5, &mut |il, sel, w| {
            seen.push((il, sel.to_vec(), w.to_vec()));
        })
        .unwrap();
        assert_eq!(seen.len(), 4, "one probe call per layer");
        for (il, sel, w) in &seen {
            assert_eq!(sel.len(), 2, "layer {il}");
            assert!(sel.iter().all(|&e| e < 8) && sel[0] != sel[1]);
            // softmax over two values: positive and summing to one (no renormalisation step, no scale)
            assert!(w.iter().all(|&x| x > 0.0 && x < 1.0), "{w:?}");
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6, "{w:?}");
            // selected in descending logit order, so the first weight is the larger one
            assert!(w[0] >= w[1], "{w:?}");
        }
    });
    // a scale on the selected weights multiplies them (and 1.0 means none)
    let scaled = common::tiny_gptoss_opts(6, &meta("expert_weights_scale", Value::F32(2.5)));
    with_model(&scaled, |m| {
        let mut st = m.new_state();
        let mut sum = 0.0;
        m.forward_traced(&mut st, 5, &mut |_, _, w| sum = w.iter().sum::<f32>())
            .unwrap();
        assert!((sum - 2.5).abs() < 1e-5, "{sum}");
    });
    let one = common::tiny_gptoss_opts(6, &meta("expert_weights_scale", Value::F32(1.0)));
    let none = common::tiny_gptoss_opts(6, &GptOssOpts::default());
    let run = |b: &[u8]| {
        with_model(b, |m| {
            let mut st = m.new_state();
            bits(&m.forward(&mut st, 5).unwrap())
        })
    };
    assert_eq!(run(&one), run(&none), "a scale of 1 is no scale");
}

// covers S17e-R006
#[test]
fn swiglu_oai_is_the_clamped_alpha_gated_product() {
    // x = min(gate, 7); y = clamp(up, -7, 7); out = x / (1 + exp(-1.702 x)) * (y + 1)
    let want = |g: f64, u: f64| {
        let x = g.min(7.0);
        let y = u.clamp(-7.0, 7.0);
        x / (1.0 + (-1.702 * x).exp()) * (y + 1.0)
    };
    for (g, u) in [
        (0.0f32, 0.0f32),
        (1.0, 1.0),
        (-3.0, 2.0),
        (6.9, -6.9),
        (50.0, 50.0),
        (50.0, -50.0),
        (-50.0, 0.5),
        (2.5, -1.0),
    ] {
        let got = f64::from(swiglu_oai(g, u));
        let w = want(f64::from(g), f64::from(u));
        assert!(
            (got - w).abs() <= 1e-5 * w.abs().max(1.0),
            "({g}, {u}): {got} vs {w}"
        );
    }
    // the gate side is not clamped below, the linear side is clamped both ways
    assert!(swiglu_oai(-50.0, 0.0).abs() < 1e-30);
    assert_eq!(swiglu_oai(3.0, 100.0), swiglu_oai(3.0, 7.0));
    assert_eq!(swiglu_oai(3.0, -100.0), swiglu_oai(3.0, -7.0));
    assert_eq!(swiglu_oai(100.0, 1.0), swiglu_oai(7.0, 1.0));
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    let bytes = common::tiny_gptoss_opts(5, &GptOssOpts::default());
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
    });
}

// covers S17e-R005
#[test]
fn a_chunk_longer_than_the_internal_chunk_is_bit_identical_to_token_by_token() {
    // 300 tokens cross the internal chunk of 128 rows twice, and the window of 4 positions slides many times; the MXFP4
    // model also runs the quantised expert path through `matmul`
    let toks: Vec<u32> = (0..300u32).map(|i| (i * 31 + 7) % N_VOCAB as u32).collect();
    for opts in [
        GptOssOpts::default(),
        GptOssOpts {
            mxfp4: true,
            ..GptOssOpts::default()
        },
    ] {
        let bytes = common::tiny_gptoss_opts(11, &opts);
        with_model(&bytes, |m| {
            let mut one = m.new_state();
            let want = token_by_token(m, &mut one, &toks);
            let mut st = m.new_state();
            let all = m.forward_batch_all(&mut st, &toks).unwrap();
            for (i, w) in want.iter().enumerate() {
                assert_eq!(
                    bits(&all[i * N_VOCAB..(i + 1) * N_VOCAB]),
                    bits(w),
                    "row {i} (mxfp4 {})",
                    opts.mxfp4
                );
            }
            // the states agree too: continuing from either gives the same logits
            let a = m.forward(&mut one, 3).unwrap();
            let b = m.forward(&mut st, 3).unwrap();
            assert_eq!(bits(&a), bits(&b));
        });
    }
}
