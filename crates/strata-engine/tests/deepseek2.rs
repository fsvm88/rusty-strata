//! DeepSeek V2/V3 (`deepseek2`, spec S17f) on a tiny random model: hyperparameters, tensor binding, unsupported features, the
//! routing rules (groups, bias, normalisation, scale), chunk invariance, checkpoint and restore, KV formats and the cache layout.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{Deepseek2Opts, N_VOCAB};
use strata_engine::attention::KvFormat;
use strata_engine::deepseek2::{Deepseek2, Gating};
use strata_engine::model::{LayerState, ModelError, SeqState};
use strata_engine::slotfile::{Slot, SlotError};
use strata_gguf::{GgufSet, Value};

const PROMPT: [u32; 11] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 30, 7];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn with_bytes<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("strata-ds2t-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

fn load_error(opts: &Deepseek2Opts) -> String {
    let bytes = common::tiny_deepseek2_opts(5, opts);
    with_bytes("err", &bytes, |set| match Deepseek2::load(set) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    })
}

fn meta(k: &str, v: Value) -> Deepseek2Opts {
    Deepseek2Opts {
        meta: vec![(k.to_owned(), v)],
        ..Deepseek2Opts::default()
    }
}

fn with_model<R>(bytes: &[u8], f: impl FnOnce(&Deepseek2) -> R) -> R {
    with_bytes("m", bytes, |set| f(&Deepseek2::load(set).unwrap()))
}

fn token_by_token(m: &Deepseek2, st: &mut SeqState, toks: &[u32]) -> Vec<Vec<f32>> {
    toks.iter().map(|&t| m.forward(st, t).unwrap()).collect()
}

// covers S17f-R001
#[test]
fn hyperparameters_load_for_both_routings() {
    let v2 = common::tiny_deepseek2_opts(1, &Deepseek2Opts::default());
    with_model(&v2, |m| {
        let hp = &m.hp;
        assert_eq!((hp.n_layer, hp.n_embd, hp.n_head), (4, 64, 4));
        assert_eq!(
            (hp.kv_lora, hp.q_lora, hp.nope, hp.rope, hp.v_dim),
            (24, 32, 16, 8, 16)
        );
        assert_eq!(
            (hp.n_dense_lead, hp.n_ff, hp.n_ff_exp, hp.n_expert_shared),
            (1, 48, 32, 1)
        );
        assert_eq!((hp.n_expert, hp.n_expert_used), (8, 2));
        assert_eq!(hp.gating, Gating::Softmax);
        assert!(!hp.expert_weights_norm);
        assert_eq!(hp.expert_weights_scale, 1.5);
        assert_eq!(hp.n_expert_groups, 0);
        assert_eq!(hp.k_dim(), 24);
    });
    let v3 = common::tiny_deepseek2_opts(
        1,
        &Deepseek2Opts {
            v3: true,
            ..Deepseek2Opts::default()
        },
    );
    with_model(&v3, |m| {
        let hp = &m.hp;
        assert_eq!(hp.gating, Gating::Sigmoid);
        assert!(hp.expert_weights_norm);
        assert_eq!((hp.n_expert_groups, hp.n_group_used), (4, 2));
    });
    let lite = common::tiny_deepseek2_opts(
        1,
        &Deepseek2Opts {
            lite: true,
            ..Deepseek2Opts::default()
        },
    );
    with_model(&lite, |m| {
        assert_eq!((m.hp.n_layer, m.hp.q_lora), (27, 0));
    });
}

// covers S17f-R001
#[test]
fn missing_keys_and_invalid_values_are_named_errors() {
    for key in [
        "block_count",
        "embedding_length",
        "attention.head_count",
        "rope.dimension_count",
        "attention.kv_lora_rank",
        "attention.layer_norm_rms_epsilon",
        "attention.q_lora_rank",
    ] {
        let e = load_error(&Deepseek2Opts {
            drop_meta: vec![format!("deepseek2.{key}")],
            ..Deepseek2Opts::default()
        });
        assert!(e.contains(&format!("deepseek2.{key}")), "{key}: {e}");
    }
    for key in ["attention.key_length_mla", "attention.value_length_mla"] {
        let e = load_error(&Deepseek2Opts {
            drop_meta: vec![format!("deepseek2.{key}")],
            ..Deepseek2Opts::default()
        });
        assert!(e.contains("MLA"), "{key}: {e}");
    }
    for (key, v, needle) in [
        ("attention.key_length_mla", Value::U32(8), "must exceed"),
        ("rope.dimension_count", Value::U32(7), "must be even"),
        (
            "leading_dense_block_count",
            Value::U32(9),
            "exceeds block_count",
        ),
        ("expert_used_count", Value::U32(9), "exceeds expert_count"),
        ("expert_shared_count", Value::U32(0), "shared expert"),
        ("expert_gating_func", Value::U32(3), "gating"),
        ("expert_gating_func", Value::U32(4), "gating"),
        (
            "attention.layer_norm_rms_epsilon",
            Value::F32(0.0),
            "epsilon",
        ),
    ] {
        let e = load_error(&meta(key, v));
        assert!(e.contains(needle), "{key}: {e}");
    }
    // groups: the count must divide the experts and the kept groups must be fewer than the groups
    for (g, used, needle) in [
        (3u32, 1u32, "multiple"),
        (4, 4, "in 1..expert_group_count"),
        (4, 0, "in 1.."),
    ] {
        let e = load_error(&Deepseek2Opts {
            meta: vec![
                ("expert_group_count".into(), Value::U32(g)),
                ("expert_group_used_count".into(), Value::U32(used)),
            ],
            ..Deepseek2Opts::default()
        });
        assert!(e.contains(needle), "groups {g}/{used}: {e}");
    }
    // hostile MLA widths used to overflow the per-head products in the validation itself (a panic in a debug build)
    let e = load_error(&Deepseek2Opts {
        meta: vec![
            ("attention.key_length_mla".into(), Value::U64(u64::MAX)),
            ("attention.value_length_mla".into(), Value::U64(u64::MAX)),
        ],
        ..Deepseek2Opts::default()
    });
    assert!(e.contains("overflows"), "MLA widths: {e}");
}

// covers S17f-R002
#[test]
fn tensor_missing_and_shape_errors_name_the_tensor() {
    for name in [
        "token_embd.weight",
        "output_norm.weight",
        "blk.1.attn_norm.weight",
        "blk.1.attn_q_a.weight",
        "blk.2.attn_q_a_norm.weight",
        "blk.0.attn_q_b.weight",
        "blk.3.attn_kv_a_mqa.weight",
        "blk.3.attn_kv_a_norm.weight",
        "blk.0.attn_k_b.weight",
        "blk.2.attn_v_b.weight",
        "blk.1.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_down.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.2.ffn_up_exps.weight",
        "blk.3.ffn_down_shexp.weight",
    ] {
        let e = load_error(&Deepseek2Opts {
            omit: vec![name.to_owned()],
            ..Deepseek2Opts::default()
        });
        assert!(e.contains(name), "{name}: {e}");
    }
    // the output matrix falls back to the input table (the reference's duplicated tensor)
    let bytes = common::tiny_deepseek2_opts(
        2,
        &Deepseek2Opts {
            omit: vec!["output.weight".into()],
            ..Deepseek2Opts::default()
        },
    );
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        assert!(m.forward(&mut st, 3).unwrap().iter().all(|v| v.is_finite()));
    });
}

// covers S17f-R003
#[test]
fn legacy_unsplit_kv_projection_gives_the_split_models_logits() {
    let toks = [3u32, 9, 1, 14, 6, 2, 11];
    let run = |legacy: bool| {
        let bytes = common::tiny_deepseek2_opts(
            12,
            &Deepseek2Opts {
                legacy_kv_b: legacy,
                ..Deepseek2Opts::default()
            },
        );
        with_model(&bytes, |m| {
            let mut st = m.new_state();
            token_by_token(m, &mut st, &toks)
        })
    };
    let (split, legacy) = (run(false), run(true));
    for (a, b) in split.iter().zip(&legacy) {
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-4, "legacy vs split worst difference {worst}");
    }
}

// covers S17f-R003
#[test]
fn unsupported_features_are_refused_not_ignored() {
    for name in [
        "blk.2.ffn_gate_up_exps.weight",
        "blk.1.ffn_gate_inp.bias",
        "blk.0.attn_q.bias",
        "blk.0.rope_freqs.weight",
        "blk.3.ffn_up_exps.scale",
        "blk.4.nextn.eh_proj.weight",
    ] {
        let e = load_error(&Deepseek2Opts {
            extra: vec![(name.to_owned(), vec![4])],
            ..Deepseek2Opts::default()
        });
        assert!(e.contains("unsupported"), "{name}: {e}");
    }
    let e = load_error(&meta(
        "expert_feed_forward_length",
        Value::Array(vec![Value::U32(32); 4]),
    ));
    assert!(e.contains("per-layer"), "{e}");
    // a file that mixes the plain and the low-rank query across layers
    let e = load_error(&Deepseek2Opts {
        extra: vec![("blk.2.attn_q.weight".into(), vec![64, 96])],
        omit: vec!["blk.2.attn_q_a.weight".into()],
        ..Deepseek2Opts::default()
    });
    assert!(e.contains("mixes"), "{e}");
}

// covers S17f-R006
#[test]
fn routing_keeps_to_the_best_groups_and_the_weights_follow_the_documented_rules() {
    // V3: sigmoid probabilities, normalised to sum to 1 then scaled by 2.5; the two selected experts lie in the kept groups
    let v3 = common::tiny_deepseek2_opts(
        6,
        &Deepseek2Opts {
            v3: true,
            ..Deepseek2Opts::default()
        },
    );
    with_model(&v3, |m| {
        let mut st = m.new_state();
        let mut seen = Vec::new();
        for &t in &PROMPT[..6] {
            m.forward_traced(&mut st, t, &mut |il, sel, w| {
                seen.push((il, sel.to_vec(), w.to_vec()));
            })
            .unwrap();
        }
        // layer 0 is dense: three MoE layers per token
        assert_eq!(seen.len(), 6 * 3);
        assert!(seen.iter().all(|(il, _, _)| (1..4).contains(il)));
        for (il, sel, w) in &seen {
            assert_eq!(sel.len(), 2);
            assert_ne!(sel[0], sel[1], "layer {il}");
            // normalised weights times the scale: they sum to the scale
            assert!((w.iter().sum::<f32>() - 2.5).abs() < 1e-5, "{w:?}");
            // two groups kept of four, each of two experts: the selection spans at most two groups
            let groups: std::collections::BTreeSet<usize> = sel.iter().map(|e| e / 2).collect();
            assert!(groups.len() <= 2, "{sel:?}");
        }
    });
    // V2: softmax probabilities, not normalised, scaled by 1.5: the weights sum to 1.5 times the selected mass (< 1.5)
    let v2 = common::tiny_deepseek2_opts(6, &Deepseek2Opts::default());
    with_model(&v2, |m| {
        let mut st = m.new_state();
        let mut sums = Vec::new();
        m.forward_traced(&mut st, 5, &mut |_, _, w| sums.push(w.iter().sum::<f32>()))
            .unwrap();
        assert_eq!(sums.len(), 3);
        assert!(sums.iter().all(|&s| s > 0.0 && s < 1.5), "{sums:?}");
    });
}

// covers S17f-R004
#[test]
fn the_cache_holds_one_latent_row_per_position_on_the_key_side_only() {
    let bytes = common::tiny_deepseek2_opts(4, &Deepseek2Opts::default());
    with_model(&bytes, |m| {
        let mut st = m.new_state();
        token_by_token(m, &mut st, &PROMPT[..5]);
        for l in &st.layers {
            let LayerState::Attn(c) = l else { panic!() };
            // one row of latent (24) + rotated k_pe (8) per position, one head; the value side holds nothing
            assert_eq!(c.k.len(), 5 * (24 + 8));
            assert_eq!(c.v.len(), 0);
        }
    });
}

// covers S17f-R008
// covers S17g-R005
#[test]
fn any_prefill_block_size_gives_the_same_bits() {
    let variants = [
        Deepseek2Opts::default(),
        Deepseek2Opts {
            lite: true,
            ..Deepseek2Opts::default()
        },
        Deepseek2Opts {
            v3: true,
            ..Deepseek2Opts::default()
        },
        // the indexer keeps 3 positions: the selection works across block boundaries
        Deepseek2Opts {
            dsa: true,
            ..Deepseek2Opts::default()
        },
        Deepseek2Opts {
            legacy_kv_b: true,
            ..Deepseek2Opts::default()
        },
    ];
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for (vi, opts) in variants.iter().enumerate() {
        let bytes = common::tiny_deepseek2_opts(21, opts);
        with_bytes("blk", &bytes, |set| {
            let reference: Vec<u32> = {
                let m = Deepseek2::load(set).unwrap();
                let mut st = m.new_state();
                token_by_token(&m, &mut st, &toks)
                    .iter()
                    .flat_map(|r| bits(r))
                    .collect()
            };
            for rows in [1usize, 7, 16, 256] {
                let mut m = Deepseek2::load(set).unwrap();
                m.set_prefill_rows(rows);
                let mut st = m.new_state();
                let got = m.forward_batch_all(&mut st, &toks).unwrap();
                assert_eq!(bits(&got), reference, "variant {vi}, block of {rows} rows");
            }
        });
    }
}

#[test]
fn any_partition_into_chunks_is_bit_identical_to_token_by_token() {
    for v3 in [false, true] {
        let bytes = common::tiny_deepseek2_opts(
            21,
            &Deepseek2Opts {
                v3,
                ..Deepseek2Opts::default()
            },
        );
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
}

// covers S17f-R009
#[test]
fn checkpoint_restore_replays_bit_identically_and_a_rejected_token_changes_nothing() {
    let bytes = common::tiny_deepseek2_opts(33, &Deepseek2Opts::default());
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

// covers S17f-R009
#[test]
fn every_kv_format_runs_finite_deterministic_and_chunk_invariant() {
    let bytes = common::tiny_deepseek2_opts(8, &Deepseek2Opts::default());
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
            assert!(a.iter().all(|b| f32::from_bits(*b).is_finite()));
        }
    });
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    let bytes = common::tiny_deepseek2_opts(5, &Deepseek2Opts::default());
    with_model(&bytes, |m| {
        let _ = strata_engine::phases::take();
        let mut st = m.new_state();
        assert!(m.forward_batch(&mut st, &[N_VOCAB as u32]).is_err());
        assert_eq!(strata_engine::phases::take(), [0.0; 3]);
        m.forward_batch(&mut st, &PROMPT).unwrap();
        let [embed, layers, head] = strata_engine::phases::take();
        assert!(
            embed > 0.0 && layers > 0.0 && head > 0.0,
            "{embed} {layers} {head}"
        );
    });
}

// ---- V3.2 (`deepseek32`, spec S17g) ----

fn dsa(extra: Deepseek2Opts) -> Deepseek2Opts {
    Deepseek2Opts { dsa: true, ..extra }
}

// covers S17g-R001
#[test]
fn v32_hyperparameters_and_routing_load() {
    let bytes = common::tiny_deepseek2_opts(1, &dsa(Deepseek2Opts::default()));
    with_model(&bytes, |m| {
        let ix = m.hp.indexer.expect("a deepseek32 model has an indexer");
        assert_eq!((ix.n_head, ix.head_dim, ix.top_k), (2, 64, 3));
        // V3.2 routes like V3 minus the groups (llama.cpp does not read them for it)
        assert_eq!(m.hp.gating, Gating::Sigmoid);
        assert_eq!((m.hp.n_expert_groups, m.hp.n_group_used), (0, 0));
    });
    // group keys in the file are ignored, as in llama.cpp's deepseek32 loader
    let with_groups = common::tiny_deepseek2_opts(
        1,
        &dsa(Deepseek2Opts {
            meta: vec![
                ("expert_group_count".into(), Value::U32(4)),
                ("expert_group_used_count".into(), Value::U32(2)),
            ],
            ..Deepseek2Opts::default()
        }),
    );
    with_model(&with_groups, |m| assert_eq!(m.hp.n_expert_groups, 0));
    // V2/V3 files have no indexer
    let v3 = common::tiny_deepseek2_opts(
        1,
        &Deepseek2Opts {
            v3: true,
            ..Deepseek2Opts::default()
        },
    );
    with_model(&v3, |m| assert!(m.hp.indexer.is_none()));
}

// covers S17g-R001
// covers S17g-R002
#[test]
fn v32_missing_indexer_keys_and_tensors_are_named_errors() {
    for key in [
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
    ] {
        let e = load_error(&dsa(Deepseek2Opts {
            drop_meta: vec![format!("deepseek32.{key}")],
            ..Deepseek2Opts::default()
        }));
        assert!(e.contains(&format!("deepseek32.{key}")), "{key}: {e}");
    }
    for t in [
        "indexer.k_norm.weight",
        "indexer.k_norm.bias",
        "indexer.proj.weight",
        "indexer.attn_k.weight",
        "indexer.attn_q_b.weight",
    ] {
        let e = load_error(&dsa(Deepseek2Opts {
            omit: vec![format!("blk.2.{t}")],
            ..Deepseek2Opts::default()
        }));
        assert!(e.contains(&format!("blk.2.{t}")), "{t}: {e}");
    }
    for (key, v, needle) in [
        ("attention.indexer.top_k", Value::U32(0), "positive"),
        ("attention.indexer.key_length", Value::U32(4), "below"),
    ] {
        let e = load_error(&dsa(meta(key, v)));
        assert!(e.contains(needle), "{key}: {e}");
    }
}

// covers S17g-R003
#[test]
fn v32_cache_rows_carry_the_indexer_key_after_latent_and_rope_key() {
    let bytes = common::tiny_deepseek2_opts(2, &dsa(Deepseek2Opts::default()));
    with_model(&bytes, |m| {
        let mut st = m.new_state_with(KvFormat::F32);
        token_by_token(m, &mut st, &PROMPT[..5]);
        for l in &st.layers {
            let LayerState::Attn(c) = l else {
                panic!("attention cache")
            };
            // kv_lora 24 + rope 8 + indexer head 64, per position, key side only
            assert_eq!(c.k.len(), 5 * (24 + 8 + 64));
            assert_eq!(c.v.len(), 0);
        }
    });
}

// covers S17g-R004
#[test]
fn v32_chunk_checkpoint_and_restore_are_exact() {
    let bytes = common::tiny_deepseek2_opts(3, &dsa(Deepseek2Opts::default()));
    with_model(&bytes, |m| {
        let mut a = m.new_state_with(KvFormat::F32);
        let rows = token_by_token(m, &mut a, &PROMPT);
        let mut b = m.new_state_with(KvFormat::F32);
        let last = m.forward_batch(&mut b, &PROMPT).unwrap();
        assert_eq!(bits(&last), bits(rows.last().unwrap()));
        // restore to after 6 tokens and run the rest again: the same logits (the indexer keys roll back with the rows)
        let mut c = m.new_state_with(KvFormat::F32);
        token_by_token(m, &mut c, &PROMPT[..6]);
        let ck = c.checkpoint();
        let first = token_by_token(m, &mut c, &PROMPT[6..]);
        c.restore(&ck);
        let again = token_by_token(m, &mut c, &PROMPT[6..]);
        for (x, y) in first.iter().zip(&again) {
            assert_eq!(bits(x), bits(y));
        }
    });
}

// covers S17g-R005
#[test]
fn v32_reads_only_the_best_positions_once_the_context_exceeds_top_k() {
    // with top_k raised above the context the indexer is inert: the logits equal those of a model whose top_k is far larger
    let tight = common::tiny_deepseek2_opts(4, &dsa(Deepseek2Opts::default()));
    let wide =
        common::tiny_deepseek2_opts(4, &dsa(meta("attention.indexer.top_k", Value::U32(64))));
    let run = |bytes: &[u8], n: usize| {
        with_model(bytes, |m| {
            let mut st = m.new_state_with(KvFormat::F32);
            bits(token_by_token(m, &mut st, &PROMPT[..n]).last().unwrap())
        })
    };
    // up to top_k = 3 positions both read everything
    assert_eq!(run(&tight, 3), run(&wide, 3));
    // past it the sparse model reads fewer positions and differs
    assert_ne!(run(&tight, 8), run(&wide, 8));
}

// covers S17f-R012
// covers S17g-R006
#[test]
fn session_files_restore_mla_state_bit_exactly_and_refuse_a_wrong_shape() {
    for (name, opts) in [
        (
            "v3",
            Deepseek2Opts {
                v3: true,
                ..Deepseek2Opts::default()
            },
        ),
        ("v32", dsa(Deepseek2Opts::default())),
    ] {
        let bytes = common::tiny_deepseek2_opts(8, &opts);
        with_model(&bytes, |m| {
            let toks = &PROMPT[..];
            let mut st = m.new_state_with(KvFormat::F32);
            let logits = m.forward_batch(&mut st, &toks[..8]).unwrap();
            let file = Slot::encode_deepseek2("id", &toks[..8], &st, &logits);
            let mut back = Slot::decode(&file, "id")
                .unwrap()
                .into_deepseek2(m)
                .unwrap();
            for &t in &toks[8..] {
                let a = m.forward(&mut st, t).unwrap();
                let b = m.forward(&mut back, t).unwrap();
                assert_eq!(bits(&a), bits(&b), "{name}");
            }
            // 8 key rows of the right width were saved; claiming 9 positions makes the rows the wrong size
            let mut s9 = m.new_state_with(KvFormat::F32);
            m.forward_batch(&mut s9, &toks[..8]).unwrap();
            s9.pos = 9;
            let file = Slot::encode_deepseek2("id", &toks[..9], &s9, &logits);
            assert!(
                matches!(
                    Slot::decode(&file, "id").unwrap().into_deepseek2(m),
                    Err(SlotError::Mismatch(_))
                ),
                "{name}"
            );
        });
    }
    // a V3 file cannot be bound to a V3.2 model: the key rows have another width
    let v3 = common::tiny_deepseek2_opts(
        8,
        &Deepseek2Opts {
            v3: true,
            ..Deepseek2Opts::default()
        },
    );
    let file = with_model(&v3, |m| {
        let mut st = m.new_state_with(KvFormat::F32);
        let l = m.forward_batch(&mut st, &PROMPT[..4]).unwrap();
        Slot::encode_deepseek2("id", &PROMPT[..4], &st, &l)
    });
    let v32 = common::tiny_deepseek2_opts(8, &dsa(Deepseek2Opts::default()));
    with_model(&v32, |m| {
        assert!(matches!(
            Slot::decode(&file, "id").unwrap().into_deepseek2(m),
            Err(SlotError::Mismatch(_))
        ));
    });
}
