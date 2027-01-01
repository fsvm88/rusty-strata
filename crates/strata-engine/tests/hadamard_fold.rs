//! Hadamard-folded weights (Ternary Bonsai, spec S17-R009, queue item Q6): a tiny dense `qwen35` whose weights are folded
//! offline (`W_f = W * D * H`, the delta net's output projection with its value heads permuted to grouped order, the
//! embedding table in the latent basis) must reproduce the unfolded model's logits, since the runtime applies the matching
//! transform to the activations. Also: the registry refuses folded files for every other architecture, and malformed
//! metadata is a named error.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use common::tiny_qwen35_dense_parts;
use strata_engine::arch::{Arch, ArchError};
use strata_engine::attention::KvFormat;
use strata_engine::hadamard::Hadamard;
use strata_engine::model::Qwen35Moe;
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, GgufSet, Value};

const BLOCK: u32 = 32;
const WIDTHS: [usize; 2] = [64, 96];
const TOKENS: [u32; 6] = [5, 17, 3, 90, 41, 8];

/// Deterministic +1/-1 signs for the two input widths of the tiny model (64: hidden, attention and delta-net value widths;
/// 96: the dense FFN width).
fn sign_values() -> Vec<i32> {
    let mut v = Vec::new();
    for w in WIDTHS {
        for i in 0..w {
            v.push(if (i * 7 + w) % 3 == 0 { -1 } else { 1 });
        }
    }
    v
}

fn weight_names() -> Vec<String> {
    let mut names = vec!["output.weight".to_owned()];
    for il in 0..4 {
        for k in [
            "attn_qkv",
            "attn_gate",
            "ssm_out",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            names.push(format!("blk.{il}.{k}.weight"));
        }
    }
    names
}

fn prism_meta(weights: &[String]) -> Vec<(&'static str, Value)> {
    vec![
        ("prism.hadamard.version", Value::U32(1)),
        ("prism.hadamard.block_size", Value::U32(BLOCK)),
        (
            "prism.hadamard.transform",
            Value::Str("normalized-sylvester-walsh-hadamard".into()),
        ),
        (
            "prism.hadamard.axis",
            Value::Str("input-last-dimension".into()),
        ),
        ("prism.hadamard.sign_mode", Value::Str("explicit".into())),
        (
            "prism.hadamard.weight_names",
            Value::Array(weights.iter().map(|n| Value::Str(n.clone())).collect()),
        ),
        (
            "prism.hadamard.sign_widths",
            Value::Array(WIDTHS.iter().map(|&w| Value::I32(w as i32)).collect()),
        ),
        (
            "prism.hadamard.sign_values",
            Value::Array(sign_values().into_iter().map(Value::I32).collect()),
        ),
        (
            "prism.hadamard.inverse_weight_names",
            Value::Array(vec![Value::Str("token_embd.weight".into())]),
        ),
        ("prism.hadamard.gdn_v_grouped", Value::Bool(true)),
    ]
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn logits(set: &GgufSet) -> Vec<f32> {
    let m = Qwen35Moe::load(set).unwrap();
    let mut st = m.new_state_with(KvFormat::F32);
    m.forward_batch_all(&mut st, &TOKENS).unwrap()
}

/// The folded twin of the tiny dense model of `seed`: same metadata plus `prism.hadamard.*`, the listed weights folded, the
/// embedding table latent. With `flip_a_sign`, the metadata then claims one sign of width 64 the other way (a model that is
/// folded with different signs than it declares).
fn folded_bytes(seed: u64, flip_a_sign: bool) -> Vec<u8> {
    let weights = weight_names();
    let meta_extra = prism_meta(&weights);
    // the transforms come from a parse of the metadata alone (the tensors of this first file are not folded)
    let (meta, ts) = tiny_qwen35_dense_parts(seed, &meta_extra);
    let probe = write_gguf(&meta, &ts, 32);
    let mut out: Vec<TensorSpec> = Vec::new();
    with_bytes(&probe, |set| {
        let h = Hadamard::from_gguf(set).unwrap().expect("folded");
        let gdn = Some((4usize, 2usize)); // the tiny model: 4 value heads, 2 key groups
        for t in &ts {
            let width = t.dims[0] as usize;
            let data = if t.name == "token_embd.weight" {
                f32s(&t.data)
                    .chunks(width)
                    .flat_map(|r| h.latent_row(r))
                    .flat_map(f32::to_le_bytes)
                    .collect()
            } else if let Some(tx) = h.input_for(&t.name, width, gdn).unwrap() {
                assert_eq!(t.ty, GgmlType::F32);
                f32s(&t.data)
                    .chunks(width)
                    .flat_map(|r| tx.apply(r))
                    .flat_map(f32::to_le_bytes)
                    .collect()
            } else {
                t.data.clone()
            };
            out.push(TensorSpec {
                name: t.name.clone(),
                dims: t.dims.clone(),
                ty: t.ty,
                data,
            });
        }
    });
    let mut meta = meta;
    if flip_a_sign {
        for (k, v) in &mut meta {
            if k == "prism.hadamard.sign_values"
                && let Value::Array(a) = v
            {
                a[0] = Value::I32(-match a[0] {
                    Value::I32(x) => x,
                    _ => unreachable!(),
                });
            }
        }
    }
    write_gguf(&meta, &out, 32)
}

fn worst_relative(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len());
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs()));
    want.iter()
        .zip(got)
        .fold(0f32, |a, (x, y)| a.max((x - y).abs()))
        / scale
}

// covers S17-R009
#[test]
fn a_folded_model_reproduces_the_unfolded_logits() {
    let (meta, ts) = tiny_qwen35_dense_parts(11, &[]);
    let want = with_bytes(&write_gguf(&meta, &ts, 32), logits);
    let got = with_bytes(&folded_bytes(11, false), logits);
    let worst = worst_relative(&want, &got);
    assert!(
        worst < 2e-4,
        "folded vs plain: worst relative difference {worst}"
    );
    // negative control: the same stored weights with one declared sign flipped are a different model
    let off = with_bytes(&folded_bytes(11, true), logits);
    assert!(
        worst_relative(&want, &off) > 1e-2,
        "a wrong sign must change the logits"
    );
}

// covers S17-R009
#[test]
fn the_metadata_is_checked() {
    let weights = weight_names();
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "prism.hadamard.version",
            Value::U32(9),
            "unsupported version",
        ),
        ("prism.hadamard.block_size", Value::U32(48), "power of two"),
        (
            "prism.hadamard.transform",
            Value::Str("other".into()),
            "unsupported transform",
        ),
        (
            "prism.hadamard.axis",
            Value::Str("rows".into()),
            "unsupported axis",
        ),
        (
            "prism.hadamard.sign_mode",
            Value::Str("random".into()),
            "unsupported sign_mode",
        ),
    ];
    for (key, value, want) in cases {
        let mut extra = prism_meta(&weights);
        extra.retain(|(k, _)| *k != key);
        extra.push((key, value));
        let (meta, ts) = tiny_qwen35_dense_parts(11, &extra);
        with_bytes(&write_gguf(&meta, &ts, 32), |set| {
            let e = Hadamard::from_gguf(set).unwrap_err().to_string();
            assert!(e.contains(want), "{key}: {e}");
        });
    }
}

// covers S17-R009
#[test]
fn the_registry_admits_a_folded_qwen35_and_refuses_every_other_family() {
    let folded = folded_bytes(11, false);
    with_bytes(&folded, |set| {
        assert_eq!(Arch::from_gguf(set).unwrap(), Arch::Qwen35);
    });
    // a qwen3moe file that declares folded weights is not loaded as if it were plain
    let extra: Vec<(String, Value)> = prism_meta(&weight_names())
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    let other = common::tiny_qwen3moe_opts(
        5,
        &common::Qwen3Opts {
            meta: extra,
            ..common::Qwen3Opts::default()
        },
    );
    with_bytes(&other, |set| {
        assert_eq!(
            Arch::from_gguf(set).unwrap_err(),
            ArchError::HadamardFolded("qwen3moe".into())
        );
    });
}

// covers S17-R009 (the parsed-table cache must tell the weight list from the inverse list)
#[test]
fn two_files_with_the_same_names_in_different_roles_do_not_share_a_table() {
    let meta = |weights: &[&str], inverse: &[&str]| -> Vec<(&'static str, Value)> {
        let mut m = vec![
            ("prism.hadamard.version", Value::U32(1)),
            ("prism.hadamard.block_size", Value::U32(32)),
            (
                "prism.hadamard.transform",
                Value::Str("normalized-sylvester-walsh-hadamard".into()),
            ),
            (
                "prism.hadamard.axis",
                Value::Str("input-last-dimension".into()),
            ),
            ("prism.hadamard.sign_mode", Value::Str("identity".into())),
            (
                "prism.hadamard.weight_names",
                Value::Array(weights.iter().map(|n| Value::Str((*n).into())).collect()),
            ),
        ];
        if !inverse.is_empty() {
            m.push((
                "prism.hadamard.inverse_weight_names",
                Value::Array(inverse.iter().map(|n| Value::Str((*n).into())).collect()),
            ));
        }
        m
    };
    let (w0, w1) = ("blk.0.attn_q.weight", "blk.1.attn_q.weight");
    // the same two names: one file folds both as inputs, the other keeps the second in the latent embedding role
    let (in_a, in_b) = (meta(&[w0], &[w1]), meta(&[w0, w1], &[]));
    let (a, ta) = tiny_qwen35_dense_parts(11, &in_a);
    let (b, tb) = tiny_qwen35_dense_parts(11, &in_b);
    with_bytes(&write_gguf(&a, &ta, 32), |set| {
        let ha = Hadamard::from_gguf(set).unwrap().unwrap();
        assert!(
            ha.input_for(w1, 64, None).unwrap().is_none(),
            "file A keeps {w1} out of the input transforms"
        );
        assert!(ha.row_for(w1, 64).unwrap().is_some());
        with_bytes(&write_gguf(&b, &tb, 32), |set| {
            let hb = Hadamard::from_gguf(set).unwrap().unwrap();
            assert!(
                hb.input_for(w1, 64, None).unwrap().is_some(),
                "file B folds {w1} as an input transform"
            );
            assert!(
                hb.row_for(w1, 64).unwrap().is_none(),
                "file B does not keep {w1} in the latent embedding role"
            );
        });
    });
}

// covers S17-R009 (a llama MoE file is resolved on its own path and must not skip the refusal)
#[test]
fn the_registry_refuses_a_folded_llama_moe() {
    let mut meta: Vec<(String, Value)> = prism_meta(&weight_names())
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    meta.push(("general.architecture".into(), Value::Str("llama".into())));
    meta.push(("llama.expert_count".into(), Value::U32(8)));
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    with_bytes(&write_gguf(&meta, &[], 32), |set| {
        assert_eq!(
            Arch::from_gguf(set).unwrap_err(),
            ArchError::HadamardFolded("llama".into())
        );
    });
}
