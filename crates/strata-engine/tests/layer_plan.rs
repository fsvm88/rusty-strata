//! The per-layer plan of each loaded model (spec S17-R002, pass 6) agrees with the tensors of the file it was read from.
//! Every expected kind here is derived from tensor names in the GGUF, not from the model's own fields, so the plan is
//! checked against the file rather than against itself. Covers S17-R002.
#![allow(missing_docs)]
use strata_testkit as common;

use std::path::PathBuf;

use strata_engine::layer_plan::{Ffn, LayerKind, LayerPlan, Mixer, Residual};
use strata_engine::mixtral::Mixtral;
use strata_engine::model::Qwen35Moe;
use strata_engine::model4::Qwen4Exp;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

/// Writes `bytes` to a temp file (removed by the caller).
fn write(tag: &str, bytes: &[u8]) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "strata-layerplan-{tag}-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, bytes).unwrap();
    p
}

fn has(set: &GgufSet, name: &str) -> bool {
    set.tensor_info(name).is_some()
}

fn n_layer(set: &GgufSet, arch: &str) -> usize {
    set.get_u64(&format!("{arch}.block_count")).unwrap() as usize
}

/// Checks the mixer kind of every layer against the file: softmax attention iff `blk.N.attn_q.weight` is present.
fn attention_flags(set: &GgufSet, n: usize) -> Vec<bool> {
    (0..n)
        .map(|il| has(set, &format!("blk.{il}.attn_q.weight")))
        .collect()
}

fn kinds(plan: &LayerPlan) -> Vec<&LayerKind> {
    plan.layers.iter().collect()
}

#[test]
fn qwen35moe_plan_matches_the_file() {
    let p = common::tiny_model_file("lp35", 1, false);
    let set = GgufSet::open(&p).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let plan = m.layer_plan();
    let n = n_layer(&set, "qwen35moe");
    assert_eq!(plan.layers.len(), n);
    let attn = attention_flags(&set, n);
    assert!(
        attn.iter().any(|&a| a) && attn.iter().any(|&a| !a),
        "fixture must mix both mixers"
    );
    assert_eq!(plan.attention_layers(), attn.iter().filter(|&&a| a).count());
    for (il, k) in kinds(&plan).into_iter().enumerate() {
        let mixer = if attn[il] {
            Mixer::Attention {
                gated: true,
                qk_norm: true,
                bias: false,
                sparse: false,
            }
        } else {
            Mixer::Linear { silu_out: true }
        };
        assert_eq!(k.mixer, mixer, "layer {il}");
        assert_eq!(k.residual, Residual::Plain, "layer {il}");
        assert!(
            has(&set, &format!("blk.{il}.ffn_gate_shexp.weight")),
            "layer {il} has a shared expert"
        );
        assert_eq!(
            k.ffn,
            Ffn {
                shared_expert: true,
                shared_gate: true,
                dense: false,
            },
            "layer {il}"
        );
        assert!(!k.ple, "layer {il}");
    }
    std::fs::remove_file(p).ok();
}

#[test]
fn qwen4exp_plan_matches_the_file() {
    for (tag, bytes, ple_at, sparse_at) in [
        ("lp4p", common::tiny_qwen4_bytes(1), None, None),
        ("lp4l", common::tiny_qwen4_ple_bytes(1), Some(1usize), None),
        ("lp4q", common::tiny_qwen4_qsa_bytes(1), None, Some(3usize)),
    ] {
        let p = write(tag, &bytes);
        let set = GgufSet::open(&p).unwrap();
        let m = Qwen4Exp::load(&set).unwrap();
        let plan = m.layer_plan();
        let n = n_layer(&set, "qwen4exp");
        assert_eq!(plan.layers.len(), n, "{tag}");
        let attn = attention_flags(&set, n);
        assert_eq!(
            plan.attention_layers(),
            attn.iter().filter(|&&a| a).count(),
            "{tag}"
        );
        for (il, k) in kinds(&plan).into_iter().enumerate() {
            let sparse = has(&set, &format!("blk.{il}.indexer.q_proj.weight"));
            assert_eq!(
                sparse,
                sparse_at == Some(il),
                "{tag}: indexer tensors on layer {il}"
            );
            let ple = has(&set, &format!("blk.{il}.ple_key.weight"));
            assert_eq!(ple, ple_at == Some(il), "{tag}: PLE tensors on layer {il}");
            let mixer = if attn[il] {
                Mixer::Attention {
                    gated: true,
                    qk_norm: true,
                    bias: false,
                    sparse,
                }
            } else {
                Mixer::Linear { silu_out: false }
            };
            assert_eq!(k.mixer, mixer, "{tag}: layer {il}");
            assert_eq!(k.residual, Residual::HyperConnection, "{tag}: layer {il}");
            assert!(
                has(&set, &format!("blk.{il}.ffn_gate_shexp.weight")),
                "{tag}: layer {il}"
            );
            assert!(k.ffn.shared_expert, "{tag}: layer {il}");
            assert!(k.ffn.shared_gate, "{tag}: layer {il}");
            assert_eq!(k.ple, ple, "{tag}: layer {il}");
        }
        std::fs::remove_file(p).ok();
    }
}

#[test]
fn qwen3moe_plan_matches_the_file() {
    for quant in [false, true] {
        let bytes = common::tiny_qwen3moe_opts(
            1,
            &common::Qwen3Opts {
                quantised: quant,
                ..Default::default()
            },
        );
        let p = write("lp3", &bytes);
        let set = GgufSet::open(&p).unwrap();
        let m = Qwen3Moe::load(&set).unwrap();
        let plan = m.layer_plan();
        let n = n_layer(&set, "qwen3moe");
        assert_eq!(plan.layers.len(), n);
        assert_eq!(plan.attention_layers(), n);
        for (il, k) in kinds(&plan).into_iter().enumerate() {
            assert!(
                has(&set, &format!("blk.{il}.attn_q_norm.weight")),
                "layer {il}"
            );
            assert_eq!(
                k.mixer,
                Mixer::Attention {
                    gated: false,
                    qk_norm: true,
                    bias: false,
                    sparse: false
                },
                "layer {il}"
            );
            assert!(
                !has(&set, &format!("blk.{il}.ffn_gate_shexp.weight")),
                "layer {il}"
            );
            assert_eq!(
                k.ffn,
                Ffn {
                    shared_expert: false,
                    shared_gate: false,
                    dense: false,
                },
                "layer {il}"
            );
            assert_eq!(k.residual, Residual::Plain, "layer {il}");
            assert!(!k.ple, "layer {il}");
        }
        std::fs::remove_file(p).ok();
    }
}

#[test]
fn qwen2moe_plan_matches_the_file() {
    for quant in [false, true] {
        let bytes = common::tiny_qwen2moe_opts(
            1,
            &common::Qwen2Opts {
                quantised: quant,
                ..Default::default()
            },
        );
        let p = write("lp2", &bytes);
        let set = GgufSet::open(&p).unwrap();
        let m = Qwen2Moe::load(&set).unwrap();
        let plan = m.layer_plan();
        let n = n_layer(&set, "qwen2moe");
        assert_eq!(plan.layers.len(), n);
        assert_eq!(plan.attention_layers(), n);
        for (il, k) in kinds(&plan).into_iter().enumerate() {
            let bias = has(&set, &format!("blk.{il}.attn_q.bias"));
            assert_eq!(
                k.mixer,
                Mixer::Attention {
                    gated: false,
                    qk_norm: false,
                    bias,
                    sparse: false
                },
                "layer {il}"
            );
            assert!(
                !has(&set, &format!("blk.{il}.attn_q_norm.weight")),
                "layer {il}"
            );
            assert!(
                has(&set, &format!("blk.{il}.ffn_gate_shexp.weight")),
                "layer {il}"
            );
            assert_eq!(
                k.ffn,
                Ffn {
                    shared_expert: true,
                    shared_gate: true,
                    dense: false,
                },
                "layer {il}"
            );
            assert_eq!(k.residual, Residual::Plain, "layer {il}");
            assert!(!k.ple, "layer {il}");
        }
        std::fs::remove_file(p).ok();
    }
}

#[test]
fn mixtral_plan_matches_the_file() {
    for quant in [false, true] {
        let bytes = common::tiny_mixtral_opts(
            1,
            &common::MixtralOpts {
                quantised: quant,
                ..Default::default()
            },
        );
        let p = write("lpmx", &bytes);
        let set = GgufSet::open(&p).unwrap();
        let m = Mixtral::load(&set).unwrap();
        let plan = m.layer_plan();
        let n = n_layer(&set, "llama");
        assert_eq!(plan.layers.len(), n);
        assert_eq!(plan.attention_layers(), n);
        for (il, k) in kinds(&plan).into_iter().enumerate() {
            let bias = has(&set, &format!("blk.{il}.attn_q.bias"));
            assert_eq!(
                k.mixer,
                Mixer::Attention {
                    gated: false,
                    qk_norm: false,
                    bias,
                    sparse: false
                },
                "layer {il}"
            );
            assert!(
                !has(&set, &format!("blk.{il}.attn_q_norm.weight")),
                "layer {il}"
            );
            assert!(
                !has(&set, &format!("blk.{il}.ffn_gate_shexp.weight")),
                "layer {il}"
            );
            assert_eq!(
                k.ffn,
                Ffn {
                    shared_expert: false,
                    shared_gate: false,
                    dense: false,
                },
                "layer {il}"
            );
            assert_eq!(k.residual, Residual::Plain, "layer {il}");
            assert!(!k.ple, "layer {il}");
        }
        std::fs::remove_file(p).ok();
    }
}
