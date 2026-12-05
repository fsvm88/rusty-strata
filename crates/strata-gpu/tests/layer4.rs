//! One full qwen4exp layer on the device (spec S19-R093, G6f-2) against the engine's `Qwen4Exp::forward_layers`.
//!
//! Two runs per layer and per fixture (`common::layer4_run`). The per-token run feeds the device the CPU's stream before
//! each token (the engine's `embed` and the lower layers run on the CPU; the device layer carries its own state across
//! tokens), so each token checks the layer alone. The chained run feeds the device its own output for 8 tokens, and the
//! CPU does the same with its own output, so the error accumulates as the device's chain does. Both report the stream
//! error and, separately, the error of the layer's contribution. The PLE block of a layer 1 or 2 is checked in
//! `ple_block.rs` (S19-R097).

mod common;
#[path = "common/shared.rs"]
mod shared;

// Doc of the local copy of `MAX_CTX` (now imported from common):
// Cells of the KV cache the layers are loaded with (the layer test's own, as the device's `MAX_CTX`).
use common::layer4_run::MAX_CTX;
use common::layer4_run::{BOUND, chained, per_token};
use common::qwen4::{Cfg4, Kinds4, set_of};
use common::{engine_fx, gpu_or_skip};
use shared::{EIGHT_TOKENS, device_bytes};
use strata_engine::model4::Qwen4Exp;
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{Layer4Error, Ops, load_layer4};

fn kind_name(c: &Cfg4, il: usize) -> &'static str {
    if (il + 1).is_multiple_of(c.interval) {
        "attention"
    } else {
        "linear"
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Row {
    kind: &'static str,
    pt: common::layer4_run::Errs,
    ch: common::layer4_run::Errs,
}

// covers S19-R093
#[test]
fn layer4_matches_engine_per_token_and_chained() {
    let Some(gpu) = gpu_or_skip("layer4_matches_engine_per_token_and_chained") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // A: BF16 hyper-connections, Q8_0 projections, IQ2_S/Q2_0 experts, IQ4_XS/IQ4_NL shared.
    // B: F16 hyper-connections, Q6_K projections, IQ3_S/IQ2_XXS experts, Q8_0/Q4_K shared.
    let cases = [
        ("A", Cfg4::base(7, Kinds4::a(), GgmlType::Bf16)),
        ("B", Cfg4::base(11, Kinds4::b(), GgmlType::F16)),
    ];
    let mut summary: Vec<Row> = Vec::new();
    for (tag, c) in &cases {
        let set = set_of(c);
        let model = Qwen4Exp::load(&set).expect("engine load");
        for il in 0..c.n_layer {
            let pt = per_token(&gpu, &ops, &set, &model, il, &EIGHT_TOKENS);
            let ch = chained(&gpu, &ops, &set, &model, il, &EIGHT_TOKENS);
            let kind = kind_name(c, il);
            eprintln!(
                "layer4 {tag} layer {il} ({kind}): per token stream {:.2e}, contribution {:.2e} (contribution is {:.2e} of the stream); chained 8 tokens stream {:.2e}, contribution {:.2e}; CPU chain noise floor {:.2e}",
                pt.stream, pt.delta, pt.ratio, ch.stream, ch.delta, ch.noise
            );
            assert!(
                pt.stream < BOUND,
                "{tag} layer {il}: per-token stream {:.2e} over {BOUND:.0e}",
                pt.stream
            );
            assert!(
                ch.stream < BOUND,
                "{tag} layer {il}: chained stream {:.2e} over {BOUND:.0e}",
                ch.stream
            );
            summary.push(Row { kind, pt, ch });
        }
    }
    for kind in ["linear", "attention"] {
        let rows: Vec<&Row> = summary.iter().filter(|r| r.kind == kind).collect();
        let pt = rows.iter().fold(0f64, |m, r| m.max(r.pt.stream));
        let ch = rows.iter().fold(0f64, |m, r| m.max(r.ch.stream));
        let pd = rows.iter().fold(0f64, |m, r| m.max(r.pt.delta));
        eprintln!(
            "layer4 max over {} layers ({kind}): per token stream {pt:.2e}, per token contribution {pd:.2e}, chained stream {ch:.2e}",
            rows.len()
        );
        if pt > 1e-3 || ch > 1e-3 {
            eprintln!("layer4 {kind}: a value is over 1e-3 (see the per-layer lines above)");
        }
    }
}

// covers S19-R093, S19-R097
#[test]
fn layer4_runs_the_ple_block_of_layers_1_and_up_and_not_layer_0() {
    let Some(gpu) = gpu_or_skip("layer4_runs_the_ple_block_of_layers_1_and_up_and_not_layer_0")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    // PLE on layer 0: embed applies it on the host, so no device layer runs a block.
    let mut c0 = Cfg4::base(13, Kinds4::a(), GgmlType::Bf16);
    c0.ple_layer = Some(0);
    let set0 = set_of(&c0);
    let model0 = Qwen4Exp::load(&set0).expect("engine load (PLE on layer 0)");
    for il in 0..c0.n_layer {
        let layer = load_layer4(&ops, &set0, &model0, il, MAX_CTX).expect("load");
        assert!(
            !layer.runs_ple(),
            "PLE on layer 0: device layer {il} must not run a block"
        );
    }
    for il in [0, 1] {
        let pt = per_token(&gpu, &ops, &set0, &model0, il, &EIGHT_TOKENS);
        eprintln!(
            "layer4 PLE on layer 0, device layer {il}: per token stream {:.2e}",
            pt.stream
        );
        assert!(
            pt.stream < BOUND,
            "PLE-0 layer {il}: stream {:.2e} over the bound",
            pt.stream
        );
    }
    // PLE on layer 2 (a linear layer of the default pattern): the device runs it on layer 2 only.
    let mut c2 = Cfg4::base(17, Kinds4::a(), GgmlType::Bf16);
    c2.ple_layer = Some(2);
    let set2 = set_of(&c2);
    let model2 = Qwen4Exp::load(&set2).expect("engine load (PLE on layer 2)");
    for il in 0..c2.n_layer {
        let layer = load_layer4(&ops, &set2, &model2, il, MAX_CTX)
            .unwrap_or_else(|e| panic!("layer {il} with PLE on layer 2 loads: {e}"));
        assert_eq!(
            layer.runs_ple(),
            il == 2,
            "PLE on layer 2: runs_ple of layer {il}"
        );
    }
}

// covers S19-R093
#[test]
fn layer4_refuses_f32_hyper_connections_and_contexts_beyond_the_dense_range() {
    let Some(gpu) =
        gpu_or_skip("layer4_refuses_f32_hyper_connections_and_contexts_beyond_the_dense_range")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    // the engine's own fixture: every tensor is F32, so the hyper-connection read has no device form
    let set = GgufSet::from_bytes(engine_fx::tiny_qwen4_bytes(5)).expect("gguf");
    let model = Qwen4Exp::load(&set).expect("engine load");
    match load_layer4(&ops, &set, &model, 0, 8) {
        Err(Layer4Error::Unsupported(m)) => {
            assert!(m.contains("blk.0.hc_attn"), "message names the tensor: {m}");
            assert!(m.contains("F32"), "message names the type: {m}");
        }
        other => panic!(
            "F32 hyper-connections must be refused, got {:?}",
            other.map(|_| ())
        ),
    }
    // a sparse fixture (ratio 4, top_k 8, indexer tensors): 12 cells, past the 11-cell dense range, load because the
    // device selects the cells itself (S19-R110..R112)
    let c = Cfg4 {
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 8,
        ..Cfg4::base(0x5D_1401, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&c);
    let model = Qwen4Exp::load(&set).expect("engine load (sparse)");
    let layer = load_layer4(&ops, &set, &model, 1, 12)
        .expect("12 cells on a sparse layer with its indexer must load");
    drop(layer);
    // without the indexer tensors the same sparse layer keeps the dense-range refusal
    let c = Cfg4 {
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 8,
        index_tensors: false,
        ..Cfg4::base(0x5D_1401, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&c);
    let model = Qwen4Exp::load(&set).expect("engine load (sparse, no tensors)");
    match load_layer4(&ops, &set, &model, 1, 12) {
        Err(Layer4Error::Unsupported(m)) => {
            // the engine caps a file whose sparse layers lack their indexer weights at the dense range
            assert!(m.contains("dense range"), "message: {m}");
            assert!(m.contains("11"), "message: {m}");
        }
        other => panic!(
            "12 cells on a sparse layer without indexer tensors must be refused, got {:?}",
            other.map(|_| ())
        ),
    }
    // a file with no compress ratios is dense at every layer: there is no dense range to be past
    let set = set_of(&Cfg4::base(19, Kinds4::a(), GgmlType::Bf16));
    let model = Qwen4Exp::load(&set).expect("engine load");
    assert_eq!(
        model.hp.dense_limit,
        usize::MAX,
        "an all-dense file must not be capped at the indexer's top_k"
    );
}

// covers S19-R093, S19-R097
#[test]
fn layer4_weight_bytes_counts_every_device_tensor() {
    let Some(gpu) = gpu_or_skip("layer4_weight_bytes_counts_every_device_tensor") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // the plain fixture, and the one with the PLE block on layer 1 (the device runs it, so its tensors count)
    let plain = Cfg4::base(23, Kinds4::a(), GgmlType::Bf16);
    let with_ple = Cfg4 {
        ple_layer: Some(1),
        interval: 4,
        ple_type: GgmlType::Bf16,
        ..Cfg4::base(29, Kinds4::a(), GgmlType::Bf16)
    };
    for c in [plain, with_ple] {
        let set = set_of(&c);
        let model = Qwen4Exp::load(&set).expect("engine load");
        for il in 0..c.n_layer {
            let mut names: Vec<String> = ["hc_attn", "hc_ffn"]
                .iter()
                .flat_map(|h| {
                    ["norm", "down", "up", "inject"].map(|s| format!("blk.{il}.{h}_{s}.weight"))
                })
                .collect();
            if (il + 1).is_multiple_of(c.interval) {
                names.extend(
                    ["attn_q", "attn_k", "attn_v", "attn_output"]
                        .map(|s| format!("blk.{il}.{s}.weight")),
                );
                names.extend(
                    ["attn_q_norm.weight", "attn_k_norm.weight"].map(|s| format!("blk.{il}.{s}")),
                );
            } else {
                names.extend(
                    ["attn_qkv", "attn_gate", "ssm_out", "ssm_alpha", "ssm_beta"]
                        .map(|s| format!("blk.{il}.{s}.weight")),
                );
                names.extend(
                    [
                        "ssm_conv1d.weight",
                        "ssm_dt.bias",
                        "ssm_a",
                        "ssm_norm.weight",
                    ]
                    .map(|s| format!("blk.{il}.{s}")),
                );
            }
            names.extend(
                [
                    "ffn_gate_inp.weight",
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                    "ffn_gate_inp_shexp.weight",
                ]
                .map(|s| format!("blk.{il}.{s}")),
            );
            if c.ple_layer == Some(il) && il != 0 {
                names.extend(
                    [
                        "ple_key.weight",
                        "ple_value.weight",
                        "ple_norm_key.weight",
                        "ple_norm_query.weight",
                        "ple_norm_conv.weight",
                        "ple_conv1d.weight",
                    ]
                    .map(|s| format!("blk.{il}.{s}")),
                );
            }
            let layer = load_layer4(&ops, &set, &model, il, MAX_CTX).expect("load");
            let want = device_bytes(&set, &names);
            eprintln!(
                "layer4 layer {il} (PLE {:?}): weight bytes {} (tensors {want})",
                c.ple_layer,
                layer.weight_bytes()
            );
            assert_eq!(layer.weight_bytes(), want, "layer {il} weight bytes");
        }
    }
}

// covers S04-R072, S04-R073, S19-R093
#[test]
fn layer4_runs_the_packed_qwen4_35b_tensors_like_the_engine() {
    let Some(gpu) = gpu_or_skip("layer4_runs_the_packed_qwen4_35b_tensors_like_the_engine") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for half in [GgmlType::Bf16, GgmlType::F16] {
        let mut c = Cfg4::base(23, Kinds4::a(), half);
        c.pack = true;
        let set = set_of(&c);
        assert!(
            set.tensor_info("blk.0.attn_qkv_gate.weight").is_some()
                && set
                    .tensor_info("blk.0.hc_attn_down_inject.weight")
                    .is_some(),
            "the fixture is packed"
        );
        let model = Qwen4Exp::load(&set).expect("the engine loads the packed file");
        for il in 0..model.hp.n_layer {
            let e = per_token(&gpu, &ops, &set, &model, il, &EIGHT_TOKENS);
            eprintln!(
                "packed layer {il}: stream {:.3e} delta {:.3e}",
                e.stream, e.delta
            );
            assert!(
                e.stream < BOUND,
                "layer {il}: stream error {:.3e}",
                e.stream
            );
        }
    }
}
