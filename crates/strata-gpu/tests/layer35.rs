//! One full qwen35moe layer on the device (spec S19-R098, G7a) against the engine's `Qwen35Moe::forward_layers`.
//!
//! Two runs per layer and per configuration (`common::layer35_run`). The per-token run feeds the device the CPU's stream
//! before each token, so each token checks the layer alone; the chained run feeds the device its own output for 8
//! tokens and the CPU does the same, so the error accumulates as the device's chain does. The bound is `BOUND` (5e-3).
//! The per-token run judges a token above it as `ple_block.rs` judges its outliers: it passes when its error is no larger
//! than twice the engine's own response to a 1e-6 perturbation at that token. The chained run is held to the plain bound,
//! as `ple_block.rs` holds its chained test.

mod common;

use common::layer4_run::BOUND;
use common::layer35_run::{REPORT, Run35, chained, per_token};
use common::qwen4::Kinds4;
use common::qwen35::{Cfg35, set_of};
use common::{engine_fx, gpu_or_skip};
use strata_engine::model::Qwen35Moe;
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{Layer4Error, Ops, load_layer35};

/// Cells of the KV cache the layers are loaded with.
const MAX_CTX: usize = 16;
/// The eight tokens of every run.
const TOKENS: [u32; 8] = [3, 17, 42, 5, 88, 0, 61, 9];

fn kind_name(c: &Cfg35, il: usize) -> &'static str {
    if (il + 1).is_multiple_of(c.interval) {
        "attention"
    } else {
        "linear"
    }
}

/// The configurations: A has Q8_0 projections, IQ2_S and Q2_0 experts, IQ4_XS and IQ4_NL shared experts, and BF16
/// `ssm_alpha`/`ssm_beta`. B has Q6_K projections, IQ3_S and IQ2_XXS experts, Q8_0 and Q4_K shared experts, F16
/// `ssm_alpha`/`ssm_beta`, and imrope sections (the device's rope takes them as the engine does).
fn configs() -> Vec<(&'static str, Cfg35)> {
    vec![
        ("A", Cfg35::base(41, Kinds4::a(), GgmlType::Bf16)),
        (
            "B",
            Cfg35 {
                sections: Some([8, 4, 4, 0]),
                ..Cfg35::base(43, Kinds4::b(), GgmlType::F16)
            },
        ),
    ]
}

// covers S19-R098
#[test]
fn layer35_matches_engine_per_token_and_chained() {
    let Some(gpu) = gpu_or_skip("layer35_matches_engine_per_token_and_chained") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut worst_stream = 0f64;
    let mut worst_chained = 0f64;
    for (tag, c) in configs() {
        let set = set_of(&c);
        let model = Qwen35Moe::load(&set).expect("engine load");
        for il in 0..c.n_layer {
            let pt: Run35 = per_token(&gpu, &ops, &set, &model, il, &TOKENS);
            let ch: Run35 = chained(&gpu, &ops, &set, &model, il, &TOKENS);
            let kind = kind_name(&c, il);
            eprintln!(
                "layer35 {tag} layer {il} ({kind}): per token stream {:.2e} (contribution {:.2e}, {:.2e} of the stream, engine sensitivity {:.2e}, {} over {REPORT:.0e}, {} over {BOUND:.0e}); chained {TOKENS_LEN} tokens stream {:.2e} (contribution {:.2e}, engine sensitivity {:.2e}, {} over {REPORT:.0e}, {} over {BOUND:.0e})",
                pt.stream,
                pt.delta,
                pt.ratio,
                pt.sens,
                pt.outliers,
                pt.over_bound,
                ch.stream,
                ch.delta,
                ch.sens,
                ch.outliers,
                ch.over_bound,
                TOKENS_LEN = TOKENS.len(),
            );
            assert!(
                pt.inside,
                "{tag} layer {il}: a per-token stream error ({:.2e}) is over {BOUND:.0e} and over twice the engine's sensitivity ({:.2e})",
                pt.stream, pt.sens
            );
            assert!(
                ch.stream < BOUND,
                "{tag} layer {il}: chained stream {:.3e} over {BOUND:.0e}",
                ch.stream
            );
            worst_stream = worst_stream.max(pt.stream);
            worst_chained = worst_chained.max(ch.stream);
        }
    }
    eprintln!(
        "layer35 worst over {} configurations x {} layers: per token stream {worst_stream:.2e}, chained stream {worst_chained:.2e}",
        configs().len(),
        configs()[0].1.n_layer
    );
}

/// The GGUF payload bytes of `names` as the device holds them: the stored bytes, and 4 bytes per value for the 16-bit
/// tensors that the device holds as f32.
fn device_bytes(set: &GgufSet, names: &[String]) -> u64 {
    names
        .iter()
        .map(|n| {
            let info = set
                .tensor_info(n)
                .unwrap_or_else(|| panic!("no tensor {n}"));
            match info.ty {
                GgmlType::Bf16 | GgmlType::F16 => 4 * info.n_elements(),
                _ => set.tensor_data(n).expect("data").len() as u64,
            }
        })
        .sum()
}

// covers S19-R098
#[test]
fn layer35_weight_bytes_counts_every_device_tensor() {
    let Some(gpu) = gpu_or_skip("layer35_weight_bytes_counts_every_device_tensor") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (tag, c) in configs() {
        let set = set_of(&c);
        let model = Qwen35Moe::load(&set).expect("engine load");
        for il in 0..c.n_layer {
            let mut names: Vec<String> = [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
                "ffn_gate_inp_shexp.weight",
            ]
            .map(|s| format!("blk.{il}.{s}"))
            .to_vec();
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
            let layer = load_layer35(&ops, &set, &model, il, MAX_CTX).expect("load");
            let want = device_bytes(&set, &names);
            eprintln!(
                "layer35 {tag} layer {il} ({}): weight bytes {} (tensors {want})",
                kind_name(&c, il),
                layer.weight_bytes()
            );
            assert_eq!(layer.weight_bytes(), want, "{tag} layer {il} weight bytes");
            assert_eq!(
                layer.is_attention(),
                (il + 1).is_multiple_of(c.interval),
                "{tag} layer {il}: the mixer follows the engine's layer kind"
            );
        }
    }
}

// covers S19-R098
#[test]
fn layer35_refuses_16_bit_or_quantised_routers_and_names_the_tensor() {
    let Some(gpu) = gpu_or_skip("layer35_refuses_16_bit_or_quantised_routers_and_names_the_tensor")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (ty, tag) in [
        (GgmlType::F16, "F16"),
        (GgmlType::Bf16, "Bf16"),
        (GgmlType::Q8_0, "Q8_0"),
    ] {
        let c = Cfg35 {
            router: ty,
            ..Cfg35::base(47, Kinds4::a(), GgmlType::Bf16)
        };
        let set = set_of(&c);
        let model = Qwen35Moe::load(&set).expect("engine load (router)");
        for il in 0..c.n_layer {
            match load_layer35(&ops, &set, &model, il, MAX_CTX) {
                Err(Layer4Error::Unsupported(m)) => {
                    assert!(
                        m.contains(&format!("blk.{il}.ffn_gate_inp.weight")),
                        "{tag} router, layer {il}: message names the tensor: {m}"
                    );
                    assert!(m.contains(tag), "{tag} router: message names the type: {m}");
                }
                other => panic!(
                    "a {tag} router must be refused on layer {il}, got {:?}",
                    other.map(|_| ())
                ),
            }
        }
    }
}

// covers S19-R098
#[test]
fn layer35_refuses_f32_ssm_alpha_f16_projections_and_out_of_range_arguments() {
    let Some(gpu) =
        gpu_or_skip("layer35_refuses_f32_ssm_alpha_f16_projections_and_out_of_range_arguments")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    // F32 ssm_alpha (and beta): the device's dense matvec takes BF16 or F16 (layer 0 is linear)
    let c = Cfg35 {
        half: GgmlType::F32,
        ..Cfg35::base(53, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&c);
    let model = Qwen35Moe::load(&set).expect("engine load (F32 alpha)");
    match load_layer35(&ops, &set, &model, 0, MAX_CTX) {
        Err(Layer4Error::Unsupported(m)) => {
            assert!(
                m.contains("blk.0.ssm_alpha.weight"),
                "names the tensor: {m}"
            );
            assert!(m.contains("F32"), "names the type: {m}");
        }
        other => panic!("F32 ssm_alpha must be refused, got {:?}", other.map(|_| ())),
    }
    // an F16 mixer projection: no integer kernel for it (layer 0's attn_qkv)
    let c = Cfg35 {
        proj_type: Some(GgmlType::F16),
        ..Cfg35::base(59, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&c);
    let model = Qwen35Moe::load(&set).expect("engine load (F16 projection)");
    match load_layer35(&ops, &set, &model, 0, MAX_CTX) {
        Err(Layer4Error::Unsupported(m)) => {
            assert!(m.contains("blk.0.attn_qkv.weight"), "names the tensor: {m}");
            assert!(m.contains("F16"), "names the type: {m}");
        }
        other => panic!(
            "an F16 projection must be refused, got {:?}",
            other.map(|_| ())
        ),
    }
    // layer index past the model, and an empty cache
    let c = Cfg35::base(61, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&c);
    let model = Qwen35Moe::load(&set).expect("engine load");
    assert!(
        matches!(
            load_layer35(&ops, &set, &model, c.n_layer, MAX_CTX),
            Err(Layer4Error::Unsupported(_))
        ),
        "a layer past the model must be refused"
    );
    assert!(
        matches!(
            load_layer35(&ops, &set, &model, 0, 0),
            Err(Layer4Error::Unsupported(_))
        ),
        "a zero-cell cache must be refused"
    );
    // the engine's own F32 fixture (no quantised kinds) is refused at its projections: F32 has no device kernel
    let set = GgufSet::from_bytes(engine_fx::tiny_model_bytes(5, false)).expect("gguf");
    let model = Qwen35Moe::load(&set).expect("engine load (F32 fixture)");
    match load_layer35(&ops, &set, &model, 0, MAX_CTX) {
        Err(Layer4Error::Unsupported(m)) => assert!(m.contains("F32"), "message: {m}"),
        other => panic!(
            "the engine's F32 fixture must be refused, got {:?}",
            other.map(|_| ())
        ),
    }
}
