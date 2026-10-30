//! One full qwen4exp layer on the device (spec S19-R093, G6f-2) against the engine's `Qwen4Exp::forward_layers`.
//!
//! Two runs per layer and per fixture. The per-token run feeds the device the CPU's stream before each token (the
//! engine's `embed` and the lower layers run on the CPU; the device layer carries its own state across tokens), so each
//! token checks the layer alone. The chained run feeds the device its own output for 8 tokens, and the CPU does the
//! same with its own output, so the error accumulates as the device's chain does. Both report the stream error and,
//! separately, the error of the layer's contribution (the stream after minus the stream before), which the residual
//! stream would otherwise hide.

mod common;

use common::qwen4::{Cfg4, Kinds4, set_of};
use common::{engine_fx, gpu_or_skip, rel_err};
use strata_engine::model4::Qwen4Exp;
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{Gpu, Graph, Layer4, Layer4Error, Ops, load_layer4};

/// Norm-wise relative bound of the stream after a layer (the task's bound).
const BOUND: f64 = 5e-3;
/// Cells of the KV cache the layers are loaded with.
const MAX_CTX: usize = 16;
/// The eight tokens of every run.
const TOKENS: [u32; 8] = [3, 17, 42, 5, 88, 0, 61, 9];

#[derive(Default, Clone, Copy, Debug)]
struct Errs {
    /// Largest norm-wise relative error of the stream after the layer.
    stream: f64,
    /// Largest norm-wise relative error of the layer's contribution (stream after minus stream before).
    delta: f64,
    /// Largest `|contribution| / |stream before|` (how much the layer moves the stream at all).
    ratio: f64,
    /// Chained runs only: the same worst stream error the CPU engine alone shows when its start stream is perturbed by
    /// `NOISE` (a noise floor of the chain itself, with no device in it).
    noise: f64,
}

/// The relative perturbation of the start stream of the CPU noise floor (an f32-rounding-sized change).
const NOISE: f32 = 1e-6;

fn norm(x: &[f32]) -> f64 {
    x.iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

fn diff(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// Per-token run of layer `il` (see the module doc).
fn per_token(gpu: &Gpu, ops: &Ops, set: &GgufSet, model: &Qwen4Exp, il: usize) -> Errs {
    let layer = load_layer4(ops, set, model, il, MAX_CTX)
        .unwrap_or_else(|e| panic!("load layer {il}: {e}"));
    let scratch = Layer4::scratch(ops, &model.hp).expect("moe scratch");
    let n = model.hp.hc * model.hp.n_embd;
    let mut st = model.new_state();
    let mut worst = Errs::default();
    for &tok in &TOKENS {
        let mut cpu = model.embed(&mut st, tok, None).expect("embed");
        for l in 0..il {
            model
                .forward_layers(&mut st, &mut cpu, l..l + 1, tok, None)
                .expect("lower layer");
        }
        let res_in = cpu.clone();
        let pos = st.pos as usize;
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, tok, None)
            .expect("layer");
        model.advance(&mut st, tok);

        // a fresh stream buffer per token: the device layer's state lives in the layer, not in the stream
        let res = ops.buf_f32(&res_in);
        let mut g = Graph::new();
        layer.push(ops, &mut g, &scratch, &res, pos).expect("push");
        g.execute(gpu, None).expect("run");
        let dev = gpu.download_f32(&res, n).expect("read");

        let d_cpu = diff(&cpu, &res_in);
        let d_dev = diff(&dev, &res_in);
        worst.stream = worst.stream.max(rel_err(&dev, &cpu));
        worst.delta = worst.delta.max(rel_err(&d_dev, &d_cpu));
        worst.ratio = worst.ratio.max(norm(&d_cpu) / norm(&res_in));
    }
    worst
}

/// The start stream of the chained runs: the engine's embed of the first token, with the lower layers on the CPU.
fn start_stream(model: &Qwen4Exp, il: usize) -> Vec<f32> {
    let mut st0 = model.new_state();
    let mut start = model.embed(&mut st0, TOKENS[0], None).expect("embed");
    for l in 0..il {
        model
            .forward_layers(&mut st0, &mut start, l..l + 1, TOKENS[0], None)
            .expect("lower layer");
    }
    start
}

/// The CPU engine's own chain of layer `il` from `start` (each output is the next input), as the stream after each of
/// the eight tokens.
fn cpu_chain(model: &Qwen4Exp, il: usize, start: Vec<f32>) -> Vec<Vec<f32>> {
    let mut st = model.new_state();
    let mut cpu = start;
    let mut outs = Vec::with_capacity(TOKENS.len());
    for &tok in &TOKENS {
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, tok, None)
            .expect("layer");
        model.advance(&mut st, tok);
        outs.push(cpu.clone());
    }
    outs
}

/// Chained run of layer `il` (see the module doc): the device's own output is its next input (no upload between
/// tokens), and the CPU chains its own output the same way.
fn chained(gpu: &Gpu, ops: &Ops, set: &GgufSet, model: &Qwen4Exp, il: usize) -> Errs {
    let layer = load_layer4(ops, set, model, il, MAX_CTX)
        .unwrap_or_else(|e| panic!("load layer {il}: {e}"));
    let scratch = Layer4::scratch(ops, &model.hp).expect("moe scratch");
    let n = model.hp.hc * model.hp.n_embd;
    let start = start_stream(model, il);
    // the noise floor: the CPU chain from a start stream perturbed by NOISE on alternate values
    let pert: Vec<f32> = start
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1.0 + if i % 2 == 0 { NOISE } else { -NOISE }))
        .collect();
    let base = cpu_chain(model, il, start.clone());
    let moved = cpu_chain(model, il, pert);
    let mut noise = 0f64;
    for (a, b) in base.iter().zip(&moved) {
        noise = noise.max(rel_err(b, a));
    }
    // the device's stream: written once, then updated in place by the layer (its own output is its next input)
    let res = ops.buf_f32(&start);
    let mut cpu = start;
    let mut st = model.new_state();
    let mut worst = Errs {
        noise,
        ..Errs::default()
    };
    for &tok in &TOKENS {
        let pos = st.pos as usize;
        let before = cpu.clone();
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, tok, None)
            .expect("layer");
        model.advance(&mut st, tok);
        let mut g = Graph::new();
        layer.push(ops, &mut g, &scratch, &res, pos).expect("push");
        g.execute(gpu, None).expect("run");
        let dev = gpu.download_f32(&res, n).expect("read");
        worst.stream = worst.stream.max(rel_err(&dev, &cpu));
        worst.delta = worst
            .delta
            .max(rel_err(&diff(&dev, &before), &diff(&cpu, &before)));
        worst.ratio = worst.ratio.max(norm(&diff(&cpu, &before)) / norm(&before));
    }
    worst
}

fn kind_name(c: &Cfg4, il: usize) -> &'static str {
    if (il + 1).is_multiple_of(c.interval) {
        "attention"
    } else {
        "linear"
    }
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
    let mut summary: Vec<(&str, &str, Errs, Errs)> = Vec::new();
    for (tag, c) in &cases {
        let set = set_of(c);
        let model = Qwen4Exp::load(&set).expect("engine load");
        for il in 0..c.n_layer {
            let pt = per_token(&gpu, &ops, &set, &model, il);
            let ch = chained(&gpu, &ops, &set, &model, il);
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
            summary.push((tag, kind, pt, ch));
        }
    }
    for kind in ["linear", "attention"] {
        let rows: Vec<&(&str, &str, Errs, Errs)> = summary.iter().filter(|r| r.1 == kind).collect();
        let pt = rows.iter().fold(0f64, |m, r| m.max(r.2.stream));
        let ch = rows.iter().fold(0f64, |m, r| m.max(r.3.stream));
        let pd = rows.iter().fold(0f64, |m, r| m.max(r.2.delta));
        eprintln!(
            "layer4 max over {} layers ({kind}): per token stream {pt:.2e}, per token contribution {pd:.2e}, chained stream {ch:.2e}",
            rows.len()
        );
        if pt > 1e-3 || ch > 1e-3 {
            eprintln!("layer4 {kind}: a value is over 1e-3 (see the per-layer lines above)");
        }
    }
}

// covers S19-R093
#[test]
fn layer4_takes_the_stream_after_a_layer0_ple_and_refuses_ple_elsewhere() {
    let Some(gpu) =
        gpu_or_skip("layer4_takes_the_stream_after_a_layer0_ple_and_refuses_ple_elsewhere")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    // PLE on layer 0: embed applies it on the host, the device layers start after it.
    let mut c0 = Cfg4::base(13, Kinds4::a(), GgmlType::Bf16);
    c0.ple_layer = Some(0);
    let set0 = set_of(&c0);
    let model0 = Qwen4Exp::load(&set0).expect("engine load (PLE on layer 0)");
    for il in [0, 1] {
        let pt = per_token(&gpu, &ops, &set0, &model0, il);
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
    // PLE on layer 2: the device has no PLE, so layer 2 is refused, and the other layers still load.
    let mut c2 = Cfg4::base(17, Kinds4::a(), GgmlType::Bf16);
    c2.ple_layer = Some(2);
    let set2 = set_of(&c2);
    let model2 = Qwen4Exp::load(&set2).expect("engine load (PLE on layer 2)");
    match load_layer4(&ops, &set2, &model2, 2, MAX_CTX) {
        Err(Layer4Error::Unsupported(m)) => {
            assert!(m.contains("per-layer-embedding"), "message: {m}")
        }
        other => panic!(
            "layer 2 with PLE must be refused, got {:?}",
            other.map(|_| ())
        ),
    }
    load_layer4(&ops, &set2, &model2, 0, MAX_CTX).expect("layer 0 loads with PLE on layer 2");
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
    // the engine's sparse fixture: layer 3 has compress ratio 4 and top_k 8, so its dense range is 11 cells
    let set = GgufSet::from_bytes(engine_fx::tiny_qwen4_qsa_bytes(5)).expect("gguf");
    let model = Qwen4Exp::load(&set).expect("engine load (sparse)");
    match load_layer4(&ops, &set, &model, 3, 12) {
        Err(Layer4Error::Unsupported(m)) => assert!(m.contains("sparse"), "message: {m}"),
        other => panic!(
            "12 cells on a sparse layer must be refused, got {:?}",
            other.map(|_| ())
        ),
    }
    // past the model's dense range (top_k 64 with no compress ratios)
    let set = set_of(&Cfg4::base(19, Kinds4::a(), GgmlType::Bf16));
    let model = Qwen4Exp::load(&set).expect("engine load");
    match load_layer4(&ops, &set, &model, 1, model.hp.dense_limit + 1) {
        Err(Layer4Error::Unsupported(m)) => assert!(m.contains("dense range"), "message: {m}"),
        other => panic!(
            "a context past dense_limit must be refused, got {:?}",
            other.map(|_| ())
        ),
    }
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

// covers S19-R093
#[test]
fn layer4_weight_bytes_counts_every_device_tensor() {
    let Some(gpu) = gpu_or_skip("layer4_weight_bytes_counts_every_device_tensor") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let c = Cfg4::base(23, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&c);
    let model = Qwen4Exp::load(&set).expect("engine load");
    for il in 0..c.n_layer {
        let t = |s: &str| format!("blk.{il}.{s}");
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
            names.extend(["attn_q_norm.weight", "attn_k_norm.weight"].map(t));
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
                .map(t),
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
            .map(t),
        );
        let layer = load_layer4(&ops, &set, &model, il, MAX_CTX).expect("load");
        let want = device_bytes(&set, &names);
        eprintln!(
            "layer4 layer {il}: weight bytes {} (tensors {want})",
            layer.weight_bytes()
        );
        assert_eq!(layer.weight_bytes(), want, "layer {il} weight bytes");
    }
}
