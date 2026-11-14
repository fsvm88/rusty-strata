//! The per-token and chained runs of one qwen4exp device layer against the engine's `forward_layers` (spec S19-R093,
//! S19-R097), shared by `layer4.rs` and `ple_block.rs`. Each run reports the stream error and, separately, the error of
//! the layer's contribution (the stream after minus the stream before), which the residual stream would otherwise hide.
//! The layer's per-layer-embedding block (when the device runs it) is fed the engine's n-gram embedding of each token
//! before the token, through [`feed_ple`].
#![allow(dead_code)]

use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_gguf::GgufSet;
use strata_gpu::{Gpu, Graph, Layer4, Ops, load_layer4};

use super::rel_err;

/// Norm-wise relative bound of the stream after a layer (the task's bound).
pub const BOUND: f64 = 5e-3;
/// Cells of the KV cache the layers are loaded with.
pub const MAX_CTX: usize = 16;
/// The relative perturbation of the start stream of the CPU noise floor (an f32-rounding-sized change).
pub const NOISE: f32 = 1e-6;

#[derive(Default, Clone, Copy, Debug)]
pub struct Errs {
    /// Largest norm-wise relative error of the stream after the layer.
    pub stream: f64,
    /// Largest norm-wise relative error of the layer's contribution (stream after minus stream before).
    pub delta: f64,
    /// Largest `|contribution| / |stream before|` (how much the layer moves the stream at all).
    pub ratio: f64,
    /// Chained runs only: the same worst stream error the CPU engine alone shows when its start stream is perturbed by
    /// `NOISE` (a noise floor of the chain itself, with no device in it).
    pub noise: f64,
}

pub fn norm(x: &[f32]) -> f64 {
    x.iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

pub fn diff(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// Uploads the PLE input of token `tok` to `layer`, when the layer runs the block (S19-R097): the n-gram embedding after
/// the tokens of `st`, so it is called before the token is advanced.
pub fn feed_ple(gpu: &Gpu, model: &Qwen4Exp, layer: &Layer4, st: &SeqState4, tok: u32) {
    if let Some(p) = layer.ple() {
        let emb = model
            .ple_embedding_for(st, tok)
            .expect("a model with a PLE block has an embedding");
        p.set_emb(gpu, &emb).expect("PLE input");
    }
}

/// Per-token run of layer `il` over `tokens` (see the module doc): the device layer gets the CPU's stream before each
/// token and its own state, so each token checks the layer alone.
pub fn per_token(
    gpu: &Gpu,
    ops: &Ops,
    set: &GgufSet,
    model: &Qwen4Exp,
    il: usize,
    tokens: &[u32],
) -> Errs {
    let layer = load_layer4(ops, set, model, il, MAX_CTX)
        .unwrap_or_else(|e| panic!("load layer {il}: {e}"));
    let scratch = Layer4::scratch(ops, &model.hp).expect("moe scratch");
    let n = model.hp.hc * model.hp.n_embd;
    let mut st = model.new_state();
    let mut worst = Errs::default();
    for &tok in tokens {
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
        // the input is the prefix before this token: uploaded before `advance` moves the prefix on
        feed_ple(gpu, model, &layer, &st, tok);
        model.advance(&mut st, tok);

        // a fresh stream buffer per token: the device layer's state lives in the layer, not in the stream
        let res = ops.buf_f32(&res_in).expect("buffer");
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
pub fn start_stream(model: &Qwen4Exp, il: usize, tok0: u32) -> Vec<f32> {
    let mut st0 = model.new_state();
    let mut start = model.embed(&mut st0, tok0, None).expect("embed");
    for l in 0..il {
        model
            .forward_layers(&mut st0, &mut start, l..l + 1, tok0, None)
            .expect("lower layer");
    }
    start
}

/// The CPU engine's own chain of layer `il` from `start` (each output is the next input), as the stream after each
/// token.
pub fn cpu_chain(model: &Qwen4Exp, il: usize, start: Vec<f32>, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut st = model.new_state();
    let mut cpu = start;
    let mut outs = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, tok, None)
            .expect("layer");
        model.advance(&mut st, tok);
        outs.push(cpu.clone());
    }
    outs
}

/// Chained run of layer `il` over `tokens` (see the module doc): the device's own output is its next input (no upload
/// between tokens, except the PLE input), and the CPU chains its own output the same way. The start stream is the
/// engine's embed of `tokens[0]`, with the lower layers on the CPU.
pub fn chained(
    gpu: &Gpu,
    ops: &Ops,
    set: &GgufSet,
    model: &Qwen4Exp,
    il: usize,
    tokens: &[u32],
) -> Errs {
    let layer = load_layer4(ops, set, model, il, MAX_CTX)
        .unwrap_or_else(|e| panic!("load layer {il}: {e}"));
    let scratch = Layer4::scratch(ops, &model.hp).expect("moe scratch");
    let n = model.hp.hc * model.hp.n_embd;
    let start = start_stream(model, il, tokens[0]);
    // the noise floor: the CPU chain from a start stream perturbed by NOISE on alternate values
    let pert: Vec<f32> = start
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1.0 + if i % 2 == 0 { NOISE } else { -NOISE }))
        .collect();
    let base = cpu_chain(model, il, start.clone(), tokens);
    let moved = cpu_chain(model, il, pert, tokens);
    let mut noise = 0f64;
    for (a, b) in base.iter().zip(&moved) {
        noise = noise.max(rel_err(b, a));
    }
    // the device's stream: written once, then updated in place by the layer (its own output is its next input)
    let res = ops.buf_f32(&start).expect("buffer");
    let mut cpu = start;
    let mut st = model.new_state();
    let mut worst = Errs {
        noise,
        ..Errs::default()
    };
    for &tok in tokens {
        let pos = st.pos as usize;
        let before = cpu.clone();
        feed_ple(gpu, model, &layer, &st, tok);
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
