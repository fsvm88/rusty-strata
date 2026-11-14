//! The per-token and chained runs of one qwen35moe device layer against the engine's `forward_layers` (spec S19-R098).
//! Each run reports the worst stream error, the worst error of the layer's contribution (the stream after minus the
//! stream before), and, for every token, the engine's own sensitivity: the relative change of the layer's output when
//! its input is perturbed by `NOISE` (1e-6) on alternate values. A token is judged inside when its stream error is below
//! `BOUND`, or no larger than twice that sensitivity (the same judgement as `ple_block.rs`: a token where the engine
//! itself moves by the same amount sits at a discontinuity, a top-k change or a near tie).
#![allow(dead_code)]

use strata_engine::model::{Qwen35Moe, SeqState};
use strata_gguf::GgufSet;
use strata_gpu::{Gpu, Graph, Layer35, Ops, load_layer35};

use super::layer4_run::{BOUND, MAX_CTX, NOISE, diff, norm};
use super::rel_err;

/// Stream errors above this are counted as outliers in the report (the task's report threshold).
pub const REPORT: f64 = 1e-3;

/// What one run measured.
#[derive(Clone, Copy, Debug)]
pub struct Run35 {
    /// Largest norm-wise relative error of the stream after the layer.
    pub stream: f64,
    /// Largest norm-wise relative error of the layer's contribution.
    pub delta: f64,
    /// Largest `|contribution| / |stream before|`.
    pub ratio: f64,
    /// Largest engine sensitivity (see the module doc): per token for the per-token run, the chain's own perturbation
    /// response for the chained run.
    pub sens: f64,
    /// Tokens whose stream error is above `BOUND`.
    pub over_bound: usize,
    /// Tokens whose stream error is above `REPORT`.
    pub outliers: usize,
    /// Every token is inside the bound, or within twice the engine's sensitivity there.
    pub inside: bool,
}

impl Default for Run35 {
    fn default() -> Self {
        Self {
            stream: 0.0,
            delta: 0.0,
            ratio: 0.0,
            sens: 0.0,
            over_bound: 0,
            outliers: 0,
            inside: true,
        }
    }
}

/// Whether a device stream error is inside the bound: below `BOUND`, or no larger than twice the engine's sensitivity.
fn inside(stream: f64, sens: f64) -> bool {
    stream < BOUND || stream <= 2.0 * sens
}

/// The engine's own sensitivity at one token: the relative change of the layer's output when its input (`res_in`, the
/// stream before the layer) is perturbed by `NOISE`. `st` is the state before the token, at layer `il`.
fn cpu_sensitivity(model: &Qwen35Moe, st: &SeqState, il: usize, res_in: &[f32]) -> f64 {
    let mut base = res_in.to_vec();
    let mut sb = st.clone();
    model
        .forward_layers(&mut sb, &mut base, il..il + 1, None)
        .expect("base");
    let mut pert: Vec<f32> = res_in
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1.0 + if i % 2 == 0 { NOISE } else { -NOISE }))
        .collect();
    let mut sp = st.clone();
    model
        .forward_layers(&mut sp, &mut pert, il..il + 1, None)
        .expect("perturbed");
    rel_err(&pert, &base)
}

fn record(run: &mut Run35, stream: f64, delta: f64, ratio: f64, sens: f64) {
    run.stream = run.stream.max(stream);
    run.delta = run.delta.max(delta);
    run.ratio = run.ratio.max(ratio);
    run.sens = run.sens.max(sens);
    if stream >= BOUND {
        run.over_bound += 1;
    }
    if stream > REPORT {
        run.outliers += 1;
    }
    run.inside &= inside(stream, sens);
}

/// Per-token run of layer `il` over `tokens`: the device layer gets the CPU's stream before each token and its own
/// state (the device layer carries its state across tokens), so each token checks the layer alone.
pub fn per_token(
    gpu: &Gpu,
    ops: &Ops,
    set: &GgufSet,
    model: &Qwen35Moe,
    il: usize,
    tokens: &[u32],
) -> Run35 {
    let layer = load_layer35(ops, set, model, il, MAX_CTX)
        .unwrap_or_else(|e| panic!("load layer {il}: {e}"));
    let scratch = Layer35::scratch(ops, &model.hp).expect("moe scratch");
    let n = model.hp.n_embd;
    let mut st = model.new_state();
    let mut run = Run35::default();
    for &tok in tokens {
        let mut cpu = model.embed(tok, None).expect("embed");
        for l in 0..il {
            model
                .forward_layers(&mut st, &mut cpu, l..l + 1, None)
                .expect("lower layer");
        }
        let res_in = cpu.clone();
        let pos = st.pos as usize;
        let sens = cpu_sensitivity(model, &st, il, &res_in);
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, None)
            .expect("layer");
        model.advance(&mut st);

        // a fresh stream buffer per token: the device layer's state lives in the layer, not in the stream
        let res = ops.buf_f32(&res_in).expect("buffer");
        let mut g = Graph::new();
        layer.push(ops, &mut g, &scratch, &res, pos).expect("push");
        g.execute(gpu, None).expect("run");
        let dev = gpu.download_f32(&res, n).expect("read");

        record(
            &mut run,
            rel_err(&dev, &cpu),
            rel_err(&diff(&dev, &res_in), &diff(&cpu, &res_in)),
            norm(&diff(&cpu, &res_in)) / norm(&res_in),
            sens,
        );
    }
    run
}

/// The start stream of the chained runs: the engine's embed of the first token, with the lower layers on the CPU.
pub fn start_stream(model: &Qwen35Moe, il: usize, tok0: u32) -> Vec<f32> {
    let mut st0 = model.new_state();
    let mut start = model.embed(tok0, None).expect("embed");
    for l in 0..il {
        model
            .forward_layers(&mut st0, &mut start, l..l + 1, None)
            .expect("lower layer");
    }
    start
}

/// The engine's own chain of layer `il` from `start` (each output is the next input): the stream after each token.
pub fn cpu_chain(model: &Qwen35Moe, il: usize, start: Vec<f32>, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut st = model.new_state();
    let mut cpu = start;
    let mut outs = Vec::with_capacity(tokens.len());
    for _ in tokens {
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, None)
            .expect("layer");
        model.advance(&mut st);
        outs.push(cpu.clone());
    }
    outs
}

/// Chained run of layer `il` over `tokens`: the device's own output is its next input (no upload between tokens), and
/// the CPU chains its own output the same way. The start stream is the engine's embed of `tokens[0]`, with the lower
/// layers on the CPU. The sensitivity of a token is the chain's own response to a `NOISE` perturbation of the start
/// stream at that token (the engine's chain, with no device in it).
pub fn chained(
    gpu: &Gpu,
    ops: &Ops,
    set: &GgufSet,
    model: &Qwen35Moe,
    il: usize,
    tokens: &[u32],
) -> Run35 {
    let layer = load_layer35(ops, set, model, il, MAX_CTX)
        .unwrap_or_else(|e| panic!("load layer {il}: {e}"));
    let scratch = Layer35::scratch(ops, &model.hp).expect("moe scratch");
    let n = model.hp.n_embd;
    let start = start_stream(model, il, tokens[0]);
    let pert: Vec<f32> = start
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1.0 + if i % 2 == 0 { NOISE } else { -NOISE }))
        .collect();
    let base = cpu_chain(model, il, start.clone(), tokens);
    let moved = cpu_chain(model, il, pert, tokens);

    // the device's stream: written once, then updated in place by the layer
    let res = ops.buf_f32(&start).expect("buffer");
    let mut cpu = start;
    let mut st = model.new_state();
    let mut run = Run35::default();
    for t in 0..tokens.len() {
        let pos = st.pos as usize;
        let before = cpu.clone();
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, None)
            .expect("layer");
        model.advance(&mut st);
        let mut g = Graph::new();
        layer.push(ops, &mut g, &scratch, &res, pos).expect("push");
        g.execute(gpu, None).expect("run");
        let dev = gpu.download_f32(&res, n).expect("read");
        record(
            &mut run,
            rel_err(&dev, &cpu),
            rel_err(&diff(&dev, &before), &diff(&cpu, &before)),
            norm(&diff(&cpu, &before)) / norm(&before),
            rel_err(&moved[t], &base[t]),
        );
    }
    run
}
