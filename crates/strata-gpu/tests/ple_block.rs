//! The per-layer-embedding block of qwen4exp on the device (spec S19-R097, G6h), against the engine's own block.
//!
//! The engine's `ple_block` is private, so the block is checked through the engine's `forward_layers`, which runs it for
//! layers `1..` before the layer's body, and through its trace (`ple_gate`, `ple_gated_value`, `ple_conv_out`, the
//! block's intermediates) and its history (`SeqState4::ple_hist`). The device layer that holds the block (its
//! [`Layer4::ple`]) is compared stage by stage, with the same tokens, and then the whole layer is run per token and
//! chained as in `layer4.rs`. Three configurations put the block on layer 1 (linear, the device's key and value as BF16
//! and as F16) and on layer 2 (linear in the default pattern, F32 key and value). Every run is 12 tokens: the conv taps
//! reach 3 and 6 tokens back (kernel 3, dilation 3, from the file), so the history is what the last tokens check.
//!
//! Mutations of `shaders/ple.wgsl` (the square root of the gate removed; the history shift skipped) were run by hand, and
//! each one fails all three tests here (S19-R097).

mod common;

use common::layer4_run::{BOUND, MAX_CTX, NOISE, chained, feed_ple};
use common::qwen4::{Cfg4, Kinds4, set_of};
use common::{gpu_or_skip, rel_err};
use strata_engine::model::Tracer;
use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_gguf::GgmlType;
use strata_gpu::{Gpu, Graph, Layer4, Ops, load_layer4};

/// Twelve tokens of every run.
const TOKENS: [u32; 12] = [3, 17, 42, 5, 88, 0, 61, 9, 33, 70, 14, 52];
/// Bound of each block stage (the gates, the gated values, the conv output, the history), relative to the stage's
/// largest value, per token. The stages differ from the engine only by float rounding (the f32 norm sums, the device's
/// `exp` and `sqrt`); a semantic error (a skipped shift, a wrong gate) is orders of magnitude larger.
const STAGE_BOUND: f64 = 1e-4;

/// Collects the engine's block trace of one layer.
#[derive(Default)]
struct Grab {
    stages: Vec<(String, Vec<f32>)>,
}

impl Tracer for Grab {
    fn trace(&mut self, name: &str, data: &[f32]) {
        if name.starts_with("ple_") {
            self.stages.push((name.to_owned(), data.to_vec()));
        }
    }
}

impl Grab {
    fn get(&self, name: &str) -> &[f32] {
        &self
            .stages
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("the engine traced no {name}"))
            .1
    }
}

/// The engine's own sensitivity at one token: the relative change of the layer's output when its input (`res_in`, the
/// stream before the layer, with `st` the state before the token) is perturbed by `NOISE` on alternate values. A token
/// whose sensitivity is above `BOUND` sits at a discontinuity of the engine (a MoE top-k change, a near tie), where a
/// float-rounding difference moves the output by the same amount; the device is judged against that floor there.
fn cpu_sensitivity(model: &Qwen4Exp, st: &SeqState4, il: usize, res_in: &[f32], tok: u32) -> f64 {
    let mut base = res_in.to_vec();
    let mut sb = st.clone();
    model
        .forward_layers(&mut sb, &mut base, il..il + 1, tok, None)
        .expect("base");
    let mut pert: Vec<f32> = res_in
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1.0 + if i % 2 == 0 { NOISE } else { -NOISE }))
        .collect();
    let mut sp = st.clone();
    model
        .forward_layers(&mut sp, &mut pert, il..il + 1, tok, None)
        .expect("perturbed");
    rel_err(&pert, &base)
}

/// Whether a token's device stream error is inside the bound: below `BOUND`, or no larger than twice the engine's own
/// sensitivity at that token (see [`cpu_sensitivity`]).
fn inside(stream: f64, sens: f64) -> bool {
    stream < BOUND || stream <= 2.0 * sens
}

/// The configurations: the block's layer, the layer pattern (`interval`), and the type of its key and value.
fn configs() -> Vec<(&'static str, Cfg4)> {
    vec![
        (
            "PLE on layer 1, BF16 key and value",
            Cfg4 {
                ple_layer: Some(1),
                interval: 4,
                ple_type: GgmlType::Bf16,
                ..Cfg4::base(31, Kinds4::a(), GgmlType::Bf16)
            },
        ),
        (
            "PLE on layer 1, F16 key and value",
            Cfg4 {
                ple_layer: Some(1),
                interval: 4,
                ple_type: GgmlType::F16,
                ..Cfg4::base(37, Kinds4::b(), GgmlType::F16)
            },
        ),
        (
            "PLE on layer 2, F32 key and value",
            Cfg4 {
                ple_layer: Some(2),
                ..Cfg4::base(41, Kinds4::a(), GgmlType::Bf16)
            },
        ),
    ]
}

/// Worst stage errors of one run.
#[derive(Default, Debug, Clone, Copy)]
struct Stages {
    gates: f64,
    gated: f64,
    conv: f64,
    hist: f64,
    /// The stream after the whole layer: the worst error over the tokens inside the bound (the engine is smooth there).
    stream: f64,
    /// The worst error of the tokens where the engine itself is sensitive (its sensitivity above `BOUND`), as the
    /// ratio of the device error to that sensitivity (at most 2 is the judgement, see [`inside`]).
    discontinuous_ratio: f64,
    /// Tokens where the engine is sensitive (a discontinuity of the fixture; reported, not a failure).
    discontinuous: usize,
    /// Whether every token is inside the judgement of [`inside`].
    all_inside: bool,
}

/// Per-token stage run of the block's layer `il`: the engine's trace and history against the device block, token by
/// token, with the layer run in full on the device so the stream is checked too.
fn stages_per_token(gpu: &Gpu, ops: &Ops, cfg: &Cfg4, label: &str) -> Stages {
    let il = cfg.ple_layer.expect("a PLE configuration");
    let set = set_of(cfg);
    let model = Qwen4Exp::load(&set).expect("engine load");
    let layer = load_layer4(ops, &set, &model, il, MAX_CTX)
        .unwrap_or_else(|e| panic!("{label}: load layer {il}: {e}"));
    assert!(
        layer.runs_ple(),
        "{label}: device layer {il} runs the block"
    );
    let scratch = Layer4::scratch(ops, &model.hp).expect("moe scratch");
    let n = model.hp.hc * model.hp.n_embd;
    let mut st = model.new_state();
    let mut worst = Stages {
        all_inside: true,
        ..Stages::default()
    };
    for &tok in &TOKENS {
        let mut cpu = model.embed(&mut st, tok, None).expect("embed");
        for l in 0..il {
            model
                .forward_layers(&mut st, &mut cpu, l..l + 1, tok, None)
                .expect("lower layer");
        }
        let res_in = cpu.clone();
        let pos = st.pos as usize;
        let mut grab = Grab::default();
        let sens = cpu_sensitivity(&model, &st, il, &res_in, tok);
        model
            .forward_layers(&mut st, &mut cpu, il..il + 1, tok, Some(&mut grab))
            .expect("layer");
        feed_ple(gpu, &model, &layer, &st, tok);
        model.advance(&mut st, tok);

        let res = ops.buf_f32(&res_in).expect("buffer");
        let mut g = Graph::new();
        layer.push(ops, &mut g, &scratch, &res, pos).expect("push");
        g.execute(gpu, None).expect("run");
        let dev = gpu.download_f32(&res, n).expect("read");
        let block = layer.ple().expect("the block");
        let stages = block.read_stages(ops).expect("stages");
        let hist = block.read_hist(ops).expect("history");

        worst.gates = worst
            .gates
            .max(rel_err(&stages.gates, grab.get(&format!("ple_gate-{il}"))));
        worst.gated = worst.gated.max(rel_err(
            &stages.gated,
            grab.get(&format!("ple_gated_value-{il}")),
        ));
        worst.conv = worst.conv.max(rel_err(
            &stages.conv,
            grab.get(&format!("ple_conv_out-{il}")),
        ));
        worst.hist = worst.hist.max(rel_err(&hist, &st.ple_hist));
        let err = rel_err(&dev, &cpu);
        if sens < BOUND {
            worst.stream = worst.stream.max(err);
        } else {
            worst.discontinuous += 1;
            worst.discontinuous_ratio = worst.discontinuous_ratio.max(err / sens);
        }
        worst.all_inside &= inside(err, sens);
    }
    eprintln!(
        "ple {label} (layer {il}, {} tokens): gates {:.2e}, gated {:.2e}, conv {:.2e}, history {:.2e}; stream {:.2e} over the smooth tokens; {} sensitive token(s), device error / engine sensitivity {:.2}",
        TOKENS.len(),
        worst.gates,
        worst.gated,
        worst.conv,
        worst.hist,
        worst.stream,
        worst.discontinuous,
        worst.discontinuous_ratio
    );
    worst
}

// covers S19-R097
#[test]
fn ple_block_stages_match_the_engine_per_token() {
    let Some(gpu) = gpu_or_skip("ple_block_stages_match_the_engine_per_token") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (label, cfg) in configs() {
        let s = stages_per_token(&gpu, &ops, &cfg, label);
        for (name, v) in [
            ("gates", s.gates),
            ("gated", s.gated),
            ("conv", s.conv),
            ("history", s.hist),
        ] {
            assert!(
                v < STAGE_BOUND,
                "{label}: {name} relative error {v:.3e} over {STAGE_BOUND:.0e}"
            );
        }
        assert!(
            s.stream < BOUND,
            "{label}: stream after the layer {:.3e} over {BOUND:.0e} on the smooth tokens",
            s.stream
        );
        assert!(
            s.all_inside,
            "{label}: a token's stream error is above twice the engine's own sensitivity there"
        );
    }
}

// covers S19-R097
#[test]
fn ple_layer_chained_matches_the_engine() {
    let Some(gpu) = gpu_or_skip("ple_layer_chained_matches_the_engine") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (label, cfg) in configs() {
        let il = cfg.ple_layer.expect("a PLE configuration");
        let set = set_of(&cfg);
        let model = Qwen4Exp::load(&set).expect("engine load");
        let ch = chained(&gpu, &ops, &set, &model, il, &TOKENS);
        eprintln!(
            "ple chained {label} (layer {il}, {} tokens): stream {:.2e}, contribution {:.2e}, CPU noise floor {:.2e}",
            TOKENS.len(),
            ch.stream,
            ch.delta,
            ch.noise
        );
        assert!(
            ch.stream < BOUND,
            "{label}: chained stream {:.3e} over {BOUND:.0e}",
            ch.stream
        );
    }
}

// covers S19-R097
#[test]
fn ple_history_resets_with_the_layer() {
    let Some(gpu) = gpu_or_skip("ple_history_resets_with_the_layer") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let (label, cfg) = configs().remove(0);
    let il = cfg.ple_layer.expect("PLE");
    let set = set_of(&cfg);
    let model = Qwen4Exp::load(&set).expect("engine load");
    let layer = load_layer4(&ops, &set, &model, il, MAX_CTX).expect("load");
    let scratch = Layer4::scratch(&ops, &model.hp).expect("moe scratch");
    let n = model.hp.hc * model.hp.n_embd;
    // One sequence of `toks`, from a fresh CPU state, on the device layer that is already in its state: returns the
    // worst stream error over the tokens.
    // returns the worst stream error over the tokens, and whether every token is inside the judgement of `inside`
    let sequence = |toks: &[u32]| -> (f64, bool) {
        let mut st = model.new_state();
        let mut worst = 0f64;
        let mut all = true;
        for &tok in toks {
            let mut cpu = model.embed(&mut st, tok, None).expect("embed");
            for l in 0..il {
                model
                    .forward_layers(&mut st, &mut cpu, l..l + 1, tok, None)
                    .expect("lower layer");
            }
            let pos = st.pos as usize;
            let res_in = cpu.clone();
            let sens = cpu_sensitivity(&model, &st, il, &res_in, tok);
            model
                .forward_layers(&mut st, &mut cpu, il..il + 1, tok, None)
                .expect("layer");
            feed_ple(&gpu, &model, &layer, &st, tok);
            model.advance(&mut st, tok);
            let res = ops.buf_f32(&res_in).expect("buffer");
            let mut g = Graph::new();
            layer.push(&ops, &mut g, &scratch, &res, pos).expect("push");
            g.execute(&gpu, None).expect("run");
            let dev = gpu.download_f32(&res, n).expect("read");
            let err = rel_err(&dev, &cpu);
            worst = worst.max(err);
            all &= inside(err, sens);
        }
        (worst, all)
    };
    let (first, first_ok) = sequence(&TOKENS[..8]);
    // the device layer goes back to position 0 (its PLE history and its mixer state are zeroed); a second sequence from
    // other tokens must then match the engine, which a leaked history would not
    layer.reset(&ops);
    let (second, second_ok) = sequence(&[7, 8, 9, 10, 11, 12, 13, 14]);
    eprintln!("ple reset {label}: first sequence stream {first:.2e}, after reset {second:.2e}");
    assert!(
        first_ok && second_ok,
        "{label}: stream error first {first:.3e}, after reset {second:.3e}: a token is above twice the engine's sensitivity"
    );
}
