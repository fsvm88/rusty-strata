//! Independent f64 reference of the `qwen2moe` graph (spec S17c-R004), written from the formulas of S17c (not from the
//! engine's code). It shares only the GGUF reader and the dequantiser with the engine: its own RMS norm, matrix products
//! with the QKV biases, NEOX RoPE without a norm, grouped causal attention with its own K/V history, a softmax router whose
//! selected weights are not renormalised, SwiGLU experts, and the sigmoid-gated shared expert.
#![allow(missing_docs)]
mod common;

use common::Qwen2Opts;
use common::moe_trio::{self, Arch, Bias, Graph, ModelError, Reference, TOL, impl_engine};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_gguf::GgufSet;

/// The qwen2moe graph (spec S17c): NEOX RoPE, required QKV biases, no QK-norm, `output.weight` required, the selected
/// probabilities not renormalised, plus the sigmoid-gated shared expert.
struct Qwen2MoeArch;

impl Arch for Qwen2MoeArch {
    type Model<'a> = Qwen2Moe<'a>;
    const LABEL: &'static str = "qwen2moe";
    fn load<'a>(set: &'a GgufSet) -> Result<Qwen2Moe<'a>, ModelError> {
        Qwen2Moe::load(set)
    }
}

impl Reference for Qwen2MoeArch {
    /// The graph switches (see the doc comment above).
    const GRAPH: Graph = Graph {
        tmp: "strata-q2ref",
        neox: true,
        bias: Bias::Required,
        qk_norm: false,
        tied_output: false,
        renorm: false,
        shared_expert: true,
    };
}

impl_engine!(Qwen2Moe);

/// Engine logits (fed token by token) against the reference, row by row, within `tol` relative to the reference value.
fn compare(bytes: &[u8], tag: &str, tol: f64) -> f64 {
    moe_trio::compare::<Qwen2MoeArch>(bytes, tag, tol)
}

// covers S17c-R004
#[test]
fn model_matches_the_f64_reference_at_every_position() {
    let worst = compare(&common::tiny_qwen2moe_bytes(3), "f32", TOL);
    eprintln!("qwen2moe: worst relative error {worst:e}");
}

// covers S17c-R004
#[test]
fn a_second_seed_matches_the_f64_reference_too() {
    // a different random model, so a fixed-point coincidence of one file cannot carry the check
    let worst = compare(&common::tiny_qwen2moe_bytes(91), "f32b", TOL);
    eprintln!("qwen2moe seed 91: worst relative error {worst:e}");
}

// covers S17c-R008
#[test]
fn quantised_model_stays_close_to_the_reference_and_keeps_the_greedy_token() {
    // The reference applies ggml's Q8_0 activation rule to the large products (`q8_0_activation`), as the engine's integer
    // kernels do. Without that rule the f64 products of the dequantised weights differ by 7.5% of the largest logit on
    // this seed (measured); with it the drift is 7.8e-8. The bound is a guard against gross errors, not a
    // precision claim: 10% of the largest logit. The greedy token may change only where the reference's top-two margin
    // is inside twice that bound (the flip count is printed).
    let bytes = common::tiny_qwen2moe_opts(
        55,
        &Qwen2Opts {
            quantised: true,
            ..Qwen2Opts::default()
        },
    );
    moe_trio::quantised::<Qwen2MoeArch>(&bytes);
}
