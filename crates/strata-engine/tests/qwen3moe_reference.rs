//! Independent f64 reference of the `qwen3moe` graph (spec S17b-R004), written from the formulas of S17b (not from the
//! engine's code). It shares only the GGUF reader and the dequantiser with the engine: its own RMS norm, matrix
//! products, NEOX RoPE, grouped causal attention with its own K/V history, softmax router with top-k and normalised
//! weights, SwiGLU experts, and tied or untied output head.
#![allow(missing_docs)]
mod common;

use common::Qwen3Opts;
use common::moe_trio::{self, Arch, Bias, Graph, ModelError, Reference, TOL, impl_engine};
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

/// The qwen3moe graph (spec S17b): NEOX RoPE, no QKV biases, per-head QK-norm, the output head is the token table when the
/// file has no `output.weight`, the selected probabilities renormalised, no shared expert.
struct Qwen3MoeArch;

impl Arch for Qwen3MoeArch {
    type Model<'a> = Qwen3Moe<'a>;
    const LABEL: &'static str = "qwen3moe";
    fn load<'a>(set: &'a GgufSet) -> Result<Qwen3Moe<'a>, ModelError> {
        Qwen3Moe::load(set)
    }
}

impl Reference for Qwen3MoeArch {
    /// The graph switches (see the doc comment above).
    const GRAPH: Graph = Graph {
        tmp: "strata-q3ref",
        neox: true,
        bias: Bias::Absent,
        qk_norm: true,
        tied_output: true,
        renorm: true,
        shared_expert: false,
    };
}

impl_engine!(Qwen3Moe);

/// Engine logits (fed token by token) against the reference, row by row, within `tol` relative to the reference value.
fn compare(bytes: &[u8], tag: &str, tol: f64) -> f64 {
    moe_trio::compare::<Qwen3MoeArch>(bytes, tag, tol)
}

// covers S17b-R004
#[test]
fn untied_model_matches_the_f64_reference_at_every_position() {
    let worst = compare(&common::tiny_qwen3moe_bytes(3), "untied", TOL);
    eprintln!("qwen3moe untied: worst relative error {worst:e}");
}

// covers S17b-R004 (the tied-embedding case of S17b-R002)
#[test]
fn tied_model_matches_the_f64_reference_at_every_position() {
    let bytes = common::tiny_qwen3moe_opts(
        9,
        &Qwen3Opts {
            omit: vec!["output.weight".into()],
            ..Qwen3Opts::default()
        },
    );
    let worst = compare(&bytes, "tied", TOL);
    eprintln!("qwen3moe tied: worst relative error {worst:e}");
}

// covers S17b-R008
#[test]
fn quantised_model_stays_close_to_the_reference_and_keeps_the_greedy_token() {
    // The reference applies ggml's Q8_0 activation rule to the large products (`q8_0_activation`), as the engine's integer
    // kernels do. Without that rule the f64 products of the dequantised weights differ by 8.5% of the largest logit on
    // this seed (measured); with it the drift is 8.4e-8. The bound is a guard against gross errors, not a
    // precision claim: 10% of the largest logit. The greedy token may change only where the reference's top-two margin
    // is inside twice that bound (the flip count is printed).
    let bytes = common::tiny_qwen3moe_opts(
        55,
        &Qwen3Opts {
            quantised: true,
            ..Qwen3Opts::default()
        },
    );
    moe_trio::quantised::<Qwen3MoeArch>(&bytes);
}
