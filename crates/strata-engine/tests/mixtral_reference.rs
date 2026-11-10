//! Independent f64 reference of the Mixtral graph (spec S17d-R004), written from the formulas of S17d (not from the
//! engine's code). It shares only the GGUF reader and the dequantiser with the engine: its own RMS norm, matrix products
//! with the QKV biases, NORM (adjacent-pair) RoPE without a norm, grouped causal attention with its own K/V history, a
//! softmax router whose selected weights are divided by their sum, SwiGLU experts, and no shared expert. The output head
//! is `output.weight`, or the token table when the file has none (the reference's tied fallback, S17d-R002).
#![allow(missing_docs)]
mod common;

use common::MixtralOpts;
use common::moe_trio::{self, Arch, Bias, Graph, ModelError, Reference, TOL, impl_engine};
use strata_engine::mixtral::Mixtral;
use strata_gguf::GgufSet;

/// The Mixtral graph (spec S17d): NORM RoPE, optional QKV biases (zeros where the file has none), no QK-norm, the output
/// head is the token table when the file has no `output.weight`, the selected probabilities renormalised, no shared expert.
struct MixtralArch;

impl Arch for MixtralArch {
    type Model<'a> = Mixtral<'a>;
    const LABEL: &'static str = "mixtral";
    fn load<'a>(set: &'a GgufSet) -> Result<Mixtral<'a>, ModelError> {
        Mixtral::load(set)
    }
}

impl Reference for MixtralArch {
    /// The graph switches (see the doc comment above).
    const GRAPH: Graph = Graph {
        tmp: "strata-mxref",
        neox: false,
        bias: Bias::Optional,
        qk_norm: false,
        tied_output: true,
        renorm: true,
        shared_expert: false,
    };
}

impl_engine!(Mixtral);

/// Engine logits (fed token by token) against the reference, row by row, within `tol` relative to the reference value.
fn compare(bytes: &[u8], tag: &str, tol: f64) -> f64 {
    moe_trio::compare::<MixtralArch>(bytes, tag, tol)
}

// covers S17d-R004
#[test]
fn model_matches_the_f64_reference_at_every_position() {
    let worst = compare(&common::tiny_mixtral_bytes(3), "f32", TOL);
    eprintln!("mixtral: worst relative error {worst:e}");
}

// covers S17d-R004
#[test]
fn a_second_seed_matches_the_f64_reference_too() {
    // a different random model, so a fixed-point coincidence of one file cannot carry the check
    let worst = compare(&common::tiny_mixtral_bytes(91), "f32b", TOL);
    eprintln!("mixtral seed 91: worst relative error {worst:e}");
}

// covers S17d-R002
#[test]
fn a_file_without_output_weight_uses_the_token_table_as_the_output_head() {
    // the tied fallback: the reference and the engine both read the token table as the output head
    let bytes = common::tiny_mixtral_opts(
        7,
        &MixtralOpts {
            omit: vec!["output.weight".into()],
            ..MixtralOpts::default()
        },
    );
    let worst = compare(&bytes, "tied", TOL);
    eprintln!("mixtral tied output: worst relative error {worst:e}");
}

// covers S17d-R008
// Measured (spec S17d-U6, closed): without the Q8_0 activation rule this test's drift is 27% of the largest
// logit on this seed; with it, 5.6e-8. The engine's logits are the oracle-checked ones (tests/mixtral_oracle.rs).
#[test]
fn quantised_model_stays_close_to_the_reference_and_keeps_the_greedy_token() {
    // The reference applies ggml's Q8_0 activation rule to the large products (`q8_0_activation`), as the engine's integer
    // kernels do; without it the f64 product of the dequantised weights differs by 27% of the largest logit (measured).
    // The bound is a guard against gross errors, not a precision claim: 10% of the largest logit. The greedy token may
    // change only where the reference's top-two margin is inside twice that bound (the flip count is printed).
    let bytes = common::tiny_mixtral_opts(
        55,
        &MixtralOpts {
            quantised: true,
            ..MixtralOpts::default()
        },
    );
    moe_trio::quantised::<MixtralArch>(&bytes);
}
