//! Helpers shared by the `strata-engine` oracle integration tests: layer-trace collection and comparison against
//! `tools/oracle/dump_tensors` dumps, the nudge loop of the real-file noise floor, and the synthetic GGUF metadata and
//! fixture checks.
#![allow(dead_code, missing_docs)]

pub mod gguf;
pub mod trace;

/// Applies `nudge` to the hidden state before every layer `0..n_layer`, then returns the state after the last layer.
/// `layer` runs layer `il` on the current hidden state.
pub fn nudged_layers(
    n_layer: usize,
    mut hidden: Vec<f32>,
    nudge: &mut dyn FnMut(&mut [f32]),
    mut layer: impl FnMut(Vec<f32>, usize) -> Vec<f32>,
) -> Vec<f32> {
    for il in 0..n_layer {
        nudge(&mut hidden);
        hidden = layer(hidden, il);
    }
    hidden
}
