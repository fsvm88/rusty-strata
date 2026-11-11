//! The dense `qwen3` (spec S17-R008, queue item Q1) against llama.cpp: the synthetic dense model of
//! `common::tiny_qwen3_dense_opts` (the `qwen3moe` attention with a dense SwiGLU FFN of width 96 in every layer), F32 and
//! Q8_0. The oracle output is committed in `testdata/oracle/qwen3_dense_synth_{f32,q8_f32}.txt` with a provenance header;
//! the GGUF it was computed on is regenerated here and not committed, and its SHA-256 is in the header, so the test fails
//! if the generator changes without the fixture being regenerated (tools/oracle/README.md, section 2: the same recipe as
//! `qwen3moe`, with `write_oracle_gguf` of this file).
#![allow(missing_docs)]
mod common;

use common::Qwen3Opts;
use common::moe_trio::{self, Fixture, ModelError, impl_engine};
use sha2::{Digest, Sha256};
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

const ORACLE_SEED: u64 = 3;
const Q8_SEED: u64 = 55;
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/qwen3_dense_synth_f32.txt"
);
const FIXTURE_Q8: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/qwen3_dense_synth_q8_f32.txt"
);
/// Absolute tolerance on every logit (the `qwen3moe` oracle's, 1e-4).
const TOL: f32 = 1e-4;

struct Qwen3DenseArch;

impl moe_trio::Arch for Qwen3DenseArch {
    type Model<'a> = Qwen3Moe<'a>;
    const LABEL: &'static str = "qwen3";
    fn load<'a>(set: &'a GgufSet) -> Result<Qwen3Moe<'a>, ModelError> {
        Qwen3Moe::load(set)
    }
}

impl_engine!(Qwen3Moe);

fn bytes_for(seed: u64, quantised: bool) -> Vec<u8> {
    common::tiny_qwen3_dense_opts(
        seed,
        &Qwen3Opts {
            quantised,
            meta: moe_trio::oracle_meta(),
            ..Qwen3Opts::default()
        },
    )
}

fn check(fixture: &str, bytes: &[u8], what: &str) {
    let fx = Fixture::parse(&std::fs::read_to_string(fixture).expect("oracle fixture"));
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        fx.get("gguf_sha256"),
        "{what} changed: regenerate testdata/oracle (tools/oracle/README.md)"
    );
    let (worst, failures) = moe_trio::oracle_logits::<Qwen3DenseArch>(&fx, bytes, TOL);
    eprintln!(
        "{what} vs llama.cpp: worst absolute logit difference {worst:e} over {} positions",
        fx.tokens().len()
    );
    assert!(
        failures.is_empty(),
        "{} mismatches, first: {:?}",
        failures.len(),
        failures.first()
    );
}

/// Regenerates the oracle inputs. `STRATA_ORACLE_GGUF_OUT=/path/q3d.gguf` (F32, seed 3) and
/// `STRATA_ORACLE_GGUF_Q8_OUT=/path/q3d_q8.gguf` (Q8_0, seed 55).
#[test]
#[ignore = "writes the oracle input; see tools/oracle/README.md"]
fn write_oracle_gguf() {
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_OUT") {
        std::fs::write(out, bytes_for(ORACLE_SEED, false)).unwrap();
    }
    if let Some(out) = std::env::var_os("STRATA_ORACLE_GGUF_Q8_OUT") {
        std::fs::write(out, bytes_for(Q8_SEED, true)).unwrap();
    }
}

// covers S17-R008
#[test]
fn dense_f32_logits_and_top1_match_the_llama_cpp_oracle() {
    check(FIXTURE, &bytes_for(ORACLE_SEED, false), "dense qwen3 F32");
}

// covers S17-R008
#[test]
fn dense_q8_0_logits_match_the_llama_cpp_oracle() {
    check(FIXTURE_Q8, &bytes_for(Q8_SEED, true), "dense qwen3 Q8_0");
}
