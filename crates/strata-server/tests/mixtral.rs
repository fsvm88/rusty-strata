//! S17d-R010 at the server boundary: the CPU engine loads a Mixtral file (`general.architecture = llama` with experts),
//! generates the same greedy tokens as the engine's own loop, saves and restores its sessions, and refuses MTP with a
//! plain message. The tokenizer is the gpt2 test vocabulary of the other fixtures: real Mixtral files use
//! the SPM tokenizer, which this engine cannot load yet (spec S17d-U7).
#![allow(missing_docs)]

// the tiny random Mixtral fixture from the engine tests (included from its file, not copied; tokenizer keys added
// through its `meta` hook)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::{Path, PathBuf};

use common::arch::{
    greedy_run, refuses_mtp, saves_and_restores_through_the_cpu_engine,
    serve_generates_engine_greedy, tokenizer_meta, write_fixture,
};
use common::generation::PROMPT;
use strata_engine::mixtral::Mixtral;
use strata_gguf::GgufSet;

/// Writes the tiny Mixtral model, with a tokenizer and chat template (the CPU engine needs both), to a unique file.
fn fixture(tag: &str) -> PathBuf {
    let bytes = engine_common::tiny_mixtral_opts(
        11,
        &engine_common::MixtralOpts {
            meta: tokenizer_meta(),
            ..engine_common::MixtralOpts::default()
        },
    );
    write_fixture(&format!("strata-mxsrv-{tag}"), &bytes)
}

/// The greedy continuation computed by the engine alone (no server, no cache, no chunking beyond the prompt).
fn engine_greedy(path: &Path, n: usize) -> Vec<u32> {
    let set = GgufSet::open(path).unwrap();
    let m = Mixtral::load(&set).unwrap();
    let mut st = m.new_state();
    greedy_run(
        &m,
        &mut st,
        &PROMPT,
        n,
        |m, s, t| m.forward_batch(s, t).unwrap(),
        |m, s, t| m.forward(s, t).unwrap(),
    )
}

// covers S17d-R010
#[test]
fn serve_generates_the_engine_greedy_tokens() {
    serve_generates_engine_greedy(&fixture("gen"), engine_greedy);
}

// covers S17d-R010
#[test]
fn mtp_is_refused_for_mixtral_with_a_message() {
    refuses_mtp(&fixture("refuse"), "mixtral", &["qwen4exp", "llama"]);
}

// covers S17d-R010
#[test]
fn a_session_saves_and_restores_through_the_cpu_engine() {
    saves_and_restores_through_the_cpu_engine("strata-mxsrv", &fixture("slot"), engine_greedy);
}
