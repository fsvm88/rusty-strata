//! S17b-R009 at the server boundary: the CPU engine loads a `qwen3moe` file, generates the same greedy tokens as the
//! engine's own loop, saves and restores its sessions, and refuses MTP with a plain message.
#![allow(missing_docs)]

// the tiny random qwen3moe fixture from the engine tests (included from its file, not copied; tokenizer keys added
// through its `extra` hook)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::{Path, PathBuf};

use common::arch::{
    greedy_run, refuses_mtp, saves_and_restores_through_the_cpu_engine,
    serve_generates_engine_greedy, tokenizer_meta, write_fixture,
};
use common::generation::PROMPT;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

/// Writes the tiny qwen3moe model, with a tokenizer and chat template (the CPU engine needs both), to a unique file.
fn fixture(tag: &str) -> PathBuf {
    let bytes = engine_common::tiny_qwen3moe_opts(
        11,
        &engine_common::Qwen3Opts {
            meta: tokenizer_meta(),
            ..engine_common::Qwen3Opts::default()
        },
    );
    write_fixture(&format!("strata-q3srv-{tag}"), &bytes)
}

/// The greedy continuation computed by the engine alone (no server, no cache, no chunking beyond the prompt).
fn engine_greedy(path: &Path, n: usize) -> Vec<u32> {
    let set = GgufSet::open(path).unwrap();
    let m = Qwen3Moe::load(&set).unwrap();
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

// covers S17b-R009
#[test]
fn serve_generates_the_engine_greedy_tokens() {
    serve_generates_engine_greedy(&fixture("gen"), engine_greedy);
}

// covers S17b-R009
#[test]
fn mtp_is_refused_for_qwen3moe_with_a_message() {
    refuses_mtp(&fixture("refuse"), "qwen3moe", &["qwen4exp", "qwen3moe"]);
}

// covers S17b-R009
#[test]
fn a_session_saves_and_restores_through_the_cpu_engine() {
    saves_and_restores_through_the_cpu_engine("strata-q3srv", &fixture("slot"), engine_greedy);
}
