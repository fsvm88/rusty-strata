//! The HIP engine serving `deepseek2` / `deepseek32` files (spec S24-R004, ADR 0025): greedy text equal to the CPU engine's, prefix
//! reuse by position rollback, and a slot file round trip, on every synthetic variant. Skips with a note without an AMD GPU.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::PathBuf;

use common::arch::{tokenizer_meta, write_fixture};
use common::hip::serves_like_the_cpu_engine;

fn variants() -> Vec<(&'static str, engine_common::Deepseek2Opts)> {
    let d = engine_common::Deepseek2Opts::default;
    vec![
        ("v2", d()),
        ("lite", engine_common::Deepseek2Opts { lite: true, ..d() }),
        ("v3", engine_common::Deepseek2Opts { v3: true, ..d() }),
        ("v32", engine_common::Deepseek2Opts { dsa: true, ..d() }),
    ]
}

fn fixture(tag: &str, mut opts: engine_common::Deepseek2Opts) -> PathBuf {
    opts.meta = tokenizer_meta();
    write_fixture(
        &format!("strata-hipds2srv-{tag}"),
        &engine_common::tiny_deepseek2_opts(11, &opts),
    )
}

// covers S24-R004
#[test]
fn the_hip_engine_serves_deepseek2_like_the_cpu_engine() {
    serves_like_the_cpu_engine("strata-hipds2", || {
        variants()
            .into_iter()
            .map(|(name, opts)| (name, fixture(name, opts)))
            .collect()
    });
}
