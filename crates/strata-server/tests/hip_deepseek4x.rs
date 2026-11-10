//! The HIP engine serving `deepseek4` and `deepseek41` files through the matvec offload (spec S24-R010, ADR 0025): greedy text equal to the CPU engine's, prefix
//! reuse by position rollback, and a slot file round trip, on every synthetic variant. Skips with a note without an AMD GPU.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::PathBuf;

use common::arch::{tokenizer_meta, write_fixture};
use common::hip::serves_like_the_cpu_engine;

fn files() -> Vec<(&'static str, PathBuf)> {
    let v4 = write_fixture(
        "strata-hipd4srv",
        &engine_common::tiny_deepseek4_opts(
            13,
            &engine_common::Deepseek4Opts {
                meta: tokenizer_meta(),
                ..engine_common::Deepseek4Opts::default()
            },
        ),
    );
    let v41 = write_fixture(
        "strata-hipd41srv",
        &engine_common::tiny_deepseek41_opts(
            13,
            &engine_common::Deepseek41Opts {
                meta: tokenizer_meta(),
                ..engine_common::Deepseek41Opts::default()
            },
        ),
    );
    vec![("v4", v4), ("v41", v41)]
}

// covers S24-R010
#[test]
fn the_hip_engine_serves_deepseek4_and_41_like_the_cpu_engine() {
    serves_like_the_cpu_engine("strata-hipd4x", files);
}
