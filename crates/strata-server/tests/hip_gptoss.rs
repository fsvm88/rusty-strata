//! The HIP engine serving `gpt-oss` files (spec S24-R007, ADR 0025): greedy text equal to the CPU engine's, prefix
//! reuse by position rollback, and a slot file round trip, on every synthetic variant. Skips with a note without an AMD GPU.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::PathBuf;

use common::arch::{tokenizer_meta, write_fixture};
use common::hip::serves_like_the_cpu_engine;

fn variants() -> Vec<(&'static str, engine_common::GptOssOpts)> {
    vec![
        ("f32", engine_common::GptOssOpts::default()),
        (
            "mxfp4",
            engine_common::GptOssOpts {
                mxfp4: true,
                ..engine_common::GptOssOpts::default()
            },
        ),
    ]
}

fn fixture(tag: &str, mut opts: engine_common::GptOssOpts) -> PathBuf {
    opts.meta = tokenizer_meta();
    write_fixture(
        &format!("strata-hipgosrv-{tag}"),
        &engine_common::tiny_gptoss_opts(11, &opts),
    )
}

// covers S24-R007
#[test]
fn the_hip_engine_serves_gptoss_like_the_cpu_engine() {
    serves_like_the_cpu_engine("strata-hipgo", || {
        variants()
            .into_iter()
            .map(|(name, opts)| (name, fixture(name, opts)))
            .collect()
    });
}
