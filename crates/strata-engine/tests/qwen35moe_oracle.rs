//! Layer-level parity of the reference engine with llama.cpp on `qwen35moe` (needs the model and an oracle dump).
//!
//! STRATA_TEST_QWEN35 = path of Qwen3.6-35B-A3B-UD-IQ2_M.gguf; STRATA_ORACLE_DUMPS = directory written by
//! `tools/oracle/dump_tensors` for the prompt ids 760,6511,314,9338,369 (see tools/README.md). Run with `--release`.
#![allow(missing_docs)]

mod support;

use strata_testkit as common;

use common::oracle::{DUMP_PROMPT as PROMPT, read_dump};
use std::path::{Path, PathBuf};
use strata_engine::attention::KvFormat;
use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;
use support::trace::{check_next_token, collect, compare};

// covers S04-R010
// covers S04-R030
// covers S04-R040
#[test]
fn layers_match_llama_cpp() {
    let (Some(model), Some(dumps)) = (
        std::env::var_os("STRATA_TEST_QWEN35"),
        std::env::var_os("STRATA_ORACLE_DUMPS"),
    ) else {
        eprintln!("SKIP: STRATA_TEST_QWEN35 / STRATA_ORACLE_DUMPS not set");
        return;
    };
    let dumps = PathBuf::from(dumps);
    let set = GgufSet::open(Path::new(&model)).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let kv = if std::env::var_os("STRATA_TEST_KV_F32").is_some() {
        KvFormat::F32
    } else {
        KvFormat::F16
    };
    let mut st = m.new_state_with(kv);
    let (traces, last) = collect(&PROMPT, |t, tr| m.forward(&mut st, t, tr).unwrap());
    let worst = compare(&traces, PROMPT.len(), |n| read_dump(&dumps, n));
    // next-token distribution vs the oracle's: llama.cpp itself differs from itself by KL ~2e-3 / rel_l2 ~3.5e-2 when only
    // flash-attention is toggled (measured), so the model-level criterion is distributional, not elementwise.
    let (want, _) = read_dump(&dumps, "result_output")
        .map(|(_, d)| (d, ()))
        .unwrap();
    check_next_token(&want, &last, 11751, 1e-2, &worst);
}
