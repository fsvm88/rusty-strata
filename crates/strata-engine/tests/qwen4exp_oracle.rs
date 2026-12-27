//! Layer-level parity of the reference engine with llama.cpp on `qwen4exp` (Swift 1.5 IQ2_XS): needs the model and an
//! oracle dump.
//!
//! STRATA_TEST_SWIFT = path of the first Swift shard; STRATA_ORACLE_DUMPS_4E_4E = directory written by
//! `tools/oracle/dump_tensors` for the prompt ids 760,6511,314,9338,369 (see tools/README.md). Run with `--release`.
#![allow(missing_docs)]

mod support;

use strata_testkit as common;

use common::oracle::{DUMP_PROMPT as PROMPT, read_dump};
use std::path::{Path, PathBuf};
use strata_engine::attention::KvFormat;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;
use support::trace::{check_next_token, collect, compare};

// covers S04-R010
// covers S04-R011
// covers S04-R030
// covers S04-R040
// covers S04-R050
#[test]
fn qwen4exp_layers_match_llama_cpp() {
    let (Some(model), Some(dumps)) = (
        std::env::var_os("STRATA_TEST_SWIFT"),
        std::env::var_os("STRATA_ORACLE_DUMPS_4E"),
    ) else {
        eprintln!("SKIP: STRATA_TEST_SWIFT / STRATA_ORACLE_DUMPS_4E not set");
        return;
    };
    let dumps = PathBuf::from(dumps);
    let set = GgufSet::open(Path::new(&model)).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let mut st = m.new_state_with(KvFormat::F32);
    let (traces, last) = collect(&PROMPT, |t, tr| m.forward(&mut st, t, tr).unwrap());
    let worst = compare(&traces, PROMPT.len(), |n| read_dump(&dumps, n));
    // next-token distribution vs the oracle's: the model-level criterion is distributional, not elementwise (see S11).
    let (want, _) = read_dump(&dumps, "result_output")
        .map(|(_, d)| (d, ()))
        .unwrap();
    // llama.cpp vs itself (flash-attention on/off) on this model: KL 2.6e-2, rel_l2 9.8e-2 (measured)
    check_next_token(&want, &last, 11751, 4e-2, &worst);
}
