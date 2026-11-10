//! The real `qwen2moe` file against llama.cpp (spec S17c-R011, ADR 0005). This is the check S17c listed as missing: the
//! architecture had only synthetic fixtures because no loadable real file was on this machine.
//!
//! The reference is computed by hand with the oracle harness (`tools/oracle/README.md` section 9) on
//! `Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf`, the first real file that exercises the **Q2_K and Q3_K** weight types (it was a
//! Q2_K/Q3_K/IQ4_NL/Q6_K/F32 mix, so it only loaded once type 11 was supported):
//!
//! ```text
//! "$SCRATCH/oracle/oracle_qwen3moe" /data/rusty-strata-models/Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf \
//!     760 6511 314 9338 369 > "$SCRATCH/qwen2moe_real.logits"
//! STRATA_REAL_QWEN2MOE=/data/rusty-strata-models/Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf \
//!     STRATA_LLAMA_LOGITS="$SCRATCH/qwen2moe_real.logits" \
//!     cargo test --release -p strata-engine --test qwen2moe_real_oracle -- --ignored --nocapture
//! ```
//!
//! The oracle harness pins the configuration the engine reproduces: CPU, one thread, F32 K/V, flash attention off, all
//! tokens in one batch. The comparison is relative, as in `qwen3moe_real_oracle.rs`, against the model's own float-order
//! sensitivity measured by the same test, because two quantised implementations cannot be bit-equal.
#![allow(missing_docs)]
mod common;

use common::moe_trio::{self, Arch, ModelError, impl_engine};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_gguf::GgufSet;

struct Qwen2MoeArch;

impl Arch for Qwen2MoeArch {
    type Model<'a> = Qwen2Moe<'a>;
    const LABEL: &'static str = "qwen2moe";
    fn load<'a>(set: &'a GgufSet) -> Result<Qwen2Moe<'a>, ModelError> {
        Qwen2Moe::load(set)
    }
}

impl_engine!(Qwen2Moe);

// covers S17c-R011
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_QWEN2MOE and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_qwen2moe_logits_match_llama_cpp() {
    moe_trio::real_oracle::<Qwen2MoeArch>(
        "real_qwen2moe_logits_match_llama_cpp",
        "STRATA_REAL_QWEN2MOE",
    );
}
