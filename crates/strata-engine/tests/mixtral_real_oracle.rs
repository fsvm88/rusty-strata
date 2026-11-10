//! The real `mixtral` file against llama.cpp (spec S17d-R011, ADR 0005). This is the check S17d listed as missing: the
//! architecture had only synthetic fixtures because no loadable real file was on this machine.
//!
//! The reference is computed by hand with the oracle harness (`tools/oracle/README.md` section 9) on
//! `Mixtral-8x7B-Instruct-v0.1.Q2_K.gguf`, which is also the first real file that exercises the **Q2_K** weight type:
//!
//! ```text
//! "$SCRATCH/oracle/oracle_qwen3moe" /data/rusty-strata-models/Mixtral-8x7B-Instruct-v0.1.Q2_K.gguf \
//!     760 6511 314 9338 369 > "$SCRATCH/mixtral_real.logits"
//! STRATA_REAL_MIXTRAL=/data/rusty-strata-models/Mixtral-8x7B-Instruct-v0.1.Q2_K.gguf \
//!     STRATA_LLAMA_LOGITS="$SCRATCH/mixtral_real.logits" \
//!     cargo test --release -p strata-engine --test mixtral_real_oracle -- --ignored --nocapture
//! ```
//!
//! The oracle harness pins the configuration the engine reproduces: CPU, one thread, F32 K/V, flash attention off, all
//! tokens in one batch. The comparison is relative, as in `qwen3moe_real_oracle.rs`, against the model's own float-order
//! sensitivity measured by the same test, because two quantised implementations cannot be bit-equal.
#![allow(missing_docs)]
mod common;

use common::moe_trio::{self, Arch, ModelError, impl_engine};
use strata_engine::mixtral::Mixtral;
use strata_gguf::GgufSet;

struct MixtralArch;

impl Arch for MixtralArch {
    type Model<'a> = Mixtral<'a>;
    const LABEL: &'static str = "mixtral";
    fn load<'a>(set: &'a GgufSet) -> Result<Mixtral<'a>, ModelError> {
        Mixtral::load(set)
    }
}

impl_engine!(Mixtral);

// covers S17d-R011
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_MIXTRAL and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_mixtral_logits_match_llama_cpp() {
    moe_trio::real_oracle::<MixtralArch>(
        "real_mixtral_logits_match_llama_cpp",
        "STRATA_REAL_MIXTRAL",
    );
}
