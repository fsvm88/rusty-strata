//! The real `qwen3moe` file against llama.cpp (spec S17b-R010, ADR 0005). This is the check CLAUDE.md lists as missing:
//! "`qwen3moe` (one real file, not checked against llama.cpp)".
//!
//! Unlike `qwen3moe_oracle.rs` (a synthetic committed fixture, checked in CI), the reference output here is computed by
//! hand with llama.cpp's own loader on the real file and passed in, because the file is 17 GB and the build is not part
//! of the repo (tools/oracle/README.md, section 9):
//!
//! ```text
//! "$SCRATCH/oracle/oracle_qwen3moe" /var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf \
//!     760 6511 314 9338 369 > "$SCRATCH/qwen3moe_real.logits" 2> "$SCRATCH/qwen3moe_real.log"
//! STRATA_REAL_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf \
//!     STRATA_LLAMA_LOGITS="$SCRATCH/qwen3moe_real.logits" \
//!     cargo test --release -p strata-engine --test qwen3moe_real_oracle -- --ignored --nocapture
//! ```
//!
//! The oracle harness pins the configuration the engine must reproduce to be comparable: CPU only, one thread, F32 K/V,
//! flash attention off, all tokens in one batch. The engine reads the prompt as one `forward_batch`, which is bit-identical
//! to the token-by-token read (S09-R001). The comparison is relative, against the row's own scale, because a 30B MoE's
//! logits are large (hundreds) and an absolute bound would be meaningless; the top-1 token must agree on every row.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_trio::{self, Arch, ModelError};
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

struct Qwen3MoeArch;

impl Arch for Qwen3MoeArch {
    type Model<'a> = Qwen3Moe<'a>;
    const LABEL: &'static str = "qwen3moe";
    fn load<'a>(set: &'a GgufSet) -> Result<Qwen3Moe<'a>, ModelError> {
        Qwen3Moe::load(set)
    }
}

// covers S17b-R010
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_QWEN3MOE and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_qwen3moe_logits_match_llama_cpp() {
    moe_trio::real_oracle::<Qwen3MoeArch>(
        "real_qwen3moe_logits_match_llama_cpp",
        "STRATA_REAL_QWEN3MOE",
    );
}
