//! Bit-level fingerprints of the CPU engines on real files, for before/after checks of refactors (refactor survey).
//!
//! Run by hand, release, one at a time (the files are large) and diff the output across the change:
//!
//! ```text
//! STRATA_GOLDEN_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf \
//!     cargo test --release -p strata-engine --test engine_golden qwen3moe -- --ignored --nocapture --exact
//! ```
//!
//! (`STRATA_GOLDEN_QWEN2MOE`, `STRATA_GOLDEN_MIXTRAL`, `STRATA_GOLDEN_DEEPSEEK4`, `STRATA_GOLDEN_DEEPSEEK41` likewise; the
//! DeepSeek files are the 145 GB V4-Flash and 217 GB V4.1-Flash shards, and the same 5-token prompt runs in well under a
//! minute when the file is page-cached.) Each prints `GOLDEN <arch> <step> <sha256>` lines: the SHA-256 of the
//! logits bytes of a 5-token batched prefill (last row and all rows) and of four greedy decode steps. The output must be identical
//! before and after a refactor that is not meant to change numerics. It asserts nothing itself: it is a recorder.
#![allow(missing_docs)]

use sha2::{Digest, Sha256};
use strata_gguf::GgufSet;

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];

fn sha(v: &[f32]) -> String {
    let mut h = Sha256::new();
    for x in v {
        h.update(x.to_bits().to_le_bytes());
    }
    hex::encode(h.finalize())
}

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b as u32
}

macro_rules! golden {
    ($name:ident, $var:literal, $arch:literal, $ty:ty) => {
        #[test]
        #[ignore = "real file: set the STRATA_GOLDEN_* variable; run by hand, release; see the module docs"]
        fn $name() {
            let Some(path) = std::env::var_os($var) else {
                eprintln!("SKIP: {} is not set", $var);
                return;
            };
            let set = GgufSet::open(std::path::Path::new(&path)).unwrap();
            let m = <$ty>::load(&set).unwrap();
            let mut st = m.new_state();
            let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
            println!("GOLDEN {} prefill_all {}", $arch, sha(&all));
            let mut st = m.new_state();
            let mut last = m.forward_batch(&mut st, &PROMPT).unwrap();
            println!("GOLDEN {} prefill_last {}", $arch, sha(&last));
            for step in 0..4 {
                let t = argmax(&last);
                last = m.forward(&mut st, t).unwrap();
                println!("GOLDEN {} decode{} tok={} {}", $arch, step, t, sha(&last));
            }
        }
    };
}

golden!(
    qwen3moe,
    "STRATA_GOLDEN_QWEN3MOE",
    "qwen3moe",
    strata_engine::qwen3moe::Qwen3Moe
);
golden!(
    qwen2moe,
    "STRATA_GOLDEN_QWEN2MOE",
    "qwen2moe",
    strata_engine::qwen2moe::Qwen2Moe
);
golden!(
    deepseek4,
    "STRATA_GOLDEN_DEEPSEEK4",
    "deepseek4",
    strata_engine::deepseek4::Deepseek4
);
golden!(
    deepseek41,
    "STRATA_GOLDEN_DEEPSEEK41",
    "deepseek41",
    strata_engine::deepseek41::Deepseek41
);

golden!(
    mixtral,
    "STRATA_GOLDEN_MIXTRAL",
    "mixtral",
    strata_engine::mixtral::Mixtral
);
