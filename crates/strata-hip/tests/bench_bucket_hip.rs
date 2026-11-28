//! Hand-run A/B timing of the chunked prefill with expert buckets on real text (ignored; one configuration per process).
//!
//! Environment: `STRATA_REAL_QWEN3MOE` is the file. `STRATA_HIP_EXPERT_MIB` selects expert offload with that much
//! resident; otherwise the layer split under `STRATA_HIP_BUDGET_MIB` (default 5500). Prints the median of five prefill
//! and decode repetitions and a hash of the last logits: the same hash from two runs means the same bits.
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf STRATA_HIP_EXPERT_MIB=2048 \
//!     cargo test --release -p strata-hip --test bench_bucket_hip -- --ignored --nocapture
//! ```
#![allow(missing_docs)]

mod common;
use common::argmax_u32;
use std::time::Instant;

use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::KvPlan;
use strata_hip::moe::{HipMoe, MoeFamily, plan_split};

/// Median, min and max of the repetitions.
fn stats(mut v: Vec<f64>) -> String {
    v.sort_by(|a, b| a.total_cmp(b));
    format!(
        "median {:.2} (min {:.2}, max {:.2}) over {} runs",
        v[v.len() / 2],
        v[0],
        v[v.len() - 1],
        v.len()
    )
}

#[test]
#[ignore = "real 17 GB file + HIP device; hand-run"]
fn the_bucketed_prefill_timing() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    // a fixed paragraph, so the routing (and the recorded numbers) do not move with the docs
    let text = "A local language model server runs one forward pass per token. The prompt is read in chunks, \
        and every chunk routes each token to a few experts of the mixture. Tokens that share an expert can share \
        its weights when they are batched together, so a chunk reads each expert once instead of once per token. \
        The server keeps the answer identical: the same logits, the same tokens, the same cache state. Only the \
        time changes, and the time is measured on the same machine, in the same order, with the same prompt, over \
        five repetitions. Median and range are reported, and nothing is claimed beyond them. A model that does not \
        fit in video memory keeps its experts in host memory, and the kernels read them over the bus.";
    let ids = tok.encode(text, false).expect("encode");
    let prompt: Vec<u32> = ids[..48].to_vec();
    let offload: Option<u64> = std::env::var("STRATA_HIP_EXPERT_MIB")
        .ok()
        .and_then(|v| v.parse().ok());
    let budget: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5500);
    let hip = Hip::open().expect("HIP");
    let t = Instant::now();
    let mut m = match offload {
        Some(mib) => {
            HipMoe::load_offload(hip, &set, 128, mib << 20, MoeFamily::Qwen3).expect("offload")
        }
        None => {
            let split = plan_split(&set, 128, budget << 20, MoeFamily::Qwen3, KvPlan::default())
                .expect("split");
            HipMoe::load_split(hip, &set, 128, split, MoeFamily::Qwen3).expect("hip")
        }
    };
    eprintln!(
        "load {:.1}s; device layers {}; expert-bucketed {}",
        t.elapsed().as_secs_f64(),
        m.device_layers(),
        m.expert_bucketed()
    );
    let (mut pp, mut dd) = (Vec::new(), Vec::new());
    let mut hash = 0u64;
    for _ in 0..5 {
        m.reset();
        let t = Instant::now();
        m.prefill(&prompt[..prompt.len() - 1]).expect("prefill");
        let mut last = m.forward(prompt[prompt.len() - 1]).expect("last");
        pp.push(t.elapsed().as_secs_f64() * 1000.0 / prompt.len() as f64);
        hash = 0xcbf2_9ce4_8422_2325u64;
        for v in &last {
            hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
        let t = Instant::now();
        for _ in 0..16 {
            last = m.forward(argmax_u32(&last)).expect("forward");
        }
        dd.push(t.elapsed().as_secs_f64() * 1000.0 / 16.0);
    }
    eprintln!(
        "prompt ms/token {}; decode ms/token {}; last-logits fnv {hash:016x}",
        stats(pp),
        stats(dd)
    );
}
