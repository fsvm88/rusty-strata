//! Hand-run: the PLE row streamer on the real Swift IQ2_XS pack (Q1/Q2 in
//! `ai-docs/research/qwen4exp-ssd-queue.md`). No forward pass: only the n-gram gather, so the numbers are the table's
//! page-cache/row-cache behaviour, not decode speed.
//!
//! ```text
//! STRATA_REAL_QWEN4EXP=/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
//!   cargo test --release -p strata-engine --test ple_stream_real -- --ignored --nocapture
//! ```
#![allow(missing_docs)]

use std::time::Instant;

use strata_engine::model4::{PleStream, Qwen4Exp};
use strata_gguf::GgufSet;

const DEFAULT_SWIFT: &str = "/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf";

#[test]
#[ignore = "real 68 GB pack; hand-run for the PLE streamer"]
fn the_real_pack_ple_row_cache_stats() {
    let path = std::env::var_os("STRATA_REAL_QWEN4EXP")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(DEFAULT_SWIFT));
    let set = GgufSet::open(&path).expect("open the pack");
    let tokens: Vec<u32> = (0..100u32)
        .map(|i| (i.wrapping_mul(7919) + 12345) % 248_000)
        .collect();
    for (name, opts) in [
        ("off", PleStream::off()),
        (
            "on-64mib",
            PleStream {
                enabled: true,
                cache_mib: 64,
            },
        ),
        (
            "on-0mib",
            PleStream {
                enabled: true,
                cache_mib: 0,
            },
        ),
    ] {
        let model = Qwen4Exp::load_with(&set, opts).expect("load the qwen4exp model");
        assert!(model.hp.ple.is_some(), "the pack has a PLE block");
        let mut state = model.new_state();
        let began = Instant::now();
        let mut rows = 0u64;
        for &token in &tokens {
            let emb = model.ple_embedding_for(&state, token).expect("PLE block");
            assert_eq!(
                emb.len(),
                model.hp.ple.as_ref().unwrap().n_heads() * model.hp.ple.as_ref().unwrap().row_dim
            );
            rows += model.hp.ple.as_ref().unwrap().n_heads() as u64;
            model.advance(&mut state, token);
        }
        let elapsed = began.elapsed().as_secs_f64();
        let stats = model.ple_cache_stats();
        eprintln!(
            "{name}: {rows} rows in {elapsed:.3}s ({:.0} rows/s), cache stats {stats:?}",
            rows as f64 / elapsed
        );
        drop(model);
    }
}
