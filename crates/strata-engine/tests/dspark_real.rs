//! The real DSpark drafter (spec S25, hand-run; ignored by default). Binds the real drafter file to the real V4-Flash target and drafts a
//! block from synthetic taps: it checks the loader on the real tensors and that the block forward is finite and fast enough to use.
//!
//! ```text
//! STRATA_REAL_DSV4=/var/lib/strata/Strata-data/models/dsv4-flash/UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
//! STRATA_REAL_DSPARK=/var/lib/strata/Strata-data/models/dspark/DeepSeek-V4-Flash-0731-DSpark-Q2K-Q4K.gguf \
//!     cargo test --release -p strata-engine --test dspark_real -- --ignored --nocapture
//! ```
#![allow(missing_docs)]

use strata_engine::deepseek4::{Deepseek4, Dspark};
use strata_gguf::GgufSet;

#[test]
#[ignore = "hand-run: needs the real V4-Flash file and the real drafter (STRATA_REAL_DSV4, STRATA_REAL_DSPARK)"]
fn the_real_drafter_binds_and_drafts_a_finite_block() {
    let (Some(t), Some(d)) = (
        std::env::var_os("STRATA_REAL_DSV4"),
        std::env::var_os("STRATA_REAL_DSPARK"),
    ) else {
        eprintln!("SKIP: STRATA_REAL_DSV4 / STRATA_REAL_DSPARK not set");
        return;
    };
    let tset = GgufSet::open(std::path::Path::new(&t)).unwrap();
    let target = Deepseek4::load(&tset).unwrap();
    let dset = GgufSet::open(std::path::Path::new(&d)).unwrap();
    let began = std::time::Instant::now();
    let dspark = Dspark::load(&dset, &target).unwrap();
    eprintln!(
        "bound in {:.2}s: target layers {:?}, block size {}",
        began.elapsed().as_secs_f64(),
        dspark.target_layers(),
        dspark.block_size()
    );
    let e = target.hp.n_embd;
    let mut st = dspark.new_state();
    // taps with the scale of a residual stream: a smooth deterministic pattern
    let rows = 6;
    let taps: Vec<f32> = (0..rows * dspark.target_layers().len() * e)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.02)
        .collect();
    let began = std::time::Instant::now();
    dspark.inject(&mut st, &taps, 0).unwrap();
    eprintln!("inject {rows} rows: {:.2}s", began.elapsed().as_secs_f64());
    for n in [2usize, 5] {
        let began = std::time::Instant::now();
        let out = dspark.draft(&st, 1000, rows as u32, n, 0.0).unwrap();
        eprintln!(
            "draft {n}: {:?} conf {:?} in {:.2}s",
            out.tokens,
            out.conf,
            began.elapsed().as_secs_f64()
        );
        assert_eq!(out.tokens.len(), n);
        assert!(out.conf.iter().all(|c| (0.0..=1.0).contains(c)));
    }
}
