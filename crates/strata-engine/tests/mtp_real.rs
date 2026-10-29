//! The real MTP draft file against the real Swift pack (spec S06-R019). Ignored by default: it needs both files.
//!
//! STRATA_TEST_MTP = path of `mtp-q2_0.gguf` (default `/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf`);
//! STRATA_TEST_SWIFT = path of the first Swift shard (default under `/var/lib/strata/Strata-data/models/swift-IQ2_XS`).
//! Run with `cargo test -p strata-engine --test mtp_real --release -- --ignored`.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::MtpDrafter;
use strata_gguf::{GgmlType, GgufSet};

const DEFAULT_MTP: &str = "/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf";
const DEFAULT_SWIFT: &str = "/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf";

fn path_or(var: &str, default: &str) -> PathBuf {
    std::env::var_os(var).map_or_else(|| PathBuf::from(default), PathBuf::from)
}

// covers S06-R019
#[test]
#[ignore = "needs the real MTP file and the Swift pack"]
fn the_real_mtp_file_binds_against_the_swift_hparams() {
    let mtp_path = path_or("STRATA_TEST_MTP", DEFAULT_MTP);
    let swift_path = path_or("STRATA_TEST_SWIFT", DEFAULT_SWIFT);
    if !Path::new(&mtp_path).exists() || !Path::new(&swift_path).exists() {
        eprintln!(
            "SKIP: {} or {} not present",
            mtp_path.display(),
            swift_path.display()
        );
        return;
    }
    let main_set = GgufSet::open(&swift_path).expect("open the Swift pack");
    let main = Qwen4Exp::load(&main_set).expect("the Swift pack loads as qwen4exp");
    let mtp_set = GgufSet::open(&mtp_path).expect("open the draft file");
    let d = MtpDrafter::load(&mtp_set, &main)
        .unwrap_or_else(|e| panic!("the real draft file must bind to the Swift hparams: {e}"));
    assert_eq!(d.cells(), 0);
    // the real file stores its routed experts as Q2_0 (the binder checks dims; the type is the file's)
    let info = mtp_set
        .tensor_info("mtp.layers.0.mlp.experts.gate_up_proj")
        .expect("routed experts present");
    assert_eq!(info.ty, GgmlType::Q2_0);
    // one cell with a fixed pseudo-random residual (not a real main residual: that needs a main forward pass, step 4)
    // runs the real Q2_0 experts and BF16 dense weights and must stay finite
    let mut d = d;
    let res: Vec<f32> = (0..main.hp.hc * main.hp.n_embd)
        .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let cell = d.cell(0, &res, 760).expect("one real-file cell");
    assert!(cell.residual.iter().all(|v| v.is_finite()));
    assert!(cell.logits.iter().all(|v| v.is_finite()));
    assert_eq!(cell.logits.len(), main.hp.n_vocab);
}
