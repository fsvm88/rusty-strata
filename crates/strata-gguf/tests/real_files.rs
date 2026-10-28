//! S01 measurements on real model files (needs the packs on disk).
//! Set `STRATA_TEST_MODELS` to the directory holding `swift-IQ2_XS/` shards; otherwise these tests skip.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_gguf::{GgmlType, GgufSet};

fn swift_shard0() -> Option<PathBuf> {
    let root = std::env::var_os("STRATA_TEST_MODELS")?;
    let p = PathBuf::from(root)
        .join("swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf");
    p.exists().then_some(p)
}

// covers S01-R003
// covers S01-R006
#[test]
fn swift_set_census_and_geometry() {
    let Some(p) = swift_shard0() else {
        eprintln!("SKIP: STRATA_TEST_MODELS not set or Swift pack missing");
        return;
    };
    let set = GgufSet::open(&p).unwrap();
    assert_eq!(set.shard_count(), 2);
    assert_eq!(set.get_str("general.architecture"), Some("qwen4exp"));
    assert_eq!(set.tensor_names().count(), 1224);
    let mut census = std::collections::BTreeMap::new();
    for n in set.tensor_names() {
        let info = set.tensor_info(n).unwrap();
        *census.entry(info.ty.name()).or_insert(0usize) += 1;
        // S01 measurement: every tensor's byte size is consistent and fits its shard
        let data = set.tensor_data(n).unwrap();
        assert_eq!(data.len() as u64, info.n_bytes().unwrap(), "{n}");
    }
    assert_eq!(census["F32"], 388);
    assert_eq!(census["BF16"], 388);
    assert_eq!(census["IQ4_XS"], 181);
    assert_eq!(census["IQ2_S"], 68);
    assert_eq!(census["Q2_0"], 53);
    assert_eq!(census["IQ3_S"], 44);
    assert_eq!(census["IQ4_NL"], 37);
    assert_eq!(census["Q6_K"], 29);
    assert_eq!(census["IQ2_XXS"], 22);
    assert_eq!(census["IQ1_M"], 6);
    assert_eq!(census["Q8_0"], 7);
    assert_eq!(census["F16"], 1);
    let ple = set.tensor_info("per_layer_token_embd.weight").unwrap();
    assert_eq!(ple.ty, GgmlType::Iq4Nl);
    assert_eq!(ple.dims, vec![160, 320_001_536]);
}
