//! S27-R007: `nemochonk` with its dense matrices on the HIP device gives the CPU engine's bits.
#![allow(missing_docs)]
use std::sync::Arc;

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{self, NemoChonk};
use strata_engine::offload::register;
use strata_hip::Hip;
use strata_hip::offload::HipOffload;

// enough positions to pass the indexer's top_k (4) and use the GDP state
const TOKENS: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 7, 11, 13];

fn run(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    TOKENS
        .iter()
        .map(|&t| {
            let l = m.forward(&mut st, t).unwrap();
            l.iter().map(|v| v.to_bits()).collect()
        })
        .collect()
}

// covers S27-R007
#[test]
fn offloaded_logits_equal_the_cpu_engine_bit_for_bit() {
    let (Ok(small), Ok(hip)) = (Hip::open(), Hip::open()) else {
        eprintln!("SKIP: no HIP device");
        return;
    };
    with_bytes(&common::tiny_nemochonk_q8(7), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        let dense: Vec<_> = nemochonk::dense_tensors(set)
            .into_iter()
            .map(|d| (d.name, d.rows, d.cols))
            .collect();
        assert!(HipOffload::load_tensors(small, set, &dense, 1000).is_err());
        let off = Arc::new(HipOffload::load_tensors(hip, set, &dense, 1 << 30).unwrap());
        assert_eq!(off.matrices(), dense.len());
        let reg = register(off.clone());
        let got = run(&m);
        drop(reg);
        assert!(off.calls() > 100, "{} device products", off.calls());
        assert_eq!(off.failed_calls(), 0);
        assert!(off.groups_run() > 0, "no grouped submission");
        for (p, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(a == b, "position {p} differs");
        }
    });
}
