//! S27-R018: routed experts held on the HIP device give the CPU engine's bits, whatever part of them it holds.
#![allow(missing_docs)]
use std::sync::Arc;

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{self, NemoChonk};
use strata_engine::offload::register;
use strata_hip::Hip;
use strata_hip::offload::HipOffload;

const TOKENS: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 7, 11, 13];

fn run(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    TOKENS
        .iter()
        .map(|&t| {
            m.forward(&mut st, t)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

// covers S27-R018
#[test]
fn held_experts_give_the_cpu_engine_bits_at_every_store_size() {
    if Hip::open().is_err() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    // MXFP4 experts as the real file has them, and the F32 ones of the other fixture
    for bytes in [
        common::tiny_nemochonk_mxfp4(5),
        common::tiny_nemochonk_q8(7),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let want = run(&m);
            let dense: Vec<_> = nemochonk::dense_tensors(set)
                .into_iter()
                .map(|d| (d.name, d.rows, d.cols))
                .collect();
            // no store, one that holds a few experts, one that holds all 24
            for (budget, slots) in [(0u64, 0..=0), (13_000, 1..=11), (1 << 24, 9..=24)] {
                let off = HipOffload::load_tensors(Hip::open().unwrap(), set, &dense, 1 << 30)
                    .unwrap()
                    .with_expert_store(budget)
                    .unwrap();
                let off = Arc::new(off);
                let reg = register(off.clone());
                let got = run(&m);
                drop(reg);
                for (p, (a, b)) in want.iter().zip(&got).enumerate() {
                    assert!(a == b, "budget {budget}: position {p} differs");
                }
                // the same tokens as one chunk: the experts of several tokens in one launch
                let before = off.expert_products();
                let reg = register(off.clone());
                let mut st = m.new_state_with(KvFormat::F32);
                let all = m.forward_batch_all(&mut st, &TOKENS).unwrap();
                drop(reg);
                let all: Vec<u32> = all.iter().map(|v| v.to_bits()).collect();
                assert!(all == want.concat(), "budget {budget}: the chunk differs");
                assert_eq!(
                    off.expert_products() > before,
                    budget > 0,
                    "budget {budget}: chunk"
                );
                assert_eq!(off.failed_calls(), 0);
                let held = off.experts_held_count();
                assert!(
                    slots.contains(&held),
                    "budget {budget}: {held} experts held"
                );
                assert_eq!(off.expert_products() > 0, budget > 0, "budget {budget}");
            }
        });
    }
}
