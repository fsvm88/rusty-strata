//! `Hip::expert_split` (ADR 0053 step 1) against the host rule `cpu_pool::pick`: the CPU takes up to `k` of the routed
//! slots whose expert is host-resident, from the highest slot down, listed in slot order; the device keeps the rest in slot
//! order. Ids, weights (as raw bits) and counts must match the host rule exactly.

#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::{Rng, hip_enabled_for};
use strata_hip::Hip;

/// The rule as `cpu_pool::pick` states it (kept in sync by this test's cases; `pick` is crate-private).
fn pick(ids: &[usize], max: usize, on_host: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut slots: Vec<usize> = (0..ids.len())
        .rev()
        .filter(|&k| on_host(ids[k]))
        .take(max)
        .collect();
    slots.reverse();
    slots
}

#[test]
fn the_device_split_equals_the_host_pick_rule() {
    if !hip_enabled_for("the_device_split_equals_the_host_pick_rule") {
        return;
    }
    let hip = Hip::open().expect("HIP opens");
    let mut rng = Rng::new(53);
    let experts = 256usize;
    for case in 0..300 {
        let used = 1 + rng.below(16) as usize;
        let k = rng.below(7) as usize;
        let density = [0u64, 1, 3, 10, 10][case % 5];
        let host_bits: Vec<u8> = (0..experts)
            .map(|_| u8::from(rng.below(10) < density))
            .collect();
        let ids: Vec<i32> = (0..used)
            .map(|_| rng.below(experts as u64) as i32)
            .collect();
        let wts: Vec<f32> = (0..used)
            .map(|_| rng.below(1_000_000) as f32 / 1_000_000.0)
            .collect();
        let idsb = strata_hip::i32_buffer_of(&hip, &ids).unwrap();
        let wtsb = strata_hip::f32_buffer_of(&hip, &wts).unwrap();
        // the bits sit after the address table in a matrix's table buffer: model that with a junk prefix
        let offset = experts * 8;
        let mut table = vec![0xA5u8; offset];
        table.extend_from_slice(&host_bits);
        let hostb = hip.buffer(&table).unwrap();
        let out = hip.alloc((2 + 5 * used) * 4).unwrap();
        // SAFETY: the test ids are below `experts`, and `table` holds `experts` host bits after the `offset = experts * 8`
        // address prefix; the wrapper checks the other buffer lengths.
        unsafe {
            hip.expert_split(&idsb, &wtsb, (&hostb, offset), k, used, &out)
                .unwrap();
        }
        hip.sync().unwrap();
        let words = hip.download_i32(&out, 2 + 5 * used).unwrap();
        let idsu: Vec<usize> = ids.iter().map(|&v| v as usize).collect();
        let cpu = pick(&idsu, k, |e| host_bits[e] != 0);
        let keep: Vec<usize> = (0..used).filter(|s| !cpu.contains(s)).collect();
        assert_eq!(words[0] as usize, keep.len(), "case {case}: keep count");
        assert_eq!(words[1] as usize, cpu.len(), "case {case}: cpu count");
        let at = |base: usize, i: usize| words[2 + base * used + i];
        for (i, &s) in keep.iter().enumerate() {
            assert_eq!(at(0, i), ids[s], "case {case}: keep id {i}");
            assert_eq!(
                at(2, i) as u32,
                wts[s].to_bits(),
                "case {case}: keep weight {i}"
            );
        }
        for (i, &s) in cpu.iter().enumerate() {
            assert_eq!(at(1, i), ids[s], "case {case}: cpu id {i}");
            assert_eq!(
                at(3, i) as u32,
                wts[s].to_bits(),
                "case {case}: cpu weight {i}"
            );
            assert_eq!(at(4, i) as usize, s, "case {case}: cpu slot {i}");
        }
    }
}
