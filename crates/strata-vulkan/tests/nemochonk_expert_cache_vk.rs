//! S27-R019: routed experts held on the Vulkan device give the CPU engine's bits, whatever part of them it holds, and the
//! device's activation gives the CPU's bits for every `f32`.
#![allow(missing_docs)]
use std::sync::Arc;

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{self, NemoChonk, RELU_CLAMP, relu_sq_clamped};
use strata_engine::offload::register;
use strata_engine::quant::quantize_q8_0;
use strata_gguf::f16_to_f32;
use strata_vulkan::offload::VkOffload;
use strata_vulkan::{Vulkan, act_q8_on_device, relu_sq_on_device, shader};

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

// covers S27-R019
#[test]
fn held_experts_give_the_cpu_engine_bits_at_every_store_size() {
    if Vulkan::new().is_err() || shader("expert_mxfp4").is_none() {
        eprintln!("SKIP: no Vulkan device or no shaders");
        return;
    }
    // MXFP4 experts as the real file has them (the only kind the Vulkan store takes)
    for bytes in [
        common::tiny_nemochonk_mxfp4(5),
        common::tiny_nemochonk_mxfp4(7),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let want = run(&m);
            let dense: Vec<_> = nemochonk::dense_tensors(set)
                .into_iter()
                .map(|d| (d.name, d.rows, d.cols))
                .collect();
            // no store, one that holds a few experts, one that holds all 24
            for (budget, slots) in [(0u64, 0..=0), (13_000, 0..=11), (1 << 24, 0..=24)] {
                let off = VkOffload::load(set, &dense, 1 << 30)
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

/// Inputs per launch.
const BATCH: usize = 1 << 22;

/// The patterns `first + i * stride` whose device and CPU activations differ.
fn differing(first: u32, stride: u32) -> Vec<u32> {
    let input: Vec<u32> = (0..BATCH)
        .map(|i| first.wrapping_add((i as u32).wrapping_mul(stride)))
        .collect();
    let got = relu_sq_on_device(&input, 1.0 / RELU_CLAMP, RELU_CLAMP).unwrap();
    let mut want: Vec<f32> = input.iter().map(|&b| f32::from_bits(b)).collect();
    std::thread::scope(|s| {
        for part in want.chunks_mut(BATCH / 16) {
            s.spawn(move || relu_sq_clamped(part));
        }
    });
    (0..BATCH)
        // the shader may flush a denormal result to zero: it is then below 2^-126 either way
        .filter(|&i| {
            got[i] != want[i].to_bits()
                && !(want[i] < f32::MIN_POSITIVE && f32::from_bits(got[i]) < f32::MIN_POSITIVE)
        })
        .map(|i| input[i])
        .collect()
}

// covers S27-R019
#[test]
fn the_device_activation_matches_on_a_spread_of_inputs() {
    if relu_sq_on_device(&[0], 1.0, 1.0).is_err() {
        eprintln!("SKIP: no Vulkan device with double precision");
        return;
    }
    let bad = differing(0, 1021);
    assert!(
        bad.is_empty(),
        "{} differ, first {:#010x}",
        bad.len(),
        bad[0]
    );
}

/// All 2^32 inputs; run by hand after a change to either side or to the C library.
// covers S27-R019
#[test]
#[ignore = "exhaustive: run with --release -- --ignored"]
fn the_device_activation_matches_on_every_input() {
    let mut bad = 0u64;
    let mut first_bad = None;
    for batch in 0..(1u64 << 32) / BATCH as u64 {
        let d = differing((batch * BATCH as u64) as u32, 1);
        bad += d.len() as u64;
        first_bad = first_bad.or(d.first().copied());
    }
    assert_eq!(bad, 0, "first {first_bad:x?}");
}

// covers S27-R019: the quantisation after the activation divides twice, and a driver's division is not exact
#[test]
fn the_device_quantisation_matches_the_cpu_on_many_blocks() {
    if relu_sq_on_device(&[0], 1.0, 1.0).is_err() {
        eprintln!("SKIP: no Vulkan device with double precision");
        return;
    }
    const BLOCKS: usize = 1 << 20;
    let mut r = 0x9E37_79B9_7F4A_7C15u64;
    let input: Vec<f32> = (0..BLOCKS * 32)
        .map(|i| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            // every block its own magnitude, 2^-8 to 2^7
            let scale = ((i / 32 * 7) % 16) as i32 - 8;
            ((r >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 2f32.powi(scale)
        })
        .collect();
    let (q, d) = act_q8_on_device(&input, 1.0 / RELU_CLAMP, RELU_CLAMP).unwrap();
    let mut h = input;
    relu_sq_clamped(&mut h);
    let want = quantize_q8_0(&h);
    let bad = want
        .iter()
        .enumerate()
        .filter(|(b, w)| {
            let qs: Vec<u8> = q[b * 8..(b + 1) * 8]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            d[*b] != f16_to_f32(w.d).to_bits()
                || qs.iter().zip(w.qs).any(|(&a, b)| a != b.to_le_bytes()[0])
        })
        .count();
    assert_eq!(bad, 0, "of {BLOCKS} blocks");
}
