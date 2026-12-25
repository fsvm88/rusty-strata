//! S27-R017: the device's FFN activation gives the CPU engine's bits, for every `f32` there is.
#![allow(missing_docs)]
use strata_engine::nemochonk::{RELU_CLAMP, relu_sq_clamped};
use strata_hip::Hip;
use strata_testkit::require;

/// Inputs per launch.
const BATCH: usize = 1 << 22;

/// Runs the patterns `first + i * stride` (`i` below [`BATCH`]) on both sides and returns the ones that differ.
fn differing(hip: &Hip, first: u32, stride: u32) -> Vec<u32> {
    let input: Vec<f32> = (0..BATCH)
        .map(|i| f32::from_bits(first.wrapping_add((i as u32).wrapping_mul(stride))))
        .collect();
    let buf = hip.alloc(BATCH * 4).unwrap();
    hip.upload_f32(&buf, &input).unwrap();
    hip.relu_sq_clamped(&buf, BATCH, 1.0 / RELU_CLAMP, RELU_CLAMP)
        .unwrap();
    let got = hip.download_f32(&buf, BATCH).unwrap();
    let mut want = input.clone();
    std::thread::scope(|s| {
        for part in want.chunks_mut(BATCH / 16) {
            s.spawn(move || relu_sq_clamped(part));
        }
    });
    (0..BATCH)
        .filter(|&i| got[i].to_bits() != want[i].to_bits())
        .map(|i| input[i].to_bits())
        .collect()
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    require::check_hidden_card("", &["hip"]);
}

// covers S27-R017
#[test]
fn the_device_activation_matches_on_a_spread_of_inputs() {
    let Ok(hip) = Hip::open() else {
        require::missing("hip", "no HIP device");
        return;
    };
    // every exponent and sign, a different mantissa at each step
    let bad = differing(&hip, 0, 1021);
    assert!(
        bad.is_empty(),
        "{} differ, first {:#010x}",
        bad.len(),
        bad[0]
    );
}

/// All 2^32 inputs; run by hand after a change to either side or to the C library (about a minute).
// covers S27-R017
#[test]
#[ignore = "exhaustive: run with --release -- --ignored"]
fn the_device_activation_matches_on_every_input() {
    let hip = Hip::open().unwrap();
    let mut bad = 0u64;
    let mut first_bad = None;
    for batch in 0..(1u64 << 32) / BATCH as u64 {
        let d = differing(&hip, (batch * BATCH as u64) as u32, 1);
        bad += d.len() as u64;
        first_bad = first_bad.or(d.first().copied());
    }
    assert_eq!(bad, 0, "first {first_bad:x?}");
}
