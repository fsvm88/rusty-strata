//! The vector `expf` behind `softmax` gives the bits of the one-lane reference (S11-R010).
#![allow(missing_docs)]
use strata_gguf::vecdot::expf_ggml_f32;
use strata_reference::ops::expf_ggml;

fn differing(bits: impl Iterator<Item = u32>) -> Option<(f32, f32, f32)> {
    let x: Vec<f32> = bits.map(f32::from_bits).collect();
    let mut got = x.clone();
    if !expf_ggml_f32(&mut got, 0.0) {
        return None; // no AVX2 and FMA here: the reference runs instead
    }
    x.iter().zip(got).find_map(|(&x, got)| {
        let want = expf_ggml(x - 0.0);
        let same = want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan());
        (!same).then_some((x, want, got))
    })
}

// covers S11-R010, S27-R022
#[test]
fn vector_expf_equals_the_reference_on_a_spread_of_inputs() {
    assert_eq!(differing((0..1u32 << 21).map(|i| i * 2048 + 77)), None);
    // every branch: ordinary, |n| > 126, |n| > 192, infinities, zeros
    let special = [
        0.0f32,
        -0.0,
        1.0,
        -87.0,
        -88.5,
        -100.0,
        -140.0,
        88.0,
        89.0,
        140.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -1e-40,
        1e30,
        -1e30,
    ];
    assert_eq!(differing(special.iter().map(|v| v.to_bits())), None);
}

/// Every `f32`. Run: `cargo test --release -p strata-reference --test expf_simd -- --ignored`.
#[test]
#[ignore = "2^32 inputs"]
fn vector_expf_equals_the_reference_on_every_input() {
    for hi in 0..256u32 {
        assert_eq!(differing((0..1u32 << 24).map(|lo| hi << 24 | lo)), None);
    }
}
