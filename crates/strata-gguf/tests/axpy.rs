//! `vecdot::axpy_f32` against the scalar loop (spec S27-R013: no speed change alters a bit).
#![allow(missing_docs)]

// covers S27-R013
#[test]
fn axpy_matches_the_scalar_loop_bit_for_bit() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 131] {
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 3.1).collect();
        let mut y: Vec<f32> = (0..n).map(|i| (i as f32 * 0.91).cos() * 7.3).collect();
        let want: Vec<u32> = y
            .iter()
            .zip(&x)
            .map(|(y, x)| (y + x * 0.123_456_7).to_bits())
            .collect();
        strata_gguf::vecdot::axpy_f32(&mut y, &x, 0.123_456_7);
        assert_eq!(
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want,
            "n {n}"
        );
    }
}
