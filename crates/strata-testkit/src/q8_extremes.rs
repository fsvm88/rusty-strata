//! Blocks at the ends of the range of `f32` for the backends' expert activation and its `Q8_0` quantisation (S27-R018,
//! S27-R019).
use strata_engine::nemochonk::RELU_CLAMP;
use strata_engine::quant::quantize_q8_0;
use strata_gguf::f16_to_f32;

/// A clamp whose square is just below `f32::MAX`. The model's is 16, so activations beyond 256 need another.
const HUGE_CLAMP: f32 = 1.844_674_2e19;

/// `(clamp, values)`: whole blocks to square with that clamp. The largest square of a block goes from the smallest denormal over
/// every power of two, with the neighbours of the places where a division or the f16 of the scale changes its kind; the block's
/// other values are zeros, negative, equal to the largest, or spread below it.
#[must_use]
pub fn inputs() -> Vec<(f32, Vec<f32>)> {
    let denormal = f64::from(f32::from_bits(1));
    let normal = f64::from(f32::MIN_POSITIVE);
    let mut squares: Vec<f64> = (-149..=127).map(|e| 2f64.powi(e)).collect();
    squares.extend((1..=512).map(|i| f64::from(i) * denormal));
    squares.extend((1..=512).map(|i| f64::from(i) * normal / 4.0));
    let edges = [
        127.0 * normal,
        // below, the reciprocal of the scale overflows
        127.0 * 2f64.powi(-128),
        // the f16 scale's smallest value (half of it rounds to zero) and its smallest normal one
        127.0 * 2f64.powi(-25),
        127.0 * 2f64.powi(-24),
        127.0 * 2f64.powi(-14),
        127.0 * 65504.0,
        127.0 * 65520.0,
        256.0,
        f64::from(f32::MAX),
    ];
    for e in edges {
        squares.extend((-64..=64).map(|i| e * (1.0 + f64::from(i) * 2f64.powi(-23))));
    }
    let blocks = |clamp: f32, keep: &dyn Fn(f64) -> bool| -> Vec<f32> {
        squares
            .iter()
            .filter(|&&s| keep(s))
            .flat_map(|s| {
                let top = s.sqrt() as f32;
                (0..4).flat_map(move |kind| {
                    (0..32).map(move |j| match (kind, j) {
                        (_, 5) => top,
                        (0, _) => 0.0,
                        (1, _) => -top,
                        (2, _) => top,
                        _ => top * (j as f32 / 32.0),
                    })
                })
            })
            .map(|v| if clamp > RELU_CLAMP { v.min(clamp) } else { v })
            .collect()
    };
    vec![
        (RELU_CLAMP, blocks(RELU_CLAMP, &|s| s <= 1e4)),
        (HUGE_CLAMP, blocks(HUGE_CLAMP, &|s| s > 1.0)),
    ]
}

/// Checks a device's quants and scales (as the bits of `f32`) of `input`, squared with `clamp`, against the CPU's. Quants may
/// differ in a block whose stored scale is zero, because it then adds nothing. How many such blocks there are, and in how
/// many of them quants differ.
///
/// # Panics
/// When a block differs in a way that changes a product.
#[must_use]
pub fn check(input: &[f32], clamp: f32, q: &[u8], d: &[u32]) -> (usize, usize) {
    // the formula of `strata_engine::nemochonk::relu_sq_clamped`, with any clamp
    let h: Vec<f32> = input
        .iter()
        .map(|v| {
            let r = ((v * (1.0 / clamp)).tanh() * clamp).max(0.0);
            r * r
        })
        .collect();
    assert!(h.iter().all(|v| v.is_finite()));
    let want = quantize_q8_0(&h);
    assert_eq!((q.len(), d.len()), (input.len(), want.len()));
    let (mut zero, mut free, mut bad) = (0, 0, Vec::new());
    for (b, w) in want.iter().enumerate() {
        let scale = f16_to_f32(w.d);
        let quants: Vec<u8> = w.qs.iter().map(|q| q.to_le_bytes()[0]).collect();
        let same = q[b * 32..][..32] == quants;
        let top = h[b * 32..][..32].iter().copied().fold(0f32, f32::max);
        if scale == 0.0 {
            zero += 1;
            free += usize::from(!same);
        }
        if d[b] != scale.to_bits() || (!same && scale != 0.0) {
            bad.push((
                top,
                scale,
                f32::from_bits(d[b]),
                quants[5],
                q[b * 32 + 5] as i8,
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "clamp {clamp}: {} of {} blocks differ; (largest, scale, the device's, its quant, the device's): {:?}",
        bad.len(),
        want.len(),
        &bad[..bad.len().min(6)]
    );
    (zero, free)
}
