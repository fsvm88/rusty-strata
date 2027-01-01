//! What the device engines' unit tests share when they compare themselves with the CPU engine.

use strata_gguf::GgufSet;

/// Opens the bytes of a synthetic model file.
pub fn set_of(bytes: &[u8]) -> GgufSet {
    GgufSet::from_bytes(bytes.to_vec()).unwrap()
}

/// The worst difference of `a` from the reference `b`, each value relative to its reference or to 1 if that is smaller.
pub fn worst_per_value(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(y.abs()).max(1.0))
    })
}

/// The worst difference of `a` from the reference `b`, relative to the largest magnitude in `b`.
pub fn worst_of_row(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(scale))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_measures_scale_differently() {
        let (a, b) = ([11.0, 0.5], [10.0, 0.0]);
        assert_eq!(worst_per_value(&a, &b), 0.5);
        assert_eq!(worst_of_row(&a, &b), 0.1);
    }
}
