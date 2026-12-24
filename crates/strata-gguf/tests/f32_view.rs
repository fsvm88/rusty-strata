//! `vecdot::f32_view`: little-endian bytes borrowed as `f32`s when aligned (spec S27-R013).
#![allow(missing_docs)]

use strata_gguf::vecdot::f32_view;

// covers S27-R013
#[test]
fn an_aligned_slice_is_borrowed_and_anything_else_is_refused() {
    let values = [1.5f32, -0.0, f32::MIN_POSITIVE, 3.25];
    let mut bytes = vec![0u8; 4 * values.len() + 8];
    let at = bytes.as_ptr().align_offset(4);
    for (i, v) in values.iter().enumerate() {
        bytes[at + 4 * i..at + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    let got = f32_view(&bytes[at..at + 16]).expect("aligned");
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        values.map(f32::to_bits)
    );
    assert!(f32_view(&bytes[at + 1..at + 17]).is_none(), "misaligned");
    assert!(
        f32_view(&bytes[at..at + 15]).is_none(),
        "not a whole number of values"
    );
}
