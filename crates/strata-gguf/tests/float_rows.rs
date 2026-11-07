//! F32 and BF16 rows dequantise to exactly their stored values (the tight loops in `dequantize_row`).
#![allow(missing_docs)]

use strata_gguf::{GgmlType, dequantize_row};

#[test]
fn f32_and_bf16_rows_are_their_stored_values() {
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for n in [1usize, 7, 64, 2048, 2051] {
        let raw: Vec<u32> = (0..n).map(|_| next() as u32).collect();
        // every bit pattern, NaNs and infinities included
        let f32_bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0f32; n];
        dequantize_row(GgmlType::F32, &f32_bytes, &mut out).unwrap();
        for (o, &r) in out.iter().zip(&raw) {
            assert_eq!(o.to_bits(), r, "f32, {n} values");
        }
        let half: Vec<u16> = raw.iter().map(|&v| (v >> 7) as u16).collect();
        let bf_bytes: Vec<u8> = half.iter().flat_map(|v| v.to_le_bytes()).collect();
        dequantize_row(GgmlType::Bf16, &bf_bytes, &mut out).unwrap();
        for (o, &h) in out.iter().zip(&half) {
            assert_eq!(o.to_bits(), u32::from(h) << 16, "bf16, {n} values");
        }
    }
    // a wrong size is still refused
    assert!(dequantize_row(GgmlType::F32, &[0u8; 7], &mut [0f32; 2]).is_err());
}
