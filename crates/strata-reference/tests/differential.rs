//! Differential harness: the scalar and SIMD per-kind dots agree with each other, and a dot over a dequantised block
//! agrees with the integer kernel that reads the same block. The device backends use the same `testgen` cases.
#![allow(missing_docs)]

use strata_gguf::vecdot::{
    has_kernel, has_kernel_q8_0, vec_dot, vec_dot_q8_0, vec_dot_q8_0_scalar, vec_dot_scalar,
};
use strata_gguf::{GgmlType, dequantize_row};
use strata_reference::quant::{quantize_q8_0, quantize_q8_k};
use strata_reference::testgen::Rng;

fn close(got: f32, want: f32) -> bool {
    if got.is_nan() && want.is_nan() {
        return true; // a random scale byte can be a NaN; both sides then carry a NaN
    }
    if !got.is_finite() || !want.is_finite() {
        return got.to_bits() == want.to_bits();
    }
    (got - want).abs() <= 1e-4 * want.abs().max(1.0)
}

#[test]
fn every_kind_dot_agrees_between_scalar_simd_and_dequantised_weights() {
    let mut rng = Rng::new(0xD1FF_0001);
    for ty in GgmlType::ALL {
        if !has_kernel(ty) && !has_kernel_q8_0(ty) {
            continue;
        }
        for case in 0..16 {
            let block = rng.block(ty);
            let x = rng.vec(256, -2.0, 2.0);
            if has_kernel(ty) {
                let q = quantize_q8_k(&x);
                let d: Vec<f32> = q.iter().map(|b| b.d).collect();
                let qs: Vec<i8> = q.iter().flat_map(|b| b.qs).collect();
                let scalar = vec_dot_scalar(ty, &block, &d, &qs).unwrap();
                let simd = vec_dot(ty, &block, &d, &qs).unwrap();
                assert_eq!(simd.to_bits(), scalar.to_bits(), "{ty:?} case {case}");
                // the same block dequantised and dotted with the quantised activation
                let mut w = vec![0f32; ty.block_elems()];
                dequantize_row(ty, &block, &mut w).unwrap();
                let xq: Vec<f32> = q
                    .iter()
                    .flat_map(|b| b.qs.iter().map(move |&v| f32::from(v) * b.d))
                    .collect();
                let deq = strata_reference::ops::dot(&w, &xq[..w.len()]);
                assert!(close(scalar, deq), "{ty:?} case {case}: {scalar} vs {deq}");
            }
            if has_kernel_q8_0(ty) {
                let q = quantize_q8_0(&x);
                let d: Vec<f32> = q.iter().map(|b| strata_gguf::f16_to_f32(b.d)).collect();
                let qs: Vec<i8> = q.iter().flat_map(|b| b.qs).collect();
                let scalar = vec_dot_q8_0_scalar(ty, &block, &d, &qs).unwrap();
                let simd = vec_dot_q8_0(ty, &block, &d, &qs).unwrap();
                assert_eq!(simd.to_bits(), scalar.to_bits(), "{ty:?} case {case}");
            }
        }
    }
}
