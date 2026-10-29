//! S11-R001/R002: ggml-style integer kernels agree with dequantising the row and taking the f32 dot.
#![allow(missing_docs)]

use strata_engine::linear::Matrix;
use strata_engine::quant::quantize_q8_k;
use strata_gguf::vecdot::{has_kernel, vec_dot};
use strata_gguf::{GgmlType, dequantize_row};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

const TYPES: [GgmlType; 6] = [
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Iq2Xxs,
    GgmlType::Iq3Xxs,
    GgmlType::Iq4Xs,
];

/// Random valid blocks: arbitrary quant bytes, small finite f16 scales (the first half-word of Q4_K/Q5_K/IQ4_XS/IQ2/IQ3
/// blocks; the last of Q6_K, plus Q4_K/Q5_K's min).
fn random_row(ty: GgmlType, blocks: usize, r: &mut Rng) -> Vec<u8> {
    let mut v: Vec<u8> = (0..blocks * ty.block_bytes())
        .map(|_| (r.next() >> 24) as u8)
        .collect();
    for b in v.chunks_mut(ty.block_bytes()) {
        let scale = strata_gguf::f32_to_f16(0.002 + (r.next() % 1000) as f32 * 1e-5).to_le_bytes();
        let at = if ty == GgmlType::Q6K { 208 } else { 0 };
        b[at..at + 2].copy_from_slice(&scale);
        if matches!(ty, GgmlType::Q4K | GgmlType::Q5K) {
            b[2..4].copy_from_slice(&scale);
        }
    }
    v
}

// covers S11-R001
// covers S11-R002
#[test]
fn integer_kernels_match_the_dequantised_dot_to_float_rounding() {
    let mut r = Rng(0x1234_5678_9abc_def1);
    for ty in TYPES {
        assert!(has_kernel(ty), "{ty:?}");
        for blocks in [1usize, 2, 8] {
            let n = blocks * 256;
            for _ in 0..20 {
                let x: Vec<f32> = (0..n)
                    .map(|_| ((r.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0)
                    .collect();
                let row = random_row(ty, blocks, &mut r);
                let q = quantize_q8_k(&x);
                let (d, qs): (Vec<f32>, Vec<i8>) = (
                    q.iter().map(|b| b.d).collect(),
                    q.iter().flat_map(|b| b.qs).collect(),
                );
                let got = vec_dot(ty, &row, &d, &qs).unwrap();
                let mut w = vec![0f32; n];
                dequantize_row(ty, &row, &mut w).unwrap();
                let xd: Vec<f32> = q
                    .iter()
                    .flat_map(|b| b.qs.iter().map(move |&v| b.d * f32::from(v)))
                    .collect();
                let want: f64 = w
                    .iter()
                    .zip(&xd)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                let mag: f64 = w
                    .iter()
                    .zip(&xd)
                    .map(|(a, b)| (f64::from(*a) * f64::from(*b)).abs())
                    .sum();
                assert!(
                    (f64::from(got) - want).abs() <= 2e-5 * mag.max(1e-9),
                    "{ty:?} {blocks} blocks: {got} vs {want} (magnitude {mag})"
                );
            }
        }
    }
    // types without a kernel say so
    assert!(
        !has_kernel(GgmlType::Q8_0)
            && vec_dot(GgmlType::Q8_0, &[0; 34], &[1.0], &[0; 256]).is_none()
    );
}

// covers S11-R001
#[test]
fn matrix_products_use_the_kernels_and_agree_between_matvec_and_matmul() {
    let mut r = Rng(0xfeed_beef_1234_5671);
    for ty in TYPES {
        let (rows, cols) = (24usize, 512usize);
        let bytes = random_row(ty, rows * cols / 256, &mut r);
        let m = Matrix::new(&bytes, ty, rows, cols).unwrap();
        let t = 3;
        let x: Vec<f32> = (0..t * cols)
            .map(|_| ((r.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0)
            .collect();
        let mut batched = vec![0f32; t * rows];
        m.matmul(&x, t, &mut batched);
        for ti in 0..t {
            let mut one = vec![0f32; rows];
            m.matvec(&x[ti * cols..(ti + 1) * cols], &mut one);
            let a: Vec<u32> = one.iter().map(|v| v.to_bits()).collect();
            let b: Vec<u32> = batched[ti * rows..(ti + 1) * rows]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                a, b,
                "{ty:?}: a batch row equals the single product bit for bit"
            );
        }
    }
}
