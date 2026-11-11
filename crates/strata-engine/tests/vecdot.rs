//! S11-R001/R002: ggml-style integer kernels agree with dequantising the row and taking the f32 dot.
#![allow(missing_docs)]

use strata_engine::linear::Matrix;
use strata_engine::quant::{quantize_q8_0, quantize_q8_k};
use strata_gguf::vecdot::{has_kernel, has_kernel_q8_0, vec_dot, vec_dot_q8_0};
use strata_gguf::{GgmlType, dequantize_row};

#[path = "common/experts.rs"]
mod experts;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

const TYPES: [GgmlType; 12] = [
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Iq2Xxs,
    GgmlType::Iq2Xs,
    GgmlType::Iq3Xxs,
    GgmlType::Iq4Xs,
    GgmlType::Iq2S,
    GgmlType::Iq3S,
    GgmlType::Iq1M,
];

/// Random valid blocks: arbitrary quant bytes, small finite f16 scales (the first half-word of Q4_K/Q5_K/IQ4_XS/IQ2/IQ3
/// blocks; the last of Q6_K, Q2_K and Q3_K, plus Q2_K's min and Q4_K/Q5_K's min).
fn random_row(ty: GgmlType, blocks: usize, r: &mut Rng) -> Vec<u8> {
    let mut v: Vec<u8> = (0..blocks * ty.block_bytes())
        .map(|_| (r.next() >> 24) as u8)
        .collect();
    for b in v.chunks_mut(ty.block_bytes()) {
        let scale_bits = strata_gguf::f32_to_f16(0.002 + (r.next() % 1000) as f32 * 1e-5);
        let scale = scale_bits.to_le_bytes();
        if ty == GgmlType::Iq1M {
            // the f16 scale is spread over the top nibbles of the four 16-bit scale words at bytes 48..56
            for k in 0..4 {
                let nibble = (scale_bits >> (4 * k)) & 0xF;
                b[49 + 2 * k] = (b[49 + 2 * k] & 0x0F) | ((nibble as u8) << 4);
            }
            continue;
        }
        let (at, dmin_at) = match ty {
            GgmlType::Q6K => (208, None),
            // Q2_K keeps its super-scales at the end of the block: d at 80, dmin at 82; Q3_K's d is at 108
            GgmlType::Q2K => (80, Some(82)),
            GgmlType::Q3K => (108, None),
            GgmlType::Q4K | GgmlType::Q5K => (0, Some(2)),
            _ => (0, None),
        };
        b[at..at + 2].copy_from_slice(&scale);
        if let Some(m) = dmin_at {
            b[m..m + 2].copy_from_slice(&scale);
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
                    "{ty:?} {blocks} blocks: {got} vs {want} (magnitude {mag}; rng seed 0x123456789abcdef1)"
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
    for ty in TYPES.into_iter().chain([GgmlType::Q2_0]) {
        let (rows, cols) = (24usize, 512usize);
        let bytes = random_row(ty, rows * cols / ty.block_elems(), &mut r);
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
                "{ty:?}: a batch row equals the single product bit for bit (rng seed 0xfeedbeef12345671)"
            );
        }
    }
}

// covers S11-R001
// covers S11-R002
#[test]
fn the_q2_0_kernel_reads_q8_0_activations() {
    let mut r = Rng(0xabcd_ef01_2345_6789);
    assert!(has_kernel_q8_0(GgmlType::Q2_0) && !has_kernel(GgmlType::Q2_0));
    for blocks in [1usize, 3, 9] {
        let n = blocks * 64;
        for _ in 0..30 {
            let x: Vec<f32> = (0..n)
                .map(|_| ((r.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 5.0)
                .collect();
            let mut row = random_row(GgmlType::Q2_0, blocks, &mut r);
            for b in row.chunks_mut(18) {
                b[..2].copy_from_slice(
                    &strata_gguf::f32_to_f16(0.003 + (r.next() % 500) as f32 * 1e-5).to_le_bytes(),
                );
            }
            let q = quantize_q8_0(&x);
            let d: Vec<f32> = q.iter().map(|b| strata_gguf::f16_to_f32(b.d)).collect();
            let qs: Vec<i8> = q.iter().flat_map(|b| b.qs).collect();
            let got = vec_dot_q8_0(GgmlType::Q2_0, &row, &d, &qs).unwrap();
            let mut w = vec![0f32; n];
            dequantize_row(GgmlType::Q2_0, &row, &mut w).unwrap();
            let xd: Vec<f32> = q
                .iter()
                .flat_map(|b| {
                    b.qs.iter()
                        .map(move |&v| strata_gguf::f16_to_f32(b.d) * f32::from(v))
                })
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
                "{blocks} blocks: {got} vs {want} (rng seed 0xabcdef0123456789)"
            );
        }
    }
    assert!(vec_dot_q8_0(GgmlType::Q4K, &[], &[], &[]).is_none());
}

// covers S11-R002
#[test]
fn row_dot_is_bit_identical_to_the_matvec_entry_for_every_type() {
    // one row's dot must round exactly as matvec rounds it (router and gate vectors use row_dot)
    let (rows, cols) = (5usize, 512usize);
    for ty in experts::ALL_TYPES {
        let mut rng = experts::Rng(0x5eed_0002_d070 ^ ty.id() as u64);
        let bytes = experts::random_matrix(ty, rows, cols, &mut rng);
        let m = Matrix::new(&bytes, ty, rows, cols).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let mut y = vec![0f32; rows];
        m.matvec(&x, &mut y);
        for (r, &v) in y.iter().enumerate() {
            assert_eq!(
                m.row_dot(r, &x).to_bits(),
                v.to_bits(),
                "{ty:?} row {r}: row_dot differs from matvec (seed 0x5eed0002d070 ^ id)"
            );
        }
    }
}

/// Random PQ2_0 / PTQ1_0 rows with a small finite f16 scale (first half-word for PQ2_0, the last two bytes for PTQ1_0).
fn bonsai_row(ty: GgmlType, blocks: usize, r: &mut Rng) -> Vec<u8> {
    let bb = ty.block_bytes();
    let mut v: Vec<u8> = (0..blocks * bb).map(|_| (r.next() >> 24) as u8).collect();
    for b in v.chunks_mut(bb) {
        let at = if ty == GgmlType::Ptq1_0 { bb - 2 } else { 0 };
        let s = strata_gguf::f32_to_f16(0.003 + (r.next() % 500) as f32 * 1e-5);
        b[at..at + 2].copy_from_slice(&s.to_le_bytes());
    }
    v
}

/// `got` against the exact dot of the dequantised weights with the dequantised activation (relative to the magnitude).
fn check_dot(got: f32, w: &[f32], xd: &[f32], what: &str) {
    let want: f64 = w
        .iter()
        .zip(xd)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let mag: f64 = w
        .iter()
        .zip(xd)
        .map(|(a, b)| (f64::from(*a) * f64::from(*b)).abs())
        .sum();
    assert!(
        (f64::from(got) - want).abs() <= 2e-5 * mag.max(1e-9),
        "{what}: {got} vs {want} (magnitude {mag})"
    );
}

// covers S01-R033
// covers S11-R002
#[test]
fn the_bonsai_kernels_agree_with_the_dequantised_dot() {
    let mut r = Rng(0xb0a5_a1b2_c3d4_e5f6);
    assert!(has_kernel(GgmlType::Pq2_0) && has_kernel_q8_0(GgmlType::Pq2_0));
    assert!(has_kernel_q8_0(GgmlType::Ptq1_0) && !has_kernel(GgmlType::Ptq1_0));
    for blocks in [2usize, 4, 10] {
        let n = blocks * 128;
        for _ in 0..30 {
            let x: Vec<f32> = (0..n)
                .map(|_| ((r.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 5.0)
                .collect();
            // PQ2_0 with Q8_K activations (whole 256-blocks) and with Q8_0 activations
            let row = bonsai_row(GgmlType::Pq2_0, blocks, &mut r);
            let mut w = vec![0f32; n];
            dequantize_row(GgmlType::Pq2_0, &row, &mut w).unwrap();
            if n.is_multiple_of(256) {
                let q = strata_engine::quant::quantize_q8_k(&x);
                let d: Vec<f32> = q.iter().map(|b| b.d).collect();
                let qs: Vec<i8> = q.iter().flat_map(|b| b.qs).collect();
                let xd: Vec<f32> = q
                    .iter()
                    .flat_map(|b| b.qs.iter().map(move |&v| b.d * f32::from(v)))
                    .collect();
                check_dot(
                    vec_dot(GgmlType::Pq2_0, &row, &d, &qs).unwrap(),
                    &w,
                    &xd,
                    "PQ2_0 Q8_K",
                );
            }
            let q = quantize_q8_0(&x);
            let d: Vec<f32> = q.iter().map(|b| strata_gguf::f16_to_f32(b.d)).collect();
            let qs: Vec<i8> = q.iter().flat_map(|b| b.qs).collect();
            let xd: Vec<f32> = q
                .iter()
                .flat_map(|b| {
                    b.qs.iter()
                        .map(move |&v| strata_gguf::f16_to_f32(b.d) * f32::from(v))
                })
                .collect();
            check_dot(
                vec_dot_q8_0(GgmlType::Pq2_0, &row, &d, &qs).unwrap(),
                &w,
                &xd,
                "PQ2_0 Q8_0",
            );
            // PTQ1_0
            let row = bonsai_row(GgmlType::Ptq1_0, blocks, &mut r);
            dequantize_row(GgmlType::Ptq1_0, &row, &mut w).unwrap();
            check_dot(
                vec_dot_q8_0(GgmlType::Ptq1_0, &row, &d, &qs).unwrap(),
                &w,
                &xd,
                "PTQ1_0",
            );
        }
    }
}

// covers S01-R033
#[test]
fn bonsai_matrices_take_any_row_width_of_a_whole_block_and_matmul_equals_matvec() {
    let mut r = Rng(0xb0a5_0000_1111_2222);
    for ty in [GgmlType::Pq2_0, GgmlType::Ptq1_0] {
        // 384 is not a multiple of 256: PQ2_0 then reads Q8_0 activations (ggml's rule)
        for cols in [128usize, 384, 512] {
            let rows = 10usize;
            let bytes = bonsai_row(ty, rows * cols / 128, &mut r);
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
                assert_eq!(
                    one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    batched[ti * rows..(ti + 1) * rows]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "{ty:?} cols {cols}"
                );
            }
        }
    }
}
