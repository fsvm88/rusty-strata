//! Device matvec against the CPU reference (spec S11-R013; tolerance 1e-4 norm-wise relative).

mod common;

use common::{Rng, gpu_or_skip, rel_err};
use strata_engine::linear::Matrix;
use strata_gguf::{GgmlType, dequantize_row, f32_to_f16};
use strata_gpu::{DeviceMatrix, GpuError, MatvecKernels, Weights};

const TOL: f64 = 1e-4;

/// Random Q8_0 rows: 34-byte blocks, scale in about [0.001, 0.1] with random sign.
fn q8_0_data(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        let mag = 0.001 + 0.099 * (rng.unit() * 0.5 + 0.5);
        let d = if rng.byte() & 1 == 0 { mag } else { -mag };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for _ in 0..32 {
            out.push(rng.byte());
        }
    }
    out
}

/// Random IQ2_S rows: 82-byte blocks; any byte pattern is a valid IQ2_S block, the scale is a valid small f16.
fn iq2_s_data(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols / 256 * 82);
    for _ in 0..rows * cols / 256 {
        let d = 0.001 + 0.05 * (rng.unit() * 0.5 + 0.5);
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for _ in 0..80 {
            out.push(rng.byte());
        }
    }
    out
}

// covers S11-R013
#[test]
fn q8_0_matvec_matches_f64_reference_over_shapes() {
    let Some(gpu) = gpu_or_skip("q8_0_matvec_matches_f64_reference_over_shapes") else {
        return;
    };
    let kernels = MatvecKernels::new(&gpu);
    // includes non-multiples of the 256-thread workgroup, one row, and more rows than the 65535 dispatch limit
    let shapes = [
        (1, 32),
        (3, 64),
        (7, 96),
        (255, 128),
        (256, 256),
        (257, 512),
        (1000, 224),
        (2049, 4096),
        (70001, 32),
    ];
    let mut worst = 0f64;
    for (i, &(rows, cols)) in shapes.iter().enumerate() {
        let seed = 100 + i as u64;
        let mut rng = Rng::new(seed);
        let data = q8_0_data(&mut rng, rows, cols);
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let m =
            DeviceMatrix::upload(&gpu, &kernels, Weights::Q8_0, &data, rows, cols).expect("upload");
        let got = m.matvec(&gpu, &x).expect("matvec");

        let row_bytes = cols / 32 * 34;
        let mut row = vec![0f32; cols];
        let want: Vec<f32> = (0..rows)
            .map(|r| {
                dequantize_row(
                    GgmlType::Q8_0,
                    &data[r * row_bytes..(r + 1) * row_bytes],
                    &mut row,
                )
                .expect("dequant");
                row.iter()
                    .zip(&x)
                    .map(|(w, x)| f64::from(*w) * f64::from(*x))
                    .sum::<f64>() as f32
            })
            .collect();
        let err = rel_err(&got, &want);
        worst = worst.max(err);
        assert!(
            err < TOL,
            "Q8_0 {rows}x{cols} (seed {seed}): rel err {err:e} >= {TOL:e}"
        );
    }
    eprintln!(
        "Q8_0 matvec worst rel err over {} shapes: {worst:e}",
        shapes.len()
    );
}

// covers S11-R013
#[test]
fn iq2_s_matvec_matches_cpu_integer_path() {
    let Some(gpu) = gpu_or_skip("iq2_s_matvec_matches_cpu_integer_path") else {
        return;
    };
    let kernels = MatvecKernels::new(&gpu);
    let shapes = [
        (1, 256),
        (5, 512),
        (255, 256),
        (257, 1024),
        (33, 768),
        (2048, 4096),
    ];
    let mut worst = 0f64;
    for (i, &(rows, cols)) in shapes.iter().enumerate() {
        let seed = 200 + i as u64;
        let mut rng = Rng::new(seed);
        let data = iq2_s_data(&mut rng, rows, cols);
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let m =
            DeviceMatrix::upload(&gpu, &kernels, Weights::Iq2S, &data, rows, cols).expect("upload");
        let got = m.matvec(&gpu, &x).expect("matvec");

        // the CPU path itself: Q8_K activation, exact integer sums, same float combination up to order
        let cpu = Matrix::new(&data, GgmlType::Iq2S, rows, cols).expect("cpu matrix");
        let mut want = vec![0f32; rows];
        cpu.matvec(&x, &mut want);
        let err = rel_err(&got, &want);
        worst = worst.max(err);
        assert!(
            err < TOL,
            "IQ2_S {rows}x{cols} (seed {seed}): rel err {err:e} >= {TOL:e}"
        );
    }
    eprintln!(
        "IQ2_S matvec worst rel err over {} shapes: {worst:e}",
        shapes.len()
    );
}

// covers S11-R013
#[test]
fn bad_shapes_and_lengths_are_errors_not_panics() {
    let Some(gpu) = gpu_or_skip("bad_shapes_and_lengths_are_errors_not_panics") else {
        return;
    };
    let kernels = MatvecKernels::new(&gpu);
    let mut rng = Rng::new(7);
    // 48 is not a multiple of the 32-value Q8_0 block
    let data = q8_0_data(&mut rng, 2, 64);
    assert!(matches!(
        DeviceMatrix::upload(&gpu, &kernels, Weights::Q8_0, &data, 2, 48),
        Err(GpuError::Shape(_))
    ));
    let m = DeviceMatrix::upload(&gpu, &kernels, Weights::Q8_0, &data, 2, 64).expect("upload");
    assert!(matches!(m.call(&gpu, &[0.0; 63]), Err(GpuError::Shape(_))));
}
