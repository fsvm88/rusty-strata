//! The dense F16 and BF16 matvec of the qwen4exp hyper-connection and `ssm_alpha`/`ssm_beta` weights (spec S19-R089)
//! against the engine's `Matrix::matvec` on the same bytes. The device takes the weights dequantised exactly on the
//! host (f32) and rounds the input to the matrix's type first, as the engine's `ActQuant` does, so the only
//! difference left is float order (none expected; the bound is the f32 router's, 1e-6).

mod common;

use common::{Rng, gpu_or_skip, rel_err, unit_vec};
use strata_engine::linear::Matrix;
use strata_gguf::{GgmlType, dequantize_row, f32_to_bf16, f32_to_f16};
use strata_gpu::{Graph, Ops};

/// Norm-wise bound of the device against the engine: the f32 router's per-op bound (`route` tests, moe_layer).
const BOUND: f64 = 1e-6;

/// Runs one dense half matvec of `rows` x `cols` random `ty` weights against the engine; returns the relative error.
fn check(ops: &Ops, rng: &mut Rng, ty: GgmlType, rows: usize, cols: usize, label: &str) -> f64 {
    let vals: Vec<f32> = (0..rows * cols).map(|_| rng.unit()).collect();
    let bytes: Vec<u8> = match ty {
        GgmlType::Bf16 => vals
            .iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
            .collect(),
        GgmlType::F16 => vals
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect(),
        other => panic!("{label}: not a half type: {other:?}"),
    };
    let x = unit_vec(rng, cols);

    // the engine: its own Matrix::matvec on the stored bytes
    let want = {
        let mut out = vec![0f32; rows];
        Matrix::new(&bytes, ty, rows, cols)
            .expect("half layout")
            .matvec(&x, &mut out);
        out
    };

    // the device: the exact f32 values of the same halves, the input rounded on the device
    let mut w = vec![0f32; rows * cols];
    dequantize_row(ty, &bytes, &mut w).expect("exact dequantisation");
    let gpu = ops.gpu();
    let wb = ops.buf_f32(&w).expect("buffer");
    let xb = ops.buf_f32(&x).expect("buffer");
    let xr = ops.buf_zero((cols * 4) as u64).expect("buffer");
    let yb = ops.buf_zero((rows * 4) as u64).expect("buffer");
    let mut g = Graph::new();
    ops.matvec_dense16(
        &mut g,
        &wb,
        &xb,
        &xr,
        &yb,
        rows as u32,
        cols as u32,
        ty == GgmlType::Bf16,
    );
    let staging = gpu.staging((rows * 4) as u64);
    g.execute(gpu, Some((&yb, &staging, (rows * 4) as u64)))
        .expect("graph");
    let got = gpu.map_read_f32(&staging, rows).expect("readback");

    let err = rel_err(&got, &want);
    let exact = got
        .iter()
        .zip(&want)
        .filter(|(g, w)| g.to_bits() == w.to_bits())
        .count();
    eprintln!("{label}: rel err {err:.2e}, {exact} of {rows} outputs bit-exact");
    err
}

// covers S19-R089
#[test]
fn dense16_matvec_matches_engine_matvec() {
    let Some(gpu) = gpu_or_skip("dense16_matvec_matches_engine_matvec") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(89);
    // the qwen4exp shapes (rows x cols): hc down, hc up, hc inject, ssm_alpha/ssm_beta; each case runs alone so the
    // device holds one f32 weight matrix at a time (13 MB for the two hc matrices)
    let cases: [(&str, GgmlType, usize, usize); 6] = [
        ("bf16 hc down 320x10240", GgmlType::Bf16, 320, 10240),
        ("bf16 hc up 10240x320", GgmlType::Bf16, 10240, 320),
        ("bf16 hc inject 4x10240", GgmlType::Bf16, 4, 10240),
        ("bf16 ssm_alpha 48x2560", GgmlType::Bf16, 48, 2560),
        // rows not a multiple of the 8-row workgroup group, F16
        ("f16 13x40", GgmlType::F16, 13, 40),
        ("f16 1x8", GgmlType::F16, 1, 8),
    ];
    for (label, ty, rows, cols) in cases {
        let err = check(&ops, &mut rng, ty, rows, cols, label);
        assert!(
            err < BOUND,
            "{label}: rel err {err:.2e} over the bound {BOUND:.0e}"
        );
    }
}
