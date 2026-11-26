//! The device form of the three Ternary Bonsai 2-bit packings (`device_layout`, kind `Pq2x`, `kq_pq2x.wgsl`) against the CPU scalar kernel of the
//! source type on the same activation quants: Q2_0 (pairs of 64-value blocks), PQ2_0 (blocks of 128) and PTQ1_0 (repacked to PQ2_0 first).
//! The integer sums are compared on identical inputs, so the tolerance measures only the float combination.
#![allow(missing_docs)]

mod common;

use common::{Rng, gpu_or_skip, kquant_rows, rel_err, unit_vec};
use strata_gguf::vecdot::vec_dot_q8_0_scalar;
use strata_gpu::{ActKind, Ops, WeightKind, device_layout};

// covers S19-R021 (a device form of the 2-bit Bonsai kinds)
#[test]
fn the_pq2x_device_form_matches_the_cpu_kernel_of_each_source_packing() {
    let Some(gpu) =
        gpu_or_skip("the_pq2x_device_form_matches_the_cpu_kernel_of_each_source_packing")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7300);
    for src in [WeightKind::Q2_0, WeightKind::Pq2_0, WeightKind::Ptq1_0] {
        let mut worst = 0f64;
        for (rows, cols) in [
            (1usize, 128usize),
            (7, 256),
            (33, 384),
            (9, 640),
            (5000, 128),
        ] {
            let w = kquant_rows(&mut rng, src, rows, cols, 0.05);
            let x = unit_vec(&mut rng, cols);
            let (kind, packed) = device_layout(src, &w, cols);
            assert_eq!(
                kind,
                WeightKind::Pq2x,
                "{src:?} {cols} columns runs as Pq2x"
            );
            let got = ops
                .matvec_kind_host(kind, &packed, rows, cols, &x)
                .expect("device matvec");
            let (words, da) = ops.quantize_host(ActKind::Q8_0, &x).expect("quantise");
            let qs: Vec<i8> = words
                .iter()
                .flat_map(|w| w.to_le_bytes().map(|b| b as i8))
                .collect();
            let rb = cols / src.ggml().block_elems() * src.ggml().block_bytes();
            let want: Vec<f32> = (0..rows)
                .map(|r| {
                    vec_dot_q8_0_scalar(src.ggml(), &w[r * rb..(r + 1) * rb], &da, &qs)
                        .expect("Q8_0-activation kernel")
                })
                .collect();
            let err = rel_err(&got, &want);
            worst = worst.max(err);
            assert!(
                err < 1e-5,
                "{src:?} rows {rows} cols {cols}: rel err {err:.2e}"
            );
        }
        eprintln!("{src:?} as Pq2x: worst norm-wise rel err {worst:.2e}");
    }
}

#[test]
fn a_width_that_is_not_a_multiple_of_128_keeps_the_native_form() {
    // Q2_0 pairs blocks of 64 into one device block: a row of one block cannot pair, so it stays native (and PTQ1_0 only repacks to PQ2_0)
    let mut rng = Rng::new(7301);
    let w = kquant_rows(&mut rng, WeightKind::Q2_0, 4, 64, 0.05);
    let (kind, bytes) = device_layout(WeightKind::Q2_0, &w, 64);
    assert_eq!(kind, WeightKind::Q2_0);
    assert_eq!(bytes, w);
    let w = kquant_rows(&mut rng, WeightKind::Ptq1_0, 4, 128, 0.05);
    let (kind, _) = device_layout(WeightKind::Ptq1_0, &w, 64);
    assert_eq!(kind, WeightKind::Pq2_0);
}
