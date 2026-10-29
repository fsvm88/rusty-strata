//! Device K-quant kernels against the CPU scalar kernels (spec S19-G2b, S19-R021..R030). The reference for a kernel is
//! `strata_gguf::vecdot::vec_dot_scalar` on the activation quants and scales the device produced (read back), so the
//! integer sums are compared on identical inputs and the tolerance measures only the float combination.

mod common;

use common::{Rng, gpu_or_skip, kquant_rows, rel_err, unit_vec};
use strata_engine::quant::quantize_q8_k;
use strata_gguf::vecdot::vec_dot_scalar;
use strata_gpu::{ActKind, ExpertDims, Ops, WeightKind};

/// Norm-wise tolerance of a kernel against the scalar CPU kernel on the same quants (S19-R030 (1)).
const KERNEL_TOL: f64 = 1e-5;

/// The device's activation quants as i8, and its scales (read back).
fn act_host(ops: &Ops, x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let (words, scales) = ops.quantize_host(ActKind::Q8K, x).expect("quantize");
    let qs = words
        .iter()
        .flat_map(|w| w.to_le_bytes().map(|b| b as i8))
        .collect();
    (qs, scales)
}

// covers S19-R022
#[test]
fn q8k_quantiser_matches_cpu_within_one_lsb() {
    let Some(gpu) = gpu_or_skip("q8k_quantiser_matches_cpu_within_one_lsb") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7001);
    let (mut quants_off, mut quants, mut worst_d) = (0usize, 0usize, 0f64);
    for n in [256usize, 512, 256 * 5] {
        let x: Vec<f32> = unit_vec(&mut rng, n).iter().map(|v| v * 37.0).collect();
        let (qs, dev_d) = act_host(&ops, &x);
        for (b, blk) in quantize_q8_k(&x).iter().enumerate() {
            worst_d = worst_d.max(rel_err(&[dev_d[b]], &[blk.d]));
            for i in 0..256 {
                let (g, w) = (i32::from(qs[b * 256 + i]), i32::from(blk.qs[i]));
                quants += 1;
                if g != w {
                    quants_off += 1;
                    assert!(
                        (g - w).abs() == 1,
                        "block {b} element {i}: device {g}, CPU {w} (more than one LSB)"
                    );
                }
            }
        }
    }
    eprintln!(
        "Q8_K quantiser: {quants_off} of {quants} quants differ by one LSB; worst scale rel err {worst_d:.2e}"
    );
    assert!(worst_d < 1e-6, "scale rel err {worst_d:.2e}");
}

// covers S19-R022
#[test]
fn q8k_quantiser_tie_and_zero_blocks_match_cpu_exactly() {
    let Some(gpu) = gpu_or_skip("q8k_quantiser_tie_and_zero_blocks_match_cpu_exactly") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // Block 0: |max| = 5 at element 2 (+5) and at element 7 (-5); the CPU takes the first, so its sign is +, the
    // iscale is -127 / 5 and element 2 quantises to -127. Block 1: all zeros (d = 0, quants 0).
    let mut x = vec![0f32; 512];
    x[2] = 5.0;
    x[7] = -5.0;
    x[9] = 1.5;
    x[100] = -3.25;
    x[200] = 2.0;
    let (qs, dev_d) = act_host(&ops, &x);
    let cpu = quantize_q8_k(&x);
    assert_eq!(
        qs[2], -127,
        "the first of the tied maxima must set the sign"
    );
    assert_eq!(qs[7], 127, "the later tied element quantises to +127");
    for (b, blk) in cpu.iter().enumerate() {
        assert!(rel_err(&[dev_d[b]], &[blk.d]) < 1e-6, "block {b} scale");
        for i in 0..256 {
            assert_eq!(
                i32::from(qs[b * 256 + i]),
                i32::from(blk.qs[i]),
                "block {b} element {i}"
            );
        }
    }
    assert_eq!(dev_d[1], 0.0, "zero block has scale 0");
}

/// `y = W x` for every kind, shapes with rows 1, 7, 33 and 70001 (past the 65535 dispatch limit) and 1 to 5 blocks per
/// row (odd counts give unaligned row starts), against the scalar kernel on the device's own quants.
// covers S19-R023
// covers S19-R024
// covers S19-R025
// covers S19-R026
// covers S19-R027
// covers S19-R030
#[test]
fn k_kernels_match_scalar_kernels_on_device_quants() {
    let Some(gpu) = gpu_or_skip("k_kernels_match_scalar_kernels_on_device_quants") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7100);
    for kind in [WeightKind::Iq2S, WeightKind::Q4K, WeightKind::Q6K] {
        let mut worst = 0f64;
        for (rows, blocks) in [(1usize, 1usize), (7, 2), (33, 3), (9, 5), (70001, 1)] {
            let cols = blocks * 256;
            let w = kquant_rows(&mut rng, kind, rows, cols, 0.05);
            let x = unit_vec(&mut rng, cols);
            let got = ops
                .matvec_kind_host(kind, &w, rows, cols, &x)
                .expect("device matvec");
            let (qs, da) = act_host(&ops, &x);
            let rb = blocks * kind.block_bytes();
            let want: Vec<f32> = (0..rows)
                .map(|r| {
                    vec_dot_scalar(kind.ggml(), &w[r * rb..(r + 1) * rb], &da, &qs)
                        .expect("scalar kernel")
                })
                .collect();
            let err = rel_err(&got, &want);
            worst = worst.max(err);
            assert!(
                err < KERNEL_TOL,
                "{kind:?} rows {rows} blocks {blocks}: rel err {err:.2e}"
            );
        }
        eprintln!("{kind:?}: worst norm-wise rel err {worst:.2e} over five shapes");
    }
}

/// One block per row with unit scales: the device output is the CPU's integer sum, scaled (rel err below 1e-6).
// covers S19-R030
#[test]
fn one_block_rows_are_exact_up_to_the_float_combine() {
    let Some(gpu) = gpu_or_skip("one_block_rows_are_exact_up_to_the_float_combine") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7200);
    for kind in [WeightKind::Iq2S, WeightKind::Q4K, WeightKind::Q6K] {
        let rows = 33;
        let w = kquant_rows(&mut rng, kind, rows, 256, 1.0);
        let x = unit_vec(&mut rng, 256);
        let got = ops
            .matvec_kind_host(kind, &w, rows, 256, &x)
            .expect("device matvec");
        let (qs, da) = act_host(&ops, &x);
        let rb = kind.block_bytes();
        for r in 0..rows {
            let want = vec_dot_scalar(kind.ggml(), &w[r * rb..(r + 1) * rb], &da, &qs).unwrap();
            let err = rel_err(&got[r..=r], &[want]);
            assert!(err < 1e-6, "{kind:?} row {r}: rel err {err:.2e}");
        }
    }
}

/// The grouped expert variant (S19-R015 for K kinds): the selected experts of a stack, a shared activation and a
/// per-slot activation (the down projection), against the scalar kernel of each expert.
// covers S19-R026
#[test]
fn expert_variant_matches_scalar_kernel_per_expert() {
    let Some(gpu) = gpu_or_skip("expert_variant_matches_scalar_kernel_per_expert") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7300);
    let (experts, rows, cols) = (5usize, 11usize, 512usize);
    let blocks = cols / 256;
    let ids = [3u32, 0, 4, 2];
    let slots = ids.len();
    for kind in [WeightKind::Iq2S, WeightKind::Q4K, WeightKind::Q6K] {
        let rb = blocks * kind.block_bytes();
        let stack = kquant_rows(&mut rng, kind, experts * rows, cols, 0.05);
        for per_slot in [false, true] {
            let x_len = if per_slot { slots * cols } else { cols };
            let x = unit_vec(&mut rng, x_len);
            let dims = ExpertDims {
                rows: rows as u32,
                cols: cols as u32,
                slots: slots as u32,
                per_slot,
            };
            let got = ops
                .expert_matvec_kind_host(kind, &stack, dims, &ids, &x)
                .expect("device expert matvec");
            let (qs, da) = act_host(&ops, &x);
            let mut want = Vec::with_capacity(slots * rows);
            for (s, &e) in ids.iter().enumerate() {
                let (b0, nb) = if per_slot {
                    (s * blocks, blocks)
                } else {
                    (0, blocks)
                };
                for r in 0..rows {
                    let row = &stack[(e as usize * rows + r) * rb..][..rb];
                    want.push(
                        vec_dot_scalar(
                            kind.ggml(),
                            row,
                            &da[b0..b0 + nb],
                            &qs[b0 * 256..(b0 + nb) * 256],
                        )
                        .expect("scalar kernel"),
                    );
                }
            }
            let err = rel_err(&got, &want);
            assert!(
                err < KERNEL_TOL,
                "{kind:?} per_slot {per_slot}: rel err {err:.2e}"
            );
        }
    }
}
