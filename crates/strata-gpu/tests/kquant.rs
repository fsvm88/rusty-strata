//! Device integer kernels against the CPU scalar kernels (spec S19-G2b, S19-R021..R030, S19 G2c-types). The reference for
//! a kernel is `strata_gguf::vecdot::vec_dot_scalar` (K kinds, Q8_K activations) or `vec_dot_q8_0_scalar` (Q2_0, IQ4_NL,
//! Q8_0 activations) on the activation quants and scales the device produced (read back), so the integer sums are
//! compared on identical inputs and the tolerance measures only the float combination.

mod common;

use common::{Rng, gpu_or_skip, kquant_rows, rel_err, unit_vec};
use strata_gguf::vecdot::{vec_dot_q8_0_scalar, vec_dot_scalar};
use strata_gpu::{ActKind, ExpertDims, Ops, WeightKind};
use strata_reference::quant::quantize_q8_k;

/// Norm-wise tolerance of a kernel against the scalar CPU kernel on the same quants (S19-R030 (1)).
const KERNEL_TOL: f64 = 1e-5;

/// Every kind with a template kernel: all of `WeightKind::ALL` except Q8_0, which has its own kernel and tests.
fn kernel_kinds() -> Vec<WeightKind> {
    WeightKind::ALL
        .into_iter()
        .filter(|k| *k != WeightKind::Q8_0)
        .collect()
}

/// The CPU scalar kernel of `kind` on one row, with the activation scales `da` and quants `qs` the device produced.
fn cpu_dot(kind: WeightKind, row: &[u8], da: &[f32], qs: &[i8]) -> f32 {
    match kind.act() {
        ActKind::F32 => unreachable!("integer kinds only"),
        ActKind::Q8K => vec_dot_scalar(kind.ggml(), row, da, qs).expect("K kernel"),
        ActKind::Q8_0 => {
            vec_dot_q8_0_scalar(kind.ggml(), row, da, qs).expect("Q8_0-activation kernel")
        }
    }
}

/// Activation blocks per weight block (Q2_0 has two 32-value Q8_0 blocks per 64-value weight block).
fn acts_per_block(kind: WeightKind) -> usize {
    kind.block() / kind.act().block()
}

/// The device's activation quants as i8, and its scales (read back), for activation type `act`.
fn act_host(ops: &Ops, act: ActKind, x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let (words, scales) = ops.quantize_host(act, x).expect("quantize");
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
        let (qs, dev_d) = act_host(&ops, ActKind::Q8K, &x);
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
    let (qs, dev_d) = act_host(&ops, ActKind::Q8K, &x);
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

/// `y = W x` for every template kind, shapes with rows 1, 7, 33, 9 and 70001 (past the 65535 dispatch limit) and 1 to 5
/// weight blocks per row (odd counts give unaligned row starts), against the scalar kernel on the device's own quants.
// covers S19-R023
// covers S19-R024
// covers S19-R025
// covers S19-R026
// covers S19-R027
// covers S19-R030
// covers S19-R033
#[test]
fn kernels_match_scalar_kernels_on_device_quants() {
    let Some(gpu) = gpu_or_skip("kernels_match_scalar_kernels_on_device_quants") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7100);
    for kind in kernel_kinds() {
        let mut worst = 0f64;
        for (rows, blocks) in [(1usize, 1usize), (7, 2), (33, 3), (9, 5), (70001, 1)] {
            let cols = blocks * kind.block();
            let w = kquant_rows(&mut rng, kind, rows, cols, 0.05);
            let x = unit_vec(&mut rng, cols);
            let got = ops
                .matvec_kind_host(kind, &w, rows, cols, &x)
                .expect("device matvec");
            let (qs, da) = act_host(&ops, kind.act(), &x);
            let rb = blocks * kind.block_bytes();
            let want: Vec<f32> = (0..rows)
                .map(|r| cpu_dot(kind, &w[r * rb..(r + 1) * rb], &da, &qs))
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

/// One weight block per row: the device output is the CPU's integer sum, scaled. Each row is checked on its own
/// (S19-R030 (2)), against the sum of the absolute products of its terms (the float condition of the sum). Without
/// cancellation this is the relative error of the value; with cancellation the value can be much smaller than its terms,
/// so the relative error of the value alone is not the right measure.
// covers S19-R030
#[test]
fn one_block_rows_are_exact_up_to_the_float_combine() {
    let Some(gpu) = gpu_or_skip("one_block_rows_are_exact_up_to_the_float_combine") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7200);
    for kind in kernel_kinds() {
        let rows = 33;
        let w = kquant_rows(&mut rng, kind, rows, kind.block(), 1.0);
        let x = unit_vec(&mut rng, kind.block());
        let got = ops
            .matvec_kind_host(kind, &w, rows, kind.block(), &x)
            .expect("device matvec");
        let (qs, da) = act_host(&ops, kind.act(), &x);
        let rb = kind.block_bytes();
        // The condition of the float sum: the sum of the absolute products of the dequantised weights and the
        // activation (what a float error is measured against when terms cancel).
        let act_block = kind.act().block();
        let act: Vec<f32> = qs
            .iter()
            .enumerate()
            .map(|(i, &q)| f32::from(q) * da[i / act_block])
            .collect();
        let mut worst = 0f64;
        for r in 0..rows {
            let row = &w[r * rb..(r + 1) * rb];
            let want = cpu_dot(kind, row, &da, &qs);
            let mut deq = vec![0f32; kind.block()];
            strata_gguf::dequantize_row(kind.ggml(), row, &mut deq).expect("dequantise");
            let mass: f64 = deq
                .iter()
                .zip(&act)
                .map(|(d, a)| f64::from(d * a).abs())
                .sum();
            let err_abs = f64::from((got[r] - want).abs());
            let err_mass = err_abs / mass.max(f64::MIN_POSITIVE);
            let err_value = rel_err(&got[r..=r], &[want]);
            worst = worst.max(err_mass);
            assert!(
                err_mass < 1e-6,
                "{kind:?} row {r}: device {:e}, CPU {want:e}; |error| / sum|terms| = {err_mass:.2e} (|error| / |value| = {err_value:.2e})",
                got[r]
            );
        }
        eprintln!("{kind:?}: one-block worst |error| / sum|terms| {worst:.2e}");
    }
}

/// The grouped expert variant (S19-R015 for every template kind): the selected experts of a stack, a shared activation
/// and a per-slot activation (the down projection), against the scalar kernel of each expert.
// covers S19-R026
#[test]
fn expert_variant_matches_scalar_kernel_per_expert() {
    let Some(gpu) = gpu_or_skip("expert_variant_matches_scalar_kernel_per_expert") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7300);
    let (experts, rows) = (5usize, 11usize);
    let ids = [3u32, 0, 4, 2];
    let slots = ids.len();
    for kind in kernel_kinds() {
        let blocks = 2usize;
        let cols = blocks * kind.block();
        let rb = blocks * kind.block_bytes();
        let per_block = acts_per_block(kind);
        let act_block = kind.act().block();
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
            let (qs, da) = act_host(&ops, kind.act(), &x);
            let mut want = Vec::with_capacity(slots * rows);
            for (s, &e) in ids.iter().enumerate() {
                // weight blocks of this slot's activation (the whole row when shared), then in activation blocks
                let (b0, nb) = if per_slot {
                    (s * blocks, blocks)
                } else {
                    (0, blocks)
                };
                let (a0, na) = (b0 * per_block, nb * per_block);
                for r in 0..rows {
                    let row = &stack[(e as usize * rows + r) * rb..][..rb];
                    want.push(cpu_dot(
                        kind,
                        row,
                        &da[a0..a0 + na],
                        &qs[a0 * act_block..(a0 + na) * act_block],
                    ));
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

/// The device activation quantiser for Q8_0 follows the CPU's `quantize_q8_0` (one LSB on quants, equal scales), the
/// type the Q8_0-activation kinds read (S19-R021). Every kind's activation type is also one the CPU has a kernel for.
#[test]
fn q8_0_activation_matches_cpu_quantiser() {
    let Some(gpu) = gpu_or_skip("q8_0_activation_matches_cpu_quantiser") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7400);
    let x = unit_vec(&mut rng, 512);
    let (qs, da) = act_host(&ops, ActKind::Q8_0, &x);
    let cpu = strata_reference::quant::quantize_q8_0(&x);
    assert_eq!(da.len(), cpu.len());
    for (b, blk) in cpu.iter().enumerate() {
        assert!(
            rel_err(&da[b..=b], &[strata_gguf::f16_to_f32(blk.d)]) < 1e-6,
            "Q8_0 block {b} scale"
        );
        for i in 0..32 {
            let (g, w) = (i32::from(qs[b * 32 + i]), i32::from(blk.qs[i]));
            assert!(
                (g - w).abs() <= 1,
                "Q8_0 block {b} quant {i}: device {g}, CPU {w}"
            );
        }
    }
    for kind in WeightKind::ALL {
        let cpu_has = match kind.act() {
            ActKind::Q8_0 => strata_gguf::vecdot::has_kernel_q8_0(kind.ggml()),
            ActKind::Q8K => strata_gguf::vecdot::has_kernel(kind.ggml()),
            ActKind::F32 => false,
        };
        assert!(
            cpu_has,
            "{kind:?}: the CPU has no kernel for its activation type {:?}",
            kind.act()
        );
    }
}
