//! Tiled (chunk) matvecs against the one-token kernels (spec S19-R107): every kind's chunk kernel must give, for each
//! token on its own, bit-for-bit the same result as the one-token kernel on that token's activation (the weight
//! sub-block is loaded once, but the per-token arithmetic and reduction are the one-token order). The routed-expert
//! chunk kernel (bucketed by expert) is checked the same way against the one-token grouped expert matvec, for a shared
//! activation (gate and up) and a per-slot one (down).

mod common;
#[path = "common/shared.rs"]
mod shared;

use common::{Rng, gpu_or_skip, kquant_rows, unit_vec};
use shared::f32_rows;
use strata_gpu::{ActKind, ExpertDims, KQ_MAX_T, Ops, WeightKind};

/// Every kind with a tiled kernel: all `WeightKind::ALL` (Q8_0 included) and F32.
fn kinds() -> Vec<WeightKind> {
    let mut v = WeightKind::ALL.to_vec();
    v.push(WeightKind::F32);
    v
}

fn weights(rng: &mut Rng, kind: WeightKind, rows: usize, cols: usize) -> Vec<u8> {
    if kind == WeightKind::F32 {
        f32_rows(rng, rows, cols)
    } else {
        kquant_rows(rng, kind, rows, cols, 0.05)
    }
}

/// Asserts the chunk result of `got` (token-major `[t][n]`) is bit-identical to the per-token `want`.
fn same_bits(what: &str, t: usize, n: usize, got: &[f32], want: &[f32]) {
    for ti in 0..t {
        for i in 0..n {
            let (g, w) = (got[ti * n + i], want[ti * n + i]);
            assert!(
                g.to_bits() == w.to_bits(),
                "{what}: token {ti} index {i}: chunk {g:?} ({:08x}), one-token {w:?} ({:08x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }
}

// covers S19-R107
#[test]
fn tiled_dense_matvecs_match_the_one_token_kernels_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("tiled_dense_matvecs_match_the_one_token_kernels_bit_for_bit")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9100);
    for kind in kinds() {
        for (rows, blocks, t) in [
            (1usize, 1usize, 1usize),
            (7, 2, 2),
            (33, 3, 3),
            (8, 1, 8),
            (9, 2, 16),
        ] {
            let cols = blocks * kind.block();
            let w = weights(&mut rng, kind, rows, cols);
            let xs: Vec<Vec<f32>> = (0..t).map(|_| unit_vec(&mut rng, cols)).collect();
            let flat: Vec<f32> = xs.iter().flatten().copied().collect();
            let got = ops
                .matvec_kind_t_host(kind, &w, rows, cols, &flat, t)
                .expect("chunk matvec");
            let mut want = Vec::with_capacity(t * rows);
            for x in &xs {
                want.extend(
                    ops.matvec_kind_host(kind, &w, rows, cols, x)
                        .expect("one-token matvec"),
                );
            }
            same_bits(
                &format!("{kind:?} rows {rows} blocks {blocks} t {t}"),
                t,
                rows,
                &got,
                &want,
            );
        }
        eprintln!("{kind:?}: chunk matvecs bit-identical to the one-token kernels");
    }
}

// covers S19-R107
#[test]
fn tiled_expert_matvecs_match_the_one_token_experts_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("tiled_expert_matvecs_match_the_one_token_experts_bit_for_bit")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9200);
    let (experts, rows, blocks, k) = (5usize, 11usize, 2usize, 3usize);
    for kind in kinds() {
        let cols = blocks * kind.block();
        let stack = weights(&mut rng, kind, experts * rows, cols);
        for (t, per_slot) in [(1usize, false), (2, false), (3, true), (4, true)] {
            // each token selects k distinct experts
            let mut ids: Vec<u32> = Vec::new();
            let mut xs: Vec<Vec<f32>> = Vec::new();
            for _ in 0..t {
                let mut chosen: Vec<u32> = Vec::new();
                while chosen.len() < k {
                    let e = (rng.byte() as u32) % experts as u32;
                    if !chosen.contains(&e) {
                        chosen.push(e);
                    }
                }
                ids.extend(&chosen);
                let n = if per_slot { k * cols } else { cols };
                xs.push(unit_vec(&mut rng, n));
            }
            let flat: Vec<f32> = xs.iter().flatten().copied().collect();
            let dims_chunk = ExpertDims {
                rows: rows as u32,
                cols: cols as u32,
                slots: (t * k) as u32,
                per_slot,
            };
            let got = ops
                .expert_matvec_kind_t_host(
                    kind,
                    &stack,
                    dims_chunk,
                    experts as u32,
                    k as u32,
                    &ids,
                    &flat,
                )
                .expect("chunk expert matvec");
            let mut want = Vec::with_capacity(t * k * rows);
            for ti in 0..t {
                let dims_token = ExpertDims {
                    rows: rows as u32,
                    cols: cols as u32,
                    slots: k as u32,
                    per_slot,
                };
                want.extend(
                    ops.expert_matvec_kind_host(
                        kind,
                        &stack,
                        dims_token,
                        &ids[ti * k..(ti + 1) * k],
                        &xs[ti],
                    )
                    .expect("one-token expert matvec"),
                );
            }
            same_bits(
                &format!("{kind:?} experts {experts} rows {rows} t {t} per_slot {per_slot}"),
                t * k,
                rows,
                &got,
                &want,
            );
        }
        eprintln!("{kind:?}: chunk expert matvecs bit-identical to the one-token kernels");
    }
}

// covers S19-R107
#[test]
fn tiled_matvecs_refuse_chunks_outside_the_kernel_limits() {
    let Some(gpu) = gpu_or_skip("tiled_matvecs_refuse_chunks_outside_the_kernel_limits") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let (rows, cols) = (4usize, 32usize);
    // t = 0 and t > MAX_T are refused before anything is dispatched (no buffers are needed)
    let mut rng = Rng::new(9300);
    let w = kquant_rows(&mut rng, WeightKind::Q8_0, rows, cols, 0.05);
    let bad = ops
        .matvec_kind_t_host(WeightKind::Q8_0, &w, rows, cols, &[0.0; 32], 0)
        .expect_err("t = 0 is refused");
    assert!(matches!(bad, strata_gpu::GpuError::Shape(_)), "{bad:?}");
    let too_many = (KQ_MAX_T + 1) as usize;
    let flat = vec![0.0f32; too_many * cols];
    let bad = ops
        .matvec_kind_t_host(WeightKind::Q8_0, &w, rows, cols, &flat, too_many)
        .expect_err("t > MAX_T is refused");
    assert!(matches!(bad, strata_gpu::GpuError::Shape(_)), "{bad:?}");
    // an expert chunk whose slot count is not t * n_used
    let dims = ExpertDims {
        rows: rows as u32,
        cols: cols as u32,
        slots: 5,
        per_slot: false,
    };
    let bad = ops
        .expert_matvec_kind_t_host(
            WeightKind::Q8_0,
            &w,
            dims,
            4,
            2,
            &[0, 1, 0, 1, 0],
            &[0.0; 128],
        )
        .expect_err("5 slots is not 2 tokens of 2");
    assert!(matches!(bad, strata_gpu::GpuError::Shape(_)), "{bad:?}");
    // one expert assigned more than MAX_T times: the kernel's assignment list holds 16 entries per expert, so the
    // extras would be silently skipped (the router never does this: each token picks distinct experts)
    let dims = ExpertDims {
        rows: rows as u32,
        cols: cols as u32,
        slots: 32,
        per_slot: false,
    };
    let x = vec![0.0f32; 16 * cols];
    let bad = ops
        .expert_matvec_kind_t_host(WeightKind::Q8_0, &w, dims, 4, 2, &[0u32; 32], &x)
        .expect_err("32 assignments of one expert");
    assert!(matches!(bad, strata_gpu::GpuError::Shape(_)), "{bad:?}");
    // the kinds' activation rule holds for the tiled kernels too
    assert_eq!(WeightKind::Q4K.act(), ActKind::Q8K);
    assert_eq!(WeightKind::Q8_0.act(), ActKind::Q8_0);
}
