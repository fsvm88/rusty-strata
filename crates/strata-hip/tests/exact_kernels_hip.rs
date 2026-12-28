//! The block-parallel K-quant/IQ matvec, the parallel Q8_K quantiser and the parallel router are bit-identical to the
//! CPU engine's own kernels (`Matrix::matvec`, `quantize_q8_k`, `ops::softmax` + `moe::top_k`). Random weights and
//! activations, awkward shapes (row counts that are not a multiple of the workgroup's rows, one block per row up to
//! many), every kind the exact path covers. An earlier serial kernel matched the CPU only for one-block rows (the
//! compiler fused its per-block multiply-add); these tests are what pins the multi-block chain.
#![allow(missing_docs, dead_code)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::{Rng, f32_bytes, hip_or_skip, kquant_rows};
use strata_engine::linear::Matrix;
use strata_gguf::GgmlType;

/// The CPU's Q8_K activation as the device's two arrays.
fn cpu_q8k(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let blocks = strata_reference::quant::quantize_q8_k(x);
    let d = blocks.iter().flat_map(|b| b.d.to_le_bytes()).collect();
    let qs = blocks
        .iter()
        .flat_map(|b| b.qs.iter().map(|&v| v as u8))
        .collect();
    (d, qs)
}

// covers S11-R013
#[test]
fn the_q8k_quantiser_and_every_k_quant_matvec_are_the_cpu_engines_bit_for_bit() {
    let Some(hip) = hip_or_skip() else { return };
    let kinds = [
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq2S,
        GgmlType::Iq3S,
        GgmlType::Iq1M,
    ];
    let mut rng = Rng::new(0xC0FFEE);
    let mut checks = 0usize;
    for ty in kinds {
        // (cols, rows): 1, 2, 3, 8, 16 and 40 blocks per row; row counts that do not divide the workgroup
        for (cols, rows) in [
            (256usize, 5usize),
            (512, 33),
            (768, 77),
            (2048, 131),
            (4096, 40),
            (10240, 9),
        ] {
            let w = kquant_rows(&mut rng, ty, rows, cols, 0.05);
            let wbuf = hip.buffer(&w).unwrap();
            let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
            let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
            let nb = cols / 256;
            let (d, q) = (hip.alloc(nb * 4).unwrap(), hip.alloc(cols).unwrap());
            hip.quantize_q8_k(&xbuf, &d, &q, cols).unwrap();
            let (want_d, want_q) = cpu_q8k(&x);
            assert_eq!(
                hip.download(&d, nb * 4).unwrap(),
                want_d,
                "{ty:?} {cols}: scales"
            );
            let got_q = hip.download(&q, cols).unwrap();
            if got_q != want_q {
                let at = (0..cols).find(|&i| got_q[i] != want_q[i]).unwrap();
                let blk = at / 256;
                let bx = &x[blk * 256..(blk + 1) * 256];
                let amax = bx.iter().fold(0f32, |a, v| a.max(v.abs()));
                let ties = bx.iter().filter(|v| v.abs() == amax).count();
                panic!(
                    "{ty:?} {cols}: quants differ first at {at} (block {blk}): device {} cpu {}, x = {}, block max |x| = {amax} x{ties}",
                    got_q[at] as i8, want_q[at] as i8, x[at]
                );
            }
            let y = hip.alloc(rows * 4).unwrap();
            hip.matvec_q8k(ty, &wbuf, &d, &q, &y, cols, rows).unwrap();
            let mut want = vec![0f32; rows];
            Matrix::new(&w, ty, rows, cols)
                .unwrap()
                .matvec(&x, &mut want);
            let got = hip.download_f32(&y, rows).unwrap();
            let bad = (0..rows)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{ty:?} {rows}x{cols}: {bad} rows differ from the CPU engine"
            );
            checks += 1;
        }
    }
    // activations that stress the quantiser: ties for the largest magnitude (the first wins), all zero, one spike
    let cols = 512usize;
    let cases: Vec<Vec<f32>> = vec![
        (0..cols)
            .map(|i| {
                if i % 7 == 0 {
                    2.0
                } else if i % 11 == 0 {
                    -2.0
                } else {
                    0.5
                }
            })
            .collect(),
        vec![0.0; cols],
        (0..cols)
            .map(|i| if i == 300 { -9.0 } else { 0.001 * i as f32 })
            .collect(),
    ];
    for (n, x) in cases.iter().enumerate() {
        let xbuf = hip.buffer(&f32_bytes(x)).unwrap();
        let (d, q) = (hip.alloc(8).unwrap(), hip.alloc(cols).unwrap());
        hip.quantize_q8_k(&xbuf, &d, &q, cols).unwrap();
        let (want_d, want_q) = cpu_q8k(x);
        assert_eq!(hip.download(&q, cols).unwrap(), want_q, "case {n}");
        assert_eq!(hip.download(&d, 8).unwrap(), want_d, "case {n}");
    }
    eprintln!("{checks} (kind, shape) matvecs bit-identical to the CPU engine");
}

// covers S11-R012: a poisoned row (NaN or +inf logit) must not become NaN expert weights
#[test]
fn a_router_row_with_non_finite_logits_still_gives_finite_weights() {
    let Some(hip) = hip_or_skip() else { return };
    let n = 16;
    for bad in [
        // a NaN among finite logits
        vec![
            0.1f32,
            0.2,
            f32::NAN,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
        ],
        // a +inf logit: the softmax max is finite, the inf entry must get probability 0
        vec![
            0.1f32,
            0.2,
            f32::INFINITY,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
        ],
        // a -inf logit is a normal zero-probability entry
        vec![
            0.1f32,
            0.2,
            f32::NEG_INFINITY,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
        ],
        // every logit non-finite: the selection must still be in range with zero weights
        vec![f32::NAN; 16],
    ] {
        let lb = hip.buffer(&f32_bytes(&bad)).unwrap();
        let (p, i, w) = (
            hip.alloc(n * 4).unwrap(),
            hip.alloc(4 * 4).unwrap(),
            hip.alloc(4 * 4).unwrap(),
        );
        hip.router(&lb, n, 4, true, &p, &i, &w).unwrap();
        let probs = hip.download_f32(&p, n).unwrap();
        let ids = hip.download_i32(&i, 4).unwrap();
        let wts = hip.download_f32(&w, 4).unwrap();
        assert!(probs.iter().all(|v| v.is_finite()), "probs {probs:?}");
        assert!(wts.iter().all(|v| v.is_finite()), "wts {wts:?}");
        assert!(
            ids.iter().all(|&e| (0..n as i32).contains(&e)),
            "ids {ids:?}"
        );
        if bad.iter().all(|v| !v.is_finite()) {
            assert!(
                wts.iter().all(|&v| v == 0.0),
                "an all-poisoned row has zero weights: {wts:?}"
            );
        }
        // a non-finite entry never receives probability mass
        for (at, &v) in bad.iter().enumerate() {
            if !v.is_finite() {
                assert_eq!(probs[at], 0.0, "entry {at} of {bad:?}");
            }
        }
    }
}

// covers S11-R012: the DeepSeek router (sigmoid and softmax arms) takes the same view of a poisoned row
#[test]
fn a_deepseek_router_row_with_non_finite_logits_still_gives_finite_weights() {
    let Some(hip) = hip_or_skip() else { return };
    let n = 16;
    for sigmoid in [false, true] {
        for bad in [
            vec![
                0.1f32,
                0.2,
                f32::NAN,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                1.0,
                1.1,
                1.2,
                1.3,
                1.4,
                1.5,
                1.6,
            ],
            vec![f32::NAN; 16],
        ] {
            let lb = hip.buffer(&f32_bytes(&bad)).unwrap();
            let (i, w) = (hip.alloc(4 * 4).unwrap(), hip.alloc(4 * 4).unwrap());
            hip.route_ds2(&lb, None, n, 4, sigmoid, (0, 0), true, 1.0, &i, &w, 1)
                .unwrap();
            let ids = hip.download_i32(&i, 4).unwrap();
            let wts = hip.download_f32(&w, 4).unwrap();
            assert!(
                wts.iter().all(|v| v.is_finite()),
                "sigmoid={sigmoid} wts {wts:?}"
            );
            assert!(
                ids.iter().all(|&e| (0..n as i32).contains(&e)),
                "ids {ids:?}"
            );
        }
    }
}

// covers S11-R013
#[test]
fn the_parallel_router_is_the_cpu_softmax_and_top_k() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(77);
    for (n, k, norm) in [
        (8usize, 2usize, true),
        (60, 4, false),
        (64, 8, true),
        (128, 8, true),
        (256, 8, true),
        (300, 12, true),
        (131, 7, false),
    ] {
        for round in 0..6 {
            let mut logits: Vec<f32> = (0..n).map(|_| rng.unit() * 6.0).collect();
            if round == 3 {
                // exact ties: the lower index must win
                for v in logits.iter_mut().step_by(5) {
                    *v = 1.25;
                }
            }
            if round == 4 {
                logits.iter_mut().for_each(|v| *v = 0.5);
            }
            let lb = hip.buffer(&f32_bytes(&logits)).unwrap();
            let (p, i, w) = (
                hip.alloc(n * 4).unwrap(),
                hip.alloc(k * 4).unwrap(),
                hip.alloc(k * 4).unwrap(),
            );
            hip.router(&lb, n, k, norm, &p, &i, &w).unwrap();
            let mut probs = logits.clone();
            strata_engine::ops::softmax(&mut probs);
            // The probabilities are the CPU's bit for bit: the vector `expf` has the engine's own constants and the tail
            // of fewer than 8 entries uses a port of the host C library's `expf`.
            let got_p = hip.download_f32(&p, n).unwrap();
            assert_eq!(got_p, probs, "n={n} round {round}: probabilities");
            let ids = strata_engine::moe::top_k(&got_p, k);
            let mut sum = 0f32;
            for &e in &ids {
                sum += got_p[e];
            }
            let denom = sum.max(6.1035156e-5);
            let wts: Vec<f32> = ids
                .iter()
                .map(|&e| if norm { got_p[e] / denom } else { got_p[e] })
                .collect();
            let got_ids: Vec<usize> = hip
                .download_i32(&i, k)
                .unwrap()
                .into_iter()
                .map(|v| v as usize)
                .collect();
            assert_eq!(got_ids, ids, "n={n} round {round}: experts");
            assert_eq!(
                hip.download_f32(&w, k).unwrap(),
                wts,
                "n={n} round {round}: weights"
            );
        }
    }
}

// covers S11-R013
#[test]
fn iq4_xs_iq4_nl_and_q2_0_matvecs_are_the_cpu_engines_bit_for_bit() {
    use strata_hip::{RowSel, RowsAct};
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(0x1A4);
    for ty in [GgmlType::Iq4Xs, GgmlType::Iq4Nl, GgmlType::Q2_0] {
        // columns: one block to many; rows that do not divide the workgroup
        for (cols, rows) in [
            (256usize, 5usize),
            (512, 33),
            (768, 77),
            (2048, 40),
            (9216, 9),
        ] {
            let w = kquant_rows(&mut rng, ty, rows, cols, 0.05);
            let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
            let mut want = vec![0f32; rows];
            Matrix::new(&w, ty, rows, cols)
                .unwrap()
                .matvec(&x, &mut want);
            let wbuf = hip.buffer(&w).unwrap();
            let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
            let y = hip.alloc(rows * 4).unwrap();
            if ty == GgmlType::Iq4Xs {
                let nb = cols / 256;
                let (d, q) = (hip.alloc(nb * 4).unwrap(), hip.alloc(cols).unwrap());
                hip.quantize_q8_k(&xbuf, &d, &q, cols).unwrap();
                let sel = RowSel::rows(1, cols, nb, rows);
                // SAFETY: the selection is plain (no ids or table) and every buffer holds its shape.
                unsafe {
                    hip.matvec_rows(ty, &wbuf, 0, RowsAct::Q8K(&d, &q), &y, cols, rows, &sel)
                        .unwrap();
                }
            } else {
                let nb = cols / 32;
                let (d, q) = (hip.alloc(nb * 2).unwrap(), hip.alloc(cols).unwrap());
                hip.quantize_q8_0(&xbuf, &d, &q, cols).unwrap();
                let sel = RowSel::rows(1, cols, nb, rows);
                // SAFETY: the selection is plain (no ids or table) and every buffer holds its shape.
                unsafe {
                    hip.matvec_rows(ty, &wbuf, 0, RowsAct::Q8_0(&d, &q), &y, cols, rows, &sel)
                        .unwrap();
                }
            }
            let got = hip.download_f32(&y, rows).unwrap();
            let bad = (0..rows)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{ty:?} {rows}x{cols}: {bad} rows differ from the CPU engine"
            );
        }
    }
}

// covers S11-R013
#[test]
fn the_quantisers_refuse_a_destination_that_cannot_hold_the_output() {
    use strata_hip::HipError;
    let Some(hip) = hip_or_skip() else { return };
    let x = hip.buffer(&f32_bytes(&vec![0.5f32; 64])).unwrap();
    // 64 values are two Q8_0 blocks: 4 scale bytes and 64 quant bytes
    let (d, q) = (hip.alloc(4).unwrap(), hip.alloc(16).unwrap());
    assert!(matches!(
        hip.quantize_q8_0(&x, &d, &q, 64),
        Err(HipError::Invalid(_))
    ));
    let (d, q) = (hip.alloc(4).unwrap(), hip.alloc(64).unwrap());
    assert!(hip.quantize_q8_0(&x, &d, &q, 64).is_ok());
    // 256 values are one Q8_K block: 4 scale bytes and 256 quant bytes
    let x = hip.buffer(&f32_bytes(&vec![0.5f32; 256])).unwrap();
    let (d, q) = (hip.alloc(3).unwrap(), hip.alloc(255).unwrap());
    assert!(matches!(
        hip.quantize_q8_k(&x, &d, &q, 256),
        Err(HipError::Invalid(_))
    ));
}

// covers S11-R013: the routed gate/up pair launch (ADR 0051 step 3) equals the CPU engine's matvec of each token's expert.
// covers S19-R136 (the pair kernel's up-front 16-byte loads; Q4_K and Q5_K at one to eight blocks a row)
// covers S19-R144 (the Q6_K pair on the wave kernel's rows: the 2- and 8-block unrolled forms and the generic loop)
#[test]
fn the_routed_pair_launch_is_the_cpu_engines_bit_for_bit() {
    use strata_hip::RowSel;
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(0xBEEF);
    let (ne, ntok) = (5usize, 4usize);
    let ids_host = [3i32, 0, 4, 3];
    let ids = hip
        .buffer(
            &ids_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q2K, GgmlType::Q6K] {
        for (cols, rows) in [
            (256usize, 5usize),
            (512, 33),
            (1024, 70),
            (2048, 131),
            (4096, 40),
        ] {
            let w1 = kquant_rows(&mut rng, ty, rows * ne, cols, 0.05);
            let w2 = kquant_rows(&mut rng, ty, rows * ne, cols, 0.05);
            let per = w1.len() / ne;
            let (b1, b2) = (hip.buffer(&w1).unwrap(), hip.buffer(&w2).unwrap());
            let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
            let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
            let nb = cols / 256;
            let (d, q) = (hip.alloc(nb * 4).unwrap(), hip.alloc(cols).unwrap());
            hip.quantize_q8_k(&xbuf, &d, &q, cols).unwrap();
            let (y1, y2) = (
                hip.alloc(ntok * rows * 4).unwrap(),
                hip.alloc(ntok * rows * 4).unwrap(),
            );
            // SAFETY: `ids_host` holds ids below `ne = 5`, each weight buffer holds five live expert rows `per` bytes
            // apart, and the activation/output buffers hold `ntok` rows.
            let sel = unsafe { RowSel::rows(ntok, 0, 0, rows).with_experts(&ids, 0, 1, per) };
            // SAFETY: `sel` satisfies its contract for both live weight buffers and the pair buffers are sized.
            unsafe {
                hip.matvec_q8k_pair_rows(
                    ty,
                    (&b1, &b2),
                    (&d, &q),
                    (&y1, &y2),
                    cols,
                    rows,
                    (&sel, &sel),
                )
                .unwrap();
            }
            let (g1, g2) = (
                hip.download_f32(&y1, ntok * rows).unwrap(),
                hip.download_f32(&y2, ntok * rows).unwrap(),
            );
            for (t, &e) in ids_host.iter().enumerate() {
                let e = e as usize;
                for (w, got) in [(&w1, &g1), (&w2, &g2)] {
                    let mut want = vec![0f32; rows];
                    Matrix::new(&w[e * per..(e + 1) * per], ty, rows, cols)
                        .unwrap()
                        .matvec(&x, &mut want);
                    let bad = (0..rows)
                        .filter(|&i| got[t * rows + i].to_bits() != want[i].to_bits())
                        .count();
                    assert_eq!(bad, 0, "{ty:?} {rows}x{cols} token {t}: {bad} rows differ");
                }
            }
        }
    }
}
