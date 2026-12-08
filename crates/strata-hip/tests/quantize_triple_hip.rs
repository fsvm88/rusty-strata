//! `Hip::quantize_triple` (Q8_0 + native Q8_1 + Q8_K in one launch) against the three separate launches: every output byte
//! equal, on random rows, rows with zero blocks, huge values (the Q8_1 finite clamp) and ties for the Q8_K scale.

#![allow(missing_docs)]

mod common;
use common::{Rng, hip_enabled_for};
use strata_hip::Hip;

fn row(rng: &mut Rng, n: usize, kind: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let r = (rng.below(2_000_001) as f32 - 1_000_000.0) / 100_000.0;
            match kind {
                1 if (i / 32) % 3 == 0 => 0.0,
                2 if i % 97 == 0 => r * 1.0e5,
                3 => (rng.below(5) as f32 - 2.0) * 0.5,
                _ => r,
            }
        })
        .collect()
}

// covers S19-R140 (k_quant3's DPP max and sum against the native quantiser's shuffles)
#[test]
fn the_triple_launch_equals_the_three_launches_bit_for_bit() {
    if !hip_enabled_for("the_triple_launch_equals_the_three_launches_bit_for_bit") {
        return;
    }
    let hip = Hip::open().expect("HIP opens");
    let mut rng = Rng::new(11);
    for &n in &[256usize, 2560, 5120] {
        for kind in 0..4 {
            let x = row(&mut rng, n, kind);
            let xb = strata_hip::f32_buffer_of(&hip, &x).unwrap();
            let mk = |bytes: usize| hip.alloc(bytes).unwrap();
            let (d0, q0, o1, kd0, kq0) = (
                mk(n / 32 * 2),
                mk(n),
                mk(n / 32 * 36),
                mk(n / 256 * 4),
                mk(n),
            );
            let (d1, q1, o2, kd1, kq1) = (
                mk(n / 32 * 2),
                mk(n),
                mk(n / 32 * 36),
                mk(n / 256 * 4),
                mk(n),
            );
            hip.quantize_q8_0(&xb, &d0, &q0, n).unwrap();
            hip.quantize_q8_1_native(&xb, &o1, n).unwrap();
            hip.quantize_q8_k(&xb, &kd0, &kq0, n).unwrap();
            hip.quantize_triple(&xb, n, Some((&d1, &q1)), Some(&o2), Some((&kd1, &kq1)))
                .unwrap();
            hip.sync().unwrap();
            for (a, b, what) in [
                (&d0, &d1, "q8_0 scales"),
                (&q0, &q1, "q8_0 quants"),
                (&o1, &o2, "q8_1 blocks"),
                (&kd0, &kd1, "q8_k scales"),
                (&kq0, &kq1, "q8_k quants"),
            ] {
                let len = a.bytes();
                assert_eq!(
                    hip.download(a, len).unwrap(),
                    hip.download(b, len).unwrap(),
                    "{what}, n {n}, kind {kind}"
                );
            }
        }
    }
}

#[test]
fn combine_with_the_shared_gate_equals_the_two_launches() {
    if !hip_enabled_for("combine_with_the_shared_gate_equals_the_two_launches") {
        return;
    }
    let hip = Hip::open().expect("HIP opens");
    let mut rng = Rng::new(31);
    for &(used, e, n) in &[(10usize, 256usize, 1usize), (10, 2560, 1), (8, 2560, 3)] {
        for kind in 0..3 {
            let tmp = row(&mut rng, used * e * n, kind);
            let wts = row(&mut rng, used * n, 0);
            let stmp = row(&mut rng, e * n, 0);
            let mut z = row(&mut rng, n, 0);
            z[0] = 0.0; // the zero-gate branch
            let mk = |v: &[f32]| strata_hip::f32_buffer_of(&hip, v).unwrap();
            let (tb, wb, sb, zb) = (mk(&tmp), mk(&wts), mk(&stmp), mk(&z));
            let (o1, o2) = (
                strata_hip::f32_buffer(&hip, e * n).unwrap(),
                strata_hip::f32_buffer(&hip, e * n).unwrap(),
            );
            hip.combine_pairs(&o1, &tb, &wb, used, e, n).unwrap();
            hip.axpy_silu_gate(&o1, &sb, &zb, e, n).unwrap();
            hip.combine_pairs_gate(&o2, &tb, &wb, used, e, n, &sb, &zb)
                .unwrap();
            hip.sync().unwrap();
            assert_eq!(
                hip.download(&o1, e * n * 4).unwrap(),
                hip.download(&o2, e * n * 4).unwrap(),
                "used {used} e {e} n {n} kind {kind}"
            );
        }
    }
}

// covers S19-R140 (k_silu_scale_q81's DPP max and sum against the native quantiser's shuffles)
#[test]
fn silu_scale_with_its_q8_1_row_equals_the_two_launches() {
    if !hip_enabled_for("silu_scale_with_its_q8_1_row_equals_the_two_launches") {
        return;
    }
    let hip = Hip::open().expect("HIP opens");
    let mut rng = Rng::new(41);
    for &n in &[32usize, 320, 512, 2560] {
        for kind in 0..3 {
            let x = row(&mut rng, n, kind);
            let (a, b) = (
                strata_hip::f32_buffer_of(&hip, &x).unwrap(),
                strata_hip::f32_buffer_of(&hip, &x).unwrap(),
            );
            let (q1, q2) = (
                hip.alloc(n / 32 * 36).unwrap(),
                hip.alloc(n / 32 * 36).unwrap(),
            );
            hip.silu_scale(&a, n, 0.25).unwrap();
            hip.quantize_q8_1_native(&a, &q1, n).unwrap();
            hip.silu_scale_q81(&b, n, 0.25, &q2).unwrap();
            hip.sync().unwrap();
            assert_eq!(
                hip.download(&a, n * 4).unwrap(),
                hip.download(&b, n * 4).unwrap(),
                "x, n {n} kind {kind}"
            );
            assert_eq!(
                hip.download(&q1, n / 32 * 36).unwrap(),
                hip.download(&q2, n / 32 * 36).unwrap(),
                "q81, n {n} kind {kind}"
            );
        }
    }
}

#[test]
fn silu_mul_with_the_q8_k_quantiser_equals_the_two_launches() {
    if !hip_enabled_for("silu_mul_with_the_q8_k_quantiser_equals_the_two_launches") {
        return;
    }
    let hip = Hip::open().expect("HIP opens");
    let mut rng = Rng::new(41);
    for &n in &[256usize, 4096, 8 * 512] {
        for kind in 0..4 {
            let g = row(&mut rng, n, kind);
            let u = row(&mut rng, n, (kind + 1) % 4);
            let mk = |v: &[f32]| strata_hip::f32_buffer_of(&hip, v).unwrap();
            let (g1, u1, g2) = (mk(&g), mk(&u), mk(&g));
            let (kd1, kq1) = (hip.alloc(n / 256 * 4).unwrap(), hip.alloc(n).unwrap());
            let (kd2, kq2) = (hip.alloc(n / 256 * 4).unwrap(), hip.alloc(n).unwrap());
            hip.silu_mul(&g1, &u1, n).unwrap();
            hip.quantize_q8_k(&g1, &kd1, &kq1, n).unwrap();
            hip.silu_mul_quant_q8_k(&g2, &u1, n, &kd2, &kq2).unwrap();
            hip.sync().unwrap();
            for (a, b, what) in [
                (&kd1, &kd2, "q8_k scales"),
                (&kq1, &kq2, "q8_k quants"),
                (&g1, &g2, "activations"),
            ] {
                let len = a.bytes().min(b.bytes());
                assert_eq!(
                    hip.download(a, len).unwrap(),
                    hip.download(b, len).unwrap(),
                    "{what}, n {n}, kind {kind}"
                );
            }
        }
    }
}
