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
