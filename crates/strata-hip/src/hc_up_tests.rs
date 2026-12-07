//! `Hip::hc_up_sum_inject` (the hyper-connection up matvec, stream sum and inject projection in one launch) against the
//! launches it replaces (`mmvq_pre` on the up matrix, then `hc_sum_inject`): both outputs compared bit for bit.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, f32_buffer, f32_buffer_of};
use strata_gguf::GgmlType;

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn half_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let man = (x >> 13) & 0x3ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7bff
    } else {
        sign | ((exp as u16) << 10) | man as u16
    }
}

#[test]
fn the_fused_up_sum_inject_equals_the_separate_launches() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut rng = Lcg(9);
    for &(e, rank) in &[(256usize, 256usize), (512, 320), (2048, 256)] {
        let h = 4usize;
        let rows = e * h;
        let mut w = Vec::new();
        for _ in 0..rows * rank / 32 {
            w.extend_from_slice(&half_bits(0.001 + 0.01 * rng.unit().abs()).to_le_bytes());
            for _ in 0..32 {
                w.push((rng.next() & 0xff) as u8);
            }
        }
        let wb = hip.buffer(&w).unwrap();
        let mut inj = Vec::new();
        for _ in 0..4 * rows {
            let v = rng.unit() * 0.1;
            inj.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let ib = hip.buffer(&inj).unwrap();
        for round in 0..3 {
            let x: Vec<f32> = (0..rank).map(|_| rng.unit() * 2.0).collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let q = hip.alloc(Hip::q8_1_bytes(rank, 1)).unwrap();
            hip.quantize_q8_1_native(&xb, &q, rank).unwrap();
            let xn: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
            let xnb = f32_buffer_of(&hip, &xn).unwrap();
            let gate = f32_buffer(&hip, rows).unwrap();
            let (o_ref, y_ref) = (f32_buffer(&hip, e).unwrap(), f32_buffer(&hip, 4).unwrap());
            let (o_f, y_f) = (f32_buffer(&hip, e).unwrap(), f32_buffer(&hip, 4).unwrap());
            hip.mmvq_pre(GgmlType::Q8_0, &wb, 0, &q, &gate, rank, rows)
                .unwrap();
            hip.hc_sum_inject(&xnb, &gate, e, h, &o_ref, &ib, &y_ref, 4)
                .unwrap();
            hip.hc_up_sum_inject(&wb, &q, &xnb, &o_f, (e, h, rank), &ib, &y_f, 4)
                .unwrap();
            hip.sync().unwrap();
            let to_f = |b: &[u8]| -> Vec<f32> {
                b.chunks(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let (a, b) = (
                to_f(&hip.download(&o_ref, e * 4).unwrap()),
                to_f(&hip.download(&o_f, e * 4).unwrap()),
            );
            let nbad = a
                .iter()
                .zip(&b)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            let maxrel = a
                .iter()
                .zip(&b)
                .map(|(p, q)| ((p - q) / p.abs().max(1e-6)).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "e {e} rank {rank} round {round}: stream sum {nbad} of {e} differ, max rel {maxrel:e}"
            );
            assert_eq!(a, b, "e {e} rank {rank} round {round}: the stream sum");
            assert_eq!(
                hip.download(&y_ref, 16).unwrap(),
                hip.download(&y_f, 16).unwrap(),
                "e {e} rank {rank} round {round}: the inject projection"
            );
        }
    }
}
