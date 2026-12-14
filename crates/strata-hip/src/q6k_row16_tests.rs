//! S19-R174: `k_matvec_q6k_row16` (two-block Q6_K rows, 16 lanes a block with wide loads) against `k_matvec_q6k_wave<2>`,
//! bit for bit: random quants, every scale sign with zero and the extremes, `d` of +0, -0 and both signs, activations with
//! zeros and negative zeros, at row counts around the four-rows-a-block grid. Plus a timing probe at the Qwen4 shape.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, f32_buffer_of};
use strata_gguf::GgmlType;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

/// f16 `d` values: positive, negative, one, zero and negative zero.
const DS: [u16; 6] = [0x2c00, 0xac00, 0x3c00, 0xbc00, 0x0000, 0x8000];

/// `rows` rows of two Q6_K blocks (210 bytes each): random low/high bits, scales from the full int8 range with 0, -128
/// and 127 forced in, and one block in eight with every 6-bit code at 0 (value -32) or 63 (value 31).
fn weights(rows: usize, r: &mut Lcg) -> Vec<u8> {
    let mut w = vec![0u8; rows * 2 * 210];
    for b in w.chunks_mut(210) {
        for v in b[..208].iter_mut() {
            *v = r.next() as u8;
        }
        match r.next() % 8 {
            0 => b[..192].fill(0x00),
            1 => b[..192].fill(0xff),
            _ => {}
        }
        b[192] = 0;
        b[193] = 0x80;
        b[194] = 0x7f;
        let d = DS[(r.next() % DS.len() as u64) as usize];
        b[208..210].copy_from_slice(&d.to_le_bytes());
    }
    w
}

fn run(
    hip: &Hip,
    row16: bool,
    w: &crate::Buffer,
    d: &crate::Buffer,
    qs: &crate::Buffer,
    rows: usize,
) -> Vec<f32> {
    let y = hip.alloc(rows * 4).unwrap();
    let prev = hip.set_q6k_row16(row16);
    hip.matvec_q8k(GgmlType::Q6K, w, d, qs, &y, 512, rows)
        .unwrap();
    hip.sync().unwrap();
    hip.set_q6k_row16(prev);
    hip.download_f32(&y, rows).unwrap()
}

// covers S19-R174
#[test]
fn the_row16_kernel_equals_the_wave_kernel_bit_for_bit() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(0x5eed_0174);
    let mut checked = 0;
    for round in 0..6 {
        let x: Vec<f32> = (0..512)
            .map(|i| match (i + round) % 13 {
                0 => 0.0,
                1 => -0.0,
                _ => ((r.next() % 4001) as f32 - 2000.0) / (50.0 + round as f32 * 300.0),
            })
            .collect();
        let xb = f32_buffer_of(&hip, &x).unwrap();
        let (d, qs) = (hip.alloc(2 * 4).unwrap(), hip.alloc(512).unwrap());
        hip.quantize_q8_k(&xb, &d, &qs, 512).unwrap();
        for rows in [1usize, 2, 3, 4, 5, 7, 8, 17, 64, 2048, 4099] {
            let wb = hip.buffer(&weights(rows, &mut r)).unwrap();
            let (a, b) = (
                run(&hip, false, &wb, &d, &qs, rows),
                run(&hip, true, &wb, &d, &qs, rows),
            );
            let bad = a
                .iter()
                .zip(&b)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            assert_eq!(bad, 0, "round {round}, {rows} rows: {bad} differ");
            checked += rows;
        }
    }
    assert!(checked > 30_000, "the sweep ran ({checked} rows)");
}

/// Kernel time at the Qwen4-35B-A3B down projection (2,048 rows of K = 512, eight experts' worth of rows): run under
/// `rocprofv3 --kernel-trace` and compare `k_matvec_q6k_wave<2>` with `k_matvec_q6k_row16`.
#[test]
#[ignore = "timing probe: run by hand under rocprofv3"]
fn probe_q6k_down_time() {
    let hip = Hip::open().expect("open");
    let mut r = Lcg(7);
    let rows = 8 * 2048;
    let x: Vec<f32> = (0..512)
        .map(|_| (r.next() % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let xb = f32_buffer_of(&hip, &x).unwrap();
    let (d, qs) = (hip.alloc(8).unwrap(), hip.alloc(512).unwrap());
    hip.quantize_q8_k(&xb, &d, &qs, 512).unwrap();
    let wb = hip.buffer(&weights(rows, &mut r)).unwrap();
    let y = hip.alloc(rows * 4).unwrap();
    for on in [false, true, false, true] {
        let prev = hip.set_q6k_row16(on);
        for _ in 0..2_000 {
            hip.matvec_q8k(GgmlType::Q6K, &wb, &d, &qs, &y, 512, rows)
                .unwrap();
        }
        hip.sync().unwrap();
        hip.set_q6k_row16(prev);
    }
}
