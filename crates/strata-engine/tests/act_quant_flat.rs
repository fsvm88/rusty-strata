//! S11-R001: the `Q8_0` quantiser that writes flat scales and the bytes of the quants, as a device's input buffer takes them, has
//! the bits of `quantize_q8_0`, the port of ggml's, for every kind of `f32` there is.
#![allow(missing_docs)]
use rayon::prelude::*;
use strata_engine::quant;
use strata_gguf::f16_to_f32;
use strata_gguf::vecdot::{quantize_q8_0, quantize_q8_0_scalar};

/// `x`, whole blocks, through the kernel in use and its scalar twin, against the port. The scales come widened from their f16.
fn check(x: &[f32], what: &str) {
    let want = quant::quantize_q8_0(x);
    for (form, f) in [
        ("in use", quantize_q8_0 as fn(&[f32], &mut [f32], &mut [u8])),
        ("scalar", quantize_q8_0_scalar),
    ] {
        // neither is written by a kernel that skips a block
        let (mut d, mut qs) = (vec![-7.0f32; want.len()], vec![99u8; x.len()]);
        f(x, &mut d, &mut qs);
        for (b, w) in want.iter().enumerate() {
            let at = || format!("{what}, {form}, block {b}: {:?}", &x[b * 32..][..32]);
            let scale = f16_to_f32(w.d);
            // a NaN has no one pattern
            let same = d[b].to_bits() == scale.to_bits() || (d[b].is_nan() && scale.is_nan());
            assert!(same, "{} scale {} for {scale}", at(), d[b]);
            let quants = w.qs.map(|q| q.to_le_bytes()[0]);
            assert_eq!(qs[b * 32..][..32], quants, "{}", at());
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// `values` in blocks whose first value is `top`, which then sets the scale.
fn under(top: f32, values: &[f32]) -> Vec<f32> {
    let mut x = Vec::new();
    for part in values.chunks(31) {
        x.push(top);
        x.extend(part);
        x.resize(x.len().next_multiple_of(32), 0.0);
    }
    x
}

/// `v` and the four floats on each side of it, with both signs.
fn around(v: f32) -> impl Iterator<Item = f32> {
    let near = (-4i32..=4).map(move |i| f32::from_bits(v.to_bits().saturating_add_signed(i)));
    near.flat_map(|v| [v, -v])
}

// covers S11-R001: halves round away from zero, and the float just below a half does not
#[test]
fn halves_round_as_the_c_library_rounds_them() {
    // a largest value of 127 makes the scale one, so a value is its own quotient
    let halves: Vec<f32> = (0..127).flat_map(|k| around(k as f32 + 0.5)).collect();
    let whole: Vec<f32> = (0..=126).flat_map(|k| around(k as f32)).collect();
    for sign in [1.0, -1.0] {
        check(&under(127.0 * sign, &halves), "halves");
        check(&under(127.0 * sign, &whole), "whole numbers");
    }
    // the same places under scales that are no power of two
    let mut r = Rng(0x51ab_3c77_0192_aa01);
    for _ in 0..200 {
        let top =
            (1.0 + (r.next() >> 41) as f32 / 8_388_608.0) * 2f32.powi((r.next() % 40) as i32 - 20);
        let v: Vec<f32> = (0..127)
            .flat_map(|k| around((k as f32 + 0.5) * (top / 127.0)))
            .filter(|v| v.abs() <= top)
            .collect();
        check(&under(top, &v), "scaled halves");
    }
}

// covers S11-R001: the stored scale is an f16, rounded half to even
#[test]
fn every_f16_scale_and_the_places_where_it_rounds() {
    let mut tops = Vec::new();
    for h in 0..0x7C00u16 {
        let (a, b) = (f16_to_f32(h), f16_to_f32(h + 1));
        let middle = if b.is_finite() {
            (a + b) / 2.0
        } else {
            65520.0
        };
        for d in [a, middle] {
            let top = d * 127.0;
            tops.extend(
                (-1i32..=1).map(|i| f32::from_bits(top.to_bits().saturating_add_signed(i))),
            );
        }
    }
    let x: Vec<f32> = tops
        .iter()
        .flat_map(|&t| (0..32).map(move |j| if j == 9 { -t } else { t * (j as f32 / 32.0) }))
        .collect();
    check(&x, "scales");
}

// covers S11-R001: below 127 * 2^-128 the reciprocal of the scale overflows, below 127 denormals the scale is zero
#[test]
fn the_smallest_and_the_largest_blocks() {
    let mut tops: Vec<f32> = (1..=2048).map(f32::from_bits).collect();
    tops.extend(
        (1..255u32)
            .flat_map(|e| [e << 23, (e << 23) | 0x40_0001])
            .map(f32::from_bits),
    );
    tops.extend(around(127.0 * 2f32.powi(-128)).filter(|v| *v > 0.0));
    tops.push(f32::MAX);
    let x: Vec<f32> = tops
        .iter()
        .flat_map(|&t| {
            (0..32).map(move |j| match j % 5 {
                0 => t,
                1 => -t,
                2 => 0.0,
                3 => -0.0,
                _ => t * (j as f32 / 40.0),
            })
        })
        .collect();
    check(&x, "ends of the range");
    check(&[0.0; 64], "zeros");
    check(&[-0.0; 64], "negative zeros");
}

// covers S11-R001: what a broken activation gives is the port's answer too: a NaN is no maximum and becomes 0
#[test]
fn a_nan_or_an_infinity_at_every_place() {
    let nans = [f32::NAN, -f32::NAN, f32::from_bits(0x7F80_0001)];
    for odd in nans.into_iter().chain([f32::INFINITY, f32::NEG_INFINITY]) {
        let mut x = Vec::new();
        for at in 0..32 {
            // beside ordinary values, beside zeros, and beside another of its kind
            for kind in 0..3 {
                let mut block: Vec<f32> = (0..32).map(|j| (j as f32 - 13.0) * 0.37).collect();
                if kind > 0 {
                    block.fill(0.0);
                }
                block[at] = odd;
                if kind == 2 {
                    block[(at + 11) % 32] = f32::NAN;
                }
                x.extend(block);
            }
        }
        check(&x, "odd values");
        check(&[odd; 32], "nothing but odd values");
    }
}

// covers S11-R001
#[test]
fn random_blocks_of_any_length_of_row() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    for blocks in [1usize, 2, 3, 24, 48, 96, 129] {
        let x: Vec<f32> = (0..blocks * 32)
            .map(|_| (r.next() >> 40) as f32 / 8_388_608.0 - 1.0)
            .collect();
        check(&x, "unit values");
    }
    // any bits, then any bits of one magnitude a block
    let x: Vec<f32> = (0..32 << 12)
        .map(|_| f32::from_bits(r.next() as u32))
        .collect();
    check(&x, "any bits");
    let x: Vec<f32> = (0..32usize << 14)
        .map(|i| {
            let exponent = (i / 32 % 254 + 1) as u32;
            f32::from_bits((r.next() as u32 & 0x807F_FFFF) | exponent << 23)
        })
        .collect();
    check(&x, "one magnitude");
    check(&[], "nothing");
}

/// Every float up to 127 under a scale of one, and every float as the largest of a block. Run by hand after a change.
// covers S11-R001
#[test]
#[ignore = "exhaustive: run with --release -- --ignored"]
fn every_float_as_a_value_and_as_the_largest() {
    let top = 127f32.to_bits();
    let part = 31 << 15;
    (0..=top / part).into_par_iter().for_each(|i| {
        let first = i * part;
        let v: Vec<f32> = (first..=top.min(first + part - 1))
            .map(f32::from_bits)
            .collect();
        check(&under(127.0, &v), "values");
        let v: Vec<f32> = v.iter().map(|v| -v).collect();
        check(&under(-127.0, &v), "negative values");
    });
    let parts = (f32::INFINITY.to_bits() >> 15) + 1;
    (0..parts).into_par_iter().for_each(|i| {
        let first = i << 15;
        let x: Vec<f32> = (first..first + (1 << 15))
            .flat_map(|b| {
                (0..32).map(move |j| {
                    f32::from_bits(b) * if j == 3 { 1.0 } else { j as f32 / 32.0 - 0.5 }
                })
            })
            .collect();
        check(&x, "largest");
    });
}

// covers S11-R001: rows that are no whole number of blocks, and outputs of another length, are refused
#[test]
fn other_lengths_are_refused() {
    for (x, d, qs) in [
        (31, 1, 31),
        (33, 1, 33),
        (64, 1, 64),
        (64, 3, 64),
        (64, 2, 32),
        (32, 1, 64),
    ] {
        for f in [
            quantize_q8_0 as fn(&[f32], &mut [f32], &mut [u8]),
            quantize_q8_0_scalar,
        ] {
            let r =
                std::panic::catch_unwind(|| f(&vec![1.0; x], &mut vec![0.0; d], &mut vec![0; qs]));
            assert!(r.is_err(), "{x} values, {d} scales, {qs} quants");
        }
    }
}
