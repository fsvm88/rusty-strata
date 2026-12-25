//! S11-R010 for several activations on one row: `vec_dot_q8_0_many` gives each activation the bits of the scalar kernel.
#![allow(missing_docs)]

use strata_gguf::GgmlType;
use strata_gguf::vecdot::{vec_dot_q8_0, vec_dot_q8_0_many, vec_dot_q8_0_scalar};

type Act = (Vec<f32>, Vec<i8>);

/// `row` with the first 1 to all of `acts`: every count gives each activation the scalar kernel's bits.
fn check(row: &[u8], acts: &[Act], what: &str) {
    let views: Vec<(&[f32], &[i8])> = acts.iter().map(|(d, q)| (&d[..], &q[..])).collect();
    let want: Vec<u32> = views
        .iter()
        .map(|(d, q)| {
            let v = vec_dot_q8_0_scalar(GgmlType::Mxfp4, row, d, q).unwrap();
            let one = vec_dot_q8_0(GgmlType::Mxfp4, row, d, q).unwrap();
            assert_eq!(one.to_bits(), v.to_bits(), "{what}, alone");
            v.to_bits()
        })
        .collect();
    for k in 1..=views.len() {
        let mut out = vec![f32::NAN; k];
        assert!(vec_dot_q8_0_many(
            GgmlType::Mxfp4,
            row,
            &views[..k],
            &mut out
        ));
        let got: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want[..k], "{what}, {k} activations");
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

// covers S11-R010, S27-R016
#[test]
fn many_activations_give_the_bits_of_one_at_a_time() {
    let mut r = Rng(0x1234_5678_9abc_def1);
    for blocks in [1usize, 2, 7, 96] {
        let mut row = vec![0u8; blocks * 17];
        for b in row.chunks_mut(17) {
            // a scale byte of moderate magnitude, any nibbles
            b[0] = 120 + (r.next() % 16) as u8;
            b[1..].iter_mut().for_each(|x| *x = r.next() as u8);
        }
        let acts: Vec<Act> = (0..33)
            .map(|_| {
                let d = (0..blocks).map(|_| (r.next() % 1000) as f32 / 4096.0);
                let d = d.collect();
                (d, (0..blocks * 32).map(|_| r.next() as i8).collect())
            })
            .collect();
        check(&row, &acts, &format!("{blocks} blocks"));
    }
    // a type without a kernel for this writes nothing and says so
    let mut out = [1.0f32];
    assert!(!vec_dot_q8_0_many(
        GgmlType::F32,
        &[],
        &[(&[][..], &[][..])],
        &mut out
    ));
    assert_eq!(out, [1.0]);
}

// covers S01-R028, S11-R010: every scale byte (0 and 1 are denormals, 255 adds nothing) and activation scales down to zero, as
// an activation too small for the f16 has
#[test]
fn many_activations_keep_their_bits_at_the_ends_of_the_scales() {
    let mut r = Rng(0x0dd0_beef_1234_4321);
    for first in 0..=255u8 {
        // the neighbours' magnitudes, so that no block hides the others
        let bytes = [first, first.saturating_sub(1), first.saturating_add(1)];
        let mut row = vec![0u8; bytes.len() * 17];
        for (b, scale) in row.chunks_mut(17).zip(bytes) {
            b[0] = scale;
            b[1..].iter_mut().for_each(|x| *x = r.next() as u8);
        }
        let scales = [0.0f32, 2f32.powi(-24), 2f32.powi(-14), 1.0 / 127.0, 1.0];
        let acts: Vec<Act> = (0..13)
            .map(|a| {
                let d = (0..bytes.len()).map(|b| scales[(a + b) % scales.len()]);
                let d = d.collect();
                let q = (0..bytes.len() * 32).map(|_| r.next() as i8).collect();
                (d, q)
            })
            .collect();
        check(&row, &acts, &format!("scale byte {first}"));
    }
}

// covers S01-R028: the largest integer sums there are, of both signs, and -128, which has no negative in `i8` (the quantiser
// writes it only beside a scale of zero)
#[test]
fn many_activations_keep_their_bits_at_the_largest_sums() {
    // the nibble pairs of 12 and -12 in every combination
    for nibbles in [0x77u8, 0xFF, 0x7F, 0xF7] {
        let mut row = vec![nibbles; 5 * 17];
        row.iter_mut().step_by(17).for_each(|b| *b = 127);
        let quants = [127i8, -127, -128, 0, 1];
        let acts: Vec<Act> = (0..17)
            .map(|a| {
                let q = (0..5 * 32).map(|i| quants[(a + usize::from(a > 4) * i) % quants.len()]);
                (vec![1.0 / (a + 1) as f32; 5], q.collect())
            })
            .collect();
        check(&row, &acts, &format!("nibbles {nibbles:#x}"));
    }
}

// covers S01-R028: a sum of negative zeros is a positive zero, as the scalar kernel's, which starts from zero
#[test]
fn an_activation_of_zero_gives_a_positive_zero() {
    let mut row = vec![0x11u8; 3 * 17];
    row.iter_mut().step_by(17).for_each(|b| *b = 127);
    let acts: Vec<Act> = (0..9).map(|_| (vec![0.0; 3], vec![-5; 96])).collect();
    check(&row, &acts, "zero scales");
    let (d, q) = &acts[0];
    let v = vec_dot_q8_0(GgmlType::Mxfp4, &row, d, q).unwrap();
    assert_eq!(v.to_bits(), 0);
}
