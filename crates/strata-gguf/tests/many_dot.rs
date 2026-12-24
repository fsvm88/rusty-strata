//! S11-R010 for several activations on one row: `vec_dot_q8_0_many` gives each activation the bits `vec_dot_q8_0` gives it.
#![allow(missing_docs)]

use strata_gguf::GgmlType;
use strata_gguf::vecdot::{vec_dot_q8_0, vec_dot_q8_0_many};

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
        for k in [1usize, 2, 3, 5, 32] {
            let ds: Vec<Vec<f32>> = (0..k)
                .map(|_| {
                    (0..blocks)
                        .map(|_| (r.next() % 1000) as f32 / 4096.0)
                        .collect()
                })
                .collect();
            let qs: Vec<Vec<i8>> = (0..k)
                .map(|_| (0..blocks * 32).map(|_| r.next() as i8).collect())
                .collect();
            let acts: Vec<(&[f32], &[i8])> =
                ds.iter().zip(&qs).map(|(d, q)| (&d[..], &q[..])).collect();
            let mut out = vec![f32::NAN; k];
            assert!(vec_dot_q8_0_many(GgmlType::Mxfp4, &row, &acts, &mut out));
            for (i, (d, q)) in acts.iter().enumerate() {
                let want = vec_dot_q8_0(GgmlType::Mxfp4, &row, d, q).unwrap();
                assert_eq!(
                    out[i].to_bits(),
                    want.to_bits(),
                    "blocks {blocks} k {k} act {i}"
                );
            }
        }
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
