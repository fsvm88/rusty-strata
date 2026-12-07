//! S19-R127: inside a [`Hip::gemm_share_input`] scope the fp16 GEMMs on one activation matrix convert it to fp16 once and
//! give the bits of the unshared calls; a GEMM on another input in between (which takes the same scratch) makes the next
//! one on the shared input convert it again, and after the scope every GEMM converts its input again.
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

/// `rows` Q8_0 rows of `cols` values: each block a small f16 scale and random quants.
fn q8_0(rng: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        // f16 scales between 2^-8 and 2^-7
        w.extend_from_slice(&(0x1c00u16 + (rng.next() % 0x400) as u16).to_le_bytes());
        w.extend((0..32).map(|_| rng.next() as u8));
    }
    w
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S19-R127
#[test]
fn a_shared_gemm_input_is_converted_once_and_gives_the_unshared_bits() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    if !hip.gemm_available() {
        return;
    }
    let mut rng = Lcg(127);
    let (ntok, n_in, n_in2) = (64usize, 256usize, 128usize);
    let outs = [96usize, 32, 64];
    let w: Vec<_> = [(outs[0], n_in), (outs[1], n_in), (outs[2], n_in2)]
        .iter()
        .map(|&(r, c)| hip.buffer(&q8_0(&mut rng, r, c)).expect("weights"))
        .collect();
    let x = f32_buffer_of(
        &hip,
        &(0..ntok * n_in).map(|_| rng.unit()).collect::<Vec<_>>(),
    )
    .unwrap();
    let x2 = f32_buffer_of(
        &hip,
        &(0..ntok * n_in2).map(|_| rng.unit()).collect::<Vec<_>>(),
    )
    .unwrap();
    let y: Vec<_> = outs
        .iter()
        .map(|&o| f32_buffer(&hip, ntok * o).unwrap())
        .collect();
    let gemm = |i: usize, input: &crate::Buffer, cols: usize| {
        hip.gemm_f16(GgmlType::Q8_0, &w[i], 0, input, &y[i], cols, outs[i], ntok)
            .expect("gemm");
        bits(&hip.download_f32(&y[i], ntok * outs[i]).unwrap())
    };
    // unshared: each GEMM converts its input
    let c0 = hip.gemm_input_converts();
    let want = [gemm(0, &x, n_in), gemm(1, &x, n_in), gemm(2, &x2, n_in2)];
    assert_eq!(hip.gemm_input_converts() - c0, 3, "one conversion a GEMM");

    let c0 = hip.gemm_input_converts();
    {
        let _share = hip.gemm_share_input(&x, ntok * n_in);
        assert!(gemm(0, &x, n_in) == want[0], "the first shared GEMM");
        assert!(
            gemm(1, &x, n_in) == want[1],
            "the second reads the same copy"
        );
        assert_eq!(
            hip.gemm_input_converts() - c0,
            1,
            "two GEMMs, one conversion"
        );
        // another input takes the scratch: the next GEMM on `x` converts it again
        assert!(gemm(2, &x2, n_in2) == want[2], "a GEMM on another input");
        assert!(gemm(1, &x, n_in) == want[1], "after the other input");
        assert_eq!(
            hip.gemm_input_converts() - c0,
            3,
            "the clobbered copy is made again"
        );
    }
    let c0 = hip.gemm_input_converts();
    assert!(gemm(0, &x, n_in) == want[0], "after the scope");
    assert!(gemm(1, &x, n_in) == want[1], "after the scope");
    assert_eq!(
        hip.gemm_input_converts() - c0,
        2,
        "no sharing after the scope"
    );
}
