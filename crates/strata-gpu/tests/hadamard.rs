//! The Hadamard transform sites (spec S17-R009, S19-R073) on the device against the CPU engine's butterfly, bit for bit: the
//! input transform `H (D x)` with and without signs and the value-head reorder, and the row inverse `D (H z)`. `fwht_blocks`
//! of `strata-engine` is private, so its algorithm is mirrored here line for line.
#![allow(missing_docs)]

mod common;

use common::{Rng, gpu_or_skip};
use strata_gpu::{Graph, Ops};

/// `strata_engine::hadamard::fwht_blocks`.
fn fwht_blocks(x: &mut [f32], block: usize) {
    let scale = 1.0 / (block as f32).sqrt();
    for b in x.chunks_mut(block) {
        let mut len = 1;
        while len < block {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let (a, c) = (b[j], b[j + len]);
                    b[j] = a + c;
                    b[j + len] = a - c;
                }
            }
            len *= 2;
        }
        for v in b.iter_mut() {
            *v *= scale;
        }
    }
}

/// `Transform::apply`.
fn apply(
    x: &[f32],
    block: usize,
    signs: Option<&[f32]>,
    perm: Option<(usize, usize, usize)>,
    inverse: bool,
) -> Vec<f32> {
    let mut v = x.to_vec();
    if inverse {
        fwht_blocks(&mut v, block);
        if let Some(s) = signs {
            for (a, &d) in v.iter_mut().zip(s) {
                *a *= d;
            }
        }
        return v;
    }
    if let Some((hd, nk, rep)) = perm {
        let mut o = vec![0f32; x.len()];
        for r in 0..rep {
            for k in 0..nk {
                let src = hd * (k + nk * r);
                let dst = hd * (r + rep * k);
                o[dst..dst + hd].copy_from_slice(&x[src..src + hd]);
            }
        }
        v = o;
    }
    if let Some(s) = signs {
        for (a, &d) in v.iter_mut().zip(s) {
            *a *= d;
        }
    }
    fwht_blocks(&mut v, block);
    v
}

// covers S19-R073 (the device applies the Hadamard transforms of a folded file exactly as the CPU engine does)
#[test]
fn the_device_hadamard_transform_matches_the_cpu_butterfly_bit_for_bit() {
    let Some(gpu) =
        gpu_or_skip("the_device_hadamard_transform_matches_the_cpu_butterfly_bit_for_bit")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(77);
    // (width, block, signs, reorder (hd, nk, rep), inverse, rows)
    let cases: [(
        usize,
        usize,
        bool,
        Option<(usize, usize, usize)>,
        bool,
        usize,
    ); 8] = [
        (512, 128, true, None, false, 1),
        (512, 128, false, None, false, 3),
        (5120, 128, true, None, false, 2),
        (6144, 128, true, Some((128, 16, 3)), false, 2),
        (1024, 256, true, None, true, 4),
        (8192, 512, true, None, false, 1),
        (4096, 4096, true, None, false, 1),
        (256, 2, true, None, false, 5),
    ];
    for (width, block, with_signs, perm, inverse, rows) in cases {
        let signs: Vec<f32> = (0..width)
            .map(|_| if rng.unit() < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let sg = with_signs.then_some(signs.as_slice());
        let x: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 3.0).collect();
        let site = ops
            .hadamard_site(width, block, sg, perm, inverse)
            .expect("site");
        let x_b = ops.buf_f32(&x).expect("buffer");
        let y_b = ops.buf_zero((x.len() * 4) as u64).expect("buffer");
        let mut g = Graph::new();
        g.push(ops.hadamard(&site, &x_b, &y_b, rows as u32));
        g.execute(&gpu, None).expect("graph");
        let got = gpu.download_f32(&y_b, x.len()).expect("read");
        for r in 0..rows {
            let want = apply(&x[r * width..(r + 1) * width], block, sg, perm, inverse);
            let g_row = &got[r * width..(r + 1) * width];
            assert!(
                g_row
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "width {width} block {block} signs {with_signs} reorder {perm:?} inverse {inverse} row {r}: not bit-identical"
            );
        }
        eprintln!(
            "hadamard width {width} block {block} signs {with_signs} reorder {perm:?} inverse {inverse} rows {rows}: bit-identical"
        );
    }
}

#[test]
fn a_hadamard_site_refuses_shapes_it_cannot_run() {
    let Some(gpu) = gpu_or_skip("a_hadamard_site_refuses_shapes_it_cannot_run") else {
        return;
    };
    let ops = Ops::new(&gpu);
    assert!(
        ops.hadamard_site(512, 100, None, None, false).is_err(),
        "not a power of two"
    );
    assert!(
        ops.hadamard_site(500, 128, None, None, false).is_err(),
        "does not divide the width"
    );
    assert!(
        ops.hadamard_site(8192, 8192, None, None, false).is_err(),
        "over 4096"
    );
    assert!(
        ops.hadamard_site(512, 128, Some(&[1.0; 8]), None, false)
            .is_err(),
        "signs of another length"
    );
    assert!(
        ops.hadamard_site(512, 128, None, Some((128, 2, 3)), false)
            .is_err(),
        "reorder does not cover the width"
    );
    assert!(
        ops.hadamard_site(512, 128, None, Some((128, 2, 2)), true)
            .is_err(),
        "inverse with a reorder"
    );
}
