//! Dense `Q8_0` products of every number of activations a chunk can have, on an offload, against the scalar CPU kernel
//! (S27-R007, S27-R008, S27-R016): a kernel that takes several activations at once has a rest for most of them.
use strata_engine::nemochonk::{RELU_CLAMP, relu_sq_clamped};
use strata_engine::offload::{BATCH_MAX, Job, MatvecOffload, Stored};
use strata_engine::quant::quantize_q8_0;
use strata_gguf::vecdot::vec_dot_q8_0_scalar;
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, GgufSet, f16_to_f32, f32_to_f16};

use super::Rng;

/// Groups of matrices with one row length, `(name, rows, cols)`. Blocks a row: 1, 3, 8, 27, 48, on both sides of and between the
/// multiples of eight that the kernels read together; rows on both sides of a workgroup's 64, and the real 24 and 72.
const GROUPS: [&[(&str, usize, usize)]; 5] = [
    &[("a0", 65, 32), ("a1", 1, 32)],
    &[("b0", 72, 96)],
    &[("c0", 63, 256), ("c1", 128, 256)],
    &[
        ("d0", 96, 864),
        ("d1", 200, 864),
        ("d2", 129, 864),
        ("d3", 72, 864),
        ("d4", 24, 864),
        ("d5", 64, 864),
    ],
    &[("e0", 256, 1536)],
];
/// `(up, down)` of the FFNs, by group and place.
const FFNS: [((usize, usize), (usize, usize)); 2] = [((3, 0), (1, 0)), ((4, 0), (2, 1))];

/// The matrices of [`file`], as an offload's loader takes them.
#[must_use]
pub fn tensors() -> Vec<(String, usize, usize)> {
    let all = GROUPS.iter().flat_map(|g| g.iter());
    all.map(|&(name, rows, cols)| (name.to_owned(), rows, cols))
        .collect()
}

/// A file with the matrices. Quants over the whole range of `i8`; the block scales have both signs and include zero and the
/// smallest f16.
#[must_use]
pub fn file() -> Vec<u8> {
    let mut r = Rng(0x51_7c_c1_b7);
    let mut specs = Vec::new();
    for (name, rows, cols) in tensors() {
        let mut data = Vec::with_capacity(rows * cols / 32 * 34);
        for b in 0..rows * cols / 32 {
            let d = match b % 29 {
                3 => 0,
                11 => 1,
                _ => f32_to_f16(0.01 * r.next()),
            };
            data.extend(d.to_le_bytes());
            data.extend((0..32).map(|_| (r.next() * 128.0).floor() as i8 as u8));
        }
        specs.push(TensorSpec {
            name,
            dims: vec![cols as u64, rows as u64],
            ty: GgmlType::Q8_0,
            data,
        });
    }
    write_gguf(&[], &specs, 32)
}

/// [`BATCH_MAX`] activations of `cols` values, no two alike. Among their blocks: zeros, values so small that the stored scale is
/// zero or the reciprocal of the scale overflows, and large ones.
fn activations(cols: usize) -> Vec<f32> {
    let mut r = Rng(0x2b_99_2d_df + cols as u64);
    (0..BATCH_MAX * cols / 32)
        .flat_map(|b| {
            let scale = match b % 23 {
                5 => 0.0,
                9 => 1e-9,
                14 => 1e-40,
                20 => 3e4,
                _ => 1.0,
            };
            let block: Vec<f32> = (0..32).map(|_| r.next() * scale).collect();
            block
        })
        .collect()
}

/// `w` times every activation in `x`, one row and one activation at a time.
fn product(w: Stored<'_>, x: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for x in x.chunks(w.cols) {
        let blocks = quantize_q8_0(x);
        let d: Vec<f32> = blocks.iter().map(|b| f16_to_f32(b.d)).collect();
        let q: Vec<i8> = blocks.iter().flat_map(|b| b.qs).collect();
        for row in w.data.chunks(w.data.len() / w.rows) {
            out.push(vec_dot_q8_0_scalar(w.ty, row, &d, &q).unwrap());
        }
    }
    out
}

fn assert_bits(got: &[f32], want: &[f32], rows: usize, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let bad: Vec<(usize, usize)> = (0..got.len())
        .filter(|&i| got[i].to_bits() != want[i].to_bits())
        .map(|i| (i / rows, i % rows))
        .collect();
    assert!(
        bad.is_empty(),
        "{what}: {} of {} values differ, first (activation, row) {:?}",
        bad.len(),
        got.len(),
        &bad[..bad.len().min(6)]
    );
}

/// `off`, which holds the matrices of [`file`], gives the scalar kernel's bits for 1 to [`BATCH_MAX`] activations, in groups
/// and, with `fused`, in whole FFNs.
///
/// # Panics
/// When a value differs, or the device declines or fails a call.
pub fn check(set: &GgufSet, off: &dyn MatvecOffload, fused: bool) {
    let stored = |&(name, rows, cols): &(&str, usize, usize)| Stored {
        data: set.tensor_data(name).unwrap(),
        ty: GgmlType::Q8_0,
        rows,
        cols,
    };
    for group in GROUPS {
        let cols = group[0].2;
        let x = activations(cols);
        let mats: Vec<Stored<'_>> = group.iter().map(stored).collect();
        let want: Vec<Vec<f32>> = mats.iter().map(|&m| product(m, &x)).collect();
        assert!(want.iter().flatten().all(|v| v.is_finite()));
        for n in 1..=BATCH_MAX {
            let mut got: Vec<Vec<f32>> = mats.iter().map(|m| vec![f32::NAN; n * m.rows]).collect();
            let mut jobs: Vec<Job<'_>> = mats
                .iter()
                .zip(&mut got)
                .map(|(m, out)| Job {
                    data: m.data,
                    ty: m.ty,
                    rows: m.rows,
                    cols,
                    out,
                })
                .collect();
            assert!(off.matvec_group(&mut jobs, &x[..n * cols]), "declined {n}");
            for ((got, want), &(name, rows, _)) in got.iter().zip(&want).zip(group) {
                let what = format!("{name}, {n} activations");
                assert_bits(got, &want[..n * rows], rows, &what);
            }
        }
    }
    for (up, down) in FFNS {
        let (up, down) = (&GROUPS[up.0][up.1], &GROUPS[down.0][down.1]);
        let (u, d) = (stored(up), stored(down));
        let x = activations(u.cols);
        let mut h = product(u, &x);
        relu_sq_clamped(&mut h);
        let want = product(d, &h);
        for n in 1..=BATCH_MAX {
            let mut got = vec![f32::NAN; n * d.rows];
            let x = &x[..n * u.cols];
            let done = off.ffn(u, d, x, 1.0 / RELU_CLAMP, RELU_CLAMP, &mut got);
            assert_eq!(done, fused, "{}, {n} activations", up.0);
            if done {
                let what = format!("FFN {} {}, {n} activations", up.0, down.0);
                assert_bits(&got, &want[..n * d.rows], d.rows, &what);
            }
        }
    }
    assert_eq!(off.stats().failed_calls, 0);
}
