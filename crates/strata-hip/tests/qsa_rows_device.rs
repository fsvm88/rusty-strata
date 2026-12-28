//! The row forms of the QSA kernels (ADR 0051 step 3): block scores, cell lists and attention for a run of consecutive
//! queries in one launch each must equal the one-query launches bit for bit.
#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::hip_or_skip;
use strata_engine::qsa::selection;
use strata_hip::{f32_buffer, f32_buffer_of};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32 / (1u64 << 24) as f32) - 0.5
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

// covers S19-R111
#[test]
fn the_row_kernels_equal_the_one_query_launches() {
    let Some(hip) = hip_or_skip() else { return };
    let (n_head, dim, nkv, hd) = (4usize, 16usize, 2usize, 32usize);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for (case, (cells0, ratio, width, rows)) in [
        (40usize, 4usize, 17usize, 9usize),
        (65, 4, 20, 31),
        (130, 8, 31, 5),
        (300, 3, 50, 70),
        (97, 1, 40, 12),
    ]
    .into_iter()
    .enumerate()
    {
        let total = cells0 + rows;
        let n_blocks_max = total / ratio;
        let stride = n_blocks_max.max(1);
        let qn = f32_buffer_of(&hip, &rng.vec(rows * n_head * dim)).expect("qn");
        let pooled = f32_buffer_of(&hip, &rng.vec(n_blocks_max.max(1) * dim)).expect("pooled");
        let scores = f32_buffer(&hip, rows * stride).expect("scores");
        let cells = f32_buffer(&hip, rows * width).expect("cells");
        hip.indexer_scores_rows(
            &qn,
            &pooled,
            (cells0, ratio, rows),
            (n_head, dim),
            &scores,
            stride,
        )
        .expect("scores rows");
        hip.qsa_select_rows(&scores, &cells, (cells0, ratio, width, rows), stride)
            .expect("select rows");
        let got = i32s(&hip.download(&cells, rows * width * 4).expect("cells"));
        // the one-query launches
        let one_q = f32_buffer(&hip, n_head * dim).expect("q");
        let one_s = f32_buffer(&hip, stride).expect("s");
        let one_c = f32_buffer(&hip, width).expect("c");
        let all_q = hip.download_f32(&qn, rows * n_head * dim).expect("q");
        for r in 0..rows {
            let n_cells = cells0 + r;
            let nb = n_cells / ratio;
            hip.upload_f32(&one_q, &all_q[r * n_head * dim..(r + 1) * n_head * dim])
                .expect("q row");
            hip.indexer_scores(&one_q, &pooled, nb, n_head, dim, &one_s)
                .expect("scores one");
            let n = hip
                .qsa_select(&one_s, &one_c, n_cells, ratio, width)
                .expect("select one");
            assert_eq!(n, width);
            let want = i32s(&hip.download(&one_c, width * 4).expect("c"));
            assert_eq!(
                &got[r * width..(r + 1) * width],
                &want[..],
                "case {case} row {r}"
            );
        }
        // attention over the lists
        let kc = f32_buffer_of(&hip, &rng.vec(total * nkv * hd)).expect("kc");
        let vc = f32_buffer_of(&hip, &rng.vec(total * nkv * hd)).expect("vc");
        let q = f32_buffer_of(&hip, &rng.vec(rows * n_head * hd)).expect("q");
        let gate = f32_buffer_of(&hip, &rng.vec(rows * n_head * hd)).expect("gate");
        let sc = f32_buffer(&hip, rows * n_head * width).expect("sc");
        let out = f32_buffer(&hip, rows * n_head * hd).expect("out");
        // SAFETY: `cells` was just written by `qsa_select_rows` for these rows, each entry below its row's cell
        // count (`<= total`); both caches hold `total` cells.
        unsafe {
            hip.attention_cell_rows(
                (&q, &kc, &vc),
                Some(&gate),
                &cells,
                width,
                (n_head, nkv, hd),
                &sc,
                &out,
                rows,
            )
            .expect("attention rows");
        }
        let got = hip.download_f32(&out, rows * n_head * hd).expect("out");
        let (qh, gh) = (
            hip.download_f32(&q, rows * n_head * hd).expect("q"),
            hip.download_f32(&gate, rows * n_head * hd).expect("g"),
        );
        let (q1, g1) = (
            f32_buffer(&hip, n_head * hd).expect("q1"),
            f32_buffer(&hip, n_head * hd).expect("g1"),
        );
        let (s1, o1) = (
            f32_buffer(&hip, n_head * width).expect("s1"),
            f32_buffer(&hip, n_head * hd).expect("o1"),
        );
        let c1 = f32_buffer(&hip, width).expect("c1");
        let cell_vals = i32s(&hip.download(&cells, rows * width * 4).expect("cells"));
        for r in 0..rows {
            let w = n_head * hd;
            hip.upload_f32(&q1, &qh[r * w..(r + 1) * w]).expect("q1");
            hip.upload_f32(&g1, &gh[r * w..(r + 1) * w]).expect("g1");
            let cb: Vec<u8> = cell_vals[r * width..(r + 1) * width]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            hip.upload(&c1, &cb).expect("c1");
            // SAFETY: `c1` holds the downloaded copy of row `r`'s cell list from `qsa_select_rows`, all below `total`;
            // the caches hold `total` cells.
            unsafe {
                hip.attention(
                    &q1,
                    &kc,
                    &vc,
                    Some(&g1),
                    Some(&c1),
                    width,
                    n_head,
                    nkv,
                    hd,
                    &s1,
                    &o1,
                )
                .expect("attention one");
            }
            let want = hip.download_f32(&o1, w).expect("o1");
            assert_eq!(
                &got[r * w..(r + 1) * w],
                &want[..],
                "attention case {case} row {r}"
            );
        }
    }
}

/// `dot_f32_order` (llama.cpp's f32 dot order) on the host: 32 accumulators over the 32-wide body (fused multiply-adds), their
/// fixed pairwise reduction, then 8-wide steps of rounded products and a fused tail.
fn dot_order(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let np = n & !31;
    let mut acc = [[0f32; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, row) in acc.iter_mut().enumerate() {
            for (l, v) in row.iter_mut().enumerate() {
                let at = i + j * 8 + l;
                *v = a[at].mul_add(b[at], *v);
            }
        }
    }
    let r: Vec<f32> = (0..8)
        .map(|l| (acc[0][l] + acc[2][l]) + (acc[1][l] + acc[3][l]))
        .collect();
    let mut sum = ((r[0] + r[4]) + (r[1] + r[5])) + ((r[2] + r[6]) + (r[3] + r[7]));
    let mut i = np;
    while i + 8 <= n {
        for j in 0..8 {
            sum += a[i + j] * b[i + j];
        }
        i += 8;
    }
    while i < n {
        sum = a[i].mul_add(b[i], sum);
        i += 1;
    }
    sum
}

/// A block's score: the heads' clamped dots summed in head order.
fn score(q: &[f32], key: &[f32], n_head: usize, dim: usize) -> f32 {
    (0..n_head).fold(0f32, |sum, h| {
        let s = dot_order(&q[h * dim..(h + 1) * dim], key).max(0.0);
        if h == 0 { s } else { sum + s }
    })
}

// covers S19-R167
/// Both score kernels (one query, and the rows form) against the host order, bit for bit, at widths that span several
/// workgroups of block scores with a partial last one, dims with and without the 8-wide and scalar tails.
#[test]
fn the_block_scores_are_the_host_dot_order_bit_for_bit() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng(0x0167_5eed_0167_5eed);
    for (n_head, dim, n_blocks, cells0, ratio, rows) in [
        (4usize, 128usize, 300usize, 1190usize, 4usize, 7usize),
        (8, 64, 64, 255, 4, 3),
        (3, 45, 129, 515, 4, 9),
        (1, 32, 1, 4, 4, 2),
    ] {
        let pooled_h = rng.vec(n_blocks.max((cells0 + rows) / ratio) * dim);
        let pooled = f32_buffer_of(&hip, &pooled_h).expect("pooled");
        // one query
        let q1 = rng.vec(n_head * dim);
        let qb = f32_buffer_of(&hip, &q1).expect("q");
        let s = f32_buffer(&hip, n_blocks).expect("s");
        hip.indexer_scores(&qb, &pooled, n_blocks, n_head, dim, &s)
            .expect("scores");
        let got = hip.download_f32(&s, n_blocks).expect("s");
        for (b, g) in got.iter().enumerate() {
            let want = score(&q1, &pooled_h[b * dim..(b + 1) * dim], n_head, dim);
            assert_eq!(
                g.to_bits(),
                want.to_bits(),
                "one query {n_head}x{dim} block {b}"
            );
        }
        // rows: row r sees (cells0 + r) / ratio blocks
        let stride = (cells0 + rows) / ratio;
        let qr = rng.vec(rows * n_head * dim);
        let qrb = f32_buffer_of(&hip, &qr).expect("qr");
        let sr = f32_buffer(&hip, rows * stride).expect("sr");
        hip.indexer_scores_rows(
            &qrb,
            &pooled,
            (cells0, ratio, rows),
            (n_head, dim),
            &sr,
            stride,
        )
        .expect("scores rows");
        let got = hip.download_f32(&sr, rows * stride).expect("sr");
        for r in 0..rows {
            let q = &qr[r * n_head * dim..(r + 1) * n_head * dim];
            for b in 0..(cells0 + r) / ratio {
                let want = score(q, &pooled_h[b * dim..(b + 1) * dim], n_head, dim);
                assert_eq!(
                    got[r * stride + b].to_bits(),
                    want.to_bits(),
                    "rows {n_head}x{dim} row {r} block {b}"
                );
            }
        }
    }
}

// covers S19-R168
#[test]
fn the_row_selection_is_the_cpu_selection_over_long_tied_rows() {
    let Some(hip) = hip_or_skip() else { return };
    // rows whose block counts cross the selection kernel's 1,024-item chunks, with per-row score modes: continuous,
    // three levels, all equal, +-0 among zeros and +inf, so the boundary block is often a tie
    let mut rng = Rng(0x0dd_ba11_5eed_cafe);
    for (cells0, ratio, width, rows) in [
        (4_095usize, 4usize, 2_051usize, 9usize),
        (9_000, 4, 2_051, 5),
        (3_000, 1, 1_024, 4),
        (70_001, 4, 2_051, 3),
        (2_052, 4, 2_051, 6),
    ] {
        let stride = (cells0 + rows - 1) / ratio;
        let mut host = vec![0f32; rows * stride];
        for r in 0..rows {
            let nb = (cells0 + r) / ratio;
            for b in 0..nb {
                let u = rng.next() + 0.5;
                host[r * stride + b] = match (r + b / 997) % 5 {
                    0 => u,
                    1 => (u * 3.0).floor(),
                    2 => 0.75,
                    3 => {
                        if u < 0.25 {
                            f32::INFINITY
                        } else if u < 0.5 {
                            -0.0
                        } else if u < 0.75 {
                            0.0
                        } else {
                            1.0
                        }
                    }
                    _ => (u * 1024.0).floor() / 1024.0,
                };
            }
        }
        let scores = f32_buffer_of(&hip, &host).expect("scores");
        let cells = f32_buffer(&hip, rows * width).expect("cells");
        hip.qsa_select_rows(&scores, &cells, (cells0, ratio, width, rows), stride)
            .expect("select rows");
        let got = i32s(&hip.download(&cells, rows * width * 4).expect("cells"));
        for r in 0..rows {
            let n_cells = cells0 + r;
            let nb = n_cells / ratio;
            let want: Vec<i32> =
                selection(&host[r * stride..r * stride + nb], n_cells, ratio, width)
                    .into_iter()
                    .map(|c| c as i32)
                    .collect();
            assert_eq!(
                &got[r * width..(r + 1) * width],
                &want[..],
                "cells0 {cells0} ratio {ratio} width {width} row {r}"
            );
        }
    }
}
