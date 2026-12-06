//! The row forms of the QSA kernels (ADR 0051 step 3): block scores, cell lists and attention for a run of consecutive
//! queries in one launch each must equal the one-query launches bit for bit.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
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
        let rank = f32_buffer(&hip, rows * stride).expect("rank");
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
        hip.qsa_select_rows(&scores, &rank, &cells, (cells0, ratio, width, rows), stride)
            .expect("select rows");
        let got = i32s(&hip.download(&cells, rows * width * 4).expect("cells"));
        // the one-query launches
        let one_q = f32_buffer(&hip, n_head * dim).expect("q");
        let one_s = f32_buffer(&hip, stride).expect("s");
        let one_r = f32_buffer(&hip, stride).expect("r");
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
                .qsa_select(&one_s, &one_r, &one_c, n_cells, ratio, width)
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
            let want = hip.download_f32(&o1, w).expect("o1");
            assert_eq!(
                &got[r * w..(r + 1) * w],
                &want[..],
                "attention case {case} row {r}"
            );
        }
    }
}
