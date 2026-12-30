//! Row-batched Qwen4 kernels (`qsa_select_rows`, `qsa_score_rows`, `attention_cells_rows`, split-KV partial + merge)
//! against the per-token kernels and each other.
#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::needless_range_loop,
    clippy::chunks_exact_to_as_chunks
)]
mod common;
use common::{Rng, buf, device, floats, pc};
use strata_vulkan::{Bind, rust_shader};

#[test]
fn select_rows_matches_single() {
    let Some(vk) = device() else { return };
    let p1 = vk
        .pipeline_named(
            "qsa_select::qsa_select",
            rust_shader("qsa_select::qsa_select").unwrap(),
            2,
            24,
            Some(32),
        )
        .unwrap();
    let pr = vk
        .pipeline_named(
            "qsa_select::qsa_select_rows",
            rust_shader("qsa_select::qsa_select_rows").unwrap(),
            2,
            32,
            Some(32),
        )
        .unwrap();
    let mut rng = Rng(0xabc);
    for (rows, cells0, ratio, width, stride) in [
        (3usize, 8u32, 4usize, 7usize, 64usize),
        (120, 100, 4, 7, 256),
    ] {
        let mut scores = vec![0f32; rows * stride];
        for r in 0..rows {
            let n_blocks = (cells0 as usize + r) / ratio;
            for b in 0..n_blocks.min(stride) {
                scores[r * stride + b] = (rng.next() % 1000) as f32 / 100.0;
            }
        }
        let bs = buf(&vk, &scores);
        let bc = vk.buffer((rows * width * 4) as u64).unwrap();
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &pr,
            &[Bind::all(&bs), Bind::all(&bc)],
            &pc(&[
                cells0,
                ratio as u32,
                width as u32,
                stride as u32,
                width as u32,
                0,
                0,
                0,
            ]),
            [rows as u32, 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        let got_raw = vk.download(&bc, (rows * width * 4) as u64).unwrap();
        let got: Vec<u32> = got_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for r in 0..rows {
            let cells_count = cells0 as usize + r;
            let tail_start = cells_count / ratio * ratio;
            let n_blocks = tail_start / ratio;
            let rem = cells_count - tail_start;
            let budget = width - rem;
            let whole = budget / ratio;
            let rest = budget % ratio;
            let row_scores = &scores[r * stride..r * stride + n_blocks];
            let bsr = buf(&vk, row_scores);
            let bcr = vk.buffer((width * 4) as u64).unwrap();
            let mut rec = vk.record().unwrap();
            vk.dispatch(
                &mut rec,
                &p1,
                &[Bind::all(&bsr), Bind::all(&bcr)],
                &pc(&[
                    n_blocks as u32,
                    ratio as u32,
                    whole as u32,
                    rest as u32,
                    rem as u32,
                    budget as u32,
                ]),
                [1, 1, 1],
            )
            .unwrap();
            vk.barrier(&mut rec);
            vk.finish(&rec).unwrap();
            vk.submit(&rec).unwrap();
            let want_raw = vk.download(&bcr, (width * 4) as u64).unwrap();
            let want: Vec<u32> = want_raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let got_row = &got[r * width..(r + 1) * width];
            if got_row != want.as_slice() {
                eprintln!(
                    "row {r} cells {cells_count} nb {n_blocks} rem {rem} whole {whole} rest {rest}: got {got_row:?} want {want:?}"
                );
                panic!("mismatch");
            }
            vk.free_buffer(bsr);
            vk.free_buffer(bcr);
            vk.free_recorder(rec);
        }
        vk.free_buffer(bs);
        vk.free_buffer(bc);
        vk.free_recorder(rec);
    }
    vk.free_pipeline(p1);
    vk.free_pipeline(pr);
}

#[test]
fn score_rows_matches_single() {
    let Some(vk) = device() else { return };
    let p1 = vk
        .pipeline_named(
            "qsa::qsa_score",
            rust_shader("qsa::qsa_score").unwrap(),
            3,
            16,
            None,
        )
        .unwrap();
    let pr = vk
        .pipeline_named(
            "qsa::qsa_score_rows",
            rust_shader("qsa::qsa_score_rows").unwrap(),
            3,
            32,
            None,
        )
        .unwrap();
    let mut rng = Rng(0xdef);
    for (rows, cells0, ratio, nh, dim, stride) in [
        (3usize, 8u32, 4usize, 2usize, 32usize, 64usize),
        (20, 100, 4, 4, 64, 128),
    ] {
        let qn = rng.vec(rows * nh * dim, 1.5);
        let maxb = ((cells0 as usize + rows - 1) / ratio) + 1;
        let pooled = rng.vec(maxb * dim, 1.5);
        let bq = buf(&vk, &qn);
        let bp = buf(&vk, &pooled);
        let bs = vk.buffer((rows * stride * 4) as u64).unwrap();
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &pr,
            &[Bind::all(&bq), Bind::all(&bp), Bind::all(&bs)],
            &pc(&[
                nh as u32,
                dim as u32,
                ratio as u32,
                cells0,
                stride as u32,
                0,
                0,
                0,
            ]),
            [(maxb as u32).div_ceil(64), rows as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        let gotall = floats(&vk.download(&bs, (rows * stride * 4) as u64).unwrap());
        for r in 0..rows {
            let nb = (cells0 as usize + r) / ratio;
            let qrow = buf(&vk, &qn[r * nh * dim..(r + 1) * nh * dim]);
            let bs1 = vk.buffer((nb.max(1) * 4) as u64).unwrap();
            let mut rec = vk.record().unwrap();
            vk.dispatch(
                &mut rec,
                &p1,
                &[Bind::all(&qrow), Bind::all(&bp), Bind::all(&bs1)],
                &pc(&[nb as u32, nh as u32, dim as u32, 0]),
                [(nb as u32).div_ceil(64), 1, 1],
            )
            .unwrap();
            vk.barrier(&mut rec);
            vk.finish(&rec).unwrap();
            vk.submit(&rec).unwrap();
            let want = floats(&vk.download(&bs1, (nb * 4) as u64).unwrap());
            for b in 0..nb {
                let g = gotall[r * stride + b];
                let w = want[b];
                if g.to_bits() != w.to_bits() && !(g == 0.0 && w == 0.0) {
                    eprintln!(
                        "row {r} block {b}: got {g} {:#x} want {w} {:#x}",
                        g.to_bits(),
                        w.to_bits()
                    );
                    panic!("score mismatch");
                }
            }
            vk.free_buffer(qrow);
            vk.free_buffer(bs1);
            vk.free_recorder(rec);
        }
        vk.free_recorder(rec);
        vk.free_buffer(bq);
        vk.free_buffer(bp);
        vk.free_buffer(bs);
    }
    vk.free_pipeline(p1);
    vk.free_pipeline(pr);
}

#[test]
fn cells_rows_matches_single() {
    let Some(vk) = device() else { return };
    let p1 = vk
        .pipeline_named(
            "attention_cells::attention_cells",
            rust_shader("attention_cells::attention_cells").unwrap(),
            6,
            24,
            None,
        )
        .unwrap();
    let pr = vk
        .pipeline_named(
            "attention_cells::attention_cells_rows",
            rust_shader("attention_cells::attention_cells_rows").unwrap(),
            6,
            32,
            None,
        )
        .unwrap();
    let mut rng = Rng(0x1357);
    let (rows, nh, nkv, hd, max_ctx, width, wmax) =
        (5usize, 2usize, 1usize, 32usize, 64usize, 7usize, 9usize);
    let q = rng.vec(rows * nh * hd, 1.0);
    let kc = rng.vec(max_ctx * nkv * hd, 1.0);
    let vc = rng.vec(max_ctx * nkv * hd, 1.0);
    let mut cells = vec![0u32; rows * wmax];
    for r in 0..rows {
        let mut c: Vec<u32> = (0..width)
            .map(|i| ((r * 3 + i * 5) % max_ctx) as u32)
            .collect();
        c.sort_unstable();
        cells[r * wmax..r * wmax + width].copy_from_slice(&c);
    }
    let bq = buf(&vk, &q);
    let bk = buf(&vk, &kc);
    let bv = buf(&vk, &vc);
    let bc = vk.buffer((cells.len() * 4) as u64).unwrap();
    let cell_bytes: Vec<u8> = cells.iter().flat_map(|v| v.to_le_bytes()).collect();
    vk.upload(&bc, &cell_bytes).unwrap();
    let bo = vk.buffer((rows * nh * hd * 4) as u64).unwrap();
    let bsc = vk.buffer((rows * nh * width * 4) as u64).unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &pr,
        &[
            Bind::all(&bq),
            Bind::all(&bk),
            Bind::all(&bv),
            Bind::all(&bsc),
            Bind::all(&bo),
            Bind::all(&bc),
        ],
        &pc(&[
            nh as u32,
            nkv as u32,
            hd as u32,
            width as u32,
            wmax as u32,
            scale.to_bits(),
            0,
            0,
        ]),
        [nh as u32, rows as u32, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let got = floats(&vk.download(&bo, (rows * nh * hd * 4) as u64).unwrap());
    for r in 0..rows {
        let qrow = buf(&vk, &q[r * nh * hd..(r + 1) * nh * hd]);
        let crow = vk.buffer((width * 4) as u64).unwrap();
        let cbytes: Vec<u8> = cells[r * wmax..r * wmax + width]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        vk.upload(&crow, &cbytes).unwrap();
        let b1 = vk.buffer((nh * hd * 4) as u64).unwrap();
        let bs1 = vk.buffer((nh * max_ctx * 4) as u64).unwrap();
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &p1,
            &[
                Bind::all(&qrow),
                Bind::all(&bk),
                Bind::all(&bv),
                Bind::all(&bs1),
                Bind::all(&b1),
                Bind::all(&crow),
            ],
            &pc(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                max_ctx as u32,
                width as u32,
                scale.to_bits(),
            ]),
            [nh as u32, 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        let want = floats(&vk.download(&b1, (nh * hd * 4) as u64).unwrap());
        for i in 0..nh * hd {
            let (g, w2) = (got[r * nh * hd + i], want[i]);
            if g.to_bits() != w2.to_bits() && !(g == 0.0 && w2 == 0.0) {
                eprintln!("r{r} i{i}: got {g} want {w2}");
                panic!("cells rows mismatch");
            }
        }
        vk.free_buffer(qrow);
        vk.free_buffer(crow);
        vk.free_buffer(b1);
        vk.free_buffer(bs1);
        vk.free_recorder(rec);
    }
    vk.free_recorder(rec);
    for b in [bq, bk, bv, bc, bo, bsc] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(p1);
    vk.free_pipeline(pr);
}

#[test]
fn dense_split_attention_matches_base() {
    let Some(vk) = device() else { return };
    let pb = vk
        .pipeline_named(
            "attention::attention_decode",
            rust_shader("attention::attention_decode").unwrap(),
            6,
            48,
            None,
        )
        .unwrap();
    let pp = vk
        .pipeline_named(
            "attention::attention_decode_part",
            rust_shader("attention::attention_decode_part").unwrap(),
            6,
            56,
            None,
        )
        .unwrap();
    let pm = vk
        .pipeline_named(
            "attention::attention_merge",
            rust_shader("attention::attention_merge").unwrap(),
            2,
            16,
            None,
        )
        .unwrap();
    let mut rng = Rng(0x2468);
    let (nh, nkv, hd, max_ctx, pos) = (4usize, 2usize, 64usize, 4096usize, 2047u32);
    let q = rng.vec(nh * hd, 1.0);
    let kc = rng.vec(max_ctx * nkv * hd, 1.0);
    let vc = rng.vec(max_ctx * nkv * hd, 1.0);
    let bq = buf(&vk, &q);
    let bk = buf(&vk, &kc);
    let bv = buf(&vk, &vc);
    let brank = vk.buffer(4).unwrap();
    vk.upload(&brank, &0u32.to_le_bytes()).unwrap();
    let bo = vk.buffer((nh * hd * 4) as u64).unwrap();
    let bo2 = vk.buffer((nh * hd * 4) as u64).unwrap();
    let bsc = vk.buffer((nh * max_ctx * 4) as u64).unwrap();
    let bpart = vk.buffer((nh * 32 * (hd + 2) * 4) as u64).unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut p1 = Vec::new();
    for w in [nh as u32, nkv as u32, hd as u32, max_ctx as u32] {
        p1.extend_from_slice(&w.to_le_bytes());
    }
    p1.extend_from_slice(&scale.to_le_bytes());
    for w in [0u32, 0, 0, 0, pos, pos + 1, 0] {
        p1.extend_from_slice(&w.to_le_bytes());
    }
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &pb,
        &[
            Bind::all(&bq),
            Bind::all(&bk),
            Bind::all(&bv),
            Bind::all(&bsc),
            Bind::all(&bo),
            Bind::all(&brank),
        ],
        &p1,
        [nh as u32, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    let splits = 4u32;
    let mut ps = p1.clone();
    ps.extend_from_slice(&splits.to_le_bytes());
    ps.extend_from_slice(&0u32.to_le_bytes());
    vk.dispatch(
        &mut rec,
        &pp,
        &[
            Bind::all(&bq),
            Bind::all(&bk),
            Bind::all(&bv),
            Bind::all(&bsc),
            Bind::all(&bpart),
            Bind::all(&brank),
        ],
        &ps,
        [nh as u32, splits, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &pm,
        &[Bind::all(&bpart), Bind::all(&bo2)],
        &pc(&[nh as u32, hd as u32, splits, 0]),
        [nh as u32, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let a = floats(&vk.download(&bo, (nh * hd * 4) as u64).unwrap());
    let b = floats(&vk.download(&bo2, (nh * hd * 4) as u64).unwrap());
    let sc = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let d = a
        .iter()
        .zip(&b)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    eprintln!("dense split rel {}", d / sc);
    assert!(d / sc < 1e-4);
    vk.free_recorder(rec);
    for x in [bq, bk, bv, brank, bo, bo2, bsc, bpart] {
        vk.free_buffer(x);
    }
    vk.free_pipeline(pb);
    vk.free_pipeline(pp);
    vk.free_pipeline(pm);
}

#[test]
fn cells_split_attention_matches_base() {
    let Some(vk) = device() else { return };
    let pb = vk
        .pipeline_named(
            "attention_cells::attention_cells",
            rust_shader("attention_cells::attention_cells").unwrap(),
            6,
            24,
            None,
        )
        .unwrap();
    let pp = vk
        .pipeline_named(
            "attention_cells::attention_cells_part",
            rust_shader("attention_cells::attention_cells_part").unwrap(),
            6,
            32,
            None,
        )
        .unwrap();
    let pm = vk
        .pipeline_named(
            "attention::attention_merge",
            rust_shader("attention::attention_merge").unwrap(),
            2,
            16,
            None,
        )
        .unwrap();
    let mut rng = Rng(0x3579);
    let (nh, nkv, hd, max_ctx, n_sel) = (4usize, 2usize, 64usize, 4096usize, 2051usize);
    let q = rng.vec(nh * hd, 1.0);
    let kc = rng.vec(max_ctx * nkv * hd, 1.0);
    let vc = rng.vec(max_ctx * nkv * hd, 1.0);
    let cells: Vec<u32> = (0..n_sel)
        .map(|i| (i * 2).min(max_ctx - 1) as u32)
        .collect();
    let cells_b: Vec<u8> = cells.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bq = buf(&vk, &q);
    let bk = buf(&vk, &kc);
    let bv = buf(&vk, &vc);
    let bc = vk.buffer(cells_b.len() as u64).unwrap();
    vk.upload(&bc, &cells_b).unwrap();
    let bo = vk.buffer((nh * hd * 4) as u64).unwrap();
    let bo2 = vk.buffer((nh * hd * 4) as u64).unwrap();
    let bsc = vk.buffer((nh * max_ctx * 4) as u64).unwrap();
    let bpart = vk.buffer((nh * 32 * (hd + 2) * 4) as u64).unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let p1 = pc(&[
        nh as u32,
        nkv as u32,
        hd as u32,
        max_ctx as u32,
        n_sel as u32,
        scale.to_bits(),
    ]);
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &pb,
        &[
            Bind::all(&bq),
            Bind::all(&bk),
            Bind::all(&bv),
            Bind::all(&bsc),
            Bind::all(&bo),
            Bind::all(&bc),
        ],
        &p1,
        [nh as u32, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    let splits = 4u32;
    let ps = pc(&[
        nh as u32,
        nkv as u32,
        hd as u32,
        max_ctx as u32,
        n_sel as u32,
        scale.to_bits(),
        splits,
        0,
    ]);
    vk.dispatch(
        &mut rec,
        &pp,
        &[
            Bind::all(&bq),
            Bind::all(&bk),
            Bind::all(&bv),
            Bind::all(&bsc),
            Bind::all(&bpart),
            Bind::all(&bc),
        ],
        &ps,
        [nh as u32, splits, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &pm,
        &[Bind::all(&bpart), Bind::all(&bo2)],
        &pc(&[nh as u32, hd as u32, splits, 0]),
        [nh as u32, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let a = floats(&vk.download(&bo, (nh * hd * 4) as u64).unwrap());
    let b = floats(&vk.download(&bo2, (nh * hd * 4) as u64).unwrap());
    let sc = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let d = a
        .iter()
        .zip(&b)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    eprintln!("cells split rel {}", d / sc);
    assert!(d / sc < 1e-4);
    vk.free_recorder(rec);
    for x in [bq, bk, bv, bc, bo, bo2, bsc, bpart] {
        vk.free_buffer(x);
    }
    vk.free_pipeline(pb);
    vk.free_pipeline(pp);
    vk.free_pipeline(pm);
}
