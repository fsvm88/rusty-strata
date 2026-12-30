//! `attention_quant_cells_gqa_rows` (batched GQA attention over int8/q4/k8v4/f16 caches, dense and sparse) against
//! the single-row kernels `attention_quant_cells` and `attention_cells_f16` on the production shape.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used)]

use strata_vulkan::{Bind, Vulkan, rust_shader, shader};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn f32(&mut self) -> f32 {
        ((self.next() % 2001) as f32 - 1000.0) / 1000.0
    }
}

fn half_bits(v: f32) -> u32 {
    // Small finite values only: normalise through f32 exponent/mantissa.
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u32) << 10) | man
}

fn floats(raw: Vec<u8>) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn quant_cells_split_gqa_matches_single_row() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(part_spv), Some(qspv), Some(fspv), Some(m_spv)) = (
        shader("attention_quant_cells_gqa_part"),
        rust_shader("attention_quant::attention_quant_cells"),
        rust_shader("attention_f16::attention_cells_f16"),
        rust_shader("attention::attention_merge"),
    ) else {
        return;
    };
    let part_p = vk.pipeline(part_spv, 8, 40, Some(32)).unwrap();
    let q_p = vk
        .pipeline_named("attention_quant::attention_quant_cells", qspv, 8, 32, None)
        .unwrap();
    let f_p = vk
        .pipeline_named("attention_f16::attention_cells_f16", fspv, 6, 24, None)
        .unwrap();
    let m_p = vk
        .pipeline_named("attention::attention_merge", m_spv, 2, 16, None)
        .unwrap();
    let mut rng = Rng(0x51a7_2002);
    let (nh, nkv, hd, max_ctx, n_sel, splits) =
        (16usize, 2usize, 256usize, 4096usize, 2051usize, 32u32);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let cells: Vec<u32> = (0..n_sel)
        .map(|i| ((i * 2 - (i % 3)) as u32).min(max_ctx as u32 - 1))
        .collect();
    let mut cells_sorted = cells;
    cells_sorted.sort_unstable();
    cells_sorted.dedup();
    let n_sel = cells_sorted.len();
    let cells_b: Vec<u8> = cells_sorted.iter().flat_map(|x| x.to_le_bytes()).collect();
    for (name, k_kind, v_kind) in [
        ("int8", 0u32, 0u32),
        ("q4", 1, 1),
        ("k8v4", 0, 1),
        ("f16", 2, 2),
    ] {
        let nrows = max_ctx * nkv;
        let mut kc = vec![0u32; nrows * hd / 2 + 8];
        let mut vc = vec![0u32; nrows * hd / 2 + 8];
        for w in kc.iter_mut().chain(vc.iter_mut()) {
            if k_kind == 2 {
                let a = half_bits(rng.f32());
                let b = half_bits(rng.f32());
                *w = (a & 0xffff) | ((b & 0xffff) << 16);
            } else {
                *w = rng.next() as u32;
            }
        }
        let mut ks = vec![0f32; nrows];
        let mut vs = vec![0f32; nrows];
        for s in ks.iter_mut().chain(vs.iter_mut()) {
            *s = 0.01 + 0.01 * (rng.next() % 100) as f32 / 100.0;
        }
        let q: Vec<f32> = (0..nh * hd).map(|_| rng.f32()).collect();
        let alloc_upl = |b: &[u8]| {
            let x = vk.buffer(b.len().max(16) as u64).unwrap();
            vk.upload(&x, b).unwrap();
            x
        };
        let kc_b: Vec<u8> = kc.iter().flat_map(|x| x.to_le_bytes()).collect();
        let vc_b: Vec<u8> = vc.iter().flat_map(|x| x.to_le_bytes()).collect();
        let ks_b: Vec<u8> = ks.iter().flat_map(|x| x.to_le_bytes()).collect();
        let vs_b: Vec<u8> = vs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let q_b: Vec<u8> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
        let (bkc, bvc, bks, bvs, bq) = (
            alloc_upl(&kc_b),
            alloc_upl(&vc_b),
            alloc_upl(&ks_b),
            alloc_upl(&vs_b),
            alloc_upl(&q_b),
        );
        let bcells = alloc_upl(&cells_b);
        let bsc = vk.buffer((nh * max_ctx * 4) as u64).unwrap();
        let bo = vk.buffer((nh * hd * 4) as u64).unwrap();
        let bo2 = vk.buffer((nh * hd * 4) as u64).unwrap();
        let bpart = vk.buffer((nh * 32 * (hd + 2) * 4) as u64).unwrap();
        let brank = vk.buffer(4).unwrap();
        let mut rec = vk.record().unwrap();
        // reference single row
        if k_kind == 2 {
            let mut p = Vec::new();
            for w in [
                nh as u32,
                nkv as u32,
                hd as u32,
                max_ctx as u32,
                n_sel as u32,
            ] {
                p.extend_from_slice(&w.to_le_bytes());
            }
            p.extend_from_slice(&scale.to_le_bytes());
            vk.dispatch(
                &mut rec,
                &f_p,
                &[
                    Bind::all(&bq),
                    Bind::all(&bkc),
                    Bind::all(&bvc),
                    Bind::all(&bsc),
                    Bind::all(&bo),
                    Bind::all(&bcells),
                ],
                &p,
                [nh as u32, 1, 1],
            )
            .unwrap();
        } else {
            let mut p = Vec::new();
            for w in [
                nh as u32,
                nkv as u32,
                hd as u32,
                max_ctx as u32,
                n_sel as u32,
            ] {
                p.extend_from_slice(&w.to_le_bytes());
            }
            p.extend_from_slice(&scale.to_le_bytes());
            for w in [k_kind, v_kind] {
                p.extend_from_slice(&w.to_le_bytes());
            }
            vk.dispatch(
                &mut rec,
                &q_p,
                &[
                    Bind::all(&bq),
                    Bind::all(&bkc),
                    Bind::all(&bvc),
                    Bind::all(&bsc),
                    Bind::all(&bo),
                    Bind::all(&bcells),
                    Bind::all(&bks),
                    Bind::all(&bvs),
                ],
                &p,
                [nh as u32, 1, 1],
            )
            .unwrap();
        }
        vk.barrier(&mut rec);
        let mut p = Vec::new();
        for w in [
            nh as u32,
            nkv as u32,
            hd as u32,
            max_ctx as u32,
            n_sel as u32,
        ] {
            p.extend_from_slice(&w.to_le_bytes());
        }
        p.extend_from_slice(&scale.to_le_bytes());
        p.extend_from_slice(&splits.to_le_bytes());
        p.extend_from_slice(&k_kind.to_le_bytes());
        p.extend_from_slice(&v_kind.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        // 40-byte layout: n_head,n_kv,hd,max_ctx,n_sel,scale,splits,pad,k_kind,v_kind
        let mut p2 = Vec::new();
        for w in [
            nh as u32,
            nkv as u32,
            hd as u32,
            max_ctx as u32,
            n_sel as u32,
        ] {
            p2.extend_from_slice(&w.to_le_bytes());
        }
        p2.extend_from_slice(&scale.to_le_bytes());
        p2.extend_from_slice(&splits.to_le_bytes());
        p2.extend_from_slice(&0u32.to_le_bytes());
        p2.extend_from_slice(&k_kind.to_le_bytes());
        p2.extend_from_slice(&v_kind.to_le_bytes());
        vk.dispatch(
            &mut rec,
            &part_p,
            &[
                Bind::all(&bq),
                Bind::all(&bkc),
                Bind::all(&bvc),
                Bind::all(&bsc),
                Bind::all(&bpart),
                Bind::all(&bcells),
                Bind::all(&bks),
                Bind::all(&bvs),
            ],
            &p2,
            [nkv as u32, splits, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &m_p,
            &[Bind::all(&bpart), Bind::all(&bo2)],
            &[nh, hd, splits as usize, 0]
                .iter()
                .flat_map(|w| (*w as u32).to_le_bytes())
                .collect::<Vec<u8>>(),
            [nh as u32, 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let a = floats(vk.download(&bo, (nh * hd * 4) as u64).unwrap());
        let b = floats(vk.download(&bo2, (nh * hd * 4) as u64).unwrap());
        let sc = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let d = a
            .iter()
            .zip(&b)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(d / sc < 2e-4, "{name}: rel {}", d / sc);
        let _ = (&brank, &p);
        for x in [bkc, bvc, bks, bvs, bq, bcells, bsc, bo, bo2, bpart, brank] {
            vk.free_buffer(x);
        }
    }
    vk.free_pipeline(part_p);
    vk.free_pipeline(q_p);
    vk.free_pipeline(f_p);
    vk.free_pipeline(m_p);
}

#[test]
fn quant_rows_gqa_matches_single_row() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(rows_spv), Some(qspv), Some(fspv)) = (
        shader("attention_quant_cells_gqa_rows"),
        rust_shader("attention_quant::attention_quant_cells"),
        rust_shader("attention_f16::attention_cells_f16"),
    ) else {
        return;
    };
    let rows_p = vk.pipeline(rows_spv, 8, 40, Some(32)).unwrap();
    let q_p = vk
        .pipeline_named("attention_quant::attention_quant_cells", qspv, 8, 32, None)
        .unwrap();
    let f_p = vk
        .pipeline_named("attention_f16::attention_cells_f16", fspv, 6, 24, None)
        .unwrap();
    let mut rng = Rng(0x51a7_2001);
    let (nh, nkv, hd, rows, max_ctx) = (16usize, 2usize, 256usize, 3usize, 32usize);
    let stride = 32usize;
    let n_sel = 13usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    for (name, k_kind, v_kind) in [
        ("int8", 0u32, 0u32),
        ("q4", 1, 1),
        ("k8v4", 0, 1),
        ("f16", 2, 2),
    ] {
        let nrows = max_ctx * nkv;
        let mut kc = vec![0u32; nrows * hd / 2 + 8];
        let mut vc = vec![0u32; nrows * hd / 2 + 8];
        for w in kc.iter_mut().chain(vc.iter_mut()) {
            if k_kind == 2 {
                let a = half_bits(rng.f32());
                let b = half_bits(rng.f32());
                *w = (a & 0xffff) | ((b & 0xffff) << 16);
            } else {
                *w = rng.next() as u32;
            }
        }
        let mut ks = vec![0f32; nrows];
        let mut vs = vec![0f32; nrows];
        for s in ks.iter_mut().chain(vs.iter_mut()) {
            *s = 0.01 + 0.01 * (rng.next() % 100) as f32 / 100.0;
        }
        let q: Vec<f32> = (0..rows * nh * hd).map(|_| rng.f32()).collect();
        let ks_b: Vec<u8> = ks.iter().flat_map(|x| x.to_le_bytes()).collect();
        let vs_b: Vec<u8> = vs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let kc_b: Vec<u8> = kc.iter().flat_map(|x| x.to_le_bytes()).collect();
        let vc_b: Vec<u8> = vc.iter().flat_map(|x| x.to_le_bytes()).collect();
        let q_b: Vec<u8> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bufs = [kc_b, vc_b, ks_b, vs_b, q_b]
            .iter()
            .map(|b| {
                let x = vk.buffer((b.len().max(16)) as u64).unwrap();
                vk.upload(&x, b).unwrap();
                x
            })
            .collect::<Vec<_>>();
        let (bkc, bvc, bks, bvs, bq) = (&bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4]);
        let bsc = vk.buffer((rows * nh * stride * 4) as u64).unwrap();
        let bout = vk.buffer((rows * nh * hd * 4) as u64).unwrap();
        let brank = vk.buffer(4).unwrap();
        // Per-row sparse cell lists, and dense lists (0..n) with n = 5 + row + 1.
        let sparse_cells: Vec<Vec<u32>> = (0..rows)
            .map(|r| {
                (0..n_sel)
                    .map(|i| ((i * 2 + r) as u32).min(max_ctx as u32 - 1))
                    .collect()
            })
            .collect();
        let dense_cells: Vec<Vec<u32>> = (0..rows)
            .map(|r| (0..(5 + r + 1) as u32).collect())
            .collect();
        for (mode, cells_rows, dense, pos0) in [
            ("sparse", &sparse_cells, 0u32, 0u32),
            ("dense", &dense_cells, 1u32, 5u32),
        ] {
            let cell_bytes: Vec<u8> = cells_rows
                .iter()
                .flat_map(|row| {
                    let mut v = row.clone();
                    v.resize(stride, 0);
                    v
                })
                .flat_map(|x| x.to_le_bytes())
                .collect();
            let bcells = vk.buffer(cell_bytes.len() as u64).unwrap();
            vk.upload(&bcells, &cell_bytes).unwrap();
            let mut rec = vk.record().unwrap();
            let mut push = Vec::new();
            for w in [nh as u32, nkv as u32, hd as u32, stride as u32] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            push.extend_from_slice(&pos0.to_le_bytes());
            push.extend_from_slice(&(if dense != 0 { stride } else { n_sel } as u32).to_le_bytes());
            push.extend_from_slice(&scale.to_le_bytes());
            for w in [k_kind, v_kind, dense] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            vk.dispatch(
                &mut rec,
                &rows_p,
                &[
                    Bind::all(bq),
                    Bind::all(bkc),
                    Bind::all(bvc),
                    Bind::all(&bsc),
                    Bind::all(&bout),
                    Bind::all(&bcells),
                    Bind::all(bks),
                    Bind::all(bvs),
                ],
                &push,
                [nkv as u32, rows as u32, 1],
            )
            .unwrap();
            vk.barrier(&mut rec);
            vk.finish(&rec).unwrap();
            vk.submit(&rec).unwrap();
            vk.free_recorder(rec);
            let got = floats(vk.download(&bout, (rows * nh * hd * 4) as u64).unwrap());
            // Reference: the single-row kernel per row.
            for r in 0..rows {
                let bsc1 = vk.buffer((nh * stride * 4) as u64).unwrap();
                let bout1 = vk.buffer((nh * hd * 4) as u64).unwrap();
                let mut rec = vk.record().unwrap();
                let qoff = (r * nh * hd * 4) as u64;
                let coff = (r * stride * 4) as u64;
                let qb = Bind::range(bq, qoff, (nh * hd * 4) as u64);
                let ob = Bind::range(&bout1, 0, (nh * hd * 4) as u64);
                let cb = Bind::range(&bcells, coff, (stride * 4) as u64);
                let n = cells_rows[r].len();
                if k_kind == 2 {
                    let mut p = Vec::new();
                    for w in [nh as u32, nkv as u32, hd as u32, stride as u32, n as u32] {
                        p.extend_from_slice(&w.to_le_bytes());
                    }
                    p.extend_from_slice(&scale.to_le_bytes());
                    vk.dispatch(
                        &mut rec,
                        &f_p,
                        &[qb, Bind::all(bkc), Bind::all(bvc), Bind::all(&bsc1), ob, cb],
                        &p,
                        [nh as u32, 1, 1],
                    )
                    .unwrap();
                } else {
                    let mut p = Vec::new();
                    for w in [nh as u32, nkv as u32, hd as u32, stride as u32, n as u32] {
                        p.extend_from_slice(&w.to_le_bytes());
                    }
                    p.extend_from_slice(&scale.to_le_bytes());
                    for w in [k_kind, v_kind] {
                        p.extend_from_slice(&w.to_le_bytes());
                    }
                    vk.dispatch(
                        &mut rec,
                        &q_p,
                        &[
                            qb,
                            Bind::all(bkc),
                            Bind::all(bvc),
                            Bind::all(&bsc1),
                            ob,
                            cb,
                            Bind::all(bks),
                            Bind::all(bvs),
                        ],
                        &p,
                        [nh as u32, 1, 1],
                    )
                    .unwrap();
                }
                vk.barrier(&mut rec);
                vk.finish(&rec).unwrap();
                vk.submit(&rec).unwrap();
                vk.free_recorder(rec);
                let want = floats(vk.download(&bout1, (nh * hd * 4) as u64).unwrap());
                let slice = &got[r * nh * hd..(r + 1) * nh * hd];
                let sc = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
                let d = slice
                    .iter()
                    .zip(&want)
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    d / sc < 2e-4,
                    "{name} {mode} row {r}: rel {} (got[0] {} want[0] {})",
                    d / sc,
                    slice[0],
                    want[0]
                );
                vk.free_buffer(bsc1);
                vk.free_buffer(bout1);
            }
            vk.free_buffer(bcells);
        }
        for x in bufs {
            vk.free_buffer(x);
        }
        vk.free_buffer(bsc);
        vk.free_buffer(bout);
        vk.free_buffer(brank);
    }
    vk.free_pipeline(rows_p);
    vk.free_pipeline(q_p);
    vk.free_pipeline(f_p);
}
