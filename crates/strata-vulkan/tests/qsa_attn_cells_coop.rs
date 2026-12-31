//! Sparse QSA cooperative-matrix attention (`qsa_attn_cells_coop_qk` + `qsa_attn_softmax_f16` +
//! `qsa_attn_cells_coop_pv`) against the scalar row-batched kernel `attention_quant_cells_gqa_rows` on the
//! production shape (head_dim 256, 16 query heads, 2 KV heads) for all four non-f32 KV formats.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used)]

use strata_vulkan::{Bind, Vulkan, shader};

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
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u32) << 10) | man
}

fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    })
}

// covers S19-R112
#[test]
fn sparse_coop_attention_matches_scalar_rows() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(qk_spv), Some(sm_spv), Some(pv_spv), Some(ref_spv), Some(pack_spv)) = (
        shader("qsa_attn_cells_coop_qk"),
        shader("qsa_attn_softmax_f16"),
        shader("qsa_attn_cells_coop_pv"),
        shader("attention_quant_cells_gqa_rows"),
        shader("q_pack"),
    ) else {
        return;
    };
    let qk_p = vk.pipeline(qk_spv, 5, 40, Some(32)).unwrap();
    let sm_p = vk.pipeline(sm_spv, 3, 16, None).unwrap();
    let pv_p = vk.pipeline(pv_spv, 6, 32, Some(32)).unwrap();
    let ref_p = vk.pipeline(ref_spv, 8, 40, Some(32)).unwrap();
    let pack_p = vk.pipeline(pack_spv, 2, 20, None).unwrap();

    let mut rng = Rng(0x00c0_ffee_1234);
    let (nh, nkv, hd, rows, max_ctx) = (16usize, 2usize, 256usize, 5usize, 8192usize);
    let n_sel = 2051usize;
    let score_stride = n_sel.next_multiple_of(16);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let g = nh / nkv;
    let rpad = (rows * g).next_multiple_of(128) + 16;

    // Ascending selected cells per row, different per row.
    let mut cells: Vec<u32> = Vec::with_capacity(rows * n_sel);
    for r in 0..rows {
        let mut c = (r * 37 + 5) as u32;
        for i in 0..n_sel {
            c += 1 + ((r + i * 7) % 3) as u32;
            cells.push(c);
        }
    }
    assert!(cells.iter().all(|&c| (c as usize) < max_ctx));
    let cells_b: Vec<u8> = cells.iter().flat_map(|x| x.to_le_bytes()).collect();

    let q: Vec<f32> = (0..rows * nh * hd).map(|_| rng.f32()).collect();
    let q_b: Vec<u8> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
    let alloc_upl = |b: &[u8]| {
        let x = vk.buffer(b.len().max(16) as u64).unwrap();
        vk.upload(&x, b).unwrap();
        x
    };
    let bq = alloc_upl(&q_b);
    let bcells = alloc_upl(&cells_b);
    let bqg = vk.buffer((nkv * rpad * hd * 2) as u64).unwrap();
    let bsc = vk.buffer((rows * nh * score_stride * 4) as u64).unwrap();
    let bprob = vk
        .buffer(((rows * nh * score_stride + 16 * score_stride) * 2) as u64)
        .unwrap();
    let bsum = vk.buffer((rows * nh * 4) as u64).unwrap();
    let bout = vk.buffer((rows * nh * hd * 4) as u64).unwrap();
    let bref = vk.buffer((rows * nh * hd * 4) as u64).unwrap();

    for (label, k_kind, v_kind) in [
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
        let kc_b: Vec<u8> = kc.iter().flat_map(|x| x.to_le_bytes()).collect();
        let vc_b: Vec<u8> = vc.iter().flat_map(|x| x.to_le_bytes()).collect();
        let ks_b: Vec<u8> = ks.iter().flat_map(|x| x.to_le_bytes()).collect();
        let vs_b: Vec<u8> = vs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let (bkc, bvc, bks, bvs) = (
            alloc_upl(&kc_b),
            alloc_upl(&vc_b),
            alloc_upl(&ks_b),
            alloc_upl(&vs_b),
        );
        let mut rec = vk.record().unwrap();
        // q_pack: q f32 [T][nh][hd] -> qg f16 [nkv][Rpad][hd]
        let mut push = Vec::new();
        for w in [nh as u32, nkv as u32, hd as u32, rows as u32, rpad as u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        vk.dispatch(
            &mut rec,
            &pack_p,
            &[Bind::all(&bq), Bind::all(&bqg)],
            &push,
            [((nkv * rpad * hd) as u32).div_ceil(256), 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        // QK
        let tiles = n_sel.div_ceil(16) as u32;
        let mut push = Vec::new();
        for w in [
            nh as u32,
            nkv as u32,
            hd as u32,
            0u32,
            n_sel as u32,
            n_sel as u32,
            score_stride as u32,
            rpad as u32,
            k_kind,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        push.extend_from_slice(&scale.to_bits().to_le_bytes());
        vk.dispatch(
            &mut rec,
            &qk_p,
            &[
                Bind::all(&bqg),
                Bind::all(&bkc),
                Bind::all(&bcells),
                Bind::all(&bsc),
                Bind::all(&bks),
            ],
            &push,
            [tiles.div_ceil(4), nkv as u32, rows as u32],
        )
        .unwrap();
        vk.barrier(&mut rec);
        // softmax
        let mut push = Vec::new();
        for w in [nh as u32, n_sel as u32, score_stride as u32, 0u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        vk.dispatch(
            &mut rec,
            &sm_p,
            &[Bind::all(&bsc), Bind::all(&bprob), Bind::all(&bsum)],
            &push,
            [rows as u32, nh as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        // PV
        let mut push = Vec::new();
        for w in [
            nh as u32,
            nkv as u32,
            hd as u32,
            n_sel as u32,
            n_sel as u32,
            score_stride as u32,
            v_kind,
            0u32,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        vk.dispatch(
            &mut rec,
            &pv_p,
            &[
                Bind::all(&bprob),
                Bind::all(&bvc),
                Bind::all(&bcells),
                Bind::all(&bvs),
                Bind::all(&bsum),
                Bind::all(&bout),
            ],
            &push,
            [nkv as u32, rows as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        // Scalar reference rows kernel.
        let mut push = Vec::new();
        for w in [
            nh as u32,
            nkv as u32,
            hd as u32,
            n_sel as u32,
            0u32,
            n_sel as u32,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        push.extend_from_slice(&scale.to_bits().to_le_bytes());
        for w in [k_kind, v_kind, 0u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        vk.dispatch(
            &mut rec,
            &ref_p,
            &[
                Bind::all(&bq),
                Bind::all(&bkc),
                Bind::all(&bvc),
                Bind::all(&bsc),
                Bind::all(&bref),
                Bind::all(&bcells),
                Bind::all(&bks),
                Bind::all(&bvs),
            ],
            &push,
            [nkv as u32, rows as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let got = floats(&vk.download(&bout, (rows * nh * hd * 4) as u64).unwrap());
        let want = floats(&vk.download(&bref, (rows * nh * hd * 4) as u64).unwrap());
        let d = rel(&got, &want);
        let finite = got.iter().all(|v| v.is_finite());
        eprintln!("{label}: sparse coop vs rows rel {d:.3e} finite {finite}");
        assert!(finite, "{label}: non-finite output");
        assert!(d < 2e-2, "{label}: relative error {d:.3e}");
    }
}
