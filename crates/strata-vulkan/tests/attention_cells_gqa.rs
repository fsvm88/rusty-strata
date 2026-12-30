//! GQA split-KV sparse decode attention (`attention_cells_gqa_part` + `attention_merge`) against the single-kernel
//! `attention_cells` on the production shape (head_dim 256, 8 query heads per KV head, 2051 selected cells).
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
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.next() % 2001) as f32 - 1000.0) / 1000.0 * scale)
            .collect()
    }
}

fn floats(raw: Vec<u8>) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn gqa_cells_split_attention_matches_base() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(pb_spv), Some(pp_spv), Some(pm_spv)) = (
        rust_shader("attention_cells::attention_cells"),
        shader("attention_cells_gqa_part"),
        rust_shader("attention::attention_merge"),
    ) else {
        return;
    };
    let pb = vk
        .pipeline_named("attention_cells::attention_cells", pb_spv, 6, 24, None)
        .unwrap();
    let pp = vk.pipeline(pp_spv, 6, 32, Some(32)).unwrap();
    let pm = vk
        .pipeline_named("attention::attention_merge", pm_spv, 2, 16, None)
        .unwrap();
    let mut rng = Rng(0x3579_0002);
    let (nh, nkv, hd, max_ctx, n_sel, splits) =
        (16usize, 2usize, 256usize, 4096usize, 2051usize, 32u32);
    let q = rng.vec(nh * hd, 1.0);
    let kc = rng.vec(max_ctx * nkv * hd, 1.0);
    let vc = rng.vec(max_ctx * nkv * hd, 1.0);
    let cells: Vec<u32> = (0..n_sel)
        .map(|i| (i * 2 - (i % 3)) as u32 % max_ctx as u32)
        .collect();
    let mut cells_sorted = cells;
    cells_sorted.sort_unstable();
    cells_sorted.dedup();
    let cells = cells_sorted;
    let n_sel = cells.len();
    let req = |v: &[f32]| {
        let b = vk.buffer((v.len() * 4) as u64).unwrap();
        vk.upload(
            &b,
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        b
    };
    let cells_b: Vec<u8> = cells.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bq = req(&q);
    let bk = req(&kc);
    let bv = req(&vc);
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
        [nkv as u32, splits, 1],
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
    let a = floats(vk.download(&bo, (nh * hd * 4) as u64).unwrap());
    let b = floats(vk.download(&bo2, (nh * hd * 4) as u64).unwrap());
    let sc = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let d = a
        .iter()
        .zip(&b)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    eprintln!("gqa cells split rel {}", d / sc);
    assert!(d / sc < 1e-4, "gqa cells split rel {}", d / sc);
    vk.free_recorder(rec);
    for x in [bq, bk, bv, bc, bo, bo2, bsc, bpart] {
        vk.free_buffer(x);
    }
    vk.free_pipeline(pb);
    vk.free_pipeline(pp);
    vk.free_pipeline(pm);
}
