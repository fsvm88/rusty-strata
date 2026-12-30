//! `qsa_score_fast` against `qsa::qsa_score`: bit-identical scores on the production shape (dim 128, 4 heads).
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
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.next() % 2001) as f32 - 1000.0) / 1000.0)
            .collect()
    }
}

#[test]
fn qsa_score_fast_matches_rust_bit_for_bit() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(pr_spv), Some(pf_spv)) = (rust_shader("qsa::qsa_score"), shader("qsa_score_fast"))
    else {
        return;
    };
    let pr = vk
        .pipeline_named("qsa::qsa_score", pr_spv, 3, 16, None)
        .unwrap();
    let pf = vk.pipeline(pf_spv, 3, 16, Some(32)).unwrap();
    let mut rng = Rng(0x51a7_1001);
    for n_blocks in [7usize, 64, 1025, 2051] {
        let (n_head, dim) = (4usize, 128usize);
        let qn = rng.vec(n_head * dim);
        let pooled = rng.vec(n_blocks * dim);
        let (bq, bp) = (
            vk.buffer((qn.len() * 4) as u64).unwrap(),
            vk.buffer((pooled.len() * 4) as u64).unwrap(),
        );
        vk.upload(
            &bq,
            &qn.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        vk.upload(
            &bp,
            &pooled
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let out = |n: usize| vk.buffer((n * 4) as u64).unwrap();
        let (bs, bf) = (out(n_blocks), out(n_blocks));
        let mut push = Vec::new();
        for w in [n_blocks as u32, n_head as u32, dim as u32, 0] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &pr,
            &[Bind::all(&bq), Bind::all(&bp), Bind::all(&bs)],
            &push,
            [(n_blocks as u32).div_ceil(64), 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &pf,
            &[Bind::all(&bq), Bind::all(&bp), Bind::all(&bf)],
            &push,
            [(n_blocks as u32).div_ceil(32), 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let rs = vk.download(&bs, (n_blocks * 4) as u64).unwrap();
        let rf = vk.download(&bf, (n_blocks * 4) as u64).unwrap();
        let a = rs
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<_>>();
        let b = rf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<_>>();
        for i in 0..n_blocks {
            assert_eq!(
                a[i].to_bits(),
                b[i].to_bits(),
                "n_blocks {n_blocks} i {i}: {} vs {}",
                a[i],
                b[i]
            );
        }
        for x in [bq, bp, bs, bf] {
            vk.free_buffer(x);
        }
    }
    vk.free_pipeline(pr);
    vk.free_pipeline(pf);
}
