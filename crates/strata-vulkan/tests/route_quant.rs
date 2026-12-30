//! `route_quant` (fused router + Q8_K activation quantisation): exact router outputs against `route_fast` and
//! bit-identical Q8_K blocks to the CPU's `quantize_q8_k`.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use strata_engine::quant::quantize_q8_k;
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
}

fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn route_quant_matches_route_fast_and_cpu_q8_k_bit_for_bit() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(pr), Some(pf)) = (shader("route_fast"), shader("route_quant")) else {
        return;
    };
    let route = vk.pipeline(pr, 4, 16, Some(32)).unwrap();
    let fused = vk.pipeline(pf, 7, 16, Some(32)).unwrap();
    let mut rng = Rng(0x51a7_0009);
    let (n, k, norm, cols) = (256usize, 8usize, 1u32, 2048usize);
    let nb = cols / 256;
    for case in 0..8 {
        let mut logits: Vec<f32> = (0..n)
            .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 250.0)
            .collect();
        if case == 1 {
            // exact ties on the top scores
            for (i, v) in logits.iter_mut().enumerate() {
                *v = if i < 16 { 3.0 } else { -1.0 };
            }
        }
        if case == 2 {
            logits[7] = f32::NAN;
            logits[200] = f32::NAN;
        }
        let mut x: Vec<f32> = (0..cols)
            .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 400.0)
            .collect();
        if case == 3 {
            x[17] = 0.0;
            x[18] = -0.0;
            // all-zero block
            for v in &mut x[256..512] {
                *v = 0.0;
            }
        }
        if case == 4 {
            // tie on the max absolute value: lower index must win
            x[5] = 3.5;
            x[128] = -3.5;
        }
        let mut qa_want = Vec::new();
        let mut da_want = Vec::new();
        for block in quantize_q8_k(&x) {
            for w in 0..64 {
                let mut word = 0u32;
                for j in 0..4 {
                    word |= u32::from(block.qs[w * 4 + j] as u8) << (8 * j);
                }
                qa_want.extend_from_slice(&word.to_le_bytes());
            }
            da_want.extend_from_slice(&block.d.to_le_bytes());
        }
        let upload = |data: &[u8]| {
            let b = vk.buffer(data.len() as u64).unwrap();
            vk.upload(&b, data).unwrap();
            b
        };
        let lg_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blg = upload(&lg_bytes);
        let bx = upload(&x_bytes);
        let (bp, bi, bw) = (
            vk.buffer((n * 4) as u64).unwrap(),
            vk.buffer((k * 4) as u64).unwrap(),
            vk.buffer((k * 4) as u64).unwrap(),
        );
        let (bp2, bi2, bw2, bqa2, bda2) = (
            vk.buffer((n * 4) as u64).unwrap(),
            vk.buffer((k * 4) as u64).unwrap(),
            vk.buffer((k * 4) as u64).unwrap(),
            vk.buffer((nb * 64 * 4) as u64).unwrap(),
            vk.buffer((nb * 4) as u64).unwrap(),
        );
        let mut rpush = Vec::new();
        for v in [n as u32, k as u32, norm, 0u32] {
            rpush.extend_from_slice(&v.to_le_bytes());
        }
        let mut fpush = Vec::new();
        for v in [n as u32, k as u32, norm, nb as u32] {
            fpush.extend_from_slice(&v.to_le_bytes());
        }
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &route,
            &[
                Bind::all(&blg),
                Bind::all(&bp),
                Bind::all(&bi),
                Bind::all(&bw),
            ],
            &rpush,
            [1, 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &fused,
            &[
                Bind::all(&blg),
                Bind::all(&bp2),
                Bind::all(&bi2),
                Bind::all(&bw2),
                Bind::all(&bx),
                Bind::all(&bqa2),
                Bind::all(&bda2),
            ],
            &fpush,
            [1, 1, 1],
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        for (name, a, b, size) in [
            ("probs", &bp, &bp2, (n * 4) as u64),
            ("ids", &bi, &bi2, (k * 4) as u64),
            ("wts", &bw, &bw2, (k * 4) as u64),
        ] {
            let va = vk.download(a, size).unwrap();
            let vb = vk.download(b, size).unwrap();
            if name == "wts" || name == "probs" {
                let fa = floats(&va);
                let fb = floats(&vb);
                assert_eq!(
                    fa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    fb.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "case {case}: {name} differs {fa:?} vs {fb:?}"
                );
            } else {
                assert_eq!(va, vb, "case {case}: {name} differs");
            }
        }
        assert_eq!(
            vk.download(&bqa2, (nb * 64 * 4) as u64).unwrap(),
            qa_want,
            "case {case}: qa differs from CPU"
        );
        let da_got = vk.download(&bda2, (nb * 4) as u64).unwrap();
        assert_eq!(da_got, da_want, "case {case}: da differs from CPU");
        for b in [blg, bx, bp, bi, bw, bp2, bi2, bw2, bqa2, bda2] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(route);
    vk.free_pipeline(fused);
}
