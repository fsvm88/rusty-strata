//! `matvec_q8_0_splitk` (small-row Q8_0 matvec with split-K reduction) against `matvec_q8_0_exact` on the same
//! repacked weights and Q8_0 activations: close numerically and deterministic.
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
}

#[test]
fn splitk_q8_matvec_matches_exact_within_rounding() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(ps), Some(pe), Some(pc), Some(pq)) = (
        shader("matvec_q8_0_splitk"),
        shader("matvec_q8_0_exact"),
        shader("matvec_q8_0_coalesced"),
        shader("q8k::quant_q8_0"),
    ) else {
        return;
    };
    let split = vk.pipeline(ps, 4, 8, Some(32)).unwrap();
    let exact = vk.pipeline(pe, 4, 8, None).unwrap();
    let coalesced = vk.pipeline(pc, 4, 8, None).unwrap();
    let quant = vk
        .pipeline_named("q8k::quant_q8_0", pq, 3, 16, None)
        .unwrap();
    let mut rng = Rng(0x51a7_0001);
    let (rows, cols, tokens) = (7usize, 2048usize, 2usize);
    let nb = cols / 32;
    // Repacked Q8_0 weights: 9 words per block (f32 scale bits + 32 int8 bytes), random quant values.
    let mut w = Vec::with_capacity(rows * nb * 9 * 4);
    for _ in 0..rows {
        let mut scales = Vec::with_capacity(nb);
        let mut row_words = Vec::with_capacity(nb * 32);
        for _ in 0..nb {
            let scale = 0.002 + 0.01 * (rng.next() % 1000) as f32 / 1000.0;
            scales.push(scale);
            for _ in 0..8 {
                row_words.extend_from_slice(&(rng.next() as u32).to_le_bytes());
            }
        }
        for scale in scales {
            w.extend_from_slice(&scale.to_bits().to_le_bytes());
        }
        w.extend_from_slice(&row_words);
    }
    let bw = vk.buffer(w.len() as u64).unwrap();
    vk.upload(&bw, &w).unwrap();
    let mut x = vec![0f32; tokens * cols];
    for v in x.iter_mut() {
        *v = ((rng.next() % 2001) as f32 - 1000.0) / 500.0;
    }
    let bx = vk.buffer((x.len() * 4) as u64).unwrap();
    vk.upload(
        &bx,
        &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    let nblocks = tokens * nb;
    let bq = vk.buffer((nblocks * 8 * 4) as u64).unwrap();
    let bd = vk.buffer((nblocks * 4) as u64).unwrap();
    let mut rec = vk.record().unwrap();
    let mut qpush = Vec::new();
    for v in [nblocks as u32, 0, 0, 0] {
        qpush.extend_from_slice(&v.to_le_bytes());
    }
    vk.dispatch(
        &mut rec,
        &quant,
        &[Bind::all(&bx), Bind::all(&bq), Bind::all(&bd)],
        &qpush,
        [nblocks as u32, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let mut push = Vec::new();
    push.extend_from_slice(&(rows as u32).to_le_bytes());
    push.extend_from_slice(&(nb as u32).to_le_bytes());
    let ys = vk.buffer((tokens * rows * 4) as u64).unwrap();
    let ye = vk.buffer((tokens * rows * 4) as u64).unwrap();
    let yc = vk.buffer((tokens * rows * 4) as u64).unwrap();
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &exact,
        &[
            Bind::all(&bw),
            Bind::all(&bq),
            Bind::all(&bd),
            Bind::all(&ye),
        ],
        &push,
        [(rows as u32).div_ceil(64), tokens as u32, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &coalesced,
        &[
            Bind::all(&bw),
            Bind::all(&bq),
            Bind::all(&bd),
            Bind::all(&yc),
        ],
        &push,
        [(rows as u32).div_ceil(8), tokens as u32, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &split,
        &[
            Bind::all(&bw),
            Bind::all(&bq),
            Bind::all(&bd),
            Bind::all(&ys),
        ],
        &push,
        [rows as u32, tokens as u32, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let parse = |raw: Vec<u8>| -> Vec<f32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let es = parse(vk.download(&ys, (tokens * rows * 4) as u64).unwrap());
    let ee = parse(vk.download(&ye, (tokens * rows * 4) as u64).unwrap());
    let ec = parse(vk.download(&yc, (tokens * rows * 4) as u64).unwrap());
    assert_eq!(es.len(), ee.len());
    for (i, (a, b)) in ec.iter().zip(&ee).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "coalesced i {i}: {a} vs exact {b}"
        );
    }
    let scale = ee.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    for (i, (a, b)) in es.iter().zip(&ee).enumerate() {
        assert!((a - b).abs() / scale < 1e-5, "i {i}: split {a} exact {b}");
    }
    for b in [bw, bx, bq, bd, ys, ye, yc] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(coalesced);
    vk.free_pipeline(split);
    vk.free_pipeline(exact);
    vk.free_pipeline(quant);
}
