//! The paired Q8_0 decode matvecs (`matvec_q8_0_splitk2`, `matvec_q8_0_pair`) against the single-matrix kernels
//! on the same repacked weights and Q8_0 activation: bit-identical outputs for each matrix and row count.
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

fn q8_rows(rows: usize, nb: usize, rng: &mut Rng) -> Vec<u8> {
    let mut w = Vec::with_capacity(rows * nb * 9 * 4);
    for _ in 0..rows {
        let mut scales = Vec::with_capacity(nb);
        let mut words = Vec::with_capacity(nb * 32);
        for _ in 0..nb {
            scales.push(0.002 + 0.02 * (rng.next() % 1000) as f32 / 1000.0);
            for _ in 0..8 {
                words.extend_from_slice(&(rng.next() as u32).to_le_bytes());
            }
        }
        for s in scales {
            w.extend_from_slice(&s.to_bits().to_le_bytes());
        }
        w.extend_from_slice(&words);
    }
    w
}

fn floats(raw: Vec<u8>) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn paired_q8_matvecs_match_single_kernels_bit_for_bit() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(ps), Some(pc), Some(p2s), Some(p2c)) = (
        shader("matvec_q8_0_splitk"),
        shader("matvec_q8_0_coalesced"),
        shader("matvec_q8_0_splitk2"),
        shader("matvec_q8_0_pair"),
    ) else {
        return;
    };
    let split = vk.pipeline(ps, 4, 8, Some(32)).unwrap();
    let coal = vk.pipeline(pc, 4, 8, None).unwrap();
    let split2 = vk.pipeline(p2s, 6, 16, Some(32)).unwrap();
    let pair = vk.pipeline(p2c, 6, 16, None).unwrap();
    let mut rng = Rng(0x51a7_0002);
    for (rows0, rows1, nb, use_split) in [
        (7usize, 3usize, 64usize, true),
        (4, 256, 256, true),
        (16, 8, 64, true),
        (13, 9, 64, false),
        (32, 12, 256, false),
        (8, 8, 17, false),
    ] {
        let cols = nb * 32;
        let w0 = q8_rows(rows0, nb, &mut rng);
        let w1 = q8_rows(rows1, nb, &mut rng);
        let (bw0, bw1) = (
            vk.buffer(w0.len() as u64).unwrap(),
            vk.buffer(w1.len() as u64).unwrap(),
        );
        vk.upload(&bw0, &w0).unwrap();
        vk.upload(&bw1, &w1).unwrap();
        let x: Vec<f32> = (0..cols)
            .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 500.0)
            .collect();
        // Build proper Q8_0 words: 8 words per block, 4 int8 per word, then scales in xd.
        let mut qa = Vec::new();
        let mut xd = Vec::new();
        for chunk in x.as_chunks::<32>().0 {
            let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = amax / 127.0;
            let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            let qi: Vec<i8> = chunk
                .iter()
                .map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8)
                .collect();
            for w in 0..8 {
                let mut word = [0u8; 4];
                for j in 0..4 {
                    word[j] = qi[w * 4 + j] as u8;
                }
                qa.extend_from_slice(&word);
            }
            xd.extend_from_slice(&scale.to_le_bytes());
        }
        let bq = vk.buffer(qa.len() as u64).unwrap();
        let bd = vk.buffer(xd.len() as u64).unwrap();
        vk.upload(&bq, &qa).unwrap();
        vk.upload(&bd, &xd).unwrap();
        let (by00, by01, by10, by11) = (
            vk.buffer((rows0 * 4) as u64).unwrap(),
            vk.buffer((rows1 * 4) as u64).unwrap(),
            vk.buffer((rows0 * 4) as u64).unwrap(),
            vk.buffer((rows1 * 4) as u64).unwrap(),
        );
        let mut rec = vk.record().unwrap();
        let push_single = |rows: usize| {
            let mut p = Vec::new();
            p.extend_from_slice(&(rows as u32).to_le_bytes());
            p.extend_from_slice(&(nb as u32).to_le_bytes());
            p
        };
        let push1 = push_single(rows0);
        let push1b = push_single(rows1);
        let mut push2 = Vec::new();
        for v in [rows0 as u32, rows1 as u32, nb as u32, 0] {
            push2.extend_from_slice(&v.to_le_bytes());
        }
        let single = if use_split { &split } else { &coal };
        let grid1 = |rows: usize| {
            if use_split {
                [rows as u32, 1, 1]
            } else {
                [(rows as u32).div_ceil(8), 1, 1]
            }
        };
        vk.dispatch(
            &mut rec,
            single,
            &[
                Bind::all(&bw0),
                Bind::all(&bq),
                Bind::all(&bd),
                Bind::all(&by00),
            ],
            &push1,
            grid1(rows0),
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            single,
            &[
                Bind::all(&bw1),
                Bind::all(&bq),
                Bind::all(&bd),
                Bind::all(&by01),
            ],
            &push1b,
            grid1(rows1),
        )
        .unwrap();
        vk.barrier(&mut rec);
        let paired = if use_split { &split2 } else { &pair };
        let grid2 = if use_split {
            (rows0 + rows1) as u32
        } else {
            ((rows0 + rows1) as u32).div_ceil(8)
        };
        vk.dispatch(
            &mut rec,
            paired,
            &[
                Bind::all(&bw0),
                Bind::all(&bw1),
                Bind::all(&bq),
                Bind::all(&bd),
                Bind::all(&by10),
                Bind::all(&by11),
            ],
            &push2,
            [grid2, 1, 1],
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let a = floats(vk.download(&by00, (rows0 * 4) as u64).unwrap());
        let b = floats(vk.download(&by10, (rows0 * 4) as u64).unwrap());
        let c = floats(vk.download(&by01, (rows1 * 4) as u64).unwrap());
        let d = floats(vk.download(&by11, (rows1 * 4) as u64).unwrap());
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&a),
            bits(&b),
            "rows0 {rows0} rows1 {rows1} nb {nb} split {use_split}"
        );
        assert_eq!(
            bits(&c),
            bits(&d),
            "rows0 {rows0} rows1 {rows1} nb {nb} split {use_split}"
        );
        for buf in [bw0, bw1, bq, bd, by00, by01, by10, by11] {
            vk.free_buffer(buf);
        }
    }
    vk.free_pipeline(split);
    vk.free_pipeline(coal);
    vk.free_pipeline(split2);
    vk.free_pipeline(pair);
}
