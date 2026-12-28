//! The tiled Q8_0 f32 prompt GEMM (`gemm_q8_0_f32`): shape guards and agreement with the scalar Q8_0 dot.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use strata_vulkan::{Bind, Vulkan, shader};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}

fn parse(v: Vec<u8>) -> Vec<f32> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn q8_gemm_matches_scalar_for_partial_tiles() {
    let Ok(vk) = Vulkan::new() else { return };
    let Some(ps) = shader("gemm_q8_0_f32") else {
        return;
    };
    let pipe = vk.pipeline(ps, 3, 12, None).unwrap();
    let mut rng = Rng(0x0860_0001);
    for (rows, nrows, cols) in [(70usize, 69usize, 96usize), (33, 260, 128), (5, 64, 64)] {
        let nb = cols / 32;
        let mut w = Vec::with_capacity(nrows * nb * 9 * 4);
        let mut deq = vec![0f32; nrows * cols];
        for r in 0..nrows {
            for b in 0..nb {
                let scale = 0.002 + 0.01 * (rng.next() % 1000) as f32 / 1000.0;
                w.extend_from_slice(&scale.to_bits().to_le_bytes());
                let mut qs = [0i8; 32];
                for (k, q) in qs.iter_mut().enumerate() {
                    *q = ((rng.next() % 255) as i32 - 127) as i8;
                    deq[r * cols + b * 32 + k] = scale * f32::from(*q);
                }
                for k in 0..8 {
                    let mut word = 0u32;
                    for j in 0..4 {
                        word |= u32::from(qs[4 * k + j] as u8) << (8 * j);
                    }
                    w.extend_from_slice(&word.to_le_bytes());
                }
            }
        }
        let xvals: Vec<f32> = (0..rows * cols)
            .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 300.0)
            .collect();
        let xb: Vec<u8> = xvals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bw = vk.buffer(w.len() as u64).unwrap();
        let bx = vk.buffer(xb.len() as u64).unwrap();
        let by = vk.buffer((rows * nrows * 4) as u64).unwrap();
        vk.upload(&bw, &w).unwrap();
        vk.upload(&bx, &xb).unwrap();
        let mut push = Vec::new();
        for v in [rows as u32, nrows as u32, cols as u32] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &pipe,
            &[Bind::all(&bw), Bind::all(&bx), Bind::all(&by)],
            &push,
            [(nrows as u32).div_ceil(64), (rows as u32).div_ceil(64), 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let got = parse(vk.download(&by, (rows * nrows * 4) as u64).unwrap());
        let mut max = 0f32;
        let mut scale = 0f32;
        for t in 0..rows {
            for r in 0..nrows {
                let mut want = 0f32;
                for k in 0..cols {
                    want += xvals[t * cols + k] * deq[r * cols + k];
                }
                let d = (got[t * nrows + r] - want).abs();
                max = max.max(d);
                scale = scale.max(want.abs());
            }
        }
        let rel = max / scale.max(1e-6);
        eprintln!("q8 gemm {rows}x{nrows}x{cols}: rel {rel:.3e}");
        assert!(rel < 1e-4, "q8 gemm {rows}x{nrows}x{cols}: rel {rel:.3e}");
        for b in [bw, bx, by] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(pipe);
}
