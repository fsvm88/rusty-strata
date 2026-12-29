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
            let mut scales = Vec::with_capacity(nb);
            let mut row_words = Vec::with_capacity(nb * 32);
            for b in 0..nb {
                let scale = 0.002 + 0.01 * (rng.next() % 1000) as f32 / 1000.0;
                scales.push(scale);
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
                    row_words.extend_from_slice(&word.to_le_bytes());
                }
            }
            for scale in scales {
                w.extend_from_slice(&scale.to_bits().to_le_bytes());
            }
            w.extend_from_slice(&row_words);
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

#[test]
fn q8_coop_gemm_matches_f16_rounded_reference() {
    let Ok(vk) = Vulkan::new() else { return };
    let Some(ps) = shader("gemm_q8_0_coop") else {
        return;
    };
    let pipe = vk.pipeline(ps, 3, 12, Some(32)).unwrap();
    let mut rng = Rng(0x0860_0002);
    for (rows, nrows, cols) in [(64usize, 64usize, 256usize), (96, 128, 512), (128, 64, 256)] {
        let nb = cols / 32;
        let mut w = Vec::new();
        let mut wscale = vec![0f32; nrows * nb];
        let mut wq = vec![0i8; nrows * cols];
        for r in 0..nrows {
            let mut scales = Vec::with_capacity(nb);
            let mut row_words = Vec::with_capacity(nb * 32);
            for b in 0..nb {
                let raw = 0.05 + 0.2 * (rng.next() % 1000) as f32 / 1000.0;
                let scale = strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(raw));
                wscale[r * nb + b] = scale;
                scales.push(scale);
                let mut qs = [0i8; 32];
                for (k, q) in qs.iter_mut().enumerate() {
                    *q = ((rng.next() % 255) as i32 - 127) as i8;
                    wq[r * cols + b * 32 + k] = *q;
                }
                for k in 0..8 {
                    let mut word = 0u32;
                    for j in 0..4 {
                        word |= u32::from(qs[4 * k + j] as u8) << (8 * j);
                    }
                    row_words.extend_from_slice(&word.to_le_bytes());
                }
            }
            for scale in scales {
                w.extend_from_slice(&scale.to_bits().to_le_bytes());
            }
            w.extend_from_slice(&row_words);
        }
        let mut xf16 = Vec::new();
        let mut xd = Vec::new();
        let mut xq = vec![0i8; rows * cols];
        for t in 0..rows {
            for b in 0..nb {
                let raw = 0.01 + 0.05 * (rng.next() % 1000) as f32 / 1000.0;
                let scale = strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(raw));
                xd.push(scale);
                let mut qs = [0i8; 32];
                for (k, q) in qs.iter_mut().enumerate() {
                    *q = ((rng.next() % 255) as i32 - 127) as i8;
                    xq[t * cols + b * 32 + k] = *q;
                }
                for q in qs {
                    xf16.extend_from_slice(
                        &strata_gguf::f32_to_f16(scale * f32::from(q)).to_le_bytes(),
                    );
                }
            }
        }
        let padded = rows.div_ceil(128) * 128;
        xf16.resize(padded * cols * 2, 0);
        let bw = vk.buffer(w.len() as u64).unwrap();
        let bxf = vk.buffer(xf16.len() as u64).unwrap();
        let by = vk.buffer((padded * nrows * 4) as u64).unwrap();
        vk.upload(&bw, &w).unwrap();
        vk.upload(&bxf, &xf16).unwrap();
        let mut push = Vec::new();
        for v in [rows as u32, nrows as u32, cols as u32] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &pipe,
            &[Bind::all(&bw), Bind::all(&bxf), Bind::all(&by)],
            &push,
            [(nrows as u32).div_ceil(64), (rows as u32).div_ceil(128), 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let got = parse(vk.download(&by, (padded * nrows * 4) as u64).unwrap());
        let mut max = 0f32;
        let mut scale = 0f32;
        for t in 0..rows {
            for r in 0..nrows {
                let mut want = 0f32;
                let xb = t * nb;
                let wb = r * nb;
                for b in 0..nb {
                    let xv = xd[xb + b];
                    let wv = wscale[wb + b];
                    for k in 0..32 {
                        let x = strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(
                            xv * f32::from(xq[t * cols + b * 32 + k]),
                        ));
                        let wgt = strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(
                            wv * f32::from(wq[r * cols + b * 32 + k]),
                        ));
                        want += x * wgt;
                    }
                }
                let d = (got[t * nrows + r] - want).abs();
                max = max.max(d);
                scale = scale.max(want.abs());
            }
        }
        let rel = max / scale.max(1e-6);
        eprintln!("q8 coop gemm {rows}x{nrows}x{cols}: rel {rel:.3e}");
        assert!(
            rel < 5e-4,
            "q8 coop gemm {rows}x{nrows}x{cols}: rel {rel:.3e}"
        );
        for b in [bw, bxf, by] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(pipe);
}

#[test]
fn f32_coop_gemm_matches_f16_rounded_reference() {
    let Ok(vk) = Vulkan::new() else { return };
    let Some(ps) = shader("gemm_f32_coop") else {
        return;
    };
    let pipe = vk.pipeline(ps, 3, 12, Some(32)).unwrap();
    let mut rng = Rng(0x0860_0004);
    let to_f16 = |v: f32| strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(v));
    for (rows, nrows, cols) in [(70usize, 64usize, 128usize), (129, 128, 256), (130, 64, 64)] {
        let wvals: Vec<f32> = (0..nrows * cols)
            .map(|_| to_f16(rng.next() as f32 * 1e-9 - 2.0))
            .collect();
        let xvals: Vec<f32> = (0..rows * cols)
            .map(|_| to_f16(rng.next() as f32 * 1e-9 - 2.0))
            .collect();
        let wb: Vec<u8> = wvals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xb: Vec<u8> = xvals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bw = vk.buffer(wb.len() as u64).unwrap();
        let bx = vk.buffer(xb.len() as u64).unwrap();
        let padded = rows.div_ceil(128) * 128;
        let by = vk.buffer((padded * nrows * 4) as u64).unwrap();
        vk.upload(&bw, &wb).unwrap();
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
            [(nrows as u32).div_ceil(64), (rows as u32).div_ceil(128), 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let got = parse(vk.download(&by, (padded * nrows * 4) as u64).unwrap());
        let mut max = 0f32;
        let mut scale = 0f32;
        for t in 0..rows {
            for r in 0..nrows {
                let mut want = 0f32;
                for k in 0..cols {
                    want += xvals[t * cols + k] * wvals[r * cols + k];
                }
                let d = (got[t * nrows + r] - want).abs();
                max = max.max(d);
                scale = scale.max(want.abs());
            }
        }
        let rel = max / scale.max(1e-6);
        eprintln!("f32 coop gemm {rows}x{nrows}x{cols}: rel {rel:.3e}");
        assert!(
            rel < 1e-4,
            "f32 coop gemm {rows}x{nrows}x{cols}: rel {rel:.3e}"
        );
        for b in [bw, bx, by] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(pipe);
}

#[test]
fn f32_tile_gemm_matches_scalar_for_partial_tiles() {
    let Ok(vk) = Vulkan::new() else { return };
    let Some(ps) = shader("gemm_f32_tile") else {
        return;
    };
    let pipe = vk.pipeline(ps, 3, 12, None).unwrap();
    let mut rng = Rng(0x0860_0003);
    for (rows, nrows, cols) in [(70usize, 69usize, 96usize), (33, 80, 128), (64, 256, 512)] {
        let wvals: Vec<f32> = (0..nrows * cols)
            .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 500.0)
            .collect();
        let xvals: Vec<f32> = (0..rows * cols)
            .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 300.0)
            .collect();
        let wb: Vec<u8> = wvals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xb: Vec<u8> = xvals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bw = vk.buffer(wb.len() as u64).unwrap();
        let bx = vk.buffer(xb.len() as u64).unwrap();
        let by = vk.buffer((rows * nrows * 4) as u64).unwrap();
        vk.upload(&bw, &wb).unwrap();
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
                    want += xvals[t * cols + k] * wvals[r * cols + k];
                }
                let d = (got[t * nrows + r] - want).abs();
                max = max.max(d);
                scale = scale.max(want.abs());
            }
        }
        let rel = max / scale.max(1e-6);
        eprintln!("f32 tile gemm {rows}x{nrows}x{cols}: rel {rel:.3e}");
        assert!(
            rel < 1e-5,
            "f32 tile gemm {rows}x{nrows}x{cols}: rel {rel:.3e}"
        );
        for b in [bw, bx, by] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(pipe);
}
