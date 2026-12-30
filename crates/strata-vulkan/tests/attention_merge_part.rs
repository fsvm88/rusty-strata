//! `attention_merge_part` (GLSL) against `attention::attention_merge` (rust-gpu): same results within floating-point
//! tolerance for every split count from 1 to 64 and two head dimensions. The GLSL `exp_ggml` follows the rust
//! `mul_add` chain with `precise` rounding; GPU division (`OpFDiv`) and rust-gpu's contraction of the plain `acc +=`
//! / `l +=` add-multiply pairs still allow a few ULPs of drift, so this checks a tight relative bound rather than
//! bit equality.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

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
}

#[test]
fn attention_merge_part_matches_rust_merge() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(pgl), Some(prs)) = (
        shader("attention_merge_part"),
        rust_shader("attention::attention_merge"),
    ) else {
        return;
    };
    let gl = vk.pipeline(pgl, 2, 16, Some(32)).unwrap();
    let rs = vk
        .pipeline_named("attention::attention_merge", prs, 2, 16, None)
        .unwrap();
    let mut rng = Rng(0x51a7_0011);
    let mut worst = 0f32;
    for (nh, hd, splits) in [(2usize, 256usize, 1usize), (3, 256, 2), (2, 128, 7)] {
        let part: Vec<f32> = (0..nh * splits * (hd + 2))
            .map(|_| (rng.next() % 4001) as f32 / 200.0 - 10.0)
            .collect();
        let raw: Vec<u8> = part.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bp = vk.buffer(raw.len() as u64).unwrap();
        vk.upload(&bp, &raw).unwrap();
        let bg = vk.buffer((nh * hd * 4) as u64).unwrap();
        let br = vk.buffer((nh * hd * 4) as u64).unwrap();
        let mut push = Vec::new();
        for v in [nh as u32, hd as u32, splits as u32, 0u32] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &gl,
            &[Bind::all(&bp), Bind::all(&bg)],
            &push,
            [nh as u32, 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &rs,
            &[Bind::all(&bp), Bind::all(&br)],
            &push,
            [nh as u32, 1, 1],
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let a = vk.download(&bg, (nh * hd * 4) as u64).unwrap();
        let b = vk.download(&br, (nh * hd * 4) as u64).unwrap();
        for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            let fa = f32::from_le_bytes(*ca);
            let fb = f32::from_le_bytes(*cb);
            let err = (fa - fb).abs() / (1.0 + fb.abs());
            worst = worst.max(err);
            assert!(
                err < 1e-5,
                "nh {nh} hd {hd} splits {splits}: {fa} vs {fb} (err {err:e})"
            );
        }
        for buf in [bp, bg, br] {
            vk.free_buffer(buf);
        }
    }
    for splits in 3..=64usize {
        let (nh, hd) = (3usize, 256usize);
        let part: Vec<f32> = (0..nh * splits * (hd + 2))
            .map(|_| (rng.next() % 4001) as f32 / 200.0 - 10.0)
            .collect();
        let raw: Vec<u8> = part.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bp = vk.buffer(raw.len() as u64).unwrap();
        vk.upload(&bp, &raw).unwrap();
        let bg = vk.buffer((nh * hd * 4) as u64).unwrap();
        let br = vk.buffer((nh * hd * 4) as u64).unwrap();
        let mut push = Vec::new();
        for v in [nh as u32, hd as u32, splits as u32, 0u32] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &gl,
            &[Bind::all(&bp), Bind::all(&bg)],
            &push,
            [nh as u32, 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &rs,
            &[Bind::all(&bp), Bind::all(&br)],
            &push,
            [nh as u32, 1, 1],
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let a = vk.download(&bg, (nh * hd * 4) as u64).unwrap();
        let b = vk.download(&br, (nh * hd * 4) as u64).unwrap();
        for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            let fa = f32::from_le_bytes(*ca);
            let fb = f32::from_le_bytes(*cb);
            let err = (fa - fb).abs() / (1.0 + fb.abs());
            worst = worst.max(err);
            assert!(err < 1e-5, "splits {splits}: {fa} vs {fb} (err {err:e})");
        }
        for buf in [bp, bg, br] {
            vk.free_buffer(buf);
        }
    }
    eprintln!("attention_merge_part worst relative error {worst:e}");
    vk.free_pipeline(gl);
    vk.free_pipeline(rs);
}
