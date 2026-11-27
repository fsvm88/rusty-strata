//! The prompt GEMM of the 2-bit Bonsai weights on the matrix cores (`gemm_pq2x_f16.comp`, ADR 0047 stage 2) against a CPU reference on the
//! same inputs (the f16 activations, the weights unpacked from the device layout), and its throughput. The throughput test is hand-run.
#![allow(missing_docs)]

use strata_gguf::pq2x::{PQ2X_BYTES, pack_block, unpack_block};
use strata_gguf::{f16_to_f32, f32_to_f16};
use strata_vulkan::{Vulkan, shader};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// `rows` x `cols` random weights in the device layout, and the same weights as f32.
fn weights(rng: &mut Rng, rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut dev = Vec::with_capacity(rows * cols / 128 * PQ2X_BYTES);
    let mut f = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols / 128 {
        let mut src = vec![0u8; 34];
        let d = 0.05 + 0.1 * rng.unit().abs();
        src[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for b in &mut src[2..] {
            *b = rng.next() as u8;
        }
        let mut blk = [0u8; PQ2X_BYTES];
        pack_block(&mut blk, &[(&src, 0)]);
        f.extend(unpack_block(&blk));
        dev.extend(blk);
    }
    (dev, f)
}

/// (kernel name, tokens per workgroup tile, threads): the 64-token kernel and the 128-token one.
const KERNELS: [(&str, usize); 2] = [("gemm_pq2x_f16", 64), ("gemm_pq2x_f16_m128", 128)];

fn open(name: &str) -> Option<(Vulkan, &'static [u8])> {
    let vk = Vulkan::new().ok()?;
    let spv = shader(name)?;
    Some((vk, spv))
}

// covers S19-R021 (the matrix-core GEMM of the 2-bit weights)
#[test]
fn the_pq2x_gemm_matches_a_cpu_reference() {
    for (name, bm) in KERNELS {
        check_kernel(name, bm);
    }
}

fn check_kernel(name: &str, bm: usize) {
    let Some((vk, spv)) = open(name) else {
        eprintln!("SKIP: no Vulkan device with cooperative matrices (or no glslc at build time)");
        return;
    };
    let pipe = vk.pipeline(spv, 3, 12, Some(32)).expect("pipeline");
    let mut rng = Rng(11);
    for (m, n, k) in [
        (128usize, 64usize, 128usize),
        (128, 192, 640),
        (256, 128, 1280),
        (384, 64, 512),
    ] {
        if m % bm != 0 {
            continue;
        }
        let (wdev, wf) = weights(&mut rng, n, k);
        let x16: Vec<u16> = (0..m * k).map(|_| f32_to_f16(rng.unit())).collect();
        let xf: Vec<f32> = x16.iter().map(|&h| f16_to_f32(h)).collect();
        let bw = vk.buffer(wdev.len() as u64).expect("W");
        let bx = vk.buffer((x16.len() * 2) as u64).expect("X");
        let by = vk.buffer((m * n * 4) as u64).expect("Y");
        vk.upload(&bw, &wdev).expect("upload W");
        let xb: Vec<u8> = x16.iter().flat_map(|h| h.to_le_bytes()).collect();
        vk.upload(&bx, &xb).expect("upload X");
        let mut pc = Vec::new();
        for v in [m as u32, n as u32, k as u32] {
            pc.extend(v.to_le_bytes());
        }
        vk.time_dispatches(
            &pipe,
            &[&bw, &bx, &by],
            &pc,
            [(n / 64) as u32, (m / bm) as u32, 1],
            1,
            None,
        )
        .expect("dispatch");
        let yb = vk.download(&by, (m * n * 4) as u64).expect("download");
        let got: Vec<f32> = yb
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut worst = 0f64;
        let mut scale = 0f64;
        for t in 0..m {
            for r in 0..n {
                let want: f64 = (0..k)
                    .map(|i| f64::from(xf[t * k + i]) * f64::from(wf[r * k + i]))
                    .sum();
                scale = scale.max(want.abs());
                worst = worst.max((f64::from(got[t * n + r]) - want).abs());
            }
        }
        eprintln!(
            "{name} {m}x{n}x{k}: worst abs error {worst:.3e} of scale {scale:.3e} (rel {:.2e})",
            worst / scale
        );
        assert!(
            worst / scale < 2e-3,
            "{m}x{n}x{k}: relative error {:.2e}",
            worst / scale
        );
        vk.free_buffer(bw);
        vk.free_buffer(bx);
        vk.free_buffer(by);
    }
    vk.free_pipeline(pipe);
}

#[test]
#[ignore = "throughput probe; hand-run"]
fn the_pq2x_gemm_rate() {
    for (name, bm) in KERNELS {
        rate_kernel(name, bm);
    }
}

fn rate_kernel(name: &str, bm: usize) {
    let Some((vk, spv)) = open(name) else {
        eprintln!("SKIP: no Vulkan device with cooperative matrices (or no glslc at build time)");
        return;
    };
    let pipe = vk.pipeline(spv, 3, 12, Some(32)).expect("pipeline");
    // the 27B model's matrices of one layer: gate/up (17408 x 5120), down (5120 x 17408), a prompt chunk of 256 and 512 tokens
    for (m, n, k) in [
        (256u32, 17408u32, 5120u32),
        (256, 5120, 17408),
        (512, 17408, 5120),
        (512, 5120, 17408),
    ] {
        let bw = vk
            .buffer(u64::from(n) * u64::from(k) / 128 * 36)
            .expect("W");
        let bx = vk.buffer(u64::from(m) * u64::from(k) * 2).expect("X");
        let by = vk.buffer(u64::from(m) * u64::from(n) * 4).expect("Y");
        let mut pc = Vec::new();
        for v in [m, n, k] {
            pc.extend(v.to_le_bytes());
        }
        let g = [n / 64, m / bm as u32, 1];
        // 0x0101_0101: codes of 0 and 1 (the weight values), activations of a tiny f16
        let _ = vk
            .time_dispatches(&pipe, &[&bw, &bx, &by], &pc, g, 2, Some(0x5555_5555))
            .expect("warm");
        let iters = 10;
        let ns = vk
            .time_dispatches(&pipe, &[&bw, &bx, &by], &pc, g, iters, Some(0x5555_5555))
            .expect("run");
        let per = ns / f64::from(iters);
        let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
        eprintln!(
            "{name} {m}x{n}x{k}: {:.3} ms, {:.1} TFLOP/s",
            per / 1e6,
            flops / per / 1e3
        );
        vk.free_buffer(bw);
        vk.free_buffer(bx);
        vk.free_buffer(by);
    }
    vk.free_pipeline(pipe);
}
