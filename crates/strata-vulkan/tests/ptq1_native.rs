//! The native `PTQ1_0` device form (28-byte blocks of 128 trits, as in the file: ADR 0047, "native PTQ1_0"): the few-row int8 matvec
//! (`matvec_ptq1_q8_r<N>`) and the prompt GEMM on the matrix cores (`gemm_ptq1_f16`) against a CPU reference built from
//! `strata_gguf::dequantize_row` on the same blocks.
#![allow(missing_docs)]

use strata_gguf::{GgmlType, dequantize_row, f16_to_f32, f32_to_f16};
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

/// `rows` x `cols` random PTQ1_0 weights as the file stores them (28 bytes per 128: 24 `qs`, 2 `qh`, the f16 scale), and as f32.
fn weights(rng: &mut Rng, rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut dev = Vec::with_capacity(rows * cols / 128 * 28);
    let mut f = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols / 128 {
        let mut blk = [0u8; 28];
        for b in &mut blk[..26] {
            *b = rng.next() as u8;
        }
        let d = 0.05 + 0.1 * rng.unit().abs();
        blk[26..].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut w = [0f32; 128];
        dequantize_row(GgmlType::Ptq1_0, &blk, &mut w).expect("dequantise");
        f.extend(w);
        dev.extend(blk);
    }
    (dev, f)
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

// covers S19-R021 (the native ternary kernels)
#[test]
fn the_native_ptq1_matvec_matches_a_cpu_reference_for_every_row_count() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let mut rng = Rng(5);
    let (n, k) = (256usize, 1280usize);
    let (wdev, wf) = weights(&mut rng, n, k);
    let bw = vk.buffer(wdev.len() as u64).expect("W");
    vk.upload(&bw, &wdev).expect("up W");
    let units = k / 32;
    for rows in 1..=8usize {
        let spv = shader(&format!("matvec_ptq1_q8_r{rows}")).expect("the matvec_ptq1 shader");
        let pipe = vk.pipeline(spv, 4, 8, Some(32)).expect("pipeline");
        // int8 activations with a (scale, sum) pair per 32-value unit, as `quant_q8.comp` writes them
        let xq: Vec<i8> = (0..rows * k).map(|_| (rng.unit() * 127.0) as i8).collect();
        let mut meta = Vec::new();
        let mut scale = vec![0f32; rows * units];
        for u in 0..rows * units {
            let s = 0.01 + 0.04 * rng.unit().abs();
            scale[u] = s;
            let sum: i32 = xq[u * 32..(u + 1) * 32].iter().map(|&v| i32::from(v)).sum();
            meta.extend(s.to_le_bytes());
            meta.extend((sum as f32).to_le_bytes());
        }
        let xb: Vec<u8> = xq.iter().map(|&v| v as u8).collect();
        let bx = vk.buffer(xb.len() as u64).expect("x");
        let bm = vk.buffer(meta.len() as u64).expect("m");
        let by = vk.buffer((rows * n * 4) as u64).expect("y");
        vk.upload(&bx, &xb).expect("up x");
        vk.upload(&bm, &meta).expect("up m");
        let push: Vec<u8> = [n as u32, k as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        vk.time_dispatches(
            &pipe,
            &[&bw, &bx, &bm, &by],
            &push,
            [(n / 32) as u32, 1, 1],
            1,
            None,
        )
        .expect("dispatch");
        let got = floats(&vk.download(&by, (rows * n * 4) as u64).expect("y"));
        let (mut worst, mut top) = (0f64, 0f64);
        for t in 0..rows {
            for r in 0..n {
                let want: f64 = (0..k)
                    .map(|i| {
                        f64::from(wf[r * k + i])
                            * f64::from(xq[t * k + i])
                            * f64::from(scale[t * units + i / 32])
                    })
                    .sum();
                top = top.max(want.abs());
                worst = worst.max((f64::from(got[t * n + r]) - want).abs());
            }
        }
        eprintln!(
            "ptq1 matvec rows {rows}: worst abs {worst:.3e} of {top:.3e} (rel {:.2e})",
            worst / top
        );
        assert!(
            worst / top < 1e-5,
            "rows {rows}: relative error {:.2e}",
            worst / top
        );
        vk.free_pipeline(pipe);
        for b in [bx, bm, by] {
            vk.free_buffer(b);
        }
    }
    vk.free_buffer(bw);
}

#[test]
fn the_native_ptq1_gemm_matches_a_cpu_reference() {
    for (name, bm) in [("gemm_ptq1_f16", 64usize), ("gemm_ptq1_f16_m128", 128)] {
        check_gemm(name, bm);
    }
}

fn check_gemm(name: &str, bm: usize) {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let spv = shader(name).expect("the gemm_ptq1 shader");
    let pipe = vk.pipeline(spv, 3, 12, Some(32)).expect("pipeline");
    let mut rng = Rng(9);
    for (m, n, k) in [
        (128usize, 64usize, 128usize),
        (128, 192, 640),
        (256, 128, 1280),
        (384, 64, 512),
    ] {
        let (wdev, wf) = weights(&mut rng, n, k);
        let x16: Vec<u16> = (0..m * k).map(|_| f32_to_f16(rng.unit())).collect();
        let xf: Vec<f32> = x16.iter().map(|&h| f16_to_f32(h)).collect();
        let bw = vk.buffer(wdev.len() as u64).expect("W");
        let bx = vk.buffer((x16.len() * 2) as u64).expect("X");
        let by = vk.buffer((m * n * 4) as u64).expect("Y");
        vk.upload(&bw, &wdev).expect("up W");
        let xb: Vec<u8> = x16.iter().flat_map(|h| h.to_le_bytes()).collect();
        vk.upload(&bx, &xb).expect("up X");
        let push: Vec<u8> = [m as u32, n as u32, k as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        vk.time_dispatches(
            &pipe,
            &[&bw, &bx, &by],
            &push,
            [(n / 64) as u32, (m / bm) as u32, 1],
            1,
            None,
        )
        .expect("dispatch");
        let got = floats(&vk.download(&by, (m * n * 4) as u64).expect("Y"));
        let (mut worst, mut top) = (0f64, 0f64);
        for t in 0..m {
            for r in 0..n {
                let want: f64 = (0..k)
                    .map(|i| f64::from(xf[t * k + i]) * f64::from(wf[r * k + i]))
                    .sum();
                top = top.max(want.abs());
                worst = worst.max((f64::from(got[t * n + r]) - want).abs());
            }
        }
        eprintln!(
            "{name} {m}x{n}x{k}: worst abs {worst:.3e} of {top:.3e} (rel {:.2e})",
            worst / top
        );
        assert!(
            worst / top < 2e-3,
            "{m}x{n}x{k}: relative error {:.2e}",
            worst / top
        );
        for b in [bw, bx, by] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(pipe);
}

/// Throughput of the two GEMMs on the 27B model's FFN shapes (hand-run): `gemm_pq2x_f16` (36-byte blocks) against `gemm_ptq1_f16` (28-byte).
#[test]
#[ignore = "throughput probe; hand-run"]
fn the_native_gemm_rate_against_the_repacked_one() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    for (name, blk, bm) in [
        ("gemm_pq2x_f16", 36u64, 64u32),
        ("gemm_pq2x_f16_m128", 36, 128),
        ("gemm_ptq1_f16", 28, 64),
        ("gemm_ptq1_f16_m128", 28, 128),
    ] {
        let pipe = vk
            .pipeline(shader(name).expect("shader"), 3, 12, Some(32))
            .expect("pipeline");
        for (m, n, k) in [
            (256u32, 17408u32, 5120u32),
            (256, 5120, 17408),
            (512, 17408, 5120),
        ] {
            let bw = vk
                .buffer(u64::from(n) * u64::from(k) / 128 * blk)
                .expect("W");
            let bx = vk.buffer(u64::from(m) * u64::from(k) * 2).expect("X");
            let by = vk.buffer(u64::from(m) * u64::from(n) * 4).expect("Y");
            let push: Vec<u8> = [m, n, k].iter().flat_map(|v| v.to_le_bytes()).collect();
            let g = [n / 64, m / bm, 1];
            vk.time_dispatches(&pipe, &[&bw, &bx, &by], &push, g, 2, Some(0x3C00_3C00))
                .expect("warm");
            let ns = vk
                .time_dispatches(&pipe, &[&bw, &bx, &by], &push, g, 10, None)
                .expect("time")
                / 10.0;
            let tf = 2.0 * f64::from(m) * f64::from(n) * f64::from(k) / ns / 1e3;
            eprintln!("{name} {m}x{n}x{k}: {:.0} us = {tf:.1} TFLOP/s", ns / 1e3);
            for b in [bw, bx, by] {
                vk.free_buffer(b);
            }
        }
        vk.free_pipeline(pipe);
    }
}
