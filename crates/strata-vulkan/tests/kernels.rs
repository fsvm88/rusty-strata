//! Each ported kernel of the native Vulkan engine (ADR 0047 stage 3) against a CPU reference on the same inputs.
#![allow(missing_docs)]

use strata_vulkan::{Bind, Vulkan, shader};

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Runs the shader `name` over three f32 input/output buffers (a, b, o) and returns `o`.
fn run3(
    vk: &Vulkan,
    name: &str,
    a: &[f32],
    b: &[f32],
    out_len: usize,
    push: &[u8],
    groups: [u32; 3],
) -> Option<Vec<f32>> {
    let spv = shader(name)?;
    let pipe = vk
        .pipeline(spv, 3, push.len() as u32, None)
        .expect("pipeline");
    let ba = vk.buffer((a.len() * 4) as u64).expect("a");
    let bb = vk.buffer((b.len().max(1) * 4) as u64).expect("b");
    let bo = vk.buffer((out_len * 4) as u64).expect("o");
    vk.upload(&ba, &bytes(a)).expect("up a");
    if !b.is_empty() {
        vk.upload(&bb, &bytes(b)).expect("up b");
    }
    let mut rec = vk.record().expect("rec");
    vk.dispatch(
        &mut rec,
        &pipe,
        &[Bind::all(&ba), Bind::all(&bb), Bind::all(&bo)],
        push,
        groups,
    )
    .expect("dispatch");
    vk.finish(&rec).expect("finish");
    vk.submit(&rec).expect("submit");
    let out = floats(&vk.download(&bo, (out_len * 4) as u64).expect("down"));
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    vk.free_buffer(ba);
    vk.free_buffer(bb);
    vk.free_buffer(bo);
    Some(out)
}

fn device() -> Option<Vulkan> {
    let vk = Vulkan::new().ok();
    if vk.is_none() {
        eprintln!("SKIP: no Vulkan device with cooperative matrices");
    }
    vk
}

#[test]
fn rmsnorm_matches_the_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(5);
    for (n, rows) in [(512usize, 1usize), (5120, 3), (1000, 2)] {
        let x: Vec<f32> = (0..n * rows).map(|_| rng.unit() * 4.0).collect();
        let g: Vec<f32> = (0..n).map(|_| 0.5 + rng.unit().abs()).collect();
        let eps = 1e-6f32;
        let Some(got) = run3(
            &vk,
            "rmsnorm",
            &x,
            &g,
            n * rows,
            &pc(&[n as u32, rows as u32, eps.to_bits()]),
            [rows as u32, 1, 1],
        ) else {
            return;
        };
        let mut worst = 0f64;
        for r in 0..rows {
            let row = &x[r * n..(r + 1) * n];
            let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let s = 1.0 / (ss / n as f64 + f64::from(eps)).sqrt();
            for i in 0..n {
                let want = f64::from(row[i]) * s * f64::from(g[i]);
                worst = worst.max((f64::from(got[r * n + i]) - want).abs() / want.abs().max(1e-3));
            }
        }
        eprintln!("rmsnorm n {n} rows {rows}: worst relative {worst:.2e}");
        assert!(worst < 1e-5);
    }
}

/// `strata_engine::hadamard::fwht_blocks`.
fn fwht(x: &mut [f32], block: usize) {
    let scale = 1.0 / (block as f32).sqrt();
    for b in x.chunks_mut(block) {
        let mut len = 1;
        while len < block {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let (a, c) = (b[j], b[j + len]);
                    b[j] = a + c;
                    b[j + len] = a - c;
                }
            }
            len *= 2;
        }
        for v in b.iter_mut() {
            *v *= scale;
        }
    }
}

#[test]
fn hadamard_is_bit_identical_to_the_cpu_butterfly() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(9);
    // (width, block, mode, reorder (hd, nk, rep), rows)
    let cases = [
        (512usize, 128usize, 1u32, None, 1usize),
        (5120, 128, 1, None, 2),
        (6144, 128, 1, Some((128usize, 16usize, 3usize)), 2),
        (1024, 256, 2, None, 3),
        (4096, 4096, 1, None, 1),
    ];
    for (width, block, mode, perm, rows) in cases {
        let signs: Vec<f32> = (0..width)
            .map(|_| if rng.unit() < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let x: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 3.0).collect();
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        let scale = 1.0 / (block as f32).sqrt();
        let push = pc(&[
            width as u32,
            block as u32,
            rows as u32,
            mode,
            hd as u32,
            nk as u32,
            rep as u32,
            scale.to_bits(),
        ]);
        let Some(got) = run3(
            &vk,
            "hadamard",
            &x,
            &signs,
            width * rows,
            &push,
            [(width / block) as u32, rows as u32, 1],
        ) else {
            return;
        };
        for r in 0..rows {
            let mut v = x[r * width..(r + 1) * width].to_vec();
            if mode == 2 {
                fwht(&mut v, block);
                for (a, s) in v.iter_mut().zip(&signs) {
                    *a *= s;
                }
            } else {
                if hd != 0 {
                    let mut o = vec![0f32; width];
                    for rr in 0..rep {
                        for k in 0..nk {
                            o[hd * (rr + rep * k)..][..hd]
                                .copy_from_slice(&v[hd * (k + nk * rr)..][..hd]);
                        }
                    }
                    v = o;
                }
                for (a, s) in v.iter_mut().zip(&signs) {
                    *a *= s;
                }
                fwht(&mut v, block);
            }
            assert!(
                got[r * width..(r + 1) * width]
                    .iter()
                    .zip(&v)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "width {width} block {block} mode {mode} reorder {perm:?} row {r}: not bit-identical"
            );
        }
        eprintln!(
            "hadamard width {width} block {block} mode {mode} reorder {perm:?}: bit-identical"
        );
    }
}

/// The fused decode kernel (`hadamard_q8`: butterfly, then the int8 per-32-unit quantisation in the same workgroup) writes exactly what
/// the `hadamard` kernel followed by `quant_q8` write: the words of `xq` and the (scale, sum) pairs of `xmeta`, bit for bit.
#[test]
fn hadamard_q8_is_bit_identical_to_hadamard_then_quant() {
    let Some(vk) = device() else { return };
    let (Some(spv_h), Some(spv_q), Some(spv_f)) = (
        shader("hadamard"),
        shader("quant_q8"),
        shader("hadamard_q8"),
    ) else {
        return;
    };
    let mut rng = Rng(31);
    // (width, block, reorder (hd, nk, rep), rows)
    let cases = [
        (512usize, 128usize, None, 1usize),
        (5120, 128, None, 1),
        (5120, 128, None, 4),
        (6144, 128, Some((128usize, 16usize, 3usize)), 3),
        (4096, 4096, None, 1),
        (1024, 256, None, 8),
    ];
    for (width, block, perm, rows) in cases {
        let signs: Vec<f32> = (0..width)
            .map(|_| if rng.unit() < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let x: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 3.0).collect();
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        let scale = 1.0 / (block as f32).sqrt();
        let push = pc(&[
            width as u32,
            block as u32,
            rows as u32,
            1,
            hd as u32,
            nk as u32,
            rep as u32,
            scale.to_bits(),
        ]);
        let units = rows * width / 32;
        let up = |data: &[f32]| {
            let b = vk.buffer((data.len() * 4) as u64).expect("buf");
            vk.upload(&b, &bytes(data)).expect("up");
            b
        };
        let bx = up(&x);
        let bs = up(&signs);
        let bh = vk.buffer((width * rows * 4) as u64).expect("h");
        let bxq = vk.buffer((units * 32) as u64).expect("xq");
        let bmeta = vk.buffer((units * 8) as u64).expect("meta");
        let bxq2 = vk.buffer((units * 32) as u64).expect("xq2");
        let bmeta2 = vk.buffer((units * 8) as u64).expect("meta2");
        let by = vk.buffer((width * rows * 4) as u64).expect("y");
        let ph = vk.pipeline(spv_h, 3, 32, None).expect("hadamard");
        let pq = vk.pipeline(spv_q, 3, 4, None).expect("quant");
        let pf = vk.pipeline(spv_f, 5, 32, None).expect("fused");
        let mut rec = vk.record().expect("rec");
        vk.dispatch(
            &mut rec,
            &ph,
            &[Bind::all(&bx), Bind::all(&bs), Bind::all(&bh)],
            &push,
            [(width / block) as u32, rows as u32, 1],
        )
        .expect("d1");
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &pq,
            &[Bind::all(&bh), Bind::all(&bxq), Bind::all(&bmeta)],
            &pc(&[units as u32]),
            [units.div_ceil(64) as u32, 1, 1],
        )
        .expect("d2");
        vk.dispatch(
            &mut rec,
            &pf,
            &[
                Bind::all(&bx),
                Bind::all(&bs),
                Bind::all(&bxq2),
                Bind::all(&bmeta2),
                Bind::all(&by),
            ],
            &push,
            [(width / block) as u32, rows as u32, 1],
        )
        .expect("d3");
        vk.finish(&rec).expect("finish");
        vk.submit(&rec).expect("submit");
        let want_q = vk.download(&bxq, (units * 32) as u64).expect("q");
        let got_q = vk.download(&bxq2, (units * 32) as u64).expect("q2");
        let want_h = vk.download(&bh, (width * rows * 4) as u64).expect("h");
        let got_h = vk.download(&by, (width * rows * 4) as u64).expect("y");
        assert!(
            want_h == got_h,
            "width {width} block {block} rows {rows}: f32 output differs"
        );
        let want_m = vk.download(&bmeta, (units * 8) as u64).expect("m");
        let got_m = vk.download(&bmeta2, (units * 8) as u64).expect("m2");
        let nd = want_q.iter().zip(&got_q).filter(|(a, b)| a != b).count();
        assert!(
            want_q == got_q,
            "width {width} block {block} rows {rows}: {nd} of {} int8 bytes differ",
            want_q.len()
        );
        assert!(
            want_m == got_m,
            "width {width} block {block} rows {rows}: scales or sums differ"
        );
        eprintln!("hadamard_q8 width {width} block {block} rows {rows}: bit-identical");
        vk.free_recorder(rec);
        for p in [ph, pq, pf] {
            vk.free_pipeline(p);
        }
        for b in [bx, bs, bh, bxq, bmeta, bxq2, bmeta2, by] {
            vk.free_buffer(b);
        }
    }
}

/// `rmsnorm_hadamard_q8` (the norm, the butterfly and the int8 quantisation in one dispatch; every workgroup recomputes the row's sum of
/// squares in the norm kernel's own order, workgroup 0 also writes the normed row) against `rmsnorm`, `hadamard` and `quant_q8`.
#[test]
fn rmsnorm_hadamard_q8_is_bit_identical_to_the_three_kernels() {
    let Some(vk) = device() else { return };
    let (Some(spv_n), Some(spv_h), Some(spv_q), Some(spv_f)) = (
        shader("rmsnorm"),
        shader("hadamard"),
        shader("quant_q8"),
        shader("rmsnorm_hadamard_q8"),
    ) else {
        return;
    };
    let mut rng = Rng(77);
    let eps = 1e-6f32;
    let cases = [
        (512usize, 128usize, None, 1usize),
        (5120, 128, None, 1),
        (5120, 128, None, 4),
        (6144, 128, Some((128usize, 16usize, 3usize)), 3),
        (4096, 4096, None, 2),
    ];
    for (width, block, perm, rows) in cases {
        let signs: Vec<f32> = (0..width)
            .map(|_| if rng.unit() < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let g: Vec<f32> = (0..width).map(|_| 0.5 + rng.unit().abs()).collect();
        let x: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 3.0).collect();
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        let scale = 1.0 / (block as f32).sqrt();
        let push_h = pc(&[
            width as u32,
            block as u32,
            rows as u32,
            1,
            hd as u32,
            nk as u32,
            rep as u32,
            scale.to_bits(),
        ]);
        let mut push_f = push_h.clone();
        push_f.extend(eps.to_bits().to_le_bytes());
        let units = rows * width / 32;
        let up = |data: &[f32]| {
            let b = vk.buffer((data.len() * 4) as u64).expect("buf");
            vk.upload(&b, &bytes(data)).expect("up");
            b
        };
        let (bx, bs, bg) = (up(&x), up(&signs), up(&g));
        let new = |n: usize| vk.buffer(n as u64).expect("buf");
        let (bn, bh) = (new(width * rows * 4), new(width * rows * 4));
        let (bxq, bm) = (new(units * 32), new(units * 8));
        let (bxq2, bm2, by, bn2) = (
            new(units * 32),
            new(units * 8),
            new(width * rows * 4),
            new(width * rows * 4),
        );
        let pn = vk.pipeline(spv_n, 3, 12, None).expect("norm");
        let ph = vk.pipeline(spv_h, 3, 32, None).expect("hadamard");
        let pq = vk.pipeline(spv_q, 3, 4, None).expect("quant");
        let pf = vk.pipeline(spv_f, 7, 36, None).expect("fused");
        let mut rec = vk.record().expect("rec");
        let go = |rec: &mut _, p: &_, b: &[Bind<'_>], push: &[u8], gr: [u32; 3]| {
            vk.dispatch(rec, p, b, push, gr).expect("dispatch");
            vk.barrier(rec);
        };
        go(
            &mut rec,
            &pn,
            &[Bind::all(&bx), Bind::all(&bg), Bind::all(&bn)],
            &pc(&[width as u32, rows as u32, eps.to_bits()]),
            [rows as u32, 1, 1],
        );
        go(
            &mut rec,
            &ph,
            &[Bind::all(&bn), Bind::all(&bs), Bind::all(&bh)],
            &push_h,
            [(width / block) as u32, rows as u32, 1],
        );
        go(
            &mut rec,
            &pq,
            &[Bind::all(&bh), Bind::all(&bxq), Bind::all(&bm)],
            &pc(&[units as u32]),
            [units.div_ceil(64) as u32, 1, 1],
        );
        go(
            &mut rec,
            &pf,
            &[
                Bind::all(&bx),
                Bind::all(&bs),
                Bind::all(&bxq2),
                Bind::all(&bm2),
                Bind::all(&by),
                Bind::all(&bg),
                Bind::all(&bn2),
            ],
            &push_f,
            [(width / block) as u32, rows as u32, 1],
        );
        vk.finish(&rec).expect("finish");
        vk.submit(&rec).expect("submit");
        let dl = |b: &_, n: usize| vk.download(b, n as u64).expect("download");
        let what = format!("width {width} block {block} rows {rows}");
        assert!(
            dl(&bxq, units * 32) == dl(&bxq2, units * 32),
            "{what}: int8 words differ"
        );
        assert!(
            dl(&bm, units * 8) == dl(&bm2, units * 8),
            "{what}: scales or sums differ"
        );
        assert!(
            dl(&bh, width * rows * 4) == dl(&by, width * rows * 4),
            "{what}: f32 transform differs"
        );
        assert!(
            dl(&bn, width * rows * 4) == dl(&bn2, width * rows * 4),
            "{what}: normed row differs"
        );
        eprintln!("rmsnorm_hadamard_q8 {what}: bit-identical");
        vk.free_recorder(rec);
        for p in [pn, ph, pq, pf] {
            vk.free_pipeline(p);
        }
        for b in [bx, bs, bg, bn, bh, bxq, bm, bxq2, bm2, by, bn2] {
            vk.free_buffer(b);
        }
    }
}

/// The residual add folded into the norm kernel is what `add` then the norm kernel produce, bit for bit (int8 words, scales, the f32
/// transform, the normed row and the sum itself).
#[test]
fn add_rmsnorm_hadamard_q8_is_bit_identical_to_add_then_the_norm_kernel() {
    let Some(vk) = device() else { return };
    let (Some(spv_a), Some(spv_n), Some(spv_f)) = (
        shader("add"),
        shader("rmsnorm_hadamard_q8"),
        shader("add_rmsnorm_hadamard_q8"),
    ) else {
        return;
    };
    let mut rng = Rng(5);
    let eps = 1e-6f32;
    for (width, block, perm, rows) in [
        (5120usize, 1024usize, None, 1usize),
        (5120, 1024, None, 4),
        (6144, 1024, Some((128usize, 16usize, 3usize)), 2),
        (512, 128, None, 8),
        (4096, 4096, None, 2),
    ] {
        let signs: Vec<f32> = (0..width)
            .map(|_| if rng.unit() < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let g: Vec<f32> = (0..width).map(|_| 0.5 + rng.unit().abs()).collect();
        let a: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 3.0).collect();
        let b: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 2.0).collect();
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        let scale = 1.0 / (block as f32).sqrt();
        let mut push = pc(&[
            width as u32,
            block as u32,
            rows as u32,
            1,
            hd as u32,
            nk as u32,
            rep as u32,
            scale.to_bits(),
        ]);
        push.extend(eps.to_bits().to_le_bytes());
        let units = rows * width / 32;
        let up = |data: &[f32]| {
            let buf = vk.buffer((data.len() * 4) as u64).expect("buf");
            vk.upload(&buf, &bytes(data)).expect("up");
            buf
        };
        let (ba, bb, bs, bg) = (up(&a), up(&b), up(&signs), up(&g));
        let new = |n: usize| vk.buffer(n as u64).expect("buf");
        let n4 = width * rows * 4;
        let (bsum, bxq, bm, by, bn) = (new(n4), new(units * 32), new(units * 8), new(n4), new(n4));
        let (bsum2, bxq2, bm2, by2, bn2) =
            (new(n4), new(units * 32), new(units * 8), new(n4), new(n4));
        let pa = vk.pipeline(spv_a, 3, 4, None).expect("add");
        let pn = vk.pipeline(spv_n, 7, 36, None).expect("norm");
        let pf = vk.pipeline(spv_f, 9, 36, None).expect("fused");
        let mut rec = vk.record().expect("rec");
        let n = width * rows;
        vk.dispatch(
            &mut rec,
            &pa,
            &[Bind::all(&ba), Bind::all(&bb), Bind::all(&bsum)],
            &pc(&[n as u32]),
            [n.div_ceil(64) as u32, 1, 1],
        )
        .expect("add");
        vk.barrier(&mut rec);
        let groups = [(width / block) as u32, rows as u32, 1];
        vk.dispatch(
            &mut rec,
            &pn,
            &[
                Bind::all(&bsum),
                Bind::all(&bs),
                Bind::all(&bxq),
                Bind::all(&bm),
                Bind::all(&by),
                Bind::all(&bg),
                Bind::all(&bn),
            ],
            &push,
            groups,
        )
        .expect("norm");
        vk.dispatch(
            &mut rec,
            &pf,
            &[
                Bind::all(&ba),
                Bind::all(&bs),
                Bind::all(&bxq2),
                Bind::all(&bm2),
                Bind::all(&by2),
                Bind::all(&bg),
                Bind::all(&bn2),
                Bind::all(&bb),
                Bind::all(&bsum2),
            ],
            &push,
            groups,
        )
        .expect("fused");
        vk.finish(&rec).expect("finish");
        vk.submit(&rec).expect("submit");
        let dl = |buf: &_, n: usize| vk.download(buf, n as u64).expect("download");
        let what = format!("width {width} block {block} rows {rows}");
        assert!(
            dl(&bxq, units * 32) == dl(&bxq2, units * 32),
            "{what}: int8"
        );
        assert!(dl(&bm, units * 8) == dl(&bm2, units * 8), "{what}: scales");
        assert!(dl(&by, n4) == dl(&by2, n4), "{what}: transform");
        assert!(dl(&bn, n4) == dl(&bn2, n4), "{what}: normed row");
        assert!(dl(&bsum, n4) == dl(&bsum2, n4), "{what}: sum");
        vk.free_recorder(rec);
        for p in [pa, pn, pf] {
            vk.free_pipeline(p);
        }
        for buf in [
            ba, bb, bs, bg, bsum, bxq, bm, by, bn, bsum2, bxq2, bm2, by2, bn2,
        ] {
            vk.free_buffer(buf);
        }
    }
}

/// `silu_mul` folded into the Hadamard site is `silu_mul` then `hadamard_q8`, bit for bit.
#[test]
fn silu_hadamard_q8_is_bit_identical_to_silu_mul_then_hadamard_q8() {
    let Some(vk) = device() else { return };
    let (Some(spv_s), Some(spv_h), Some(spv_f)) = (
        shader("silu_mul"),
        shader("hadamard_q8"),
        shader("silu_hadamard_q8"),
    ) else {
        return;
    };
    let mut rng = Rng(9);
    for (width, block, rows) in [
        (17408usize, 1024usize, 1usize),
        (17408, 1024, 5),
        (2048, 512, 3),
        (4096, 4096, 2),
    ] {
        let signs: Vec<f32> = (0..width)
            .map(|_| if rng.unit() < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let g: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 4.0).collect();
        let u: Vec<f32> = (0..width * rows).map(|_| rng.unit() * 2.0).collect();
        let scale = 1.0 / (block as f32).sqrt();
        let push = pc(&[
            width as u32,
            block as u32,
            rows as u32,
            1,
            0,
            0,
            0,
            scale.to_bits(),
        ]);
        let n = width * rows;
        let units = n / 32;
        let up = |data: &[f32]| {
            let b = vk.buffer((data.len() * 4) as u64).expect("buf");
            vk.upload(&b, &bytes(data)).expect("up");
            b
        };
        let (bg, bu, bs) = (up(&g), up(&u), up(&signs));
        let new = |n: usize| vk.buffer(n as u64).expect("buf");
        let (bact, bxq, bm, by) = (new(n * 4), new(units * 32), new(units * 8), new(n * 4));
        let (bxq2, bm2, by2) = (new(units * 32), new(units * 8), new(n * 4));
        let ps = vk.pipeline(spv_s, 3, 4, None).expect("silu");
        let ph = vk.pipeline(spv_h, 5, 32, None).expect("hadamard");
        let pf = vk.pipeline(spv_f, 6, 32, None).expect("fused");
        let mut rec = vk.record().expect("rec");
        let groups = [(width / block) as u32, rows as u32, 1];
        vk.dispatch(
            &mut rec,
            &ps,
            &[Bind::all(&bg), Bind::all(&bu), Bind::all(&bact)],
            &pc(&[n as u32]),
            [n.div_ceil(64) as u32, 1, 1],
        )
        .expect("silu");
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &ph,
            &[
                Bind::all(&bact),
                Bind::all(&bs),
                Bind::all(&bxq),
                Bind::all(&bm),
                Bind::all(&by),
            ],
            &push,
            groups,
        )
        .expect("had");
        vk.dispatch(
            &mut rec,
            &pf,
            &[
                Bind::all(&bg),
                Bind::all(&bs),
                Bind::all(&bxq2),
                Bind::all(&bm2),
                Bind::all(&by2),
                Bind::all(&bu),
            ],
            &push,
            groups,
        )
        .expect("fused");
        vk.finish(&rec).expect("finish");
        vk.submit(&rec).expect("submit");
        let dl = |b: &_, n: usize| vk.download(b, n as u64).expect("download");
        let what = format!("width {width} block {block} rows {rows}");
        assert!(
            dl(&bxq, units * 32) == dl(&bxq2, units * 32),
            "{what}: int8"
        );
        assert!(dl(&bm, units * 8) == dl(&bm2, units * 8), "{what}: scales");
        assert!(dl(&by, n * 4) == dl(&by2, n * 4), "{what}: transform");
        vk.free_recorder(rec);
        for p in [ps, ph, pf] {
            vk.free_pipeline(p);
        }
    }
}

#[test]
fn add_and_silu_mul_match_the_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(21);
    let n = 5000usize;
    let a: Vec<f32> = (0..n).map(|_| rng.unit() * 6.0).collect();
    let b: Vec<f32> = (0..n).map(|_| rng.unit() * 2.0).collect();
    let groups = [n.div_ceil(64) as u32, 1, 1];
    let Some(sum) = run3(&vk, "add", &a, &b, n, &pc(&[n as u32]), groups) else {
        return;
    };
    assert!(
        sum.iter()
            .zip(a.iter().zip(&b))
            .all(|(s, (x, y))| s.to_bits() == (x + y).to_bits())
    );
    let Some(act) = run3(&vk, "silu_mul", &a, &b, n, &pc(&[n as u32]), groups) else {
        return;
    };
    let mut worst = 0f64;
    for i in 0..n {
        let x = f64::from(a[i]);
        let want = x / (1.0 + (-x).exp()) * f64::from(b[i]);
        worst = worst.max((f64::from(act[i]) - want).abs() / want.abs().max(1e-3));
    }
    eprintln!("silu_mul worst relative {worst:.2e}");
    assert!(worst < 1e-5);
}

/// `matvec_q4_q8_cols` / `_cols64` (the MTP head's Q4_0 matvec for a block of tokens, weights read once) against `matvec_q4_q8` (one workgroup
/// per token): the per-(row, token) sum runs in the same order, so every output word must be equal.
#[test]
fn the_column_blocked_q4_matvec_is_bit_identical_to_the_one_token_kernel() {
    let Some(vk) = device() else { return };
    let (Some(spv_1), Some(spv_16), Some(spv_64)) = (
        shader("matvec_q4_q8"),
        shader("matvec_q4_q8_cols"),
        shader("matvec_q4_q8_cols64"),
    ) else {
        return;
    };
    let mut rng = Rng(77);
    let word =
        |rng: &mut Rng| ((rng.unit() * 8.0e8) as i64 as u32) ^ ((rng.unit() * 4.0e9) as i64 as u32);
    let (n, k) = (1024usize, 5120usize);
    let nb = k / 32;
    // weights: per block one scale word (a small positive f16 in the low half) and four words of nibbles
    let mut w = Vec::with_capacity(n * nb * 5 * 4);
    for _ in 0..n * nb {
        let exp = 0x2C00 + ((word(&mut rng) & 0x3) << 10);
        let half = exp | (word(&mut rng) & 0x03FF);
        w.extend(half.to_le_bytes());
        for _ in 0..4 {
            w.extend(word(&mut rng).to_le_bytes());
        }
    }
    let bw = vk.buffer(w.len() as u64).expect("w");
    vk.upload(&bw, &w).expect("up w");
    let p1 = vk.pipeline(spv_1, 4, 12, Some(32)).expect("p1");
    let p16 = vk.pipeline(spv_16, 4, 12, Some(32)).expect("p16");
    let p64 = vk.pipeline(spv_64, 4, 12, Some(32)).expect("p64");
    for rows in [1usize, 2, 7, 16, 17, 40, 64] {
        // activations: int8 rows with the (scale, sum) pair per 32-value unit
        let units = rows * nb;
        let xq: Vec<u8> = (0..units * 32)
            .map(|_| (rng.unit() * 127.0) as i8 as u8)
            .collect();
        let mut meta = Vec::with_capacity(units * 8);
        for u in 0..units {
            let sum: i32 = xq[u * 32..(u + 1) * 32]
                .iter()
                .map(|&b| i32::from(b as i8))
                .sum();
            meta.extend((0.01 + rng.unit().abs() * 0.05).to_le_bytes());
            meta.extend((sum as f32).to_le_bytes());
        }
        let bxq = vk.buffer(xq.len() as u64).expect("xq");
        vk.upload(&bxq, &xq).expect("up xq");
        let bm = vk.buffer(meta.len() as u64).expect("m");
        vk.upload(&bm, &meta).expect("up m");
        let out = |name: &str| {
            vk.buffer((rows * n * 4) as u64)
                .unwrap_or_else(|_| panic!("{name}"))
        };
        let (y1, yc) = (out("y1"), out("yc"));
        let push = pc(&[n as u32, k as u32, rows as u32]);
        let mut rec = vk.record().expect("rec");
        let binds = |y| {
            [
                Bind::all(&bw),
                Bind::all(&bxq),
                Bind::all(&bm),
                Bind::all(y),
            ]
        };
        vk.dispatch(
            &mut rec,
            &p1,
            &binds(&y1),
            &push,
            [(n / 8) as u32, rows as u32, 1],
        )
        .expect("d1");
        let (pc_pipe, name) = if rows > 16 {
            (&p64, "cols64")
        } else {
            (&p16, "cols")
        };
        vk.dispatch(
            &mut rec,
            pc_pipe,
            &binds(&yc),
            &push,
            [(n / 8) as u32, 1, 1],
        )
        .expect("d2");
        vk.finish(&rec).expect("finish");
        vk.submit(&rec).expect("submit");
        let want = vk.download(&y1, (rows * n * 4) as u64).expect("y1");
        let got = vk.download(&yc, (rows * n * 4) as u64).expect("yc");
        assert!(want == got, "{name}, {rows} rows: output differs");
        assert!(
            floats(&want).iter().any(|v| *v != 0.0),
            "all-zero output proves nothing"
        );
        eprintln!("matvec_q4_q8 {name} with {rows} rows: bit-identical");
        vk.free_recorder(rec);
        for b in [bxq, bm, y1, yc] {
            vk.free_buffer(b);
        }
    }
    for p in [p1, p16, p64] {
        vk.free_pipeline(p);
    }
    vk.free_buffer(bw);
}
