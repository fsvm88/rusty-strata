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
        let mut go = |rec: &mut _, p: &_, b: &[Bind<'_>], push: &[u8], gr: [u32; 3]| {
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
