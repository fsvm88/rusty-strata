//! `attention_cells` rust-gpu kernel: identical to `attention_decode` on dense cell lists and matching a CPU
//! reference on arbitrary ascending selected cell lists with gaps.
#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::if_same_then_else,
    clippy::chunks_exact_to_as_chunks,
    clippy::excessive_precision,
    clippy::single_element_loop
)]
mod common;
use common::{Rng, buf, device, floats, pc};
use strata_vulkan::{Bind, Buffer, Pipeline, Vulkan, rust_shader};

fn run_with(
    vk: &Vulkan,
    pipe: &Pipeline,
    bufs: &[&Buffer],
    push: &[u8],
    groups: [u32; 3],
) -> Vec<Vec<f32>> {
    let binds: Vec<_> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, pipe, &binds, push, groups).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let out = bufs
        .iter()
        .map(|b| floats(&vk.download(b, b.size()).unwrap()))
        .collect();
    vk.free_recorder(rec);
    out
}

/// Dense `attention_decode` (ratio 0) reference launch.
fn run_decode(
    vk: &Vulkan,
    pipe: &Pipeline,
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    n_cells: usize,
    max_ctx: usize,
    scale: f32,
) -> Vec<f32> {
    let bq = buf(vk, q);
    let bk = buf(vk, kc);
    let bv = buf(vk, vc);
    let bsc = vk.buffer((nh * max_ctx * 4) as u64).unwrap();
    let bout = vk.buffer((nh * hd * 4) as u64).unwrap();
    let brank = vk.buffer(4).unwrap();
    vk.upload(&brank, &[0, 0, 0, 0]).unwrap();
    let mut push = Vec::new();
    for w in [nh as u32, nkv as u32, hd as u32, max_ctx as u32] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    push.extend_from_slice(&scale.to_le_bytes());
    for w in [
        0u32,
        0,
        0,
        n_cells as u32,
        (n_cells - 1) as u32,
        n_cells as u32,
        0,
    ] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    assert_eq!(push.len(), 48);
    let out = run_with(
        vk,
        pipe,
        &[&bq, &bk, &bv, &bsc, &bout, &brank],
        &push,
        [nh as u32, 1, 1],
    );
    let res = out[4].clone();
    for b in [bq, bk, bv, bsc, bout, brank] {
        vk.free_buffer(b);
    }
    res
}

fn run_cells(
    vk: &Vulkan,
    pipe: &Pipeline,
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    max_ctx: usize,
    cells: &[u32],
    scale: f32,
) -> Vec<f32> {
    let bq = buf(vk, q);
    let bk = buf(vk, kc);
    let bv = buf(vk, vc);
    let bsc = vk.buffer((nh * max_ctx * 4) as u64).unwrap();
    let bout = vk.buffer((nh * hd * 4) as u64).unwrap();
    let cells_u8: Vec<u8> = cells.iter().flat_map(|c| c.to_le_bytes()).collect();
    let bcells = vk.buffer((cells.len().max(1) * 4) as u64).unwrap();
    vk.upload(&bcells, &cells_u8).unwrap();
    let push = pc(&[
        nh as u32,
        nkv as u32,
        hd as u32,
        max_ctx as u32,
        cells.len() as u32,
        scale.to_bits(),
    ]);
    assert_eq!(push.len(), 24);
    let out = run_with(
        vk,
        pipe,
        &[&bq, &bk, &bv, &bsc, &bout, &bcells],
        &push,
        [nh as u32, 1, 1],
    );
    let res = out[4].clone();
    for b in [bq, bk, bv, bsc, bout, bcells] {
        vk.free_buffer(b);
    }
    res
}

/// CPU reference over an explicit ascending cell list: f64 accumulation after the GPU's f32 score/scale, as the
/// existing attention test's reference.
fn cpu_cells(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    cells: &[u32],
    scale: f32,
) -> Vec<f32> {
    let group = nh / nkv;
    let mut out = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let mut scores = Vec::with_capacity(cells.len());
        let mut mx = -3.0e38f32;
        for &c in cells {
            let base = c as usize * nkv * hd + kvh * hd;
            let mut dot = 0.0f64;
            for d in 0..hd {
                dot += q[h * hd + d] as f64 * kc[base + d] as f64;
            }
            let s = dot as f32 * scale;
            scores.push(s);
            mx = mx.max(s);
        }
        let mut exps = Vec::with_capacity(cells.len());
        let mut sum = 0.0f64;
        for &s in &scores {
            let e = ((s - mx) as f64).exp();
            exps.push(e);
            sum += e;
        }
        for d in 0..hd {
            let mut acc = 0.0f64;
            for (i, &c) in cells.iter().enumerate() {
                let base = c as usize * nkv * hd + kvh * hd;
                acc += exps[i] * vc[base + d] as f64;
            }
            out[h * hd + d] = (acc / sum) as f32;
        }
    }
    out
}

#[test]
fn attention_cells_matches_decode_on_dense_lists() {
    let Some(vk) = device() else { return };
    let spv = rust_shader("attention_cells::attention_cells").expect("rust shader attention_cells");
    let pipe = vk
        .pipeline_named("attention_cells::attention_cells", spv, 6, 24, None)
        .expect("pipeline");
    let spv_dec = rust_shader("attention::attention_decode").expect("rust shader attention_decode");
    let pipe_dec = vk
        .pipeline_named("attention::attention_decode", spv_dec, 6, 48, None)
        .expect("pipeline");
    let mut rng = Rng(0x04a7_7e10);
    for (nh, nkv, hd, n_cells) in [
        (4usize, 2usize, 64usize, 11usize),
        (8, 2, 256, 7),
        (16, 2, 256, 64),
        (16, 2, 256, 33),
    ] {
        let scale = 1.0 / (hd as f32).sqrt();
        let q = rng.vec(nh * hd, 1.0);
        let kc = rng.vec(n_cells * nkv * hd, 1.0);
        let vc = rng.vec(n_cells * nkv * hd, 1.0);
        let dense: Vec<u32> = (0..n_cells as u32).collect();
        let max_ctx = n_cells;
        let want = run_decode(
            &vk, &pipe_dec, &q, &kc, &vc, nh, nkv, hd, n_cells, max_ctx, scale,
        );
        let got = run_cells(
            &vk, &pipe, &q, &kc, &vc, nh, nkv, hd, max_ctx, &dense, scale,
        );
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits(),
                "dense ({nh},{nkv},{hd},{n_cells}) out[{i}]: got {g} ({:#010x}) want {w} ({:#010x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }
    vk.free_pipeline(pipe);
    vk.free_pipeline(pipe_dec);
}

#[test]
fn attention_cells_matches_cpu_on_gapped_lists() {
    let Some(vk) = device() else { return };
    let spv = rust_shader("attention_cells::attention_cells").expect("rust shader attention_cells");
    let pipe = vk
        .pipeline_named("attention_cells::attention_cells", spv, 6, 24, None)
        .expect("pipeline");
    let mut rng = Rng(0x9a17_c311);
    // (nh, nkv, hd, n_cells, cells)
    let cases: [(usize, usize, usize, usize, Vec<u32>); 5] = [
        (4, 2, 64, 3, vec![0]),
        (8, 2, 256, 9, vec![1, 4, 8]),
        (
            16,
            2,
            256,
            97,
            (0..97u32)
                .filter(|j| j % 3 == 0 || *j == 1 || *j == 5 || *j == 96)
                .collect(),
        ),
        (
            4,
            2,
            64,
            40,
            (0..40u32)
                .filter(|j| *j % 5 == 0 || (*j > 20 && *j % 5 == 2) || *j == 39)
                .collect(),
        ),
        (
            16,
            2,
            256,
            73,
            (0..73u32).filter(|j| (j * 7 + 3) % 5 < 2).collect(),
        ),
    ];
    for (nh, nkv, hd, n_cells, cells) in cases {
        assert!(cells.windows(2).all(|w| w[0] < w[1]));
        let scale = 1.0 / (hd as f32).sqrt();
        let q = rng.vec(nh * hd, 1.0);
        let kc = rng.vec(n_cells * nkv * hd, 1.0);
        let vc = rng.vec(n_cells * nkv * hd, 1.0);
        // Use a scratch stride larger than n_cells to exercise the max_ctx stride independently.
        let max_ctx = n_cells + 3;
        let want = cpu_cells(&q, &kc, &vc, nh, nkv, hd, &cells, scale);
        let got = run_cells(
            &vk, &pipe, &q, &kc, &vc, nh, nkv, hd, max_ctx, &cells, scale,
        );
        assert_eq!(got.len(), want.len());
        let mut worst = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let d = (g - w).abs();
            worst = worst.max(d);
            assert!(
                d <= 1e-4,
                "gapped ({nh},{nkv},{hd},{n_cells}) n_sel={} out[{i}]: got {g} want {w} (diff {d})",
                cells.len()
            );
        }
        eprintln!(
            "attention_cells ({nh},{nkv},{hd},{n_cells}) n_sel={}: worst abs {worst:.2e}",
            cells.len()
        );
    }
    vk.free_pipeline(pipe);
}
