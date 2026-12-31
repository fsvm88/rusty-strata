//! QSA kernels ported to rust-gpu (`qsa_key`, `qsa_score`, `qsa_rank`) against CPU references on the same inputs.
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
use strata_vulkan::{Bind, Buffer, Vulkan, rust_shader};

fn run(vk: &Vulkan, name: &str, bufs: &[&Buffer], push: &[u8], groups: [u32; 3]) -> Vec<Vec<u8>> {
    let spv = rust_shader(name).unwrap_or_else(|| panic!("rust shader {name}"));
    let pipe = vk
        .pipeline_named(name, spv, bufs.len() as u32, push.len() as u32, None)
        .expect("pipeline");
    let binds: Vec<_> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, &pipe, &binds, push, groups).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let out = bufs
        .iter()
        .map(|b| vk.download(b, b.size()).unwrap())
        .collect();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    out
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what} length");
    let mut worst = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs() / w.abs().max(1e-2);
        worst = worst.max(d);
        assert!(
            d <= tol,
            "{what}[{i}]: got {g}, want {w} (diff {d} > {tol})"
        );
    }
    eprintln!("{what}: worst relative {worst:.2e}");
}

/// CPU reference for `qsa_key`: pool mean, RMS norm with `gain`, partial NEOX rope with `cs`.
fn qsa_key_ref(
    raw: &[f32],
    gain: &[f32],
    cs: &[f32],
    dim: usize,
    ratio: usize,
    block: usize,
    n_rot: usize,
    eps: f32,
) -> Vec<f32> {
    let first = block * ratio;
    let mut pv = vec![0.0f64; dim];
    for (t, slot) in pv.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for i in 0..ratio {
            acc += raw[(first + i) * dim + t] as f64;
        }
        *slot = acc / ratio as f64;
    }
    let ss: f64 = pv.iter().map(|&v| v * v).sum();
    let scale = 1.0 / (ss / dim as f64 + eps as f64).sqrt();
    let n: Vec<f64> = (0..dim).map(|i| (pv[i] * scale) * gain[i] as f64).collect();
    let half = n_rot / 2;
    let mut out = vec![0.0f32; dim];
    for t in 0..dim {
        let v = if t < half {
            n[t] * cs[2 * t] as f64 - n[t + half] * cs[2 * t + 1] as f64
        } else if t < n_rot {
            let i = t - half;
            n[i] * cs[2 * i + 1] as f64 + n[t] * cs[2 * i] as f64
        } else {
            n[t]
        };
        out[t] = v as f32;
    }
    out
}

// covers S19-R110, S19-R113
#[test]
fn qsa_key_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(303);
    let eps = 1e-6f32;
    // (dim, ratio, block, n_rot)
    let shapes = [
        (8usize, 2usize, 0usize, 8usize),
        (16, 2, 1, 6),
        (23, 3, 1, 22),
        (64, 4, 2, 0),
        (128, 2, 1, 64),
        (256, 4, 3, 256),
    ];
    for (dim, ratio, block, n_rot) in shapes {
        let raw = rng.vec((block + 2) * ratio * dim, 2.0);
        let mut gain = rng.vec(dim, 1.0);
        for g in &mut gain {
            *g = 0.5 + g.abs();
        }
        let mut cs = vec![0.0f32; n_rot];
        for i in 0..n_rot / 2 {
            let ang = 0.17 * (i as f32 + 1.0);
            cs[2 * i] = ang.cos();
            cs[2 * i + 1] = ang.sin();
        }
        let braw = buf(&vk, &raw);
        let bgain = buf(&vk, &gain);
        let bcs = buf(&vk, &cs);
        let bpool = vk.buffer(((block + 1) * dim * 4) as u64).unwrap();
        let push = pc(&[
            dim as u32,
            ratio as u32,
            block as u32,
            n_rot as u32,
            eps.to_bits(),
            0,
            0,
            0,
        ]);
        assert_eq!(push.len(), 32);
        let out = run(
            &vk,
            "qsa::qsa_key",
            &[&braw, &bgain, &bcs, &bpool],
            &push,
            [1, 1, 1],
        );
        let got_all = floats(&out[3]);
        let start = block * dim;
        let got = &got_all[start..start + dim];
        let want = qsa_key_ref(&raw, &gain, &cs, dim, ratio, block, n_rot, eps);
        assert_close(got, &want, 1e-4, "qsa::qsa_key");
        for b in [braw, bgain, bcs, bpool] {
            vk.free_buffer(b);
        }
    }
}

/// CPU reference for `qsa_score`: the real CPU `dot_f32` per head, relu, heads summed in order.
fn qsa_score_ref(
    qn: &[f32],
    pooled: &[f32],
    n_blocks: usize,
    n_head: usize,
    dim: usize,
) -> Vec<f32> {
    let mut scores = vec![0.0f32; n_blocks];
    for (b, slot) in scores.iter_mut().enumerate() {
        let key = &pooled[b * dim..(b + 1) * dim];
        let mut sum = 0.0f32;
        for (h, qh) in qn.chunks(dim).take(n_head).enumerate() {
            let s = strata_gguf::vecdot::dot_f32(qh, key).max(0.0);
            sum = if h == 0 { s } else { sum + s };
        }
        *slot = sum;
    }
    scores
}

#[test]
fn qsa_score_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(404);
    // (n_blocks, n_head, dim), covering dims 8/32/64/128, the 8-wide/short tails and a partial scalar tail.
    let shapes = [
        (1usize, 1usize, 8usize),
        (5, 3, 16),
        (4, 2, 23),
        (5, 3, 32),
        (7, 2, 40),
        (65, 2, 64),
        (70, 4, 128),
        (6, 2, 129),
        (130, 2, 256),
    ];
    for (n_blocks, n_head, dim) in shapes {
        let qn = rng.vec(n_head * dim, 1.5);
        let pooled = rng.vec(n_blocks * dim, 1.5);
        let bq = buf(&vk, &qn);
        let bp = buf(&vk, &pooled);
        let bs = vk.buffer((n_blocks * 4) as u64).unwrap();
        let push = pc(&[n_blocks as u32, n_head as u32, dim as u32, 0]);
        assert_eq!(push.len(), 16);
        let groups = [(n_blocks as u32).div_ceil(64), 1, 1];
        let out = run(&vk, "qsa::qsa_score", &[&bq, &bp, &bs], &push, groups);
        let got = floats(&out[2]);
        let want = qsa_score_ref(&qn, &pooled, n_blocks, n_head, dim);
        for (b, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits() || (g == 0.0 && w == 0.0),
                "qsa::qsa_score dim={dim} block={b}: got {g} ({:#010x}), want {w} ({:#010x})",
                g.to_bits(),
                w.to_bits()
            );
        }
        eprintln!("qsa::qsa_score dim={dim} n_head={n_head} n_blocks={n_blocks}: bit-exact");
        for b in [bq, bp, bs] {
            vk.free_buffer(b);
        }
    }
}

/// The rank vector implied by `strata_engine::qsa::selection` (the re-exported reference selection): with ratio 1
/// and one cell per block, `selection(scores, n, 1, k)` is the set of the first `k` blocks of the CPU total order.
fn rank_from_selection(scores: &[f32]) -> Vec<u32> {
    let n = scores.len();
    let mut rank = vec![0u32; n];
    for k in 1..=n {
        for b in strata_engine::qsa::selection(scores, n, 1, k) {
            rank[b] += 1;
        }
    }
    for r in &mut rank {
        *r = (n - *r as usize) as u32;
    }
    rank
}

/// The cell list `strata_engine::qsa::selection` would pick, reconstructed from the ranks.
fn selection_from_rank(rank: &[u32], n_cells: usize, ratio: usize, width: usize) -> Vec<usize> {
    let n_blocks = rank.len();
    let tail_start = n_blocks * ratio;
    let budget = width.saturating_sub(n_cells - tail_start);
    let whole = (budget / ratio).min(n_blocks);
    let rest = budget % ratio;
    let mut cells: Vec<usize> = (tail_start..n_cells).collect();
    for (b, &r) in rank.iter().enumerate() {
        if r < whole as u32 {
            cells.extend(b * ratio..(b + 1) * ratio);
        } else if rest > 0 && r == whole as u32 {
            cells.extend(b * ratio..b * ratio + rest);
        }
    }
    cells.sort_unstable();
    cells
}

#[test]
fn qsa_rank_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(505);
    let mut cases: Vec<Vec<f32>> = vec![
        vec![-0.5],
        vec![2.0; 33],
        vec![0.3, -1.0, 0.3, 0.7, 0.3, 0.0, -1.0],
        vec![
            f32::NAN,
            0.5,
            f32::NAN,
            0.5,
            -0.25,
            0.5,
            0.75,
            -0.25,
            f32::NAN,
            -1.0,
            0.75,
            0.0,
            -0.0,
        ],
        // Signed zeros tie with each other, ordered by lower block index.
        vec![
            0.0,
            -0.0,
            0.0,
            -0.0,
            -1.0,
            1.0,
            -0.0,
            0.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
        ],
        // +inf and finite -inf, with duplicates.
        vec![
            f32::INFINITY,
            5.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            0.5,
            f32::NEG_INFINITY,
            -1.0e30,
        ],
        // Mixed NaN and finite -inf: every finite -inf must precede every NaN regardless of index.
        vec![
            f32::NAN,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::NEG_INFINITY,
            0.0,
            1.0,
            f32::NAN,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::INFINITY,
        ],
        vec![f32::NAN; 13],
        vec![f32::NAN, f32::NEG_INFINITY],
        vec![f32::NEG_INFINITY, f32::NAN],
    ];
    // Larger blocks with quantised scores so ties occur, plus NaNs/-inf/inf/signed zeros at fixed places.
    for &n in &[64usize, 130, 200, 512, 513] {
        let mut v: Vec<f32> = (0..n).map(|_| (rng.unit() * 4.0).round() / 8.0).collect();
        v[n / 5] = f32::NAN;
        v[n / 2] = f32::NAN;
        v[n / 3] = f32::NEG_INFINITY;
        v[n / 4] = f32::INFINITY;
        v[n - 2] = -0.0;
        v[n - 1] = 1.0;
        v[0] = 1.0;
        if n >= 512 {
            v[511] = f32::NAN;
            v[257] = f32::NEG_INFINITY;
        }
        cases.push(v);
    }
    for scores in cases {
        let n_blocks = scores.len();
        let bs = buf(&vk, &scores);
        let br = vk.buffer((n_blocks * 4) as u64).unwrap();
        let push = pc(&[n_blocks as u32, 0, 0, 0]);
        assert_eq!(push.len(), 16);
        let groups = [(n_blocks as u32).div_ceil(64), 1, 1];
        let out = run(&vk, "qsa::qsa_rank", &[&bs, &br], &push, groups);
        let got = u32s(&out[1]);
        let want = rank_from_selection(&scores);
        assert_eq!(got, want, "qsa::qsa_rank n_blocks={n_blocks}");
        // The ranks reproduce the reference cell selection at ratio 4 with a partial tail.
        let ratio = 4usize;
        let tail = n_blocks % ratio;
        let n_cells = n_blocks * ratio + tail;
        for width in [
            0,
            tail,
            tail + 1,
            tail + ratio,
            tail + ratio + 1,
            n_cells,
            n_cells + 1,
        ] {
            let cells = selection_from_rank(&got, n_cells, ratio, width);
            let want = strata_engine::qsa::selection(&scores, n_cells, ratio, width);
            assert_eq!(
                cells, want,
                "qsa::qsa_rank selection n_blocks={n_blocks} width={width}"
            );
        }
        vk.free_buffer(bs);
        vk.free_buffer(br);
    }
}
