//! The fast-mode split-KV attention (`k_attn_split_part` / `k_attn_tile_part` + merge) against an f64 host reference: decode (one row),
//! token chunks (the tiled kernel), a sliding window with sinks and the sigmoid output gate, for several head layouts. The kernels engage
//! from 384 cells; below that the older kernels run (tested elsewhere). Skips without a device.
#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

use strata_hip::{Hip, KvSide};

#[path = "common/mod.rs"]
mod hip_common;
use hip_common::worst;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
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

// covers S24-R031: single-token decode in Bonsai attention mode (the flash-decoding kernel: all query heads of a KV head per cache read, a
// sweep of several 256-cell chunks per workgroup beyond about 32k cells) against the host reference, in every cache format
#[test]
fn the_flash_decoding_kernel_matches_the_reference_in_every_cache_format() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    hip.set_attn_matrix_core_rows(1);
    let mut rng = Rng(23);
    // (heads, kv heads, head size, cells): Bonsai 2.5's own shape at a short and a long context (a sweep of 2), and a 4-head group at 70k cells (a sweep of 4)
    for &(nh, nkv, hd, n0) in &[
        (24usize, 4usize, 256usize, 4000usize),
        (24, 4, 256, 70_000),
        (32, 8, 128, 70_000),
    ] {
        let kw = nkv * hd;
        let ks = rng
            .floats(n0 * kw)
            .iter()
            .map(|x| x * 0.4)
            .collect::<Vec<_>>();
        let vs = rng.floats(n0 * kw);
        let qs = rng
            .floats(nh * hd)
            .iter()
            .map(|x| x * 0.4)
            .collect::<Vec<_>>();
        let scale = 1.0 / (hd as f32).sqrt();
        let want = reference(
            (&qs, &ks, &vs),
            (nh, nkv, hd),
            (n0, 1, 0),
            scale,
            None,
            None,
        );
        let q = hip.buffer(&bytes(&qs)).unwrap();
        let k = hip.buffer(&bytes(&ks)).unwrap();
        let v = hip.buffer(&bytes(&vs)).unwrap();
        for (code, tol) in [(0, 2e-4), (1, 3e-3), (2, 5e-2), (3, 2e-1)] {
            hip.set_kv_format(code, code);
            let kc = hip.kv_cache_buffer(n0, nkv, hd, KvSide::Keys).unwrap();
            let vc = hip.kv_cache_buffer(n0, nkv, hd, KvSide::Values).unwrap();
            hip.kv_append_rows(&k, &v, &kc, &vc, nkv, hd, 0, n0)
                .unwrap();
            let stride = n0 + 1024;
            let sc = hip.alloc(nh * stride * 4).unwrap();
            let out = hip.alloc(nh * hd * 4).unwrap();
            hip.attention_rows(&q, &kc, &vc, n0, nh, nkv, hd, &sc, stride, &out, 1)
                .unwrap();
            let got = floats(&hip.download(&out, nh * hd * 4).unwrap());
            let w = worst(&got, &want);
            eprintln!("flash decoding {nh}/{nkv}x{hd} n0 {n0} code {code}: {w:e}");
            assert!(
                w <= tol,
                "flash decoding {nh}/{nkv}x{hd} n0 {n0} code {code}: worst {w:e}"
            );
        }
    }
}

// covers S24-R031: prompt chunks in Bonsai attention mode (the matrix-core kernel sweeping 2048 cells per workgroup with an online softmax,
// one partial record per sweep) against the host reference, in every cache format, with row counts that leave the second row tile empty
#[test]
fn the_sweeping_prompt_attention_matches_the_reference_in_every_cache_format() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    hip.set_attn_matrix_core_rows(1);
    let mut rng = Rng(31);
    let hd = 256usize;
    // head layouts: Bonsai 2.5's group of 6, a group of 8, and one query head per KV head (the vector-packed kernel serves any group size)
    for (nh, nkv, n0, rows) in [
        (24usize, 4usize, 3000usize, 17usize),
        (24, 4, 5000, 40),
        (24, 4, 2047, 33),
        (24, 4, 4500, 256),
        (16, 2, 3500, 50),
        (8, 8, 2100, 19),
    ] {
        let n_max = n0 + rows;
        let kw = nkv * hd;
        let ks = rng
            .floats(n_max * kw)
            .iter()
            .map(|x| x * 0.4)
            .collect::<Vec<_>>();
        let vs = rng.floats(n_max * kw);
        let qs = rng
            .floats(rows * nh * hd)
            .iter()
            .map(|x| x * 0.4)
            .collect::<Vec<_>>();
        let scale = 1.0 / (hd as f32).sqrt();
        let want = reference(
            (&qs, &ks, &vs),
            (nh, nkv, hd),
            (n0, rows, 0),
            scale,
            None,
            None,
        );
        let q = hip.buffer(&bytes(&qs)).unwrap();
        let k = hip.buffer(&bytes(&ks)).unwrap();
        let v = hip.buffer(&bytes(&vs)).unwrap();
        for (code, tol) in [(0, 5e-4), (1, 3e-3), (2, 5e-2), (3, 2e-1)] {
            hip.set_kv_format(code, code);
            let kc = hip.kv_cache_buffer(n_max, nkv, hd, KvSide::Keys).unwrap();
            let vc = hip.kv_cache_buffer(n_max, nkv, hd, KvSide::Values).unwrap();
            hip.kv_append_rows(&k, &v, &kc, &vc, nkv, hd, 0, n_max)
                .unwrap();
            // one record per 2048 cells (plus slack): far less than a float per cell
            let stride = (n_max.div_ceil(2048) + 1) * (hd + 2) + 512;
            let sc = hip.alloc(rows * nh * stride * 4).unwrap();
            let out = hip.alloc(rows * nh * hd * 4).unwrap();
            hip.attention_rows(&q, &kc, &vc, n0, nh, nkv, hd, &sc, stride, &out, rows)
                .unwrap();
            let got = floats(&hip.download(&out, rows * nh * hd * 4).unwrap());
            let w = worst(&got, &want);
            eprintln!("sweeping prompt attention n0 {n0} rows {rows} code {code}: {w:e}");
            assert!(
                w <= tol,
                "sweeping prompt attention n0 {n0} rows {rows} code {code}: worst {w:e}"
            );
        }
    }
}

// Hand-run timing (`cargo test -p strata-hip --release --test attention_split_hip prompt_attention_rate -- --ignored --nocapture`): the Bonsai
// prompt-chunk attention (the matrix-core kernel) on a q4_0 cache at several depths and chunk sizes, in microseconds per call and as
// TFLOP/s (4 * head size flops per (row, cell, head)). The rate the kernel must beat is the one the PrismML fork's flash attention reaches
// at 32k cells (about 63 TFLOP/s implied by its pp512).
#[test]
#[ignore = "timing; hand-run"]
fn prompt_attention_rate_at_depth() {
    if !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    hip.set_attn_matrix_core_rows(1);
    let mut rng = Rng(5);
    let (nh, nkv, hd) = (24usize, 4usize, 256usize);
    let code: i32 = std::env::var("BENCH_KV")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    for &(n0, rows) in &[
        (8192usize, 128usize),
        (16384, 128),
        (32768, 128),
        (32768, 256),
        (65536, 128),
    ] {
        let n_max = n0 + rows;
        let kw = nkv * hd;
        let ks = rng
            .floats(n_max * kw)
            .iter()
            .map(|x| x * 0.4)
            .collect::<Vec<_>>();
        let vs = rng.floats(n_max * kw);
        let qs = rng
            .floats(rows * nh * hd)
            .iter()
            .map(|x| x * 0.4)
            .collect::<Vec<_>>();
        let q = hip.buffer(&bytes(&qs)).unwrap();
        let k = hip.buffer(&bytes(&ks)).unwrap();
        let v = hip.buffer(&bytes(&vs)).unwrap();
        hip.set_kv_format(code, code);
        let kc = hip.kv_cache_buffer(n_max, nkv, hd, KvSide::Keys).unwrap();
        let vc = hip.kv_cache_buffer(n_max, nkv, hd, KvSide::Values).unwrap();
        hip.kv_append_rows(&k, &v, &kc, &vc, nkv, hd, 0, n_max)
            .unwrap();
        let stride = (n_max.div_ceil(2048) + 1) * (hd + 2) + 512;
        let sc = hip.alloc(rows * nh * stride * 4).unwrap();
        let out = hip.alloc(rows * nh * hd * 4).unwrap();
        for _ in 0..3 {
            hip.attention_rows(&q, &kc, &vc, n0, nh, nkv, hd, &sc, stride, &out, rows)
                .unwrap();
        }
        hip.sync().unwrap();
        let iters = 20;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            hip.attention_rows(&q, &kc, &vc, n0, nh, nkv, hd, &sc, stride, &out, rows)
                .unwrap();
        }
        hip.sync().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        let flops = 4.0 * hd as f64 * nh as f64 * rows as f64 * (n0 as f64 + rows as f64 / 2.0);
        eprintln!(
            "prompt attention kv code {code} depth {n0} rows {rows}: {us:.0} us per call, {:.1} TFLOP/s",
            flops / us / 1e6
        );
    }
}

/// The reference for row `r` of a chunk that starts with `n0` cells: head `h` attends to cells `lo..n0 + r + 1`... (`n_cells = n0 + r`).
#[allow(clippy::too_many_arguments)]
fn reference(
    (q, k, v): (&[f32], &[f32], &[f32]),
    (nh, nkv, hd): (usize, usize, usize),
    (n0, rows, n_swa): (usize, usize, usize),
    scale: f32,
    sinks: Option<&[f32]>,
    gate: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * nh * hd];
    let group = nh / nkv;
    for r in 0..rows {
        let n_cells = n0 + r;
        let lo = if n_swa > 0 && n_cells > n_swa {
            n_cells - n_swa
        } else {
            0
        };
        for h in 0..nh {
            let kvh = h / group;
            let qh = &q[(r * nh + h) * hd..][..hd];
            let sc: Vec<f64> = (lo..n_cells)
                .map(|p| {
                    let kr = &k[(p * nkv + kvh) * hd..][..hd];
                    f64::from(scale)
                        * qh.iter()
                            .zip(kr)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                })
                .collect();
            let sink = sinks.map(|s| f64::from(s[h]));
            let m = sc
                .iter()
                .copied()
                .chain(sink)
                .fold(f64::NEG_INFINITY, f64::max);
            let es: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
            let total: f64 = es.iter().sum::<f64>() + sink.map_or(0.0, |s| (s - m).exp());
            for d in 0..hd {
                let mut acc = 0f64;
                for (i, p) in (lo..n_cells).enumerate() {
                    acc += es[i] * f64::from(v[(p * nkv + kvh) * hd + d]);
                }
                let mut val = acc / total;
                if let Some(g) = gate {
                    let x = f64::from(g[(r * nh + h) * hd + d]);
                    val *= 1.0 / (1.0 + (-x).exp());
                }
                out[(r * nh + h) * hd + d] = val as f32;
            }
        }
    }
    out
}

// covers S24-R023 and S24-R031 (the split kernel reads a packed cache too)
#[test]
fn the_packed_split_attention_matches_the_f32_cache() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    let (nh, nkv, hd) = (32usize, 8usize, 128usize);
    // 1000 cells: f32 and packed both split; 300: only the packed cache splits (its generic kernel is the slow one)
    let n_max = 1000usize;
    let mut rng = Rng(11);
    let kw = nkv * hd;
    let ks = rng
        .floats(n_max * kw)
        .iter()
        .map(|x| x * 0.4)
        .collect::<Vec<_>>();
    let vs = rng.floats(n_max * kw);
    let qs = rng
        .floats(nh * hd)
        .iter()
        .map(|x| x * 0.4)
        .collect::<Vec<_>>();
    let scale = 1.0 / (hd as f32).sqrt();
    let q = hip.buffer(&bytes(&qs)).unwrap();
    let k = hip.buffer(&bytes(&ks)).unwrap();
    let v = hip.buffer(&bytes(&vs)).unwrap();
    let run = |n0: usize, code: i32| {
        hip.set_kv_format(code, code);
        let kc = hip.kv_cache_buffer(n0, nkv, hd, KvSide::Keys).unwrap();
        let vc = hip.kv_cache_buffer(n0, nkv, hd, KvSide::Values).unwrap();
        hip.kv_append_rows(&k, &v, &kc, &vc, nkv, hd, 0, n0)
            .unwrap();
        let sc = hip.alloc(nh * n0 * 4).unwrap();
        let out = hip.alloc(nh * hd * 4).unwrap();
        // SAFETY: `cells` is `None`, so no device cell list is read; buffers are sized for `n0` cells.
        unsafe { hip.attention(&q, &kc, &vc, None, None, n0, nh, nkv, hd, &sc, &out) }.unwrap();
        floats(&hip.download(&out, nh * hd * 4).unwrap())
    };
    for n0 in [n_max, 300] {
        let want = reference(
            (&qs, &ks, &vs),
            (nh, nkv, hd),
            (n0, 1, 0),
            scale,
            None,
            None,
        );
        let w32 = worst(&run(n0, 0), &want);
        assert!(w32 <= 2e-5, "the f32 cache at {n0} cells: worst {w32:e}");
        // A packed cache rounds (f16) or quantises (int8, q4) its stored values, so the same arithmetic over them is
        // away from the f32 reference by the format's own error.
        for (code, tol) in [(1, 3e-3), (2, 5e-2), (3, 2e-1)] {
            let w = worst(&run(n0, code), &want);
            eprintln!("packed split attention {nh}/{nkv}x{hd} n0 {n0} code {code}: {w:e}");
            assert!(
                w <= tol,
                "the packed cache code {code} at {n0} cells: worst {w:e}"
            );
        }
    }
}

// covers S24-R023
#[test]
fn the_split_kv_attention_matches_a_host_reference_for_decode_chunks_windows_sinks_and_gates() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    let layouts = [
        (8, 2, 64),
        (32, 8, 128),
        (8, 8, 128),
        (16, 2, 128),
        (8, 1, 64),
        (4, 1, 256),
        // group sizes that do not divide 16 (the matrix-core prompt tile fills 12, 15 or 10 of its 16 rows): Bonsai 2.5's own shape
        (24, 4, 256),
        (12, 4, 64),
        (10, 2, 128),
    ];
    let mut rng = Rng(7);
    for &(nh, nkv, hd) in &layouts {
        // (first cell count, rows, window, sinks, gate): decode, a chunk across several 256-cell chunks, a window, sinks and a gate
        for &(n0, rows, n_swa, with_sink, with_gate) in &[
            (1000usize, 1usize, 0usize, false, false),
            (1000, 1, 0, false, true),
            (900, 12, 0, false, false),
            (900, 64, 0, false, false),
            (900, 64, 0, false, true),
            (700, 40, 0, true, false),
            (1100, 1, 600, true, false),
            (1100, 48, 600, true, false),
            // row counts that leave the second row tile of a workgroup partly or wholly empty, and cell counts on and around the 128- and
            // 256-cell chunk boundaries
            (900, 17, 0, false, false),
            (901, 35, 0, false, true),
            (127, 21, 0, false, false),
            (129, 19, 0, false, false),
            (255, 37, 0, false, false),
            (257, 130, 0, false, true),
            (2000, 18, 0, false, false),
        ] {
            let n_max = n0 + rows - 1;
            let kw = nkv * hd;
            let ks = rng
                .floats(n_max * kw)
                .iter()
                .map(|x| x * 0.4)
                .collect::<Vec<_>>();
            let vs = rng.floats(n_max * kw);
            let qs = rng
                .floats(rows * nh * hd)
                .iter()
                .map(|x| x * 0.4)
                .collect::<Vec<_>>();
            let sinks = rng.floats(nh);
            let gates = rng.floats(rows * nh * hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let want = reference(
                (&qs, &ks, &vs),
                (nh, nkv, hd),
                (n0, rows, n_swa),
                scale,
                with_sink.then_some(&sinks[..]),
                with_gate.then_some(&gates[..]),
            );
            let kb = hip.buffer(&bytes(&ks)).unwrap();
            let vb = hip.buffer(&bytes(&vs)).unwrap();
            let kc = hip.kv_cache_buffer(n_max, nkv, hd, KvSide::Keys).unwrap();
            let vc = hip.kv_cache_buffer(n_max, nkv, hd, KvSide::Values).unwrap();
            hip.kv_append_rows(&kb, &vb, &kc, &vc, nkv, hd, 0, n_max)
                .unwrap();
            let q = hip.buffer(&bytes(&qs)).unwrap();
            let gate = hip.buffer(&bytes(&gates)).unwrap();
            let sk = hip.buffer(&bytes(&sinks)).unwrap();
            let stride = 4 * (n_max + 1) * 4 / 4 + 1024; // generous: room for the partials of every head layout
            let sc = hip.alloc(rows * nh * stride * 4).unwrap();
            let out = hip.alloc(rows * nh * hd * 4).unwrap();
            if with_sink {
                hip.attention_sink(
                    &q, &kc, &vc, &sk, n0, nh, nkv, hd, &sc, stride, &out, rows, n_swa, 0.0,
                )
                .unwrap();
            } else if rows == 1 && !with_gate {
                // SAFETY: `cells` is `None`; the buffers are sized for the shape.
                unsafe { hip.attention(&q, &kc, &vc, None, None, n0, nh, nkv, hd, &sc, &out) }
                    .unwrap();
            } else if rows == 1 {
                // SAFETY: `cells` is `None`; the buffers are sized for the shape.
                unsafe {
                    hip.attention(&q, &kc, &vc, Some(&gate), None, n0, nh, nkv, hd, &sc, &out)
                }
                .unwrap();
            } else if with_gate {
                hip.attention_rows_gated(
                    &q, &kc, &vc, &gate, n0, nh, nkv, hd, &sc, stride, &out, rows,
                )
                .unwrap();
            } else {
                hip.attention_rows(&q, &kc, &vc, n0, nh, nkv, hd, &sc, stride, &out, rows)
                    .unwrap();
            }
            let got = floats(&hip.download(&out, rows * nh * hd * 4).unwrap());
            let w = worst(&got, &want);
            eprintln!(
                "split attention {nh}/{nkv}x{hd} n0 {n0} rows {rows} window {n_swa} sink {with_sink} gate {with_gate}: worst {w:e}"
            );
            assert!(
                w <= if rows >= 16 { 3e-3 } else { 2e-5 },
                "{nh}/{nkv}x{hd} n0 {n0} rows {rows} window {n_swa} sink {with_sink} gate {with_gate}: worst {w:e}"
            );
        }
    }
}
