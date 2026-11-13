//! Per-op device tests against the CPU ops of `strata_engine` (spec S19-R003..R008). Each op runs alone on host data.

mod common;

use common::{Rng, gpu_or_skip, q8_0_rows, rel_err, unit_vec};
use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::linear::Matrix;
use strata_engine::ops::{rms_norm_weighted, silu};
use strata_engine::rope::rope_text;
use strata_gguf::{GgmlType, f16_to_f32};
use strata_gpu::{AttnDims, Ops};
use strata_reference::quant::quantize_q8_0;

// covers S19-R003
#[test]
fn q8_0_quantiser_matches_cpu_within_one_lsb() {
    let Some(gpu) = gpu_or_skip("q8_0_quantiser_matches_cpu_within_one_lsb") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7);
    let (mut worst, mut flips, mut total, mut scale_flips) = (0i32, 0usize, 0usize, 0usize);
    for &n in &[32usize, 256, 4096] {
        for _ in 0..4 {
            // varied magnitudes, so that some blocks have tiny and some large scales
            let x: Vec<f32> = (0..n)
                .map(|_| rng.unit() * (0.01 + 4.0 * rng.unit().abs()))
                .collect();
            let (words, scales) = ops.quantize_q8_0_host(&x).expect("quantise on device");
            let want = quantize_q8_0(&x);
            assert_eq!(scales.len(), want.len());
            for (b, blk) in want.iter().enumerate() {
                let d = f16_to_f32(blk.d);
                if scales[b].to_bits() != d.to_bits() {
                    scale_flips += 1;
                    assert!(
                        (scales[b] - d).abs() <= d.abs() * 2f32.powi(-10),
                        "block {b}: scale {} vs cpu {d} (more than one f16 ulp)",
                        scales[b]
                    );
                }
                for (j, &q) in blk.qs.iter().enumerate() {
                    let byte = (words[b * 8 + j / 4] >> (8 * (j % 4))) & 0xff;
                    let got = byte as u8 as i8 as i32;
                    let diff = (got - i32::from(q)).abs();
                    worst = worst.max(diff);
                    flips += usize::from(diff != 0);
                    total += 1;
                }
            }
        }
    }
    eprintln!(
        "quantiser: {flips} of {total} quants differ from the CPU (worst {worst} LSB); {scale_flips} scales differ by one f16 ulp"
    );
    assert!(worst <= 1, "quants differ by {worst} LSB (allowed: 1)");
}

// covers S19-R004
#[test]
fn q8_0_matvec_matches_cpu_integer_path() {
    let Some(gpu) = gpu_or_skip("q8_0_matvec_matches_cpu_integer_path") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (i, &(rows, cols)) in [(1usize, 32usize), (33, 256), (257, 1024), (128, 2048)]
        .iter()
        .enumerate()
    {
        let mut rng = Rng::new(40 + i as u64);
        let w = q8_0_rows(&mut rng, rows, cols, 1.0 / (64.0 * (cols as f32).sqrt()));
        let x = unit_vec(&mut rng, cols);
        let got = ops
            .matvec_q8_0_host(&w, rows, cols, &x)
            .expect("matvec on device");
        let m = Matrix::new(&w, GgmlType::Q8_0, rows, cols).expect("layout");
        let mut want = vec![0f32; rows];
        m.matvec(&x, &mut want);
        let e = rel_err(&got, &want);
        eprintln!("matvec {rows}x{cols}: rel err {e:.2e}");
        assert!(e < 1e-4, "{rows}x{cols}: rel err {e} (seed {})", 40 + i);
    }
}

// covers S19-R005
#[test]
fn rmsnorm_matches_cpu_per_row() {
    let Some(gpu) = gpu_or_skip("rmsnorm_matches_cpu_per_row") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (i, &(rows, n)) in [(1usize, 32usize), (3, 256), (8, 128), (2, 1000)]
        .iter()
        .enumerate()
    {
        let mut rng = Rng::new(60 + i as u64);
        let x = unit_vec(&mut rng, rows * n);
        let gain: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * rng.unit()).collect();
        let eps = 1e-6;
        let got = ops.rmsnorm_host(&x, &gain, rows, n, eps).expect("rmsnorm");
        let mut want = vec![0f32; rows * n];
        for (src, dst) in x.chunks(n).zip(want.chunks_mut(n)) {
            rms_norm_weighted(src, &gain, eps, dst);
        }
        let e = rel_err(&got, &want);
        assert!(
            e < 1e-5,
            "rmsnorm {rows}x{n}: rel err {e} (seed {})",
            60 + i
        );
    }
}

// covers S19-R006
#[test]
fn rope_neox_matches_cpu_rope_text() {
    let Some(gpu) = gpu_or_skip("rope_neox_matches_cpu_rope_text") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for (i, &(rows, hd)) in [(4usize, 64usize), (2, 128)].iter().enumerate() {
        let mut rng = Rng::new(80 + i as u64);
        let x = unit_vec(&mut rng, rows * hd);
        for &base in &[10_000.0f32, 1_000_000.0] {
            for &pos in &[0u32, 1, 7, 300, 4000] {
                let got = ops.rope_host(&x, rows, hd, pos, base).expect("rope");
                let mut want = x.clone();
                rope_text(&mut want, hd, hd, pos, base);
                let e = rel_err(&got, &want);
                assert!(
                    e < 1e-5,
                    "rope hd {hd} pos {pos} base {base}: rel err {e} (seed {})",
                    80 + i
                );
            }
        }
    }
}

// covers S19-R007
#[test]
fn decode_attention_matches_cpu_attend_ungated() {
    let Some(gpu) = gpu_or_skip("decode_attention_matches_cpu_attend_ungated") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // (n_head, n_kv, head_dim): GQA group 1 and group 4, head dims 64 and 128
    for (i, &(nh, nkv, hd)) in [(4usize, 4usize, 64usize), (8, 2, 64), (4, 1, 128)]
        .iter()
        .enumerate()
    {
        let max_ctx = 16;
        let kd = nkv * hd;
        let mut rng = Rng::new(100 + i as u64);
        let q = unit_vec(&mut rng, nh * hd);
        let kc = unit_vec(&mut rng, max_ctx * kd);
        let vc = unit_vec(&mut rng, max_ctx * kd);
        for &n in &[1usize, 3, max_ctx] {
            let dims = AttnDims {
                n_head: nh as u32,
                n_kv: nkv as u32,
                hd: hd as u32,
                max_ctx: max_ctx as u32,
            };
            let got = ops
                .attention_host(&q, &kc, &vc, dims, n)
                .expect("attention on device");
            // the CPU cache holds cells 0..n; attend_ungated appends the last one itself
            let mut cache = KvCache::new(KvFormat::F32);
            if n > 1 {
                cache.k.push(&kc[..(n - 1) * kd], hd);
                cache.v.push(&vc[..(n - 1) * kd], hd);
            }
            let shape = AttnShape {
                n_head: nh,
                n_kv_head: nkv,
                head_dim: hd,
            };
            let mut want = vec![0f32; nh * hd];
            attend_ungated(
                &shape,
                &mut cache,
                &q,
                &kc[(n - 1) * kd..n * kd],
                &vc[(n - 1) * kd..n * kd],
                None,
                &mut want,
            );
            let e = rel_err(&got, &want);
            eprintln!("attention nh {nh} nkv {nkv} hd {hd} cells {n}: rel err {e:.2e}");
            assert!(
                e < 1e-4,
                "attention nh {nh} nkv {nkv} hd {hd} cells {n}: rel err {e}"
            );
        }
    }
}

// covers S19-R008
#[test]
fn add_and_silu_mul_match_cpu() {
    let Some(gpu) = gpu_or_skip("add_and_silu_mul_match_cpu") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(120);
    let a = unit_vec(&mut rng, 1000);
    let b: Vec<f32> = unit_vec(&mut rng, 1000).iter().map(|v| 3.0 * v).collect();
    let sum = ops.add_host(&a, &b).expect("add");
    let want_sum: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    assert!(rel_err(&sum, &want_sum) < 1e-6);
    let sm = ops.silu_mul_host(&a, &b).expect("silu_mul");
    let want_sm: Vec<f32> = a.iter().zip(&b).map(|(x, u)| silu(*x) * u).collect();
    let e = rel_err(&sm, &want_sm);
    assert!(e < 1e-6, "silu_mul rel err {e}");
}
