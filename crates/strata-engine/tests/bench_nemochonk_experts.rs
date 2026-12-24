//! One token's routed experts at `nemochonk` Nano's shapes (MXFP4, 768 -> 4096 -> 768), one pool task per expert, on weights that
//! come from DRAM: what sharing the quantised latent and dropping the nested parallel region can save.
//! `THREADS=12 EXPERTS=10 cargo test --release -p strata-engine --test bench_nemochonk_experts -- --ignored --nocapture`
#![allow(missing_docs)]

use rayon::prelude::*;
use std::time::Instant;
use strata_engine::linear::{Matrix, QAct};
use strata_engine::nemochonk::relu_sq_clamped;
use strata_gguf::GgmlType;

const TY: GgmlType = GgmlType::Mxfp4;
const LATENT: usize = 768;
const FF: usize = 4096;
/// Experts in the stack: 3.3 MB each, over 400 MB, far more than the last-level cache.
const STACK: usize = 128;

fn var(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().unwrap())
}

/// `m` on `act`, in the parallel row chunks of `Matrix::matvec`.
fn rows_par(m: &Matrix<'_>, act: &QAct, out: &mut [f32]) {
    out.par_chunks_mut(32)
        .enumerate()
        .for_each(|(i, part)| assert!(m.rows_with(act, i * 32, part)));
}

#[test]
#[ignore = "a benchmark, not a check"]
fn one_tokens_experts() {
    let (threads, k, tokens) = (var("THREADS", 12), var("EXPERTS", 10), var("TOKENS", 1500));
    strata_engine::threads::init_global_pool(threads).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let half = LATENT * FF / TY.block_elems() * TY.block_bytes();
    let mut data: Vec<u8> = (0..STACK * 2 * half / 8 + 1)
        .flat_map(|_| rnd().to_le_bytes())
        .collect();
    for (i, b) in data.chunks_mut(TY.block_bytes()).enumerate() {
        b[0] = 118 + (i % 3) as u8; // a small finite scale
    }
    let mats: Vec<(Matrix<'_>, Matrix<'_>)> = data[..STACK * 2 * half]
        .chunks(2 * half)
        .map(|e| {
            (
                Matrix::new(&e[..half], TY, FF, LATENT).unwrap(),
                Matrix::new(&e[half..], TY, LATENT, FF).unwrap(),
            )
        })
        .collect();
    let x: Vec<f32> = (0..LATENT)
        .map(|_| (rnd() >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        .collect();

    let t = Instant::now();
    for _ in 0..10_000 {
        std::hint::black_box(QAct::for_type(TY, std::hint::black_box(&x)));
    }
    println!(
        "threads {threads}, {k} experts a token; quantising one latent: {:.3} us",
        t.elapsed().as_secs_f64() * 1e2
    );

    type Up = fn(&Matrix<'_>, &[f32], &QAct, &mut [f32]);
    type Down = fn(&Matrix<'_>, &[f32], &mut [f32]);
    let nested: Down = |m, x, o| m.matvec(x, o);
    let serial: Down = |m, x, o| m.matvec_seq(x, o);
    // the base twice: the difference between its two rows is the noise
    let variants: [(&str, Up, Down); 5] = [
        ("base", |m, x, _, h| m.matvec(x, h), nested),
        ("base again", |m, x, _, h| m.matvec(x, h), nested),
        ("shared latent", |m, _, a, h| rows_par(m, a, h), nested),
        ("serial products", |m, x, _, h| m.matvec_seq(x, h), serial),
        (
            "shared and serial",
            |m, _, a, h| assert!(m.rows_with(a, 0, h)),
            serial,
        ),
    ];
    let mut us = vec![Vec::with_capacity(tokens); variants.len()];
    let mut want: Option<Vec<u32>> = None;
    let mut at = 0;
    for token in 0..tokens {
        for i in 0..variants.len() {
            // every variant follows every other one equally often
            let v = (i * (1 + token % 4) + token) % variants.len();
            let (_, up, down) = variants[v];
            let ids: Vec<usize> = (0..k).map(|j| (at + j) % STACK).collect();
            at = (at + k) % STACK;
            let t = Instant::now();
            // in every variant, so the base pays one quantisation too many: the figure printed first
            let act = QAct::for_type(TY, &x).unwrap();
            let outs: Vec<Vec<f32>> = ids
                .par_iter()
                .map(|&e| {
                    let mut h = vec![0f32; FF];
                    up(&mats[e].0, &x, &act, &mut h);
                    relu_sq_clamped(&mut h);
                    let mut o = vec![0f32; LATENT];
                    down(&mats[e].1, &h, &mut o);
                    o
                })
                .collect();
            us[v].push(t.elapsed().as_secs_f64() * 1e6);
            if ids[0] == 0 {
                let bits: Vec<u32> = outs[0].iter().map(|x| x.to_bits()).collect();
                assert_eq!(*want.get_or_insert_with(|| bits.clone()), bits);
            }
        }
    }
    for ((name, _, _), us) in variants.iter().zip(&mut us) {
        us.sort_by(f64::total_cmp);
        let q = |p: usize| us[us.len() * p / 100];
        println!(
            "{name:18} p10 {:6.0}  median {:6.0}  p90 {:6.0}  mean {:6.0} us a token",
            q(10),
            q(50),
            q(90),
            us.iter().sum::<f64>() / us.len() as f64
        );
    }
}
