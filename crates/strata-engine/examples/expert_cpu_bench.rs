//! CPU cost of routed experts for one token on a real pack: the number that decides whether a CPU pool
//! beside the GPU pays (`ai-docs/research/cpu-kernels.md`).
//!
//! `cargo run --release -p strata-engine --example expert_cpu_bench -- <model.gguf> [layer]`
//!
//! Takes one layer's `ffn_{gate,up,down}_exps` and times `k` experts (gate, up, SiLU * up, down) for one token with the
//! rayon pool: one task per (expert, row chunk). "cold" walks distinct experts each repetition (the bytes come from
//! RAM), "hot" repeats the same `k` (they stay in cache). Pages are touched first so the SSD is not timed.
#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

use rayon::prelude::*;
use std::time::Instant;
use strata_engine::linear::Matrix;
use strata_gguf::{GgmlType, GgufSet};

struct Mat<'a> {
    rows: usize,
    cols: usize,
    ty: GgmlType,
    data: &'a [u8],
    per: usize,
}

impl Mat<'_> {
    /// Rows `r0..r1` of expert `e` as their own matrix (rows are contiguous). Each `matvec_seq` on it quantises the
    /// activation again, so this probe slightly overstates the CPU cost (a pool would quantise once per token).
    fn rows(&self, e: usize, r0: usize, r1: usize) -> Matrix<'_> {
        let rb = self.per / self.rows;
        let base = e * self.per;
        Matrix::new(
            &self.data[base + r0 * rb..base + r1 * rb],
            self.ty,
            r1 - r0,
            self.cols,
        )
        .expect("matrix")
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let set = GgufSet::open(std::path::Path::new(&args[1])).expect("open");
    let layer: usize = args.get(2).map_or(10, |s| s.parse().expect("layer"));
    let load = |t: &str| {
        let n = format!("blk.{layer}.{t}.weight");
        let i = set.tensor_info(&n).expect("tensor");
        let data = set.tensor_data(&n).expect("data");
        let ne = i.dims[2] as usize;
        Mat {
            cols: i.dims[0] as usize,
            rows: i.dims[1] as usize,
            ty: i.ty,
            data,
            per: data.len() / ne,
        }
    };
    let (gate, up, down) = (
        load("ffn_gate_exps"),
        load("ffn_up_exps"),
        load("ffn_down_exps"),
    );
    let ne = gate.data.len() / gate.per;
    let expert_bytes = gate.per + up.per + down.per;
    println!(
        "layer {layer}: gate/up {} {}x{}, down {} {}x{}, {ne} experts, {:.2} MiB each, {} threads",
        gate.ty.name(),
        gate.rows,
        gate.cols,
        down.ty.name(),
        down.rows,
        down.cols,
        expert_bytes as f64 / 1_048_576.0,
        rayon::current_num_threads()
    );
    let touched: u64 = [&gate, &up, &down]
        .iter()
        .map(|m| {
            m.data
                .iter()
                .step_by(64)
                .map(|&b| u64::from(b))
                .sum::<u64>()
        })
        .sum();
    std::hint::black_box(touched);
    let x: Vec<f32> = (0..gate.cols)
        .map(|i| ((i * 7919) % 211) as f32 / 211.0 - 0.5)
        .collect();
    const CHUNK: usize = 80;
    // one token through experts `es`: gate and up rows in parallel chunks, then down
    let run = |es: &[usize]| -> f32 {
        let mut g = vec![vec![0f32; gate.rows]; es.len()];
        let mut u = vec![vec![0f32; up.rows]; es.len()];
        let jobs: Vec<(usize, usize, bool)> = (0..es.len())
            .flat_map(|j| {
                (0..gate.rows.div_ceil(CHUNK)).flat_map(move |c| [(j, c, false), (j, c, true)])
            })
            .collect();
        let parts: Vec<(usize, usize, bool, Vec<f32>)> = jobs
            .par_iter()
            .map(|&(j, c, is_up)| {
                let m = if is_up { &up } else { &gate };
                let r0 = c * CHUNK;
                let r1 = (r0 + CHUNK).min(m.rows);
                let mut out = vec![0f32; r1 - r0];
                m.rows(es[j], r0, r1).matvec_seq(&x, &mut out);
                (j, c, is_up, out)
            })
            .collect();
        for (j, c, is_up, out) in parts {
            let dst = if is_up { &mut u[j] } else { &mut g[j] };
            dst[c * CHUNK..c * CHUNK + out.len()].copy_from_slice(&out);
        }
        let h: Vec<Vec<f32>> = (0..es.len())
            .map(|j| {
                g[j].iter()
                    .zip(&u[j])
                    .map(|(a, b)| a / (1.0 + (-a).exp()) * b)
                    .collect()
            })
            .collect();
        let djobs: Vec<(usize, usize)> = (0..es.len())
            .flat_map(|j| (0..down.rows.div_ceil(CHUNK)).map(move |c| (j, c)))
            .collect();
        djobs
            .par_iter()
            .map(|&(j, c)| {
                let r0 = c * CHUNK;
                let r1 = (r0 + CHUNK).min(down.rows);
                let mut out = vec![0f32; r1 - r0];
                down.rows(es[j], r0, r1).matvec_seq(&h[j], &mut out);
                out[0]
            })
            .sum()
    };
    for k in [1usize, 2, 4, 8, 16] {
        let reps = 64;
        let hot: Vec<usize> = (0..k).collect();
        let _ = run(&hot);
        let t = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(run(&hot));
        }
        let hot_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let t = Instant::now();
        for r in 0..reps {
            let es: Vec<usize> = (0..k).map(|j| (r * 61 + j * 17 + 100) % ne).collect();
            std::hint::black_box(run(&es));
        }
        let cold_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        println!(
            "{k:2} experts: hot {hot_us:7.0} us ({:5.1} GB/s), cold {cold_us:7.0} us ({:5.1} GB/s)",
            (k * expert_bytes) as f64 / hot_us / 1e3,
            (k * expert_bytes) as f64 / cold_us / 1e3
        );
    }
}
