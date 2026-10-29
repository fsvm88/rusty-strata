//! Measurements for the spike (ignored by default: `cargo test -p strata-gpu --test bench -- --ignored --nocapture`).
//!
//! Each case rotates over enough distinct matrices to total at least 256 MiB, which is 4x the 64 MB GPU last-level
//! cache (RX 9070 XT Infinity Cache, published spec) and 4x the 64 MiB CPU L3 (Ryzen 9 5950X, `lscpu`), so the
//! weights come from memory, not from a cache that a repeated matrix would keep warm.
//! GPU kernel time and inter-pass gaps come from timestamp queries; end-to-end and transfer times are wall clock.
//! CPU times are `strata_engine::linear::Matrix::matvec` (integer path, activation quantisation included); the thread
//! count is `RAYON_NUM_THREADS` (rayon's global pool).

mod common;

use std::time::Instant;

use common::{Rng, gpu_or_skip};
use strata_engine::linear::Matrix;
use strata_gguf::GgmlType;
use strata_gpu::{DeviceMatrix, MatvecKernels, Weights, batch_wall_ns, f32_bytes, gpu_spans_ns};

/// Published peak memory bandwidth of the RX 9070 XT (256-bit GDDR6, 20 Gbps). Spec sheet value, not measured here.
const PEAK_GBS: f64 = 644.6;
/// Total bytes of distinct weights each case rotates over (see the module doc).
const WORKING_SET: u64 = 256 << 20;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    v[v.len() / 2]
}

/// Random weights for one matrix: valid scales (f16 0.01) and random quantised payload.
fn random_weights(rng: &mut Rng, ty: Weights, rows: usize, cols: usize) -> Vec<u8> {
    let (blocks, payload) = match ty {
        Weights::Q8_0 => (rows * cols / 32, 32),
        Weights::Iq2S => (rows * cols / 256, 80),
    };
    let mut out = Vec::with_capacity(blocks * (2 + payload));
    for _ in 0..blocks {
        out.extend_from_slice(&strata_gguf::f32_to_f16(0.01).to_le_bytes());
        for _ in 0..payload {
            out.push(rng.byte());
        }
    }
    out
}

#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn bench_matvec() {
    let Some(gpu) = gpu_or_skip("bench_matvec") else {
        return;
    };
    let info = gpu.info();
    println!(
        "adapter: {} | driver: {} ({}) | backend: {:?} | type: {:?} | timestamps: {} | wgpu 30.0.1",
        info.name,
        info.driver,
        info.driver_info,
        info.backend,
        info.device_type,
        gpu.timestamps()
    );
    println!(
        "CPU threads (RAYON_NUM_THREADS={}): {}   working set per case: {} MiB",
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
        rayon::current_num_threads(),
        WORKING_SET >> 20
    );

    // staging-buffer round trip: fresh buffer per call vs a kept one
    let tiny = gpu.upload(&[0u8; 4]);
    let staging = gpu.staging(4);
    let (mut fresh, mut kept) = (Vec::new(), Vec::new());
    for _ in 0..50 {
        let t = Instant::now();
        let _ = gpu.download(&tiny, 4).expect("floor");
        fresh.push(t.elapsed().as_secs_f64() * 1e9);
        let t = Instant::now();
        let _ = gpu.download_into(&tiny, &staging, 4).expect("floor");
        kept.push(t.elapsed().as_secs_f64() * 1e9);
    }
    println!(
        "4-byte device-to-host round trip: {:.1} us fresh staging, {:.1} us kept staging",
        median(fresh) / 1e3,
        median(kept) / 1e3
    );

    let kernels = MatvecKernels::new(&gpu);
    let cases = [
        ("Q8_0 2048x4096", Weights::Q8_0, 2048, 4096),
        ("Q8_0 512x2048 (expert)", Weights::Q8_0, 512, 2048),
        ("IQ2_S 2048x4096", Weights::Iq2S, 2048, 4096),
        ("IQ2_S 512x2048 (expert)", Weights::Iq2S, 512, 2048),
    ];
    println!(
        "{:<24} {:>5} {:>9} {:>11} {:>8} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}",
        "case",
        "mats",
        "w bytes",
        "gpu kernel",
        "GB/s",
        "% peak",
        "gap",
        "batch/op",
        "e2e call",
        "h2d x",
        "d2h y",
        "cpu matvec"
    );
    for (ci, &(name, ty, rows, cols)) in cases.iter().enumerate() {
        let mut rng = Rng::new(900 + ci as u64);
        let one = random_weights(&mut rng, ty, rows, cols).len() as u64;
        let n = (WORKING_SET / one).max(2) as usize;
        let datas: Vec<Vec<u8>> = (0..n)
            .map(|_| random_weights(&mut rng, ty, rows, cols))
            .collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let mats: Vec<DeviceMatrix> = datas
            .iter()
            .map(|d| DeviceMatrix::upload(&gpu, &kernels, ty, d, rows, cols).expect("upload"))
            .collect();
        let calls: Vec<_> = mats
            .iter()
            .map(|m| m.call(&gpu, &x).expect("call"))
            .collect();
        let call_refs: Vec<&_> = calls.iter().collect();
        let w_bytes = mats[0].weight_bytes() as f64;

        // warm the GPU clocks, then timestamps over 2n passes so every matrix is visited at least twice
        for m in mats.iter().take(20) {
            m.matvec(&gpu, &x).expect("warm");
        }
        let spans = gpu_spans_ns(&gpu, &call_refs, (2 * n).max(200) as u32).expect("spans");
        let kernel_ns = median(spans.iter().map(|(b, e)| e - b).collect());
        let gaps: Vec<f64> = spans.windows(2).map(|w| w[1].0 - w[0].1).collect();
        let gap_ns = median(gaps);
        let gbs = w_bytes / kernel_ns;

        // one submission of many rotated dispatches, wall clock per dispatch
        let passes = (2 * n).max(200) as u32;
        let batch = median(
            (0..5)
                .map(|_| {
                    batch_wall_ns(&gpu, &call_refs, passes).expect("batch") / f64::from(passes)
                })
                .collect(),
        );

        let mut e2e = Vec::new();
        for i in 0..50 {
            let t = Instant::now();
            mats[i % n].matvec(&gpu, &x).expect("matvec");
            e2e.push(t.elapsed().as_secs_f64() * 1e9);
        }
        let (mut h2d, mut d2h) = (Vec::new(), Vec::new());
        let ob = gpu.upload(&vec![0u8; rows * 4]);
        for _ in 0..50 {
            let t = Instant::now();
            let _xb = gpu.upload(&f32_bytes(&x));
            gpu.wait().expect("wait");
            h2d.push(t.elapsed().as_secs_f64() * 1e9);
            let t = Instant::now();
            let _ = gpu.download(&ob, (rows * 4) as u64).expect("down y");
            d2h.push(t.elapsed().as_secs_f64() * 1e9);
        }

        // CPU: the reference engine's matvec, rotating over the same host copies
        let cpu_ty = if ty == Weights::Q8_0 {
            GgmlType::Q8_0
        } else {
            GgmlType::Iq2S
        };
        let cpu_mats: Vec<Matrix> = datas
            .iter()
            .map(|d| Matrix::new(d, cpu_ty, rows, cols).expect("cpu matrix"))
            .collect();
        let mut out = vec![0f32; rows];
        for m in cpu_mats.iter().take(5) {
            m.matvec(&x, &mut out);
        }
        let mut cpu = Vec::new();
        for i in 0..30 {
            let t = Instant::now();
            cpu_mats[i % n].matvec(&x, &mut out);
            cpu.push(t.elapsed().as_secs_f64() * 1e9);
        }
        println!(
            "{:<24} {:>5} {:>9} {:>8.1} us {:>8.1} {:>7.1}% {:>7.1} us {:>7.1} us {:>7.1} us {:>7.1} us {:>7.1} us {:>9.1} us",
            name,
            n,
            w_bytes as u64,
            kernel_ns / 1e3,
            gbs,
            100.0 * gbs / PEAK_GBS,
            gap_ns / 1e3,
            batch / 1e3,
            median(e2e) / 1e3,
            median(h2d) / 1e3,
            median(d2h) / 1e3,
            median(cpu) / 1e3
        );
    }
}

/// Device layer against the CPU layer, one token at a time (spec S19 G1 timing). Shape: 2048 wide, 16 query heads, 2
/// key/value heads, head dim 128, FFN 6144: about 51 MB of Q8_0 weights, which fit in cache, so this is the optimistic
/// case for the GPU. Times are medians over the tokens after a 2-token warm-up. Run in release
/// (`cargo test --release`): the workspace has no opt-level overrides, so a debug build inflates the CPU and host-side
/// numbers several-fold.
#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn bench_dense_layer() {
    use common::layer_ref::{CpuLayer, Weights};
    use strata_gpu::{DenseLayer, LayerShape, Ops};

    let Some(gpu) = gpu_or_skip("bench_dense_layer") else {
        return;
    };
    let info = gpu.info();
    println!(
        "adapter: {} | driver: {} ({}) | backend: {:?} | type: {:?} | timestamps: {}",
        info.name,
        info.driver,
        info.driver_info,
        info.backend,
        info.device_type,
        gpu.timestamps()
    );
    println!("cpu threads: {}", rayon::current_num_threads());
    let s = LayerShape {
        n_embd: 2048,
        n_head: 16,
        n_kv_head: 2,
        head_dim: 128,
        ffn: 6144,
        max_ctx: 64,
        eps: 1e-6,
        rope_base: 1_000_000.0,
    };
    let mut rng = Rng::new(900);
    let w = Weights::random(&mut rng, &s);
    let ops = Ops::new(&gpu);
    let mut dev = DenseLayer::new(&ops, s, &w.view()).expect("device layer");
    let mut cpu = CpuLayer::new(s, w.view());
    let weight_bytes: usize = [&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down]
        .iter()
        .map(|m| m.len())
        .sum();
    println!(
        "layer: {} dispatches per token; Q8_0 weights {:.1} MB; KV cache {:.2} MB at {} cells",
        dev.dispatches(),
        weight_bytes as f64 / 1e6,
        dev.kv_bytes() as f64 / 1e6,
        s.max_ctx
    );
    let (mut wall, mut gpu_ns, mut cpu_t) = (Vec::new(), Vec::new(), Vec::new());
    for pos in 0..32u32 {
        let x: Vec<f32> = (0..s.n_embd).map(|_| rng.unit()).collect();
        let t = Instant::now();
        dev.forward(&gpu, &x).expect("forward");
        let dt = t.elapsed().as_secs_f64() * 1e6;
        if let Some(ns) = dev.time_last_token(&gpu).expect("timed rerun") {
            gpu_ns.push(ns / 1e3);
        }
        let t = Instant::now();
        cpu.forward(&x, pos);
        let ct = t.elapsed().as_secs_f64() * 1e6;
        if pos >= 2 {
            wall.push(dt);
            cpu_t.push(ct);
        }
    }
    println!(
        "device, encode+submit+wait+readback (median of {}): {:.0} us per token",
        wall.len(),
        median(wall)
    );
    let gpu_tail = gpu_ns[2..].to_vec();
    println!(
        "device, GPU pass time from timestamps (median of {}): {:.0} us per token",
        gpu_tail.len(),
        median(gpu_tail)
    );
    println!(
        "cpu, strata_engine layer on the rayon pool (median of {}): {:.0} us per token",
        cpu_t.len(),
        median(cpu_t)
    );
}
