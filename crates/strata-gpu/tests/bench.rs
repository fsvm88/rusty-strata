//! Measurements for the spike (ignored by default: `cargo test -p strata-gpu --test bench -- --ignored --nocapture`).
//!
//! Each case rotates over enough distinct matrices to total at least 256 MiB, which is 4x the 64 MB GPU last-level
//! cache (RX 9070 XT Infinity Cache, published spec) and 4x the 64 MiB CPU L3 (Ryzen 9 5950X, `lscpu`), so the
//! weights come from memory, not from a cache that a repeated matrix would keep warm.
//! GPU kernel time and inter-pass gaps come from timestamp queries; end-to-end and transfer times are wall clock.
//! CPU times are `strata_engine::linear::Matrix::matvec` (integer path, activation quantisation included); the thread
//! count is `RAYON_NUM_THREADS` (rayon's global pool).

mod common;
#[path = "common/shared.rs"]
mod shared;

use shared::median;
use std::time::Instant;

use common::{Rng, gpu_or_skip, kquant_rows, process_vram_bytes, unit_vec};
use strata_engine::linear::Matrix;
use strata_gguf::GgmlType;
use strata_gpu::{DenseLayer, MoeLayer};
use strata_gpu::{DeviceMatrix, MatvecKernels, Weights, batch_wall_ns, f32_bytes, gpu_spans_ns};

/// Published peak memory bandwidth of the RX 9070 XT (256-bit GDDR6, 20 Gbps). Spec sheet value, not measured here.
const PEAK_GBS: f64 = 644.6;
/// Total bytes of distinct weights each case rotates over (see the module doc).
const WORKING_SET: u64 = 256 << 20;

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
        arch: Default::default(),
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

/// The AMD card's VRAM-used counter (sysfs, `mem_info_vram_used`), if this machine has one. It counts every client of the
/// card, so it moves with other programs (the upstream service); the per-process counter below is the one to read.
fn vram_used_path() -> Option<std::path::PathBuf> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for ent in entries.flatten() {
        let dev = ent.path().join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
        let used = dev.join("mem_info_vram_used");
        if vendor.trim() == "0x1002" && used.exists() {
            return Some(used);
        }
    }
    None
}

fn read_bytes(path: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

use common::process_vram_bytes as my_vram_bytes;

/// MoE layer on the device against the CPU engine (spec S19 G2 timing). Shape: 2048 hidden, 16 query heads, 2 KV heads,
/// head dim 128, 128 experts of width 512, top-8, F32 router. Three layers, rotated token by token, 439 MB of Q8_0 weights
/// each. A token reads 26.7 MB of experts, 1.05 MB of router and 9.4 MB of attention, about 37 MB. Between two reads of a
/// layer's attention, the other two layers' tokens go by (about 74 MB), and that layer's own router and experts (about
/// 28 MB): about 102 MB of distinct traffic, past the 64 MB last-level cache. Under random routing consecutive tokens share
/// about 0.5 of their 8 experts, so most expert bytes are cold; real routing is skewed toward hot experts, which is cheaper
/// again. Times are medians over 60 measured tokens after two warm-up tokens per layer. The wall time is
/// encode+submit+wait+readback of the whole token. The GPU pass time is measured by re-running the token's graph right
/// after it, so its weights are warm (an optimistic bound). The CPU layer is `MoeCpu::chain` (attention and the engine's
/// routed MoE); the CPU MoE alone is `moe_engine` on a random FFN input. An earlier run with three layers under wgpu's
/// default memory hint, before the fixes in S19-R020, measured card-wide VRAM 3.7 GB above baseline (over the budget).
// covers S19-R020
#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn bench_moe_layer() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use common::moe_ref::{MoeCpu, Owned, RouterMode};
    use strata_gpu::{LayerShape, MoeLayer, MoeShape, Ops, RouterType};

    let Some(gpu) = gpu_or_skip("bench_moe_layer") else {
        return;
    };
    let info = gpu.info();
    println!(
        "adapter: {} | driver: {} | backend: {:?} | timestamps: {} | max storage binding {} MB",
        info.name,
        info.driver,
        info.backend,
        gpu.timestamps(),
        gpu.max_storage_binding() >> 20
    );
    println!("cpu threads: {}", rayon::current_num_threads());

    // Layers rotated per token (S19-R020). Each layer's expert stacks are 3 x 142.6 MB; the rotation distance is what
    // keeps a token's reads out of the 64 MB last-level cache: the two other layers' tokens (about 37 MB each) go by first.
    const LAYERS: usize = 3;
    const WARM: usize = 2 * LAYERS;
    const TOKENS: usize = 60;
    let s = MoeShape {
        layer: LayerShape {
            n_embd: 2048,
            n_head: 16,
            n_kv_head: 2,
            head_dim: 128,
            ffn: 512,
            max_ctx: 64,
            eps: 1e-6,
            rope_base: 1_000_000.0,
            arch: Default::default(),
        },
        n_expert: 128,
        n_used: 8,
        norm: true,
        shared_ffn: 0,
        router: RouterType::F32,
    };
    let vram = vram_used_path();
    let base = vram.as_deref().and_then(read_bytes).unwrap_or(0);
    let my_base = my_vram_bytes();
    let stop = Arc::new(AtomicBool::new(false));
    let peak = Arc::new(AtomicU64::new(base));
    let my_peak = Arc::new(AtomicU64::new(my_base));
    let sampler = {
        let (stop, peak, my_peak) = (stop.clone(), peak.clone(), my_peak.clone());
        let path = vram.clone();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Some(v) = path.as_deref().and_then(read_bytes) {
                    peak.fetch_max(v, Ordering::Relaxed);
                }
                my_peak.fetch_max(my_vram_bytes(), Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        })
    };

    let mut rng = Rng::new(950);
    let owned: Vec<Owned> = (0..LAYERS)
        .map(|_| Owned::random(&mut rng, &s, RouterMode::Random))
        .collect();
    let ops = Ops::new(&gpu);
    let mut devs: Vec<MoeLayer> = Vec::with_capacity(LAYERS);
    for o in &owned {
        devs.push(MoeLayer::new(&ops, s, &o.view()).expect("device layer"));
        gpu.wait().expect("wait");
    }
    let after_upload = my_vram_bytes();
    let weight_mb: f64 = devs.iter().map(|d| d.weight_bytes() as f64).sum::<f64>() / 1e6;
    println!(
        "device: {} dispatches per token; {LAYERS} layers, weights {:.1} MB per layer ({:.0} MB total); KV {:.2} MB per layer at 64 cells",
        devs[0].dispatches(),
        devs[0].weight_bytes() as f64 / 1e6,
        weight_mb,
        devs[0].kv_bytes() as f64 / 1e6
    );
    let mut cpus: Vec<MoeCpu> = owned.iter().map(|o| MoeCpu::new(s, o.view())).collect();

    let (mut dev_wall, mut dev_gpu, mut cpu_layer, mut cpu_moe) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for t in 0..WARM + TOKENS {
        let l = t % LAYERS;
        let pos = t / LAYERS;
        let x = common::unit_vec(&mut rng, s.layer.n_embd);
        let t0 = Instant::now();
        devs[l].forward(&gpu, &x).expect("forward");
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let gns = devs[l].time_last_token(&gpu).expect("timed rerun");
        let t1 = Instant::now();
        cpus[l].chain(&x, pos as u32, None);
        let ct = t1.elapsed().as_secs_f64() * 1e6;
        let h2 = common::unit_vec(&mut rng, s.layer.n_embd);
        let t2 = Instant::now();
        cpus[l].moe_engine(&h2);
        let mt = t2.elapsed().as_secs_f64() * 1e6;
        if t >= WARM {
            dev_wall.push(dt);
            cpu_layer.push(ct);
            cpu_moe.push(mt);
            if let Some(ns) = gns {
                dev_gpu.push(ns / 1e3);
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    sampler.join().expect("sampler");
    let peak_bytes = peak.load(Ordering::Relaxed);
    let my_peak_bytes = my_peak.load(Ordering::Relaxed);
    let my_after = my_vram_bytes();
    println!(
        "device layer, encode+submit+wait+readback (median of {}): {:.0} us per token",
        dev_wall.len(),
        median(dev_wall)
    );
    println!(
        "device layer, GPU pass time, weights warm because the graph is re-run right after the token (median of {}): {:.0} us per token",
        dev_gpu.len(),
        median(dev_gpu)
    );
    println!(
        "cpu layer, MoeCpu::chain (attention + engine routed MoE, rayon pool; median of {}): {:.0} us per token",
        cpu_layer.len(),
        median(cpu_layer)
    );
    println!(
        "cpu MoE alone, engine moe_forward_routed_with on a random FFN input (median of {}): {:.0} us per token",
        cpu_moe.len(),
        median(cpu_moe)
    );
    let mb = |b: u64| b as f64 / 1e6;
    println!(
        "VRAM, this process (drm-memory-vram): before the layers {:.0} MB, after upload {:.0} MB, peak during upload and run {:.0} MB, after the run {:.0} MB; budget 1.5 GiB = 1610 MB",
        mb(my_base),
        mb(after_upload),
        mb(my_peak_bytes),
        mb(my_after)
    );
    if vram.is_some() {
        println!(
            "VRAM, whole card (sysfs, includes the upstream service and drifts with it): baseline {:.0} MB, after upload {:.0} MB, peak {:.0} MB",
            mb(base),
            mb(after_upload_card(&vram)),
            mb(peak_bytes)
        );
    }
}

/// The card-wide counter right now, for the report (0 without the counter).
fn after_upload_card(vram: &Option<std::path::PathBuf>) -> u64 {
    vram.as_deref().and_then(read_bytes).unwrap_or(0)
}

/// Kernel benchmark of the device matvec per weight kind (spec S19-R032): a 2048 x 4096 projection and a 512 x 2048
/// expert-sized matrix, cache-cold by rotating over up to 256 MiB of distinct weights (at most 1024 matrices). Device
/// time is the GPU timestamp of each dispatch (kernel only: the activation was quantised once beforehand). CPU time is
/// `Matrix::matvec` (AVX2 kernels for every type when `simd_enabled`, the rayon pool) over the same rotation, including
/// its own activation quantisation. Each shape is run twice (warm-up rotations, then timed passes), and the timed
/// rotation is repeated; the per-kind process split is the protocol: run one kind per process with
/// `STRATA_BENCH_KIND=Q4K cargo test -p strata-gpu --release --test bench bench_kquant -- --ignored --nocapture`
/// (the process VRAM of one kind stays under the 1.5 GiB budget; one process with every kind does not, because wgpu
/// does not return dropped buffers to this process's count). The "floor" line is one tiny dispatch timed the same way.
// covers S19-R032
#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn bench_kquant() {
    use strata_gpu::{ActKind, Graph, Ops, WeightKind, step_spans_ns};
    // The default run would put every kind in one process, whose VRAM count stays above the 1.5 GiB budget (wgpu does
    // not return dropped buffers to the count): name the per-kind protocol and stop instead.
    if std::env::var("STRATA_BENCH_KIND").is_err() {
        println!(
            "bench_kquant runs one kind per process (VRAM budget). Set STRATA_BENCH_KIND to a kind, e.g.\n  STRATA_BENCH_KIND=Iq2S cargo test -p strata-gpu --release --test bench bench_kquant -- --ignored --nocapture\nKinds: {}",
            WeightKind::ALL.map(|k| format!("{k:?}")).join(", ")
        );
        return;
    }
    let Some(gpu) = gpu_or_skip("bench_kquant") else {
        return;
    };
    let info = gpu.info();
    println!(
        "adapter: {} | driver: {} ({}) | backend: {:?} | timestamps: {} | cpu threads: {} | cpu simd (AVX2): {}",
        info.name,
        info.driver,
        info.driver_info,
        info.backend,
        gpu.timestamps(),
        rayon::current_num_threads(),
        strata_gguf::vecdot::simd_enabled()
    );
    let vram_card = vram_used_path();
    let proc0 = my_vram_bytes();
    let card0 = after_upload_card(&vram_card);
    println!(
        "VRAM before: this process {:.0} MB, card-wide {:.0} MB",
        proc0 as f64 / 1e6,
        card0 as f64 / 1e6
    );
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9100);
    println!(
        "{:<8} {:>12} {:>5} {:>10} {:>9} {:>9} {:>8} {:>10} {:>9} {:>9} {:>8}",
        "kind",
        "shape",
        "mats",
        "bytes/call",
        "gpu us",
        "ps/weight",
        "GB/s",
        "% nominal",
        "cpu us",
        "cpu GB/s",
        "gpu/cpu"
    );
    // Fixed cost of one dispatch: the activation quantiser on one 256-value block (a single workgroup, a few bytes),
    // timed the same way. The % nominal of a small matrix includes this floor.
    {
        let fx = ops.buf_f32(&vec![0.5f32; 256]).expect("buffer");
        let fq = ops.buf_zero(256).expect("buffer");
        let fd = ops.buf_zero(4).expect("buffer");
        let steps: Vec<_> = (0..400)
            .map(|_| ops.quantize_act(ActKind::Q8K, &fx, &fq, &fd, 256))
            .collect();
        let _ = step_spans_ns(&gpu, &steps).expect("warm");
        let spans = step_spans_ns(&gpu, &steps).expect("floor");
        let floor = median(spans.iter().map(|(b, e)| e - b).collect());
        let gaps: Vec<f64> = spans.windows(2).map(|w| w[1].0 - w[0].1).collect();
        println!(
            "floor: one-workgroup dispatch {:.1} us (median GPU timestamp span), gap between dispatches {:.1} us",
            floor / 1e3,
            median(gaps) / 1e3
        );
    }
    let mut peak_proc = proc0;
    for (rows, cols) in [
        (2048usize, 4096usize),
        (512, 2048),
        (17408, 5120),
        (5120, 17408),
    ] {
        for kind in WeightKind::ALL {
            // STRATA_BENCH_KIND=Q4K,IQ2_S... (Debug names) runs only those kinds; one process per kind keeps the process
            // VRAM for one kind's weights (wgpu does not give dropped buffers back to this process's count)
            if std::env::var("STRATA_BENCH_KIND")
                .is_ok_and(|list| !list.split(',').any(|k| k.trim() == format!("{kind:?}")))
            {
                continue;
            }
            let per_call = rows * (cols / kind.block()) * kind.block_bytes();
            // at most 1024 matrices, so 2n passes (two timestamps each) fit the 4096-query limit of a query set
            let n = (WORKING_SET / per_call as u64).clamp(2, 1024) as usize;
            let datas: Vec<Vec<u8>> = (0..n)
                .map(|_| kquant_rows(&mut rng, kind, rows, cols, 0.05))
                .collect();
            let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
            // device: quantise the activation once, then one matvec step per matrix (rotated)
            let xb = ops.buf_f32(&x).expect("buffer");
            let act = kind.act();
            let qa = ops.buf_zero(cols as u64).expect("buffer");
            let da = ops
                .buf_zero((cols / act.block() * 4) as u64)
                .expect("buffer");
            let y = ops.buf_zero((rows * 4) as u64).expect("buffer");
            let mut pre = Graph::new();
            pre.push(ops.quantize_act(act, &xb, &qa, &da, cols as u32));
            pre.execute(&gpu, None).expect("warm-up submission");
            gpu.wait().expect("wait");
            let wbufs: Vec<wgpu::Buffer> = datas.iter().map(|d| gpu.upload(d)).collect();
            // one step per matrix; the timed passes repeat them (clones share the GPU objects, no new buffers)
            let once: Vec<_> = wbufs
                .iter()
                .map(|w| ops.matvec_kind(kind, w, &qa, &da, &y, rows as u32, cols as u32))
                .collect();
            let steps: Vec<_> = once.iter().chain(once.iter()).cloned().collect();
            // two full rotations before timing, so the clocks are up
            let _ = step_spans_ns(&gpu, &steps).expect("warm");
            let _ = step_spans_ns(&gpu, &steps).expect("warm");
            let spans = step_spans_ns(&gpu, &steps).expect("spans");
            let gpu_ns = median(spans.iter().map(|(b, e)| e - b).collect());
            let gbs = per_call as f64 / gpu_ns;
            peak_proc = peak_proc.max(my_vram_bytes());

            // CPU: the reference matrices (the same bytes), rotated the same way
            let cpu_mats: Vec<Matrix> = datas
                .iter()
                .map(|d| Matrix::new(d, kind.ggml(), rows, cols).expect("cpu matrix"))
                .collect();
            let mut out = vec![0f32; rows];
            for m in cpu_mats.iter().take(3) {
                m.matvec(&x, &mut out);
            }
            let mut cpu = Vec::new();
            for i in 0..(4 * n).max(40) {
                let t = Instant::now();
                cpu_mats[i % n].matvec(&x, &mut out);
                cpu.push(t.elapsed().as_secs_f64() * 1e9);
            }
            let cpu_ns = median(cpu);
            let shape = format!("{rows}x{cols}");
            println!(
                "{:<8} {:>12} {:>5} {:>10} {:>9.1} {:>9.4} {:>8.1} {:>9.1}% {:>9.1} {:>9.1} {:>7.2}x",
                format!("{kind:?}"),
                shape,
                n,
                per_call,
                gpu_ns / 1e3,
                gpu_ns * 1e3 / (rows * cols) as f64,
                gbs,
                100.0 * gbs / PEAK_GBS,
                cpu_ns / 1e3,
                per_call as f64 / cpu_ns,
                cpu_ns / gpu_ns
            );
            // The protocol's invariants (S19-R032), asserted so a silent harness fault cannot produce a plausible
            // number: the rotation is cache-cold (at least two matrices, and the steps are the two rotations), every
            // step was timed, and the derived per-call figures are finite and positive. The *measured* throughput is
            // hardware- and load-dependent and is printed, not asserted.
            assert_eq!(n, (WORKING_SET / per_call as u64).clamp(2, 1024) as usize); // the rotation formula
            assert!(n >= 2, "{kind:?}: a rotation needs at least two matrices");
            assert_eq!(spans.len(), steps.len(), "{kind:?}: a step was not timed");
            assert!(
                gpu_ns > 0.0 && gbs.is_finite() && gbs > 0.0,
                "{kind:?}: bad device timing"
            );
            assert!(cpu_ns > 0.0, "{kind:?}: bad CPU timing");
            assert_eq!(per_call, rows * (cols / kind.block()) * kind.block_bytes());
            drop(wbufs);
            drop(once);
            drop(steps);
            // wgpu frees a dropped buffer only after the queue has finished with it: wait, so the next kind's upload
            // does not stack on this one (the process VRAM budget, S19-R020)
            gpu.wait().expect("wait");
        }
    }
    let card1 = after_upload_card(&vram_card);
    println!(
        "VRAM after: this process {:.0} MB (peak sampled during the run {:.0} MB), card-wide {:.0} MB; budget 1.5 GiB = 1610 MB",
        my_vram_bytes() as f64 / 1e6,
        peak_proc as f64 / 1e6,
        card1 as f64 / 1e6
    );
}

/// Median of a non-empty list (the list is sorted in place).
fn median_of(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// The multi-layer graph against the chained CPU reference, timed (spec S19-R045). Shape: 2048 hidden, 16 query heads, 2
/// KV heads, head dim 128, 4096-wide dense FFN; four layers (dense Q8_0, MoE with Q4_K experts, dense Q8_0, MoE with
/// Q8_0 router and 64 experts of width 512, top-8), a Q6_K head over 4096 rows. Every token reads each layer's weights
/// once (about 0.5 GB of weights, about 8 times the 64 MB last-level cache), so the weights are cold per token; the
/// experts actually read are the routed ones. The device path is one submission per token (`Stack::forward`): wall time
/// is write, submit, wait and readback; the GPU pass is the timestamp of the same graph re-run. The CPU reference runs
/// the same layers and head on its own state, with the engine's routing (no forced selection), on the same embedding
/// sequence (the device's tokens). Medians over 40 measured tokens after 2 warm-up tokens. Process VRAM is read before,
/// after and at the peak of the run. Run alone: `cargo test -p strata-gpu --release --test bench bench_stack -- --ignored --nocapture`.
// covers S19-R045
#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn bench_stack() {
    use crate::common::layer_ref::{CpuLayer, Weights};
    use crate::common::moe_ref::{MoeCpu, Owned, RouterMode};
    use strata_engine::ops::rms_norm_weighted;
    use strata_gpu::{
        AttnKinds, Head, LayerKinds, LayerShape, MoeKinds, MoeShape, Ops, RouterType, Stack,
        StackLayer, WeightKind,
    };
    let Some(gpu) = gpu_or_skip("bench_stack") else {
        return;
    };
    let info = gpu.info();
    println!(
        "adapter: {} | driver: {} | timestamps: {} | cpu threads: {} | cpu simd (AVX2): {}",
        info.name,
        info.driver_info,
        gpu.timestamps(),
        rayon::current_num_threads(),
        strata_gguf::vecdot::simd_enabled()
    );
    let (e, nh, nkv, hd, mc, eps, rope) = (
        2048usize, 16usize, 2usize, 128usize, 512usize, 1e-6f32, 10_000f32,
    );
    let lshape = |ffn: usize| LayerShape {
        n_embd: e,
        n_head: nh,
        n_kv_head: nkv,
        head_dim: hd,
        ffn,
        max_ctx: mc,
        eps,
        rope_base: rope,
        arch: Default::default(),
    };
    let (dense_shape, moe_a, moe_b) = (
        lshape(4096),
        MoeShape {
            layer: lshape(512),
            n_expert: 64,
            n_used: 8,
            norm: true,
            shared_ffn: 0,
            router: RouterType::F32,
        },
        MoeShape {
            layer: lshape(512),
            n_expert: 64,
            n_used: 8,
            norm: true,
            shared_ffn: 0,
            router: RouterType::Q8_0,
        },
    );
    let dense_k = LayerKinds::all(WeightKind::Q8_0);
    let moe_a_k = MoeKinds {
        attn: AttnKinds::all(WeightKind::Q8_0),
        gate: WeightKind::Q4K,
        up: WeightKind::Q4K,
        down: WeightKind::Q4K,
        sh_gate: WeightKind::Q8_0,
        sh_up: WeightKind::Q8_0,
        sh_down: WeightKind::Q8_0,
    };
    let moe_b_k = MoeKinds {
        attn: AttnKinds::all(WeightKind::Q8_0),
        gate: WeightKind::Iq3S,
        up: WeightKind::Iq3S,
        down: WeightKind::Iq3S,
        sh_gate: WeightKind::Q8_0,
        sh_up: WeightKind::Q8_0,
        sh_down: WeightKind::Q8_0,
    };
    let mut rng = Rng::new(0x5_7AC);
    let w0 = Weights::random_kinds(&mut rng, &dense_shape, dense_k);
    let w1 = Owned::random_kinds(&mut rng, &moe_a, RouterMode::Random, moe_a_k);
    let w2 = Weights::random_kinds(&mut rng, &dense_shape, dense_k);
    let w3 = Owned::random_kinds(&mut rng, &moe_b, RouterMode::Random, moe_b_k);
    let norm: Vec<f32> = unit_vec(&mut rng, e)
        .iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let vocab = 4096usize;
    let head_w = kquant_rows(&mut rng, WeightKind::Q6K, vocab, e, 2e-3);
    let emb = unit_vec(&mut rng, vocab * e);
    let ops = Ops::new(&gpu);
    let specs = [
        StackLayer::Dense {
            shape: dense_shape,
            w: w0.view(),
        },
        StackLayer::Moe {
            shape: moe_a,
            residency: None,
            w: w1.view(),
        },
        StackLayer::Dense {
            shape: dense_shape,
            w: w2.view(),
        },
        StackLayer::Moe {
            shape: moe_b,
            residency: None,
            w: w3.view(),
        },
    ];
    let head = Head {
        kind: WeightKind::Q6K,
        vocab,
        norm: &norm,
        w: &head_w,
        eps,
    };
    // Before: the same four layers as separate single-layer harnesses, each with its own arena (S19-R039). Built, read,
    // dropped; their bytes are counted and their VRAM returned before the stack is built.
    let before_sep = gpu.created_bytes();
    let mut sep_arena = 0u64;
    let vram_pre_sep = process_vram_bytes();
    for cycle in 0..2 {
        {
            let d = DenseLayer::new(&ops, dense_shape, &w0.view()).expect("dense layer");
            sep_arena += d.scratch_bytes();
            let m = MoeLayer::new(&ops, moe_a, &w1.view()).expect("moe layer");
            sep_arena += m.scratch_bytes();
            let d2 = DenseLayer::new(&ops, dense_shape, &w2.view()).expect("dense layer");
            sep_arena += d2.scratch_bytes();
            let m2 = MoeLayer::new(&ops, moe_b, &w3.view()).expect("moe layer");
            sep_arena += m2.scratch_bytes();
        }
        gpu.wait()
            .expect("wait after the separate layers were dropped");
        println!(
            "separate layers, cycle {cycle}: process VRAM {:.0} MB before, {:.0} MB after the drop and a wait",
            vram_pre_sep as f64 / 1e6,
            process_vram_bytes() as f64 / 1e6
        );
    }
    sep_arena /= 2;
    let sep_bytes = (gpu.created_bytes() - before_sep) / 2;
    let vram0 = process_vram_bytes();
    let before = gpu.created_bytes();
    let mut stack = Stack::new(&ops, &specs, &head, false).expect("stack");
    let mut vram_peak = process_vram_bytes();
    let mem = stack.memory();
    println!(
        "built: {} layers, {} dispatches per token, {:.1} MB created ({:.1} MB weights, {:.1} MB KV, {:.2} MB arena, {:.2} MB per-layer), process VRAM {:.0} -> {:.0} MB",
        specs.len(),
        stack.dispatches(),
        (gpu.created_bytes() - before) as f64 / 1e6,
        mem.weights as f64 / 1e6,
        mem.kv as f64 / 1e6,
        mem.arena as f64 / 1e6,
        mem.per_layer as f64 / 1e6,
        vram0 as f64 / 1e6,
        process_vram_bytes() as f64 / 1e6
    );
    println!(
        "arena before/after (S19-R039): four separate layers hold {sep_arena} bytes of arena and created {sep_bytes} bytes in all; the stack holds {} bytes of arena and created {:.0} bytes in all",
        mem.arena,
        gpu.created_bytes() - before
    );
    let head_mat = Matrix::new(&head_w, WeightKind::Q6K.ggml(), vocab, e).expect("head");
    let mut cpus: Vec<enum_cpu::Cpu> = vec![
        enum_cpu::Cpu::Dense(Box::new(CpuLayer::new(dense_shape, w0.view()))),
        enum_cpu::Cpu::Moe(Box::new(MoeCpu::new(moe_a, w1.view()))),
        enum_cpu::Cpu::Dense(Box::new(CpuLayer::new(dense_shape, w2.view()))),
        enum_cpu::Cpu::Moe(Box::new(MoeCpu::new(moe_b, w3.view()))),
    ];
    let (warm, n) = (2usize, 40usize);
    let (mut wall, mut gpu_t, mut cpu_t) = (Vec::new(), Vec::new(), Vec::new());
    let mut x: Vec<f32> = emb[..e].to_vec();
    for t in 0..warm + n {
        let t0 = Instant::now();
        let out = stack.forward(&gpu, &x).expect("forward");
        let w = t0.elapsed().as_secs_f64() * 1e6;
        let g = stack.time_last_token(&gpu).expect("timing");
        let t1 = Instant::now();
        let mut cur = x.clone();
        for c in cpus.iter_mut() {
            cur = match c {
                enum_cpu::Cpu::Dense(l) => l.forward(&cur, t as u32).0,
                enum_cpu::Cpu::Moe(l) => l.chain(&cur, t as u32, None).out,
            };
        }
        let mut hn = vec![0f32; e];
        rms_norm_weighted(&cur, &norm, eps, &mut hn);
        let mut logits = vec![0f32; vocab];
        head_mat.matvec(&hn, &mut logits);
        std::hint::black_box(&logits);
        let c = t1.elapsed().as_secs_f64() * 1e6;
        vram_peak = vram_peak.max(process_vram_bytes());
        if t >= warm {
            wall.push(w);
            cpu_t.push(c);
            if let Some(ns) = g {
                gpu_t.push(ns / 1e3);
            }
        }
        x = emb[out.token as usize * e..(out.token as usize + 1) * e].to_vec();
    }
    let (mw, mc_, mcpu) = (
        median_of(&mut wall),
        median_of(&mut gpu_t),
        median_of(&mut cpu_t),
    );
    println!(
        "per token (median of {n}): device wall {mw:.0} us, device GPU pass {mc_:.0} us (timestamps, warm rerun); CPU chain (4 layers + head) {mcpu:.0} us; wall speedup {:.1}x, GPU pass {:.1}x",
        mcpu / mw,
        mcpu / mc_
    );
    println!(
        "process VRAM: peak {:.0} MB during the run (budget 1610 MB), end {:.0} MB; card-wide {:.0} MB",
        vram_peak as f64 / 1e6,
        process_vram_bytes() as f64 / 1e6,
        after_upload_card(&vram_used_path()) as f64 / 1e6
    );
}

/// The CPU layers of [`bench_stack`] (kept apart so the bench's own names stay readable).
mod enum_cpu {
    use crate::common::layer_ref::CpuLayer;
    use crate::common::moe_ref::MoeCpu;

    pub enum Cpu<'a> {
        Dense(Box<CpuLayer<'a>>),
        Moe(Box<MoeCpu<'a>>),
    }
}
