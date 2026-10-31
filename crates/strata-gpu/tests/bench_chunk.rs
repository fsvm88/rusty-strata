//! S19-R109 measurement: prompt throughput of the tiled (chunk) prefill against the S19-R106 staged path, on a
//! synthetic qwen3moe file (ignored by default: `cargo test -p strata-gpu --release --test bench_chunk -- --ignored
//! --nocapture`). The real-file measurement (Qwen3-30B-A3B Q4_K_M) needs the user's go-ahead for the VRAM budget and
//! is not run here.
mod common;

use std::time::Instant;

use common::fixture::{self, Cfg, Family};
use common::{gpu_or_skip, process_vram_bytes};
use strata_gguf::GgmlType;
use strata_gpu::{EngineOptions, Gpu, HybridEngine, KQ_MAX_T, Split};

/// The synthetic benchmark shape: four MoE layers, width 1024, 32 experts, Q4_K weights (the real file's kind).
fn config() -> Cfg {
    Cfg {
        n_layer: 4,
        e: 1024,
        nh: 8,
        nkv: 4,
        hd: 128,
        nff: 1024,
        ne: 32,
        k: 4,
        vocab: 512,
        weight: GgmlType::Q4K,
        embed: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_0301)
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    v[v.len() / 2]
}

/// Prompt tokens per second over `runs` prefills of `prompt.len()` tokens, each followed by a wait (the numbers
/// include the readback waits the engine does; nothing is read back during a head-stack prefill).
fn measure(gpu: &Gpu, eng: &mut HybridEngine, prompt: &[u32], runs: usize) -> f64 {
    let mut tps = Vec::new();
    for _ in 0..runs {
        eng.reset();
        let t = Instant::now();
        eng.prefill_prefix(gpu, prompt).expect("prefill");
        gpu.wait().expect("wait");
        tps.push(prompt.len() as f64 / t.elapsed().as_secs_f64());
    }
    median(tps)
}

// covers S19-R109
#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn bench_chunk_prefill() {
    let Some(gpu) = gpu_or_skip("bench_chunk_prefill") else {
        return;
    };
    let info = gpu.info();
    println!(
        "adapter: {} | driver: {} ({}) | backend: {:?} | wgpu 30.0.1",
        info.name, info.driver, info.driver_info, info.backend
    );
    let set = strata_gguf::GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
    let prompt: Vec<u32> = (1..=127u32).map(|t| (t * 7) % 512).collect();
    let base = process_vram_bytes();
    for t in [None, Some(1usize), Some(2), Some(4), Some(8), Some(16)] {
        let opts = EngineOptions {
            budget: u64::MAX,
            kv_capacity: 256,
        };
        let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(4)).expect("load");
        if let Some(t) = t {
            eng.build_chunk(&gpu, t).expect("chunk graph");
            assert_eq!(eng.chunk_capacity(), Some(t));
        }
        let tps = measure(&gpu, &mut eng, &prompt, 3);
        let vram = process_vram_bytes().saturating_sub(base);
        println!(
            "t = {:2} ({}): {tps:9.1} prompt tok/s   [model VRAM {:.1} MiB, capacity {:?}]",
            t.unwrap_or(0),
            match t {
                None => "S19-R106 staged",
                Some(1) => "chunk kernels, one token",
                Some(_) => "tiled",
            },
            vram as f64 / (1 << 20) as f64,
            eng.chunk_capacity()
        );
    }
    println!(
        "MAX_T = {KQ_MAX_T}; four layers, width 1024, expert width 1024, 32 experts top-4, Q4_K weights, 127-token prompt"
    );
}
