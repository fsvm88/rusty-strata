//! Wall-clock timing of the HIP backend on the real Qwen3-30B-A3B Q4_K_M file against the CPU engine (hand-run; ignored).
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf STRATA_HIP_BUDGET_MIB=5500 \
//!     cargo test --release -p strata-hip --test bench_hip -- --ignored --nocapture
//! ```
//! A measurement, not an assertion: it prints ms/token for the CPU engine and for the HIP split at the budget, over a
//! 48-token prompt fed token by token (prompt throughput without batching) and 16 more tokens (decode).
#![allow(missing_docs)]

mod common;
use common::argmax_u32;
use std::time::Instant;

use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::KvPlan;
use strata_hip::moe::{HipMoe, MoeFamily, plan_split};

// covers S19-R082 (timing on HIP)
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run"]
fn the_real_qwen3_file_timing_on_hip_and_cpu() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5500);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let prompt: Vec<u32> = (0..48u32).map(|i| 100 + (i * 37) % 5000).collect();
    let decode = 16usize;

    let cpu = Qwen3Moe::load(&set).expect("cpu");
    let mut st = cpu.new_state();
    let t = Instant::now();
    let mut last = Vec::new();
    for &tok in &prompt {
        last = cpu.forward(&mut st, tok).expect("cpu forward");
    }
    let cpu_prompt = t.elapsed();
    let t = Instant::now();
    let mut cpu_tokens = Vec::new();
    for _ in 0..decode {
        let next = argmax_u32(&last);
        cpu_tokens.push(next);
        last = cpu.forward(&mut st, next).expect("cpu forward");
    }
    let cpu_decode = t.elapsed();

    let hip = Hip::open().expect("HIP");
    let split = plan_split(
        &set,
        128,
        budget_mib << 20,
        MoeFamily::Qwen3,
        KvPlan::default(),
    )
    .expect("split");
    let mut model = HipMoe::load_split(hip, &set, 128, split, MoeFamily::Qwen3).expect("hip");
    let t = Instant::now();
    let mut last = Vec::new();
    for &tok in &prompt {
        last = model.forward(tok).expect("hip forward");
    }
    let hip_prompt = t.elapsed();
    // the same prompt through `prefill` (no logits: the head is skipped)
    model.reset();
    let t = Instant::now();
    model.prefill(&prompt[..prompt.len() - 1]).expect("prefill");
    model.forward(prompt[prompt.len() - 1]).expect("last");
    let hip_prefill = t.elapsed();
    model.reset();
    for &tok in &prompt {
        last = model.forward(tok).expect("hip forward");
    }
    let t = Instant::now();
    let mut hip_tokens = Vec::new();
    for _ in 0..decode {
        let next = argmax_u32(&last);
        hip_tokens.push(next);
        last = model.forward(next).expect("hip forward");
    }
    let hip_decode = t.elapsed();

    let ms = |d: std::time::Duration, n: usize| d.as_secs_f64() * 1000.0 / n as f64;
    eprintln!(
        "split {split} of {} layers under {budget_mib} MiB\n\
         CPU  prompt {:.1} ms/token ({:.2} tok/s), decode {:.1} ms/token ({:.2} tok/s)\n\
         HIP  prefill (no head) {:.1} ms/token ({:.2} tok/s)\n\
         HIP  prompt {:.1} ms/token ({:.2} tok/s), decode {:.1} ms/token ({:.2} tok/s)\n\
         greedy continuations equal: {}",
        model.total_layers(),
        ms(cpu_prompt, prompt.len()),
        1000.0 / ms(cpu_prompt, prompt.len()),
        ms(cpu_decode, decode),
        1000.0 / ms(cpu_decode, decode),
        ms(hip_prefill, prompt.len()),
        1000.0 / ms(hip_prefill, prompt.len()),
        ms(hip_prompt, prompt.len()),
        1000.0 / ms(hip_prompt, prompt.len()),
        ms(hip_decode, decode),
        1000.0 / ms(hip_decode, decode),
        cpu_tokens == hip_tokens
    );
}

// covers S08-R010 (expert offload on HIP)
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run"]
fn the_real_qwen3_file_with_offloaded_experts() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let expert_mib: u64 = std::env::var("STRATA_HIP_EXPERT_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let prompt: Vec<u32> = (0..48u32).map(|i| 100 + (i * 37) % 5000).collect();
    let cpu = Qwen3Moe::load(&set).expect("cpu");
    let mut st = cpu.new_state();
    let mut want = Vec::new();
    for &tok in &prompt {
        want = cpu.forward(&mut st, tok).expect("cpu forward");
    }
    let hip = Hip::open().expect("HIP");
    let t = Instant::now();
    let mut model =
        HipMoe::load_offload(hip, &set, 128, expert_mib << 20, MoeFamily::Qwen3).expect("offload");
    let load = t.elapsed();
    let t = Instant::now();
    model.prefill(&prompt[..prompt.len() - 1]).expect("prefill");
    let mut last = model.forward(prompt[prompt.len() - 1]).expect("last");
    let prefill = t.elapsed();
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs()));
    let worst = last
        .iter()
        .zip(&want)
        .fold(0f32, |a, (&g, &w)| a.max((g - w).abs() / scale));
    let t = Instant::now();
    for _ in 0..16 {
        let next = argmax_u32(&last);
        last = model.forward(next).expect("forward");
    }
    let decode = t.elapsed();
    eprintln!(
        "offload: {} MiB of experts in host memory, {expert_mib} MiB resident; load {:.1}s\n\
         prompt {:.1} ms/token, decode {:.1} ms/token ({:.2} tok/s); last prompt row worst relative vs CPU {worst:e}, top-1 equal {}",
        model.offloaded_bytes() >> 20,
        load.as_secs_f64(),
        prefill.as_secs_f64() * 1000.0 / prompt.len() as f64,
        decode.as_secs_f64() * 1000.0 / 16.0,
        16.0 / decode.as_secs_f64(),
        argmax_u32(&want) == argmax_u32(&last)
    );
}

// covers S07-R005 (measured saving on HIP)
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run"]
fn the_kv_window_saves_video_memory_and_costs_decode_time() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let context = 16384usize;
    let prompt: Vec<u32> = (0..600u32).map(|i| 100 + (i * 37) % 5000).collect();
    let mut rows = Vec::new();
    for window in [None, Some(256usize)] {
        let hip = Hip::open().expect("HIP");
        hip.set_kv_window(window);
        let before = hip.free_bytes_now().unwrap();
        let mut m = HipMoe::load_split(hip, &set, context, 6, MoeFamily::Qwen3).expect("model");
        let after = m.hip().free_bytes_now().unwrap();
        m.prefill(&prompt).expect("prefill");
        let t = Instant::now();
        for i in 0..8u32 {
            m.forward(prompt[i as usize] % 1000).expect("forward");
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / 8.0;
        rows.push((window, (before - after) >> 20, ms));
    }
    for (w, mib, ms) in rows {
        eprintln!(
            "window {w:?}: model + KV for 6 layers at context {context}: {mib} MiB of video memory; decode at 600 cached cells {ms:.1} ms/token"
        );
    }
}

/// Median and range of repeated timings.
fn stats(mut v: Vec<f64>) -> String {
    v.sort_by(|a, b| a.total_cmp(b));
    format!(
        "median {:.1} (min {:.1}, max {:.1}) over {} runs",
        v[v.len() / 2],
        v[0],
        v[v.len() - 1],
        v.len()
    )
}

/// Five repetitions of prompt and decode timing on one loaded model per configuration, with the machine's load average
/// printed first (hand-run). Prompt = 48 tokens through `prefill`, decode = 16 greedy tokens after it.
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run"]
fn the_real_qwen3_file_repeated_timing() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    eprintln!(
        "load average: {}",
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let prompt: Vec<u32> = (0..48u32).map(|i| 100 + (i * 37) % 5000).collect();
    let reps = 5usize;
    // the CPU engine
    let cpu = Qwen3Moe::load(&set).expect("cpu");
    let (mut cp, mut cd) = (Vec::new(), Vec::new());
    for _ in 0..reps {
        let mut st = cpu.new_state();
        let t = Instant::now();
        let mut last = Vec::new();
        for &tok in &prompt {
            last = cpu.forward(&mut st, tok).expect("cpu");
        }
        cp.push(t.elapsed().as_secs_f64() * 1000.0 / prompt.len() as f64);
        let t = Instant::now();
        for _ in 0..16 {
            last = cpu.forward(&mut st, argmax_u32(&last)).expect("cpu");
        }
        cd.push(t.elapsed().as_secs_f64() * 1000.0 / 16.0);
    }
    eprintln!(
        "CPU engine      prompt ms/token {}; decode ms/token {}",
        stats(cp),
        stats(cd)
    );
    let configs: [(&str, Option<u64>, u64); 3] = [
        ("13/48 layers (5500 MiB)", None, 5500),
        ("35/48 layers (13000 MiB)", None, 13000),
        ("48/48, 8192 MiB experts", Some(8192), 0),
    ];
    for (name, offload, budget) in configs {
        let hip = Hip::open().expect("HIP");
        let mut m = match offload {
            Some(mib) => {
                HipMoe::load_offload(hip, &set, 256, mib << 20, MoeFamily::Qwen3).expect("offload")
            }
            None => {
                let split =
                    plan_split(&set, 256, budget << 20, MoeFamily::Qwen3, KvPlan::default())
                        .expect("split");
                HipMoe::load_split(hip, &set, 256, split, MoeFamily::Qwen3).expect("hip")
            }
        };
        let (mut pp, mut dd) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            m.prefill(&prompt[..prompt.len() - 1]).expect("prefill");
            let mut last = m.forward(prompt[prompt.len() - 1]).expect("last");
            pp.push(t.elapsed().as_secs_f64() * 1000.0 / prompt.len() as f64);
            let t = Instant::now();
            for _ in 0..16 {
                last = m.forward(argmax_u32(&last)).expect("forward");
            }
            dd.push(t.elapsed().as_secs_f64() * 1000.0 / 16.0);
        }
        eprintln!(
            "HIP {name:26} prompt ms/token {}; decode ms/token {}",
            stats(pp),
            stats(dd)
        );
    }
    eprintln!(
        "load average after: {}",
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
}
