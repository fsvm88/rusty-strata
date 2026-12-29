//! Hand-run real-file check of the Vulkan `gpt-oss` engine against the CPU engine:
//! `STRATA_REAL_GPTOSS=/var/lib/strata/Strata-data/models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf \
//!      cargo test -p strata-vulkan --release --test gptoss_real -- --ignored --nocapture --test-threads=1`
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use strata_engine::gptoss::GptOss;
use strata_gguf::GgufSet;
use strata_vulkan::GptOssVk;

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
#[ignore = "needs STRATA_REAL_GPTOSS and the card"]
fn gptoss_real_matches_cpu_and_measures() {
    let path = std::env::var("STRATA_REAL_GPTOSS").expect("STRATA_REAL_GPTOSS");
    let set = GgufSet::open(Path::new(&path)).expect("open real file");
    let cpu = GptOss::load(&set).expect("cpu load");
    eprintln!(
        "gpt-oss real: layers {} e {} heads {} kv {} hd {} experts {} used {} nff {} swa {}",
        cpu.hp.n_layer,
        cpu.hp.n_embd,
        cpu.hp.n_head,
        cpu.hp.n_head_kv,
        cpu.hp.head_dim,
        cpu.hp.n_expert,
        cpu.hp.n_expert_used,
        cpu.hp.n_ff_exp,
        cpu.hp.n_swa
    );
    let tokens: Vec<u32> = std::env::var("STRATA_REAL_GPTOSS_TOKENS")
        .ok()
        .map(|s| {
            s.split(',')
                .map(|t| t.trim().parse().expect("token id"))
                .collect()
        })
        .unwrap_or_else(|| vec![760, 6511, 314, 9338, 369]);
    let mut st = cpu.new_state();
    let t0 = std::time::Instant::now();
    let want = cpu.forward_batch(&mut st, &tokens).expect("cpu prefill");
    let t_cpu = t0.elapsed();
    let t1 = std::time::Instant::now();
    let mut vk = GptOssVk::open(&set, 256).expect("vulkan open");
    let open_t = t1.elapsed();
    let t2 = std::time::Instant::now();
    let got = vk.prefill(&tokens).expect("vulkan prefill");
    let t_vk = t2.elapsed();
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let rel = got.iter().zip(&want).fold(0f64, |m, (a, b)| {
        m.max(f64::from((a - b).abs()) / f64::from(scale))
    });
    eprintln!(
        "prefill {} tokens: rel {rel:.3e} top cpu {} vk {}; cpu {t_cpu:?} ({:.2} tok/s) open {open_t:?} vulkan {t_vk:?} ({:.2} tok/s)",
        tokens.len(),
        argmax(&want),
        argmax(&got),
        tokens.len() as f64 / t_cpu.as_secs_f64(),
        tokens.len() as f64 / t_vk.as_secs_f64(),
    );
    assert_eq!(argmax(&got), argmax(&want), "top-1 after prompt");
    // Greedy continuation for a few tokens, CPU and Vulkan in lockstep.
    let mut cpu_logits = want.clone();
    let mut vk_logits = got;
    for step in 0..4 {
        let next_cpu = argmax(&cpu_logits) as u32;
        let next_vk = argmax(&vk_logits) as u32;
        assert_eq!(next_vk, next_cpu, "greedy step {step}");
        cpu_logits = cpu.forward(&mut st, next_cpu).expect("cpu step");
        vk_logits = vk.step(next_vk).expect("vk step");
    }
    eprintln!("greedy agreement over 4 continuation tokens");
}

#[test]
#[ignore = "needs STRATA_REAL_GPTOSS and the card"]
fn gptoss_real_decode_speed() {
    let path = std::env::var("STRATA_REAL_GPTOSS").expect("STRATA_REAL_GPTOSS");
    let set = GgufSet::open(Path::new(&path)).expect("open real file");
    let steps: usize = std::env::var("STRATA_REAL_GPTOSS_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let t_open = std::time::Instant::now();
    let mut vk = GptOssVk::open(&set, steps * 3 + 16).expect("vulkan open");
    eprintln!("open {:?}", t_open.elapsed());
    let warm: Vec<u32> = (0..8u32).collect();
    vk.prefill(&warm).expect("warm prefill");
    let reset_each = std::env::var_os("STRATA_REAL_GPTOSS_RESET").is_some();
    for run in 0..3 {
        if reset_each {
            vk.reset().expect("reset");
        }
        let t = std::time::Instant::now();
        for i in 0..steps {
            vk.step(((i * 17 + 5) % 1000) as u32).expect("step");
        }
        let dt = t.elapsed();
        eprintln!(
            "decode run {run}: {steps} tokens in {dt:?} = {:.2} ms/token, {:.2} tok/s",
            dt.as_secs_f64() * 1000.0 / steps as f64,
            steps as f64 / dt.as_secs_f64()
        );
    }
}

#[test]
#[ignore = "needs STRATA_REAL_GPTOSS and the card"]
fn gptoss_real_prefill_speed() {
    let path = std::env::var("STRATA_REAL_GPTOSS").expect("STRATA_REAL_GPTOSS");
    let set = GgufSet::open(Path::new(&path)).expect("open real file");
    let n: usize = std::env::var("STRATA_REAL_GPTOSS_PREFILL_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let mut vk = GptOssVk::open(&set, n + 16).expect("vulkan open");
    let tokens: Vec<u32> = (0..n).map(|i| ((i * 17 + 5) % 1000) as u32).collect();
    for r in 0..3 {
        vk.reset().expect("reset");
        let t = std::time::Instant::now();
        let _ = vk.prefill(&tokens).expect("prefill");
        let dt = t.elapsed().as_secs_f64();
        eprintln!(
            "gpt-oss prefill run {r}: {n} tokens in {dt:.3} s = {:.2} ms/token, {:.2} tok/s",
            dt * 1000.0 / n.max(1) as f64,
            n as f64 / dt
        );
    }
}
