//! Hand-run real-file checks of the Vulkan attention/MoE engines against the CPU engine:
//! `STRATA_REAL_QWEN3MOE=... STRATA_REAL_QWEN2MOE=... cargo test -p strata-vulkan --release --test moe_real -- --ignored --nocapture --test-threads=1`
//! Optional `STRATA_REAL_PREFILL_SPEED=1` runs `STRATA_REAL_PREFILL_TOKENS` (default 512) prompt tokens three times
//! from a reset engine after the parity check. Optional `STRATA_REAL_SPEED=1` runs a calibrated ~10 s decode workload three times after the parity check;
//! `STRATA_REAL_RESET=1` resets the engine before each of the three runs (the same low-context workload each time),
//! and `STRATA_REAL_STEPS=N` fixes the tokens per run instead of calibrating.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use strata_gguf::GgufSet;

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn prompt() -> Vec<u32> {
    std::env::var("STRATA_REAL_TOKENS")
        .ok()
        .map(|s| {
            s.split(',')
                .map(|t| t.trim().parse().expect("token id"))
                .collect()
        })
        .unwrap_or_else(|| vec![760, 6511, 314, 9338, 369])
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    })
}

fn speed<V: FnMut(Option<u32>)>(name: &str, mut step: V, vocab: usize) {
    if std::env::var_os("STRATA_REAL_SPEED").is_none() {
        return;
    }
    for i in 0..8u32 {
        step(Some(i % vocab as u32));
    }
    let t = std::time::Instant::now();
    let cal = 20usize;
    for i in 0..cal {
        step(Some((i * 17 + 5) as u32 % vocab as u32));
    }
    let per = t.elapsed().as_secs_f64() / cal as f64;
    let steps = std::env::var("STRATA_REAL_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| (10.0 / per).clamp(20.0, 2000.0) as usize);
    eprintln!(
        "{name}: calibrated {:.2} ms/token -> {} steps per run",
        per * 1000.0,
        steps
    );
    let reset_each = std::env::var_os("STRATA_REAL_RESET").is_some();
    for run in 0..3 {
        if reset_each {
            step(None);
        }
        let t = std::time::Instant::now();
        for i in 0..steps {
            step(Some(((i * 17 + 5) % vocab) as u32));
        }
        let dt = t.elapsed().as_secs_f64();
        eprintln!(
            "{name} speed run {run}: {} tokens in {dt:.3} s = {:.2} ms/token, {:.2} tok/s",
            steps,
            dt * 1000.0 / steps as f64,
            steps as f64 / dt
        );
    }
}

fn prefill_speed<V: FnMut(Option<&[u32]>)>(name: &str, mut run: V, vocab: usize, max_ctx: usize) {
    if std::env::var_os("STRATA_REAL_PREFILL_SPEED").is_none() {
        return;
    }
    let n: usize = std::env::var("STRATA_REAL_PREFILL_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(512)
        .min(max_ctx.max(1));
    let tokens: Vec<u32> = (0..n)
        .map(|i| ((i * 17 + 5) % vocab.max(1)) as u32)
        .collect();
    for r in 0..3 {
        run(None);
        let t = std::time::Instant::now();
        run(Some(&tokens));
        let dt = t.elapsed().as_secs_f64();
        eprintln!(
            "{name} prefill run {r}: {n} tokens in {dt:.3} s = {:.2} ms/token, {:.2} tok/s",
            dt * 1000.0 / n.max(1) as f64,
            n as f64 / dt
        );
    }
}

macro_rules! real_test {
    ($test_name:ident, $env:literal, $label:literal, $cpu_ty:path, $vk_ty:path) => {
        #[test]
        #[ignore = "needs the real file env var and the card"]
        fn $test_name() {
            let Ok(path) = std::env::var($env) else {
                eprintln!("SKIP: {} is not set", $env);
                return;
            };
            let set = GgufSet::open(Path::new(&path)).expect("open real file");
            let cpu = <$cpu_ty>::load(&set).expect("cpu load");
            let tokens = prompt();
            let mut st = cpu.new_state();
            let want = cpu.forward_batch(&mut st, &tokens).expect("cpu prefill");
            let max_ctx = std::env::var("STRATA_REAL_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2048usize);
            let mut vk = <$vk_ty>::open(&set, max_ctx).expect("vulkan open");
            let got = vk.prefill(&tokens).expect("vulkan prefill");
            let err = rel(&got, &want);
            eprintln!(
                "{}: prefill {} tokens rel {err:.3e}, top cpu {} vk {}",
                $label,
                tokens.len(),
                argmax(&want),
                argmax(&got)
            );
            assert_eq!(
                argmax(&got),
                argmax(&want),
                "{} top-1 after prefill",
                $label
            );
            let mut cl = want;
            let mut vl = got;
            for step in 0..4 {
                let a = argmax(&cl) as u32;
                let b = argmax(&vl) as u32;
                assert_eq!(a, b, "{} greedy step {step}", $label);
                cl = cpu.forward_batch(&mut st, &[a]).expect("cpu step");
                vl = vk.step(b).expect("vk step");
            }
            eprintln!("{}: 4 greedy continuation tokens equal", $label);
            let vocab = vk.vocab();
            speed(
                $label,
                |cmd| match cmd {
                    Some(t) => {
                        let _ = vk.step(t).expect("vk step");
                    }
                    None => vk.reset().expect("vk reset"),
                },
                vocab,
            );
            prefill_speed(
                $label,
                |cmd| match cmd {
                    Some(tokens) => {
                        let _ = vk.prefill(tokens).expect("vk prefill");
                    }
                    None => vk.reset().expect("vk reset"),
                },
                vocab,
                max_ctx,
            );
        }
    };
}

real_test!(
    qwen3moe_real_matches_cpu,
    "STRATA_REAL_QWEN3MOE",
    "qwen3moe",
    strata_engine::qwen3moe::Qwen3Moe,
    strata_vulkan::Qwen3Vk
);
real_test!(
    qwen3_dense_real_matches_cpu,
    "STRATA_REAL_QWEN3_DENSE",
    "qwen3 dense",
    strata_engine::qwen3moe::Qwen3Moe,
    strata_vulkan::Qwen3Vk
);
real_test!(
    qwen2moe_real_matches_cpu,
    "STRATA_REAL_QWEN2MOE",
    "qwen2moe",
    strata_engine::qwen2moe::Qwen2Moe,
    strata_vulkan::Qwen2Vk
);
real_test!(
    mixtral_real_matches_cpu,
    "STRATA_REAL_MIXTRAL",
    "mixtral",
    strata_engine::mixtral::Mixtral,
    strata_vulkan::MixtralVk
);
real_test!(
    qwen35moe_real_matches_cpu,
    "STRATA_REAL_QWEN35",
    "qwen35moe",
    strata_engine::model::Qwen35Moe,
    strata_vulkan::Qwen35Vk
);
real_test!(
    qwen35_dense_real_matches_cpu,
    "STRATA_REAL_QWEN35_DENSE",
    "qwen35 dense",
    strata_engine::model::Qwen35Moe,
    strata_vulkan::Qwen35Vk
);
real_test!(
    deepseek2_real_matches_cpu,
    "STRATA_REAL_DEEPSEEK2",
    "deepseek2",
    strata_engine::deepseek2::Deepseek2,
    strata_vulkan::Deepseek2Vk
);
real_test!(
    lfm2_real_matches_cpu,
    "STRATA_REAL_LFM2",
    "lfm2",
    strata_engine::lfm2::Lfm2Moe,
    strata_vulkan::Lfm2Vk
);
real_test!(
    granite_real_matches_cpu,
    "STRATA_REAL_GRANITE",
    "granite",
    strata_engine::granitehybrid::GraniteHybrid,
    strata_vulkan::GraniteVk
);
real_test!(
    bailing_real_matches_cpu,
    "STRATA_REAL_BAILING",
    "bailing",
    strata_engine::bailingmoe3::BailingMoe3,
    strata_vulkan::BailingVk
);
real_test!(
    gemma4_real_matches_cpu,
    "STRATA_REAL_GEMMA4",
    "gemma4",
    strata_engine::gemma4::Gemma4,
    strata_vulkan::Gemma4Vk
);
real_test!(
    nemotron_real_matches_cpu,
    "STRATA_REAL_NEMOTRON",
    "nemotron",
    strata_engine::nemotron_h::NemotronH,
    strata_vulkan::NemotronVk
);
