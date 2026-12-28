//! Hand-run real-file check of the Vulkan Qwen4 engine against the CPU engine:
//! `STRATA_REAL_QWEN4=<Qwen4-...gguf> cargo test -p strata-vulkan --release --test qwen4_real -- --ignored --nocapture --test-threads=1`
#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use std::path::Path;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;
use strata_vulkan::Qwen4Vk;

#[test]
#[ignore = "needs STRATA_REAL_QWEN4 and the card"]
fn qwen4_real_matches_cpu() {
    let path = std::env::var("STRATA_REAL_QWEN4").expect("STRATA_REAL_QWEN4");
    let set = GgufSet::open(Path::new(&path)).expect("open real pack");
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    eprintln!(
        "loaded cpu: layers {} e {} hc {} rank {}",
        cpu.hp.n_layer, cpu.hp.n_embd, cpu.hp.hc, cpu.hp.hc_rank
    );
    let budget_mib: u64 = std::env::var("STRATA_QWEN4_CACHE_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let profile = match std::env::var("STRATA_QWEN4_PROFILE") {
        Ok(p) => {
            let bytes = std::fs::read(&p).expect("profile");
            Some(strata_engine::expert_plan::Profile::from_bytes(&bytes).expect("profile parse"))
        }
        Err(_) => None,
    };
    let opened = std::time::Instant::now();
    let mut vk =
        Qwen4Vk::open_with(&set, 64, budget_mib << 20, profile.as_ref()).expect("vulkan open");
    eprintln!(
        "opened vulkan engine in {:?}: cache {} MiB, device {:?}",
        opened.elapsed(),
        vk.expert_cache_bytes() >> 20,
        strata_vulkan::device_bytes()
    );
    let mut st = cpu.new_state();
    let tokens: Vec<u32> = match std::env::var("STRATA_QWEN4_TOKENS") {
        Ok(v) => v
            .split(',')
            .map(|t| t.trim().parse().expect("token id"))
            .collect(),
        Err(_) => vec![10, 20],
    };
    if std::env::var_os("STRATA_QWEN4_PREFILL").is_some() {
        let t0 = std::time::Instant::now();
        let want = cpu.forward_batch(&mut st, &tokens).expect("cpu batch");
        let t_cpu = t0.elapsed();
        let t1 = std::time::Instant::now();
        let got = vk.prefill(&tokens).expect("vulkan prefill");
        let t_vk = t1.elapsed();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let rel = got.iter().zip(&want).fold(0f64, |m, (a, b)| {
            m.max(f64::from((a - b).abs()) / f64::from(scale))
        });
        let stats = vk.take_expert_stats();
        eprintln!(
            "prefill {} tokens: rel {rel:.3e} top cpu {} vk {}; cpu {t_cpu:?} vk {t_vk:?} ({:.1} tok/s); hits {} misses {} MiB {}",
            tokens.len(),
            want.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap(),
            got.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap(),
            tokens.len() as f64 / t_vk.as_secs_f64(),
            stats.hits,
            stats.misses,
            stats.read_bytes >> 20
        );
        assert!(got.iter().all(|v| v.is_finite()));
        if std::env::var_os("STRATA_QWEN4_WARM").is_some() {
            vk.reset().expect("reset");
            let t2 = std::time::Instant::now();
            let warm = vk.prefill(&tokens).expect("warm prefill");
            let dt = t2.elapsed();
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let rel_warm = warm.iter().zip(&want).fold(0f64, |m, (a, b)| {
                m.max(f64::from((a - b).abs()) / f64::from(scale))
            });
            let stats = vk.take_expert_stats();
            eprintln!(
                "warm prefill {} tokens: rel {rel_warm:.3e} vk {dt:?} ({:.1} tok/s); hits {} misses {} MiB {}; host cache {} MiB",
                tokens.len(),
                tokens.len() as f64 / dt.as_secs_f64(),
                stats.hits,
                stats.misses,
                stats.read_bytes >> 20,
                vk.host_cache_bytes() >> 20
            );
        }
        return;
    }
    for (t, &tok) in tokens.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let t_cpu = t0.elapsed();
        let t1 = std::time::Instant::now();
        let got = vk.step(tok).expect("vulkan step");
        let t_vk = t1.elapsed();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let rel = got.iter().zip(&want).fold(0f64, |m, (a, b)| {
            m.max(f64::from((a - b).abs()) / f64::from(scale))
        });
        let top_cpu = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        let top_vk = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        let stats = vk.take_expert_stats();
        eprintln!(
            "token {t} ({tok}): rel {rel:.3e} top cpu {top_cpu} vk {top_vk}; cpu {t_cpu:?} vk {t_vk:?}; hits {} misses {} MiB {}",
            stats.hits,
            stats.misses,
            stats.read_bytes >> 20
        );
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(rel < 1e-1, "token {t}: relative error {rel:.3e}");
    }
}
