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
use strata_vulkan::{KvKind, Qwen4Vk};

fn kv_from_env() -> KvKind {
    match std::env::var("STRATA_QWEN4_KV").as_deref() {
        Ok("f16") => KvKind::F16,
        Ok("int8") => KvKind::Int8,
        Ok("q4") | Ok("q4_0") => KvKind::Q4,
        Ok("k8v4") => KvKind::K8V4,
        _ => KvKind::F32,
    }
}

fn profile_from_env() -> Option<strata_engine::expert_plan::Profile> {
    std::env::var("STRATA_QWEN4_PROFILE").ok().map(|p| {
        let bytes = std::fs::read(&p).expect("profile");
        strata_engine::expert_plan::Profile::from_bytes(&bytes).expect("profile parse")
    })
}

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
    let profile = profile_from_env();
    let ctx: usize = std::env::var("STRATA_QWEN4_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let kv = kv_from_env();
    let opened = std::time::Instant::now();
    let mut vk =
        Qwen4Vk::open_with_kv_segment(&set, ctx, budget_mib << 20, profile.as_ref(), kv, None)
            .expect("vulkan open");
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
    let speed_only = std::env::var_os("STRATA_QWEN4_SPEED_ONLY").is_some();
    let mut total_vk = std::time::Duration::ZERO;
    for (t, &tok) in tokens.iter().enumerate() {
        if speed_only {
            let t1 = std::time::Instant::now();
            let got = vk.step(tok).expect("vulkan step");
            let t_vk = t1.elapsed();
            total_vk += t_vk;
            let stats = vk.take_expert_stats();
            eprintln!(
                "token {t} ({tok}): vk {t_vk:?} ({:.1} tok/s); hits {} misses {} MiB {}",
                (t + 1) as f64 / total_vk.as_secs_f64(),
                stats.hits,
                stats.misses,
                stats.read_bytes >> 20
            );
            assert!(got.iter().all(|v| v.is_finite()));
            continue;
        }
        let t0 = std::time::Instant::now();
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let t_cpu = t0.elapsed();
        let t1 = std::time::Instant::now();
        let got = vk.step(tok).expect("vulkan step");
        let t_vk = t1.elapsed();
        total_vk += t_vk;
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
    if speed_only && !tokens.is_empty() {
        eprintln!(
            "decode speed: {} tokens in {total_vk:?} = {:.2} tok/s ({:.1} ms/token)",
            tokens.len(),
            tokens.len() as f64 / total_vk.as_secs_f64(),
            total_vk.as_secs_f64() * 1e3 / tokens.len() as f64
        );
    }
}

/// Long-context real-file run (hand-run): prefills `STRATA_QWEN4_LONG` deterministic tokens (default 2060, past the
/// dense QSA width of 2051) at `STRATA_QWEN4_CTX` (default the prompt length, e.g. 65536 for the 64k gate) with
/// `STRATA_QWEN4_KV` (default f32) and `STRATA_QWEN4_CACHE_MIB` (default 6144). Without `STRATA_QWEN4_SPEED_ONLY` it
/// also runs the CPU engine's batched prefill and compares the final logits (only sane for a few thousand tokens).
/// With it, only the Vulkan side runs: finite logits, at least one QSA selection past the dense width, timing and
/// device bytes are printed.
#[test]
#[ignore = "needs STRATA_REAL_QWEN4 and the card; long context"]
fn qwen4_real_long_prefill() {
    let path = std::env::var("STRATA_REAL_QWEN4").expect("STRATA_REAL_QWEN4");
    let set = GgufSet::open(Path::new(&path)).expect("open real pack");
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    let long: usize = std::env::var("STRATA_QWEN4_LONG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2060);
    let ctx: usize = std::env::var("STRATA_QWEN4_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(long);
    assert!(
        ctx >= long,
        "context {ctx} is smaller than the prompt {long}"
    );
    let budget_mib: u64 = std::env::var("STRATA_QWEN4_CACHE_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let profile = profile_from_env();
    let kv = kv_from_env();
    let opened = std::time::Instant::now();
    let mut vk =
        Qwen4Vk::open_with_kv_segment(&set, ctx, budget_mib << 20, profile.as_ref(), kv, None)
            .expect("vulkan open");
    eprintln!(
        "opened vulkan engine in {:?}: context {ctx}, cache {} MiB, kv {kv:?}, device {:?}",
        opened.elapsed(),
        vk.expert_cache_bytes() >> 20,
        strata_vulkan::device_bytes()
    );
    let tokens: Vec<u32> = (0..long).map(|i| ((11 + i * 37) % 1000) as u32).collect();
    let dense = match cpu.hp.index {
        Some((_, _, top_k)) => {
            let ratio = cpu.hp.ratios.iter().copied().max().unwrap_or(0);
            top_k + ratio.saturating_sub(1)
        }
        None => 0,
    };
    let t0 = std::time::Instant::now();
    let got = vk.prefill(&tokens).expect("vulkan prefill");
    let dt = t0.elapsed();
    let stats = vk.take_expert_stats();
    eprintln!(
        "long prefill {long} tokens (dense width {dense}) at ctx {ctx}: vk {dt:?} ({:.1} tok/s); hits {} misses {} MiB {}; kv {} MiB; device {:?}; qsa selections {}",
        long as f64 / dt.as_secs_f64(),
        stats.hits,
        stats.misses,
        stats.read_bytes >> 20,
        vk.kv_bytes() >> 20,
        strata_vulkan::device_bytes(),
        vk.qsa_selections()
    );
    assert!(got.iter().all(|v| v.is_finite()), "non-finite logits");
    if long > dense {
        assert!(vk.qsa_selections() > 0, "no QSA selection ran");
    }
    if std::env::var_os("STRATA_QWEN4_SPEED_ONLY").is_none() {
        let mut st = cpu.new_state();
        let t1 = std::time::Instant::now();
        let want = cpu.forward_batch(&mut st, &tokens).expect("cpu batch");
        let t_cpu = t1.elapsed();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let rel = got.iter().zip(&want).fold(0f64, |m, (a, b)| {
            m.max(f64::from((a - b).abs()) / f64::from(scale))
        });
        let top = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap()
        };
        eprintln!(
            "long prefill final logits: rel {rel:.3e}, top cpu {} vk {}; cpu {t_cpu:?} ({:.1} tok/s)",
            top(&want),
            top(&got),
            long as f64 / t_cpu.as_secs_f64()
        );
        assert!(rel < 7.24e-1, "final-logit relative error {rel:.3e}");
    }
    if vk.position() as usize == long && long < ctx {
        let step = vk.step(0).expect("decode step at the end of the prompt");
        assert!(step.iter().all(|v| v.is_finite()), "non-finite step logits");
    }
}
