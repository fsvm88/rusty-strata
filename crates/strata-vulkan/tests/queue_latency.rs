//! Hand-run probe of how long a tiny dispatch waits behind other work on the queue this process picks (`STRATA_VK_QUEUE=graphics`
//! for the family a desktop compositor shares, nothing for the dedicated compute family): the stand-in for desktop lag while an engine
//! decodes in another process (ADR 0047, the "desktop lag under load not measured" item). It submits one recorded 1-workgroup dispatch
//! every `STRATA_PROBE_PERIOD_MS` (default 10) for `STRATA_PROBE_SECS` (default 20) seconds and prints the submit-to-completion latency.
//!
//! `STRATA_VK_QUEUE=graphics cargo test -p strata-vulkan --release --test queue_latency -- --ignored --nocapture`
#![allow(missing_docs)]

use std::time::{Duration, Instant};
use strata_vulkan::{Bind, Vulkan, shader};

#[test]
#[ignore = "needs a Vulkan device; hand-run next to a loaded engine"]
fn the_latency_of_a_tiny_dispatch_on_the_chosen_queue() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device with cooperative matrices");
        return;
    };
    let Some(spv) = shader("gemm_pq2x_f16") else {
        eprintln!("SKIP: no glslc at build time");
        return;
    };
    let env = |k: &str, d: u64| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (period, secs) = (
        env("STRATA_PROBE_PERIOD_MS", 10),
        env("STRATA_PROBE_SECS", 20),
    );
    let (m, n, k) = (64usize, 64usize, 128usize);
    let bw = vk.buffer((n * 36) as u64).expect("W");
    let bx = vk.buffer((m * k * 2) as u64).expect("X");
    let by = vk.buffer((m * n * 4) as u64).expect("Y");
    let pipe = vk.pipeline(spv, 3, 12, Some(32)).expect("pipeline");
    let mut pc = Vec::new();
    for v in [m as u32, n as u32, k as u32] {
        pc.extend(v.to_le_bytes());
    }
    let mut rec = vk.record().expect("record");
    vk.dispatch(
        &mut rec,
        &pipe,
        &[Bind::all(&bw), Bind::all(&bx), Bind::all(&by)],
        &pc,
        [1, 1, 1],
    )
    .expect("dispatch");
    vk.barrier(&mut rec);
    vk.finish(&rec).expect("finish");
    let mut us: Vec<f64> = Vec::new();
    let end = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < end {
        let t = Instant::now();
        vk.submit(&rec).expect("submit");
        us.push(t.elapsed().as_secs_f64() * 1e6);
        std::thread::sleep(Duration::from_millis(period));
    }
    us.sort_by(f64::total_cmp);
    let q = |p: f64| us[((us.len() as f64 * p) as usize).min(us.len() - 1)];
    eprintln!(
        "queue {} : {} submits, latency us p50 {:.0} p90 {:.0} p99 {:.0} p99.9 {:.0} max {:.0}",
        std::env::var("STRATA_VK_QUEUE").unwrap_or_else(|_| "dedicated compute".into()),
        us.len(),
        q(0.5),
        q(0.9),
        q(0.99),
        q(0.999),
        us[us.len() - 1]
    );
}
