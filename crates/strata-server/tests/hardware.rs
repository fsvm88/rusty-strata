//! S15-R005: hardware telemetry from a fake /proc and /sys tree.
#![allow(missing_docs)]

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::Value;
use strata_server::engine::MockEngine;
use strata_server::hardware::{parse_meminfo, parse_proc_stat, parse_rss, sample};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn fake_machine(root: &Path, busy_jiffies: u64) {
    // user nice system idle iowait irq softirq steal
    write(
        root,
        "proc/stat",
        &format!(
            "cpu  {busy_jiffies} 0 0 {} 0 0 0 0\ncpu0 1 2 3 4\n",
            1000 - busy_jiffies.min(1000) + 1000
        ),
    );
    write(
        root,
        "proc/meminfo",
        "MemTotal:       65536000 kB\nMemFree:         1000 kB\nMemAvailable:   32768000 kB\n",
    );
    write(
        root,
        "proc/self/status",
        "Name:\tstrata\nVmRSS:\t   2048 kB\n",
    );
    let dev = "sys/class/drm/card0/device";
    write(root, &format!("{dev}/gpu_busy_percent"), "37\n");
    write(root, &format!("{dev}/mem_info_vram_used"), "4294967296\n");
    write(root, &format!("{dev}/mem_info_vram_total"), "17163091968\n");
    write(root, &format!("{dev}/hwmon/hwmon3/temp1_input"), "61000\n");
    write(
        root,
        &format!("{dev}/hwmon/hwmon3/power1_average"),
        "142000000\n",
    );
    // connectors and cards that report nothing are not GPUs
    write(root, "sys/class/drm/card0-DP-1/status", "connected\n");
    write(root, "sys/class/drm/card1/device/uevent", "x\n");
}

// covers S15-R005
#[test]
fn parsers_read_the_proc_formats() {
    assert_eq!(
        parse_proc_stat("cpu  100 0 50 800 50 0 0 0\ncpu0 1 1 1 1\n"),
        Some((150, 1000))
    );
    assert_eq!(parse_proc_stat("cpu  1 2 3"), None);
    assert_eq!(parse_proc_stat("nonsense"), None);
    assert_eq!(
        parse_meminfo("MemTotal: 2048 kB\nMemAvailable: 1024 kB\n"),
        Some((2048 * 1024, 1024 * 1024))
    );
    assert_eq!(
        parse_meminfo("MemTotal: 2048 kB\n"),
        None,
        "both numbers or nothing"
    );
    assert_eq!(parse_rss("Name:\tx\nVmRSS:\t 4 kB\n"), Some(4096));
}

// covers S15-R005
#[test]
fn a_sample_reads_cpu_memory_and_the_amd_gpu() {
    let d = tempfile::tempdir().unwrap();
    fake_machine(d.path(), 100);
    let (first, prev) = sample(d.path(), None);
    assert_eq!(
        first["cpu_percent"],
        Value::Null,
        "a share needs two readings"
    );
    assert_eq!(first["memory_total_bytes"], 65_536_000u64 * 1024);
    assert_eq!(first["memory_available_bytes"], 32_768_000u64 * 1024);
    assert_eq!(first["process_rss_bytes"], 2048 * 1024);
    let gpus = first["gpus"].as_array().unwrap();
    assert_eq!(
        gpus.len(),
        1,
        "connectors and silent cards are skipped: {first}"
    );
    assert_eq!(gpus[0]["card"], "card0");
    assert_eq!(gpus[0]["busy_percent"], 37);
    assert_eq!(gpus[0]["vram_used_bytes"], 4_294_967_296u64);
    assert_eq!(gpus[0]["temperature_c"], 61.0);
    assert_eq!(gpus[0]["power_w"], 142.0);
    // counters that go backwards (a reboot, a wrapped read) give no share rather than nonsense
    write(d.path(), "proc/stat", "cpu  500 0 0 1100 0 0 0 0\n");
    assert_eq!(sample(d.path(), prev).0["cpu_percent"], Value::Null);
    // before: busy 100 of 2000; after: busy 600 of 3500 -> 500 busy of 1500 jiffies
    write(d.path(), "proc/stat", "cpu  600 0 0 2900 0 0 0 0\n");
    assert_eq!(sample(d.path(), prev).0["cpu_percent"], 33.3);
    // the busy counter alone can fall (a hot-plug or a remount) while the total still grows: no underflow, no share
    let (v, before_jump) = sample(d.path(), None);
    assert_eq!(v["cpu_percent"], Value::Null);
    write(d.path(), "proc/stat", "cpu  100 0 0 3900 0 0 0 0\n");
    assert_eq!(
        sample(d.path(), before_jump).0["cpu_percent"],
        Value::Null,
        "busy fell below the previous reading"
    );
}

// covers S15-R005
#[test]
fn missing_files_leave_fields_empty_instead_of_failing() {
    let d = tempfile::tempdir().unwrap();
    let (v, _) = sample(d.path(), None);
    assert_eq!(v["memory_total_bytes"], Value::Null);
    assert_eq!(v["process_rss_bytes"], Value::Null);
    assert_eq!(v["gpus"].as_array().unwrap().len(), 0);
    write(
        d.path(),
        "sys/class/drm/card0/device/gpu_busy_percent",
        "garbage\n",
    );
    assert_eq!(
        sample(d.path(), None).0["gpus"].as_array().unwrap().len(),
        0,
        "unparsable numbers count as missing"
    );
}

async fn metrics(a: &axum::Router) -> Value {
    let res = a
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap()
}

// covers S15-R005
#[tokio::test(flavor = "multi_thread")]
async fn metrics_carry_a_hardware_section_that_stays_fresh() {
    let d = tempfile::tempdir().unwrap();
    fake_machine(d.path(), 100);
    let off = router(Arc::new(MockEngine::new(&["x"])), ServerConfig::default());
    assert!(
        metrics(&off).await.get("hardware").is_none(),
        "no section unless asked for"
    );
    let a = router(
        Arc::new(MockEngine::new(&["x"])),
        ServerConfig {
            hardware_root: Some(d.path().to_path_buf()),
            hardware_every: Some(Duration::from_millis(20)),
            ..ServerConfig::default()
        },
    );
    let m = metrics(&a).await;
    assert_eq!(
        m["hardware"]["gpus"][0]["busy_percent"], 37,
        "available at once, before the first refresh"
    );
    write(
        d.path(),
        "sys/class/drm/card0/device/gpu_busy_percent",
        "88\n",
    );
    // A real /proc/stat advances all the time and `cpu_percent` is a delta between two ticks, so it is a number only on a
    // tick that saw the counters move. Advance the fake counters on every poll (busy +50, idle +50 per step, 50%) so the
    // test does not depend on landing its poll inside the one 20 ms tick that saw a single change.
    let mut seen = None;
    // The refresh is 20 ms; the ceiling is generous (20 s) because a loaded machine (many test processes at once under
    // nextest) can starve the reader thread for seconds. The loop leaves as soon as it sees the change.
    for step in 0..1000_u64 {
        write(
            d.path(),
            "proc/stat",
            &format!(
                "cpu  {} 0 0 {} 0 0 0 0\n",
                600 + 50 * step,
                2900 + 50 * step
            ),
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        let m = metrics(&a).await;
        if m["hardware"]["gpus"][0]["busy_percent"] == 88
            && m["hardware"]["cpu_percent"].is_number()
        {
            seen = Some(m);
            break;
        }
    }
    assert!(seen.is_some(), "the background reader picked up the change");
}
