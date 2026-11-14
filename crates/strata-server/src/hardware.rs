//! Hardware telemetry for `/metrics` (spec S15-R005): CPU and memory from `/proc`, AMD GPUs from sysfs.
//!
//! Everything is optional: a file that is missing or unreadable leaves that field out, never an error. One bounded
//! snapshot is kept; a background thread refreshes it (at most once a second by default). NVIDIA (NVML) is not
//! implemented.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

/// Cumulative CPU time from the first line of `/proc/stat`: `(busy, total)` jiffies.
#[must_use]
pub fn parse_proc_stat(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().next()?.strip_prefix("cpu")?;
    let v: Vec<u64> = line
        .split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect();
    if v.len() < 4 {
        return None;
    }
    // user nice system idle iowait irq softirq steal
    let idle = v[3] + v.get(4).copied().unwrap_or(0);
    let total: u64 = v.iter().take(8).sum();
    Some((total.saturating_sub(idle), total))
}

/// `(total, available)` bytes from `/proc/meminfo`.
#[must_use]
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let kib = |key: &str| {
        text.lines()
            .find_map(|l| {
                l.strip_prefix(key)?
                    .trim()
                    .strip_suffix("kB")?
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
            .map(|k| k * 1024)
    };
    Some((kib("MemTotal:")?, kib("MemAvailable:")?))
}

/// Resident bytes of a process from `/proc/<pid>/status`.
#[must_use]
pub fn parse_rss(text: &str) -> Option<u64> {
    text.lines()
        .find_map(|l| {
            l.strip_prefix("VmRSS:")?
                .trim()
                .strip_suffix("kB")?
                .trim()
                .parse::<u64>()
                .ok()
        })
        .map(|k| k * 1024)
}

fn read(p: &Path) -> Option<String> {
    std::fs::read_to_string(p).ok()
}

fn number(p: &Path) -> Option<u64> {
    read(p)?.trim().parse().ok()
}

/// One AMD GPU read from `<root>/sys/class/drm/card*/device`.
fn read_gpus(root: &Path) -> Vec<Value> {
    let Ok(rd) = std::fs::read_dir(root.join("sys/class/drm")) else {
        return Vec::new();
    };
    let mut cards: Vec<_> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            // card0, card1 ... but not the connectors (card1-DP-1)
            (name
                .strip_prefix("card")?
                .chars()
                .all(|c| c.is_ascii_digit()))
            .then_some((name, e.path()))
        })
        .collect();
    cards.sort();
    let mut out = Vec::new();
    for (name, path) in cards {
        let dev = path.join("device");
        let busy = number(&dev.join("gpu_busy_percent"));
        let (used, total) = (
            number(&dev.join("mem_info_vram_used")),
            number(&dev.join("mem_info_vram_total")),
        );
        if busy.is_none() && used.is_none() && total.is_none() {
            continue; // not a GPU that reports anything (or not AMD)
        }
        let mut g = json!({"card": name, "busy_percent": busy, "vram_used_bytes": used, "vram_total_bytes": total});
        if let Some(hw) = std::fs::read_dir(dev.join("hwmon")).ok().and_then(|rd| {
            let mut v: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            v.sort();
            v.into_iter().next()
        }) {
            g["temperature_c"] = json!(number(&hw.join("temp1_input")).map(|m| m as f64 / 1000.0));
            let uw =
                number(&hw.join("power1_average")).or_else(|| number(&hw.join("power1_input")));
            g["power_w"] = json!(uw.map(|u| u as f64 / 1e6));
        }
        out.push(g);
    }
    out
}

/// A reading of the machine. `previous` is the CPU counter of the last reading, for the busy share since then.
#[must_use]
pub fn sample(root: &Path, previous: Option<(u64, u64)>) -> (Value, Option<(u64, u64)>) {
    let stat = read(&root.join("proc/stat"))
        .as_deref()
        .and_then(parse_proc_stat);
    let cpu_percent = match (stat, previous) {
        // both counters must move forward: `/proc/stat` can be remounted or the idle/busy split can jump when CPUs
        // are hot-plugged, and a busy counter that fell below the last reading used to underflow (debug: panic in the
        // sampler thread; release: a ~1.8e19 percent)
        (Some((b, t)), Some((pb, pt))) if t > pt && b >= pb => {
            Some(((b - pb) as f64 * 100.0 / (t - pt) as f64 * 10.0).round() / 10.0)
        }
        _ => None,
    };
    let mem = read(&root.join("proc/meminfo"))
        .as_deref()
        .and_then(parse_meminfo);
    let rss = read(&root.join("proc/self/status"))
        .as_deref()
        .and_then(parse_rss);
    let v = json!({
        "cpu_percent": cpu_percent,
        "memory_total_bytes": mem.map(|m| m.0),
        "memory_available_bytes": mem.map(|m| m.1),
        "process_rss_bytes": rss,
        "gpus": read_gpus(root),
    });
    (v, stat)
}

/// Keeps the latest reading fresh in the background until dropped.
pub struct Sampler {
    latest: Arc<Mutex<Value>>,
    stop: Arc<AtomicBool>,
}

impl Sampler {
    /// Reads once now, then every `every` on a thread of its own. `root` is `/` outside tests.
    #[must_use]
    pub fn start(root: PathBuf, every: Duration) -> Self {
        let (first, mut prev) = sample(&root, None);
        let latest = Arc::new(Mutex::new(first));
        let stop = Arc::new(AtomicBool::new(false));
        let (l, s) = (latest.clone(), stop.clone());
        std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                std::thread::sleep(every);
                let (v, p) = sample(&root, prev);
                prev = p;
                *l.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = v;
            }
        });
        Self { latest, stop }
    }

    /// The latest reading.
    #[must_use]
    pub fn latest(&self) -> Value {
        self.latest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}
