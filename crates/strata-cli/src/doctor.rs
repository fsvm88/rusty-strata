//! `strata doctor`: what this machine can run (spec S14, replacing upstream's doctor/readiness/gpu_fit checks).

use serde_json::{Value, json};

/// Memory figures in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mem {
    /// Installed RAM.
    pub total: u64,
    /// Free or reclaimable RAM right now.
    pub available: u64,
    /// Swap size.
    pub swap_total: u64,
}

/// CPU facts that matter for the reference engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cpu {
    /// Model name.
    pub model: String,
    /// Logical processors.
    pub threads: usize,
    /// AVX2 present.
    pub avx2: bool,
    /// AVX-512 foundation present.
    pub avx512: bool,
    /// ARM NEON (asimd) present.
    pub neon: bool,
}

/// A graphics device found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    /// Vendor name or raw id.
    pub vendor: String,
    /// Kernel driver.
    pub driver: String,
}

/// Whether a model's weights fit this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// Fits in the RAM that is free now.
    InRam,
    /// Fits in installed RAM but not in what is free: pages from disk.
    NeedsPaging,
    /// Only fits when swap is counted: very slow.
    Thrashes,
    /// Larger than RAM plus swap.
    TooBig,
}

/// The whole report.
#[derive(Debug, Clone)]
pub struct Report {
    /// CPU.
    pub cpu: Cpu,
    /// Memory (None when `/proc/meminfo` is unreadable).
    pub mem: Option<Mem>,
    /// Graphics devices.
    pub gpus: Vec<Gpu>,
    /// `(path, size in bytes, fit)` per model checked.
    pub models: Vec<(String, u64, Fit)>,
    /// Whether the default port can be bound (None: not checked).
    pub port_free: Option<bool>,
}

/// Parses `/proc/meminfo`.
#[must_use]
pub fn parse_meminfo(text: &str) -> Option<Mem> {
    let get = |key: &str| {
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(key)?.strip_prefix(':')?;
            rest.split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
                .map(|kb| kb * 1024)
        })
    };
    Some(Mem {
        total: get("MemTotal")?,
        available: get("MemAvailable")?,
        swap_total: get("SwapTotal").unwrap_or(0),
    })
}

/// Parses `/proc/cpuinfo`.
#[must_use]
pub fn parse_cpuinfo(text: &str) -> Cpu {
    let threads = text
        .lines()
        .filter(|l| l.starts_with("processor"))
        .count()
        .max(1);
    let model = text
        .lines()
        .find_map(|l| {
            l.strip_prefix("model name")
                .and_then(|r| r.split_once(':'))
                .map(|(_, v)| v.trim().to_owned())
        })
        .unwrap_or_else(|| "unknown".into());
    let flags: Vec<&str> = text
        .lines()
        .find(|l| l.starts_with("flags") || l.starts_with("Features"))
        .and_then(|l| l.split_once(':'))
        .map(|(_, v)| v.split_whitespace().collect())
        .unwrap_or_default();
    Cpu {
        model,
        threads,
        avx2: flags.contains(&"avx2"),
        avx512: flags.contains(&"avx512f"),
        neon: flags.contains(&"asimd") || flags.contains(&"neon"),
    }
}

/// `(pci vendor id, driver)` pairs -> devices.
#[must_use]
pub fn parse_gpus(found: &[(&str, &str)]) -> Vec<Gpu> {
    found
        .iter()
        .map(|(vendor, driver)| Gpu {
            vendor: match *vendor {
                "0x1002" => "AMD".into(),
                "0x10de" => "NVIDIA".into(),
                "0x8086" => "Intel".into(),
                other => other.to_owned(),
            },
            driver: (*driver).to_owned(),
        })
        .collect()
}

/// Classifies a model of `size` bytes against `mem` (a 5 % margin is kept for the KV cache and buffers).
#[must_use]
pub fn fit(size: u64, mem: &Mem) -> Fit {
    let need = size + size / 20;
    if need <= mem.available {
        Fit::InRam
    } else if need <= mem.total {
        Fit::NeedsPaging
    } else if need <= mem.total + mem.swap_total {
        Fit::Thrashes
    } else {
        Fit::TooBig
    }
}

fn fit_text(f: Fit) -> &'static str {
    match f {
        Fit::InRam => "fits in RAM",
        Fit::NeedsPaging => {
            "fits in installed RAM but not in what is free now: weights page from disk, expect slowness"
        }
        Fit::Thrashes => "only fits with swap: it will thrash and be very slow",
        Fit::TooBig => "larger than RAM plus swap: cannot run on this machine",
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// Reads the live machine.
#[must_use]
pub fn inspect(models: &[(String, u64)], check_port: Option<u16>) -> Report {
    let cpu = parse_cpuinfo(&std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default());
    let mem = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| parse_meminfo(&t));
    let mut found = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/sys/class/drm") {
        let mut cards: Vec<_> = rd
            .flatten()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.starts_with("card") && !n.contains('-')
            })
            .collect();
        cards.sort_by_key(std::fs::DirEntry::file_name);
        for c in cards {
            let dev = c.path().join("device");
            let vendor = std::fs::read_to_string(dev.join("vendor"))
                .unwrap_or_default()
                .trim()
                .to_owned();
            let driver = std::fs::read_link(dev.join("driver"))
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .unwrap_or_else(|| "?".into());
            if !vendor.is_empty() {
                found.push((vendor, driver));
            }
        }
    }
    let refs: Vec<(&str, &str)> = found
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let models = models
        .iter()
        .map(|(p, size)| {
            (
                p.clone(),
                *size,
                mem.as_ref().map_or(Fit::TooBig, |m| fit(*size, m)),
            )
        })
        .collect();
    Report {
        cpu,
        mem,
        gpus: parse_gpus(&refs),
        models,
        port_free: check_port.map(|p| std::net::TcpListener::bind(("127.0.0.1", p)).is_ok()),
    }
}

/// Plain-text report.
#[must_use]
pub fn render_human(r: &Report) -> String {
    let mut o = String::new();
    let simd = if r.cpu.avx512 {
        "AVX-512"
    } else if r.cpu.avx2 {
        "AVX2"
    } else if r.cpu.neon {
        "NEON"
    } else {
        "no wide SIMD found"
    };
    o.push_str(&format!(
        "CPU: {} ({} threads, {simd})\n",
        r.cpu.model, r.cpu.threads
    ));
    match &r.mem {
        Some(m) => o.push_str(&format!(
            "Memory: {:.1} GiB installed, {:.1} GiB available, {:.1} GiB swap\n",
            gib(m.total),
            gib(m.available),
            gib(m.swap_total)
        )),
        None => o.push_str("Memory: could not be read\n"),
    }
    if r.gpus.is_empty() {
        o.push_str("Graphics: none found\n");
    }
    for g in &r.gpus {
        o.push_str(&format!("Graphics: {} (driver {})\n", g.vendor, g.driver));
    }
    // the stale line said "a GPU backend is not implemented yet", which stopped being true at ADR 0009; the CPU
    // engine is what `doctor` measures, and the device backends are a build feature (`--device`)
    o.push_str(&format!(
        "Engine: the CPU engine (doctor measures the CPU only). Device backends: wgpu {}, HIP {}, Vulkan {}.\n",
        if cfg!(feature = "gpu") {
            "built"
        } else {
            "not built"
        },
        if cfg!(feature = "hip") {
            "built"
        } else {
            "not built"
        },
        if cfg!(feature = "vulkan") {
            "built"
        } else {
            "not built"
        }
    ));
    for (p, size, f) in &r.models {
        o.push_str(&format!(
            "Model {p}: {:.2} GiB, {}\n",
            gib(*size),
            fit_text(*f)
        ));
    }
    if let Some(free) = r.port_free {
        o.push_str(if free {
            "Port: the default port is free\n"
        } else {
            "Port: the default port is already in use (use --port)\n"
        });
    }
    o
}

/// The report as one JSON object.
#[must_use]
pub fn to_json(r: &Report) -> Value {
    json!({
        "ok": true,
        "cpu": {"model": r.cpu.model, "threads": r.cpu.threads, "avx2": r.cpu.avx2, "avx512": r.cpu.avx512, "neon": r.cpu.neon},
        "memory": r.mem.as_ref().map(|m| json!({"total": m.total, "available": m.available, "swap_total": m.swap_total})),
        "gpus": r.gpus.iter().map(|g| json!({"vendor": g.vendor, "driver": g.driver})).collect::<Vec<_>>(),
        // the backend `doctor` measured; the device backends are a build feature
        "backend": "cpu",
        "device_backends": {
            "gpu": cfg!(feature = "gpu"),
            "hip": cfg!(feature = "hip"),
            "vulkan": cfg!(feature = "vulkan"),
        },
        "models": r.models.iter().map(|(p, s, f)| json!({"path": p, "size_bytes": s, "fit": format!("{f:?}"), "note": fit_text(*f)})).collect::<Vec<_>>(),
        "port_free": r.port_free,
    })
}
