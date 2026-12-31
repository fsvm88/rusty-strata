//! S14 `doctor`: hardware and model-fit report (replaces upstream's doctor/readiness/gpu_fit checks).
#![allow(missing_docs)]

use strata_cli::doctor::{Fit, Gpu, fit, parse_cpuinfo, parse_gpus, parse_meminfo, render_human};

const MEMINFO: &str = "MemTotal:       65848100 kB\nMemFree:         1200000 kB\nMemAvailable:   40000000 kB\nSwapTotal:       8388604 kB\nSwapFree:        8000000 kB\n";

const CPUINFO: &str = "processor\t: 0\nmodel name\t: AMD Ryzen 9 7950X 16-Core Processor\nflags\t\t: fpu sse4_2 avx avx2 fma avx512f avx512bw\n\nprocessor\t: 1\nmodel name\t: AMD Ryzen 9 7950X 16-Core Processor\nflags\t\t: fpu sse4_2 avx avx2 fma avx512f avx512bw\n";

// covers S14-R013
#[test]
fn parses_memory_and_cpu() {
    let m = parse_meminfo(MEMINFO).unwrap();
    assert_eq!(m.total, 65_848_100 * 1024);
    assert_eq!(m.available, 40_000_000 * 1024);
    assert_eq!(m.swap_total, 8_388_604 * 1024);
    assert!(parse_meminfo("garbage").is_none());
    let c = parse_cpuinfo(CPUINFO);
    assert_eq!(c.threads, 2);
    assert_eq!(c.model, "AMD Ryzen 9 7950X 16-Core Processor");
    assert!(c.avx2 && c.avx512 && !c.neon);
    let arm = parse_cpuinfo("processor : 0\nFeatures : fp asimd\nmodel name : ARMv8\n");
    assert!(arm.neon && !arm.avx2);
}

// covers S14-R013
#[test]
fn model_fit_has_four_honest_outcomes() {
    let m = parse_meminfo(MEMINFO).unwrap();
    let gib = 1u64 << 30;
    assert_eq!(fit(10 * gib, &m), Fit::InRam);
    // fits in total memory but not in what is free now: pages from disk
    assert_eq!(fit(50 * gib, &m), Fit::NeedsPaging);
    // bigger than RAM, fits only with swap counted: very slow
    assert_eq!(fit(65 * gib, &m), Fit::Thrashes);
    assert_eq!(fit(200 * gib, &m), Fit::TooBig);
}

// covers S14-R013
#[test]
fn gpus_are_listed_by_vendor_and_the_report_says_cpu_only() {
    let g = parse_gpus(&[
        ("0x1002", "amdgpu"),
        ("0x10de", "nvidia"),
        ("0x8086", "i915"),
        ("0x1234", "x"),
    ]);
    assert_eq!(
        g,
        vec![
            Gpu {
                vendor: "AMD".into(),
                driver: "amdgpu".into()
            },
            Gpu {
                vendor: "NVIDIA".into(),
                driver: "nvidia".into()
            },
            Gpu {
                vendor: "Intel".into(),
                driver: "i915".into()
            },
            Gpu {
                vendor: "0x1234".into(),
                driver: "x".into()
            },
        ]
    );
    let text = render_human(&strata_cli::doctor::Report {
        cpu: parse_cpuinfo(CPUINFO),
        mem: parse_meminfo(MEMINFO),
        gpus: g,
        models: vec![("/m/a.gguf".into(), 10 << 30, Fit::InRam)],
        port_free: Some(true),
    });
    assert!(
        text.contains("the CPU engine")
            && text.contains("Vulkan")
            && !text.contains("wgpu")
            && !text.contains("HIP"),
        "the report names what it measures and the device backends: {text}"
    );
    assert!(
        text.contains("AVX-512") && text.contains("/m/a.gguf") && text.contains("fits in RAM"),
        "{text}"
    );
}
