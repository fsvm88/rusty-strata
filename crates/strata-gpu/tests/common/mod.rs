//! Shared test helpers: a seeded PRNG (S11-R014) and GPU acquisition with an explicit skip note.
#![allow(dead_code, missing_docs)]

pub mod check;
/// The synthetic GGUF writers (ADR 0026 stage 1: neutral, they name `GgmlType`, not `WeightKind`).
#[path = "../../../strata-engine/tests/common/device/mod.rs"]
pub mod device;
/// The engine's own fixture writers (oracle-pinned, width 64), compiled into this test crate unchanged.
#[path = "../../../strata-engine/tests/common/mod.rs"]
pub mod engine_fx;
pub mod hybrid;
pub mod layer35_run;
pub mod layer4_run;
pub mod layer_ref;
pub mod moe_ref;
pub mod real_layer;

#[allow(unused_imports)]
pub use device::{Rng, fixture, qwen4, qwen35};
use strata_gpu::Gpu;

/// The device, or `None` with a printed note when there is no adapter (or `STRATA_TEST_GPU=0`).
pub fn gpu_or_skip(test: &str) -> Option<Gpu> {
    if std::env::var("STRATA_TEST_GPU").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_GPU=0");
        return None;
    }
    // STRATA_GPU_FALLBACK=1 asks for wgpu's software adapter (lavapipe, if installed); correctness runs only
    let fallback = std::env::var("STRATA_GPU_FALLBACK").is_ok_and(|v| v == "1");
    match Gpu::new(fallback) {
        Ok(Some(gpu)) => Some(gpu),
        Ok(None) => {
            eprintln!("SKIP {test}: no wgpu adapter on this machine");
            None
        }
        Err(e) => {
            eprintln!("SKIP {test}: {e}");
            None
        }
    }
}

/// Largest |got - want| divided by the largest |want| (the norm-wise relative error).
pub fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f64, |m, v| m.max(f64::from(v.abs())));
    let diff = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (g, w)| m.max(f64::from(g - w).abs()));
    diff / scale.max(f64::MIN_POSITIVE)
}

/// Random Q8_0 rows as raw GGUF bytes (`rows` x `cols`, 34-byte blocks): each block scale has magnitude in
/// `[scale/2, scale]` with a random sign, and the 32 int8 quants cover the full range (-128..127).
pub fn q8_0_rows(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        let mag = scale * (0.5 + 0.5 * rng.unit().abs());
        let d = if rng.byte() & 1 == 0 { mag } else { -mag };
        out.extend_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
        for _ in 0..32 {
            out.push(rng.byte());
        }
    }
    out
}

/// `n` random values in [-1, 1).
pub fn unit_vec(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.unit()).collect()
}

/// Random rows of a weight kind as raw GGUF bytes (`rows` x `cols`); see `device::kquant_rows`.
pub fn kquant_rows(
    rng: &mut Rng,
    kind: strata_gpu::WeightKind,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
    device::kquant_rows(rng, kind.ggml(), rows, cols, scale)
}

/// VRAM held by this process's amdgpu DRM clients (`drm-memory-vram` in `/proc/self/fdinfo`), in bytes. Unlike the
/// card-wide sysfs counter it excludes other programs (the upstream service); it counts what wgpu has allocated, staging
/// included, until that staging is released (S19-R020).
pub fn process_vram_bytes() -> u64 {
    let mut total = 0u64;
    let Ok(dir) = std::fs::read_dir("/proc/self/fdinfo") else {
        return 0;
    };
    for ent in dir.flatten() {
        let Ok(text) = std::fs::read_to_string(ent.path()) else {
            continue;
        };
        if !text.contains("drm-driver:\tamdgpu") {
            continue;
        }
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("drm-memory-vram:") {
                let kib: u64 = rest
                    .trim()
                    .trim_end_matches(" KiB")
                    .trim()
                    .parse()
                    .unwrap_or(0);
                total += kib * 1024;
            }
        }
    }
    total
}

/// The little-endian bytes of `x` (test uploads).
pub fn f32_bytes_of(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}
