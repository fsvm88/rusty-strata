//! Shared test helpers: a seeded PRNG (S11-R014) and GPU acquisition with an explicit skip note.
#![allow(dead_code, missing_docs)]

pub mod check;
/// The engine's own fixture writers (oracle-pinned, width 64), compiled into this test crate unchanged.
#[path = "../../../strata-engine/tests/common/mod.rs"]
pub mod engine_fx;
pub mod fixture;
pub mod hybrid;
pub mod layer35_run;
pub mod layer4_run;
pub mod layer_ref;
pub mod moe_ref;
pub mod qwen35;
pub mod qwen4;
pub mod real_layer;

use strata_gpu::Gpu;

/// xorshift64*: deterministic, seeded. Failure messages must print the seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    /// Uniform in [-1, 1).
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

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

/// Random rows of a weight kind as raw GGUF bytes (`rows` x `cols`). Every block has finite f16 scales of magnitude
/// `scale * [0.5, 1]` with a random sign (never NaN, Inf or zero) at the kind's scale offsets, and random bytes
/// everywhere else, so every packed field (grid index, signs, six-bit scales, nibbles) takes its full range. IQ1_M has
/// no f16 at a fixed offset: its scale is the top nibbles of the four u16 words at 48..56, written here.
pub fn kquant_rows(
    rng: &mut Rng,
    kind: strata_gpu::WeightKind,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
    use strata_gpu::WeightKind;
    let bb = kind.block_bytes();
    let scale_at: &[usize] = match kind {
        WeightKind::F32 => &[],
        WeightKind::Q8_0
        | WeightKind::Q2_0
        | WeightKind::Iq4Nl
        | WeightKind::Iq2S
        | WeightKind::Iq2Xxs
        | WeightKind::Iq3Xxs
        | WeightKind::Iq3S
        | WeightKind::Iq4Xs => &[0],
        WeightKind::Iq1M => &[],
        WeightKind::Q4K | WeightKind::Q5K => &[0, 2],
        WeightKind::Q6K => &[208],
        WeightKind::Q2K => &[80, 82],
        WeightKind::Q3K => &[108],
    };
    let blocks = rows * cols / kind.block();
    let mut out = Vec::with_capacity(blocks * bb);
    for _ in 0..blocks {
        let start = out.len();
        out.resize(start + bb, 0);
        for b in &mut out[start..] {
            *b = rng.byte();
        }
        for &at in scale_at {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            out[start + at..start + at + 2]
                .copy_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
        }
        if kind == WeightKind::Iq1M {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            let bits = u32::from(strata_gguf::f32_to_f16(d));
            for k in 0..4 {
                let at = start + 49 + 2 * k;
                let nib = ((bits >> (4 * k)) & 0xF) as u8;
                out[at] = (out[at] & 0x0F) | (nib << 4);
            }
        }
    }
    out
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
