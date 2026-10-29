//! Shared test helpers: a seeded PRNG (S11-R014) and GPU acquisition with an explicit skip note.
#![allow(dead_code, missing_docs)]

pub mod layer_ref;
pub mod moe_ref;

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

/// Random rows of a K-quant or Q8_0 weight kind as raw GGUF bytes (`rows` x `cols`). Every block has f16 scales of
/// magnitude `scale * [0.5, 1]` with a random sign (never NaN, Inf or zero), and random bytes everywhere else, so every
/// packed field (grid index, signs, six-bit scales, nibbles) takes its full range. Q6_K's scale `d` is at bytes 208..210.
pub fn kquant_rows(
    rng: &mut Rng,
    kind: strata_gpu::WeightKind,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
    use strata_gpu::WeightKind;
    let (bb, scale_at): (usize, &[usize]) = match kind {
        WeightKind::Q8_0 => (34, &[0]),
        WeightKind::Iq2S => (82, &[0]),
        WeightKind::Q4K => (144, &[0, 2]),
        WeightKind::Q6K => (210, &[208]),
    };
    let blocks = rows * cols / kind.block();
    let mut out = Vec::with_capacity(blocks * bb);
    for _ in 0..blocks {
        let start = out.len();
        out.resize(start + bb, 0);
        for b in &mut out[start..] {
            *b = rng.byte();
        }
        if kind == WeightKind::Q8_0 {
            // Q8_0 blocks are written by q8_0_rows; keep the same convention here
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            out[start..start + 2].copy_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
            continue;
        }
        for &at in scale_at {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            out[start + at..start + at + 2]
                .copy_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
        }
    }
    out
}
