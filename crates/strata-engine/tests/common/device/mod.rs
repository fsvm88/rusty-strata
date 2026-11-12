//! Synthetic GGUF writers for the device-backend tests (`strata-gpu`, `strata-hip`, `strata-server`), ADR 0026 stage 1.
//!
//! They live beside the engine's own fixture writers because they follow the same tensor layouts, and they are
//! compiled into each test crate by `#[path]` (no crate of their own). Nothing here names a device type: a weight type
//! is a [`strata_gguf::GgmlType`], so a HIP test does not need `strata-gpu` as a dev-dependency.
#![allow(dead_code, missing_docs)]

pub mod fixture;
pub mod qwen35;
pub mod qwen4;

use strata_gguf::GgmlType;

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

    /// A value in `0..n` (`n` at least 1).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }

    /// Uniform in [-1, 1).
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Random rows of a weight type as raw GGUF bytes (`rows` x `cols`). Every block has finite f16 scales of magnitude
/// `scale * [0.5, 1]` with a random sign (never NaN, Inf or zero) at the type's scale offsets, and random bytes
/// everywhere else, so every packed field (grid index, signs, six-bit scales, nibbles) takes its full range. IQ1_M has
/// no f16 at a fixed offset: its scale is the top nibbles of the four u16 words at 48..56, written here.
pub fn kquant_rows(rng: &mut Rng, ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let bb = ty.block_bytes();
    let scale_at: &[usize] = match ty {
        GgmlType::Q8_0
        | GgmlType::Q2_0
        | GgmlType::Iq4Nl
        | GgmlType::Iq2S
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq3Xxs
        | GgmlType::Iq3S
        | GgmlType::Iq4Xs => &[0],
        GgmlType::Iq1M | GgmlType::Mxfp4 => &[],
        GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
        GgmlType::Q6K => &[208],
        GgmlType::Q2K => &[80, 82],
        GgmlType::Q3K => &[108],
        other => panic!("kquant_rows: no block layout for {other:?}"),
    };
    let blocks = rows * cols / ty.block_elems();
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
        if ty == GgmlType::Mxfp4 {
            // the E8M0 scale byte: 2^(e - 127) with e near 127, never 0 or 255 (NaN)
            out[start] = 120 + (rng.byte() % 8);
        }
        if ty == GgmlType::Iq1M {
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
