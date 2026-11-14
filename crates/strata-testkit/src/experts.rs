//! Random MoE layer weights of any S01 type, shared by the expert tests (S08-R014, S09-R005, S11-R002). Quant bytes are
//! random; the scale fields of every block are set to small finite values so every dequantised weight is finite.
#![allow(dead_code, missing_docs)]

use strata_engine::linear::Matrix;
use strata_engine::moe::{ExpertSet, MoeWeights};
use strata_gguf::{GgmlType, f32_to_bf16, f32_to_f16};

/// Every type in S01's block-format table.
pub const ALL_TYPES: [GgmlType; 18] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::Bf16,
    GgmlType::Q8_0,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Iq2Xxs,
    GgmlType::Iq3Xxs,
    GgmlType::Iq4Nl,
    GgmlType::Iq3S,
    GgmlType::Iq2S,
    GgmlType::Iq4Xs,
    GgmlType::Iq1M,
    GgmlType::Q2_0,
    GgmlType::Mxfp4,
];

/// Layer shape: model width `e`, expert FFN width `ff`, `n_expert` routed experts.
#[derive(Clone, Copy)]
pub struct Dims {
    pub e: usize,
    pub ff: usize,
    pub n_expert: usize,
}

/// xorshift64, seeded by the test (the seed belongs in every failure message, S11-R014).
pub struct Rng(pub u64);

impl Rng {
    #[allow(
        clippy::should_implement_trait,
        reason = "a seeded test PRNG, not an iterator: no end state, and the tests call `next` for its bits"
    )]
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    /// Uniform in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Byte offsets of the f16 scale fields the block's kernel reads (IQ1_M is handled separately).
fn scale_offsets(ty: GgmlType) -> &'static [usize] {
    match ty {
        GgmlType::Q6K => &[208],
        GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
        GgmlType::Q2K => &[80, 82],
        GgmlType::Q3K => &[108],
        _ => &[0],
    }
}

/// A small finite scale, as f16 bits.
fn scale_bits(r: &mut Rng) -> u16 {
    f32_to_f16(0.002 + 0.002 * (r.unit() + 1.0))
}

/// Writes the f16 `bits` into the scale fields of one block. IQ1_M spreads its scale over the top nibble of each of
/// the four u16 scale words at bytes 48..56 (nibble `k` of `bits` goes to word `k`).
fn put_scale(ty: GgmlType, b: &mut [u8], bits: u16) {
    if ty == GgmlType::Iq1M {
        for k in 0..4 {
            let at = 49 + 2 * k;
            b[at] = (b[at] & 0x0F) | ((((bits >> (4 * k)) & 0xF) as u8) << 4);
        }
        return;
    }
    if ty == GgmlType::Mxfp4 {
        // the scale is one E8M0 byte (2^(e-128)); keep it near 2^-9 so a dequantised value (up to 12 * scale) stays small
        b[0] = 116 + (bits % 6) as u8;
        return;
    }
    for &at in scale_offsets(ty) {
        b[at..at + 2].copy_from_slice(&bits.to_le_bytes());
    }
}

/// `rows * cols` values of `ty` in GGUF layout (row-major, `cols` a multiple of the type's block length). F32, F16
/// and BF16 hold values in `[-0.2, 0.2]`; the quantised types hold random quant bytes with finite scales.
pub fn random_matrix(ty: GgmlType, rows: usize, cols: usize, r: &mut Rng) -> Vec<u8> {
    assert_eq!(cols % ty.block_elems(), 0, "{ty:?}: {cols} columns");
    match ty {
        GgmlType::F32 => (0..rows * cols)
            .flat_map(|_| (0.2 * r.unit()).to_le_bytes())
            .collect(),
        GgmlType::F16 => (0..rows * cols)
            .flat_map(|_| f32_to_f16(0.2 * r.unit()).to_le_bytes())
            .collect(),
        GgmlType::Bf16 => (0..rows * cols)
            .flat_map(|_| f32_to_bf16(0.2 * r.unit()).to_le_bytes())
            .collect(),
        _ => {
            let (be, bb) = (ty.block_elems(), ty.block_bytes());
            let mut v: Vec<u8> = (0..rows * (cols / be) * bb)
                .map(|_| (r.next() >> 24) as u8)
                .collect();
            for b in v.chunks_mut(bb) {
                let bits = scale_bits(r);
                put_scale(ty, b, bits);
            }
            v
        }
    }
}

/// One MoE layer's bytes, owned so [`MoeWeights`] can borrow them.
pub struct Layer {
    pub router: Vec<u8>,
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub sh_gate: Vec<u8>,
    pub sh_up: Vec<u8>,
    pub sh_down: Vec<u8>,
    pub sh_gate_inp: Vec<f32>,
}

/// A layer whose routed experts are of type `ty`; the router and the shared expert are F32.
pub fn random_layer(ty: GgmlType, d: Dims, r: &mut Rng) -> Layer {
    let f32s = |n: usize, r: &mut Rng| -> Vec<u8> {
        (0..n)
            .flat_map(|_| (0.3 * r.unit()).to_le_bytes())
            .collect()
    };
    Layer {
        router: f32s(d.n_expert * d.e, r),
        gate: random_matrix(ty, d.n_expert * d.ff, d.e, r),
        up: random_matrix(ty, d.n_expert * d.ff, d.e, r),
        down: random_matrix(ty, d.n_expert * d.e, d.ff, r),
        sh_gate: f32s(d.ff * d.e, r),
        sh_up: f32s(d.ff * d.e, r),
        sh_down: f32s(d.e * d.ff, r),
        sh_gate_inp: (0..d.e).map(|_| 0.3 * r.unit()).collect(),
    }
}

/// The [`MoeWeights`] of `l` whose routed experts are of type `ty`.
pub fn weights(l: &Layer, ty: GgmlType, d: Dims) -> MoeWeights<'_> {
    MoeWeights {
        router: Matrix::new(&l.router, GgmlType::F32, d.n_expert, d.e).unwrap(),
        gate: ExpertSet::new(&l.gate, ty, d.ff, d.e, d.n_expert).unwrap(),
        up: ExpertSet::new(&l.up, ty, d.ff, d.e, d.n_expert).unwrap(),
        down: ExpertSet::new(&l.down, ty, d.e, d.ff, d.n_expert).unwrap(),
        sh_gate: Matrix::new(&l.sh_gate, GgmlType::F32, d.ff, d.e).unwrap(),
        sh_up: Matrix::new(&l.sh_up, GgmlType::F32, d.ff, d.e).unwrap(),
        sh_down: Matrix::new(&l.sh_down, GgmlType::F32, d.e, d.ff).unwrap(),
        sh_gate_inp: l.sh_gate_inp.clone(),
    }
}
