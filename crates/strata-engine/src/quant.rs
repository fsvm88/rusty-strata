//! Activation quantisation as applied by ggml before quantised dot products (spec S11-R001/R002).
//!
//! A quantised-weight matmul multiplies the weights with the activation row quantised to the weight type's
//! `vec_dot_type`. The engine does that directly for every type with an integer kernel: [`quantize_q8_k`] or
//! [`quantize_q8_0`] feed `strata_gguf::vecdot`, which takes exact integer sums (`crate::linear`). [`ActQuant::apply`]
//! is the same rounding written back as f32, used by the scalar fallback (F32/F16/BF16, where it rounds the activation
//! or does nothing) and by tests that build an f64 reference of the quantised path (S08-R014).

use strata_gguf::{GgmlType, f16_to_f32, f32_to_bf16, f32_to_f16};

/// One Q8_K block: 256 values `d * qs[i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8KBlock {
    /// Block scale.
    pub d: f32,
    /// Quantised values.
    pub qs: [i8; 256],
}

/// One Q8_0 block: 32 values `f16(d) * qs[i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Q80Block {
    /// Block scale as binary16 bits.
    pub d: u16,
    /// Quantised values.
    pub qs: [i8; 32],
}

/// ggml `nearest_int`: round to nearest even via the magic-number trick (valid for |x| <= 2^22).
fn nearest_int(x: f32) -> i32 {
    let v = (x + 12_582_912.0).to_bits();
    ((v & 0x007F_FFFF) as i32) - 0x0040_0000
}

/// `quantize_row_q8_K_ref`. `x.len()` must be a multiple of 256.
#[must_use]
pub fn quantize_q8_k(x: &[f32]) -> Vec<Q8KBlock> {
    assert_eq!(x.len() % 256, 0, "Q8_K needs whole 256-blocks");
    x.as_chunks::<256>()
        .0
        .iter()
        .map(|blk| {
            let (mut max, mut amax) = (0f32, 0f32);
            for &v in blk {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let mut out = Q8KBlock {
                d: 0.0,
                qs: [0; 256],
            };
            if amax == 0.0 {
                return out;
            }
            let iscale = -127.0 / max;
            for (q, &v) in out.qs.iter_mut().zip(blk) {
                *q = nearest_int(iscale * v).min(127) as i8;
            }
            out.d = 1.0 / iscale;
            out
        })
        .collect()
}

/// `quantize_row_q8_0_ref`. `x.len()` must be a multiple of 32.
#[must_use]
pub fn quantize_q8_0(x: &[f32]) -> Vec<Q80Block> {
    assert_eq!(x.len() % 32, 0, "Q8_0 needs whole 32-blocks");
    x.as_chunks::<32>()
        .0
        .iter()
        .map(|blk| {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut out = Q80Block {
                d: f32_to_f16(d),
                qs: [0; 32],
            };
            for (q, &v) in out.qs.iter_mut().zip(blk) {
                *q = (v * id).round() as i8; // f32::round = C roundf (half away from zero)
            }
            out
        })
        .collect()
}

/// How an activation row is prepared for a given weight type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActQuant {
    /// Used as is (f32 weights).
    None,
    /// Quantised to Q8_K (k-quants, i-quants).
    Q8K,
    /// Quantised to Q8_0 (Q8_0, IQ4_NL, Q2_0).
    Q8_0,
    /// Rounded to half precision (F16 weights).
    F16,
    /// Rounded to bfloat16 (BF16 weights).
    Bf16,
}

impl ActQuant {
    /// ggml's `vec_dot_type` for the weight type.
    #[must_use]
    pub fn for_type(ty: GgmlType) -> Self {
        match ty {
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq2S
            | GgmlType::Iq4Xs
            | GgmlType::Iq1S
            | GgmlType::Iq1M
            | GgmlType::Pq2_0 => Self::Q8K,
            GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Iq4Nl
            | GgmlType::Q2_0
            | GgmlType::Ptq1_0
            | GgmlType::Mxfp4 => Self::Q8_0,
            // ggml uses Q8_1 activations for these two; there is no Q8_1 kernel here, so the activation stays f32
            // (not bit-identical to ggml; no oracle covers it).
            GgmlType::F32 | GgmlType::I32 | GgmlType::Q4_1 | GgmlType::Q5_1 => Self::None,
            GgmlType::F16 => Self::F16,
            GgmlType::Bf16 => Self::Bf16,
        }
    }

    /// The activation row as the dot product sees it: quantised then dequantised for the block types, rounded for
    /// F16 and BF16, unchanged for F32.
    #[must_use]
    pub fn apply(self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::None => x.to_vec(),
            Self::Q8K => quantize_q8_k(x)
                .iter()
                .flat_map(|b| b.qs.iter().map(move |&q| b.d * f32::from(q)))
                .collect(),
            Self::F16 => x.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect(),
            Self::Bf16 => x
                .iter()
                .map(|&v| f32::from_bits(u32::from(f32_to_bf16(v)) << 16))
                .collect(),
            Self::Q8_0 => quantize_q8_0(x)
                .iter()
                .flat_map(|b| {
                    let d = f16_to_f32(b.d);
                    b.qs.iter().map(move |&q| d * f32::from(q))
                })
                .collect(),
        }
    }
}
