//! Device K-quant kernels (spec S19-G2b, S19-R021..R028): weight kinds, their activation types, and the compiled
//! pipelines. The matvec kernels are one template (`shaders/kquant_main.wgsl`) with one item file per kind
//! (`kq_*.wgsl`); the quantisers are `quant_q8_k.wgsl` and `swiglu_quant_k.wgsl` with `q8k_common.wgsl`.

use strata_gguf::GgmlType;

use crate::gpu::{Gpu, GpuError};

/// A weight type on the device (S19-R021). Each kind has one activation type (its CPU `vec_dot_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightKind {
    /// Q8_0: 34-byte blocks of 32 values, Q8_0 activations (S19-R003, S19-R004).
    Q8_0,
    /// IQ2_S: 82-byte blocks of 256, Q8_K activations (S19-R025).
    Iq2S,
    /// Q4_K: 144-byte blocks of 256, Q8_K activations (S19-R026).
    Q4K,
    /// Q6_K: 210-byte blocks of 256, Q8_K activations (S19-R027).
    Q6K,
}

/// The activation quantisation a weight kind consumes (S19-R021).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKind {
    /// 32-value blocks, one f32 scale each (`quant_q8_0.wgsl`).
    Q8_0,
    /// 256-value blocks, one f32 scale each (`quant_q8_k.wgsl`).
    Q8K,
}

impl ActKind {
    /// Values per activation block.
    #[must_use]
    pub fn block(self) -> usize {
        match self {
            Self::Q8_0 => 32,
            Self::Q8K => 256,
        }
    }
}

impl WeightKind {
    /// Every kind with a device kernel.
    pub const ALL: [WeightKind; 4] = [Self::Q8_0, Self::Iq2S, Self::Q4K, Self::Q6K];

    /// Values per weight block.
    #[must_use]
    pub fn block(self) -> usize {
        match self {
            Self::Q8_0 => 32,
            _ => 256,
        }
    }

    /// Bytes per weight block (the GGUF block size).
    #[must_use]
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Iq2S => 82,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// The GGUF type.
    #[must_use]
    pub fn ggml(self) -> GgmlType {
        match self {
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Iq2S => GgmlType::Iq2S,
            Self::Q4K => GgmlType::Q4K,
            Self::Q6K => GgmlType::Q6K,
        }
    }

    /// The activation type this kind consumes.
    #[must_use]
    pub fn act(self) -> ActKind {
        match self {
            Self::Q8_0 => ActKind::Q8_0,
            _ => ActKind::Q8K,
        }
    }

    /// Checks that `cols` is a whole number of blocks.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when it is not.
    pub fn check_cols(self, cols: usize, what: &str) -> Result<(), GpuError> {
        if cols == 0 || !cols.is_multiple_of(self.block()) {
            return Err(GpuError::Shape(format!(
                "{what}: {cols} columns is not a multiple of the {self:?} block ({} values)",
                self.block()
            )));
        }
        Ok(())
    }
}

const COMMON: &str = include_str!("shaders/common.wgsl");
const Q8K_COMMON: &str = include_str!("shaders/q8k_common.wgsl");
const KMAIN: &str = include_str!("shaders/kquant_main.wgsl");

/// Compiled pipelines of the K-quant ops (spec S19-R022..R028).
#[derive(Clone)]
pub(crate) struct KPipes {
    pub quant_q8k: wgpu::ComputePipeline,
    pub swiglu_q8k: wgpu::ComputePipeline,
    pub iq2_s: wgpu::ComputePipeline,
    pub q4_k: wgpu::ComputePipeline,
    pub q6_k: wgpu::ComputePipeline,
}

/// The matvec kernel source of `kind`: the common helpers, its item file, and the shared main.
fn matvec_src(kind: &str) -> String {
    format!("{COMMON}\n{kind}\n{KMAIN}")
}

impl KPipes {
    /// Compiles the K-quant pipelines for `gpu`.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let quant = format!(
            "{COMMON}\n{Q8K_COMMON}\n{}",
            include_str!("shaders/quant_q8_k.wgsl")
        );
        let swiglu = format!(
            "{COMMON}\n{Q8K_COMMON}\n{}",
            include_str!("shaders/swiglu_quant_k.wgsl")
        );
        Self {
            quant_q8k: crate::ops::pipeline(gpu, "quant_q8_k", &quant, "main"),
            swiglu_q8k: crate::ops::pipeline(gpu, "swiglu_quant_k", &swiglu, "main"),
            iq2_s: crate::ops::pipeline(
                gpu,
                "matvec_iq2_s",
                &matvec_src(include_str!("shaders/kq_iq2_s.wgsl")),
                "main",
            ),
            q4_k: crate::ops::pipeline(
                gpu,
                "matvec_q4_k",
                &matvec_src(include_str!("shaders/kq_q4_k.wgsl")),
                "main",
            ),
            q6_k: crate::ops::pipeline(
                gpu,
                "matvec_q6_k",
                &matvec_src(include_str!("shaders/kq_q6_k.wgsl")),
                "main",
            ),
        }
    }

    /// The matvec pipeline of a K kind (`None` for Q8_0, which has its own kernels).
    #[must_use]
    pub fn matvec(&self, kind: WeightKind) -> Option<&wgpu::ComputePipeline> {
        match kind {
            WeightKind::Q8_0 => None,
            WeightKind::Iq2S => Some(&self.iq2_s),
            WeightKind::Q4K => Some(&self.q4_k),
            WeightKind::Q6K => Some(&self.q6_k),
        }
    }
}

/// The IQ2_S grid as the device reads it: 1024 entries of two little-endian words (bytes 0-3, 4-7). The table is
/// `strata_gguf::vecdot::iq2s_grid()`, not a copy (ADR 0009).
#[must_use]
pub fn iq2s_grid_bytes() -> Vec<u8> {
    strata_gguf::vecdot::iq2s_grid()
        .iter()
        .flat_map(|e| {
            let lo = (*e as u32).to_le_bytes();
            let hi = ((*e >> 32) as u32).to_le_bytes();
            [lo, hi].concat()
        })
        .collect()
}

/// The weight kinds of an attention block (S19-R029): q, k and v read the same normalised input, o reads the
/// attention output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnKinds {
    /// Query projection.
    pub q: WeightKind,
    /// Key projection.
    pub k: WeightKind,
    /// Value projection.
    pub v: WeightKind,
    /// Output projection.
    pub o: WeightKind,
}

impl AttnKinds {
    /// Every projection of one kind.
    #[must_use]
    pub fn all(kind: WeightKind) -> Self {
        Self {
            q: kind,
            k: kind,
            v: kind,
            o: kind,
        }
    }
}

/// The weight kinds of a dense layer (S19-R029).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerKinds {
    /// Attention projections.
    pub attn: AttnKinds,
    /// Feed-forward gate projection.
    pub gate: WeightKind,
    /// Feed-forward up projection.
    pub up: WeightKind,
    /// Feed-forward down projection.
    pub down: WeightKind,
}

impl LayerKinds {
    /// Every projection of one kind.
    #[must_use]
    pub fn all(kind: WeightKind) -> Self {
        Self {
            attn: AttnKinds::all(kind),
            gate: kind,
            up: kind,
            down: kind,
        }
    }
}

/// The weight kinds of a MoE layer (S19-R029): attention projections, the expert stacks, and the shared expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeKinds {
    /// Attention projections.
    pub attn: AttnKinds,
    /// Expert gate stack.
    pub gate: WeightKind,
    /// Expert up stack.
    pub up: WeightKind,
    /// Expert down stack.
    pub down: WeightKind,
    /// Shared expert projections (used when the shape has a shared expert).
    pub shared: WeightKind,
}

impl MoeKinds {
    /// Every projection of one kind.
    #[must_use]
    pub fn all(kind: WeightKind) -> Self {
        Self {
            attn: AttnKinds::all(kind),
            gate: kind,
            up: kind,
            down: kind,
            shared: kind,
        }
    }
}
