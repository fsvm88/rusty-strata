//! ggml tensor types used by the target packs (S01 block-format table).

use crate::error::{GgufError, Result};

/// A ggml tensor type this crate can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    /// 32-bit float (id 0).
    F32,
    /// IEEE half (id 1).
    F16,
    /// 8-bit blocks of 32 (id 8).
    Q8_0,
    /// 6-bit k-quant, 256 per block (id 14).
    Q6K,
    /// i-quant 2.06 bpw (id 16).
    Iq2Xxs,
    /// 4-bit non-linear blocks of 32 (id 20).
    Iq4Nl,
    /// i-quant 3.44 bpw (id 21).
    Iq3S,
    /// i-quant 2.5 bpw (id 22).
    Iq2S,
    /// 4-bit non-linear, 256 per block (id 23).
    Iq4Xs,
    /// i-quant 1.75 bpw (id 29).
    Iq1M,
    /// bfloat16 (id 30).
    Bf16,
    /// Strata/PrismML 2-bit blocks of 64 (id 42).
    Q2_0,
}

impl GgmlType {
    /// Maps a ggml type id.
    ///
    /// # Errors
    /// [`GgufError::UnknownType`] for ids this crate does not support (including valid ggml types not needed yet).
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            42 => Self::Q2_0,
            _ => return Err(GgufError::UnknownType { id, tensor: None }),
        })
    }

    /// The ggml numeric id.
    #[must_use]
    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q8_0 => 8,
            Self::Q6K => 14,
            Self::Iq2Xxs => 16,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Q2_0 => 42,
        }
    }

    /// Elements per block.
    #[must_use]
    pub fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q2_0 => 64,
            Self::Q6K | Self::Iq2Xxs | Self::Iq3S | Self::Iq2S | Self::Iq4Xs | Self::Iq1M => 256,
        }
    }

    /// Bytes per block.
    #[must_use]
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => 34,
            Self::Iq4Nl | Self::Q2_0 => 18,
            Self::Q6K => 210,
            Self::Iq2Xxs => 66,
            Self::Iq3S => 110,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::Iq1M => 56,
        }
    }

    /// ggml's name for the type.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
            Self::Q6K => "Q6_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Q2_0 => "Q2_0",
        }
    }
}
