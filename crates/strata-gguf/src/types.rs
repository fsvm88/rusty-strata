//! ggml tensor types used by the target packs (S01 block-format table).

use crate::error::{GgufError, Result};

/// A ggml tensor type this crate can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    /// 32-bit float (id 0).
    F32,
    /// IEEE half (id 1).
    F16,
    /// 4-bit blocks of 32 with a scale (id 2).
    Q4_0,
    /// 4-bit blocks of 32 with a scale and a minimum (id 3).
    Q4_1,
    /// 5-bit blocks of 32 with a scale (id 6).
    Q5_0,
    /// 5-bit blocks of 32 with a scale and a minimum (id 7).
    Q5_1,
    /// 8-bit blocks of 32 (id 8).
    Q8_0,
    /// 2-bit k-quant with min, 256 per block (id 10).
    Q2K,
    /// 3-bit k-quant, 256 per block (id 11).
    Q3K,
    /// 4-bit k-quant with min, 256 per block (id 12).
    Q4K,
    /// 5-bit k-quant with min, 256 per block (id 13).
    Q5K,
    /// 6-bit k-quant, 256 per block (id 14).
    Q6K,
    /// i-quant 2.06 bpw (id 16).
    Iq2Xxs,
    /// i-quant 2.31 bpw (id 17).
    Iq2Xs,
    /// 4-bit non-linear blocks of 32 (id 20).
    Iq4Nl,
    /// i-quant 3.06 bpw (id 18).
    Iq3Xxs,
    /// i-quant 3.44 bpw (id 21).
    Iq3S,
    /// i-quant 2.5 bpw (id 22).
    Iq2S,
    /// 4-bit non-linear, 256 per block (id 23).
    Iq4Xs,
    /// i-quant 1.56 bpw (id 19).
    Iq1S,
    /// i-quant 1.75 bpw (id 29).
    Iq1M,
    /// bfloat16 (id 30).
    Bf16,
    /// OCP microscaling FP4, blocks of 32 with an E8M0 scale (id 39; gpt-oss expert weights).
    Mxfp4,
    /// Strata/PrismML 2-bit blocks of 64 (id 42).
    Q2_0,
    /// PrismML 2-bit blocks of 128 with one f16 scale (id 142; Ternary Bonsai `PQ2_0`, S01-R033).
    Pq2_0,
    /// PrismML base-3 ternary blocks of 128 with one f16 scale (id 143; Ternary Bonsai `PTQ1_0`, S01-R033).
    Ptq1_0,
    /// 32-bit signed integers (id 26): index tables such as DeepSeek V4's `ffn_gate_tid2eid`, not weights (S01-R029).
    I32,
}

/// One row of the block-format table (S01): the ggml id and name, values per block and bytes per block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockLayout {
    /// The type this row describes.
    pub ty: GgmlType,
    /// The ggml numeric id.
    pub id: u32,
    /// ggml's name.
    pub name: &'static str,
    /// Values per block (1 for the unquantised types).
    pub elems: u32,
    /// Bytes per block.
    pub bytes: u32,
}

impl GgmlType {
    /// Every type this crate reads, in ggml id order.
    pub const ALL: [Self; 27] = [
        Self::F32,
        Self::F16,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq1S,
        Self::Iq4Nl,
        Self::Iq3S,
        Self::Iq2S,
        Self::Iq4Xs,
        Self::Iq1M,
        Self::I32,
        Self::Bf16,
        Self::Mxfp4,
        Self::Q2_0,
        Self::Pq2_0,
        Self::Ptq1_0,
    ];

    /// The one block-format table: id, name, values per block and bytes per block.
    #[must_use]
    pub const fn layout(self) -> BlockLayout {
        let (id, name, elems, bytes) = match self {
            Self::F32 => (0, "F32", 1, 4),
            Self::F16 => (1, "F16", 1, 2),
            Self::Q4_0 => (2, "Q4_0", 32, 18),
            Self::Q4_1 => (3, "Q4_1", 32, 20),
            Self::Q5_0 => (6, "Q5_0", 32, 22),
            Self::Q5_1 => (7, "Q5_1", 32, 24),
            Self::Q8_0 => (8, "Q8_0", 32, 34),
            Self::Q2K => (10, "Q2_K", 256, 84),
            Self::Q3K => (11, "Q3_K", 256, 110),
            Self::Q4K => (12, "Q4_K", 256, 144),
            Self::Q5K => (13, "Q5_K", 256, 176),
            Self::Q6K => (14, "Q6_K", 256, 210),
            Self::Iq2Xxs => (16, "IQ2_XXS", 256, 66),
            Self::Iq2Xs => (17, "IQ2_XS", 256, 74),
            Self::Iq3Xxs => (18, "IQ3_XXS", 256, 98),
            Self::Iq1S => (19, "IQ1_S", 256, 50),
            Self::Iq4Nl => (20, "IQ4_NL", 32, 18),
            Self::Iq3S => (21, "IQ3_S", 256, 110),
            Self::Iq2S => (22, "IQ2_S", 256, 82),
            Self::Iq4Xs => (23, "IQ4_XS", 256, 136),
            Self::Iq1M => (29, "IQ1_M", 256, 56),
            Self::I32 => (26, "I32", 1, 4),
            Self::Bf16 => (30, "BF16", 1, 2),
            Self::Mxfp4 => (39, "MXFP4", 32, 17),
            Self::Q2_0 => (42, "Q2_0", 64, 18),
            Self::Pq2_0 => (142, "PQ2_0", 128, 34),
            Self::Ptq1_0 => (143, "PTQ1_0", 128, 28),
        };
        BlockLayout {
            ty: self,
            id,
            name,
            elems,
            bytes,
        }
    }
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
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            26 => Self::I32,
            39 => Self::Mxfp4,
            42 => Self::Q2_0,
            142 => Self::Pq2_0,
            143 => Self::Ptq1_0,
            _ => return Err(GgufError::UnknownType { id, tensor: None }),
        })
    }

    /// The ggml numeric id.
    #[must_use]
    pub fn id(self) -> u32 {
        self.layout().id
    }

    /// Elements per block.
    #[must_use]
    pub fn block_elems(self) -> usize {
        self.layout().elems as usize
    }

    /// Bytes per block.
    #[must_use]
    pub fn block_bytes(self) -> usize {
        self.layout().bytes as usize
    }

    /// ggml's name for the type.
    #[must_use]
    pub fn name(self) -> &'static str {
        self.layout().name
    }
}
