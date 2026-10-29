//! Architecture registry (spec S17-R001): `general.architecture` -> a supported model family, or a clear error.

/// A model family the engine can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// `qwen35moe`: gated delta net + attention + shared-expert MoE.
    Qwen35Moe,
    /// `qwen4exp`: `qwen35moe` plus hyper-connections, per-layer embeddings, 512 experts.
    Qwen4Exp,
    /// `qwen3moe`: plain GQA with QK-norm, softmax-routed MoE, no shared expert (spec S17b).
    Qwen3Moe,
    /// `qwen2moe`: plain GQA with QKV biases, unnormalised top-k routing and a sigmoid-gated shared expert (spec S17c).
    Qwen2Moe,
}

/// Why an architecture cannot be used.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ArchError {
    /// The file names no architecture.
    #[error("the model file has no general.architecture, so it cannot be identified")]
    Missing,
    /// Not implemented (yet).
    #[error("architecture {found:?} is not supported; this engine runs: {supported}")]
    Unsupported {
        /// What the file says.
        found: String,
        /// Comma-separated supported names.
        supported: String,
    },
}

impl Arch {
    /// Every supported family.
    pub const ALL: &'static [Arch] = &[
        Arch::Qwen35Moe,
        Arch::Qwen4Exp,
        Arch::Qwen3Moe,
        Arch::Qwen2Moe,
    ];

    /// The `general.architecture` string.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen4Exp => "qwen4exp",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen2Moe => "qwen2moe",
        }
    }

    /// Resolves a `general.architecture` value exactly (no case folding, no fallback).
    ///
    /// # Errors
    /// [`ArchError`].
    pub fn from_name(name: &str) -> Result<Self, ArchError> {
        if name.is_empty() {
            return Err(ArchError::Missing);
        }
        Self::ALL
            .iter()
            .copied()
            .find(|a| a.name() == name)
            .ok_or_else(|| ArchError::Unsupported {
                found: name.to_owned(),
                supported: Self::ALL
                    .iter()
                    .map(|a| a.name())
                    .collect::<Vec<_>>()
                    .join(", "),
            })
    }
}
