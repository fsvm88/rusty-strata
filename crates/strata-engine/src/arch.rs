//! Architecture registry (spec S17-R001): `general.architecture` -> a supported model family, or a clear error.
//!
//! `llama` names two families: the mixture-of-experts one (`llama.expert_count > 0`, spec S17d, [`Arch::Mixtral`]) and
//! the dense one, which is not implemented ([`ArchError::DenseLlama`]). The name alone cannot tell them apart, so
//! [`Arch::from_gguf`] reads the file; [`Arch::from_name`] refuses `llama` for that reason.

use strata_gguf::GgufSet;

/// A model family the engine can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// `qwen35moe`: gated delta net + attention + shared-expert MoE.
    Qwen35Moe,
    /// `qwen35`: the dense sibling of `qwen35moe` (Qwen3.5-9B and the like): the same gated delta net and attention layers with
    /// a dense SwiGLU FFN. CPU engine only.
    Qwen35,
    /// `qwen4exp`: `qwen35moe` plus hyper-connections, per-layer embeddings, 512 experts.
    Qwen4Exp,
    /// `qwen3moe`: plain GQA with QK-norm, softmax-routed MoE, no shared expert (spec S17b).
    Qwen3Moe,
    /// `qwen3`: the dense sibling of `qwen3moe` (Qwen3-4B..32B): the same attention with a dense SwiGLU FFN. CPU engine only.
    Qwen3,
    /// `qwen2moe`: plain GQA with QKV biases, unnormalised top-k routing and a sigmoid-gated shared expert (spec S17c).
    Qwen2Moe,
    /// `llama` with `llama.expert_count > 0` (Mixtral): plain GQA, NORM RoPE, renormalised softmax top-k, no shared
    /// expert (spec S17d). Reached through [`Arch::from_gguf`] only.
    Mixtral,
    /// `gpt-oss`: sink attention with a window on every other layer, biased router and experts, `swiglu_oai`,
    /// MXFP4 experts (spec S17e). CPU engine only.
    GptOss,
    /// `bailingmoe3` (Ling-3.0): Kimi Delta Attention layers and MLA layers with a DeepSeek-style routed MoE (spec S17-R010).
    /// CPU engine only.
    Bailingmoe3,
    /// `granitehybrid` (IBM Granite 4.0-H): Mamba2 layers with a few attention layers, a softmax-routed MoE with a shared
    /// expert and Granite's scale factors (spec S17-R011). CPU engine only.
    Granitehybrid,
    /// `nemotron_h_moe` (NVIDIA Nemotron-3-Nano): Mamba2, attention and squared-ReLU MoE blocks, one per layer (spec S17-R011).
    /// CPU engine only.
    NemotronHMoe,
    /// `lfm2moe` (Liquid AI LFM2 MoE): short-convolution layers and attention layers with a dense or routed FFN (spec S17-R012).
    /// CPU engine only.
    Lfm2Moe,
    /// `gemma4` (Google Gemma 4): sliding-window and full attention with different head widths, a dense GELU MLP and, in the MoE
    /// variants, a parallel routed-expert branch (spec S17-R013). CPU engine only.
    Gemma4,
    /// `deepseek2` (DeepSeek V2/V3): MLA attention, grouped biased routing, a shared expert, leading dense layers (spec S17f).
    /// CPU engine only.
    Deepseek2,
    /// `deepseek32` (DeepSeek V3.2): the `deepseek2` graph with DeepSeek Sparse Attention (a lightning indexer picks the
    /// positions each token reads; spec S17g). CPU engine only, run by the same module as [`Arch::Deepseek2`].
    Deepseek32,
    /// `deepseek4` (DeepSeek V4): hyper-connections, compressed and windowed multi-query attention with an indexer, grouped
    /// output projection, hash-routed leading layers (spec S17h). CPU engine only.
    Deepseek4,
    /// `deepseek41` (DeepSeek V4.1): V4's residual structure with a lagged pre-mix, shared compressor and indexer rows, an
    /// optional two-level indexer selection and an optional n-gram embedding (spec S17i). CPU engine only.
    Deepseek41,
    /// `nemochonk` (Mistral 5 Nano): three wide residual streams, gated-delta-product and sparse multi-query attention
    /// blocks, dense and latent-MoE feed-forward blocks (ADR 0057, spec S26). CPU engine, with an optional matvec
    /// offload to Vulkan (spec S27).
    Nemochonk,
}

/// The families [`Arch::from_name`] resolves, as listed in the errors.
const SUPPORTED: &str = "qwen35moe, qwen35, qwen4exp, qwen3moe, qwen3, qwen2moe, bailingmoe3, granitehybrid, nemotron_h_moe, lfm2moe, gemma4, gpt-oss, deepseek2, deepseek32, deepseek4, deepseek41, nemochonk, llama (mixture of experts)";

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
    /// `general.architecture = "llama"` without `llama.expert_count > 0`: the dense llama graph is not implemented
    /// (spec S17d-R001).
    #[error(
        "dense llama not supported yet: architecture \"llama\" with no llama.expert_count > 0 is a dense model, \
         which this engine does not run; this engine runs: {}",
        SUPPORTED
    )]
    DenseLlama,
    /// The file declares Hadamard-folded weights (`prism.hadamard.*`), which only the dense `qwen35` family applies
    /// (spec S17-R009); any other family would run the rotated weights as if they were plain ones.
    #[error(
        "architecture {0:?} with prism.hadamard.* metadata (Hadamard-folded weights) is not supported: only the dense \"qwen35\" family applies the transform"
    )]
    HadamardFolded(String),
}

impl Arch {
    /// Every family that [`Self::from_name`] resolves. [`Arch::Mixtral`] is not listed: its name is `llama`, which
    /// needs the file (see [`Self::from_gguf`]).
    pub const ALL: &'static [Arch] = &[
        Arch::Qwen35Moe,
        Arch::Qwen35,
        Arch::Qwen4Exp,
        Arch::Qwen3Moe,
        Arch::Qwen3,
        Arch::Qwen2Moe,
        Arch::Bailingmoe3,
        Arch::Granitehybrid,
        Arch::NemotronHMoe,
        Arch::Lfm2Moe,
        Arch::Gemma4,
        Arch::GptOss,
        Arch::Deepseek2,
        Arch::Deepseek32,
        Arch::Deepseek4,
        Arch::Deepseek41,
        Arch::Nemochonk,
    ];

    /// The `general.architecture` string.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen35 => "qwen35",
            Self::Qwen4Exp => "qwen4exp",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen3 => "qwen3",
            Self::Qwen2Moe => "qwen2moe",
            Self::Bailingmoe3 => "bailingmoe3",
            Self::Granitehybrid => "granitehybrid",
            Self::NemotronHMoe => "nemotron_h_moe",
            Self::Lfm2Moe => "lfm2moe",
            Self::Gemma4 => "gemma4",
            Self::Mixtral => "llama",
            Self::GptOss => "gpt-oss",
            Self::Deepseek2 => "deepseek2",
            Self::Deepseek32 => "deepseek32",
            Self::Deepseek4 => "deepseek4",
            Self::Deepseek41 => "deepseek41",
            Self::Nemochonk => "nemochonk",
        }
    }

    /// Resolves a `general.architecture` value exactly (no case folding, no fallback). `llama` is refused here
    /// because it needs the file to tell the MoE family from the dense one; use [`Self::from_gguf`].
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
                supported: SUPPORTED.to_owned(),
            })
    }

    /// Resolves the family of an opened file: `llama` with `llama.expert_count > 0` is [`Arch::Mixtral`]; `llama`
    /// without it is [`ArchError::DenseLlama`]; any other name goes through [`Self::from_name`].
    ///
    /// # Errors
    /// [`ArchError`].
    pub fn from_gguf(set: &GgufSet) -> Result<Self, ArchError> {
        let name = set.get_str("general.architecture").unwrap_or_default();
        if name == "llama" {
            // a present but malformed expert_count is still the MoE family: Mixtral::load names that key in its error
            return match set.get("llama.expert_count") {
                None => Err(ArchError::DenseLlama),
                Some(_) if set.get_u64("llama.expert_count") == Some(0) => {
                    Err(ArchError::DenseLlama)
                }
                Some(_) if crate::hadamard::is_folded(set) => {
                    Err(ArchError::HadamardFolded(name.to_owned()))
                }
                Some(_) => Ok(Self::Mixtral),
            };
        }
        let arch = Self::from_name(name)?;
        if crate::hadamard::is_folded(set) && arch != Self::Qwen35 {
            return Err(ArchError::HadamardFolded(name.to_owned()));
        }
        Ok(arch)
    }
}
