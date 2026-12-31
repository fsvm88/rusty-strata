//! The native Vulkan engine as a server engine (ADR 0047, queue item 3): the dense Hadamard-folded `qwen35` family (Ternary
//! Bonsai) on `strata_vulkan::VkBonsai`, `qwen4exp` on `Qwen4Vk`, `qwen35moe`/dense `qwen35` on `Qwen35Vk`, `qwen3moe`
//! and dense `qwen3` on `Qwen3Vk`, `qwen2moe` on `Qwen2Vk`, `mixtral` on `MixtralVk`, `gpt-oss` on
//! `GptOssVk`, `deepseek2`/`deepseek32` on `Deepseek2Vk`, `gemma4` on `Gemma4Vk`, `nemotron_h_moe` on `NemotronVk`,
//! `lfm2moe` on `Lfm2Vk`, `granitehybrid` on `GraniteVk` and `bailingmoe3` on `BailingVk`, built only
//! with the `vulkan` feature. Plain generation and prompt-lookup drafts through the shared request path (`device_seq.rs`);
//! sessions are the CPU engine's own `qwen35` slot kind, so slots move between engines. The policy that chooses it is
//! `device.rs`. The MTP draft head of a Bonsai file and a per-row rewind of verify windows (ADR 0047). Not built: `/v1/vram`
//! for the dense engines, a CPU fallback on device loss (the engine unloads and reloads instead).

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use strata_engine::arch::Arch;
use strata_engine::attention::KvUsage;
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::MtpTuning;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;
use strata_template::ChatTemplate;
use strata_tok::{SpecialTokens, Tokenizer};
use strata_vulkan::topk::TopK;
use strata_vulkan::{
    BailingVk, Deepseek2Vk, Deepseek4Vk, Deepseek41Vk, Gemma4Vk, GptOssVk, GraniteVk, Lfm2Vk,
    MixtralVk, NemotronVk, Qwen2Vk, Qwen3Vk, Qwen4Vk, Qwen35Vk, VkBonsai, VkError,
};

use crate::device::Refusal;
use crate::device_seq::{
    DeviceSeq, MtpSource, RequestCtx, SNAPSHOT_ENTRIES, TopStep, check_request, run_request,
    snapshot_budget,
};
use crate::engine::{Engine, EngineError, GenRequest, GenStats, LoadInfo, SlotFail, SlotInfo};
use crate::slots::vocab_rows;
use crate::spec_support::SnapshotCache;

/// Extra free device memory a governed `qwen4exp` load keeps above the configured reserve while layer-major prompt
/// prefill is active (production width, 8k < context <= 16k): the macro-chunk residual buffer (cap 384 MiB) and the
/// expert staging buffer (up to ~640 MiB for the widest Q6_K slot class on the 40 x 256 pack) are allocated for the
/// prompt and would otherwise be placed in system memory (GTT) on a card filled to the reserve, which slows prefill.
/// With the default 500 MiB reserve this leaves 1,268 MiB free at rest, so the prompt peak stays in VRAM even when
/// another program on the desktop grows a little during the load.
const QWEN4_PREFILL_RESERVE: u64 = 768 << 20;

/// Default host RAM cache preload at load: the HIP server's `DEFAULT_HOST_EXPERT_PRELOAD_MIB`, bounded by the host
/// cache's soft/hard ceilings and `MemAvailable` reserve.
const DEFAULT_HOST_EXPERT_PRELOAD_MIB: u64 = 16384;

/// Stages the profile's hottest non-resident experts into the Vulkan host cache at load
/// (`STRATA_HOST_EXPERT_PRELOAD_MIB`, 0 disables), so the first requests' device misses come from RAM.
fn preload_host_cache(
    e: &Qwen4Vk,
) -> Result<strata_vulkan::qwen4::HostPreloadReport, strata_vulkan::VkError> {
    let mib = strata_gguf::switch::number::<u64>("STRATA_HOST_EXPERT_PRELOAD_MIB")
        .unwrap_or(DEFAULT_HOST_EXPERT_PRELOAD_MIB);
    if mib == 0 || !e.host_expert_cache_enabled() {
        return Ok(strata_vulkan::qwen4::HostPreloadReport::default());
    }
    let began = std::time::Instant::now();
    let r = e.preload_host_experts(mib << 20)?;
    if r.experts > 0 {
        tracing::info!(
            target: "strata::device",
            experts = r.experts,
            mib = r.bytes >> 20,
            seconds = began.elapsed().as_secs_f64(),
            "host expert cache preloaded from the profile"
        );
    }
    Ok(r)
}

/// How the Vulkan engine is built.
#[derive(Debug, Clone, Default)]
pub struct VulkanOptions {
    /// Sampled tokens by Gumbel-max.
    pub gumbel: bool,
    /// Longest prompt-lookup draft verified per step (0 = off).
    pub spec_draft: usize,
    /// The adaptive draft length.
    pub spec_adaptive: bool,
    /// The upstream sampled/MTP tuning switches.
    pub mtp_tuning: MtpTuning,
    /// How the KV cells are stored (`--kv f32|f16|int8|q4_0|k8v4`).
    pub kv: strata_vulkan::KvKind,
    /// `device.expert_cache_mib` for `qwen4exp` on Vulkan (None: 4 GiB).
    pub expert_cache_mib: Option<u64>,
    /// `device.expert_profile` for `qwen4exp` on Vulkan (preloaded hottest experts).
    pub expert_profile: Option<std::path::PathBuf>,
    /// `device.vram_reserve_mib` (ADR 0056): free card memory kept for other programs.
    pub vram_reserve_mib: u64,
    /// `device.vram_budget_mib`: a hard cap on device bytes.
    pub vram_budget_mib: Option<u64>,
    /// `device.vram_governor`: size and settle the Qwen4 expert cache from the reserve.
    pub vram_governor: bool,
    /// `--mtp`: the draft head's file for qwen4exp on Vulkan.
    pub mtp_path: Option<std::path::PathBuf>,
    /// `--mtp-draft-vocab`: the draft head's token subset.
    pub mtp_draft_vocab: Option<std::path::PathBuf>,
    /// `device.expert_adapt_every`: device tokens between adaptive expert passes.
    pub expert_adapt_every: Option<u64>,
    /// Swaps per adaptive pass (0 uses the default 64).
    pub expert_adapt_max_swaps: usize,
    /// `device.expert_profile_save`: where the learned routing profile is written.
    pub expert_profile_save: Option<std::path::PathBuf>,
    /// Time between periodic profile saves.
    pub expert_profile_save_every: Option<std::time::Duration>,
    /// `device.expert_segment_mib` (S08-R016): device segment buffer size of the expert slot pool (None keeps the
    /// default). Each segment holds `floor(bytes / slot bytes)` experts.
    pub expert_segment_mib: Option<u64>,
}

/// The loaded native Vulkan model.
enum VulkanModel {
    Bonsai(Box<VkBonsai<'static>>),
    Qwen4(Box<Qwen4Vk<'static>>),
    Qwen35(Box<Qwen35Vk<'static>>),
    Qwen3(Box<Qwen3Vk<'static>>),
    Qwen2(Box<Qwen2Vk<'static>>),
    Mixtral(Box<MixtralVk<'static>>),
    GptOss(Box<GptOssVk<'static>>),
    Deepseek2(Box<Deepseek2Vk<'static>>),
    Deepseek4(Box<Deepseek4Vk<'static>>),
    Deepseek41(Box<Deepseek41Vk<'static>>),
    Gemma4(Box<Gemma4Vk<'static>>),
    Nemotron(Box<NemotronVk<'static>>),
    Lfm2(Box<Lfm2Vk<'static>>),
    Granite(Box<GraniteVk<'static>>),
    Bailing(Box<BailingVk<'static>>),
}

impl VulkanModel {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        match self {
            Self::Bonsai(e) => e.forward(token),
            Self::Qwen4(e) => e.step(token),
            Self::Qwen35(e) => e.step(token),
            Self::Qwen3(e) => e.step(token),
            Self::Qwen2(e) => e.step(token),
            Self::Mixtral(e) => e.step(token),
            Self::GptOss(e) => e.step(token),
            Self::Deepseek2(e) => e.step(token),
            Self::Deepseek4(e) => e.step(token),
            Self::Deepseek41(e) => e.step(token),
            Self::Gemma4(e) => e.step(token),
            Self::Nemotron(e) => e.step(token),
            Self::Lfm2(e) => e.step(token),
            Self::Granite(e) => e.step(token),
            Self::Bailing(e) => e.step(token),
        }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError> {
        match self {
            Self::Bonsai(e) => e.prefill(tokens).map(|_| ()),
            Self::Qwen4(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Qwen35(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Qwen3(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Qwen2(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Mixtral(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::GptOss(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Deepseek2(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Deepseek4(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Deepseek41(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Gemma4(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Nemotron(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Lfm2(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Granite(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
            Self::Bailing(e) => {
                e.prefill(tokens)?;
                Ok(())
            }
        }
    }
    fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), VkError> {
        match self {
            Self::Qwen4(e) => e.step_residual(token),
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => Err(VkError::new(
                "only qwen4exp has a residual stream for the MTP draft head".into(),
            )),
        }
    }
    fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        match self {
            Self::Qwen4(e) => e.prefill_residual(tokens),
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => Err(VkError::new(
                "only qwen4exp has a residual stream for the MTP draft head".into(),
            )),
        }
    }
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        match self {
            Self::Bonsai(e) => e.window(tokens),
            Self::Qwen4(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Qwen35(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Qwen3(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Qwen2(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Mixtral(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::GptOss(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Deepseek2(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Deepseek4(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Deepseek41(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Gemma4(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Nemotron(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Lfm2(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Granite(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
            Self::Bailing(e) => {
                let mut rows = Vec::with_capacity(tokens.len() * e.vocab());
                for &t in tokens {
                    rows.extend(e.step(t)?);
                }
                Ok(rows)
            }
        }
    }
    fn prefill_piece(&self) -> usize {
        match self {
            Self::Bonsai(_) => strata_vulkan::CHUNK,
            Self::Qwen4(e) => e.prefill_piece(),
            Self::Qwen35(e) => e.chunk_rows(),
            Self::Qwen3(e) => e.chunk_rows(),
            Self::Qwen2(e) => e.chunk_rows(),
            Self::Mixtral(e) => e.chunk_rows(),
            Self::GptOss(e) => e.chunk_rows(),
            Self::Deepseek2(e) => e.chunk_rows(),
            Self::Deepseek4(e) => e.chunk_rows(),
            Self::Deepseek41(e) => e.chunk_rows(),
            Self::Gemma4(e) => e.chunk_rows(),
            Self::Nemotron(e) => e.chunk_rows(),
            Self::Lfm2(e) => e.chunk_rows(),
            Self::Granite(e) => e.chunk_rows(),
            Self::Bailing(e) => e.chunk_rows(),
        }
    }
    fn window_piece(&self) -> usize {
        match self {
            Self::Bonsai(_) => strata_vulkan::WINDOW_MAX,
            Self::Qwen4(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => usize::MAX,
        }
    }
    fn reset(&mut self) -> Result<(), VkError> {
        match self {
            Self::Bonsai(e) => e.reset(),
            Self::Qwen4(e) => e.reset(),
            Self::Qwen35(e) => e.reset(),
            Self::Qwen3(e) => e.reset(),
            Self::Qwen2(e) => e.reset(),
            Self::Mixtral(e) => e.reset(),
            Self::GptOss(e) => e.reset(),
            Self::Deepseek2(e) => e.reset(),
            Self::Deepseek4(e) => e.reset(),
            Self::Deepseek41(e) => e.reset(),
            Self::Gemma4(e) => e.reset(),
            Self::Nemotron(e) => e.reset(),
            Self::Lfm2(e) => e.reset(),
            Self::Granite(e) => e.reset(),
            Self::Bailing(e) => e.reset(),
        }
    }
    fn mark(&self) -> bool {
        match self {
            Self::Bonsai(e) => e.mark().is_ok(),
            Self::Qwen4(e) => e.mark().is_ok(),
            Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => false,
        }
    }
    fn rollback(&mut self) -> Result<(), VkError> {
        match self {
            Self::Bonsai(e) => e.rollback().map(|_| ()),
            Self::Qwen4(e) => e.rollback().map(|_| ()),
            Self::Qwen35(_) => Err(VkError::new(
                "qwen35moe has no device rollback point".into(),
            )),
            Self::Qwen3(_) => Err(VkError::new(
                "qwen3/qwen3moe has no device rollback point".into(),
            )),
            Self::Qwen2(_) => Err(VkError::new("qwen2moe has no device rollback point".into())),
            Self::Mixtral(_) => Err(VkError::new("mixtral has no device rollback point".into())),
            Self::GptOss(_) => Err(VkError::new("gpt-oss has no device rollback point".into())),
            Self::Deepseek2(_) => Err(VkError::new(
                "deepseek2 has no device rollback point".into(),
            )),
            Self::Deepseek4(_) => Err(VkError::new(
                "deepseek4 has no device rollback point".into(),
            )),
            Self::Deepseek41(_) => Err(VkError::new(
                "deepseek41 has no device rollback point".into(),
            )),
            Self::Gemma4(_) => Err(VkError::new("gemma4 has no device rollback point".into())),
            Self::Nemotron(_) => Err(VkError::new(
                "nemotron_h_moe has no device rollback point".into(),
            )),
            Self::Lfm2(_) => Err(VkError::new("lfm2moe has no device rollback point".into())),
            Self::Granite(_) => Err(VkError::new(
                "granitehybrid has no device rollback point".into(),
            )),
            Self::Bailing(_) => Err(VkError::new(
                "bailingmoe3 has no device rollback point".into(),
            )),
        }
    }
    fn rewind_rows(&mut self, rows: usize) -> Result<bool, VkError> {
        match self {
            Self::Bonsai(e) => e.rewind_rows(rows),
            Self::Qwen4(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => Ok(false),
        }
    }
    fn mtp_len(&self) -> usize {
        match self {
            Self::Bonsai(e) => e.mtp_len(),
            Self::Qwen4(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => 0,
        }
    }
    fn mtp_ready(&self) -> bool {
        match self {
            Self::Bonsai(e) => e.mtp_ready(),
            Self::Qwen4(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => false,
        }
    }
    fn mtp_propose(&mut self, next: u32, max_draft: usize) -> Result<Vec<u32>, VkError> {
        match self {
            Self::Bonsai(e) => e.mtp_propose(next, max_draft),
            Self::Qwen4(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => Ok(Vec::new()),
        }
    }
    fn slot_bytes(&self, history: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        match self {
            Self::Bonsai(e) => e.slot_bytes(history, logits),
            Self::Qwen4(e) => e.slot_bytes(history, logits),
            Self::Qwen35(e) => e.slot_bytes(history, logits),
            Self::Qwen3(e) => e.slot_bytes(history, logits),
            Self::Qwen2(e) => e.slot_bytes(history, logits),
            Self::Mixtral(e) => e.slot_bytes(history, logits),
            Self::GptOss(e) => e.slot_bytes(history, logits),
            Self::Deepseek2(e) => e.slot_bytes(history, logits),
            Self::Deepseek4(e) => e.slot_bytes(history, logits),
            Self::Deepseek41(e) => e.slot_bytes(history, logits),
            Self::Gemma4(e) => e.slot_bytes(history, logits),
            Self::Nemotron(e) => e.slot_bytes(history, logits),
            Self::Lfm2(e) => e.slot_bytes(history, logits),
            Self::Granite(e) => e.slot_bytes(history, logits),
            Self::Bailing(e) => e.slot_bytes(history, logits),
        }
    }
    fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        match self {
            Self::Bonsai(e) => e.load_slot(bytes),
            Self::Qwen4(e) => e.load_slot(bytes),
            Self::Qwen35(e) => e.load_slot(bytes),
            Self::Qwen3(e) => e.load_slot(bytes),
            Self::Qwen2(e) => e.load_slot(bytes),
            Self::Mixtral(e) => e.load_slot(bytes),
            Self::GptOss(e) => e.load_slot(bytes),
            Self::Deepseek2(e) => e.load_slot(bytes),
            Self::Deepseek4(e) => e.load_slot(bytes),
            Self::Deepseek41(e) => e.load_slot(bytes),
            Self::Gemma4(e) => e.load_slot(bytes),
            Self::Nemotron(e) => e.load_slot(bytes),
            Self::Lfm2(e) => e.load_slot(bytes),
            Self::Granite(e) => e.load_slot(bytes),
            Self::Bailing(e) => e.load_slot(bytes),
        }
    }
    fn slot_encoder(
        &self,
        history: &[u32],
        logits: &[f32],
    ) -> Result<crate::device_seq::SlotEncoder, VkError> {
        match self {
            Self::Bonsai(e) => {
                let bytes = e.slot_bytes(history, logits)?;
                Ok(Box::new(move || bytes))
            }
            Self::Qwen4(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_qwen4(&id, &ids, &state, &logits)
                }))
            }
            Self::Qwen35(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_qwen35(&id, &ids, &state, &logits)
                }))
            }
            Self::Qwen3(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_qwen3(&id, &ids, &state, &logits)
                }))
            }
            Self::Qwen2(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_qwen2(&id, &ids, &state, &logits)
                }))
            }
            Self::Mixtral(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_mixtral(&id, &ids, &state, &logits)
                }))
            }
            Self::GptOss(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_gptoss(&id, &ids, &state, &logits)
                }))
            }
            Self::Deepseek2(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_deepseek2(&id, &ids, &state, &logits)
                }))
            }
            Self::Deepseek4(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_deepseek4(&id, &ids, &state, &logits)
                }))
            }
            Self::Deepseek41(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_deepseek41(&id, &ids, &state, &logits)
                }))
            }
            Self::Gemma4(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_gemma4(&id, &ids, &state, &logits)
                }))
            }
            Self::Nemotron(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_nemotron_h(&id, &ids, &state, &logits)
                }))
            }
            Self::Lfm2(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_lfm2(&id, &ids, &state, &logits)
                }))
            }
            Self::Granite(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_granitehybrid(&id, &ids, &state, &logits)
                }))
            }
            Self::Bailing(e) => {
                let id = e.model_id();
                let state = e.state()?;
                let ids = history.to_vec();
                let logits = logits.to_vec();
                Ok(Box::new(move || {
                    Slot::encode_bailingmoe3(&id, &ids, &state, &logits)
                }))
            }
        }
    }
    fn slot_bytes_estimate(&self) -> usize {
        match self {
            Self::Bonsai(_) => 0,
            Self::Qwen4(e) => e.slot_bytes_estimate(),
            Self::Qwen35(e) => e.slot_bytes_estimate(),
            Self::Qwen3(e) => e.slot_bytes_estimate(),
            Self::Qwen2(e) => e.slot_bytes_estimate(),
            Self::Mixtral(e) => e.slot_bytes_estimate(),
            Self::GptOss(e) => e.slot_bytes_estimate(),
            Self::Deepseek2(e) => e.slot_bytes_estimate(),
            Self::Deepseek4(e) => e.slot_bytes_estimate(),
            Self::Deepseek41(e) => e.slot_bytes_estimate(),
            Self::Gemma4(e) => e.slot_bytes_estimate(),
            Self::Nemotron(e) => e.slot_bytes_estimate(),
            Self::Lfm2(e) => e.slot_bytes_estimate(),
            Self::Granite(e) => e.slot_bytes_estimate(),
            Self::Bailing(e) => e.slot_bytes_estimate(),
        }
    }
    fn kv_usage(&self) -> KvUsage {
        match self {
            Self::Bonsai(e) => KvUsage {
                device: Some(e.kv_bytes()),
                host: Some(0),
            },
            Self::Qwen4(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Qwen35(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Qwen3(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Qwen2(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Mixtral(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::GptOss(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Deepseek2(e) => KvUsage {
                device: None,
                host: Some(e.kv_bytes() as u64),
            },
            Self::Deepseek4(e) => KvUsage {
                device: None,
                host: Some(e.kv_bytes() as u64),
            },
            Self::Deepseek41(e) => KvUsage {
                device: None,
                host: Some(e.kv_bytes() as u64),
            },
            Self::Gemma4(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Nemotron(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Lfm2(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Granite(e) => KvUsage {
                device: Some(e.kv_bytes() as u64),
                host: None,
            },
            Self::Bailing(e) => KvUsage {
                device: None,
                host: Some(e.kv_bytes() as u64),
            },
        }
    }
    fn vocab(&self) -> usize {
        match self {
            Self::Bonsai(e) => e.vocab(),
            Self::Qwen4(e) => e.vocab(),
            Self::Qwen35(e) => e.vocab(),
            Self::Qwen3(e) => e.vocab(),
            Self::Qwen2(e) => e.vocab(),
            Self::Mixtral(e) => e.vocab(),
            Self::GptOss(e) => e.vocab(),
            Self::Deepseek2(e) => e.vocab(),
            Self::Deepseek4(e) => e.vocab(),
            Self::Deepseek41(e) => e.vocab(),
            Self::Gemma4(e) => e.vocab(),
            Self::Nemotron(e) => e.vocab(),
            Self::Lfm2(e) => e.vocab(),
            Self::Granite(e) => e.vocab(),
            Self::Bailing(e) => e.vocab(),
        }
    }
    fn layer_count(&self) -> usize {
        match self {
            Self::Bonsai(e) => e.layer_count(),
            Self::Qwen4(e) => e.n_layer(),
            Self::Qwen35(e) => e.n_layer(),
            Self::Qwen3(e) => e.n_layer(),
            Self::Qwen2(e) => e.n_layer(),
            Self::Mixtral(e) => e.n_layer(),
            Self::GptOss(e) => e.n_layer(),
            Self::Deepseek2(e) => e.n_layer(),
            Self::Deepseek4(e) => e.n_layer(),
            Self::Deepseek41(e) => e.n_layer(),
            Self::Gemma4(e) => e.n_layer(),
            Self::Nemotron(e) => e.n_layer(),
            Self::Lfm2(e) => e.n_layer(),
            Self::Granite(e) => e.n_layer(),
            Self::Bailing(e) => e.n_layer(),
        }
    }
    /// Restores the ranked expert placement after a prompt prefill; returns how many experts were loaded.
    fn finish_prefill(&mut self) -> Result<usize, VkError> {
        match self {
            Self::Qwen4(e) => e.restore_profile_placement(),
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => Ok(0),
        }
    }
    fn take_expert_stats(&self) -> Option<strata_engine::expert_plan::ExpertStats> {
        match self {
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => None,
            Self::Qwen4(e) => Some(e.take_expert_stats()),
        }
    }
    /// Logs the Qwen4 host cache counters at request end (the HIP engine's policy line up to the staging clause).
    fn log_host_cache_stats(&self) {
        let Self::Qwen4(e) = self else {
            return;
        };
        if !e.host_expert_cache_enabled() {
            return;
        }
        let (hits, misses, resident, soft) = e.host_expert_cache_stats();
        let (copy_ns, copy_bytes, _) = e.take_host_copy();
        tracing::info!(
            target: "strata::engine",
            "host expert cache: {hits} hits, {misses} misses, {} MiB resident, soft {} MiB; \
             staged {} MiB from the file in {:.2} s",
            resident >> 20,
            soft >> 20,
            copy_bytes >> 20,
            copy_ns as f64 / 1e9
        );
    }
    fn n_expert(&self) -> usize {
        match self {
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => 0,
            Self::Deepseek4(e) => e.n_expert(),
            Self::Deepseek41(e) => e.n_expert(),
            Self::Qwen4(e) => e.n_expert(),
        }
    }
    fn expert_slots(&self) -> usize {
        match self {
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => 0,
            Self::Qwen4(e) => e.expert_slots(),
        }
    }
    fn take_route_counts(&self) -> Option<Vec<u64>> {
        match self {
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => None,
            Self::Qwen4(e) => Some(e.take_route_counts()),
        }
    }
    fn route_counts_snapshot(&self) -> Option<Vec<u64>> {
        match self {
            Self::Qwen4(e) => Some(e.route_counts_snapshot()),
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => None,
        }
    }
    fn adapt_from_counts(&mut self, counts: &[u64], max_swaps: usize) -> Result<usize, VkError> {
        match self {
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => Ok(0),
            Self::Qwen4(e) => e.adapt_from_counts(counts, max_swaps),
        }
    }
    fn set_cpu_experts(&mut self, k: usize) -> Result<(), VkError> {
        match self {
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => Ok(()),
            Self::Qwen4(e) => e.set_cpu_experts(k),
        }
    }
    fn cpu_pool_counts(&self) -> strata_vulkan::CpuPoolCounts {
        match self {
            Self::Bonsai(_)
            | Self::Qwen35(_)
            | Self::Qwen3(_)
            | Self::Qwen2(_)
            | Self::Mixtral(_)
            | Self::GptOss(_)
            | Self::Deepseek2(_)
            | Self::Deepseek4(_)
            | Self::Deepseek41(_)
            | Self::Gemma4(_)
            | Self::Nemotron(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_) => strata_vulkan::CpuPoolCounts::default(),
            Self::Qwen4(e) => e.cpu_pool_counts(),
        }
    }
}

/// The live sequence: the engine and the token history it holds (the engine keeps only positions).
struct Live {
    eng: VulkanModel,
    history: Vec<u32>,
    failed: bool,
    /// The history length at the last device rollback point ([`DeviceSeq::device_mark`]).
    mark_len: std::cell::Cell<usize>,
}

/// Learned route totals per `(layer, expert)`, layer-major (`RouteTotals` of the HIP tier, S08-R013).
#[derive(Debug, Clone, Default)]
struct RouteTotals {
    n_layers: usize,
    n_expert: usize,
    slots: u64,
    /// Decayed at each adaptive pass; the adaptive pass and the profile rank these.
    counts: Vec<u64>,
    /// Never-decayed totals written beside the profile for a later run.
    lifetime: Vec<u64>,
}

/// Swaps per layer in one adaptive pass when the server did not set `device.expert_adapt_max_swaps`: 64 fits every
/// expert whose request counts beat a resident's in one pass on the real Qwen4 pack (a 64-token cap stopped at 32
/// swaps/layer on the first pass and decoded 8-10 tok/s slower on the next request; 128 changed nothing further).
pub(crate) const DEFAULT_ADAPT_SWAPS: usize = 64;
const ADAPT_DECAY_NUM: u64 = 7;
const ADAPT_DECAY_DEN: u64 = 8;

fn decayed(count: u64) -> u64 {
    let (whole, rest) = (count / ADAPT_DECAY_DEN, count % ADAPT_DECAY_DEN);
    whole * ADAPT_DECAY_NUM + rest * ADAPT_DECAY_NUM / ADAPT_DECAY_DEN
}

/// The CPU/server KV format matching a Vulkan cache kind, for the governor's KV estimate (`vram_governor`).
fn kv_format(kv: strata_vulkan::KvKind) -> strata_engine::attention::KvFormat {
    match kv {
        strata_vulkan::KvKind::F32 => strata_engine::attention::KvFormat::F32,
        strata_vulkan::KvKind::F16 => strata_engine::attention::KvFormat::F16,
        strata_vulkan::KvKind::Int8 => strata_engine::attention::KvFormat::Int8,
        strata_vulkan::KvKind::Q4 => strata_engine::attention::KvFormat::Q4,
        strata_vulkan::KvKind::K8V4 => strata_engine::attention::KvFormat::K8V4,
    }
}

fn counts_path(profile_save: &Path) -> std::path::PathBuf {
    let mut p = profile_save.as_os_str().to_owned();
    p.push(".counts");
    std::path::PathBuf::from(p)
}

/// A model on the Vulkan device behind the server's `Engine` trait.
pub struct VulkanBackedEngine {
    /// Device top-K for plain decoding (`STRATA_DEVICE_TOPK`, S05-R014), and the steps it has served.
    device_top_k: AtomicBool,
    device_top_steps: AtomicU64,
    /// Declared before `set`: the device buffers drop first.
    live: Mutex<Option<Live>>,
    arch: Arch,
    set: &'static GgufSet,
    name: String,
    path: String,
    context: usize,
    options: VulkanOptions,
    /// The parsed expert profile of a `qwen4exp` model, kept for ranking the experts a governor grow adds.
    profile: Mutex<Option<Arc<strata_engine::expert_plan::Profile>>>,
    tok: Tokenizer,
    template: ChatTemplate,
    /// The template's turn marker (S10-R008, S19-R118).
    turn: Option<u32>,
    stop: Vec<u32>,
    /// The logits after the last fed token, for a slot save.
    session: Mutex<Option<Vec<f32>>>,
    /// Saved sessions (the recurrent state cannot be truncated, so a prefix is restored instead).
    snapshots: Mutex<SnapshotCache>,
    load_info: Mutex<Option<LoadInfo>>,
    mtp_subset: Mutex<Option<std::sync::Arc<strata_engine::mtp::MtpSubsetHead>>>,
    before_load: Vec<String>,
    governor_reserve: AtomicU64,
    governor: Mutex<crate::vram_governor::Governor>,
    governor_resizes: AtomicU64,
    governor_clock: Instant,
    mtp: Option<&'static GgufSet>,
    mtp_draft_ids: Option<Vec<u32>>,
    mtp_model: Mutex<Option<Arc<Qwen4Exp<'static>>>>,
    routes: Mutex<RouteTotals>,
    adapt_tokens: AtomicU64,
    last_profile_save: Mutex<Instant>,
    expert_swaps: AtomicU64,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl VulkanBackedEngine {
    /// Opens the file and loads it onto the Vulkan device.
    ///
    /// # Errors
    /// The [`Refusal`] that keeps the Vulkan engine from starting: a file outside the Vulkan architectures (dense folded
    /// `qwen35`, `qwen35moe`/dense `qwen35`, `qwen3moe`/dense `qwen3`, `qwen2moe`, `mixtral`, `gpt-oss`, `deepseek2`/`deepseek32`, `gemma4`, `nemotron_h_moe`, `lfm2moe`, `granitehybrid`, `bailingmoe3`, `qwen4exp`), an unsupported
    /// option, no device, or a failed load.
    pub fn open(
        path: &Path,
        name: &str,
        context: usize,
        options: VulkanOptions,
        before_load: &[String],
    ) -> Result<Self, Refusal> {
        Self::open_with(path, name, context, options, before_load, false)
    }

    /// As [`Self::open`], but the model is not put on the Vulkan device: the engine starts unloaded and the first
    /// request (or `load`) builds it (`lifecycle.lazy_load`, S13-R005). The file header, architecture and tokenizer are
    /// still checked here; the `before_load` program runs at that first load instead of now.
    ///
    /// # Errors
    /// As [`Self::open`], except for what only the device load can refuse, which `load` reports.
    pub fn open_lazy(
        path: &Path,
        name: &str,
        context: usize,
        options: VulkanOptions,
        before_load: &[String],
    ) -> Result<Self, Refusal> {
        Self::open_with(path, name, context, options, before_load, true)
    }

    fn open_with(
        path: &Path,
        name: &str,
        context: usize,
        options: VulkanOptions,
        before_load: &[String],
        lazy: bool,
    ) -> Result<Self, Refusal> {
        let began = std::time::Instant::now();
        if !lazy {
            crate::hook::before_load(before_load).map_err(Refusal::Failed)?;
        }
        let file_err =
            |e: &dyn std::fmt::Display| Refusal::Failed(format!("{}: {e}", path.display()));
        let set = GgufSet::open(path).map_err(|e| file_err(&e))?;
        set.check_complete().map_err(|e| file_err(&e))?;
        let arch = Arch::from_gguf(&set).map_err(|e| Refusal::Architecture(e.to_string()))?;
        let folded = strata_engine::hadamard::is_folded(&set);
        let qwen35vk = arch == Arch::Qwen35Moe || (arch == Arch::Qwen35 && !folded);
        let qwen3vk = arch == Arch::Qwen3Moe || arch == Arch::Qwen3;
        let qwen2vk = arch == Arch::Qwen2Moe;
        let mixtralvk = arch == Arch::Mixtral;
        let gptossvk = arch == Arch::GptOss;
        let deepseek2vk = matches!(arch, Arch::Deepseek2 | Arch::Deepseek32);
        let deepseek4vk = matches!(arch, Arch::Deepseek4 | Arch::Deepseek41);
        let gemma4vk = arch == Arch::Gemma4;
        let nemotronvk = arch == Arch::NemotronHMoe;
        let lfm2vk = arch == Arch::Lfm2Moe;
        let granitevk = arch == Arch::Granitehybrid;
        let bailingvk = arch == Arch::Bailingmoe3;
        let ok = arch == Arch::Qwen4Exp
            || (arch == Arch::Qwen35 && folded)
            || qwen35vk
            || qwen3vk
            || qwen2vk
            || mixtralvk
            || gptossvk
            || deepseek2vk
            || deepseek4vk
            || gemma4vk
            || nemotronvk
            || lfm2vk
            || granitevk
            || bailingvk;
        if !ok {
            return Err(Refusal::Architecture(format!(
                "{} has no Vulkan path; the Vulkan engine runs dense Hadamard-folded qwen35, qwen35moe/dense qwen35, qwen3moe/dense qwen3, qwen2moe, mixtral, gpt-oss, deepseek2/deepseek32, deepseek4/deepseek41, gemma4, nemotron_h_moe, lfm2moe, granitehybrid, bailingmoe3 and qwen4exp (ADR 0047, ADR 0061)",
                arch.name()
            )));
        }
        if (qwen35vk
            || qwen3vk
            || qwen2vk
            || mixtralvk
            || gptossvk
            || deepseek2vk
            || deepseek4vk
            || gemma4vk
            || nemotronvk
            || lfm2vk
            || granitevk
            || bailingvk)
            && !matches!(options.kv, strata_vulkan::KvKind::F32)
        {
            return Err(Refusal::Option(
                "--kv on the Vulkan engine (qwen35moe/dense qwen35, qwen3moe/dense qwen3, qwen2moe, mixtral, gpt-oss, deepseek2/deepseek32, deepseek4/deepseek41, gemma4, nemotron_h_moe, lfm2moe, granitehybrid and bailingmoe3 currently support an f32 KV cache only)"
                    .into(),
            ));
        }
        let set: &'static GgufSet = Box::leak(Box::new(set));
        let mtp: Option<&'static GgufSet> = match &options.mtp_path {
            Some(p) => {
                let m = GgufSet::open(p)
                    .map_err(|e| Refusal::Failed(format!("{}: {e}", p.display())))?;
                m.check_complete()
                    .map_err(|e| Refusal::Failed(format!("{}: {e}", p.display())))?;
                Some(Box::leak(Box::new(m)))
            }
            None => None,
        };
        let tok = Tokenizer::from_gguf(set).map_err(|e| Refusal::Failed(e.to_string()))?;
        let mtp_draft_ids = match &options.mtp_draft_vocab {
            Some(path) => {
                let bytes = std::fs::read(path)
                    .map_err(|e| Refusal::Failed(format!("{}: {e}", path.display())))?;
                let v = strata_tok::DraftVocab::from_bytes(&bytes)
                    .map_err(|e| Refusal::Failed(format!("{}: {e}", path.display())))?;
                let n_vocab = vocab_rows(set, tok.vocab_size());
                v.check(n_vocab)
                    .map_err(|e| Refusal::Failed(format!("{}: {e}", path.display())))?;
                Some(v.ids().to_vec())
            }
            None => None,
        };
        let template = ChatTemplate::from_gguf(set).map_err(|e| Refusal::Failed(e.to_string()))?;
        let special =
            SpecialTokens::from_gguf(set, &tok).map_err(|e| Refusal::Failed(e.to_string()))?;
        for w in &special.warnings {
            tracing::warn!(target: "strata::load", "{w}");
        }
        let governor_reserve = AtomicU64::new(options.vram_reserve_mib << 20);
        let engine = Self {
            device_top_k: AtomicBool::new(strata_gguf::switch::default_on("STRATA_DEVICE_TOPK")),
            device_top_steps: AtomicU64::new(0),
            live: Mutex::new(None),
            arch,
            set,
            name: name.to_owned(),
            path: path.display().to_string(),
            context,
            options,
            profile: Mutex::new(None),
            turn: crate::cpu::template_turn_tokens(&tok, &template).0,
            tok,
            template,
            stop: special.eog,
            session: Mutex::new(None),
            snapshots: Mutex::new(SnapshotCache::new(SNAPSHOT_ENTRIES, snapshot_budget())),
            load_info: Mutex::new(None),
            mtp_subset: Mutex::new(None),
            before_load: before_load.to_vec(),
            governor_reserve,
            governor: Mutex::new(crate::vram_governor::Governor::default()),
            governor_resizes: AtomicU64::new(0),
            governor_clock: Instant::now(),
            mtp,
            mtp_draft_ids,
            mtp_model: Mutex::new(None),
            routes: Mutex::new(RouteTotals::default()),
            adapt_tokens: AtomicU64::new(0),
            last_profile_save: Mutex::new(Instant::now()),
            expert_swaps: AtomicU64::new(0),
        };
        if lazy {
            return Ok(engine);
        }
        let live = engine.build()?;
        engine.record_load(began.elapsed().as_secs_f64());
        *lock(&engine.live) = Some(live);
        Ok(engine)
    }

    /// The governor's resizes since the engine opened (ADR 0056 G3).
    #[must_use]
    pub fn governor_resizes(&self) -> u64 {
        self.governor_resizes.load(Ordering::Relaxed)
    }

    /// Test accessor (S19-R152): device and host residency of every routed expert, layer-major, or `None` when no
    /// qwen4exp model is loaded.
    #[must_use]
    pub fn expert_cache_residency(&self) -> Option<(Vec<bool>, Vec<bool>)> {
        let guard = lock(&self.live);
        match &guard.as_ref()?.eng {
            VulkanModel::Qwen4(e) => Some(e.expert_residency()),
            _ => None,
        }
    }

    /// Test hook (S19-R158): sets the governor's reserve the way `resize_expert_cache` does, but does not resize the
    /// pool, so a following `governor_tick` sees the shortfall itself.
    pub fn set_governor_reserve_unapplied_mib(&self, reserve_mib: u64) {
        self.governor_reserve
            .store(reserve_mib.saturating_mul(1 << 20), Ordering::Relaxed);
    }

    /// One line for the start-up log.
    #[must_use]
    pub fn describe(&self) -> String {
        let layers = lock(&self.live).as_ref().map(|l| l.eng.layer_count());
        match layers {
            Some(n) => format!(
                "{}: {} on the Vulkan engine (native), context {}, {} of {} layers on the device",
                self.name,
                self.arch.name(),
                self.context,
                n,
                n
            ),
            None => format!(
                "{}: {} on the Vulkan engine (native), context {} (not loaded)",
                self.name,
                self.arch.name(),
                self.context
            ),
        }
    }

    /// The device byte ceiling of the expert cache: `device.expert_cache_mib` and the file's experts, further capped
    /// by `device.vram_budget_mib` after the other device bytes (`current` is the cache's allocated bytes now).
    fn expert_ceiling(&self, total: u64, current: u64) -> u64 {
        let mut ceiling = self
            .options
            .expert_cache_mib
            .map_or(total, |m| (m << 20).min(total));
        if let Some(budget_mib) = self.options.vram_budget_mib {
            let (used, _) = strata_vulkan::device_bytes();
            let fixed = used.saturating_sub(current);
            ceiling = ceiling.min((budget_mib << 20).saturating_sub(fixed));
        }
        ceiling.min(total)
    }

    /// Headroom for the layer-major prefill's temporary device buffers (`QWEN4_PREFILL_RESERVE`); zero when the model
    /// is not a production-width `qwen4exp` in the context range where layer-major prefill runs.
    fn prefill_headroom(&self) -> u64 {
        let production = self
            .set
            .get_u64("qwen4exp.embedding_length")
            .is_some_and(|e| e >= 1024);
        if self.arch == Arch::Qwen4Exp && production && self.context > 8192 && self.context <= 16384
        {
            QWEN4_PREFILL_RESERVE
        } else {
            0
        }
    }

    /// The reserve the governor and settles actually keep free: the configured reserve plus the Qwen4 prefill
    /// headroom (which is ours to reuse between prompts, not a margin for other programs).
    fn effective_reserve(&self) -> u64 {
        self.governor_reserve
            .load(Ordering::Relaxed)
            .saturating_add(self.prefill_headroom())
    }

    /// The expert ranking a resize or preload follows (transposed from `hip.rs::resize_counts`): the recent route counts
    /// once any traffic has been seen, else the profile's ranked scores (the hottest of `n` scores `n`, unranked 0).
    fn resize_ranking(&self) -> Vec<u64> {
        let r = lock(&self.routes);
        if r.counts.iter().any(|&c| c > 0) {
            return r.counts.clone();
        }
        let dims = r.n_layers.saturating_mul(r.n_expert);
        let mut scores = vec![0u64; dims.max(r.counts.len())];
        if let Some(profile) = lock(&self.profile).as_ref() {
            let n_expert = profile.n_expert as usize;
            let n = profile.ranked.len() as u64;
            for (i, &(l, e)) in profile.ranked.iter().enumerate() {
                let at = l as usize * n_expert + e as usize;
                if let Some(score) = scores.get_mut(at) {
                    *score = n - i as u64;
                }
            }
        }
        if scores.iter().any(|&s| s > 0) {
            return scores;
        }
        if r.lifetime.len() == scores.len() && r.lifetime.iter().any(|&c| c > 0) {
            return r.lifetime.clone();
        }
        r.counts.clone()
    }

    /// Fills the empty expert slots with the hottest non-resident experts of the current ranking (a profile preload
    /// before the first request, or the experts a governor grow just made room for).
    fn preload_new_slots(&self, e: &mut Qwen4Vk) -> Result<usize, strata_vulkan::VkError> {
        let free = e.expert_slots().saturating_sub(e.expert_resident_slots());
        if free == 0 {
            return Ok(0);
        }
        let ranking = self.resize_ranking();
        if ranking.is_empty() {
            return Ok(0);
        }
        let loaded = e.preload_hottest(&ranking, free)?;
        if loaded > 0 {
            tracing::info!(
                target: "strata::device",
                experts = loaded,
                slots = e.expert_slots(),
                "expert slots preloaded"
            );
        }
        Ok(loaded)
    }

    /// Resizes the slot pool to `target` bytes, takes the card back to `reserve` when a grow overshot (ADR 0056
    /// S19-R150), and preloads the newly added slots from the current ranking. Returns `(freed, added)` including a
    /// correction pass.
    fn apply_resize(
        &self,
        e: &mut Qwen4Vk,
        target: u64,
        reserve: u64,
        correct_overshoot: bool,
    ) -> Result<(u64, u64), String> {
        let (mut freed, mut added) = e
            .resize_expert_cache_bytes(target)
            .map_err(|err| format!("VRAM: {err}"))?;
        if added > 0
            && correct_overshoot
            && let Some(free) = e.device_free_bytes()
            && let crate::vram_governor::Settle::Shrink(short) =
                crate::vram_governor::up_to_reserve(free, reserve)
        {
            let after = e.expert_cache_capacity_bytes();
            let next = after.saturating_sub(short);
            if next != after {
                let (f, a) = e
                    .resize_expert_cache_bytes(next)
                    .map_err(|err| format!("VRAM: {err}"))?;
                freed = freed.saturating_add(f);
                added = added.saturating_add(a);
            }
        }
        if added > 0 {
            self.preload_new_slots(e)
                .map_err(|err| format!("VRAM: {err}"))?;
        }
        if freed > 0
            && e.host_expert_cache_enabled()
            && let Err(err) = preload_host_cache(e)
        {
            tracing::warn!(target: "strata::device", error = %err,
                "host expert cache preload after a shrink failed");
        }
        Ok((freed, added))
    }

    fn build(&self) -> Result<Live, Refusal> {
        let qwen35vk = self.arch == Arch::Qwen35Moe
            || (self.arch == Arch::Qwen35 && !strata_engine::hadamard::is_folded(self.set));
        let eng = if self.arch == Arch::Qwen4Exp {
            self.build_qwen4()?
        } else if qwen35vk {
            self.build_qwen35()?
        } else if self.arch == Arch::Qwen3Moe || self.arch == Arch::Qwen3 {
            self.build_qwen3()?
        } else if self.arch == Arch::Qwen2Moe {
            self.build_qwen2()?
        } else if self.arch == Arch::Mixtral {
            self.build_mixtral()?
        } else if self.arch == Arch::GptOss {
            self.build_gptoss()?
        } else if matches!(self.arch, Arch::Deepseek2 | Arch::Deepseek32) {
            self.build_deepseek2()?
        } else if self.arch == Arch::Deepseek4 {
            self.build_deepseek4()?
        } else if self.arch == Arch::Deepseek41 {
            self.build_deepseek41()?
        } else if self.arch == Arch::Gemma4 {
            self.build_gemma4()?
        } else if self.arch == Arch::NemotronHMoe {
            self.build_nemotron()?
        } else if self.arch == Arch::Lfm2Moe {
            self.build_lfm2()?
        } else if self.arch == Arch::Granitehybrid {
            self.build_granite()?
        } else if self.arch == Arch::Bailingmoe3 {
            self.build_bailing()?
        } else {
            self.build_bonsai()?
        };
        Ok(Live {
            eng,
            history: Vec::new(),
            failed: false,
            mark_len: std::cell::Cell::new(0),
        })
    }

    // Each engine constructor lives in its own non-inlined frame: keeping every engine's local value on `build`'s
    // frame summed ~1 MB and pushed the Qwen35 open path over the 2 MiB test-thread stack.
    #[inline(never)]
    fn build_qwen4(&self) -> Result<VulkanModel, Refusal> {
        let ceiling_bytes = self
            .options
            .expert_cache_mib
            .map(|m| m.saturating_mul(1 << 20));
        let saved_counts = self.options.expert_profile_save.as_ref().and_then(|save| {
            let path = counts_path(save);
            match std::fs::read(&path) {
                Ok(bytes) => match strata_engine::expert_plan::counts_from_bytes(&bytes) {
                    Ok((l, e, counts)) => Some((l, e, counts)),
                    Err(e) => {
                        tracing::warn!(target: "strata::engine",
                            path = %path.display(), "learned route counts ignored: {e}");
                        None
                    }
                },
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => {
                    tracing::warn!(target: "strata::engine",
                        path = %path.display(), "learned route counts not read: {e}");
                    None
                }
            }
        });
        let profile = match &self.options.expert_profile {
            Some(p) => {
                let bytes = std::fs::read(p).map_err(|e| {
                    Refusal::Failed(format!("device.expert_profile {}: {e}", p.display()))
                })?;
                let base =
                    strata_engine::expert_plan::Profile::from_bytes(&bytes).map_err(|e| {
                        Refusal::Option(format!("device.expert_profile {}: {e}", p.display()))
                    })?;
                if let Some((l, e, counts)) = &saved_counts
                    && *l == base.n_layers
                    && *e == base.n_expert
                {
                    Some(Arc::new(base.blend(counts, 0.5)))
                } else {
                    Some(Arc::new(base))
                }
            }
            None => saved_counts.as_ref().map(|(l, e, counts)| {
                Arc::new(strata_engine::expert_plan::Profile::from_counts(
                    *l, *e, 0, counts,
                ))
            }),
        };
        *lock(&self.profile) = profile.clone();
        let kv = self.options.kv;
        // ADR 0056 (transposed from the HIP engine): a governed load sizes the expert cache from the card's
        // free memory before the load, subtracting the non-expert weights, the KV estimate and the allowance,
        // instead of opening with a fixed 4 GiB budget that could fail or underfill the profile preload.
        let budget = if self.options.vram_governor {
            let reserve = self.effective_reserve();
            match strata_vulkan::device_free_bytes() {
                Some(free) => {
                    let fixed = crate::vram_governor::device_non_expert_bytes(self.set)
                        .saturating_add(crate::vram_governor::GOVERNED_LOAD_ALLOWANCE)
                        .saturating_add(crate::vram_governor::governed_kv_estimate(
                            self.set,
                            self.context,
                            kv_format(kv),
                        ));
                    let (_, expert) = crate::vram_governor::expert_split_bytes(self.set);
                    let mut budget = crate::vram_governor::initial_expert_budget(
                        free,
                        reserve,
                        fixed,
                        ceiling_bytes,
                        expert,
                    );
                    if let Some(budget_mib) = self.options.vram_budget_mib {
                        budget = budget.min((budget_mib << 20).saturating_sub(fixed));
                    }
                    tracing::info!(
                        target: "strata::device",
                        free_mib = free >> 20,
                        reserve_mib = self.governor_reserve.load(Ordering::Relaxed) >> 20,
                        prefill_reserve_mib = self.prefill_headroom() >> 20,
                        fixed_mib = fixed >> 20,
                        experts_mib = expert >> 20,
                        budget_mib = budget >> 20,
                        "governed expert budget"
                    );
                    budget
                }
                None => ceiling_bytes.unwrap_or(4096 << 20),
            }
        } else {
            ceiling_bytes.unwrap_or(4096 << 20)
        };
        let segment_bytes = self.options.expert_segment_mib.map(|m| m << 20);
        let mut eng = Qwen4Vk::open_with_kv_segment(
            self.set,
            self.context,
            budget,
            profile.as_deref(),
            kv,
            segment_bytes,
        )
        .map_err(refusal)?;
        if self.options.vram_governor || self.options.vram_budget_mib.is_some() {
            let current = eng.expert_cache_capacity_bytes();
            let total = eng.expert_total_bytes();
            let ceiling = self.expert_ceiling(total, current);
            // A budget under one layer's selected experts would fail every request (S19-R053). Judged from the budget,
            // not the free memory, which the governor can recover later.
            if let Some(budget_mib) = self.options.vram_budget_mib {
                let needed = eng.expert_floor_bytes();
                if ceiling < needed {
                    return Err(Refusal::Unsupported(format!(
                        "device.vram_budget_mib = {budget_mib} caps all device bytes and leaves {ceiling} bytes for \
                         expert slots; one layer's selected experts need {needed}: raise it or remove it"
                    )));
                }
            }
            let reserve = self.effective_reserve();
            let target = if self.options.vram_governor {
                match eng.device_free_bytes() {
                    Some(free) => match crate::vram_governor::settle(
                        free,
                        reserve,
                        current,
                        Some(ceiling),
                        total,
                        0,
                    ) {
                        crate::vram_governor::Settle::Grow(grow) => current.saturating_add(grow),
                        crate::vram_governor::Settle::Shrink(short) => {
                            current.saturating_sub(short)
                        }
                        crate::vram_governor::Settle::Hold => current,
                    },
                    None => current,
                }
            } else {
                current.min(ceiling)
            };
            if target != current {
                match self.apply_resize(&mut eng, target, reserve, self.options.vram_governor) {
                    Ok((freed, added)) => tracing::info!(
                        target: "strata::device",
                        freed_mib = freed >> 20,
                        added_mib = added >> 20,
                        "expert cache settled"
                    ),
                    Err(err) => tracing::warn!(
                        target: "strata::device",
                        error = %err,
                        "expert cache settle skipped; serving the load's placement"
                    ),
                }
            }
        }
        if self.mtp.is_some() || strata_engine::mtp::draft_head_report(self.set, None).embedded {
            let model =
                Qwen4Exp::load(self.set).map_err(|e| Refusal::Unsupported(e.to_string()))?;
            let source = self.mtp.unwrap_or(self.set);
            strata_engine::mtp::MtpDrafter::load(source, &model)
                .map_err(|e| Refusal::Unsupported(e.to_string()))?;
        }
        eng.set_cpu_experts_auto(self.options.spec_draft > 0)
            .map_err(refusal)?;
        let n_layers = eng.n_layer();
        let n_expert = eng.n_expert();
        let slots = eng.expert_slots() as u64;
        {
            let mut r = lock(&self.routes);
            if r.n_layers == 0 {
                r.n_layers = n_layers;
                r.n_expert = n_expert;
                if let Some(save) = &self.options.expert_profile_save {
                    let path = counts_path(save);
                    match std::fs::read(&path) {
                        Ok(bytes) => match strata_engine::expert_plan::counts_from_bytes(&bytes) {
                            Ok((l, e, counts))
                                if l as usize == n_layers && e as usize == n_expert =>
                            {
                                tracing::info!(target: "strata::engine", path = %path.display(),
                                        routed = counts.iter().sum::<u64>(), "learned route counts loaded");
                                r.lifetime = counts;
                            }
                            Ok((l, e, _)) => tracing::warn!(target: "strata::engine",
                                    path = %path.display(), "learned route counts are for {l} x {e} experts, ignored"),
                            Err(e) => tracing::warn!(target: "strata::engine",
                                    path = %path.display(), "learned route counts ignored: {e}"),
                        },
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => tracing::warn!(target: "strata::engine",
                                path = %path.display(), "learned route counts not read: {e}"),
                    }
                }
            }
            r.slots = slots;
            let cells = n_layers.saturating_mul(n_expert);
            if r.counts.len() != cells {
                r.counts = vec![0; cells];
            }
            if r.lifetime.len() != cells {
                r.lifetime = vec![0; cells];
            }
        }
        if let Err(err) = self.preload_new_slots(&mut eng) {
            tracing::warn!(target: "strata::device", error = %err, "new expert slots not preloaded");
        }
        if eng.host_expert_cache_enabled() {
            let (_, _, resident, soft) = eng.host_expert_cache_stats();
            tracing::info!(
                target: "strata::device",
                "host expert cache on: soft {} MiB, {} MiB granted so far",
                soft >> 20,
                resident >> 20
            );
            if profile.is_some()
                && let Err(err) = preload_host_cache(&eng)
            {
                tracing::warn!(target: "strata::device", error = %err,
                    "host expert cache preload failed; serving without it");
            }
            let _ = eng.take_host_copy();
        }
        Ok(VulkanModel::Qwen4(Box::new(eng)))
    }

    #[inline(never)]
    fn build_qwen35(&self) -> Result<VulkanModel, Refusal> {
        let eng = Qwen35Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Qwen35(Box::new(eng)))
    }

    #[inline(never)]
    fn build_qwen3(&self) -> Result<VulkanModel, Refusal> {
        let eng = Qwen3Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Qwen3(Box::new(eng)))
    }

    #[inline(never)]
    fn build_qwen2(&self) -> Result<VulkanModel, Refusal> {
        let eng = Qwen2Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Qwen2(Box::new(eng)))
    }

    #[inline(never)]
    fn build_mixtral(&self) -> Result<VulkanModel, Refusal> {
        let eng = MixtralVk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Mixtral(Box::new(eng)))
    }

    #[inline(never)]
    fn build_gptoss(&self) -> Result<VulkanModel, Refusal> {
        let eng = GptOssVk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::GptOss(Box::new(eng)))
    }

    #[inline(never)]
    fn build_deepseek2(&self) -> Result<VulkanModel, Refusal> {
        let eng = Deepseek2Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Deepseek2(Box::new(eng)))
    }

    #[inline(never)]
    fn build_deepseek4(&self) -> Result<VulkanModel, Refusal> {
        let eng = Deepseek4Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Deepseek4(Box::new(eng)))
    }

    #[inline(never)]
    fn build_deepseek41(&self) -> Result<VulkanModel, Refusal> {
        let eng = Deepseek41Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Deepseek41(Box::new(eng)))
    }

    #[inline(never)]
    fn build_gemma4(&self) -> Result<VulkanModel, Refusal> {
        let eng = Gemma4Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Gemma4(Box::new(eng)))
    }

    #[inline(never)]
    fn build_nemotron(&self) -> Result<VulkanModel, Refusal> {
        let eng = NemotronVk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Nemotron(Box::new(eng)))
    }

    #[inline(never)]
    fn build_lfm2(&self) -> Result<VulkanModel, Refusal> {
        let eng = Lfm2Vk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Lfm2(Box::new(eng)))
    }

    #[inline(never)]
    fn build_granite(&self) -> Result<VulkanModel, Refusal> {
        let eng = GraniteVk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Granite(Box::new(eng)))
    }

    #[inline(never)]
    fn build_bailing(&self) -> Result<VulkanModel, Refusal> {
        let eng = BailingVk::open(self.set, self.context).map_err(refusal)?;
        Ok(VulkanModel::Bailing(Box::new(eng)))
    }

    #[inline(never)]
    fn build_bonsai(&self) -> Result<VulkanModel, Refusal> {
        let mut eng =
            VkBonsai::load_kv(self.set, self.context, self.options.kv).map_err(refusal)?;
        // the MTP draft head of a file that carries one: drafts of up to `STRATA_QWEN35_MTP` tokens (default 3, 0 = off), as the HIP engine.
        // Unset it is best effort (no head in the file: the model decodes plainly); set explicitly it must load.
        let explicit = strata_gguf::switch::number::<usize>("STRATA_QWEN35_MTP");
        let k = crate::spec_support::mtp_depth(explicit, true);
        if k > 0 {
            match eng.arm_mtp(self.set, k) {
                Ok(()) => {}
                Err(e) if explicit.is_none() => {
                    tracing::info!(target: "strata::load", "the MTP draft head is off: {e}");
                }
                Err(e) => return Err(refusal(e)),
            }
        }
        Ok(VulkanModel::Bonsai(Box::new(eng)))
    }

    fn record_load(&self, seconds: f64) {
        *lock(&self.load_info) = Some(LoadInfo {
            arch: self.arch.name().to_owned(),
            device: "vulkan",
            seconds,
            quant: crate::engine::dominant_quant(self.set),
            oom_retries: None,
        });
    }
}

impl VulkanBackedEngine {
    fn tier_counts(&self) -> bool {
        self.arch == Arch::Qwen4Exp
            && (self.options.expert_adapt_every.is_some()
                || self.options.expert_profile_save.is_some())
    }

    fn fold_counts(&self, counts: &[u64], slots: u64) {
        let mut r = lock(&self.routes);
        if r.n_layers == 0 || r.counts.len() != counts.len() {
            return;
        }
        for (total, add) in r.counts.iter_mut().zip(counts) {
            *total = total.saturating_add(*add);
        }
        for (total, add) in r.lifetime.iter_mut().zip(counts) {
            *total = total.saturating_add(*add);
        }
        r.slots = slots;
    }

    fn fold_routes(&self, model: &VulkanModel) {
        if let Some(counts) = model.take_route_counts() {
            self.fold_counts(&counts, model.expert_slots() as u64);
        }
    }

    fn save_profile(&self, why: &str) {
        let Some(path) = &self.options.expert_profile_save else {
            return;
        };
        let r = lock(&self.routes);
        if r.n_layers == 0 || r.counts.is_empty() || r.counts.iter().all(|&c| c == 0) {
            return;
        }
        let profile = strata_engine::expert_plan::Profile::from_counts(
            r.n_layers as u32,
            r.n_expert as u32,
            r.slots as u32,
            &r.counts,
        );
        let counts = strata_engine::expert_plan::counts_to_bytes(
            r.n_layers as u32,
            r.n_expert as u32,
            &r.lifetime,
        );
        drop(r);
        if let Err(e) = strata_engine::expert_plan::write_atomic(&counts_path(path), &counts) {
            tracing::warn!(target: "strata::engine", path = %path.display(), why,
                "expert route counts not saved: {e}");
        }
        match strata_engine::expert_plan::write_atomic(path, &profile.to_bytes()) {
            Ok(()) => tracing::info!(target: "strata::engine", path = %path.display(), why,
                "expert profile saved"),
            Err(e) => tracing::warn!(target: "strata::engine", path = %path.display(), why,
                "expert profile not saved: {e}"),
        }
    }

    fn save_profile_if_due(&self) {
        let Some(every) = self
            .options
            .expert_profile_save_every
            .filter(|d| !d.is_zero())
        else {
            return;
        };
        if self.options.expert_profile_save.is_none() {
            return;
        }
        let mut last = lock(&self.last_profile_save);
        if last.elapsed() < every {
            return;
        }
        *last = Instant::now();
        drop(last);
        self.save_profile("periodic");
    }

    fn adapt_expert_tier_if_due(&self, live: &mut Live) {
        let Some(every) = self.options.expert_adapt_every else {
            return;
        };
        if self.adapt_tokens.load(Ordering::Relaxed) < every {
            return;
        }
        self.adapt_tokens.store(0, Ordering::Relaxed);
        let counts = {
            let mut r = lock(&self.routes);
            for c in &mut r.counts {
                *c = decayed(*c);
            }
            r.counts.clone()
        };
        if counts.is_empty() {
            return;
        }
        let max = if self.options.expert_adapt_max_swaps == 0 {
            DEFAULT_ADAPT_SWAPS
        } else {
            self.options.expert_adapt_max_swaps
        };
        match live.eng.adapt_from_counts(&counts, max) {
            Ok(swaps) => {
                if swaps > 0 {
                    self.expert_swaps.fetch_add(swaps as u64, Ordering::Relaxed);
                    tracing::info!(target: "strata::engine", swaps, "expert tier adapted");
                }
            }
            Err(e) => {
                tracing::warn!(target: "strata::engine", error = %e, "expert tier pass failed");
            }
        }
    }

    fn end_request(&self, live: &mut Live, device_steps: u64) {
        if let Some(counts) = live.eng.take_route_counts() {
            let slots = live.eng.expert_slots() as u64;
            let n_layers = live.eng.layer_count();
            let n_expert = live.eng.n_expert();
            let mut r = lock(&self.routes);
            if r.n_layers == 0 {
                r.n_layers = n_layers;
                r.n_expert = n_expert;
                r.counts = vec![0; n_layers.saturating_mul(n_expert)];
                r.lifetime = vec![0; n_layers.saturating_mul(n_expert)];
            }
            r.slots = slots;
            drop(r);
            self.fold_counts(&counts, slots);
        }
        if self.options.expert_adapt_every.is_some() {
            self.adapt_tokens.fetch_add(device_steps, Ordering::Relaxed);
        }
        let c = live.eng.cpu_pool_counts();
        if c.layers > 0 {
            tracing::debug!(target: "strata::engine", layers = c.layers, routed = c.routed,
                taken = c.taken, left = c.left_to_device(), job_ms = c.job_ns / 1_000_000,
                "CPU expert pool counters");
        }
        self.save_profile_if_due();
    }

    /// Switches device top-K for the following requests (S05-R014).
    pub fn set_device_top_k(&self, on: bool) {
        self.device_top_k.store(on, Ordering::Relaxed);
    }

    /// Decode steps that read back candidates instead of the row.
    #[must_use]
    pub fn device_top_steps(&self) -> u64 {
        self.device_top_steps.load(Ordering::Relaxed)
    }

    /// Learned cumulative routed-expert counts per layer (`n_layers` rows of `n_expert`), empty when none folded.
    #[must_use]
    pub fn expert_counts(&self) -> Vec<Vec<u64>> {
        let r = lock(&self.routes);
        if r.n_expert == 0 {
            return Vec::new();
        }
        r.counts.chunks(r.n_expert).map(<[u64]>::to_vec).collect()
    }

    /// Adaptive expert swaps performed since the engine opened.
    #[must_use]
    pub fn expert_swaps_total(&self) -> u64 {
        self.expert_swaps.load(Ordering::Relaxed)
    }

    /// The CPU expert pool's counters of the loaded model (zero when nothing is loaded or the pool is off).
    #[must_use]
    pub fn cpu_pool_counts(&self) -> strata_vulkan::CpuPoolCounts {
        lock(&self.live)
            .as_ref()
            .map(|l| l.eng.cpu_pool_counts())
            .unwrap_or_default()
    }

    /// Sets the CPU expert pool count of the loaded `qwen4exp` model (0 turns it off; `STRATA_CPU_EXPERTS` sets it at
    /// load; the server's automatic default is off on Vulkan because the synchronous host matvecs are slower than the
    /// device engine at its decode speed).
    ///
    /// # Errors
    /// [`VkError`] when the host views cannot be loaded.
    pub fn set_cpu_experts(&self, k: usize) -> Result<(), VkError> {
        if let Some(live) = lock(&self.live).as_mut() {
            live.eng.set_cpu_experts(k)?;
        }
        Ok(())
    }

    fn qwen4_model(&self) -> Result<Arc<Qwen4Exp<'static>>, VkError> {
        let mut g = lock(&self.mtp_model);
        if let Some(m) = g.as_ref() {
            return Ok(Arc::clone(m));
        }
        let m = Arc::new(Qwen4Exp::load(self.set).map_err(|e| VkError::new(e.to_string()))?);
        *g = Some(Arc::clone(&m));
        Ok(m)
    }
}

fn refusal(e: VkError) -> Refusal {
    if e.what.contains("no Vulkan") || e.what.contains("no device") {
        return Refusal::NoAdapter;
    }
    Refusal::Failed(e.to_string())
}

impl Engine for VulkanBackedEngine {
    fn model_name(&self) -> &str {
        &self.name
    }
    fn max_context(&self) -> usize {
        self.context
    }
    fn model_path(&self) -> Option<String> {
        Some(self.path.clone())
    }
    fn is_loaded(&self) -> bool {
        lock(&self.live).is_some()
    }
    fn load_info(&self) -> Option<LoadInfo> {
        lock(&self.load_info).clone()
    }
    fn governs_vram(&self) -> bool {
        self.arch == Arch::Qwen4Exp && self.options.vram_governor
    }
    fn governor_tick(&self) {
        if !self.governs_vram() {
            return;
        }
        let Ok(mut guard) = self.live.try_lock() else {
            return;
        };
        let Some(l) = guard.as_mut() else {
            return;
        };
        let VulkanModel::Qwen4(e) = &mut l.eng else {
            return;
        };
        let Some((free, card_total)) = e.device_memory_bytes() else {
            return;
        };
        let ours = strata_vulkan::device_bytes().0;
        let others = crate::vram_governor::held_by_others(card_total, free, ours);
        let current = e.expert_cache_capacity_bytes();
        let total = e.expert_total_bytes();
        let ceiling = self.expert_ceiling(total, current);
        let room_to_ceiling = ceiling.min(total).saturating_sub(current);
        let reserve = self.effective_reserve();
        let now = self.governor_clock.elapsed().as_secs_f64();
        let action = self
            .governor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .observe(now, free, others, reserve, room_to_ceiling);
        let target = match action {
            crate::vram_governor::Action::Hold => return,
            crate::vram_governor::Action::Shrink(short) => current.saturating_sub(short),
            crate::vram_governor::Action::Grow(bytes) => {
                match crate::vram_governor::grow_above_reserve(bytes, free, reserve) {
                    crate::vram_governor::Settle::Grow(grow) => current.saturating_add(grow),
                    _ => return,
                }
            }
        };
        let target = target.min(ceiling).min(total);
        let mut applied = (0u64, 0u64);
        if target != current {
            match self.apply_resize(e, target, reserve, true) {
                Ok((freed, added)) => {
                    applied = (freed, added);
                    if freed > 0 || added > 0 {
                        tracing::info!(
                            target: "strata::device",
                            ?action,
                            others_mib = others >> 20,
                            freed_mib = freed >> 20,
                            added_mib = added >> 20,
                            "governor resize"
                        );
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        target: "strata::device",
                        ?action,
                        others_mib = others >> 20,
                        error = %err,
                        "governor resize failed"
                    );
                }
            }
        }
        self.governor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .resized(self.governor_clock.elapsed().as_secs_f64());
        if applied.0 > 0 || applied.1 > 0 {
            self.governor_resizes.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn resize_expert_cache(&self, reserve_mib: u64) -> Result<serde_json::Value, String> {
        if self.arch != Arch::Qwen4Exp {
            return Err(
                "VRAM needs a qwen4exp engine on Vulkan (it resizes the expert slot pool); this engine has no \
                 expert cache"
                    .to_owned(),
            );
        }
        let reserve = reserve_mib.saturating_mul(1 << 20);
        self.governor_reserve.store(reserve, Ordering::Relaxed);
        let effective_reserve = self.effective_reserve();
        let mut guard = lock(&self.live);
        let Some(l) = guard.as_mut() else {
            return Ok(serde_json::json!({
                "status": "not loaded",
                "reserve_mib": reserve_mib,
                "governor": self.governs_vram(),
                "note": "the next load sizes the expert cache to this reserve"
            }));
        };
        let VulkanModel::Qwen4(e) = &mut l.eng else {
            return Err("VRAM needs a qwen4exp engine on Vulkan".to_owned());
        };
        let free = e
            .device_free_bytes()
            .ok_or_else(|| "VRAM: the Vulkan driver does not report a memory budget".to_owned())?;
        let current = e.expert_cache_capacity_bytes();
        let total = e.expert_total_bytes();
        let ceiling = self.expert_ceiling(total, current);
        let target = if self.governs_vram() {
            match crate::vram_governor::settle(
                free,
                effective_reserve,
                current,
                Some(ceiling),
                total,
                0,
            ) {
                crate::vram_governor::Settle::Grow(room) => current.saturating_add(room),
                crate::vram_governor::Settle::Shrink(short) => current.saturating_sub(short),
                crate::vram_governor::Settle::Hold => current,
            }
        } else {
            match crate::vram_governor::to_reserve(free, effective_reserve) {
                crate::vram_governor::Settle::Grow(room) => current.saturating_add(room),
                crate::vram_governor::Settle::Shrink(short) => current.saturating_sub(short),
                crate::vram_governor::Settle::Hold => current,
            }
        };
        let target = target.min(ceiling).min(total);
        let (freed, added) =
            self.apply_resize(e, target, effective_reserve, self.governs_vram())?;
        let after = e.device_free_bytes().unwrap_or(0);
        Ok(serde_json::json!({
            "status": if freed == 0 && added == 0 { "held" } else { "ok" },
            "in_place": true,
            "reserve_mib": reserve_mib,
            "prefill_reserve_mib": self.prefill_headroom() >> 20,
            "freed_mib": freed >> 20,
            "added_mib": added >> 20,
            "expert_cache_mib": e.expert_cache_capacity_bytes() >> 20,
            "vram_free_mib": after >> 20,
            "governor": self.governs_vram(),
        }))
    }
    fn load(&self) -> Result<(), EngineError> {
        let mut g = lock(&self.live);
        if g.is_none() {
            crate::hook::before_load(&self.before_load).map_err(EngineError::Failed)?;
            let began = std::time::Instant::now();
            let live = self
                .build()
                .map_err(|r| EngineError::Failed(r.to_string()))?;
            self.record_load(began.elapsed().as_secs_f64());
            *g = Some(live);
            tracing::info!(target: "strata::load", model = %self.name, device = "vulkan",
                seconds = (began.elapsed().as_secs_f64() * 1e3).round() / 1e3, "model loaded");
            *lock(&self.session) = None;
        }
        Ok(())
    }
    fn unload(&self) -> bool {
        let taken = lock(&self.live).take();
        let freed = taken.is_some();
        if let Some(live) = &taken
            && self.tier_counts()
        {
            self.fold_routes(&live.eng);
            self.save_profile("unload");
        }
        drop(taken);
        if freed {
            *lock(&self.session) = None;
            lock(&self.snapshots).clear();
        }
        *lock(&self.load_info) = None;
        freed
    }
    fn slot_save(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let guard = lock(&self.live);
        let Some(l) = guard.as_ref() else {
            return Err(SlotFail::Refused(
                "there is no session to save: the model is not loaded".into(),
            ));
        };
        let logits = lock(&self.session).clone().unwrap_or_default();
        let vocab = vocab_rows(self.set, self.tok.vocab_size());
        crate::slots::check_save(l.history.len(), l.failed, logits.len(), vocab)?;
        let bytes = l
            .eng
            .slot_bytes(&l.history, &logits)
            .map_err(|e| SlotFail::Failed(e.to_string()))?;
        crate::slots::write_atomic(path, &bytes)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        Ok(SlotInfo {
            tokens: l.history.len(),
            bytes: bytes.len() as u64,
        })
    }
    fn slot_restore(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let mut guard = lock(&self.live);
        let Some(l) = guard.as_mut() else {
            return Err(SlotFail::Refused(
                "there is no session to restore into: the model is not loaded".into(),
            ));
        };
        let bytes = std::fs::read(path)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        let (ids, logits) = l
            .eng
            .load_slot(&bytes)
            .map_err(|e| SlotFail::Refused(e.to_string()))?;
        let vocab = vocab_rows(self.set, self.tok.vocab_size());
        if let Err(e) = crate::slots::check_restored(logits.len(), vocab) {
            // the file's state is in already: the next request starts over
            l.failed = true;
            return Err(e);
        }
        l.history.clone_from(&ids);
        l.failed = false;
        l.mark_len.set(0);
        *lock(&self.session) = Some(logits);
        lock(&self.snapshots).push(ids.clone(), bytes.clone(), false);
        Ok(SlotInfo {
            tokens: ids.len(),
            bytes: bytes.len() as u64,
        })
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }
    fn chat_template(&self) -> &ChatTemplate {
        &self.template
    }
    fn teacher_logits(
        &self,
        tokens: &[u32],
        sink: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        if tokens.len() > self.context {
            return Err(EngineError::ContextFull {
                pos: tokens.len(),
                max: self.context,
            });
        }
        self.load()?;
        let mut guard = lock(&self.live);
        let live = guard
            .as_mut()
            .ok_or_else(|| EngineError::Failed("the Vulkan engine is not loaded".into()))?;
        let mut seq = VkSeq {
            live,
            last: Vec::new(),
            context: self.context,
            model: None,
            one_shot_adapt: None,
            decoded: 0,
            pending_top: false,
            device_top_k: self.device_top_k.load(Ordering::Relaxed),
            top_steps: 0,
        };
        seq.reset();
        let mut at = 0;
        for chunk in tokens.chunks(8) {
            let rows = seq.window(chunk).map_err(|e| seq.engine_error(e))?;
            let width = rows.len() / chunk.len();
            if width == 0 || rows.len() % chunk.len() != 0 {
                return Err(EngineError::Failed(
                    "the window returned a ragged logit block".into(),
                ));
            }
            for (i, row) in rows.chunks(width).enumerate() {
                sink(at + i, row);
            }
            at += chunk.len();
        }
        *lock(&self.session) = Some(seq.last().to_vec());
        Ok(())
    }
    fn generate(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        self.load()?;
        check_request(req, self.context)?;
        let mut guard = lock(&self.live);
        let live = guard
            .as_mut()
            .ok_or_else(|| EngineError::Failed("the Vulkan engine is not loaded".into()))?;
        // Counters left by a preload or a failed request must not leak into this one.
        let _ = live.eng.take_expert_stats();
        let mtp = if self.arch == Arch::Qwen4Exp && self.options.spec_draft > 0 {
            self.mtp
                .or_else(|| {
                    strata_engine::mtp::draft_head_report(self.set, None)
                        .embedded
                        .then_some(self.set)
                })
                .map(|set| MtpSource {
                    set,
                    draft_ids: self.mtp_draft_ids.clone(),
                })
        } else {
            None
        };
        let model = if mtp.is_some() {
            Some(
                self.qwen4_model()
                    .map_err(|e| EngineError::Failed(e.to_string()))?,
            )
        } else {
            None
        };
        let adapt_at_start = self.tier_counts()
            && self
                .options
                .expert_adapt_every
                .is_some_and(|every| self.adapt_tokens.load(Ordering::Relaxed) >= every);
        self.adapt_expert_tier_if_due(live);
        let one_shot_adapt = if self.tier_counts()
            && !adapt_at_start
            && let Some(every) = self.options.expert_adapt_every
        {
            Some((
                every.max(1),
                if self.options.expert_adapt_max_swaps == 0 {
                    DEFAULT_ADAPT_SWAPS
                } else {
                    self.options.expert_adapt_max_swaps
                },
            ))
        } else {
            None
        };
        self.save_profile_if_due();
        let ctx = RequestCtx {
            stop: &self.stop,
            gumbel: self.options.gumbel,
            spec_draft: self.options.spec_draft,
            spec_adaptive: self.options.spec_adaptive,
            mtp_tuning: self.options.mtp_tuning,
            mtp,
            mtp_subset: &self.mtp_subset,
            snapshots: &self.snapshots,
            turn: self.turn,
        };
        let mut seq = VkSeq {
            live,
            last: lock(&self.session).clone().unwrap_or_default(),
            context: self.context,
            model,
            one_shot_adapt,
            decoded: 0,
            pending_top: false,
            device_top_k: self.device_top_k.load(Ordering::Relaxed),
            top_steps: 0,
        };
        let mut device_steps = 0;
        let out = run_request(&ctx, &mut seq, req, cancel, on_token, &mut device_steps);
        self.device_top_steps
            .fetch_add(seq.top_steps, Ordering::Relaxed);
        let VkSeq { last, .. } = seq;
        *lock(&self.session) = Some(last);
        if self.tier_counts() {
            self.end_request(live, device_steps);
        } else {
            let _ = live.eng.take_route_counts();
        }
        if let Err(EngineError::Failed(msg)) = &out
            && is_device_lost(msg)
        {
            // A lost device (a GPU reset, a driver crash) leaves every buffer and the saved sessions unusable: unload, so the next
            // request builds a fresh device instead of failing on a dead one. The CPU engine's Bonsai speed (0.9-3 tok/s) makes a
            // replay there pointless, so unlike the wgpu engine this does not fall back to it.
            tracing::error!(target: "strata::engine", device = "vulkan",
                "the Vulkan device was lost; the engine is unloaded and reloads on the next request");
            *guard = None;
            *lock(&self.session) = None;
            lock(&self.snapshots).clear();
            *lock(&self.load_info) = None;
            *lock(&self.mtp_subset) = None;
        }
        out
    }
}

/// Whether an error text names a lost device (`VK_ERROR_DEVICE_LOST`, which the runtime formats from the `ash` result code).
fn is_device_lost(msg: &str) -> bool {
    msg.contains("ERROR_DEVICE_LOST")
}

/// Whether an error text reports the context (the KV/recurrent cell cache) full.
fn is_context_full(msg: &str) -> bool {
    msg.contains("leave the cache of")
        || msg.contains("leaves the cache")
        || msg.contains("leave the context of")
        || msg.contains("exceeds the context")
        || (msg.contains("context") && msg.contains("exceeded"))
}

/// Returns the swaps for a one-shot mid-request adaptive pass when `decoded` reaches its scheduled token, clearing
/// the schedule so it runs once per request.
fn take_due_one_shot(one_shot: &mut Option<(u64, usize)>, decoded: u64) -> Option<usize> {
    if one_shot.is_some_and(|(at, _)| at == decoded) {
        one_shot.take().map(|(_, max_swaps)| max_swaps)
    } else {
        None
    }
}

/// One live Vulkan sequence for the shared request path.
struct VkSeq<'a> {
    live: &'a mut Live,
    last: Vec<f32>,
    context: usize,
    model: Option<Arc<Qwen4Exp<'static>>>,
    /// One-shot mid-request adaptive pass for a request whose tier was not adapted at its start: `(token count,
    /// max swaps)`. Later requests adapt at their start and skip this.
    one_shot_adapt: Option<(u64, usize)>,
    decoded: u64,
    /// The last step returned candidates only (S05-R014): `last` is empty and the row is still on the device.
    pending_top: bool,
    /// `STRATA_DEVICE_TOPK` (on unless 0).
    device_top_k: bool,
    /// Steps that returned candidates.
    top_steps: u64,
}

impl VkSeq<'_> {
    /// The bookkeeping of one decoded token, and the one-shot adaptive pass when it falls due.
    fn after_token(&mut self, token: u32) {
        self.live.history.push(token);
        self.decoded = self.decoded.saturating_add(1);
        if let Some(max_swaps) = take_due_one_shot(&mut self.one_shot_adapt, self.decoded)
            && let Some(counts) = self.live.eng.route_counts_snapshot()
            && counts.iter().any(|&c| c > 0)
        {
            match self.live.eng.adapt_from_counts(&counts, max_swaps) {
                Ok(swaps) if swaps > 0 => tracing::info!(
                    target: "strata::engine",
                    swaps,
                    tokens = self.live.history.len(),
                    "expert tier adapted during decode"
                ),
                Ok(_) => {}
                Err(e) => tracing::warn!(target: "strata::engine", error = %e,
                    "mid-request expert tier pass failed"),
            }
        }
    }
}

impl DeviceSeq for VkSeq<'_> {
    type Error = VkError;

    fn engine_error(&self, e: VkError) -> EngineError {
        if is_context_full(&e.what) {
            return EngineError::ContextFull {
                pos: self.live.history.len(),
                max: self.context,
            };
        }
        EngineError::Failed(e.to_string())
    }

    fn has_residual(&self) -> bool {
        matches!(self.live.eng, VulkanModel::Qwen4(_))
    }

    fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), VkError> {
        if self.live.failed {
            return Err(VkError::new(
                "an earlier step failed; reset the sequence".into(),
            ));
        }
        match self.live.eng.step_residual(token) {
            Ok(r) => {
                self.live.history.push(token);
                Ok(r)
            }
            Err(e) => {
                self.live.failed = true;
                Err(e)
            }
        }
    }

    fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        if self.live.failed {
            return Err(VkError::new(
                "an earlier step failed; reset the sequence".into(),
            ));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        match self.live.eng.prefill_residual(tokens) {
            Ok(r) => {
                self.live.history.extend_from_slice(tokens);
                Ok(r)
            }
            Err(e) => {
                self.live.failed = true;
                Err(e)
            }
        }
    }

    fn mtp_model(&self) -> Result<Option<Arc<Qwen4Exp<'static>>>, EngineError> {
        Ok(self.model.clone())
    }

    fn unsupported(msg: &str) -> VkError {
        VkError::new(msg.to_owned())
    }

    fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        if self.live.failed {
            return Err(VkError::new(
                "an earlier step failed; reset the sequence".into(),
            ));
        }
        match self.live.eng.step(token) {
            Ok(l) => {
                self.after_token(token);
                Ok(l)
            }
            Err(e) => {
                self.live.failed = true;
                Err(e)
            }
        }
    }

    /// Chunks of up to `CHUNK` tokens go through the matrix-core GEMM path.
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError> {
        if self.live.failed {
            return Err(VkError::new(
                "an earlier step failed; reset the sequence".into(),
            ));
        }
        if tokens.is_empty() {
            return Ok(());
        }
        match self.live.eng.prefill(tokens) {
            Ok(()) => {
                self.live.history.extend_from_slice(tokens);
                Ok(())
            }
            Err(e) => {
                self.live.failed = true;
                Err(e)
            }
        }
    }

    fn prefill_piece(&self) -> usize {
        self.live.eng.prefill_piece()
    }

    fn finish_prefill(&mut self) -> Result<(), VkError> {
        if self.live.failed {
            return Err(VkError::new(
                "an earlier step failed; reset the sequence".into(),
            ));
        }
        let began = std::time::Instant::now();
        match self.live.eng.finish_prefill() {
            Ok(experts) => {
                if experts > 0 {
                    tracing::debug!(
                        target: "strata::device",
                        experts,
                        ms = (began.elapsed().as_secs_f64() * 1e4).round() / 10.0,
                        "expert placement restored after prefill"
                    );
                }
                Ok(())
            }
            Err(e) => {
                self.live.failed = true;
                Err(e)
            }
        }
    }

    /// A verify window: the weights are read once for the whole window (`VkBonsai::window`), in pieces of at most
    /// `WINDOW_MAX` tokens.
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        if self.live.failed {
            return Err(VkError::new(
                "an earlier step failed; reset the sequence".into(),
            ));
        }
        let mut rows = Vec::with_capacity(tokens.len() * self.live.eng.vocab());
        for piece in tokens.chunks(self.live.eng.window_piece()) {
            match self.live.eng.window(piece) {
                Ok(r) => {
                    self.live.history.extend_from_slice(piece);
                    rows.extend(r);
                }
                Err(e) => {
                    self.live.failed = true;
                    return Err(e);
                }
            }
        }
        Ok(rows)
    }

    /// A device-side rollback point: the recurrent state copied device to device (no host transfer).
    fn device_mark(&self) -> bool {
        if self.live.eng.mark() {
            self.live.mark_len.set(self.live.history.len());
            true
        } else {
            false
        }
    }

    /// After a verify window with rejected rows: back to the rollback point, then the kept rows in one chunk (the weights are read once for
    /// them, so a partly accepted window costs about a plain step more instead of one step per kept row).
    fn rewind_window(&mut self, rows_kept: usize) -> Result<bool, VkError> {
        let mark = self.live.mark_len.get();
        if self.live.history.len() < mark + rows_kept {
            return Ok(false);
        }
        // the window saved a rewind point after each of its first rows: no row runs again
        if rows_kept > 0 && self.live.eng.rewind_rows(rows_kept)? {
            self.live.history.truncate(mark + rows_kept);
            return Ok(true);
        }
        let kept: Vec<u32> = self.live.history[mark..mark + rows_kept].to_vec();
        self.live.eng.rollback()?;
        self.live.history.truncate(mark);
        if !kept.is_empty() {
            self.prefill(&kept)?;
        }
        Ok(true)
    }

    fn device_rollback(&mut self) -> Result<(), VkError> {
        self.live.eng.rollback()?;
        self.live.history.truncate(self.live.mark_len.get());
        Ok(())
    }

    fn self_draft_len(&self) -> usize {
        self.live.eng.mtp_len()
    }

    fn self_draft(&mut self, next: u32, max_draft: usize) -> Option<Vec<u32>> {
        if !self.live.eng.mtp_ready() || self.live.failed {
            return None;
        }
        match self.live.eng.mtp_propose(next, max_draft) {
            Ok(d) => Some(d),
            Err(e) => {
                tracing::warn!(target: "strata::request", "the MTP draft head failed: {e}");
                Some(Vec::new())
            }
        }
    }

    fn reset(&mut self) {
        self.live.failed = self.live.eng.reset().is_err();
        self.live.history.clear();
        self.live.mark_len.set(0);
        self.last.clear();
        self.pending_top = false;
    }

    fn history(&self) -> &[u32] {
        &self.live.history
    }

    fn is_failed(&self) -> bool {
        self.live.failed
    }

    fn mark_failed(&mut self) {
        self.live.failed = true;
    }

    fn is_recurrent(&self) -> bool {
        true
    }

    fn truncate_to(&mut self, _n: usize) -> Result<(), VkError> {
        Err(Self::unsupported(
            "this architecture has recurrent state that cannot be rolled back",
        ))
    }

    fn slot_bytes(&self, logits: &[f32]) -> Result<Vec<u8>, VkError> {
        self.live.eng.slot_bytes(&self.live.history, logits)
    }

    fn slot_encoder(&self, logits: &[f32]) -> Result<crate::device_seq::SlotEncoder, VkError> {
        self.live.eng.slot_encoder(&self.live.history, logits)
    }

    fn slot_bytes_estimate(&self) -> usize {
        self.live
            .eng
            .slot_bytes_estimate()
            .saturating_add(self.live.history.len() * 4)
            .saturating_add(self.last.len() * 4)
    }

    fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let (ids, logits) = self.live.eng.load_slot(bytes)?;
        self.live.history.clone_from(&ids);
        self.live.failed = false;
        self.pending_top = false;
        self.live.mark_len.set(0);
        Ok((ids, logits))
    }

    fn last(&self) -> &[f32] {
        &self.last
    }

    fn set_last(&mut self, logits: Vec<f32>) {
        self.last = logits;
        self.pending_top = false;
    }

    /// Only `qwen4exp` selects on the device; `STRATA_DEVICE_TOPK=0` keeps the full row.
    fn step_top(&mut self, token: u32, k: usize) -> Option<Result<TopStep, VkError>> {
        if !self.device_top_k || self.live.failed || k > TopK::MAX_K {
            return None;
        }
        let VulkanModel::Qwen4(e) = &mut self.live.eng else {
            return None;
        };
        let n_vocab = e.vocab();
        match e.step_top(token, k) {
            Ok(top) => {
                self.after_token(token);
                self.last.clear();
                self.pending_top = true;
                self.top_steps += 1;
                Some(Ok(TopStep {
                    n_vocab,
                    candidates: top.candidates,
                    first_bad: top.first_bad,
                }))
            }
            Err(e) => {
                self.live.failed = true;
                Some(Err(e))
            }
        }
    }

    fn sync_last(&mut self) -> Result<(), VkError> {
        if self.pending_top
            && let VulkanModel::Qwen4(e) = &self.live.eng
        {
            self.last = e.last_row()?;
            self.pending_top = false;
        }
        Ok(())
    }

    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        None
    }

    fn take_expert_stats(&mut self) -> Option<strata_engine::expert_plan::ExpertStats> {
        self.live.eng.log_host_cache_stats();
        self.live.eng.take_expert_stats()
    }

    fn layers_on_device(&self) -> usize {
        self.live.eng.layer_count()
    }

    fn kv_usage(&self) -> KvUsage {
        self.live.eng.kv_usage()
    }
}

impl Drop for VulkanBackedEngine {
    fn drop(&mut self) {
        let _ = self.unload();
    }
}

#[cfg(test)]
mod adapt_tests {
    use super::take_due_one_shot;

    #[test]
    fn the_one_shot_adapt_runs_once_at_its_scheduled_token() {
        let mut one = Some((3, 64));
        assert_eq!(take_due_one_shot(&mut one, 2), None);
        assert_eq!(take_due_one_shot(&mut one, 3), Some(64));
        assert_eq!(take_due_one_shot(&mut one, 4), None, "cleared after firing");
        assert_eq!(take_due_one_shot(&mut None, 3), None);
    }
}

#[cfg(test)]
mod loss_tests {
    use super::{is_context_full, is_device_lost};

    #[test]
    fn a_lost_device_is_recognised_in_the_runtime_error_text() {
        assert!(is_device_lost("queue submit: ERROR_DEVICE_LOST"));
        assert!(!is_device_lost("queue submit: ERROR_OUT_OF_DEVICE_MEMORY"));
    }

    #[test]
    fn a_full_context_is_recognised_in_the_vulkan_error_text() {
        assert!(is_context_full("context 64 exceeded"));
        assert!(is_context_full("4 + 2 tokens leave the cache of 64 cells"));
        assert!(is_context_full("the window leaves the cache"));
        assert!(is_context_full("the query exceeds the context"));
        assert!(!is_context_full("token 300 out of vocabulary"));
        assert!(!is_context_full("queue submit: ERROR_DEVICE_LOST"));
    }
}
