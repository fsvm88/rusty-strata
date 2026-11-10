//! The HIP (ROCm) engine: `qwen3moe`, `qwen2moe` or `mixtral` on the AMD device behind the `hip` feature (spec S11-R013,
//! ADR 0019).
//!
//! Scope of the first slice: one of those files whose tensor kinds the HIP kernels cover (F32/F16/BF16/Q8_0 exactly,
//! the vendored native quantised matvecs for Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/Q2_0), a f32 KV cache, greedy or sampled
//! decoding. This first-slice note predates the later additions (ADR 0019 addendum). The expert offload
//! (`Hip::set_expert_vram_budget`) reads its pinned experts over the bus; its hit and miss counts are per routed use of
//! a device layer's expert, derived from the placement at load and the top-k count (S23-R018, no readback). Requests
//! are serialized by a mutex (one sequence state).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use strata_engine::arch::Arch;
use strata_engine::attention::KvFormat;
use strata_engine::model::ModelError;
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::{MtpDrafter, MtpOptions, MtpSubsetHead, MtpTuning};
use strata_engine::sampler::SamplerParams;
use strata_engine::slotfile::Slot;
use strata_engine::speculate::{
    DecodeError, DecodeParams, Decoder, DraftAccept, Drafter, Ending, decode,
};
use strata_gguf::GgufSet;
use strata_hip::deepseek2::HipDeepseek2;
use strata_hip::gptoss::HipGptOss;
use strata_hip::model4::HipQwen4;
use strata_hip::model35::HipQwen35;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::offload::HipDeepseek4x;
use strata_hip::qwen3moe::HipQwen3Moe;
use strata_hip::{ExpertStats, Hip};
use strata_template::ChatTemplate;
use strata_tok::{SpecialTokens, Tokenizer};

use crate::engine::{
    Engine, EngineError, Finish, GenRequest, GenStats, LoadInfo, SlotFail, SlotInfo, StepStats,
    Timed,
};
use crate::spec_support::{CountedDrafter, SnapshotCache};

/// Errors opening the HIP engine.
#[derive(Debug, thiserror::Error)]
pub enum HipLoadError {
    /// This build has no HIP backend.
    #[error("this build has no HIP support (rebuild strata-cli with --features hip)")]
    NotBuilt,
    /// No AMD GPU is visible to the ROCm runtime.
    #[error("no AMD GPU visible to the ROCm runtime")]
    NoDevice,
    /// The file is not one of the HIP architectures.
    #[error("{0}")]
    Architecture(String),
    /// A tensor kind or feature the HIP slice does not run.
    #[error("{0}")]
    Unsupported(String),
    /// GGUF, tokenizer, template or device failure.
    #[error("{0}")]
    Failed(String),
}

/// A loaded model: one of the HIP architecture modules, its sequence state, and the mapping it borrows.
#[allow(clippy::large_enum_variant)]
enum LoadedModel {
    /// `qwen3moe`.
    Qwen3(HipQwen3Moe<'static>),
    /// `qwen2moe` or `mixtral`.
    Moe(HipMoe<'static>),
    /// `qwen35moe`.
    Qwen35(HipQwen35<'static>),
    /// `qwen4exp`.
    Qwen4(HipQwen4<'static>),
    /// `deepseek2` or `deepseek32` (matrices on the device, attention core and routing on the host, ADR 0025).
    Deepseek2(HipDeepseek2<'static>),
    /// `gpt-oss` (matrices on the device, attention core, routing and activation on the host, ADR 0025).
    GptOss(HipGptOss<'static>),
    /// `deepseek4` or `deepseek41`: the CPU engine with the leading layers' matrices on the device (matvec offload, ADR 0025).
    Dsv4x(HipDeepseek4x<'static>),
}

impl LoadedModel {
    /// The KV bytes the sequence holds now, by place (S23-R018). Every family reports both places (the recurrent two
    /// count their attention layers only).
    fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        match self {
            Self::Qwen3(m) => m.kv_usage(),
            Self::Moe(m) => m.kv_usage(),
            Self::Qwen35(m) => m.kv_usage(),
            Self::Qwen4(m) => m.kv_usage(),
            Self::Deepseek2(m) => m.kv_usage(),
            Self::GptOss(m) => m.kv_usage(),
            Self::Dsv4x(m) => m.kv_usage(),
        }
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>, strata_hip::HipError> {
        match self {
            Self::Qwen3(m) => m.forward(token),
            Self::Moe(m) => m.forward(token),
            Self::Qwen35(m) => m.forward(token),
            Self::Qwen4(m) => m.forward(token),
            Self::Deepseek2(m) => m.forward(token),
            Self::GptOss(m) => m.forward(token),
            Self::Dsv4x(m) => m.forward(token),
        }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), strata_hip::HipError> {
        match self {
            Self::Qwen3(m) => m.prefill(tokens),
            Self::Moe(m) => m.prefill(tokens),
            Self::Qwen35(m) => m.prefill(tokens),
            Self::Qwen4(m) => m.prefill(tokens),
            Self::Deepseek2(m) => m.prefill(tokens),
            Self::GptOss(m) => m.prefill(tokens),
            Self::Dsv4x(m) => m.prefill(tokens),
        }
    }
    fn reset(&mut self) {
        match self {
            Self::Qwen3(m) => m.reset(),
            Self::Moe(m) => m.reset(),
            Self::Qwen35(m) => m.reset(),
            Self::Qwen4(m) => m.reset(),
            Self::Deepseek2(m) => m.reset(),
            Self::GptOss(m) => m.reset(),
            Self::Dsv4x(m) => m.reset(),
        }
    }
    fn position(&self) -> usize {
        match self {
            Self::Qwen3(m) => m.position(),
            Self::Moe(m) => m.position(),
            Self::Qwen35(m) => m.position(),
            Self::Qwen4(m) => m.position(),
            Self::Deepseek2(m) => m.position(),
            Self::GptOss(m) => m.position(),
            Self::Dsv4x(m) => m.position(),
        }
    }
    fn device_layers(&self) -> usize {
        match self {
            Self::Qwen3(m) => m.device_layers(),
            Self::Moe(m) => m.device_layers(),
            Self::Qwen35(m) => m.device_layers(),
            Self::Qwen4(m) => m.device_layers(),
            Self::Deepseek2(m) => m.device_layers(),
            Self::GptOss(m) => m.device_layers(),
            Self::Dsv4x(m) => m.device_layers(),
        }
    }
    /// The per-token phase split since the last call (S23-R010), for every HIP family. Each device run ends at a readback
    /// (a sync), so the host timer sees the device work. `qwen4exp` interleaves CPU layers with device layers (a
    /// readback and an upload per CPU layer); its model times each run between those syncs, so the device work before a
    /// CPU layer is charged to `layers_device`, not to the CPU phase.
    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        match self {
            Self::Qwen3(m) => Some(m.take_phase_secs()),
            Self::Moe(m) => Some(m.take_phase_secs()),
            Self::Qwen35(m) => Some(m.take_phase_secs()),
            Self::Qwen4(m) => Some(m.take_phase_secs()),
            Self::Deepseek2(_) | Self::GptOss(_) | Self::Dsv4x(_) => None,
        }
    }
    /// The routed-expert counts since the last call (S23-R018): `None` without an expert budget (`--expert-cache-mib`).
    fn take_expert_stats(&mut self) -> Option<ExpertStats> {
        match self {
            Self::Qwen3(m) => m.take_expert_stats(),
            Self::Moe(m) => m.take_expert_stats(),
            Self::Qwen35(m) => m.take_expert_stats(),
            Self::Qwen4(m) => m.take_expert_stats(),
            Self::Deepseek2(_) | Self::GptOss(_) | Self::Dsv4x(_) => None,
        }
    }
    fn total_layers(&self) -> usize {
        match self {
            Self::Qwen3(m) => m.total_layers(),
            Self::Moe(m) => m.total_layers(),
            Self::Qwen35(m) => m.total_layers(),
            Self::Qwen4(m) => m.total_layers(),
            Self::Deepseek2(m) => m.total_layers(),
            Self::GptOss(m) => m.total_layers(),
            Self::Dsv4x(m) => m.total_layers(),
        }
    }
    fn hip(&self) -> &Hip {
        match self {
            Self::Qwen3(m) => m.hip(),
            Self::Moe(m) => m.hip(),
            Self::Qwen35(m) => m.hip(),
            Self::Qwen4(m) => m.hip(),
            Self::Deepseek2(m) => m.hip(),
            Self::GptOss(m) => m.hip(),
            Self::Dsv4x(m) => m.hip(),
        }
    }
    /// One token with its residual stream (`qwen4exp` only).
    fn forward_residual(
        &mut self,
        token: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), strata_hip::HipError> {
        match self {
            Self::Qwen4(m) => m.forward_residual(token),
            _ => Err(strata_hip::HipError::Unsupported(
                "only qwen4exp has a residual stream for the MTP draft head".into(),
            )),
        }
    }
    /// Whether this is one of the attention-only models: position rollback and slot files exist for them.
    fn is_dense(&self) -> bool {
        matches!(
            self,
            Self::Qwen3(_) | Self::Moe(_) | Self::Deepseek2(_) | Self::GptOss(_)
        )
    }
    /// Rolls the sequence back to `n` cells (attention-only models).
    fn truncate_to(&mut self, n: usize) -> Result<(), strata_hip::HipError> {
        match self {
            Self::Qwen3(m) => m.truncate_to(n),
            Self::Moe(m) => m.truncate_to(n),
            Self::Deepseek2(m) => m.truncate_to(n),
            Self::GptOss(m) => m.truncate_to(n),
            _ => Err(strata_hip::HipError::Unsupported(
                "this architecture has recurrent state that cannot be rolled back".into(),
            )),
        }
    }
    /// The sequence as slot bytes: the device state read back, the CPU tail taken as it is.
    fn slot_bytes(
        &self,
        id: &str,
        ids: &[u32],
        logits: &[f32],
    ) -> Result<Vec<u8>, strata_hip::HipError> {
        match self {
            Self::Qwen3(m) => Ok(Slot::encode_qwen3(id, ids, &m.slot_state()?, logits)),
            Self::Moe(m) => {
                let st = m.slot_state()?;
                Ok(match m.family() {
                    MoeFamily::Qwen2 => Slot::encode_qwen2(id, ids, &st, logits),
                    MoeFamily::Mixtral => Slot::encode_mixtral(id, ids, &st, logits),
                })
            }
            Self::Qwen35(m) => Ok(Slot::encode_qwen35(id, ids, &m.slot_state()?, logits)),
            Self::Qwen4(m) => Ok(Slot::encode_qwen4(id, ids, &m.slot_state()?, logits)),
            Self::Deepseek2(m) => Ok(Slot::encode_deepseek2(id, ids, &m.slot_state()?, logits)),
            Self::GptOss(m) => Ok(Slot::encode_gptoss(id, ids, &m.slot_state()?, logits)),
            Self::Dsv4x(m) => Ok(m.encode_slot(id, ids, &m.slot_state()?, logits)),
        }
    }
    /// Installs slot bytes; returns the session's ids and stored logits.
    fn load_slot(
        &mut self,
        id: &str,
        bytes: &[u8],
    ) -> Result<(Vec<u32>, Vec<f32>), strata_hip::HipError> {
        use strata_hip::HipError::Unsupported;
        let slot = Slot::decode(bytes, id).map_err(|e| Unsupported(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let n = self.total_layers();
        match self {
            Self::Qwen3(m) => {
                let (nkv, hd) = m.kv_shape();
                let st = slot
                    .into_qwen3_shape(n, hd, nkv)
                    .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            Self::Moe(m) => {
                let (nkv, hd) = m.kv_shape();
                let st = match m.family() {
                    MoeFamily::Qwen2 => slot.into_qwen2_shape(n, hd, nkv),
                    MoeFamily::Mixtral => slot.into_mixtral_shape(n, hd, nkv),
                }
                .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            Self::Qwen35(m) => {
                let st = slot
                    .into_qwen35(m.cpu())
                    .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            Self::Qwen4(m) => {
                let st = slot
                    .into_qwen4(m.cpu())
                    .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            Self::Deepseek2(m) => {
                let st = slot
                    .into_deepseek2(m.cpu())
                    .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            Self::GptOss(m) => {
                let st = slot
                    .into_gptoss(m.cpu())
                    .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            Self::Dsv4x(m) => {
                let st = m.decode_slot(slot)?;
                m.install_slot_state(st)?;
            }
        }
        Ok((ids, logits))
    }
    /// The routed-expert counts since the last call (S08-R013); `None` when the model counts nothing.
    fn take_route_counts(&self) -> Result<Option<Vec<u64>>, strata_hip::HipError> {
        match self {
            Self::Qwen3(m) => m.take_route_counts(),
            Self::Moe(m) => m.take_route_counts(),
            Self::Qwen35(m) => m.take_route_counts(),
            Self::Qwen4(m) => m.take_route_counts(),
            Self::Deepseek2(_) | Self::GptOss(_) | Self::Dsv4x(_) => Ok(None),
        }
    }
    /// One adaptive swap pass on the model's per-expert placement (ADR 0021 stage 3/4): the number of swaps made.
    fn expert_swap_pass(
        &mut self,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<usize, strata_hip::HipError> {
        let swaps = match self {
            Self::Qwen3(m) => m.expert_swap_pass(counts, max_swaps)?.swaps.len(),
            Self::Moe(m) => m.expert_swap_pass(counts, max_swaps)?.swaps.len(),
            Self::Qwen35(m) => m.expert_swap_pass(counts, max_swaps)?.swaps.len(),
            Self::Qwen4(m) => m.expert_swap_pass(counts, max_swaps)?.swaps.len(),
            Self::Deepseek2(_) | Self::GptOss(_) | Self::Dsv4x(_) => 0,
        };
        Ok(swaps)
    }
    /// One in-place expert resize (ADR 0021 stage 5): a shrink frees at least `bytes` of the coldest segments, a grow adds
    /// segments within `bytes` of video memory.
    fn expert_resize(
        &mut self,
        counts: &[u64],
        bytes: u64,
        grow: bool,
    ) -> Result<strata_hip::expert_place::ResizeReport, strata_hip::HipError> {
        match (self, grow) {
            (Self::Qwen3(m), false) => m.expert_shrink_pass(counts, bytes),
            (Self::Qwen3(m), true) => m.expert_grow_pass(counts, bytes),
            (Self::Moe(m), false) => m.expert_shrink_pass(counts, bytes),
            (Self::Moe(m), true) => m.expert_grow_pass(counts, bytes),
            (Self::Qwen35(m), false) => m.expert_shrink_pass(counts, bytes),
            (Self::Qwen35(m), true) => m.expert_grow_pass(counts, bytes),
            (Self::Qwen4(m), false) => m.expert_shrink_pass(counts, bytes),
            (Self::Qwen4(m), true) => m.expert_grow_pass(counts, bytes),
            (Self::Deepseek2(_) | Self::GptOss(_) | Self::Dsv4x(_), _) => {
                Err(strata_hip::HipError::Unsupported(
                    "this architecture has no per-expert device placement (ADR 0025)".into(),
                ))
            }
        }
    }
    /// The profile's expert slots of the model's placement (S08-R013); zero unless it counts.
    fn expert_slots(&self) -> u64 {
        match self {
            Self::Qwen3(m) => m.expert_slots(),
            Self::Moe(m) => m.expert_slots(),
            Self::Qwen35(m) => m.expert_slots(),
            Self::Qwen4(m) => m.expert_slots(),
            Self::Deepseek2(_) | Self::GptOss(_) | Self::Dsv4x(_) => 0,
        }
    }
    fn arch(&self) -> &'static str {
        match self {
            Self::Qwen3(_) => "qwen3moe",
            Self::Moe(m) => m.family().name(),
            Self::Qwen35(_) => "qwen35moe",
            Self::Qwen4(_) => "qwen4exp",
            Self::GptOss(_) => "gpt-oss",
            Self::Dsv4x(m) => {
                if m.is_v41() {
                    "deepseek41"
                } else {
                    "deepseek4"
                }
            }
            Self::Deepseek2(m) => {
                if m.cpu().hp.indexer.is_some() {
                    "deepseek32"
                } else {
                    "deepseek2"
                }
            }
        }
    }
}

/// The live sequence: the model, the tokens it has read, and the logits after the last one.
struct Seq {
    model: LoadedModel,
    /// The tokens of the sequence, in order (`model.position()` of them while consistent).
    history: Vec<u32>,
    /// The logits after the last fed token (a slot save stores them).
    last: Vec<f32>,
    /// An earlier step failed: the sequence state is unknown, the next request starts over.
    failed: bool,
    /// The file's model id, for slot files.
    model_id: String,
    /// Device tokens stepped since the last adaptive expert-tier pass (`device.expert_adapt_every`, S08-R013). Not reset
    /// by [`Seq::reset`]: the interval counts tokens, not requests' prefixes, as the wgpu engine's counter does.
    adapt_tokens: u64,
}

impl Seq {
    /// One token through the model; the sequence is marked failed on an error.
    fn step(&mut self, token: u32) -> Result<Vec<f32>, strata_hip::HipError> {
        match self.model.forward(token) {
            Ok(l) => {
                self.history.push(token);
                self.adapt_tokens += 1;
                Ok(l)
            }
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }
    /// One token with its residual stream; the sequence is marked failed on an error.
    fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), strata_hip::HipError> {
        match self.model.forward_residual(token) {
            Ok(r) => {
                self.history.push(token);
                self.adapt_tokens += 1;
                Ok(r)
            }
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }
    /// Reads `tokens` without logits; the sequence is marked failed on an error.
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), strata_hip::HipError> {
        match self.model.prefill(tokens) {
            Ok(()) => {
                self.history.extend_from_slice(tokens);
                self.adapt_tokens += tokens.len() as u64;
                Ok(())
            }
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }
    fn reset(&mut self) {
        self.model.reset();
        self.history.clear();
        self.last.clear();
        self.failed = false;
    }
}

/// A loaded model: the HIP sequence state and the mapping it borrows.
struct Loaded {
    seq: Mutex<Seq>,
    /// Whether a request holds the model's handle open (ADR 0021 D7), readable without `seq`.
    probe: strata_hip::RequestProbe,
    /// The mapping as `'static` for the CPU-side draft head; valid while this `Loaded` lives (it owns `set`).
    view: &'static GgufSet,
    #[allow(dead_code)] // owned only to keep the mapping alive; drops after `seq`
    set: Box<GgufSet>,
}

impl Loaded {
    #[allow(unsafe_code)] // the self-referential mapping; see the SAFETY comment inside
    #[allow(clippy::too_many_arguments)]
    fn open(
        path: &Path,
        context: usize,
        reserve_bytes: u64,
        cap_bytes: Option<u64>,
        expert_vram: Option<u64>,
        kv_resident: Option<usize>,
        kv_format: KvFormat,
        rope: Option<strata_engine::rope::RopeScalingArgs>,
        route_counts: bool,
        profile: Option<Arc<strata_engine::expert_plan::Profile>>,
        segment_mib: Option<u64>,
    ) -> Result<Self, HipLoadError> {
        let set = Box::new(
            GgufSet::open(path)
                .map_err(|e| HipLoadError::Failed(format!("{}: {e}", path.display())))?,
        );
        set.check_complete()
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let arch = Arch::from_gguf(&set).map_err(|e| HipLoadError::Architecture(e.to_string()))?;
        let family = MoeFamily::from_arch(arch);
        if !matches!(
            arch,
            Arch::Qwen3Moe
                | Arch::Qwen35Moe
                | Arch::Qwen4Exp
                | Arch::Deepseek2
                | Arch::Deepseek32
                | Arch::GptOss
                | Arch::Deepseek4
                | Arch::Deepseek41
        ) && family.is_none()
        {
            return Err(HipLoadError::Architecture(format!(
                "the HIP engine runs qwen3moe, qwen2moe, mixtral, qwen35moe, qwen4exp, deepseek2, deepseek32, gpt-oss, deepseek4 and deepseek41, not {}",
                arch.name()
            )));
        }
        let hip = Hip::open().map_err(|e| match e {
            strata_hip::HipError::Missing => HipLoadError::NoDevice,
            other => HipLoadError::Failed(other.to_string()),
        })?;
        // the largest leading-layer prefix whose weights fit the free memory minus the reserve, capped by the budget
        let free = hip.info().free_bytes as u64;
        let mut budget = free.saturating_sub(reserve_bytes);
        if let Some(cap) = cap_bytes {
            budget = budget.min(cap);
        }
        let (kf, vf) = match kv_format {
            KvFormat::F32 => (0, 0),
            KvFormat::F16 => (1, 1),
            KvFormat::Int8 => (2, 2),
            KvFormat::Q4 => (3, 3),
            KvFormat::K8V4 => (2, 3),
        };
        hip.set_kv_format(kf, vf);
        hip.set_rope_args(rope);
        hip.set_route_counting(route_counts);
        // a view of the open requests that outlives the move of `hip` into the model (the token callback reads it)
        let probe = hip.request_probe();
        if let Some(window) = kv_resident {
            if !matches!(arch, Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Mixtral) {
                return Err(HipLoadError::Unsupported(format!(
                    "a KV residency window is for the attention-only engines, not {}",
                    arch.name()
                )));
            }
            hip.set_kv_window(Some(window));
        }
        if let Some(experts) = expert_vram {
            // expert offload: every layer goes to the device, with at most `experts` bytes of routed experts in video
            // memory and the rest in pinned host memory
            hip.set_expert_vram_budget(experts);
            budget = u64::MAX / 4;
        }
        if let Some(profile) = profile {
            // ADR 0021 stage 2: each expert placed by the profile's ranking within the budget (the loaders plan it); this
            // also turns the route counters on, so the placement's hit counts come from them
            hip.set_expert_profile(Some((*profile).clone()));
        }
        if let Some(mib) = segment_mib {
            // S08-R016: the minimum is checked here too; the server refuses a smaller size before this
            hip.set_expert_segment_mib(mib)
                .map_err(|e| HipLoadError::Unsupported(e.to_string()))?;
        }
        // SAFETY: `set` is heap-allocated and owned by the returned `Loaded`, which drops `model` (the only borrower)
        // before `set`; the 'static lifetime never escapes this struct's methods.
        let static_set: &'static GgufSet = unsafe { &*std::ptr::from_ref::<GgufSet>(&*set) };
        let map = |e: strata_hip::HipError| match e {
            strata_hip::HipError::Unsupported(what) => HipLoadError::Unsupported(what),
            other => HipLoadError::Failed(other.to_string()),
        };
        let model = match arch {
            Arch::Qwen4Exp => {
                let mask = strata_hip::model4::plan_layers(&set, context, budget).map_err(map)?;
                LoadedModel::Qwen4(
                    HipQwen4::load_split(hip, static_set, context, &mask).map_err(map)?,
                )
            }
            Arch::Deepseek2 | Arch::Deepseek32 => {
                let split = strata_hip::deepseek2::plan_split(&set, budget).map_err(map)?;
                LoadedModel::Deepseek2(
                    HipDeepseek2::load_split(hip, static_set, context, split).map_err(map)?,
                )
            }
            Arch::Deepseek4 | Arch::Deepseek41 => LoadedModel::Dsv4x(
                HipDeepseek4x::load(hip, static_set, context, budget).map_err(map)?,
            ),
            Arch::GptOss => {
                let split = strata_hip::gptoss::plan_split(&set, budget).map_err(map)?;
                LoadedModel::GptOss(
                    HipGptOss::load_split(hip, static_set, context, split).map_err(map)?,
                )
            }
            Arch::Qwen35Moe => {
                let split = strata_hip::model35::plan_split(&set, context, budget).map_err(map)?;
                LoadedModel::Qwen35(
                    HipQwen35::load_split(hip, static_set, context, split).map_err(map)?,
                )
            }
            _ => match family {
                Some(family) => {
                    let split =
                        strata_hip::moe::plan_split(&set, context, budget, family).map_err(map)?;
                    LoadedModel::Moe(
                        HipMoe::load_split(hip, static_set, context, split, family).map_err(map)?,
                    )
                }
                None => {
                    let split =
                        strata_hip::qwen3moe::plan_split(&set, context, budget).map_err(map)?;
                    LoadedModel::Qwen3(
                        HipQwen3Moe::load_split(hip, static_set, context, split).map_err(map)?,
                    )
                }
            },
        };
        let model_id = set.model_id().to_string();
        Ok(Self {
            seq: Mutex::new(Seq {
                model,
                history: Vec::new(),
                last: Vec::new(),
                failed: false,
                model_id,
                adapt_tokens: 0,
            }),
            probe,
            view: static_set,
            set,
        })
    }
}

/// A `qwen3moe`, `qwen2moe` or `mixtral` model served by the HIP backend.
pub struct HipEngine {
    tok: Tokenizer,
    template: ChatTemplate,
    model: Mutex<Option<Arc<Loaded>>>,
    name: String,
    file: PathBuf,
    path: String,
    context: usize,
    reserve_bytes: u64,
    cap_bytes: Option<u64>,
    expert_vram: Mutex<Option<u64>>,
    kv_resident: Option<usize>,
    kv_format: KvFormat,
    rope: Option<strata_engine::rope::RopeScalingArgs>,
    stop: Vec<u32>,
    options: HipOptions,
    /// The mapped `--mtp` file, opened on first use and kept for the engine's life.
    mtp_set: Mutex<Option<&'static GgufSet>>,
    /// The draft head's token subset, read on first use.
    mtp_ids: Mutex<Option<Vec<u32>>>,
    /// Saved sessions (a `strata_prefix` pin, S10-R011), newest last; dropped with the model.
    snapshots: Mutex<SnapshotCache>,
    /// What the last load reported about itself (S23-R017).
    load_info: Mutex<Option<LoadInfo>>,
    /// The expert tier's profile settings (S08-R013); fixed at open.
    tier: HipTier,
    /// The host totals of the routed-expert counters (S08-R013).
    routes: Mutex<RouteTotals>,
    /// Readbacks of the device counters attempted so far (S08-R013): zero while the tier is off.
    route_reads: AtomicU64,
    /// When the profile was last saved, or the engine opened (S08-R013): the periodic save is due one interval later.
    last_profile_save: Mutex<Instant>,
    /// Adaptive passes made since the engine opened (S08-R013; the wgpu engine's `expert_swaps_total`).
    expert_swaps: AtomicU64,
    /// Microseconds the adaptive passes took since the engine opened, the sync before each one included (S08-R013).
    expert_pass_micros: AtomicU64,
    /// Set once a pass failed: no further pass runs on this engine (the model is reloaded fresh after the failure).
    adapt_disabled: AtomicBool,
}

/// How many saved sessions the engine keeps, and their byte budget (as the wgpu engine's, S19-R105).
const SNAPSHOT_ENTRIES: usize = 6;
const SNAPSHOT_BYTES: usize = 1 << 30;
/// Prompt tokens read per `prefill` call, so a cancel is seen between pieces.
const PREFILL_PIECE: usize = 64;

/// Decoding options of the HIP engine.
#[derive(Debug, Clone, Default)]
pub struct HipOptions {
    /// Sampled tokens by Gumbel-max, as the CPU engine's `gumbel`.
    pub gumbel: bool,
    /// Longest prompt-lookup draft verified per step (0 = off; S19-R115).
    pub spec_draft: usize,
    /// The adaptive MTP draft length (S06 Part B). Draft-only, so the text never changes.
    pub spec_adaptive: bool,
    /// The upstream sampled/MTP tuning switches (S06 Part B). Draft-only.
    pub mtp_tuning: MtpTuning,
    /// The MTP draft file (`--mtp`); `None` means the model file itself when it carries `mtp.*` tensors (S17-R006).
    /// Only `qwen4exp` has a draft head; it runs on the CPU against the same weights, fed each token's residual stream.
    pub mtp_path: Option<PathBuf>,
    /// The draft head's token subset file (`--mtp-draft-vocab`, S16-R007).
    pub mtp_draft_vocab: Option<PathBuf>,
}

/// The default swaps per layer and adaptive pass (S08-R013), as the wgpu engine's (`crate::gpu`). Not measured.
pub const DEFAULT_EXPERT_ADAPT_MAX_SWAPS: usize = 8;

/// The expert tier's settings of a HIP engine (S08-R013, ADR 0021). They are fixed at open, not through `HipOptions`: the
/// routed-expert counters are enabled when the model loads, and the first load happens inside `open`.
///
/// The per-expert placement (ADR 0021 stage 2) is on when `profile` is set, and the adaptive pass (stage 4) needs it: with
/// `adapt_every` and no `profile`, `open` sets the cold-start profile (every expert ranked expert by expert, so every layer gets slots), so the engine
/// adapts from a cold start. That profile is rebuilt from the file's dimensions and kept in this struct, so a reload
/// places from the same initial ranking (the learned counts carry, the placement does not).
#[derive(Debug, Clone, Default)]
pub struct HipTier {
    /// Where the learned profile is saved on unload and on drop (`device.expert_profile_save`); `None` saves nothing.
    pub profile_save: Option<PathBuf>,
    /// Time between periodic saves (`device.expert_profile_save_every`); `None` or zero is off. Needs `profile_save`.
    pub profile_save_every: Option<Duration>,
    /// The learned profile of `device.expert_profile` (ADR 0021 stage 2): the model is loaded with each expert placed by
    /// its ranking, and the counts are taken for it (the device routes them). `None` keeps the per-tensor placement,
    /// unless `adapt_every` is set (then `open` sets the cold-start profile).
    pub profile: Option<Arc<strata_engine::expert_plan::Profile>>,
    /// `device.expert_segment_mib` (S08-R016): the device segment size of the per-expert placement, in MiB. Needs
    /// `profile` (or `adapt_every`); `None` is the engine's 512 MiB. Applied at every load, so a reload keeps it.
    pub segment_mib: Option<u64>,
    /// `device.expert_adapt_every` (S08-R013): device tokens between two adaptive passes, run at a request's start (never
    /// inside a request). `None` is off. Needs the expert budget (`device.expert_cache_mib`).
    pub adapt_every: Option<u64>,
    /// `device.expert_adapt_max_swaps`: swaps per layer and pass; `None` is [`DEFAULT_EXPERT_ADAPT_MAX_SWAPS`]. Ignored
    /// without `adapt_every`, as the wgpu engine ignores it.
    pub adapt_max_swaps: Option<usize>,
}

impl HipTier {
    /// Whether the routed experts are counted on the device: the profile is made of the counts, and the adaptive pass
    /// ranks the same counts. Without a counting tier the device counters stay off.
    #[must_use]
    pub fn counts(&self) -> bool {
        self.profile_save.is_some() || self.adapt_every.is_some()
    }
}

/// The host totals of the device counters, summed over every load of the engine (S08-R013).
#[derive(Debug, Default)]
struct RouteTotals {
    /// Layers of the model (the profile's `n_layers`).
    n_layers: usize,
    /// Experts per layer.
    n_expert: usize,
    /// Expert slots the placement held at the last fold (the profile's `slots`, informative).
    slots: u64,
    /// `n_layers * n_expert` counts, layer-major; empty until the first fold that read a model.
    counts: Vec<u64>,
}

impl HipEngine {
    /// Sets the decoding options (builder style, after `open`).
    #[must_use]
    pub fn with_options(mut self, options: HipOptions) -> Self {
        self.options = options;
        self
    }

    /// Reads the tokenizer and template, then loads the model onto the HIP device.
    ///
    /// # Errors
    /// [`HipLoadError`] for a missing device, another architecture or a tensor kind without a HIP kernel.
    pub fn open(path: &Path, name: &str, context: usize) -> Result<Self, HipLoadError> {
        Self::open_with_budget(path, name, context, 0, None)
    }

    /// As [`Self::open`], with `reserve_bytes` kept free and an optional hard device-byte cap (the layer split is the
    /// largest prefix that fits both).
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_with_budget(
        path: &Path,
        name: &str,
        context: usize,
        reserve_bytes: u64,
        cap_bytes: Option<u64>,
    ) -> Result<Self, HipLoadError> {
        Self::open_with_offload(path, name, context, reserve_bytes, cap_bytes, None)
    }

    /// As [`Self::open_with_budget`]; with `expert_vram` every layer runs on the device with at most that many bytes of
    /// routed experts in video memory and the rest in pinned host memory, read over the bus by the same kernels (expert
    /// offload, S08). Without it the largest leading-layer prefix that fits runs on the device and the rest on the CPU.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_with_offload(
        path: &Path,
        name: &str,
        context: usize,
        reserve_bytes: u64,
        cap_bytes: Option<u64>,
        expert_vram: Option<u64>,
    ) -> Result<Self, HipLoadError> {
        Self::open_full(
            path,
            name,
            context,
            reserve_bytes,
            cap_bytes,
            expert_vram,
            None,
            KvFormat::F32,
            None,
        )
    }

    /// As [`Self::open_with_offload`]; `kv_format` rounds the cached keys and values as the CPU engine's `--kv` does.
    /// With `kv_resident` the attention-only models keep only the newest that many KV
    /// cells of each layer in video memory (a ring) and mirror the history in pinned host memory (`--kv-resident`,
    /// S07-R005): the text is unchanged, the saving is device memory.
    ///
    /// # Errors
    /// As [`Self::open`]; a window on a recurrent architecture is [`HipLoadError::Unsupported`].
    #[allow(clippy::too_many_arguments)]
    pub fn open_full(
        path: &Path,
        name: &str,
        context: usize,
        reserve_bytes: u64,
        cap_bytes: Option<u64>,
        expert_vram: Option<u64>,
        kv_resident: Option<usize>,
        kv_format: KvFormat,
        rope: Option<strata_engine::rope::RopeScalingArgs>,
    ) -> Result<Self, HipLoadError> {
        Self::open_tiered(
            path,
            name,
            context,
            reserve_bytes,
            cap_bytes,
            expert_vram,
            kv_resident,
            kv_format,
            rope,
            HipTier::default(),
        )
    }

    /// As [`Self::open_full`], with the expert tier's profile settings (S08-R013). With `tier.profile_save` the routed
    /// experts are counted on the device from the first load on; that needs `expert_vram` (the expert budget), since
    /// without one every expert of the device layers is already on the card and there is no placement to inform.
    ///
    /// # Errors
    /// As [`Self::open_full`]; the tier keys without their prerequisites are [`HipLoadError::Unsupported`].
    #[allow(clippy::too_many_arguments)]
    pub fn open_tiered(
        path: &Path,
        name: &str,
        context: usize,
        reserve_bytes: u64,
        cap_bytes: Option<u64>,
        expert_vram: Option<u64>,
        kv_resident: Option<usize>,
        kv_format: KvFormat,
        rope: Option<strata_engine::rope::RopeScalingArgs>,
        tier: HipTier,
    ) -> Result<Self, HipLoadError> {
        if tier.profile_save_every.is_some() && tier.profile_save.is_none() {
            return Err(HipLoadError::Unsupported(
                "device.expert_profile_save_every needs device.expert_profile_save: the periodic save writes the \
                 profile file that key names (S08-R013)"
                    .into(),
            ));
        }
        if tier.segment_mib.is_some() && tier.profile.is_none() && tier.adapt_every.is_none() {
            return Err(HipLoadError::Unsupported(
                "device.expert_segment_mib needs device.expert_profile or device.expert_adapt_every: the segments hold the \
                 experts of the per-expert placement (S08-R016)"
                    .into(),
            ));
        }
        if tier.adapt_every.is_some() && expert_vram.is_none() {
            return Err(HipLoadError::Unsupported(
                "device.expert_adapt_every needs device.expert_cache_mib: the adaptive pass swaps the experts of an expert \
                 budget, and without one every expert of the device layers is already on the card (S08-R013)"
                    .into(),
            ));
        }
        if tier.profile_save.is_some() && expert_vram.is_none() {
            return Err(HipLoadError::Unsupported(
                "device.expert_profile_save needs device.expert_cache_mib: the profile ranks the experts of an expert \
                 cache, and without a budget every expert of the device layers is already on the card (S08-R013)"
                    .into(),
            ));
        }
        let set = GgufSet::open(path)
            .map_err(|e| HipLoadError::Failed(format!("{}: {e}", path.display())))?;
        set.check_complete()
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let mut tier = tier;
        if tier.adapt_every.is_some() && tier.profile.is_none() {
            // a cold start: every expert ranked expert by expert, so every layer starts with about the same number of slots
            tier.profile = Some(Arc::new(cold_start_profile(&set)?));
        }
        let tok = Tokenizer::from_gguf(&set).map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let template =
            ChatTemplate::from_gguf(&set).map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let special = SpecialTokens::from_gguf(&set, &tok)
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        drop(set);
        let loaded = Arc::new(Loaded::open(
            path,
            context,
            reserve_bytes,
            cap_bytes,
            expert_vram,
            kv_resident,
            kv_format,
            rope,
            tier.counts(),
            tier.profile.clone(),
            tier.segment_mib,
        )?);
        Ok(Self {
            tok,
            template,
            model: Mutex::new(Some(loaded)),
            name: name.to_owned(),
            file: path.to_owned(),
            path: path.display().to_string(),
            context,
            reserve_bytes,
            cap_bytes,
            expert_vram: Mutex::new(expert_vram),
            kv_resident,
            kv_format,
            rope,
            stop: special.eog,
            options: HipOptions::default(),
            mtp_set: Mutex::new(None),
            mtp_ids: Mutex::new(None),
            snapshots: Mutex::new(SnapshotCache::new(SNAPSHOT_ENTRIES, SNAPSHOT_BYTES)),
            load_info: Mutex::new(None),
            routes: Mutex::new(RouteTotals::default()),
            route_reads: AtomicU64::new(0),
            last_profile_save: Mutex::new(Instant::now()),
            expert_swaps: AtomicU64::new(0),
            expert_pass_micros: AtomicU64::new(0),
            adapt_disabled: AtomicBool::new(false),
            tier,
        })
    }

    /// A one-line report for `strata serve`.
    #[must_use]
    pub fn describe(&self) -> String {
        match self.model.lock().expect("model mutex").as_ref() {
            Some(l) => {
                let m = &l.seq.lock().expect("model mutex").model;
                let info = m.hip().info();
                format!(
                    "HIP {} ({} MiB free): {} {} of {} layers on the device, context {}{}",
                    info.name,
                    info.free_bytes >> 20,
                    m.arch(),
                    m.device_layers(),
                    m.total_layers(),
                    self.context,
                    match m.hip().offloaded_expert_bytes() {
                        0 => String::new(),
                        b => format!(", {} MiB of experts in host memory", b >> 20),
                    }
                )
            }
            None => "HIP (unloaded)".to_owned(),
        }
    }

    /// The file the MTP draft head is bound from: `--mtp` (mapped once), else the model file when it carries its own
    /// `mtp.*` tensors. `None` when there is no head or this model has none (only `qwen4exp` does).
    fn mtp_source(&self, loaded: &Loaded) -> Result<Option<&'static GgufSet>, EngineError> {
        if let Some(path) = &self.options.mtp_path {
            let mut g = self.mtp_set.lock().unwrap_or_else(PoisonError::into_inner);
            if g.is_none() {
                let m = GgufSet::open(path)
                    .and_then(|m| m.check_complete().map(|()| m))
                    .map_err(|e| EngineError::Failed(format!("{}: {e}", path.display())))?;
                *g = Some(Box::leak(Box::new(m)));
            }
            return Ok(*g);
        }
        Ok(strata_engine::mtp::draft_head_report(loaded.view, None)
            .embedded
            .then_some(loaded.view))
    }

    /// The draft head's token subset (`--mtp-draft-vocab`), read and checked once.
    fn mtp_subset_ids(&self, loaded: &Loaded) -> Result<Option<Vec<u32>>, EngineError> {
        let Some(path) = &self.options.mtp_draft_vocab else {
            return Ok(None);
        };
        let mut g = self.mtp_ids.lock().unwrap_or_else(PoisonError::into_inner);
        if g.is_none() {
            let bytes = std::fs::read(path)
                .map_err(|e| EngineError::Failed(format!("{}: {e}", path.display())))?;
            let v = strata_tok::DraftVocab::from_bytes(&bytes)
                .map_err(|e| EngineError::Failed(format!("{}: {e}", path.display())))?;
            let n_vocab = loaded
                .view
                .tensor_info("token_embd.weight")
                .and_then(|t| t.dims.get(1).copied())
                .unwrap_or(self.tok.vocab_size() as u64) as usize;
            v.check(n_vocab)
                .map_err(|e| EngineError::Failed(format!("{}: {e}", path.display())))?;
            *g = Some(v.ids().to_vec());
        }
        Ok(g.clone())
    }

    fn loaded(&self) -> Result<Arc<Loaded>, EngineError> {
        self.model
            .lock()
            .expect("model mutex")
            .clone()
            .ok_or_else(|| EngineError::Failed("the HIP engine is not loaded".into()))
    }
}

/// Runs [`HipEngine::end_request`] when a generation returns, on every path (S08-R013).
struct RequestEnd<'a>(&'a HipEngine);

impl Drop for RequestEnd<'_> {
    fn drop(&mut self) {
        self.0.end_request();
    }
}

impl Drop for HipEngine {
    fn drop(&mut self) {
        // the profile of a model that is still loaded is saved before its device memory goes
        let _ = self.take_model("drop");
    }
}

/// The route totals are multiplied by `ADAPT_DECAY_NUM / ADAPT_DECAY_DEN` at each adaptive pass that is due (7/8: the
/// weight of a use halves after about five passes). Unmeasured as a tuning: one value, one file (ADR 0021 count decay).
const ADAPT_DECAY_NUM: u64 = 7;
const ADAPT_DECAY_DEN: u64 = 8;

/// The expert tier of the HIP engine (S08-R013): the device counters are folded into the host totals at each request
/// end, on unload and on drop, and the profile is saved from the totals. Nothing here runs while the tier is off.
impl HipEngine {
    /// Removes the loaded model and, while the tier counts, folds its counters and saves the profile (`why` names the
    /// trigger in the log). Returns whether a model was loaded.
    fn take_model(&self, why: &str) -> bool {
        let taken = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(loaded) = taken.as_ref().filter(|_| self.tier.counts()) {
            self.fold_routes(loaded);
            self.save_profile(why);
        }
        taken.is_some()
    }

    /// Adds the device counters since the last fold to the host totals and zeroes them. Every call is one readback
    /// attempt, which the tests count (`route_count_reads`).
    fn fold_routes(&self, loaded: &Loaded) {
        let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = &mut *guard;
        self.route_reads.fetch_add(1, Ordering::Relaxed);
        let flat = match seq.model.take_route_counts() {
            Ok(Some(flat)) => flat,
            Ok(None) => return,
            Err(e) => {
                tracing::warn!(target: "strata::device", "expert counts not read: {e}");
                return;
            }
        };
        let n_layers = seq.model.total_layers();
        let slots = seq.model.expert_slots();
        drop(guard);
        let mut t = self.routes.lock().unwrap_or_else(PoisonError::into_inner);
        if t.counts.is_empty() {
            t.n_layers = n_layers;
            t.n_expert = flat.len() / n_layers.max(1);
            t.counts = vec![0; flat.len()];
        }
        for (total, add) in t.counts.iter_mut().zip(&flat) {
            *total += add;
        }
        t.slots = slots;
    }

    /// Writes the learned profile to `device.expert_profile_save` atomically (S08-R013). Nothing is written before an
    /// expert was counted, so an empty run never overwrites a profile an earlier run wrote.
    fn save_profile(&self, why: &str) {
        let Some(path) = &self.tier.profile_save else {
            return;
        };
        let t = self.routes.lock().unwrap_or_else(PoisonError::into_inner);
        if t.counts.iter().all(|&c| c == 0) {
            return;
        }
        let profile = strata_engine::expert_plan::Profile::from_counts(
            t.n_layers as u32,
            t.n_expert as u32,
            t.slots as u32,
            &t.counts,
        );
        drop(t);
        match strata_engine::expert_plan::write_atomic(path, &profile.to_bytes()) {
            Ok(()) => tracing::info!(target: "strata::engine", path = %path.display(), why,
                "expert profile saved"),
            Err(e) => tracing::warn!(target: "strata::engine", path = %path.display(), why,
                "expert profile not saved: {e}"),
        }
    }

    /// The request boundary (S08-R013): folds the counts of the request that just ended and, when
    /// `device.expert_profile_save_every` has passed since the last save, writes the profile. Called after the
    /// generation's lock is released, never inside a token.
    fn end_request(&self) {
        if !self.tier.counts() {
            return;
        }
        let loaded = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some(loaded) = loaded else {
            return;
        };
        self.fold_routes(&loaded);
        let Some(every) = self.tier.profile_save_every.filter(|d| !d.is_zero()) else {
            return;
        };
        {
            let mut last = self
                .last_profile_save
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if last.elapsed() < every {
                return;
            }
            *last = Instant::now();
        }
        self.save_profile("periodic");
    }

    /// The routing counts per layer and expert folded in so far (S08-R013): `n_layers` rows of `n_expert`, and empty
    /// without the tier or before a routed token. Counts carry across unloads and reloads.
    #[must_use]
    pub fn expert_counts(&self) -> Vec<Vec<u64>> {
        let t = self.routes.lock().unwrap_or_else(PoisonError::into_inner);
        if t.n_expert == 0 {
            return Vec::new();
        }
        t.counts.chunks(t.n_expert).map(<[u64]>::to_vec).collect()
    }

    /// Readback attempts of the device counters so far (S08-R013): one per request end, unload and drop while the tier
    /// counts, and zero while it is off.
    #[must_use]
    pub fn route_count_reads(&self) -> u64 {
        self.route_reads.load(Ordering::Relaxed)
    }

    /// Expert swaps the adaptive pass has made since the engine opened (S08-R013). Monotonic; the wgpu engine's name.
    #[must_use]
    pub fn expert_swaps_total(&self) -> u64 {
        self.expert_swaps.load(Ordering::Relaxed)
    }

    /// Seconds the adaptive passes have taken since the engine opened, each pass from the stream sync before it to its end
    /// (S08-R013). Monotonic; the passes run at request starts, so this is the delay they added to those requests.
    #[must_use]
    pub fn expert_pass_seconds_total(&self) -> f64 {
        self.expert_pass_micros.load(Ordering::Relaxed) as f64 / 1e6
    }

    /// Routed-expert uses folded into the cumulative counts (S08-R013): the sum of [`Self::expert_counts`]; the wgpu
    /// engine's name.
    #[must_use]
    pub fn expert_routes_total(&self) -> u64 {
        self.routes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .counts
            .iter()
            .sum()
    }

    /// Whether a request is open on the loaded model's handle (ADR 0021 D7); `false` when unloaded. It reads the probe
    /// without the sequence lock, so it can be asked from a token callback.
    #[must_use]
    pub fn requests_open(&self) -> bool {
        self.model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(|l| l.probe.is_open())
    }

    /// The published per-expert placement of the loaded model (test support; ADR 0021 stages 2 and 3): `None` when
    /// unloaded. It takes the sequence lock, so it is not for a token callback.
    #[doc(hidden)]
    #[must_use]
    pub fn expert_placement_report(&self) -> Option<strata_hip::expert_place::PlacementReport> {
        let loaded = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()?;
        let guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        Some(guard.model.hip().expert_placement_report())
    }

    /// Test switch (ADR 0021 stage 4): the `n`th expert-swap copy of the loaded model's next pass fails, once. Arms the
    /// current load only (a reload is a new handle). Not for a token callback. Hidden from the docs.
    #[doc(hidden)]
    pub fn fail_swap_copy_after(&self, n: u64) {
        if let Some(loaded) = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            let guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
            guard.model.hip().fail_swap_copy_after(n);
        }
    }

    /// The in-place half of `POST /v1/vram` (ADR 0021 stage 5, D10): for a loaded model placed per expert, frees the
    /// coldest device segments when the card has less than `reserve_mib` free (a shrink needs no new video memory) and adds
    /// segments of the hottest non-resident experts when it has more, without unloading: the sequence, the prefix cache and
    /// the saved sessions survive, and so do the learned counts and the current placement. `Ok(None)` when the model is not
    /// loaded or not placed per expert, so the caller reloads as before.
    ///
    /// A resize waits for a running request (it takes the sequence lock the request holds) and runs before the next one,
    /// like the adaptive pass. A grow that cannot allocate its first segment is an error and leaves the placement as it was
    /// (S08-R015); a later segment that does not allocate ends the grow with what was added. A failed resize unloads the
    /// model (its tables may be out of step, see `shrink_pass`); the next request reloads it. The engine's expert budget is
    /// set to the device bytes the experts hold afterwards, so a later reload keeps the size.
    ///
    /// # Errors
    /// The message of a failed resize.
    fn resize_in_place(&self, reserve_mib: u64) -> Result<Option<serde_json::Value>, String> {
        let Some(loaded) = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        else {
            return Ok(None);
        };
        let counts = self
            .routes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .counts
            .clone();
        let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = &mut *guard;
        if !seq.model.hip().expert_placed() {
            return Ok(None);
        }
        let hip = Hip::open().map_err(|e| format!("VRAM: {e}"))?;
        let free = hip.info().free_bytes as u64;
        drop(hip);
        let reserve = reserve_mib << 20;
        let (grow, bytes) = if free >= reserve {
            (true, free - reserve)
        } else {
            (false, reserve - free)
        };
        let began = std::time::Instant::now();
        let outcome = seq
            .model
            .hip()
            .sync()
            .map_err(|e| e.to_string())
            .and_then(|()| {
                seq.model
                    .expert_resize(&counts, bytes, grow)
                    .map_err(|e| e.to_string())
            });
        drop(guard);
        let report = match outcome {
            Ok(r) => r,
            Err(e) => {
                tracing::error!(target: "strata::engine",
                    "in-place VRAM resize failed; the model is unloaded: {e}");
                if !grow || !e.contains("expert segment") {
                    self.take_model("vram resize failed");
                }
                return Err(format!("VRAM: {e}"));
            }
        };
        *self
            .expert_vram
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(report.resident_bytes);
        let hip = Hip::open().map_err(|e| format!("VRAM: {e}"))?;
        if report.freed_bytes > 0 {
            // the driver hands freed video memory back a few seconds after `hipFree` (measured: 559 of 2097 MiB visible
            // at once, all of it 3 s later), so wait until the card shows most of it before answering with the free figure
            let target = free.saturating_add(report.freed_bytes / 10 * 9);
            for _ in 0..60 {
                if hip.free_bytes_now().is_ok_and(|f| f as u64 >= target) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
        tracing::info!(target: "strata::engine", grow, freed = report.freed_bytes, added = report.added_bytes,
            seconds = began.elapsed().as_secs_f64(), "expert cache resized in place");
        Ok(Some(serde_json::json!({
            "status": "ok",
            "in_place": true,
            "reserve_mib": reserve_mib,
            "expert_cache_mib": report.resident_bytes >> 20,
            "freed_mib": report.freed_bytes >> 20,
            "added_mib": report.added_bytes >> 20,
            "segments_freed": report.segments_freed,
            "segments_added": report.segments_added,
            "stopped": report.stopped,
            "vram_free_mib": hip.free_bytes_now().map_or(0, |f| f >> 20),
            "seconds": began.elapsed().as_secs_f64(),
        })))
    }

    /// The adaptive pass (S08-R013, ADR 0021 stage 4), run at a request's start. Once `device.expert_adapt_every` device
    /// tokens have been stepped since the last pass, it swaps the hottest non-resident experts in for the coldest resident
    /// ones, ranked by the route totals, which decay by 7/8 at each due pass (the wgpu engine ranks cumulative counts). It runs before the request holds the handle; an
    /// empty count, an unplaced model or a due point not yet reached makes it a no-op.
    ///
    /// A failed pass may have copied some experts without updating their table entries (see `swap_pass`), so the model
    /// is unloaded, which drops its device state. The counts fold into the engine's totals, and the request's own `load`
    /// rebuilds the placement from the initial ranking. No further pass runs on this engine (`adapt_disabled`).
    fn adapt_expert_tier_if_due(&self) {
        let Some(every) = self.tier.adapt_every else {
            return;
        };
        if self.adapt_disabled.load(Ordering::Relaxed) {
            return;
        }
        // unloaded: nothing to adapt, and the due point waits for the next load
        let Some(loaded) = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        else {
            return;
        };
        let max = self
            .tier
            .adapt_max_swaps
            .unwrap_or(DEFAULT_EXPERT_ADAPT_MAX_SWAPS);
        let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = &mut *guard;
        if seq.adapt_tokens < every {
            return;
        }
        // the interval restarts whatever the outcome, so a refused or broken pass is not retried on every token
        seq.adapt_tokens = 0;
        // the totals decay at each due pass (ADR 0021 count decay), so a long history of one topic does not hold the
        // placement against the next; the pass ranks the decayed counts, and so does the saved profile
        let counts = {
            let mut t = self.routes.lock().unwrap_or_else(PoisonError::into_inner);
            for c in &mut t.counts {
                *c = *c / ADAPT_DECAY_DEN * ADAPT_DECAY_NUM
                    + *c % ADAPT_DECAY_DEN * ADAPT_DECAY_NUM / ADAPT_DECAY_DEN;
            }
            t.counts.clone()
        };
        if counts.is_empty() || !seq.model.hip().expert_placed() {
            return;
        }
        let began = std::time::Instant::now();
        let outcome = seq
            .model
            .hip()
            .sync()
            .map_err(|e| e.to_string())
            .and_then(|()| {
                seq.model
                    .expert_swap_pass(&counts, max)
                    .map_err(|e| e.to_string())
            });
        let took = began.elapsed();
        drop(guard);
        match outcome {
            Ok(swaps) => {
                self.expert_swaps.fetch_add(swaps as u64, Ordering::Relaxed);
                if swaps > 0 {
                    self.expert_pass_micros
                        .fetch_add(took.as_micros() as u64, Ordering::Relaxed);
                    tracing::info!(target: "strata::engine", swaps, seconds = took.as_secs_f64(), "expert tier adapted");
                }
            }
            Err(e) => {
                self.adapt_disabled.store(true, Ordering::Relaxed);
                tracing::error!(target: "strata::engine",
                    "expert tier pass failed; the model is reloaded and no further pass runs: {e}");
                // unloads (the counts fold and the profile saves, as on any unload); the request's load replans
                self.take_model("expert swap failed");
            }
        }
    }

    /// Whether the loaded model counts its routed experts on the device (S08-R013). `false` when unloaded.
    #[must_use]
    pub fn counting_enabled(&self) -> bool {
        self.loaded().is_ok_and(|l| {
            l.seq
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .model
                .hip()
                .route_counting()
        })
    }
}

impl Engine for HipEngine {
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
        self.model.lock().expect("model mutex").is_some()
    }

    /// `POST /v1/vram` (S08-R016): leave `reserve_mib` free on the card by moving routed experts between video memory and
    /// pinned host memory. A model placed per expert (ADR 0021) is resized in place ([`Self::resize_in_place`]); any other
    /// model is reloaded. The model is reloaded with the new expert budget (every layer on the device); the budget is
    /// the free memory with the model unloaded, minus the reserve, the non-expert weights and a 128 MiB allowance for
    /// the KV cache and scratch. An unloaded engine keeps the new budget for its next load.
    fn resize_expert_cache(&self, reserve_mib: u64) -> Result<serde_json::Value, String> {
        if let Some(done) = self.resize_in_place(reserve_mib)? {
            return Ok(done);
        }
        let _ = self.unload();
        let hip = Hip::open().map_err(|e| format!("VRAM: {e}"))?;
        let free = hip.info().free_bytes as u64;
        drop(hip);
        let set = GgufSet::open(&self.file).map_err(|e| format!("VRAM: {e}"))?;
        let (mut non_expert, mut expert) = (0u64, 0u64);
        for name in set.tensor_names() {
            let bytes = set.tensor_data(name).map_or(0, |d| d.len() as u64);
            if name.contains("_exps.") {
                expert += bytes;
            } else {
                non_expert += bytes;
            }
        }
        let budget = free
            .saturating_sub(reserve_mib << 20)
            .saturating_sub(non_expert)
            .saturating_sub(128 << 20)
            .min(expert);
        *self
            .expert_vram
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(budget);
        self.load().map_err(|e| format!("VRAM: {e}"))?;
        let hip = Hip::open().map_err(|e| format!("VRAM: {e}"))?;
        Ok(serde_json::json!({
            "status": "ok",
            "reserve_mib": reserve_mib,
            "expert_cache_mib": budget >> 20,
            "expert_cache_full_mib": expert >> 20,
            "vram_free_mib": hip.info().free_bytes >> 20,
        }))
    }

    fn load(&self) -> Result<(), EngineError> {
        if self.is_loaded() {
            return Ok(());
        }
        let _load =
            tracing::info_span!(target: "strata::load", "load", model = %self.name).entered();
        let began = std::time::Instant::now();
        let loaded = Loaded::open(
            &self.file,
            self.context,
            self.reserve_bytes,
            self.cap_bytes,
            *self
                .expert_vram
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            self.kv_resident,
            self.kv_format,
            self.rope,
            self.tier.counts(),
            self.tier.profile.clone(),
            self.tier.segment_mib,
        )
        .map_err(|e| EngineError::Failed(e.to_string()))?;
        tracing::info!(target: "strata::load", model = %self.name, device = "hip",
            seconds = (began.elapsed().as_secs_f64() * 1e3).round() / 1e3, "model loaded");
        *self
            .load_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(LoadInfo {
            arch: Arch::from_gguf(loaded.view)
                .map_or("unknown", Arch::name)
                .to_owned(),
            device: "hip",
            seconds: began.elapsed().as_secs_f64(),
            quant: crate::engine::dominant_quant(loaded.view),
            // the HIP layer split has no allocation retry
            oom_retries: None,
        });
        *self.model.lock().expect("model mutex") = Some(Arc::new(loaded));
        Ok(())
    }
    fn load_info(&self) -> Option<LoadInfo> {
        self.load_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn unload(&self) -> bool {
        self.snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        *self
            .load_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.take_model("unload")
    }

    fn slot_save(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let Ok(loaded) = self.loaded() else {
            return Err(SlotFail::Refused(
                "there is no session to save: the model is not loaded".into(),
            ));
        };
        let seq = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        if seq.history.is_empty() || seq.failed {
            return Err(SlotFail::Refused("there is no session to save yet".into()));
        }
        let bytes = seq
            .model
            .slot_bytes(&seq.model_id, &seq.history, &seq.last)
            .map_err(slot_fail)?;
        crate::slots::write_atomic(path, &bytes)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        Ok(SlotInfo {
            tokens: seq.history.len(),
            bytes: bytes.len() as u64,
        })
    }

    fn slot_restore(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let Ok(loaded) = self.loaded() else {
            return Err(SlotFail::Refused(
                "there is no session to restore into: the model is not loaded".into(),
            ));
        };
        let bytes = std::fs::read(path)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = &mut *guard;
        let id = seq.model_id.clone();
        match seq.model.load_slot(&id, &bytes) {
            Ok((ids, logits)) => {
                let tokens = ids.len();
                seq.history = ids;
                seq.last = logits;
                seq.failed = false;
                Ok(SlotInfo {
                    tokens,
                    bytes: bytes.len() as u64,
                })
            }
            Err(e) => {
                // a refused file leaves the state as it was; a device fault leaves it unknown
                if !matches!(e, strata_hip::HipError::Unsupported(_)) {
                    seq.failed = true;
                }
                Err(slot_fail(e))
            }
        }
    }

    fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    fn chat_template(&self) -> &ChatTemplate {
        &self.template
    }

    fn generate(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        // the expert tier's request-end work runs when this returns, on every path, after the generation's lock is gone
        let _end = RequestEnd(self);
        if req.ids.is_empty() {
            return Err(EngineError::Failed("the prompt has no tokens".into()));
        }
        if req.ids.len() >= self.context {
            return Err(EngineError::ContextFull {
                pos: req.ids.len(),
                max: self.context,
            });
        }
        // the adaptive pass is due at a request boundary only (ADR 0021 D7): before this request holds the handle
        self.adapt_expert_tier_if_due();
        self.load()?;
        let loaded = self.loaded()?;
        let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = &mut *guard;
        // the request holds the handle open until it returns, so an expert swap pass is refused while it runs (D7)
        let _scope = seq.model.hip().begin_request();
        // the expert counts of this request start from zero: an earlier request's (or a failed one's) are dropped
        let _ = seq.model.take_expert_stats();
        if seq.failed {
            seq.reset(); // an earlier failure left the state unknown: start over
        }
        let cancelled = || GenStats {
            completion_tokens: 0,
            cached_tokens: 0,
            draft_proposed: 0,
            draft_accepted: 0,
            steps: StepStats::default(),
            finish: Finish::Cancelled,
        };
        // Prefix reuse. The attention-only models keep the longest common prefix of the prompt with their history by
        // rolling the position back (always feeding the last prompt token: only a fed token has logits, S19-R101); a
        // saved session (a `strata_prefix` pin) may reach farther. The recurrent models cannot roll back: they continue
        // when the live history is a strict prefix of the prompt, and start over otherwise.
        let common = seq
            .history
            .iter()
            .zip(&req.ids)
            .take_while(|(a, b)| a == b)
            .count();
        // MTP drafting (S19-R116): only qwen4exp has a draft head; the head needs the residual of every prompt token
        // (S06-R015) and a reused prefix has none, so MTP turns prefix reuse off, as the CPU engine's MTP does.
        let mtp_set = if matches!(seq.model, LoadedModel::Qwen4(_)) && self.options.spec_draft > 0 {
            self.mtp_source(&loaded)?
        } else {
            None
        };
        let mut seed = None;
        let mut from_checkpoint = false;
        let reused = if mtp_set.is_some() {
            seq.reset();
            0
        } else if seq.model.is_dense() {
            let mut reused = common.min(req.ids.len() - 1);
            let saved = self
                .snapshots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .best(&req.ids);
            match saved {
                Some((len, checkpoint, bytes)) if len > reused => {
                    let id = seq.model_id.clone();
                    match seq.model.load_slot(&id, &bytes) {
                        Ok((_, stored)) => {
                            seq.history = req.ids[..len].to_vec();
                            reused = len;
                            from_checkpoint = checkpoint;
                            if len == req.ids.len() {
                                seed = Some(stored);
                            }
                        }
                        Err(e) => {
                            seq.failed = true;
                            return Err(map_step(e));
                        }
                    }
                }
                _ => match seq.model.truncate_to(reused) {
                    Ok(()) => seq.history.truncate(reused),
                    Err(_) => {
                        seq.reset();
                        reused = 0;
                    }
                },
            }
            reused
        } else if !seq.history.is_empty() && common == seq.history.len() && req.ids.len() > common {
            common // the live state already covers the prefix: feed only the rest
        } else {
            // the state cannot be rolled back: restore the longest saved session that is a prefix, else start over
            let saved = self
                .snapshots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .best(&req.ids);
            seq.reset();
            match saved {
                Some((len, checkpoint, bytes)) => {
                    let id = seq.model_id.clone();
                    match seq.model.load_slot(&id, &bytes) {
                        Ok((ids, stored)) => {
                            seq.history = ids;
                            from_checkpoint = checkpoint;
                            if len == req.ids.len() {
                                seed = Some(stored);
                            }
                            len
                        }
                        Err(e) => {
                            seq.failed = true;
                            return Err(map_step(e));
                        }
                    }
                }
                None => 0,
            }
        };
        req.prefill.start(req.ids.len(), reused);
        tracing::debug!(target: "strata::cache", reused_tokens = reused, prompt_tokens = req.ids.len(),
            "prefix / session decision");
        // child spans of the request span entered by the caller on this worker thread (S23-R008)
        let prefill_span = tracing::debug_span!(target: "strata::engine", "prefill",
            prompt_tokens = req.ids.len())
        .entered();
        let mut logits = seed.unwrap_or_default();
        let main_cpu = match mtp_set {
            Some(_) => {
                Some(Qwen4Exp::load(loaded.view).map_err(|e| EngineError::Failed(e.to_string()))?)
            }
            None => None,
        };
        let mut mtp_drafter = match (mtp_set, &main_cpu) {
            (Some(set), Some(main)) => {
                let mut d = MtpDrafter::load(set, main)
                    .map_err(|e| EngineError::Failed(e.to_string()))?
                    .with_options(MtpOptions {
                        adaptive: self.options.spec_adaptive,
                        tuning: self.options.mtp_tuning,
                        ..MtpOptions::default()
                    });
                if let Some(ids) = self.mtp_subset_ids(&loaded)? {
                    d = match MtpSubsetHead::from_model(main, &ids) {
                        Some(h) => d.with_subset_head(Arc::new(h)),
                        None => d.with_draft_vocab(&ids),
                    };
                }
                d.expect_prompt(&req.ids)
                    .map_err(|e| EngineError::Failed(e.to_string()))?;
                Some(d)
            }
            _ => None,
        };
        let mtp_active = mtp_drafter.is_some();
        // Chunked prefill: only a token whose logits are used goes through the full path (the prompt's last token, and
        // the token that ends a `strata_prefix` pin, whose slot file stores its logits). The rest are read without the
        // head (`prefill`), in pieces so a cancel is seen between them.
        let n = req.ids.len();
        let pin = req.pin.filter(|&p| req.checkpoint && p < n && p > reused);
        let mut at = reused;
        if let Some(d) = mtp_drafter.as_mut() {
            // the draft head sees every prompt token's residual stream: one token at a time with the residual
            for &t in &req.ids {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(cancelled());
                }
                let (l, r) = seq.step_residual(t).map_err(map_step)?;
                d.observe_residuals(&r);
                logits = l;
                req.progress.fetch_add(1, Ordering::Relaxed);
                at += 1;
                req.prefill.advance(at);
            }
        }
        while at < n {
            if cancel.load(Ordering::Relaxed) {
                return Ok(cancelled());
            }
            let needs_logits = |j: usize| j == n - 1 || pin == Some(j + 1);
            let end = (at..n).find(|&j| needs_logits(j)).unwrap_or(n - 1);
            let stop = end.min(at + PREFILL_PIECE);
            if stop > at {
                seq.prefill(&req.ids[at..stop]).map_err(map_step)?;
                req.progress
                    .fetch_add((stop - at) as u64, Ordering::Relaxed);
                req.prefill.advance(stop);
                at = stop;
                continue;
            }
            logits = seq.step(req.ids[at]).map_err(map_step)?;
            at += 1;
            // a `strata_prefix` pin inside the prompt: save the sequence at that length so a later request that shares
            // the prefix can restore it instead of reading it again (S10-R011)
            if pin == Some(at)
                && let Ok(bytes) = seq.model.slot_bytes(&seq.model_id, &seq.history, &logits)
            {
                self.snapshots
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(req.ids[..at].to_vec(), bytes, true);
            }
            req.progress.fetch_add(1, Ordering::Relaxed);
            req.prefill.advance(at);
        }
        seq.last.clone_from(&logits);
        // The state at the prompt's end is a saved session too (S19-R105): an identical repeat or a shorter follow-up
        // reuses it. `logits` is empty only when nothing was fed (a restored session covering the whole prompt).
        if !seq.model.is_dense()
            && req.checkpoint
            && !logits.is_empty()
            && let Ok(bytes) = seq.model.slot_bytes(&seq.model_id, &seq.history, &logits)
        {
            self.snapshots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(req.ids.clone(), bytes, false);
        }
        // Lookup drafts (S19-R115/R116): a verify window rolls back by truncation (attention-only models) or by a state
        // snapshot (the recurrent two: correctness, not speed).
        drop(prefill_span);
        let _decode_span =
            tracing::debug_span!(target: "strata::engine", "decode", max_new = req.max_new)
                .entered();
        let max_draft = self.options.spec_draft;
        let _ = mtp_active;
        let sampling = SamplerParams {
            gumbel: self.options.gumbel,
            ..req.sampling
        };
        let params = DecodeParams {
            sampling: &sampling,
            stop: &self.stop,
            max_new: req.max_new,
            max_draft,
            accept: DraftAccept::Exact,
        };
        let mut lookup = CountedDrafter::new(max_draft);
        let drafter: &mut dyn Drafter = match mtp_drafter.as_mut() {
            Some(d) => d,
            None => &mut lookup,
        };
        let mut run = Run { seq, err: None };
        let mut steps = StepStats {
            reused_checkpoint: Some(if from_checkpoint { reused as u64 } else { 0 }),
            ..StepStats::default()
        };
        let res = decode(
            &mut Timed::new(&mut run, &mut steps),
            drafter,
            &req.ids,
            logits,
            &params,
            &|| cancel.load(Ordering::Relaxed),
            &mut |id| {
                on_token(id);
                req.progress.fetch_add(1, Ordering::Relaxed);
            },
        );
        let (produced, ending) = match res {
            Ok(v) => v,
            Err(DecodeError::Model(m)) => {
                return Err(run.err.map_or_else(
                    || EngineError::Failed(m.to_string()),
                    |e| match e {
                        strata_hip::HipError::Invalid(msg) if msg.contains("context") => {
                            EngineError::ContextFull {
                                pos: run.seq.model.position(),
                                max: self.context,
                            }
                        }
                        other => map_step(other),
                    },
                ));
            }
            Err(DecodeError::Sampler(s)) => return Err(EngineError::Failed(s.to_string())),
        };
        if let Some(e) = run.err.take() {
            run.seq.failed = true; // a rollback failed after the last window
            return Err(map_step(e));
        }
        // keep the recurrent models' new state as a saved session: the next request of the same chat restores it
        let seq = run.seq;
        if !seq.model.is_dense()
            && req.checkpoint
            && !seq.failed
            && let Ok(bytes) = seq.model.slot_bytes(&seq.model_id, &seq.history, &seq.last)
        {
            self.snapshots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(seq.history.clone(), bytes, false);
        }
        let mtp_stats = mtp_drafter.as_ref().map(MtpDrafter::stats);
        steps.layers_on_device = Some(seq.model.device_layers() as u64);
        if let Some(e) = seq.model.take_expert_stats() {
            steps.expert_cache_hits = Some(e.hits);
            steps.expert_cache_misses = Some(e.misses);
            steps.expert_cache_read_bytes = Some(e.read_bytes);
            // derived from the placement (S23-R018): no `last_hit_rate` is published from them. Per-expert placement
            // (ADR 0021 D9) counts the routed uses on the device, so its rate is measured and is published.
            steps.expert_counts_derived = !seq.model.hip().expert_placed();
        }
        let usage = seq.model.kv_usage();
        steps.kv_device_bytes = usage.device;
        steps.kv_host_bytes = usage.host;
        steps.drafter = (max_draft > 0).then_some(if mtp_drafter.is_some() {
            "mtp"
        } else {
            "lookup"
        });
        Ok(GenStats {
            completion_tokens: produced,
            cached_tokens: reused,
            draft_proposed: mtp_stats.map_or(lookup.proposed, |s| s.proposed),
            draft_accepted: mtp_stats.map_or(lookup.accepted, |s| s.accepted),
            steps,
            finish: match ending {
                Ending::Length => Finish::Length,
                Ending::Stop => Finish::Stop,
                Ending::Cancelled => Finish::Cancelled,
            },
        })
    }
}

/// The decode loop's view of the sequence: one token per step, a window as a run of steps. A device error is kept in
/// `err` (the loop only sees a model error), and `generate` returns the device error itself.
struct Run<'a> {
    seq: &'a mut Seq,
    err: Option<strata_hip::HipError>,
}

impl Run<'_> {
    fn fail(&mut self, e: strata_hip::HipError) -> ModelError {
        self.err = Some(e);
        ModelError::Unsupported("the device step failed".into())
    }
}

/// A verify window's starting point: a position where a rollback is a cache truncation, or the recurrent model's own
/// state snapshot, where there is nothing to truncate.
enum RunCheckpoint {
    /// The attention-only models: `truncate_to` this position.
    Position(usize),
    /// A recurrent model: its slot bytes at the checkpoint (`None` when they could not be taken, which fails the
    /// request on the restore).
    Snapshot(Option<Vec<u8>>),
}

impl Decoder for Run<'_> {
    type Checkpoint = RunCheckpoint;

    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        self.seq.model.take_phase_secs()
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if self.err.is_some() {
            return Err(ModelError::Unsupported(
                "an earlier device step failed".into(),
            ));
        }
        let mut last = None;
        for &t in tokens {
            match self.seq.step(t) {
                Ok(l) => last = Some(l),
                Err(e) => return Err(self.fail(e)),
            }
        }
        let logits = last.ok_or_else(|| ModelError::Unsupported("no token to feed".into()))?;
        self.seq.last.clone_from(&logits);
        Ok(logits)
    }

    /// A verify window: the logits after **every** token, row after row. The head runs per token on this backend
    /// (the CPU tail's or the device's own), so a window is a run of steps that keeps every row: correctness, not a
    /// batched-matmul speed claim.
    fn feed_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if self.err.is_some() {
            return Err(ModelError::Unsupported(
                "an earlier device step failed".into(),
            ));
        }
        let mut rows = Vec::new();
        for &t in tokens {
            match self.seq.step(t) {
                Ok(l) => {
                    rows.extend_from_slice(&l);
                    self.seq.last = l;
                }
                Err(e) => return Err(self.fail(e)),
            }
        }
        Ok(rows)
    }

    /// The MTP head's input: a qwen4exp sequence returns the residual stream of every token it feeds.
    fn feed_traced(
        &mut self,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        if self.err.is_some() {
            return Err(ModelError::Unsupported(
                "an earlier device step failed".into(),
            ));
        }
        if !matches!(self.seq.model, LoadedModel::Qwen4(_)) {
            let logits = if all_rows {
                self.feed_all(tokens)?
            } else {
                self.feed(tokens)?
            };
            return Ok((logits, None));
        }
        let (mut rows, mut residuals, mut last) = (Vec::new(), Vec::new(), Vec::new());
        for &t in tokens {
            match self.seq.step_residual(t) {
                Ok((l, r)) => {
                    if all_rows {
                        rows.extend_from_slice(&l);
                    }
                    residuals.extend_from_slice(&r);
                    last = l;
                }
                Err(e) => return Err(self.fail(e)),
            }
        }
        self.seq.last.clone_from(&last);
        Ok((if all_rows { rows } else { last }, Some(residuals)))
    }

    fn checkpoint(&self) -> RunCheckpoint {
        if self.seq.model.is_dense() {
            RunCheckpoint::Position(self.seq.history.len())
        } else {
            RunCheckpoint::Snapshot(
                self.seq
                    .model
                    .slot_bytes(&self.seq.model_id, &self.seq.history, &self.seq.last)
                    .ok(),
            )
        }
    }

    fn restore(&mut self, ck: &RunCheckpoint) {
        match ck {
            RunCheckpoint::Position(n) => match self.seq.model.truncate_to(*n) {
                Ok(()) => self.seq.history.truncate(*n),
                Err(e) => self.err = Some(e),
            },
            RunCheckpoint::Snapshot(Some(bytes)) => {
                let id = self.seq.model_id.clone();
                match self.seq.model.load_slot(&id, bytes) {
                    Ok((ids, logits)) => {
                        self.seq.history = ids;
                        self.seq.last = logits;
                    }
                    Err(e) => self.err = Some(e),
                }
            }
            RunCheckpoint::Snapshot(None) => {
                self.err = Some(strata_hip::HipError::Unsupported(
                    "a recurrent model could not snapshot its state for the draft rollback".into(),
                ));
            }
        }
    }
}

/// The cold-start profile of the adaptive tier (ADR 0021 stage 4): every expert of every layer, ranked expert by expert
/// (expert 0 of every layer, then expert 1 of every layer, ...), so the planner's prefix gives every layer the same number
/// of slots (plus one for the first layers). A swap reuses a slot of its own layer, so a layer with no slot can never
/// gain one: the layer-major ranking, which fills whole layers first, left the adaptive tier able to adapt only the layer
/// at the boundary (measured on Qwen3-30B-A3B Q4_K_M: 39 swaps in twelve requests, hit rate 42.5% against 41.7% per
/// tensor and 54.7% for a learned profile). The dimensions are the file's `<architecture>.block_count` and
/// `<architecture>.expert_count`; the loader checks them against the model again, so a file whose keys disagree is
/// refused at load and not run with a wrong placement.
fn cold_start_profile(set: &GgufSet) -> Result<strata_engine::expert_plan::Profile, HipLoadError> {
    let arch = set
        .get_str("general.architecture")
        .ok_or_else(|| HipLoadError::Failed("general.architecture is missing".into()))?;
    let key = |k: &str| {
        set.get_u64(&format!("{arch}.{k}")).ok_or_else(|| {
            HipLoadError::Failed(format!(
                "{arch}.{k} is missing: the adaptive tier needs the layer and expert counts"
            ))
        })
    };
    let (n_layers, n_expert) = (key("block_count")?, key("expert_count")?);
    if u16::try_from(n_layers).is_err() || u16::try_from(n_expert).is_err() {
        return Err(HipLoadError::Unsupported(format!(
            "{n_layers} layers of {n_expert} experts: the profile's (layer, expert) ids are 16-bit"
        )));
    }
    let ranked = (0..n_expert as u16)
        .flat_map(|e| (0..n_layers as u16).map(move |l| (l, e)))
        .collect();
    Ok(strata_engine::expert_plan::Profile {
        n_layers: n_layers as u32,
        n_expert: n_expert as u32,
        slots: 0,
        ranked,
    })
}

/// A slot error as a failure: a foreign or damaged file or one longer than the context is a refusal (400), anything
/// else a failure (500).
fn slot_fail(e: strata_hip::HipError) -> SlotFail {
    match e {
        strata_hip::HipError::Unsupported(m) | strata_hip::HipError::Invalid(m) => {
            SlotFail::Refused(m)
        }
        other => SlotFail::Failed(other.to_string()),
    }
}

fn map_step(e: strata_hip::HipError) -> EngineError {
    EngineError::Failed(e.to_string())
}
