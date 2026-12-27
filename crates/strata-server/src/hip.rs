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
use strata_engine::model::SeqState;
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::{MtpSubsetHead, MtpTuning};
use strata_engine::seq_lm::SeqLm;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;
use strata_hip::bailing::HipBailing;
use strata_hip::deepseek2::HipDeepseek2;
use strata_hip::gemma4::HipGemma4;
use strata_hip::gptoss::HipGptOss;
use strata_hip::granite::HipGranite;
use strata_hip::lfm2::HipLfm2;
use strata_hip::model4::HipQwen4;
use strata_hip::model35::HipQwen35;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::nemotron::HipNemotron;
use strata_hip::{ExpertStats, Hip};
use strata_template::ChatTemplate;
use strata_tok::{SpecialTokens, Tokenizer};

use crate::device_seq::{
    DeviceSeq, MtpSource, RequestCtx, SNAPSHOT_ENTRIES, SlotEncoder, check_request, run_request,
    snapshot_budget,
};
use crate::engine::{Engine, EngineError, GenRequest, GenStats, LoadInfo, SlotFail, SlotInfo};
use crate::slots::vocab_rows;
use crate::spec_support::SnapshotCache;
use crate::vram_governor::{self, Settle};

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
    /// `qwen3moe`, `qwen2moe` or `mixtral`.
    Moe(HipMoe<'static>),
    /// `qwen35moe`.
    Qwen35(HipQwen35<'static>),
    /// `qwen4exp`.
    Qwen4(HipQwen4<'static>),
    /// `deepseek2` or `deepseek32` (matrices on the device, attention core and routing on the host, ADR 0025).
    Deepseek2(HipDeepseek2<'static>),
    /// `gpt-oss` (matrices on the device, attention core, routing and activation on the host, ADR 0025).
    GptOss(HipGptOss<'static>),
    /// `lfm2moe`: the whole model on the device, fast mode only (ADR 0035).
    Lfm2(HipLfm2<'static>),
    /// `granitehybrid`: the whole model on the device, fast mode only (ADR 0035).
    Granite(HipGranite<'static>),
    /// `bailingmoe3`: the whole model on the device, fast mode only (ADR 0035).
    Bailing(HipBailing<'static>),
    /// `nemotron_h_moe`: the whole model on the device, fast mode only (ADR 0035; needs a card with room for the whole file).
    Nemotron(HipNemotron<'static>),
    /// `gemma4`: the whole model on the device, fast mode only (ADR 0035; synthetic-tested, a real file needs a card with room for it).
    Gemma4(HipGemma4<'static>),
}

/// Whether the HIP engine runs this architecture; the error names those it does run.
pub(crate) fn check_arch(arch: Arch) -> Result<(), String> {
    if !matches!(
        arch,
        Arch::Qwen35Moe
            | Arch::Qwen35
            | Arch::Qwen4Exp
            | Arch::Deepseek2
            | Arch::Deepseek32
            | Arch::GptOss
            | Arch::Lfm2Moe
            | Arch::Granitehybrid
            | Arch::Bailingmoe3
            | Arch::NemotronHMoe
            | Arch::Gemma4
    ) && MoeFamily::from_arch(arch).is_none()
    {
        return Err(format!(
            "the HIP engine runs qwen3moe, qwen3, qwen2moe, mixtral, qwen35moe, qwen35, qwen4exp, deepseek2, deepseek32, gpt-oss, lfm2moe, granitehybrid, bailingmoe3, nemotron_h_moe and gemma4, not {}",
            arch.name()
        ));
    }
    Ok(())
}

/// Runs one expression on whichever model is loaded (every variant has the method). The match has no wildcard arm, so
/// a new variant is a compile error here.
macro_rules! each_model {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            LoadedModel::Moe($m) => $body,
            LoadedModel::Qwen35($m) => $body,
            LoadedModel::Qwen4($m) => $body,
            LoadedModel::Deepseek2($m) => $body,
            LoadedModel::GptOss($m) => $body,
            LoadedModel::Lfm2($m) => $body,
            LoadedModel::Granite($m) => $body,
            LoadedModel::Bailing($m) => $body,
            LoadedModel::Nemotron($m) => $body,
            LoadedModel::Gemma4($m) => $body,
        }
    };
}

impl LoadedModel {
    /// The KV bytes the sequence holds now, by place (S23-R018). Every family reports both places (the recurrent two
    /// count their attention layers only).
    fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        each_model!(self, m => m.kv_usage())
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>, strata_hip::HipError> {
        each_model!(self, m => m.forward(token))
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), strata_hip::HipError> {
        each_model!(self, m => m.prefill(tokens))
    }
    /// The logits after every token, row after row. `qwen4exp` takes the token-batched window (grouped experts for
    /// n > 1); the other families fall back to the per-token path.
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, strata_hip::HipError> {
        match self {
            LoadedModel::Qwen4(m) => m.window(tokens),
            // a folded dense qwen35 with rewind points: one batched step with the logits of every row
            LoadedModel::Qwen35(m) if m.window_armed() => m.window_rows(tokens).map(|(l, _)| l),
            _ => {
                let mut rows = Vec::new();
                for &t in tokens {
                    rows.extend(self.forward(t)?);
                }
                Ok(rows)
            }
        }
    }
    fn reset(&mut self) -> Result<(), strata_hip::HipError> {
        // the two GDN families zero device state with fallible launches; the others' resets are host-side bookkeeping
        match self {
            LoadedModel::Qwen35(m) => m.reset(),
            LoadedModel::Qwen4(m) => m.reset(),
            LoadedModel::Moe(m) => {
                m.reset();
                Ok(())
            }
            LoadedModel::Deepseek2(m) => {
                m.reset();
                Ok(())
            }
            LoadedModel::GptOss(m) => {
                m.reset();
                Ok(())
            }
            LoadedModel::Lfm2(m) => {
                m.reset();
                Ok(())
            }
            LoadedModel::Granite(m) => {
                m.reset();
                Ok(())
            }
            LoadedModel::Bailing(m) => {
                m.reset();
                Ok(())
            }
            LoadedModel::Nemotron(m) => {
                m.reset();
                Ok(())
            }
            LoadedModel::Gemma4(m) => {
                m.reset();
                Ok(())
            }
        }
    }
    fn position(&self) -> usize {
        each_model!(self, m => m.position())
    }
    fn device_layers(&self) -> usize {
        each_model!(self, m => m.device_layers())
    }
    /// The per-token phase split since the last call (S23-R010), for every HIP family. Each device run ends at a readback
    /// (a sync), so the host timer sees the device work. `qwen4exp` interleaves CPU layers with device layers (a
    /// readback and an upload per CPU layer); its model times each run between those syncs, so the device work before a
    /// CPU layer is charged to `layers_device`, not to the CPU phase.
    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        match self {
            Self::Moe(m) => Some(m.take_phase_secs()),
            Self::Qwen35(m) => Some(m.take_phase_secs()),
            Self::Qwen4(m) => Some(m.take_phase_secs()),
            Self::Deepseek2(_)
            | Self::GptOss(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_)
            | Self::Nemotron(_)
            | Self::Gemma4(_) => None,
        }
    }
    /// The routed-expert counts since the last call (S23-R018): `None` without an expert budget (`--expert-cache-mib`).
    fn take_expert_stats(&mut self) -> Option<ExpertStats> {
        match self {
            Self::Moe(m) => m.take_expert_stats(),
            Self::Qwen35(m) => m.take_expert_stats(),
            Self::Qwen4(m) => m.take_expert_stats(),
            Self::Deepseek2(_)
            | Self::GptOss(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_)
            | Self::Nemotron(_)
            | Self::Gemma4(_) => None,
        }
    }
    fn total_layers(&self) -> usize {
        each_model!(self, m => m.total_layers())
    }
    fn hip(&self) -> &Hip {
        each_model!(self, m => m.hip())
    }
    /// `(zeroed, seen)` expert channels of `STRATA_EMU_UP_TAU` since the last call (`qwen4exp` with the switch on).
    fn qwen4_emu_counts(&self) -> Option<Result<(u64, u64), strata_hip::HipError>> {
        match self {
            Self::Qwen4(m) if m.emu_up_tau_active() => Some(m.hip().take_up_mask_counts()),
            _ => None,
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
    /// The prompt's residual rows, in chunks (`qwen4exp` only).
    fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, strata_hip::HipError> {
        match self {
            Self::Qwen4(m) => m.prefill_residual(tokens),
            _ => Err(strata_hip::HipError::Unsupported(
                "only qwen4exp has a residual stream".into(),
            )),
        }
    }
    /// A verify window with the residual stream of every token (`qwen4exp` only).
    fn window_residual(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>), strata_hip::HipError> {
        match self {
            Self::Qwen4(m) => m.window_residual(tokens),
            _ => Err(strata_hip::HipError::Unsupported(
                "only qwen4exp has a residual stream for the MTP draft head".into(),
            )),
        }
    }
    /// Takes a device-side rollback point (`qwen4exp` with every layer on the device); `false` when there is none.
    fn device_mark(&self) -> bool {
        match self {
            Self::Qwen4(m) if m.can_mark() => m.mark().is_ok(),
            // the rewind points are written by the window itself: nothing to copy now
            Self::Qwen35(m) => m.window_armed(),
            _ => false,
        }
    }
    /// Returns to the last device rollback point.
    fn device_rollback(&mut self) -> Result<(), strata_hip::HipError> {
        match self {
            Self::Qwen4(m) => m.rollback(),
            Self::Qwen35(m) => m.rewind_window(0),
            _ => Err(strata_hip::HipError::Unsupported(
                "this architecture has no device rollback point".into(),
            )),
        }
    }
    /// Whether this is one of the attention-only models: position rollback and slot files exist for them.
    fn is_dense(&self) -> bool {
        matches!(self, Self::Moe(_) | Self::Deepseek2(_) | Self::GptOss(_))
    }
    /// Rolls the sequence back to `n` cells (attention-only models).
    fn truncate_to(&mut self, n: usize) -> Result<(), strata_hip::HipError> {
        match self {
            Self::Moe(m) => m.truncate_to(n),
            Self::Deepseek2(m) => m.truncate_to(n),
            Self::GptOss(m) => m.truncate_to(n),
            _ => Err(strata_hip::HipError::Unsupported(
                "this architecture has recurrent state that cannot be rolled back".into(),
            )),
        }
    }
    /// The sequence as slot bytes: the device state read back now, the CPU tail taken as it is; the returned closure
    /// encodes them (the copies and the checksum) and may run on another thread (S19-R125).
    fn slot_encoder(
        &self,
        id: &str,
        ids: &[u32],
        logits: &[f32],
    ) -> Result<SlotEncoder, strata_hip::HipError> {
        let at = (id, ids, logits);
        Ok(match self {
            Self::Moe(m) => defer(
                at,
                m.slot_state()?,
                match m.family() {
                    MoeFamily::Qwen3 => Slot::encode_qwen3,
                    MoeFamily::Qwen2 => Slot::encode_qwen2,
                    MoeFamily::Mixtral => Slot::encode_mixtral,
                },
            ),
            Self::Qwen35(m) => defer(at, m.slot_state()?, Slot::encode_qwen35),
            Self::Qwen4(m) => defer(at, m.slot_state()?, Slot::encode_qwen4),
            Self::Deepseek2(m) => defer(at, m.slot_state()?, Slot::encode_deepseek2),
            Self::GptOss(m) => defer(at, m.slot_state()?, Slot::encode_gptoss),
            Self::Lfm2(m) => defer(at, m.slot_state()?, Slot::encode_lfm2),
            Self::Nemotron(m) => defer(at, m.slot_state()?, Slot::encode_nemotron_h),
            Self::Gemma4(m) => defer(at, m.slot_state()?, Slot::encode_gemma4),
            Self::Bailing(m) => defer(at, m.slot_state()?, Slot::encode_bailingmoe3),
            Self::Granite(m) => defer(at, m.slot_state()?, Slot::encode_granitehybrid),
        })
    }

    /// [`Self::slot_encoder`] run at once.
    fn slot_bytes(
        &self,
        id: &str,
        ids: &[u32],
        logits: &[f32],
    ) -> Result<Vec<u8>, strata_hip::HipError> {
        Ok(self.slot_encoder(id, ids, logits)?())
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
            // shape-only MoE states keep their model-free binders (the CPU models have differing layer lists)
            Self::Moe(m) => {
                let (nkv, hd) = m.kv_shape();
                let st = match m.family() {
                    MoeFamily::Qwen3 => slot.into_qwen3_shape(n, hd, nkv),
                    MoeFamily::Qwen2 => slot.into_qwen2_shape(n, hd, nkv),
                    MoeFamily::Mixtral => slot.into_mixtral_shape(n, hd, nkv),
                }
                .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            // qwen4exp's state is SeqState4 rather than SeqState
            Self::Qwen4(m) => {
                let st = slot
                    .into_qwen4(m.cpu())
                    .map_err(|e| Unsupported(e.to_string()))?;
                m.install_slot_state(st)?;
            }
            Self::Qwen35(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
            Self::Deepseek2(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
            Self::GptOss(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
            Self::Lfm2(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
            Self::Gemma4(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
            Self::Nemotron(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
            Self::Bailing(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
            Self::Granite(m) => m.install_slot_state(slot_seq(m.cpu(), slot)?)?,
        }
        Ok((ids, logits))
    }
    /// The routed-expert counts since the last call (S08-R013); `None` when the model counts nothing.
    fn take_route_counts(&self) -> Result<Option<Vec<u64>>, strata_hip::HipError> {
        match self {
            Self::Moe(m) => m.take_route_counts(),
            Self::Qwen35(m) => m.take_route_counts(),
            Self::Qwen4(m) => m.take_route_counts(),
            Self::Deepseek2(_)
            | Self::GptOss(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_)
            | Self::Nemotron(_)
            | Self::Gemma4(_) => Ok(None),
        }
    }
    /// One adaptive swap pass on the model's per-expert placement (ADR 0021 stage 3/4): the number of swaps made.
    fn expert_swap_pass(
        &mut self,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<usize, strata_hip::HipError> {
        // S19-R155: the pass's allocations are planned, not late
        self.hip().declare(true);
        let swaps = match self {
            Self::Moe(m) => m.expert_swap_pass(counts, max_swaps).map(|r| r.swaps.len()),
            Self::Qwen35(m) => m.expert_swap_pass(counts, max_swaps).map(|r| r.swaps.len()),
            Self::Qwen4(m) => m.expert_swap_pass(counts, max_swaps).map(|r| r.swaps.len()),
            Self::Deepseek2(_)
            | Self::GptOss(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_)
            | Self::Nemotron(_)
            | Self::Gemma4(_) => Ok(0),
        };
        self.hip().declare(false);
        swaps
    }
    /// One in-place expert resize (ADR 0021 stage 5): a shrink frees at least `bytes` of the coldest segments, a grow adds
    /// segments within `bytes` of video memory.
    fn expert_resize(
        &mut self,
        counts: &[u64],
        bytes: u64,
        grow: bool,
    ) -> Result<strata_hip::expert_place::ResizeReport, strata_hip::HipError> {
        // S19-R155: the resize's segments and tables are the governor's planned bytes, not late ones
        self.hip().declare(true);
        let out = match (&mut *self, grow) {
            (Self::Moe(m), false) => m.expert_shrink_pass(counts, bytes),
            (Self::Moe(m), true) => m.expert_grow_pass(counts, bytes),
            (Self::Qwen35(m), false) => m.expert_shrink_pass(counts, bytes),
            (Self::Qwen35(m), true) => m.expert_grow_pass(counts, bytes),
            (Self::Qwen4(m), false) => m.expert_shrink_pass(counts, bytes),
            (Self::Qwen4(m), true) => m.expert_grow_pass(counts, bytes),
            (
                Self::Deepseek2(_)
                | Self::GptOss(_)
                | Self::Lfm2(_)
                | Self::Granite(_)
                | Self::Bailing(_)
                | Self::Nemotron(_)
                | Self::Gemma4(_),
                _,
            ) => Err(strata_hip::HipError::Unsupported(
                "this architecture has no per-expert device placement (ADR 0025)".into(),
            )),
        };
        self.hip().declare(false);
        out
    }
    /// The profile's expert slots of the model's placement (S08-R013); zero unless it counts.
    fn expert_slots(&self) -> u64 {
        match self {
            Self::Moe(m) => m.expert_slots(),
            Self::Qwen35(m) => m.expert_slots(),
            Self::Qwen4(m) => m.expert_slots(),
            Self::Deepseek2(_)
            | Self::GptOss(_)
            | Self::Lfm2(_)
            | Self::Granite(_)
            | Self::Bailing(_)
            | Self::Nemotron(_)
            | Self::Gemma4(_) => 0,
        }
    }
    fn arch(&self) -> &'static str {
        match self {
            Self::Moe(m) => m.family().name(),
            Self::Qwen35(_) => "qwen35moe",
            Self::Qwen4(_) => "qwen4exp",
            Self::GptOss(_) => "gpt-oss",
            Self::Lfm2(_) => "lfm2moe",
            Self::Granite(_) => "granitehybrid",
            Self::Bailing(_) => "bailingmoe3",
            Self::Nemotron(_) => "nemotron_h_moe",
            Self::Gemma4(_) => "gemma4",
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
    /// The last row is still on the device (a `step_top`, S05-R014): `last` is stale until `settle_last`. Every pass
    /// settles it first (the device buffer is reused), and `last()` reads as empty meanwhile, never as an old row.
    last_on_device: bool,
    /// `step_top` may run (S05-R014): set per request from [`HipOptions::no_device_topk`].
    device_topk: bool,
    /// An earlier step failed: the sequence state is unknown, the next request starts over.
    failed: bool,
    /// The file's model id, for slot files.
    model_id: String,
    /// The context length, for the "context is full" mapping of a device error.
    context: usize,
    /// The mapping as `'static` for the CPU-side draft head; valid while the owning `Loaded` lives.
    view: &'static GgufSet,
    /// Device tokens stepped since the last adaptive expert-tier pass (`device.expert_adapt_every`, S08-R013). Not reset
    /// by [`Seq::reset`]: the interval counts tokens, not requests' prefixes, as the wgpu engine's counter does.
    adapt_tokens: u64,
    /// The history length at the last device rollback point ([`DeviceSeq::device_mark`]).
    mark_len: std::cell::Cell<usize>,
    /// Past this sequence length the MTP draft head is not asked for drafts (`STRATA_QWEN35_MTP_DEPTH`, 0 = no cutoff): deep in
    /// the context a step is bound by reading the KV cache, and the draft passes plus the multi-row verify add reads without
    /// shortening it (the PrismML fork's `n_depth_max`).
    mtp_depth_max: usize,
    /// The in-request VRAM guard of a governed request (ADR 0056 G4, S19-R159); `None` outside one.
    guard: Option<PassGuard>,
}

/// The in-request VRAM guard (ADR 0056 G4, S19-R159): the reserve and the expert counts at the request's start, the check
/// interval, and what the emergency shrinks of this request did.
struct PassGuard {
    reserve: u64,
    counts: Vec<u64>,
    every: Duration,
    last: Option<Instant>,
    shrinks: u32,
    freed: u64,
    resident: Option<u64>,
}

/// The adaptive-pass ticks: `n` tokens, except a `qwen4exp` prompt counts zero (ADR 0051 step 2).
fn adapt_ticks(qwen4_prompt: bool, n: usize) -> u64 {
    if qwen4_prompt { 0 } else { n as u64 }
}

/// Applies a model operation's outcome: success appends the fed tokens and ticks, failure only marks the sequence failed.
fn record<T>(
    out: Result<T, strata_hip::HipError>,
    history: &mut Vec<u32>,
    adapt_tokens: &mut u64,
    failed: &mut bool,
    fed: &[u32],
    ticks: u64,
) -> Result<T, strata_hip::HipError> {
    let value = out.inspect_err(|_| *failed = true)?;
    history.extend_from_slice(fed);
    *adapt_tokens += ticks;
    Ok(value)
}

impl Seq {
    /// The guard at the start of a pass (S19-R159): at most every `every`, reads the card; below the reserve it waits for
    /// the device and frees the coldest resident experts covering the shortfall, so the pass runs on the smaller placement.
    /// A failed shrink marks the sequence failed.
    /// Reads the row a `step_top` left on the device into `last` (S05-R014), before anything reuses the buffer.
    fn settle_last(&mut self) -> Result<(), strata_hip::HipError> {
        if !self.last_on_device {
            return Ok(());
        }
        let LoadedModel::Qwen4(m) = &self.model else {
            self.last_on_device = false;
            return Ok(());
        };
        let row = m.last_logits()?;
        self.last = row;
        self.last_on_device = false;
        Ok(())
    }

    fn guard_pass(&mut self) -> Result<(), strata_hip::HipError> {
        self.settle_last()?;
        let Some(g) = self.guard.as_mut() else {
            return Ok(());
        };
        if g.last.is_some_and(|t| t.elapsed() < g.every) {
            return Ok(());
        }
        g.last = Some(Instant::now());
        if !self.model.hip().expert_placed() {
            return Ok(());
        }
        let free = self.model.hip().free_bytes_now()? as u64;
        if free >= g.reserve {
            return Ok(());
        }
        let need = g.reserve - free;
        let began = Instant::now();
        let out = self.model.hip().sync().and_then(|()| {
            self.model.hip().allow_resize_in_request(true);
            let r = self.model.expert_resize(&g.counts, need, false);
            self.model.hip().allow_resize_in_request(false);
            r
        });
        match out {
            // nothing left to free (every expert already off the card): the shortfall is not ours to cover
            Ok(r) if r.freed_bytes == 0 => Ok(()),
            Ok(r) => {
                g.shrinks += 1;
                g.freed += r.freed_bytes;
                g.resident = Some(r.resident_bytes);
                tracing::warn!(target: "strata::device", free_mib = free >> 20, need_mib = need >> 20,
                    freed_mib = r.freed_bytes >> 20, resident_mib = r.resident_bytes >> 20,
                    ms = began.elapsed().as_millis(), "emergency expert shrink");
                Ok(())
            }
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    fn record<T>(
        &mut self,
        out: Result<T, strata_hip::HipError>,
        fed: &[u32],
        ticks: u64,
    ) -> Result<T, strata_hip::HipError> {
        record(
            out,
            &mut self.history,
            &mut self.adapt_tokens,
            &mut self.failed,
            fed,
            ticks,
        )
    }
}

/// Binds a decoded slot to a CPU model through [`SeqLm::slot_decode`], mapping a mismatch to the engine's error.
fn slot_seq<M: SeqLm + ?Sized>(cpu: &M, slot: Slot) -> Result<SeqState, strata_hip::HipError> {
    cpu.slot_decode(slot)
        .map_err(|e| strata_hip::HipError::Unsupported(e.to_string()))
}

/// A state read back and the encoder that turns it into slot bytes, as one closure that owns its inputs (S19-R125).
fn defer<S: Send + 'static>(
    (id, ids, logits): (&str, &[u32], &[f32]),
    st: S,
    enc: fn(&str, &[u32], &S, &[f32]) -> Vec<u8>,
) -> SlotEncoder {
    let (id, ids, logits) = (id.to_owned(), ids.to_vec(), logits.to_vec());
    Box::new(move || enc(&id, &ids, &st, &logits))
}

impl DeviceSeq for Seq {
    type Error = strata_hip::HipError;

    fn engine_error(&self, e: strata_hip::HipError) -> EngineError {
        match e {
            strata_hip::HipError::Invalid(msg) if msg.contains("context") => {
                EngineError::ContextFull {
                    pos: self.model.position(),
                    max: self.context,
                }
            }
            other => EngineError::Failed(other.to_string()),
        }
    }

    fn unsupported(msg: &str) -> strata_hip::HipError {
        strata_hip::HipError::Unsupported(msg.into())
    }

    /// One token through the model; the sequence is marked failed on an error.
    fn step(&mut self, token: u32) -> Result<Vec<f32>, strata_hip::HipError> {
        self.guard_pass()?;
        let out = self.model.forward(token);
        self.record(out, &[token], 1)
    }

    /// Reads `tokens` without logits; the sequence is marked failed on an error.
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), strata_hip::HipError> {
        self.guard_pass()?;
        let ticks = adapt_ticks(matches!(self.model, LoadedModel::Qwen4(_)), tokens.len());
        let out = self.model.prefill(tokens);
        self.record(out, tokens, ticks)
    }

    /// The logits after every token, row after row; `qwen4exp` uses its token-batched window (grouped experts for n > 1).
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, strata_hip::HipError> {
        self.guard_pass()?;
        let out = self.model.window(tokens);
        self.record(out, tokens, tokens.len() as u64)
    }

    fn prefill_piece(&self) -> usize {
        // a `qwen4exp` chunk reads every routed expert once however many rows it carries, so the piece is the whole chunk
        // (`STRATA_HIP_CHUNK_ROWS`): a cancel is still seen between pieces, about a second apart at the tall sizes
        match &self.model {
            LoadedModel::Qwen4(m) => PREFILL_PIECE.max(m.chunk_capacity()),
            _ => PREFILL_PIECE,
        }
    }

    fn has_residual(&self) -> bool {
        matches!(self.model, LoadedModel::Qwen4(_))
    }

    /// One token with its residual stream; the sequence is marked failed on an error.
    fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), strata_hip::HipError> {
        self.guard_pass()?;
        let out = self.model.forward_residual(token);
        self.record(out, &[token], 1)
    }

    /// The prompt's residual rows in chunks; the sequence is marked failed on an error.
    fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, strata_hip::HipError> {
        self.guard_pass()?;
        let ticks = adapt_ticks(matches!(self.model, LoadedModel::Qwen4(_)), tokens.len());
        let out = self.model.prefill_residual(tokens);
        self.record(out, tokens, ticks)
    }

    /// A verify window with the residual stream of every token, one chunk step; the sequence is marked failed on an
    /// error.
    fn window_residual(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>), strata_hip::HipError> {
        self.guard_pass()?;
        let out = self.model.window_residual(tokens);
        self.record(out, tokens, tokens.len() as u64)
    }

    /// The draft head's main model, read from the mapping (`qwen4exp` only).
    fn mtp_model(&self) -> Result<Option<Arc<Qwen4Exp<'static>>>, EngineError> {
        if !self.has_residual() {
            return Ok(None);
        }
        Qwen4Exp::load(self.view)
            .map(|m| Some(Arc::new(m)))
            .map_err(|e| EngineError::Failed(e.to_string()))
    }

    fn reset(&mut self) {
        // A failed zeroing launch must not be swallowed: the sequence would start from whatever `hipMalloc` left in
        // the GDN/PLE buffers. Keep it failed, so the next request refuses and `run_request` reloads nothing silently.
        match self.model.reset() {
            Ok(()) => self.failed = false,
            Err(e) => {
                tracing::warn!(target: "strata::engine", "{e}");
                self.failed = true;
            }
        }
        self.history.clear();
        self.last.clear();
        self.last_on_device = false;
    }

    fn history(&self) -> &[u32] {
        &self.history
    }

    fn is_failed(&self) -> bool {
        self.failed
    }

    fn mark_failed(&mut self) {
        self.failed = true;
    }

    fn is_recurrent(&self) -> bool {
        !self.model.is_dense()
    }

    fn device_mark(&self) -> bool {
        if self.model.device_mark() {
            self.mark_len.set(self.history.len());
            true
        } else {
            false
        }
    }

    fn self_draft_len(&self) -> usize {
        match &self.model {
            LoadedModel::Qwen35(m) => m.mtp_len(),
            _ => 0,
        }
    }

    fn self_draft(&mut self, next: u32, max_draft: usize) -> Option<Vec<u32>> {
        let LoadedModel::Qwen35(m) = &mut self.model else {
            return None;
        };
        if !m.mtp_ready() || self.failed {
            return None;
        }
        if self.mtp_depth_max > 0 && self.history.len() >= self.mtp_depth_max {
            // plain decoding past the cutoff: an empty draft is one ordinary step
            return Some(Vec::new());
        }
        match m.mtp_propose(next, max_draft) {
            Ok(d) => Some(d),
            Err(e) => {
                tracing::warn!(target: "strata::request", "the MTP draft head failed: {e}");
                Some(Vec::new())
            }
        }
    }

    fn rewind_window(&mut self, rows_kept: usize) -> Result<bool, strata_hip::HipError> {
        let LoadedModel::Qwen35(m) = &mut self.model else {
            return Ok(false);
        };
        if !m.window_armed() {
            return Ok(false);
        }
        if let Err(e) = m.rewind_window(rows_kept) {
            self.failed = true;
            return Err(e);
        }
        self.history.truncate(self.mark_len.get() + rows_kept);
        Ok(true)
    }

    fn device_rollback(&mut self) -> Result<(), strata_hip::HipError> {
        if let Err(e) = self.model.device_rollback() {
            self.failed = true;
            return Err(e);
        }
        self.history.truncate(self.mark_len.get());
        Ok(())
    }

    fn truncate_to(&mut self, n: usize) -> Result<(), strata_hip::HipError> {
        self.model.truncate_to(n)?;
        self.history.truncate(n);
        Ok(())
    }

    fn slot_bytes(&self, logits: &[f32]) -> Result<Vec<u8>, strata_hip::HipError> {
        self.model.slot_bytes(&self.model_id, &self.history, logits)
    }

    fn slot_encoder(&self, logits: &[f32]) -> Result<SlotEncoder, strata_hip::HipError> {
        self.model
            .slot_encoder(&self.model_id, &self.history, logits)
    }

    fn slot_bytes_estimate(&self) -> usize {
        match &self.model {
            LoadedModel::Qwen35(m) => m.slot_bytes_estimate(),
            _ => 0,
        }
    }

    fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), strata_hip::HipError> {
        let id = self.model_id.clone();
        let (ids, logits) = self.model.load_slot(&id, bytes)?;
        self.history.clone_from(&ids);
        Ok((ids, logits))
    }

    fn last(&self) -> &[f32] {
        // a row still on the device reads as none (a slot save then fails its checks), never as the previous row
        if self.last_on_device { &[] } else { &self.last }
    }

    fn set_last(&mut self, logits: Vec<f32>) {
        self.last = logits;
        self.last_on_device = false;
    }

    fn step_top(
        &mut self,
        token: u32,
        k: usize,
    ) -> Option<Result<crate::device_seq::TopStep, strata_hip::HipError>> {
        // only Qwen4 has the top-K head tail; a vocabulary past the kernel's row limit keeps the whole row
        match &self.model {
            LoadedModel::Qwen4(m)
                if self.device_topk && m.vocab() <= strata_hip::Hip::LOGITS_TOPK_MAX_N => {}
            _ => return None,
        }
        // the row a previous `step_top` left on the device is superseded by this step: dropped, not read back (the
        // decode loop reads only the newest one, through `sync_last` at its end); `last` is empty until then
        self.last.clear();
        self.last_on_device = false;
        if let Err(e) = self.guard_pass() {
            return Some(Err(e));
        }
        let LoadedModel::Qwen4(m) = &mut self.model else {
            return None;
        };
        let n_vocab = m.vocab();
        let out = m
            .forward_top(token, k)
            .map(|top| crate::device_seq::TopStep {
                n_vocab,
                candidates: top.candidates,
                first_bad: top.first_bad,
            });
        let out = self.record(out, &[token], 1);
        if out.is_ok() {
            self.last_on_device = true;
        }
        Some(out)
    }

    fn sync_last(&mut self) -> Result<(), strata_hip::HipError> {
        self.settle_last()
    }

    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        self.model.take_phase_secs()
    }

    fn take_expert_stats(&mut self) -> Option<ExpertStats> {
        let stats = self.model.take_expert_stats();
        if self.model.hip().host_expert_cache_enabled() {
            let (hits, misses, granted, soft) = self.model.hip().host_expert_cache_stats();
            let (copy_ns, copy_bytes, grow_ns) = self.model.hip().take_host_copy();
            tracing::info!(
                target: "strata::engine",
                "host expert cache: {hits} hits, {misses} misses, {} MiB resident, soft {} MiB; \
                 staged {} MiB from the file in {:.2} s, pinned chunk allocation {:.2} s",
                granted >> 20,
                soft >> 20,
                copy_bytes >> 20,
                copy_ns as f64 / 1e9,
                grow_ns as f64 / 1e9
            );
        }
        stats
    }

    /// Derived from the placement (S23-R018): no `last_hit_rate` is published from them. Per-expert placement (ADR 0021
    /// D9) counts the routed uses on the device, so its rate is measured and is published.
    fn expert_counts_derived(&self) -> bool {
        !self.model.hip().expert_placed()
    }

    fn layers_on_device(&self) -> usize {
        self.model.device_layers()
    }

    fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        self.model.kv_usage()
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
    /// The default for the CPU expert pool of a `qwen4exp` model (`HipQwen4::set_cpu_experts_auto`): on when `STRATA_CPU_EXPERTS`
    /// is unset, the host has enough threads and no draft source is on. Other architectures have no pool.
    fn apply_cpu_pool_default(&self, drafting: bool) {
        let mut seq = self.seq.lock().unwrap_or_else(PoisonError::into_inner);
        if let LoadedModel::Qwen4(m) = &mut seq.model {
            m.set_cpu_experts_auto(drafting);
        }
    }

    /// The checks that need only the file's header: a known architecture the HIP engine runs.
    fn check_supported(set: &GgufSet) -> Result<Arch, HipLoadError> {
        let arch = Arch::from_gguf(set).map_err(|e| HipLoadError::Architecture(e.to_string()))?;
        // Hadamard-folded weights (Ternary Bonsai) read a transformed activation: the dense `qwen35` device engine applies
        // it (S17-R009 device path); `Arch::from_gguf` already refuses a folded file of any other family
        debug_assert!(!strata_engine::hadamard::is_folded(set) || arch == Arch::Qwen35);
        check_arch(arch).map_err(HipLoadError::Architecture)?;
        Ok(arch)
    }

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
        fast: bool,
    ) -> Result<Self, HipLoadError> {
        let set = Box::new(
            GgufSet::open(path)
                .map_err(|e| HipLoadError::Failed(format!("{}: {e}", path.display())))?,
        );
        set.check_complete()
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let arch = Self::check_supported(&set)?;
        let family = MoeFamily::from_arch(arch);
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
        let (kf, vf) = strata_hip::format_codes(kv_format);
        hip.set_kv_format(kf, vf);
        // ADR 0029: the fast native matvec unless the exact (CPU bit-for-bit) kernels are asked for
        hip.set_fast_matvec(fast);
        hip.set_rope_args(rope);
        hip.set_route_counting(route_counts);
        // a view of the open requests that outlives the move of `hip` into the model (the token callback reads it)
        let probe = hip.request_probe();
        if let Some(window) = kv_resident {
            if !crate::device::has_kv_window(arch) {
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
        let host_cache =
            matches!(arch, Arch::Qwen4Exp) && expert_vram.is_some() && profile.is_some();
        // the adaptive tier's synthesized cold start ranks expert by expert, which says nothing about heat: preloading in
        // that order would pin the budget for arbitrary experts
        let informed = profile
            .as_ref()
            .is_some_and(|p| cold_start_profile(&set).map_or(true, |c| c.ranked != p.ranked));
        if let Some(profile) = profile {
            // ADR 0021 stage 2: each expert placed by the profile's ranking within the budget (the loaders plan it); this
            // also turns the route counters on, so the placement's hit counts come from them
            hip.set_expert_profile(Some((*profile).clone()));
        }
        if host_cache {
            hip.set_host_expert_cache_from_env();
            let (_, _, granted, soft) = hip.host_expert_cache_stats();
            tracing::info!(
                target: "strata::device",
                "host expert cache on: soft {} MiB, {} MiB granted so far",
                soft >> 20,
                granted >> 20
            );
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
                let m = HipQwen4::load_split(hip, static_set, context, &mask).map_err(map)?;
                if host_cache
                    && informed
                    && let Err(e) = preload_host_experts(&m)
                {
                    // an optimisation only: the misses stage what the preload did not
                    tracing::warn!(target: "strata::device", error = %e, "host expert cache preload failed; serving without it");
                }
                if host_cache && let Err(e) = reserve_host_expert_slots(&m) {
                    // an optimisation only: a miss grows the cache as before
                    tracing::warn!(target: "strata::device", error = %e, "host expert cache spare slots failed; serving without them");
                }
                // the per-request staging/allocation figures start here: the preload's and the reserve's chunks are load
                // time (they used to show up as the first request's "pinned chunk allocation")
                let _ = m.hip().take_host_copy();
                // S19-R172: the device copies are made, so their file pages leave this process's resident set
                let released = m.release_host_mappings(&set);
                tracing::info!(target: "strata::device", mib = released >> 20, "released the device tensors' file mappings");
                LoadedModel::Qwen4(m)
            }
            Arch::Deepseek2 | Arch::Deepseek32 => {
                let split = strata_hip::deepseek2::plan_split(&set, context, budget, kv_format)
                    .map_err(map)?;
                LoadedModel::Deepseek2(
                    HipDeepseek2::load_split(hip, static_set, context, split).map_err(map)?,
                )
            }
            Arch::Gemma4 => {
                let mask = strata_hip::gemma4::plan_layers(&set, context, budget).map_err(map)?;
                LoadedModel::Gemma4(
                    HipGemma4::load_masked(hip, static_set, context, &mask).map_err(map)?,
                )
            }
            Arch::NemotronHMoe => {
                let mask = strata_hip::nemotron::plan_layers(&set, context, budget).map_err(map)?;
                LoadedModel::Nemotron(
                    HipNemotron::load_masked(hip, static_set, context, &mask).map_err(map)?,
                )
            }
            Arch::Bailingmoe3 => {
                strata_hip::bailing::plan_fit(&set, context, budget).map_err(map)?;
                LoadedModel::Bailing(HipBailing::load(hip, static_set, context).map_err(map)?)
            }
            Arch::Granitehybrid => {
                strata_hip::granite::plan_fit(&set, context, budget).map_err(map)?;
                LoadedModel::Granite(HipGranite::load(hip, static_set, context).map_err(map)?)
            }
            Arch::Lfm2Moe => {
                strata_hip::lfm2::plan_fit(&set, context, budget).map_err(map)?;
                LoadedModel::Lfm2(HipLfm2::load(hip, static_set, context).map_err(map)?)
            }
            Arch::GptOss => {
                let plan = strata_hip::KvPlan::of(&hip);
                let split = strata_hip::gptoss::plan_split(&set, context, budget, plan, fast)
                    .map_err(map)?;
                LoadedModel::GptOss(
                    HipGptOss::load_split(hip, static_set, context, split).map_err(map)?,
                )
            }
            Arch::Qwen35Moe | Arch::Qwen35 => {
                let split = strata_hip::model35::plan_split(&set, context, budget, kv_format)
                    .map_err(map)?;
                let mut m = HipQwen35::load_split(hip, static_set, context, split).map_err(map)?;
                // verify windows with rewind points (a rejected draft costs a few copies, not a second pass): rows per window,
                // 0 = off; about 155 MB of video memory per row on the 27B model
                let rows =
                    strata_gguf::switch::number::<usize>("STRATA_QWEN35_WINDOW").unwrap_or(0);
                if rows >= 2 && m.can_window() {
                    m.arm_window(rows.min(8)).map_err(map)?;
                }
                // the MTP draft head of a file that carries one: drafts of up to `STRATA_QWEN35_MTP` tokens (default 3, 0 = off).
                // Left unset it is best effort (no head in the file, or not enough video memory for the rewind points: the
                // model then decodes plainly); set explicitly it must load.
                let explicit = strata_gguf::switch::number::<usize>("STRATA_QWEN35_MTP");
                // the head, its rewind points and its cache take about 1.7 GB of video memory: by default only up to a 32768-cell
                // context (the planner does not count them), a longer one needs the variable set
                let room = context <= 32768;
                if explicit.is_none() && !room {
                    tracing::info!(
                        target: "strata::load",
                        "the MTP draft head is off by default past a 32768-cell context (set STRATA_QWEN35_MTP to force it)"
                    );
                }
                let mtp_k = crate::spec_support::mtp_depth(explicit, room);
                if mtp_k > 0 && m.can_window() {
                    match m.arm_mtp(static_set, mtp_k) {
                        Ok(()) => {}
                        Err(e) if explicit.is_none() => {
                            tracing::info!(target: "strata::load", "the MTP draft head is off: {e}");
                        }
                        Err(e) => return Err(map(e)),
                    }
                }
                LoadedModel::Qwen35(m)
            }
            _ => {
                // every other architecture was refused above
                let Some(family) = family else {
                    return Err(HipLoadError::Architecture(format!(
                        "the HIP engine does not run {}",
                        arch.name()
                    )));
                };
                let plan = strata_hip::KvPlan::of(&hip);
                let split = strata_hip::moe::plan_split(&set, context, budget, family, plan)
                    .map_err(map)?;
                LoadedModel::Moe(
                    HipMoe::load_split(hip, static_set, context, split, family).map_err(map)?,
                )
            }
        };
        let model_id = set.model_id().to_string();
        Ok(Self {
            seq: Mutex::new(Seq {
                model,
                history: Vec::new(),
                last: Vec::new(),
                last_on_device: false,
                device_topk: false,
                failed: false,
                model_id,
                context,
                view: static_set,
                adapt_tokens: 0,
                mark_len: std::cell::Cell::new(0),
                mtp_depth_max: strata_gguf::switch::number("STRATA_QWEN35_MTP_DEPTH").unwrap_or(0),
                guard: None,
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
    /// The template's turn marker (S10-R008, S19-R118).
    turn: Option<u32>,
    model: Mutex<Option<Arc<Loaded>>>,
    name: String,
    file: PathBuf,
    path: String,
    context: usize,
    reserve_bytes: u64,
    /// The governor's reserve (ADR 0056): starts as `reserve_bytes`; `POST /v1/vram` replaces it (S19-R156). The load's
    /// expert sizing and the settle read it; the layer split keeps `reserve_bytes`.
    governor_reserve: AtomicU64,
    cap_bytes: Option<u64>,
    expert_vram: Mutex<Option<u64>>,
    /// The configured expert budget, kept as the governor's ceiling (ADR 0056; `expert_vram` follows the resizes).
    expert_ceiling: Option<u64>,
    /// The device bytes the resident experts hold after the last in-place resize; `None` until one ran since the load.
    expert_resident: Mutex<Option<u64>>,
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
    /// The gathered subset head of the MTP draft head, cached across requests (S16-R007).
    mtp_subset: Mutex<Option<Arc<MtpSubsetHead>>>,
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
    /// The between-requests VRAM governor (ADR 0056 G3, S19-R157/R158), its clock origin and its applied resizes.
    governor: Mutex<crate::vram_governor::Governor>,
    governor_clock: Instant,
    governor_resizes: AtomicU64,
    /// The routed experts' stored bytes, read from the file once.
    experts_total: std::sync::OnceLock<u64>,
    /// The in-request guard's check interval in microseconds (S19-R159; 250 ms) and its emergency shrinks so far.
    guard_every_us: AtomicU64,
    emergency_shrinks: AtomicU64,
    /// The `lifecycle.before_load` program, run before every load of the model (S13-R006); empty runs nothing.
    before_load: Vec<String>,
}

/// Prompt tokens read per `prefill` call, so a cancel is seen between pieces.
const PREFILL_PIECE: usize = 256;

/// The default host-cache preload: measured on Swift IQ2_XS 8k (8 GiB device tier), where the cache settles
/// at 16-19 GiB; from an empty page cache the first pass decodes 15.0/18.5 -> 24.0/27.1 tok/s, the load takes ~10 s
/// more, and five requests finish 7 s sooner. Bounded by the cache's ceilings and `MemAvailable` reserve.
const DEFAULT_HOST_EXPERT_PRELOAD_MIB: u64 = 16384;

/// Stages the profile's hottest non-resident experts into the host cache at load (`STRATA_HOST_EXPERT_PRELOAD_MIB`,
/// upstream's `--resident-budget-gib`), so the first requests after a (re)load do not stage them one miss at a time.
fn preload_host_experts(m: &HipQwen4<'_>) -> Result<(), strata_hip::HipError> {
    let mib = strata_gguf::switch::number::<u64>("STRATA_HOST_EXPERT_PRELOAD_MIB")
        .unwrap_or(DEFAULT_HOST_EXPERT_PRELOAD_MIB);
    if mib == 0 {
        return Ok(());
    }
    let began = std::time::Instant::now();
    let r = m.preload_host_experts(mib << 20)?;
    tracing::info!(
        target: "strata::device",
        experts = r.experts,
        mib = r.bytes >> 20,
        seconds = began.elapsed().as_secs_f64(),
        "host expert cache preloaded from the profile"
    );
    Ok(())
}

/// Free pinned slots per routed matrix given to the host cache at load (S19-R142): one growth chunk. On the real UD-Q5_K_XL
/// pack that is 960 slots (~740 MiB) against the 772 MiB the first 8k request grew the cache by without them.
const DEFAULT_HOST_EXPERT_SPARE_SLOTS: usize = 8;

/// Gives each routed matrix's host cache free pinned slots at load (`STRATA_HOST_EXPERT_SPARE_SLOTS`, 0 disables), so the
/// first request's misses take a free slot instead of allocating pinned memory while the device works (S19-R142).
fn reserve_host_expert_slots(m: &HipQwen4<'_>) -> Result<(), strata_hip::HipError> {
    let slots = strata_gguf::switch::number::<usize>("STRATA_HOST_EXPERT_SPARE_SLOTS")
        .unwrap_or(DEFAULT_HOST_EXPERT_SPARE_SLOTS);
    if slots == 0 {
        return Ok(());
    }
    let began = std::time::Instant::now();
    let added = m.reserve_host_expert_slots(slots)?;
    tracing::info!(
        target: "strata::device",
        slots = added,
        seconds = began.elapsed().as_secs_f64(),
        "host expert cache spare slots allocated"
    );
    Ok(())
}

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
    /// Keep the whole logits row on the host for plain decoding instead of the device top-K (S05-R014;
    /// `STRATA_DEVICE_TOPK=0`). The same tokens either way.
    pub no_device_topk: bool,
}

/// The default swaps per layer and adaptive pass (S08-R013). 32 (16 earlier then, 8 before, the wgpu engine's;
/// at `expert_adapt_every = 256`: 46.25 tok/s and hit 0.825 against 45.82 and 0.816 at 128 and 16, three interleaved pairs). 16 had measured: on the real Swift
/// IQ2_XS pack warm decode was 37.4 tok/s at 8, 38.6 at 16, 38.3 at 32 and 38.2 at 64, one run each (`upstream-speed-gap.md`).
pub const DEFAULT_EXPERT_ADAPT_MAX_SWAPS: usize = 32;

/// The expert tier's settings of a HIP engine (S08-R013, ADR 0021). They are fixed at open, not through `HipOptions`: the
/// routed-expert counters are enabled when the model loads, and the first load happens inside `open`.
///
/// The per-expert placement (ADR 0021 stage 2) is on when `profile` is set, and the adaptive pass (stage 4) needs it: with
/// `adapt_every` and no `profile`, `open` sets the cold-start profile (every expert ranked expert by expert, so every layer gets slots), so the engine
/// adapts from a cold start. That profile is rebuilt from the file's dimensions and kept in this struct. A reload places
/// by the learned counts blended over it (`placement_profile`), and `profile_save` also keeps the counts across restarts.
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
    /// The fast native matvec mode (ADR 0029, S11-R015). Off by default (the exact kernels, CPU bit for bit); the
    /// production path in `device.rs` turns it on unless `STRATA_HIP_EXACT` is set.
    pub fast: bool,
    /// `device.expert_adapt_every` (S08-R013): device tokens between two adaptive passes, run at a request's start (never
    /// inside a request). `None` is off. Needs the expert budget (`device.expert_cache_mib`).
    pub adapt_every: Option<u64>,
    /// `device.expert_adapt_max_swaps`: swaps per layer and pass; `None` is [`DEFAULT_EXPERT_ADAPT_MAX_SWAPS`]. Ignored
    /// without `adapt_every`, as the wgpu engine ignores it.
    pub adapt_max_swaps: Option<usize>,
    /// Whether `profile` is the cold-start ranking `open` made for the adaptive tier (no `device.expert_profile`). It
    /// carries no routing, so a load with learned counts places by the counts alone instead of blending over it (S08-R013,
    ///). Set by `open`; `false` in a configuration.
    pub cold_start: bool,
    /// The VRAM governor (ADR 0056, S19-R149/R150): the expert budget is sized from the reserve at each load and the cache
    /// is settled to the reserve after it; the configured expert budget is then a ceiling. Off in a plain configuration.
    pub vram_governor: bool,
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
    /// `n_layers * n_expert` counts, layer-major; empty until the first fold that read a model. Decayed at each
    /// adaptive pass: the pass and the saved profile rank recent traffic.
    counts: Vec<u64>,
    /// The same counts never decayed (plus a saved run's): the placement of each load blends these over the configured
    /// profile. Recent-only counts placed worse than the pack profile on later sessions of real traffic, totals better
    /// (`research/upstream-speed-gap.md`).
    lifetime: Vec<u64>,
}

impl HipEngine {
    /// Sets the decoding options (builder style, after `open`).
    #[must_use]
    pub fn with_options(mut self, options: HipOptions) -> Self {
        self.options = options;
        // an eagerly loaded model was opened before its options were known
        if let Some(l) = &*crate::engine::lock_recover(&self.model) {
            l.apply_cpu_pool_default(self.options.spec_draft > 0);
        }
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
        Self::open_tiered_with(
            path,
            name,
            context,
            reserve_bytes,
            cap_bytes,
            expert_vram,
            kv_resident,
            kv_format,
            rope,
            tier,
            false,
        )
    }

    /// As [`Self::open_tiered`], but the model is not loaded onto the device: the engine starts unloaded and the first
    /// request (or `load`) loads it (`lifecycle.lazy_load`, S13-R005). The header checks (architecture, device present)
    /// still run here, so a file or machine the engine cannot use is refused at start, as on an eager open.
    ///
    /// # Errors
    /// As [`Self::open_tiered`].
    #[allow(clippy::too_many_arguments)]
    pub fn open_tiered_lazy(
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
        Self::open_tiered_with(
            path,
            name,
            context,
            reserve_bytes,
            cap_bytes,
            expert_vram,
            kv_resident,
            kv_format,
            rope,
            tier,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_tiered_with(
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
        lazy: bool,
    ) -> Result<Self, HipLoadError> {
        if tier.profile_save_every.is_some() && tier.profile_save.is_none() {
            return Err(HipLoadError::Unsupported(
                crate::device::SAVE_NEEDS_A_PATH.into(),
            ));
        }
        if tier.segment_mib.is_some() && tier.profile.is_none() && tier.adapt_every.is_none() {
            return Err(HipLoadError::Unsupported(
                "device.expert_segment_mib needs device.expert_profile or device.expert_adapt_every: the segments hold the \
                 experts of the per-expert placement (S08-R016)"
                    .into(),
            ));
        }
        if tier.adapt_every.is_some() && expert_vram.is_none() && !tier.vram_governor {
            return Err(HipLoadError::Unsupported(
                "device.expert_adapt_every needs device.expert_cache_mib: the adaptive pass swaps the experts of an expert \
                 budget, and without one every expert of the device layers is already on the card (S08-R013)"
                    .into(),
            ));
        }
        if tier.profile_save.is_some() && expert_vram.is_none() && !tier.vram_governor {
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
            tier.cold_start = true;
        }
        // ADR 0056: with the governor the configured budget is a ceiling, and the budget is sized from the reserve at each
        // load (a lazy open sizes it at its first load, which reads no stored budget under the governor)
        let ceiling = expert_vram;
        let expert_vram = if tier.vram_governor {
            if tier.profile.is_none() {
                return Err(HipLoadError::Unsupported(
                    "device.vram_governor needs device.expert_profile or device.expert_adapt_every: the governor \
                     resizes the per-expert placement in place (ADR 0056, S19-R149)"
                        .into(),
                ));
            }
            Some(if lazy {
                ceiling.unwrap_or(0)
            } else {
                governed_expert_budget(&set, reserve_bytes, ceiling, context, kv_format)?
            })
        } else {
            expert_vram
        };
        let routes = seeded_routes(&tier, &set);
        let placement = placement_profile(&tier, &routes);
        let tok = Tokenizer::from_gguf(&set).map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let template =
            ChatTemplate::from_gguf(&set).map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let special = SpecialTokens::from_gguf(&set, &tok)
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let loaded = if lazy {
            // the load itself waits for the first request, but what it would refuse for is checked now
            Loaded::check_supported(&set)?;
            Hip::open().map_err(|e| match e {
                strata_hip::HipError::Missing => HipLoadError::NoDevice,
                other => HipLoadError::Failed(other.to_string()),
            })?;
            drop(set);
            None
        } else {
            drop(set);
            Some(Arc::new(Loaded::open(
                path,
                context,
                reserve_bytes,
                cap_bytes,
                expert_vram,
                kv_resident,
                kv_format,
                rope,
                tier.counts(),
                placement,
                tier.segment_mib,
                tier.fast,
            )?))
        };
        let engine = Self {
            turn: crate::cpu::template_turn_tokens(&tok, &template).0,
            tok,
            template,
            model: Mutex::new(loaded),
            name: name.to_owned(),
            file: path.to_owned(),
            path: path.display().to_string(),
            context,
            reserve_bytes,
            governor_reserve: AtomicU64::new(reserve_bytes),
            cap_bytes,
            expert_vram: Mutex::new(expert_vram),
            expert_ceiling: ceiling,
            expert_resident: Mutex::new(None),
            kv_resident,
            kv_format,
            rope,
            stop: special.eog,
            options: HipOptions::default(),
            mtp_set: Mutex::new(None),
            mtp_ids: Mutex::new(None),
            snapshots: Mutex::new(SnapshotCache::new(SNAPSHOT_ENTRIES, snapshot_budget())),
            mtp_subset: Mutex::new(None),
            load_info: Mutex::new(None),
            routes: Mutex::new(routes),
            route_reads: AtomicU64::new(0),
            last_profile_save: Mutex::new(Instant::now()),
            expert_swaps: AtomicU64::new(0),
            expert_pass_micros: AtomicU64::new(0),
            adapt_disabled: AtomicBool::new(false),
            governor: Mutex::new(crate::vram_governor::Governor::default()),
            governor_clock: Instant::now(),
            governor_resizes: AtomicU64::new(0),
            experts_total: std::sync::OnceLock::new(),
            guard_every_us: AtomicU64::new(250_000),
            emergency_shrinks: AtomicU64::new(0),
            before_load: Vec::new(),
            tier,
        };
        // ADR 0056 S19-R150/R153: an eager governed load ends with the warm-up and the settle, as every later load does
        // (the drafting options are set after the open, so this warm-up runs no verify window)
        if engine.tier.vram_governor
            && let Some(l) = &*crate::engine::lock_recover(&engine.model)
        {
            warm_up(l, 0).map_err(HipLoadError::Failed)?;
        }
        if engine.is_loaded() {
            engine
                .settle_expert_cache(crate::vram_governor::MIN_GROW_BYTES)
                .map_err(HipLoadError::Failed)?;
        }
        Ok(engine)
    }

    /// Sets the `lifecycle.before_load` program (S13-R006): [`Engine::load`] runs it before each device load. The first
    /// load of an eager open has already happened, so the caller runs the hook itself for that one.
    #[must_use]
    pub fn with_before_load(mut self, argv: Vec<String>) -> Self {
        self.before_load = argv;
        self
    }

    /// A one-line report for `strata serve`.
    #[must_use]
    pub fn describe(&self) -> String {
        match crate::engine::lock_recover(&self.model).as_ref() {
            Some(l) => {
                let m = &crate::engine::lock_recover(&l.seq).model;
                let info = m.hip().info();
                format!(
                    "HIP {} ({} MiB free): {} {} of {} layers on the device, context {}{}",
                    info.name,
                    info.free_bytes >> 20,
                    m.arch(),
                    m.device_layers(),
                    m.total_layers(),
                    self.context,
                    if m.hip().host_expert_cache_enabled() {
                        ", host expert cache on (cold experts on SSD)".to_owned()
                    } else {
                        match m.hip().offloaded_expert_bytes() {
                            0 => String::new(),
                            b => format!(", {} MiB of experts in host memory", b >> 20),
                        }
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
            let n_vocab = vocab_rows(loaded.view, self.tok.vocab_size());
            v.check(n_vocab)
                .map_err(|e| EngineError::Failed(format!("{}: {e}", path.display())))?;
            *g = Some(v.ids().to_vec());
        }
        Ok(g.clone())
    }

    fn loaded(&self) -> Result<Arc<Loaded>, EngineError> {
        crate::engine::lock_recover(&self.model)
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

/// A route total after one decay, rounded down; in two parts, so that a large total does not overflow.
fn decayed(count: u64) -> u64 {
    let (whole, rest) = (count / ADAPT_DECAY_DEN, count % ADAPT_DECAY_DEN);
    whole * ADAPT_DECAY_NUM + rest * ADAPT_DECAY_NUM / ADAPT_DECAY_DEN
}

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
        if t.lifetime.len() != flat.len() {
            t.lifetime = vec![0; flat.len()];
        }
        for (total, add) in t.counts.iter_mut().zip(&flat) {
            *total += add;
        }
        for (total, add) in t.lifetime.iter_mut().zip(&flat) {
            *total = total.saturating_add(*add);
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
        let counts = strata_engine::expert_plan::counts_to_bytes(
            t.n_layers as u32,
            t.n_expert as u32,
            &t.lifetime,
        );
        drop(t);
        // the counts first: a restart reads them to go on learning (the profile file keeps only ranks)
        if let Err(e) = strata_engine::expert_plan::write_atomic(&counts_path(path), &counts) {
            tracing::warn!(target: "strata::engine", path = %path.display(), why, "expert route counts not saved: {e}");
        }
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

    /// Test support (ADR 0056 G3): replaces the governor's policy (and its learned state) and the governor's reserve,
    /// without a settle. Hidden from the docs.
    #[doc(hidden)]
    pub fn set_governor(&self, policy: crate::vram_governor::Policy, reserve_bytes: u64) {
        *self.governor.lock().unwrap_or_else(PoisonError::into_inner) =
            crate::vram_governor::Governor::new(policy);
        self.governor_reserve
            .store(reserve_bytes, Ordering::Relaxed);
    }

    /// Test support (ADR 0056 G4): the in-request guard's check interval (250 ms by default). Hidden from the docs.
    #[doc(hidden)]
    pub fn set_guard_every(&self, every: Duration) {
        self.guard_every_us
            .store(every.as_micros() as u64, Ordering::Relaxed);
    }

    /// Emergency shrinks the in-request guard has made since the engine opened (ADR 0056 G4, S19-R159).
    #[must_use]
    pub fn emergency_shrinks(&self) -> u64 {
        self.emergency_shrinks.load(Ordering::Relaxed)
    }

    /// Resizes the governor's ticks have applied since the engine opened (ADR 0056 G3).
    #[must_use]
    pub fn governor_resizes(&self) -> u64 {
        self.governor_resizes.load(Ordering::Relaxed)
    }

    /// Device bytes the loaded model's handle allocated after its warm-up outside a declared scope (ADR 0056 G2,
    /// S19-R155; test support): `None` when unloaded. Takes the sequence lock; not for a token callback.
    #[doc(hidden)]
    #[must_use]
    pub fn late_alloc_bytes(&self) -> Option<u64> {
        let loaded = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()?;
        let guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        Some(guard.model.hip().late_alloc_bytes())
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

    /// The settle after a load (ADR 0056, S19-R150): with the governor on, resizes the expert cache in place to the reserve
    /// (a shrink by the shortfall, or a grow within the ceiling when the room is worth a pass) before the first request. A
    /// no-op without the governor or without a loaded model. A failed settle unloads the model, as a failed resize does.
    ///
    /// # Errors
    /// The message of a failed resize.
    fn settle_expert_cache(&self, min_grow: u64) -> Result<Option<serde_json::Value>, String> {
        if !self.tier.vram_governor {
            return Ok(None);
        }
        let reserve = self.governor_reserve.load(Ordering::Relaxed);
        let ceiling = self.expert_ceiling;
        let total = self.routed_expert_bytes();
        let out = self.resize_in_place_by(reserve >> 20, |free, resident| {
            vram_governor::settle(free, reserve, resident, ceiling, total, min_grow)
        });
        // a grow's segment tables and the allocator's rounding are not in the bytes it was given: one shrink pass takes
        // the card back to the reserve when the grow overshot it (seen: 63 MiB under)
        let out = match out {
            Ok(Some(v))
                if v.get("added_mib")
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|a| a > 0) =>
            {
                self.resize_in_place_by(reserve >> 20, |free, _| {
                    vram_governor::up_to_reserve(free, reserve)
                })
                .map(|after| match after {
                    Some(mut a)
                        if a.get("status").and_then(serde_json::Value::as_str) != Some("held") =>
                    {
                        a["grow"] = v;
                        Some(a)
                    }
                    _ => Some(v),
                })
            }
            other => other,
        };
        match out {
            Ok(Some(v)) => {
                tracing::info!(target: "strata::device", report = %v, "expert cache settled");
                Ok(Some(v))
            }
            Ok(None) => Ok(None),
            // a grow whose first segment did not allocate leaves the placement as it was: serve with it
            Err(e) if self.is_loaded() => {
                tracing::warn!(target: "strata::device", error = %e, "expert cache settle skipped; serving the load's placement");
                Ok(Some(
                    serde_json::json!({ "status": "skipped", "in_place": true, "error": e }),
                ))
            }
            Err(e) => Err(e),
        }
    }

    /// The stored bytes of every routed expert of the model file (the `_exps.` tensors), read from the mapped file.
    fn routed_expert_bytes(&self) -> u64 {
        *self.experts_total.get_or_init(|| {
            GgufSet::open(&self.file).map_or(u64::MAX, |set| expert_split_bytes(&set).1)
        })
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
        let reserve = reserve_mib.saturating_mul(1 << 20);
        self.resize_in_place_by(reserve_mib, |free, _| {
            vram_governor::to_reserve(free, reserve)
        })
    }

    /// [`Self::resize_in_place`] with the decision made by `decide(free, resident)` from the card's free memory and the
    /// device bytes the resident experts hold; [`Settle::Hold`] is answered as `"held"`.
    fn resize_in_place_by(
        &self,
        reserve_mib: u64,
        decide: impl FnOnce(u64, u64) -> Settle,
    ) -> Result<Option<serde_json::Value>, String> {
        let Some(loaded) = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        else {
            return Ok(None);
        };
        let counts = resize_counts(
            &self.tier,
            &self.routes.lock().unwrap_or_else(PoisonError::into_inner),
        );
        let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = &mut *guard;
        if !seq.model.hip().expert_placed() {
            return Ok(None);
        }
        let hip = Hip::open().map_err(|e| format!("VRAM: {e}"))?;
        let free = hip.info().free_bytes as u64;
        drop(hip);
        // the resident bytes: the last resize's, else the load's placement
        let resident = self
            .expert_resident
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .unwrap_or_else(|| seq.model.hip().expert_placement_report().resident_bytes);
        let (grow, bytes) = match decide(free, resident) {
            Settle::Grow(bytes) => (true, bytes),
            Settle::Shrink(bytes) => (false, bytes),
            Settle::Hold => {
                return Ok(Some(serde_json::json!({
                    "status": "held",
                    "in_place": true,
                    "reserve_mib": reserve_mib,
                    "expert_cache_mib": resident >> 20,
                    "vram_free_mib": free >> 20,
                })));
            }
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
        // ADR 0056 S19-R152: the experts a shrink demoted were resident when the host cache was preloaded, so none has a
        // pinned copy; the profile preload, run again, stages them (it skips what is cached) before their first use, which
        // otherwise misses and stages from the file while the device waits
        if let (Ok(r), LoadedModel::Qwen4(m)) = (&outcome, &seq.model)
            && r.freed_bytes > 0
            && m.hip().host_expert_cache_enabled()
            && let Err(e) = preload_host_experts(m)
        {
            tracing::warn!(target: "strata::device", error = %e, "host expert cache preload after a shrink failed");
        }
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
        *self
            .expert_resident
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
                *c = decayed(*c);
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
        if let LoadedModel::Qwen4(m) = &seq.model {
            let c = m.cpu_pool_counts();
            if c.jobs > 0 {
                tracing::debug!(target: "strata::engine", layers = c.layers, host_routed = c.host_routed, taken = c.taken,
                    left = c.left_to_device(), jobs = c.jobs, job_ms = c.job_ns / 1_000_000, "CPU expert pool counters");
            }
        }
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
        crate::engine::lock_recover(&self.model).is_some()
    }

    fn governs_vram(&self) -> bool {
        self.tier.vram_governor
    }

    /// ADR 0056 G3 (S19-R158): samples the card while no request holds the sequence and applies the policy's shrink or
    /// grow through the in-place resize, which re-measures the card under the lock.
    fn governor_tick(&self) {
        if !self.tier.vram_governor {
            return;
        }
        let Some(loaded) = self
            .model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        else {
            return;
        };
        if loaded.probe.is_open() {
            return;
        }
        let (free, total, resident) = {
            let Ok(guard) = loaded.seq.try_lock() else {
                return;
            };
            let hip = guard.model.hip();
            if !hip.expert_placed() {
                return;
            }
            let Ok(free) = hip.free_bytes_now() else {
                return;
            };
            let resident = self
                .expert_resident
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .unwrap_or_else(|| hip.expert_placement_report().resident_bytes);
            (free as u64, hip.info().total_bytes as u64, resident)
        };
        drop(loaded);
        let ours = strata_hip::live_device_bytes();
        let others = vram_governor::held_by_others(total, free, ours);
        let reserve = self.governor_reserve.load(Ordering::Relaxed);
        let room_to_ceiling = self
            .expert_ceiling
            .unwrap_or(u64::MAX)
            .min(self.routed_expert_bytes())
            .saturating_sub(resident);
        let now = self.governor_clock.elapsed().as_secs_f64();
        let action = self
            .governor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .observe(now, free, others, reserve, room_to_ceiling);
        let out = match action {
            crate::vram_governor::Action::Hold => return,
            crate::vram_governor::Action::Shrink(_) => self
                .resize_in_place_by(reserve >> 20, |free, _| {
                    vram_governor::up_to_reserve(free, reserve)
                }),
            crate::vram_governor::Action::Grow(b) => self
                .resize_in_place_by(reserve >> 20, |free, _| {
                    vram_governor::grow_above_reserve(b, free, reserve)
                }),
        };
        self.governor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .resized(self.governor_clock.elapsed().as_secs_f64());
        match out {
            Ok(Some(v))
                if ["freed_mib", "added_mib"]
                    .iter()
                    .any(|k| v.get(*k).and_then(serde_json::Value::as_u64).unwrap_or(0) > 0) =>
            {
                self.governor_resizes.fetch_add(1, Ordering::Relaxed);
                tracing::info!(target: "strata::device", ?action, others_mib = others >> 20,
                    report = %v, "governor resize");
            }
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(target: "strata::device", ?action, error = %e, "governor resize failed")
            }
        }
    }

    /// `POST /v1/vram` (S08-R016): leave `reserve_mib` free on the card by moving routed experts between video memory and
    /// pinned host memory. A model placed per expert (ADR 0021) is resized in place ([`Self::resize_in_place`]); any other
    /// model is reloaded. The model is reloaded with the new expert budget (every layer on the device); the budget is
    /// the free memory with the model unloaded, minus the reserve and what the load needs besides experts
    /// ([`reload_expert_budget`]). An unloaded engine keeps the new budget for its next load.
    fn resize_expert_cache(&self, reserve_mib: u64) -> Result<serde_json::Value, String> {
        if self.tier.vram_governor {
            // S19-R156: the POST sets the governor's reserve; a loaded model settles to it within the ceiling, and an
            // unloaded engine's next load sizes to it
            self.governor_reserve
                .store(reserve_mib.saturating_mul(1 << 20), Ordering::Relaxed);
            if !self.is_loaded() {
                return Ok(serde_json::json!({
                    "status": "not loaded",
                    "reserve_mib": reserve_mib,
                    "governor": true,
                    "note": "the next load sizes the expert cache to this reserve"
                }));
            }
            return Ok(self.settle_expert_cache(0)?.unwrap_or_else(|| {
                serde_json::json!({ "status": "held", "in_place": true, "reserve_mib": reserve_mib })
            }));
        }
        if let Some(done) = self.resize_in_place(reserve_mib)? {
            return Ok(done);
        }
        let was_loaded = self.is_loaded();
        let _ = self.unload();
        let hip = Hip::open().map_err(|e| format!("VRAM: {e}"))?;
        let free = hip.info().free_bytes as u64;
        drop(hip);
        let set = GgufSet::open(&self.file).map_err(|e| format!("VRAM: {e}"))?;
        let (_, expert) = expert_split_bytes(&set);
        let reserve = reserve_mib.saturating_mul(1 << 20);
        let budget = reload_expert_budget(&set, free, reserve, self.context, self.kv_format);
        *self
            .expert_vram
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(budget);
        if !was_loaded {
            // no model is loaded: keep the budget for the next load instead of loading one here
            return Ok(serde_json::json!({
                "status": "not loaded",
                "reserve_mib": reserve_mib,
                "expert_cache_mib": budget >> 20,
                "expert_cache_full_mib": expert >> 20,
                "note": "applied when the model loads"
            }));
        }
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
        crate::hook::before_load(&self.before_load).map_err(EngineError::Failed)?;
        let _load =
            tracing::info_span!(target: "strata::load", "load", model = %self.name).entered();
        let began = std::time::Instant::now();
        // computed first, so the route totals are not locked for the whole load
        let placement = placement_profile(
            &self.tier,
            &self.routes.lock().unwrap_or_else(PoisonError::into_inner),
        );
        let expert_vram = if self.tier.vram_governor {
            // ADR 0056: sized from the reserve now, against what the card has free at this load
            let set = GgufSet::open(&self.file).map_err(|e| EngineError::Failed(e.to_string()))?;
            Some(
                governed_expert_budget(
                    &set,
                    self.governor_reserve.load(Ordering::Relaxed),
                    self.expert_ceiling,
                    self.context,
                    self.kv_format,
                )
                .map_err(|e| EngineError::Failed(e.to_string()))?,
            )
        } else {
            *self
                .expert_vram
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        let loaded = Loaded::open(
            &self.file,
            self.context,
            self.reserve_bytes,
            self.cap_bytes,
            expert_vram,
            self.kv_resident,
            self.kv_format,
            self.rope,
            self.tier.counts(),
            placement,
            self.tier.segment_mib,
            self.tier.fast,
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
        loaded.apply_cpu_pool_default(self.options.spec_draft > 0);
        if self.tier.vram_governor {
            warm_up(&loaded, self.options.spec_draft).map_err(EngineError::Failed)?;
        }
        *crate::engine::lock_recover(&self.model) = Some(Arc::new(loaded));
        *self
            .expert_resident
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.settle_expert_cache(crate::vram_governor::MIN_GROW_BYTES)
            .map_err(EngineError::Failed)?;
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
        let vocab = vocab_rows(loaded.view, self.tok.vocab_size());
        crate::slots::check_save(seq.history.len(), seq.failed, seq.last.len(), vocab)?;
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
                let vocab = vocab_rows(loaded.view, self.tok.vocab_size());
                if let Err(e) = crate::slots::check_restored(logits.len(), vocab) {
                    // the file's state is in already: the next request starts over
                    seq.failed = true;
                    return Err(e);
                }
                let info = SlotInfo {
                    tokens: ids.len(),
                    bytes: bytes.len() as u64,
                };
                // the restored session is a saved session too (S19-R105): a repeat of its prompt reuses it
                if seq.is_recurrent() {
                    self.snapshots
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(ids.clone(), bytes, false);
                }
                seq.history = ids;
                seq.last = logits;
                seq.last_on_device = false;
                seq.failed = false;
                Ok(info)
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

    fn teacher_logits(
        &self,
        tokens: &[u32],
        sink: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        // the largest verify window of the model-side head buffers (`MAX_VERIFY_ROWS` in `strata-hip`)
        const WINDOW: usize = 8;
        if tokens.len() > self.context {
            return Err(EngineError::ContextFull {
                pos: tokens.len(),
                max: self.context,
            });
        }
        let _end = RequestEnd(self);
        self.load()?;
        let loaded = self.loaded()?;
        let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = &mut *guard;
        let _scope = seq.model.hip().begin_request();
        let _ = seq.model.take_expert_stats();
        seq.reset();
        let mut at = 0;
        for chunk in tokens.chunks(WINDOW) {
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
        if let Some(m) = seq.model.qwen4_emu_counts() {
            let (zeroed, seen) = m.map_err(|e| seq.engine_error(e))?;
            tracing::info!(
                target: "strata::engine",
                "STRATA_EMU_UP_TAU: zeroed {zeroed} of {seen} routed expert channels ({:.2}%)",
                zeroed as f64 * 100.0 / seen.max(1) as f64
            );
        }
        Ok(())
    }

    fn generate(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        // the expert tier's request-end work runs when this returns, on every path, after the generation's lock is gone
        let _end = RequestEnd(self);
        check_request(req, self.context)?;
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
        // MTP drafting (S19-R116): only qwen4exp has a draft head
        let mtp = if matches!(seq.model, LoadedModel::Qwen4(_)) && self.options.spec_draft > 0 {
            match self.mtp_source(&loaded)? {
                Some(set) => Some(MtpSource {
                    set,
                    draft_ids: self.mtp_subset_ids(&loaded)?,
                }),
                None => None,
            }
        } else {
            None
        };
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
        // ADR 0056 G2: the card's free memory and our own counted device bytes around a request, so an allocation a request
        // makes (ours, or the runtime's: kernel code objects, BLAS workspaces) shows in the debug log
        let vram = |at: &str, hip: &Hip| {
            if tracing::enabled!(target: "strata::device", tracing::Level::DEBUG) {
                tracing::debug!(target: "strata::device", at,
                    free_mib = hip.free_bytes_now().map_or(0, |b| b >> 20),
                    ours_mib = strata_hip::live_device_bytes() >> 20, "request vram");
            }
        };
        vram("begin", seq.model.hip());
        // ADR 0056 G4 (S19-R159): a governed request carries the in-request guard
        seq.guard = self.tier.vram_governor.then(|| PassGuard {
            reserve: self.governor_reserve.load(Ordering::Relaxed),
            counts: resize_counts(
                &self.tier,
                &self.routes.lock().unwrap_or_else(PoisonError::into_inner),
            ),
            every: Duration::from_micros(self.guard_every_us.load(Ordering::Relaxed)),
            last: None,
            shrinks: 0,
            freed: 0,
            resident: None,
        });
        seq.device_topk = !self.options.no_device_topk;
        // the HIP sequence counts its own device steps (`Seq::adapt_tokens`)
        let out = run_request(&ctx, seq, req, cancel, on_token, &mut 0);
        vram("end", seq.model.hip());
        if let Some(g) = seq.guard.take()
            && g.shrinks > 0
        {
            self.emergency_shrinks
                .fetch_add(u64::from(g.shrinks), Ordering::Relaxed);
            if let Some(r) = g.resident {
                *self
                    .expert_resident
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(r);
                *self
                    .expert_vram
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(r);
            }
            self.governor
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .resized(self.governor_clock.elapsed().as_secs_f64());
            tracing::warn!(target: "strata::device", shrinks = g.shrinks, freed_mib = g.freed >> 20,
                "the request ran below the VRAM reserve; experts were demoted mid-request");
        }
        out
    }
}

/// The weight of the base profile against the learned counts in a placement ([`Profile::blend`]). In the replay of four
/// days of real routing (`research/upstream-speed-gap.md`) 0.25 and 0.5 tied on the mean (0.380 / 0.378
/// device coverage against the pack's 0.302); 0.5 kept the domain-shift session closest to the pack, so it is the default.
///
/// [`Profile::blend`]: strata_engine::expert_plan::Profile::blend
const LEARNED_BLEND_WEIGHT: f64 = 0.5;

/// The learned route-counts file beside `device.expert_profile_save`.
fn counts_path(profile_save: &Path) -> PathBuf {
    let mut p = profile_save.as_os_str().to_owned();
    p.push(".counts");
    PathBuf::from(p)
}

/// The route totals a new engine starts from: the lifetime counts an earlier run saved beside `device.expert_profile_save`
/// (upstream's `--expert-profile-save` keeps what the tier learned across restarts), when their dimensions are the
/// model's; otherwise empty. A missing or unreadable file only logs.
fn seeded_routes(tier: &HipTier, set: &GgufSet) -> RouteTotals {
    let Some(save) = &tier.profile_save else {
        return RouteTotals::default();
    };
    let path = counts_path(save);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return RouteTotals::default(),
        Err(e) => {
            tracing::warn!(target: "strata::engine", path = %path.display(), "learned route counts not read: {e}");
            return RouteTotals::default();
        }
    };
    let dims = cold_start_profile(set)
        .ok()
        .map(|p| (p.n_layers, p.n_expert));
    match strata_engine::expert_plan::counts_from_bytes(&bytes) {
        Ok((l, e, counts)) if Some((l, e)) == dims => {
            tracing::info!(target: "strata::engine", path = %path.display(),
                routed = counts.iter().sum::<u64>(), "learned route counts loaded");
            // only the never-decayed totals: the adaptive pass's recent counts start empty, as before
            RouteTotals {
                n_layers: l as usize,
                n_expert: e as usize,
                slots: 0,
                counts: Vec::new(),
                lifetime: counts,
            }
        }
        Ok((l, e, _)) => {
            tracing::warn!(target: "strata::engine", path = %path.display(),
                "learned route counts are for {l} x {e} experts, not this model: ignored");
            RouteTotals::default()
        }
        Err(e) => {
            tracing::warn!(target: "strata::engine", path = %path.display(), "learned route counts ignored: {e}");
            RouteTotals::default()
        }
    }
}

/// The ranking a load places by: once counts are learned (this process's, which carry across an idle unload, or a
/// saved run's), their never-decayed totals blended over the configured profile, or alone over a cold-start ranking
/// (which holds no routing: blending over it gave the low-numbered experts of every layer half the top shares);
/// otherwise the configured or cold-start profile.
fn placement_profile(
    tier: &HipTier,
    routes: &RouteTotals,
) -> Option<Arc<strata_engine::expert_plan::Profile>> {
    let base = tier.profile.as_ref()?;
    if !strata_gguf::switch::default_on("STRATA_EXPERT_LEARNED_PLACEMENT") {
        return Some(Arc::clone(base));
    }
    let dims = base.n_layers as usize * base.n_expert as usize;
    if routes.lifetime.len() != dims || routes.lifetime.iter().all(|&c| c == 0) {
        return Some(Arc::clone(base));
    }
    let weight = if tier.cold_start {
        0.0
    } else {
        LEARNED_BLEND_WEIGHT
    };
    Some(Arc::new(base.blend(&routes.lifetime, weight)))
}

/// The warm-up of a governed load (ADR 0056 G2, S19-R153): one prompt piece of a fixed token and one decode step (and,
/// with drafting on, a rollback point and a verify window of `spec_draft + 1` rows), then the sequence is reset and the
/// expert counts the warm-up made are dropped. A request grows scratch on first use (the fp16 GEMM's, the rope tables)
/// and the runtime loads a kernel's code object on its first launch; after this they are on the card before the settle
/// measures it, and the handle is sealed: a later allocation outside a declared scope is counted (S19-R155).
///
/// # Errors
/// A device error of the warm-up; the load then fails.
fn warm_up(loaded: &Loaded, spec_draft: usize) -> Result<(), String> {
    let began = Instant::now();
    let mut guard = loaded.seq.lock().unwrap_or_else(PoisonError::into_inner);
    let seq = &mut *guard;
    let hip_free = |seq: &Seq| seq.model.hip().free_bytes_now().map_or(0, |b| b >> 20);
    let free_before = hip_free(seq);
    let rows = seq
        .prefill_piece()
        .min(seq.context.saturating_sub(2))
        .max(1);
    let run = |seq: &mut Seq| -> Result<(), strata_hip::HipError> {
        seq.prefill(&vec![0; rows])?;
        seq.step(0)?;
        if spec_draft > 0 && seq.device_mark() {
            let n = (spec_draft + 1).min(seq.context.saturating_sub(rows + 1));
            if n > 0 {
                seq.window(&vec![0; n])?;
            }
        }
        Ok(())
    };
    // the warm-up's tokens are not traffic: the adaptive interval counts from where it was
    let adapt_tokens = seq.adapt_tokens;
    let out = run(seq);
    seq.adapt_tokens = adapt_tokens;
    DeviceSeq::reset(seq);
    let _ = seq.model.take_expert_stats();
    let _ = seq.model.take_route_counts();
    out.map_err(|e| format!("device warm-up: {e}"))?;
    if seq.failed {
        return Err("device warm-up: the sequence did not reset".into());
    }
    seq.model.hip().seal();
    tracing::info!(target: "strata::device", rows,
        seconds = (began.elapsed().as_secs_f64() * 1e3).round() / 1e3,
        took_mib = free_before.saturating_sub(hip_free(seq)), "device warmed up");
    Ok(())
}

/// The counts a resize ranks the experts by (ADR 0021 D10): the recent route counts once the device has counted any
/// traffic; before that (right after a load, where only the saved totals are seeded) the load placement's own ranking,
/// as scores (the hottest expert of `n` ranked scores `n`, unranked experts 0). Without the fallback a resize right after
/// a load saw no counts and took the lowest expert ids (ADR 0056 G1: a settle grow of 7 GB then decoded at ~40 tok/s
/// against ~77 for the load's placement).
fn resize_counts(tier: &HipTier, routes: &RouteTotals) -> Vec<u64> {
    if routes.counts.iter().any(|&c| c > 0) {
        return routes.counts.clone();
    }
    let Some(profile) = placement_profile(tier, routes) else {
        return routes.counts.clone();
    };
    ranking_scores(&profile)
}

/// A profile's ranking as per-expert scores, layer-major: the first of `n` ranked experts scores `n`, the last 1, and an
/// expert the ranking leaves out 0.
fn ranking_scores(profile: &strata_engine::expert_plan::Profile) -> Vec<u64> {
    let n_expert = profile.n_expert as usize;
    let mut scores = vec![0u64; profile.n_layers as usize * n_expert];
    let n = profile.ranked.len() as u64;
    for (i, &(l, e)) in profile.ranked.iter().enumerate() {
        if let Some(s) = scores.get_mut(l as usize * n_expert + e as usize) {
            *s = n - i as u64;
        }
    }
    scores
}

/// The stored bytes of a model file's tensors, split as `(non-expert, routed experts)` (the `_exps.` tensors).
fn expert_split_bytes(set: &GgufSet) -> (u64, u64) {
    let (mut non_expert, mut expert) = (0u64, 0u64);
    for name in set.tensor_names() {
        let bytes = set.tensor_data(name).map_or(0, |d| d.len() as u64);
        if name.contains("_exps.") {
            expert += bytes;
        } else {
            non_expert += bytes;
        }
    }
    (non_expert, expert)
}

/// The non-expert bytes a load puts on the device, estimated from the file: every non-expert tensor but the ones the
/// engines read from host memory, the per-layer embeddings (`per_layer_token_embd.*`, streamed, 14.6 GB of the Qwen4
/// 35B pack) and the token embedding when the file has a separate `output.weight` (a host gather then). It errs high for
/// an engine that keeps other tensors on the host (ADR 0056 G1).
fn device_non_expert_bytes(set: &GgufSet) -> u64 {
    let separate_output = set.tensor_info("output.weight").is_some();
    set.tensor_names()
        .filter(|n| {
            !n.contains("_exps.")
                && !n.starts_with("per_layer_token_embd")
                && !(separate_output && *n == "token_embd.weight")
        })
        .map(|n| set.tensor_data(n).map_or(0, |d| d.len() as u64))
        .sum()
}

/// The allowance a governed load adds to the non-expert weights for the rest of its fixed device bytes: the KV cache, the
/// chunk buffers and the scratch (ADR 0056 G1, S19-R149). It errs high on purpose: the settle after the load grows the
/// cache back into whatever it over-reserved, while a low estimate would eat into other programs' memory during the load.
pub(crate) const GOVERNED_LOAD_ALLOWANCE: u64 = 2560 << 20;

/// The KV cache a governed load adds for `context` tokens (S19-R160), from the file's attention metadata: the layers that
/// keep a cache (all, or the non-recurrent ones of `attention.recurrent_layers`), the KV heads (the largest of a per-layer
/// array), the key and value lengths (default the embedding width over the heads) and the indexer's key length. Zero
/// when the file has no `attention.head_count_kv`: the fixed allowance then stands alone, as before.
fn governed_kv_estimate(set: &GgufSet, context: usize, kv_format: KvFormat) -> u64 {
    let Some(arch) = set.get_str("general.architecture") else {
        return 0;
    };
    let key = |k: &str| set.get(&format!("{arch}.{k}"));
    let num = |k: &str| key(k).and_then(strata_gguf::Value::as_u64);
    let kv_heads = match key("attention.head_count_kv") {
        Some(strata_gguf::Value::Array(v)) => v.iter().filter_map(strata_gguf::Value::as_u64).max(),
        Some(v) => v.as_u64(),
        None => None,
    };
    let Some(kv_heads) = kv_heads.filter(|&h| h > 0) else {
        return 0;
    };
    let blocks = num("block_count").unwrap_or(0);
    let attn_layers = match key("attention.recurrent_layers") {
        Some(strata_gguf::Value::Array(v)) => v
            .iter()
            .filter(|x| matches!(x, strata_gguf::Value::Bool(false)))
            .count() as u64,
        _ => blocks,
    };
    let heads = num("attention.head_count").filter(|&h| h > 0).unwrap_or(1);
    let head_dim = num("embedding_length").unwrap_or(0) / heads;
    let shape = crate::vram_governor::KvShape {
        attn_layers,
        kv_heads,
        key_len: num("attention.key_length").unwrap_or(head_dim),
        value_len: num("attention.value_length").unwrap_or(head_dim),
        index_key_len: num("attention.indexer.key_length").unwrap_or(0),
    };
    let (k, v) = match kv_format {
        KvFormat::F32 => (4000, 4000),
        KvFormat::F16 => (2000, 2000),
        KvFormat::Int8 => (1125, 1125),
        KvFormat::Q4 => (625, 625),
        KvFormat::K8V4 => (1125, 625),
    };
    crate::vram_governor::kv_bytes_estimate(shape, context as u64, k, v)
}

/// What a reload without the governor allows for scratch buffers.
const RELOAD_SCRATCH: u64 = 128 << 20;

/// The expert budget of a reload that leaves `reserve` bytes of `free` (S08-R016 without the governor): the non-expert weights
/// that go to the card, the KV cache of `context` tokens and [`RELOAD_SCRATCH`] come first.
fn reload_expert_budget(
    set: &GgufSet,
    free: u64,
    reserve: u64,
    context: usize,
    kv_format: KvFormat,
) -> u64 {
    let fixed = device_non_expert_bytes(set)
        .saturating_add(governed_kv_estimate(set, context, kv_format))
        .saturating_add(RELOAD_SCRATCH);
    let (_, expert) = expert_split_bytes(set);
    crate::vram_governor::initial_expert_budget(free, reserve, fixed, None, expert)
}

/// The expert budget of a governed load (ADR 0056, S19-R149): the card's free memory now, minus the reserve, the
/// non-expert weights and [`GOVERNED_LOAD_ALLOWANCE`], capped by the ceiling and by the routed experts' bytes.
fn governed_expert_budget(
    set: &GgufSet,
    reserve: u64,
    ceiling: Option<u64>,
    context: usize,
    kv_format: KvFormat,
) -> Result<u64, HipLoadError> {
    let hip = Hip::open().map_err(|e| match e {
        strata_hip::HipError::Missing => HipLoadError::NoDevice,
        other => HipLoadError::Failed(other.to_string()),
    })?;
    let free = hip.info().free_bytes as u64;
    drop(hip);
    let (_, expert) = expert_split_bytes(set);
    let non_expert = device_non_expert_bytes(set);
    let kv = governed_kv_estimate(set, context, kv_format);
    let budget = crate::vram_governor::initial_expert_budget(
        free,
        reserve,
        non_expert
            .saturating_add(GOVERNED_LOAD_ALLOWANCE)
            .saturating_add(kv),
        ceiling,
        expert,
    );
    tracing::info!(target: "strata::device", free_mib = free >> 20, reserve_mib = reserve >> 20,
        non_expert_mib = non_expert >> 20, kv_mib = kv >> 20, budget_mib = budget >> 20, "governed expert budget");
    Ok(budget)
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
    let (n_all, n_expert) = (key("block_count")?, key("expert_count")?);
    // the engines drop a trailing next-token-prediction block (its tensors present) from the trunk
    let nextn = set
        .get_u64(&format!("{arch}.nextn_predict_layers"))
        .unwrap_or(0);
    let n_layers = if nextn > 0
        && nextn < n_all
        && set
            .tensor_info(&format!("blk.{}.nextn.eh_proj.weight", n_all - nextn))
            .is_some()
    {
        n_all - nextn
    } else {
        n_all
    };
    if u16::try_from(n_layers).is_err() || u16::try_from(n_expert).is_err() {
        return Err(HipLoadError::Unsupported(format!(
            "{n_layers} layers of {n_expert} experts: the profile's (layer, expert) ids are 16-bit"
        )));
    }
    // the profile is one (layer, expert) pair per cell: a hostile file could declare 65535 x 65535 cells and make the
    // planner allocate gigabytes. The largest real files are around 61 x 512, so this is far above any model.
    let cells = n_layers.saturating_mul(n_expert);
    if cells > 1 << 20 {
        return Err(HipLoadError::Unsupported(format!(
            "{n_layers} layers of {n_expert} experts: a profile above 1048576 cells is refused"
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

#[cfg(test)]
mod tests {
    use super::*;
    use strata_gguf::writer::write_gguf;

    #[test]
    fn a_decay_takes_an_eighth_of_any_total() {
        assert_eq!([0, 1, 7, 8, 9, 800].map(decayed), [0, 0, 6, 7, 7, 700]);
        let want = u128::from(u64::MAX) * 7 / 8;
        assert_eq!(u128::from(decayed(u64::MAX)), want);
    }

    /// The cold-start ranking of `layers x experts`: expert 0 of every layer, then expert 1, ...
    fn cold_ranking(layers: u16, experts: u16) -> strata_engine::expert_plan::Profile {
        strata_engine::expert_plan::Profile {
            n_layers: u32::from(layers),
            n_expert: u32::from(experts),
            slots: 0,
            ranked: (0..experts)
                .flat_map(|e| (0..layers).map(move |l| (l, e)))
                .collect(),
        }
    }

    // covers S08-R013 (a cold-start base carries no routing, so learned counts place alone)
    // covers S19-R150 (ADR 0056 G1: a resize right after a load ranks by the load placement)
    #[test]
    fn ranking_scores_put_the_hottest_first_and_leave_unranked_experts_at_zero() {
        let p = strata_engine::expert_plan::Profile {
            n_layers: 2,
            n_expert: 3,
            slots: 0,
            ranked: vec![(1, 2), (0, 0), (1, 0)],
        };
        assert_eq!(ranking_scores(&p), vec![2, 0, 0, 1, 0, 3]);
    }

    // covers S08-R016
    #[test]
    fn a_reload_budgets_what_goes_to_the_card() {
        use strata_gguf::Value;
        use strata_gguf::writer::TensorSpec;
        const KIB: u64 = 1 << 10;
        let tensor = |name: &str, kib: u64| TensorSpec {
            name: name.into(),
            dims: vec![kib * KIB / 4],
            ty: strata_gguf::GgmlType::F32,
            data: vec![0; (kib * KIB) as usize],
        };
        let meta = |k: &str, v: u32| (format!("m.{k}"), Value::U32(v));
        let bytes = write_gguf(
            &[
                ("general.architecture".into(), Value::Str("m".into())),
                meta("block_count", 1),
                meta("attention.head_count", 2),
                meta("attention.head_count_kv", 2),
                meta("attention.key_length", 4),
                meta("attention.value_length", 4),
            ],
            &[
                // read from host memory: not a cost on the card
                tensor("per_layer_token_embd.weight", 64),
                tensor("token_embd.weight", 8),
                tensor("output.weight", 8),
                tensor("blk.0.attn_q.weight", 4),
                tensor("blk.0.ffn_up_exps.weight", 32),
            ],
            32,
        );
        let set = GgufSet::from_bytes(bytes).unwrap();
        let kv = governed_kv_estimate(&set, 16, KvFormat::F32);
        assert!(kv > 0);
        let fixed = 12 * KIB + kv + RELOAD_SCRATCH;
        let budget = |free| reload_expert_budget(&set, free, 1000, 16, KvFormat::F32);
        // room for part of the experts, for all of them, and for none
        assert_eq!(budget(fixed + 1000 + 5 * KIB), 5 * KIB);
        assert_eq!(budget(u64::MAX), 32 * KIB);
        assert_eq!(budget(fixed + 1000), 0);
        assert_eq!(budget(0), 0);
    }

    // covers S19-R150
    #[test]
    fn resize_counts_fall_back_to_the_placement_ranking_until_traffic_is_counted() {
        let profile = strata_engine::expert_plan::Profile {
            n_layers: 1,
            n_expert: 3,
            slots: 0,
            ranked: vec![(0, 2), (0, 1)],
        };
        let tier = HipTier {
            profile: Some(Arc::new(profile)),
            ..HipTier::default()
        };
        let mut routes = RouteTotals::default();
        assert_eq!(resize_counts(&tier, &routes), vec![0, 1, 2]);
        routes.counts = vec![0, 0, 0];
        assert_eq!(
            resize_counts(&tier, &routes),
            vec![0, 1, 2],
            "all-zero counts are no traffic"
        );
        routes.counts = vec![5, 0, 1];
        assert_eq!(resize_counts(&tier, &routes), vec![5, 0, 1]);
        // no profile: the counts as they are
        assert_eq!(
            resize_counts(&HipTier::default(), &RouteTotals::default()),
            Vec::<u64>::new()
        );
    }

    #[test]
    fn a_cold_start_base_places_by_the_learned_counts_alone() {
        let (layers, experts) = (2u16, 4u16);
        // layer 0 routes to expert 3 and a little to 2, layer 1 to expert 1; experts 0 are never routed
        let mut lifetime = vec![0u64; 8];
        lifetime[3] = 900;
        lifetime[2] = 100;
        lifetime[4 + 1] = 700;
        let routes = RouteTotals {
            n_layers: 2,
            n_expert: 4,
            slots: 0,
            counts: Vec::new(),
            lifetime: lifetime.clone(),
        };
        let cold = HipTier {
            profile: Some(Arc::new(cold_ranking(layers, experts))),
            cold_start: true,
            vram_governor: false,
            adapt_every: Some(32),
            ..HipTier::default()
        };
        let placed = placement_profile(&cold, &routes).expect("a placement");
        // the counted experts by their counts, then the uncounted ones in the cold-start order
        assert_eq!(
            placed.ranked,
            vec![
                (0, 3),
                (1, 1),
                (0, 2),
                (0, 0),
                (1, 0),
                (0, 1),
                (1, 2),
                (1, 3)
            ]
        );
        // a configured profile keeps the blend: its first experts get a prior, so here the never-routed (0, 0) and (1, 0)
        // rank above the routed (0, 2), which is what the cold-start base must not do
        let configured = HipTier {
            cold_start: false,
            vram_governor: false,
            ..cold
        };
        let blended = placement_profile(&configured, &routes).expect("a placement");
        let want = cold_ranking(layers, experts).blend(&lifetime, LEARNED_BLEND_WEIGHT);
        assert_eq!(blended.ranked, want.ranked);
        assert_eq!(
            &blended.ranked[..5],
            &[(0, 3), (1, 1), (0, 0), (1, 0), (0, 2)]
        );
    }

    #[test]
    fn adapt_ticks_and_a_failure_mark_the_sequence_failed_without_appending() {
        assert_eq!((adapt_ticks(true, 5), adapt_ticks(false, 5)), (0, 5));
        let (mut h, mut t, mut f) = (vec![1, 2], 7, false);
        let e: Result<Vec<f32>, _> = Err(strata_hip::HipError::Invalid("x".into()));
        assert!(record(e, &mut h, &mut t, &mut f, &[3], 1).is_err() && f);
        assert_eq!((h.clone(), t), (vec![1, 2], 7));
        let ok = record(Ok(vec![9.0]), &mut h, &mut t, &mut f, &[3, 4], 2);
        assert_eq!(ok.ok(), Some(vec![9.0]));
        assert_eq!((h, t, f), (vec![1, 2, 3, 4], 9, true));
    }

    #[test]
    fn seq_slot_decode_round_trips_and_refuses_bad_states() {
        use strata_engine::attention::KvStore;
        use strata_engine::model::{LayerState, Qwen35Moe};
        use strata_engine::slotfile::Slot;
        use strata_hip::HipError;

        let set = GgufSet::from_bytes(strata_testkit::tiny_model_bytes(41, false)).unwrap();
        let m = Qwen35Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let ids = [5u32, 17, 3, 90];
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &ids).unwrap();
        let slot = |st: &SeqState, ids: &[u32]| Slot::encode_qwen35(&id, ids, st, &logits);
        let file = slot(&st, &ids);
        let back = slot_seq(&m, Slot::decode(&file, &id).unwrap()).unwrap();
        assert_eq!(slot(&back, &ids), file);

        let refused = |bytes: &[u8], says: &str| {
            let e = slot_seq(&m, Slot::decode(bytes, &id).unwrap())
                .err()
                .unwrap();
            assert!(matches!(&e, HipError::Unsupported(m) if m.contains(says)));
        };
        let mut bad = st.clone();
        let LayerState::Attn(c) = bad.layers.last_mut().unwrap() else {
            panic!("the last layer is attention");
        };
        let row = m.hp.head_dim * m.hp.n_head_kv;
        c.k = KvStore::from_f32(c.format, &vec![0.0; row], row);
        refused(&slot(&bad, &ids), "layer 3");
        let other = Slot::encode_qwen3(&id, &ids, &st, &logits);
        refused(&other, "another architecture");
        refused(&slot(&st, &ids[..3]), "position");
    }

    /// A profile is one (layer, expert) cell; 65535 x 65535 used to allocate ~17 GB.
    #[test]
    fn an_absurd_cold_start_profile_is_refused() {
        let bytes = write_gguf(
            &[
                (
                    "general.architecture".to_owned(),
                    strata_gguf::Value::Str("qwen3moe".into()),
                ),
                (
                    "qwen3moe.block_count".to_owned(),
                    strata_gguf::Value::U32(65_535),
                ),
                (
                    "qwen3moe.expert_count".to_owned(),
                    strata_gguf::Value::U32(65_535),
                ),
            ],
            &[],
            32,
        );
        let path =
            std::env::temp_dir().join(format!("strata-cold-profile-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let set = strata_gguf::GgufSet::open(&path).unwrap();
        let err = cold_start_profile(&set).unwrap_err().to_string();
        std::fs::remove_file(&path).unwrap();
        assert!(err.contains("1048576"), "{err}");
    }
}
