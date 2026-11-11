//! The device engine as a server engine (spec S19-R072): a `HybridEngine` of strata-gpu for qwen3moe, qwen2moe and
//! mixtral, a `Hybrid4Engine` for qwen4exp (S19-R095), or a `Hybrid35Engine` for qwen35moe (S19-R099), built only with the
//! `gpu` feature. Plain generation only; what it refuses is in S19-R073. The policy that chooses it is `device.rs`.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use strata_engine::arch::Arch;
use strata_engine::attention::KvUsage;
use strata_engine::model::ModelError;
use strata_engine::mtp::{MtpDrafter, MtpOptions, MtpSubsetHead, MtpTuning};
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{
    DecodeError, DecodeParams, Decoder, DraftAccept, Drafter, Ending, decode,
};
use strata_gguf::GgufSet;
use strata_gpu::{
    DevicePlacement, EngineError as DeviceError, EngineOptions, Gpu, GpuError, Hybrid4Engine,
    Hybrid35Engine, HybridEngine, LoadError, Placement, Split,
};
use strata_template::ChatTemplate;
use strata_tok::{SpecialTokens, Tokenizer};

use crate::device::Refusal;
use crate::engine::{
    Engine, EngineError, Finish, GenRequest, GenStats, LoadInfo, SlotFail, SlotInfo, StepStats,
    Timed,
};
use crate::spec_support::CountedDrafter;

/// How the device engine is built (S19-R071).
#[derive(Debug, Clone)]
pub struct GpuOptions {
    /// `Refuse` for `gpu` (the whole model on the device), `Auto` for `auto` (the largest leading prefix that fits).
    pub split: Split,
    /// Free device memory kept free, in bytes (`device.vram_reserve_mib`).
    pub reserve_bytes: u64,
    /// Hard cap on the device bytes (`device.vram_budget_mib`), `None` for no cap.
    pub cap_bytes: Option<u64>,
    /// Sampled tokens by Gumbel-max, as the CPU engine's `gumbel`.
    pub gumbel: bool,
    /// Longest prompt-lookup draft verified per step (0 = off; S19-R115). Used only when the live engine can window
    /// (a dense prefix with a CPU tail, or the whole model on the device since S19-R114's whole-model window head); a
    /// staged expert-cache engine keeps plain decoding.
    pub spec_draft: usize,
    /// Expert bytes the last device layer keeps resident (`device.expert_cache_mib`), `None` for all of them (ADR 0018
    /// slice 4). A correctness path with per-token readbacks, not a speed feature.
    pub expert_cache_bytes: Option<u64>,
    /// The MTP draft file (`--mtp`); `None` means the model file itself when it carries `mtp.*` tensors (S17-R006).
    /// Only `qwen4exp` has a draft head; the device runs the head on the CPU against the same weights (S19-R116).
    pub mtp_path: Option<std::path::PathBuf>,
    /// The KV residency window in cells (`--kv-resident`, S07-R005): the device keeps only the newest `window` cells of
    /// each layer and the older cells in host-visible memory. `None` is the full cache.
    pub kv_resident: Option<usize>,
    /// The draft head's token subset (`--mtp-draft-vocab`, S16-R007): the MTP drafter masks every logit outside it
    /// before picking. `None` allows the whole vocabulary.
    pub mtp_draft_vocab: Option<std::path::PathBuf>,
    /// The adaptive MTP draft length (S06 Part B, `speculation.adaptive`): the window follows the measured acceptance
    /// rate. Draft-only, so the text never changes.
    pub spec_adaptive: bool,
    /// The upstream sampled/MTP tuning switches (S06 Part B). Draft-only.
    pub mtp_tuning: MtpTuning,
    /// Device tokens between two adaptive expert-tier passes (`device.expert_adapt_every`, S08-R013); `None` is off.
    /// Needs `expert_cache_bytes`. A pass runs between requests, never inside one.
    pub expert_adapt_every: Option<u64>,
    /// Swaps per device layer and pass (`device.expert_adapt_max_swaps`, S08-R013).
    pub expert_adapt_max_swaps: usize,
    /// Where the learned routing profile is saved when the model unloads or the engine is dropped
    /// (`device.expert_profile_save`, S08-R013); `None` saves nothing. Needs `expert_cache_bytes`.
    pub expert_profile_save: Option<std::path::PathBuf>,
    /// Time between periodic saves of the learned profile to `expert_profile_save` (`device.expert_profile_save_every`,
    /// S08-R013). Checked at a request's start, like the adaptation pass. `None` is off; zero is off too (the profile is
    /// then saved only on unload and drop). Setting it at all needs `expert_profile_save` (refused at load otherwise).
    pub expert_profile_save_every: Option<std::time::Duration>,
}

/// The default swaps per layer and adaptive pass (S08-R013). Not measured: upstream's default is 96 per pass for its
/// own cache sizes, and a synthetic test cache has 8 experts per layer.
pub const DEFAULT_EXPERT_ADAPT_MAX_SWAPS: usize = 8;

/// A model on the device behind the server's `Engine` trait (S19-R072).
pub struct GpuBackedEngine {
    /// The adapter: owned by a dense engine, leaked for qwen4exp and qwen35moe (see [`Adapter`]). Declared before `live`,
    /// so the device buffers of the engine are dropped first.
    gpu: Adapter,
    /// The mapped file. Leaked once per engine, for the same reason as `gpu`.
    set: &'static GgufSet,
    /// The MTP draft file, mapped and leaked at open (`--mtp`, S19-R116); `None` for prompt lookup only.
    mtp: Option<&'static GgufSet>,
    /// The MTP draft head's token subset (S16-R007), when a `--mtp-draft-vocab` file was given.
    mtp_draft_ids: Option<Vec<u32>>,
    /// The gathered subset head cached across requests (S16-R007).
    mtp_subset: Mutex<Option<std::sync::Arc<MtpSubsetHead>>>,
    arch: Arch,
    name: String,
    path: String,
    context: usize,
    options: GpuOptions,
    tok: Tokenizer,
    template: ChatTemplate,
    stop: Vec<u32>,
    /// The device engine while loaded; `None` after `unload` (and `load` builds it again).
    live: Mutex<Option<Live>>,
    /// The logits of the last step of the live sequence, for a slot save (S19-R103): the token ids come from the
    /// engine's own history, the logits from the server's decode loop.
    session: Mutex<Option<Vec<f32>>>,
    /// Saved sessions of the recurrent engines, newest last (S19-R105): the `qwen4exp`/`qwen35moe` state cannot be
    /// rolled back, so a request that shares a prefix with one of them restores it rather than reading the prefix
    /// again. Bounded by [`SNAPSHOT_ENTRIES`] and [`SNAPSHOT_BYTES`]; dropped with the model.
    snapshots: Mutex<Vec<Snapshot>>,
    /// What the last build reported about itself (S23-R017).
    load_info: Mutex<Option<LoadInfo>>,
    /// Placement retries summed over every load of this engine, so the metric stays monotonic across reloads.
    oom_total: std::sync::atomic::AtomicU64,
    /// Device tokens stepped since the last adaptive expert-tier pass (S08-R013); a pass runs at a request's start
    /// once this reaches `expert_adapt_every`.
    adapt_tokens: AtomicU64,
    /// Expert swaps the adaptive tier has made since the engine was opened (S08-R013).
    expert_swaps: AtomicU64,
    /// When the learned profile was last saved, or when the engine was opened (S08-R013): the periodic save of
    /// `device.expert_profile_save_every` is due one interval after it.
    last_profile_save: Mutex<std::time::Instant>,
    /// The routing counts of the last device engine that was unloaded, seeded into the next build so one learned
    /// tier spans the unloads and reloads of the model (S08-R013). Empty until the first unload.
    carried_counts: Mutex<Vec<Vec<u64>>>,
}

/// How many saved sessions the recurrent device engines keep (S19-R105), as the CPU engine's snapshot count
/// (`DEFAULT_PROMPT_CACHE`, S10-R005): a prompt end and an end of reply per conversation.
const SNAPSHOT_ENTRIES: usize = 6;
/// The byte budget of those sessions (S19-R105), as the CPU engine's snapshot budget (S10-R005): a `qwen4exp` session
/// is around 120 MB on the real pack, so two fit and several small-model sessions do.
const SNAPSHOT_BYTES: usize = 1 << 30;

/// The adapter of one engine. The qwen4exp and qwen35moe engines borrow their adapter for `'static` (they hold the device
/// side of the layers), so that adapter is leaked, once per engine; the dense engines borrow only for the call and the
/// adapter is dropped with the engine, as before.
enum Adapter {
    Owned(Box<Gpu>),
    Leaked(&'static Gpu),
}

impl Adapter {
    fn get(&self) -> &Gpu {
        match self {
            Self::Owned(g) => g.as_ref(),
            Self::Leaked(g) => g,
        }
    }
}

/// The device stack of one model: the dense-layer engine of qwen3moe, qwen2moe and mixtral (S19-R072), the qwen4exp
/// engine (S19-R095), or the qwen35moe engine (S19-R099). All are greedy and plain: the same calls serve any of them.
enum Live {
    Dense(Box<HybridEngine<'static>>),
    Qwen4(Box<Hybrid4Engine<'static>>),
    Qwen35(Box<Hybrid35Engine<'static>>),
}

/// Runs one expression on whichever device engine is live (every variant has the method). The match has no wildcard
/// arm, so a new variant is a compile error here.
macro_rules! each_live {
    ($self:expr, $h:ident => $body:expr) => {
        match $self {
            Live::Dense($h) => $body,
            Live::Qwen4($h) => $body,
            Live::Qwen35($h) => $body,
        }
    };
}

impl Live {
    /// One token through the device; the logits of the position.
    fn step(&mut self, gpu: &Gpu, token: u32) -> Result<Vec<f32>, DeviceError> {
        match self {
            Self::Dense(h) => h.step_logits(gpu, token).map(|(_, logits)| logits),
            Self::Qwen4(h) => h.step_logits(token).map(|(_, logits)| logits),
            Self::Qwen35(h) => h.step_logits(token).map(|(_, logits)| logits),
        }
    }

    fn reset(&mut self) {
        each_live!(self, h => h.reset())
    }

    fn placement(&self) -> Placement {
        each_live!(self, h => h.placement())
    }

    fn layers(&self) -> usize {
        each_live!(self, h => h.layers())
    }

    /// Whether the device was lost (the sequence then runs on the CPU, S19-R065).
    fn lost(&self) -> bool {
        each_live!(self, h => h.device_lost().is_some())
    }

    /// The expert-cache counters since the last call (S23-R012); only the dense engines have an expert cache.
    fn take_expert_stats(&mut self) -> Option<strata_gpu::ExpertStats> {
        match self {
            Self::Dense(h) => h.take_expert_stats(),
            Self::Qwen4(_) | Self::Qwen35(_) => None,
        }
    }

    /// The phase split of the per-token path since the last call (S23-R010). Every device engine times its per-token
    /// path (the dense, `qwen4exp` and `qwen35moe` engines); the server's decode timer reads it.
    fn take_phases(&mut self) -> Option<[f64; 4]> {
        each_live!(self, h => Some(h.take_phase_secs()))
    }

    fn split_k(&self) -> usize {
        each_live!(self, h => h.split_k())
    }

    /// The tokens of the live sequence, in order.
    fn history(&self) -> &[u32] {
        each_live!(self, h => h.history())
    }

    /// The KV bytes the sequence holds now, by place (S23-R018). Every device engine reports both places (the recurrent
    /// ones count their attention layers only).
    fn kv_usage(&self) -> KvUsage {
        each_live!(self, h => h.kv_usage())
    }

    /// Whether this engine is one of the recurrent two (`qwen4exp`, `qwen35moe`): no `truncate_to`, so a prefix is
    /// reused from a snapshot instead (S19-R105).
    fn is_recurrent(&self) -> bool {
        matches!(self, Self::Qwen4(_) | Self::Qwen35(_))
    }

    /// Whether an earlier error left the sequence failed (D7).
    fn is_failed(&self) -> bool {
        match self {
            Self::Dense(_) => false, // the dense path recovers through `truncate_to`'s SequenceFailed
            Self::Qwen4(h) => h.is_failed(),
            Self::Qwen35(h) => h.is_failed(),
        }
    }

    /// The session as a slot file, for the snapshot cache (S19-R105). `None` for the dense engines (their reuse is
    /// S19-R101's rollback, no snapshots needed).
    fn snapshot_bytes(&self, logits: &[f32]) -> Option<Result<Vec<u8>, DeviceError>> {
        match self {
            Self::Qwen4(h) => Some(h.slot_bytes(logits)),
            Self::Qwen35(h) => Some(h.slot_bytes(logits)),
            Self::Dense(_) => None,
        }
    }

    /// Installs a snapshot's state and returns its logits (S19-R105). The bytes are the engine's own `slot_bytes`.
    fn load_snapshot(&mut self, bytes: &[u8]) -> Result<Vec<f32>, DeviceError> {
        match self {
            Self::Qwen4(h) => h.load_slot(bytes).map(|(_, logits)| logits),
            Self::Qwen35(h) => h.load_slot(bytes).map(|(_, logits)| logits),
            Self::Dense(_) => Err(DeviceError::Gpu(GpuError::Unsupported(
                "snapshots are for the recurrent engines".into(),
            ))),
        }
    }
}

/// One saved session of a recurrent device engine (S19-R105): the token ids it covers and the engine's own slot bytes
/// (state plus the logits after the last fed token), ready for `load_slot`.
struct Snapshot {
    ids: Vec<u32>,
    bytes: Vec<u8>,
    /// A schedule checkpoint (a `strata_prefix` pin, S10-R011) rather than a prompt-end or reply-end session; reuse
    /// from one reports the `checkpoint` kind (S23-R014), as the CPU engine's checkpoints do.
    checkpoint: bool,
}

impl GpuBackedEngine {
    /// Opens `path` on the first adapter and builds the device stack (S19-R069, S19-R071). The device load happens
    /// here, so the choice is made on what the device has; `before_load` runs first (S13-R006).
    ///
    /// # Errors
    /// [`Refusal`] with the reason: the hook failed, no adapter, the file cannot be read, the architecture or a tensor
    /// type has no device form, the free memory is unknown or too small, or the device failed.
    pub fn open(
        path: &Path,
        name: &str,
        context: usize,
        options: GpuOptions,
        before_load: &[String],
    ) -> Result<Self, Refusal> {
        let began = std::time::Instant::now();
        if options.kv_resident.is_some() && options.expert_cache_bytes.is_some() {
            return Err(Refusal::Option(
                "a KV residency window and an expert cache together (the staged expert-cache executor has no per-token \
                 window path, S07-R005)"
                    .into(),
            ));
        }
        if options.expert_cache_bytes.is_none()
            && (options.expert_adapt_every.is_some()
                || options.expert_profile_save.is_some()
                || options.expert_profile_save_every.is_some())
        {
            return Err(Refusal::Option(
                "device.expert_adapt_every, device.expert_profile_save and device.expert_profile_save_every need \
                 device.expert_cache_mib: the adaptive tier swaps the experts of an expert cache (S08-R013)"
                    .into(),
            ));
        }
        if options.expert_profile_save_every.is_some() && options.expert_profile_save.is_none() {
            // the periodic save writes to the file `device.expert_profile_save` names; without that path there is
            // nowhere to write, so refuse rather than save nothing silently (S08-R013)
            return Err(Refusal::Option(
                "device.expert_profile_save_every needs device.expert_profile_save: the periodic save writes the \
                 profile file that key names, and without a path there is nowhere to write it (S08-R013)"
                    .into(),
            ));
        }
        if !before_load.is_empty() {
            let out =
                crate::hook::run(before_load, Duration::from_secs(120)).map_err(Refusal::Failed)?;
            if !out.trim().is_empty() {
                tracing::info!(target: "strata::load", "before_load hook output: {}", out.trim());
            }
        }
        let gpu = Gpu::new(false)
            .map_err(|e| Refusal::Failed(e.to_string()))?
            .ok_or(Refusal::NoAdapter)?;
        let file_err =
            |e: &dyn std::fmt::Display| Refusal::Failed(format!("{}: {e}", path.display()));
        let set = GgufSet::open(path).map_err(|e| file_err(&e))?;
        set.check_complete().map_err(|e| file_err(&e))?;
        let arch = Arch::from_gguf(&set).map_err(|e| Refusal::Architecture(e.to_string()))?;
        let gpu = if matches!(arch, Arch::Qwen4Exp | Arch::Qwen35Moe) {
            Adapter::Leaked(Box::leak(Box::new(gpu)))
        } else {
            Adapter::Owned(Box::new(gpu))
        };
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
                // the model's vocabulary (the embedding rows), not the tokenizer's, bounds the ids
                let n_vocab = set
                    .tensor_info("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .unwrap_or(tok.vocab_size() as u64) as usize;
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
        let engine = Self {
            gpu,
            set,
            mtp,
            mtp_draft_ids,
            mtp_subset: Mutex::new(None),
            arch,
            name: name.to_owned(),
            path: path.display().to_string(),
            context,
            options,
            tok,
            template,
            stop: special.eog,
            live: Mutex::new(None),
            session: Mutex::new(None),
            snapshots: Mutex::new(Vec::new()),
            load_info: Mutex::new(None),
            oom_total: std::sync::atomic::AtomicU64::new(0),
            adapt_tokens: AtomicU64::new(0),
            expert_swaps: AtomicU64::new(0),
            last_profile_save: Mutex::new(std::time::Instant::now()),
            carried_counts: Mutex::new(Vec::new()),
        };
        let live = engine.build()?;
        engine.record_load(&live, began.elapsed().as_secs_f64());
        if engine.options.expert_adapt_every.is_some()
            && !matches!(&live, Live::Dense(d) if d.staged_expert_cache() && d.expert_cache_active())
        {
            tracing::info!(target: "strata::load",
                "expert tier inactive: the device engine has no staged expert cache (one device layer, or the cache covers every layer)");
        }
        // bind the draft head once now, so a wrong file is a load refusal and not a mid-request failure (as the CPU
        // engine does, S06-R010). An embedded head (the model file itself) needs no path.
        if let Live::Qwen4(h) = &live {
            let model = h.model_arc();
            if let Some(mtp_set) = engine.mtp {
                strata_engine::mtp::MtpDrafter::load(mtp_set, &model)
                    .map_err(|e| Refusal::Unsupported(e.to_string()))?;
            } else if strata_engine::mtp::draft_head_report(set, None).embedded {
                // the model's own mtp.* tensors are the draft source; binding is checked the same way
                strata_engine::mtp::MtpDrafter::load(set, &model)
                    .map_err(|e| Refusal::Unsupported(e.to_string()))?;
            }
        }
        *engine.slot() = Some(live);
        Ok(engine)
    }

    /// One line for the start-up report: the device layers, the free memory read and the reserve (S19-R071).
    #[must_use]
    pub fn describe(&self) -> String {
        match self.slot().as_ref() {
            Some(h) => {
                let p = h.placement();
                format!(
                    "{} of {} layers on the device (free {}, reserve {} MiB)",
                    p.k,
                    h.layers(),
                    p.free
                        .map_or_else(|| "unknown".to_owned(), |f| format!("{} MiB", f >> 20)),
                    p.reserve >> 20
                )
            }
            None => "not loaded".to_owned(),
        }
    }

    /// Notes the load for `load_info` (S23-R017): the architecture, the dominant quantisation and the placement's
    /// out-of-memory retries.
    fn record_load(&self, live: &Live, seconds: f64) {
        let oom_total = self.oom_total.fetch_add(
            live.placement().retries as u64,
            std::sync::atomic::Ordering::Relaxed,
        ) + live.placement().retries as u64;
        *self
            .load_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(LoadInfo {
            arch: self.arch.name().to_owned(),
            device: "gpu",
            seconds,
            quant: crate::engine::dominant_quant(self.set),
            oom_retries: Some(oom_total),
        });
    }

    /// Keeps the routing counts of a device engine that is leaving (S08-R013) and saves its learned profile when
    /// `device.expert_profile_save` is set. Nothing is saved before any expert was counted, so an empty run never
    /// overwrites a profile an earlier one wrote.
    fn retire_dense(&self, d: &HybridEngine<'static>) {
        let counts = d.expert_counts();
        if counts.is_empty() {
            return; // no staged expert cache: nothing was learned
        }
        *self
            .carried_counts
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = counts;
        if let Some(path) = &self.options.expert_profile_save {
            self.save_profile(d, path, "unload");
        }
    }

    /// Writes the learned routing profile of `d` to `path`, atomically (S08-R013). Nothing is written before any
    /// expert was counted, so an empty run never overwrites a profile an earlier one wrote. `why` names the trigger in
    /// the log.
    fn save_profile(&self, d: &HybridEngine<'static>, path: &std::path::Path, why: &str) {
        if d.expert_counts().iter().flatten().all(|&c| c == 0) {
            return;
        }
        match d.expert_profile_save(path) {
            Ok(()) => tracing::info!(target: "strata::engine", path = %path.display(), why,
                "expert profile saved"),
            Err(e) => tracing::warn!(target: "strata::engine", path = %path.display(), why,
                "expert profile not saved: {e}"),
        }
    }

    /// Saves the learned profile when `device.expert_profile_save_every` has passed since the last save (S08-R013).
    /// It runs at a request's start, with the adaptation pass, so the engine is idle and no token is in flight. The
    /// clock restarts at each due point whether or not anything was written.
    fn save_profile_if_due(&self, h: &Live) {
        let Some(every) = self
            .options
            .expert_profile_save_every
            .filter(|d| !d.is_zero())
        else {
            return;
        };
        let Some(path) = &self.options.expert_profile_save else {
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
            *last = std::time::Instant::now();
        }
        if let Live::Dense(d) = h {
            self.save_profile(d, path, "periodic");
        }
    }

    /// Runs an adaptive expert-tier pass (S08-R013) when `device.expert_adapt_every` device tokens have been stepped
    /// since the last one. It is called at the start of a request, before any prefix decision, so the engine is idle
    /// and a swap never lands inside a token or a request. A failed pass is logged and the count restarts, so a
    /// broken pass is not retried on every token.
    fn adapt_expert_tier_if_due(&self, h: &mut Live) {
        let Some(every) = self.options.expert_adapt_every else {
            return;
        };
        if self.adapt_tokens.load(Ordering::Relaxed) < every {
            return;
        }
        self.adapt_tokens.store(0, Ordering::Relaxed);
        let Live::Dense(d) = h else {
            return;
        };
        if !(d.staged_expert_cache() && d.expert_cache_active()) {
            return;
        }
        match d.adapt_expert_tier(self.gpu.get(), self.options.expert_adapt_max_swaps) {
            Ok(report) => {
                self.expert_swaps
                    .fetch_add(report.swaps.len() as u64, Ordering::Relaxed);
                if !report.swaps.is_empty() {
                    tracing::info!(target: "strata::engine", swaps = report.swaps.len(),
                        "expert tier adapted");
                }
            }
            Err(e) => tracing::warn!(target: "strata::engine", "expert tier not adapted: {e}"),
        }
    }

    /// Expert swaps the adaptive tier has made since the engine was opened (S08-R013). Monotonic.
    #[must_use]
    pub fn expert_swaps_total(&self) -> u64 {
        self.expert_swaps.load(Ordering::Relaxed)
    }

    /// The routing counts per device layer and expert (S08-R013): the loaded engine's, else the carried ones. Empty
    /// without an expert cache.
    #[must_use]
    pub fn expert_counts(&self) -> Vec<Vec<u64>> {
        match self.slot().as_ref() {
            Some(Live::Dense(d)) => d.expert_counts(),
            _ => self
                .carried_counts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        }
    }

    /// Routed experts counted by the adaptive tier, summed over the device layers (S08-R013). While a device engine is
    /// loaded this is its counts, which already include the carried ones; while unloaded, the carried counts.
    #[must_use]
    pub fn expert_routes_total(&self) -> u64 {
        let g = self.slot();
        let sum = |c: &[Vec<u64>]| c.iter().flatten().sum::<u64>();
        match g.as_ref() {
            Some(Live::Dense(d)) => sum(&d.expert_counts()),
            _ => sum(&self
                .carried_counts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)),
        }
    }

    fn slot(&self) -> MutexGuard<'_, Option<Live>> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The last step's logits of the live sequence (S19-R103); `live` is always locked first, then this.
    fn session_logits(&self) -> Option<Vec<f32>> {
        self.session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn set_session(&self, logits: Option<Vec<f32>>) {
        *self.session.lock().unwrap_or_else(PoisonError::into_inner) = logits;
    }

    /// Keeps `bytes` as the saved session of `ids` (S19-R105), newest last, evicting oldest-first once the entries or
    /// the byte budget are over. A session bigger than the whole budget is not kept.
    fn push_snapshot(&self, ids: Vec<u32>, bytes: Vec<u8>, checkpoint: bool) {
        if ids.is_empty() || bytes.len() > SNAPSHOT_BYTES {
            return;
        }
        let mut g = self
            .snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.retain(|s| s.ids != ids);
        g.push(Snapshot {
            ids,
            bytes,
            checkpoint,
        });
        while g.len() > SNAPSHOT_ENTRIES
            || g.iter().map(|s| s.bytes.len()).sum::<usize>() > SNAPSHOT_BYTES
        {
            g.remove(0);
        }
    }

    /// The longest saved session whose ids are a prefix of `ids` (S19-R105): two prefixes of one prompt are equal
    /// when they are equally long, so the length picks one. Returns its length and bytes.
    fn best_snapshot(&self, ids: &[u32]) -> Option<(usize, bool, Vec<u8>)> {
        let g = self
            .snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.iter()
            .filter(|s| !s.ids.is_empty() && s.ids.len() <= ids.len() && ids.starts_with(&s.ids))
            .max_by_key(|s| s.ids.len())
            .map(|s| (s.ids.len(), s.checkpoint, s.bytes.clone()))
    }

    fn clear_snapshots(&self) {
        self.snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Builds the device stack. `Auto` takes the largest prefix that fits the free memory minus the reserve, and a
    /// prefix of 0 layers is a refusal (the CPU engine runs instead); `Refuse` needs the whole model to fit (S19-R071).
    fn build(&self) -> Result<Live, Refusal> {
        let reserve = self.options.reserve_bytes;
        let free = self.gpu.get().free_bytes().ok_or(Refusal::VramUnknown)?;
        let cap = self.options.cap_bytes.unwrap_or(u64::MAX);
        let budget = match self.options.split {
            Split::Auto => cap,
            _ => free.saturating_sub(reserve).min(cap),
        };
        let opts = EngineOptions {
            budget,
            kv_capacity: self.context,
        };
        let split = self.options.split;
        let gpu = self.gpu.get();
        let live = match self.arch {
            Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Mixtral => {
                // ADR 0018 slice 4: with `device.expert_cache_mib`, the last device layer keeps only its hottest experts
                // and the host completes the rest (correctness path, readbacks per token)
                let mut d = match (self.options.expert_cache_bytes, self.options.kv_resident) {
                    (Some(cache), _) => HybridEngine::load_with_cached(
                        gpu, self.set, opts, split, gpu, reserve, cache,
                    ),
                    (None, Some(window)) => HybridEngine::load_with_kv_window(
                        gpu, self.set, opts, split, gpu, reserve, window,
                    ),
                    (None, None) => {
                        HybridEngine::load_with(gpu, self.set, opts, split, gpu, reserve)
                    }
                }
                .map_err(refusal)?;
                // the tiled prefill (S19-R108): full chunks read every weight block once; on failure the S19-R106
                // staged path stays in use
                if let Err(e) = d.build_chunk(gpu, strata_gpu::KQ_MAX_T as usize) {
                    tracing::info!(target: "strata::request", "chunk prefill not built: {e}");
                }
                // the learned tier of the earlier loads of this model carries over (S08-R013)
                let carried = self
                    .carried_counts
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone();
                d.seed_expert_counts(&carried);
                Live::Dense(Box::new(d))
            }
            Arch::Qwen4Exp => {
                // `open` leaks the adapter of a qwen4exp model, so this borrow is `'static` (S19-R095)
                let Adapter::Leaked(gpu) = self.gpu else {
                    return Err(Refusal::Failed(
                        "internal: the qwen4exp engine needs a leaked adapter".into(),
                    ));
                };
                Live::Qwen4(Box::new(
                    Hybrid4Engine::load_with(gpu, self.set, opts, split, gpu, reserve)
                        .map_err(refusal)?,
                ))
            }
            Arch::Qwen35Moe => {
                // `open` leaks the adapter of a qwen35moe model, so this borrow is `'static` (S19-R099)
                let Adapter::Leaked(gpu) = self.gpu else {
                    return Err(Refusal::Failed(
                        "internal: the qwen35moe engine needs a leaked adapter".into(),
                    ));
                };
                Live::Qwen35(Box::new(
                    Hybrid35Engine::load_with(gpu, self.set, opts, split, gpu, reserve)
                        .map_err(refusal)?,
                ))
            }
            // `choose` refuses gpt-oss before this point (S17e-R011); this arm keeps the match exhaustive
            Arch::GptOss
            | Arch::Deepseek2
            | Arch::Deepseek32
            | Arch::Deepseek4
            | Arch::Deepseek41 => {
                return Err(Refusal::Architecture(format!(
                    "{} has no device path yet",
                    self.arch.name()
                )));
            }
        };
        if self.options.split == Split::Auto && live.split_k() == 0 {
            return Err(Refusal::NoLayerFits { free, reserve });
        }
        Ok(live)
    }
}

impl Drop for GpuBackedEngine {
    fn drop(&mut self) {
        let g = self.slot();
        if let Some(Live::Dense(d)) = g.as_ref() {
            self.retire_dense(d);
        }
    }
}

impl Engine for GpuBackedEngine {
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
        self.slot().is_some()
    }
    /// `POST /v1/vram` (S08-R016, ADR 0018 slice 5a): the staged expert-cache engine resizes; every other device engine
    /// refuses with a sentence, and an unloaded one defers the reserve to the next load.
    fn resize_expert_cache(&self, reserve_mib: u64) -> Result<serde_json::Value, String> {
        let mut live = self
            .live
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(engine) = live.as_mut() else {
            return Ok(serde_json::json!({
                "status": "not loaded",
                "reserve_mib": reserve_mib,
                "note": "applied when the model loads"
            }));
        };
        let gpu = self.gpu.get();
        let out = match engine {
            Live::Dense(d) => d.resize_expert_cache(gpu, reserve_mib),
            _ => {
                return Err(
                    "VRAM: this architecture has no expert cache (ADR 0018: qwen3moe, qwen2moe and mixtral only)"
                        .to_owned(),
                );
            }
        }
        .map_err(|e| format!("VRAM: {e}"))?;
        Ok(serde_json::json!({
            "status": "ok",
            "reserve_mib": out.reserve_mib,
            "expert_slots": out.expert_slots,
            "expert_slots_full": out.expert_slots_full,
            "expert_cache_mib": out.expert_cache_mib,
            "expert_cache_full_mib": out.expert_cache_full_mib,
            "vram_free_mib": out.vram_free_mib,
            "prompt_chunk": out.prompt_chunk
        }))
    }
    fn load_info(&self) -> Option<LoadInfo> {
        self.load_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
    fn load(&self) -> Result<(), EngineError> {
        let mut g = self.slot();
        if g.is_none() {
            let _load =
                tracing::info_span!(target: "strata::load", "load", model = %self.name).entered();
            let began = std::time::Instant::now();
            let live = self
                .build()
                .map_err(|r| EngineError::Failed(r.to_string()))?;
            self.record_load(&live, began.elapsed().as_secs_f64());
            *g = Some(live);
            tracing::info!(target: "strata::load", model = %self.name, device = "gpu",
                seconds = (began.elapsed().as_secs_f64() * 1e3).round() / 1e3, "model loaded");
            self.set_session(None);
        }
        Ok(())
    }
    fn unload(&self) -> bool {
        // the device stack is dropped; a generation in progress holds the lock, so `unload` waits for it
        let freed = {
            let mut g = self.slot();
            if let Some(Live::Dense(d)) = g.as_ref() {
                self.retire_dense(d);
            }
            g.take().is_some()
        };
        if freed {
            self.set_session(None);
            self.clear_snapshots();
        }
        *self
            .load_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        freed
    }
    /// Saves the live sequence as a slot file (S19-R103 for the attention-only engines, S19-R104 for the recurrent
    /// ones): the device state is read back and encoded with the CPU engine's kind for this architecture.
    fn slot_save(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let guard = self.slot();
        let Some(h) = guard.as_ref() else {
            return Err(SlotFail::Refused(
                "there is no session to save: the model is not loaded".into(),
            ));
        };
        let logits = self.session_logits().unwrap_or_default();
        let (tokens, bytes) = match h {
            Live::Dense(d) => {
                if d.history().is_empty() {
                    return Err(SlotFail::Refused("there is no session to save yet".into()));
                }
                (
                    d.history().len(),
                    d.slot_bytes(self.gpu.get(), &logits).map_err(slot_fail)?,
                )
            }
            Live::Qwen4(d) => {
                if d.history().is_empty() {
                    return Err(SlotFail::Refused("there is no session to save yet".into()));
                }
                (d.history().len(), d.slot_bytes(&logits).map_err(slot_fail)?)
            }
            Live::Qwen35(d) => {
                if d.history().is_empty() {
                    return Err(SlotFail::Refused("there is no session to save yet".into()));
                }
                (d.history().len(), d.slot_bytes(&logits).map_err(slot_fail)?)
            }
        };
        crate::slots::write_atomic(path, &bytes)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        Ok(SlotInfo {
            tokens,
            bytes: bytes.len() as u64,
        })
    }
    /// Restores a saved session into the live device engine (S19-R103, S19-R104): the device state of the file's
    /// layers goes back into the device buffers, the tail takes the rest, and the next request reuses the sequence
    /// like any follow-up.
    fn slot_restore(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let mut guard = self.slot();
        let Some(h) = guard.as_mut() else {
            return Err(SlotFail::Refused(
                "there is no session to restore into: the model is not loaded".into(),
            ));
        };
        let bytes = std::fs::read(path)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        let (ids, logits) = match h {
            Live::Dense(d) => d.load_slot(self.gpu.get(), &bytes).map_err(slot_fail)?,
            Live::Qwen4(d) => d.load_slot(&bytes).map_err(slot_fail)?,
            Live::Qwen35(d) => d.load_slot(&bytes).map_err(slot_fail)?,
        };
        self.set_session(Some(logits));
        // the restored session is a saved session too (S19-R105): an immediate repeat or follow-up reuses it
        if h.is_recurrent() {
            self.push_snapshot(ids.clone(), bytes.clone(), false);
        }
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
    fn generate(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        self.load()?;
        if req.ids.is_empty() {
            return Err(EngineError::Failed("the prompt has no tokens".into()));
        }
        // a prompt that fills the context leaves no cell for a reply: refuse it before any state is touched, as the HIP
        // engine does (ADR 0026 stage 3, converging the two request paths)
        if req.ids.len() >= self.context {
            return Err(EngineError::ContextFull {
                pos: req.ids.len(),
                max: self.context,
            });
        }
        let mut guard = self.slot();
        let h = guard
            .as_mut()
            .ok_or_else(|| EngineError::Failed("the device engine is not loaded".into()))?;
        // the adaptive tier's pass is due at a request boundary only (S08-R013): this is the idle point before the
        // prefix decision, so the replay of the adaptation never mixes with this request's tokens
        self.adapt_expert_tier_if_due(h);
        self.save_profile_if_due(h);
        // the expert-cache counters of this request start from zero: a resize or a replay between requests adds none
        let _ = h.take_expert_stats();
        // MTP drafting (S19-R116): only qwen4exp has a draft head (S17-R006), and it is the model's own `mtp.*` tensors
        // or the `--mtp` file. The head runs on the CPU against the same weights, fed each token's residual stream.
        let mtp_source = match h {
            Live::Qwen4(_) => self.mtp.or_else(|| {
                strata_engine::mtp::draft_head_report(self.set, None)
                    .embedded
                    .then_some(self.set)
            }),
            _ => None,
        };
        let mtp_active = self.options.spec_draft > 0 && mtp_source.is_some();
        // Prefix reuse. The dense (attention-only) engine keeps the longest common prefix of the prompt with its
        // history by rolling the position back, but always feeds the last prompt token (only a fed token has logits;
        // S19-R101). The recurrent engines (qwen4exp, qwen35moe) cannot roll back: they continue from the live history
        // when it is a strict prefix of the prompt, and otherwise restore the longest saved session that is one
        // (S19-R105). `seed` carries the logits a restored session already has when it covers the whole prompt.
        let (reused, seed, from_checkpoint) = if mtp_active {
            // the draft head needs the residual of every prompt token (S06-R015), and the reused prefix's rows are
            // gone: MTP turns prefix reuse off, as the CPU engine's MTP does
            h.reset();
            (0, None, false)
        } else {
            match h {
                Live::Dense(d) => {
                    let common = d
                        .history()
                        .iter()
                        .zip(&req.ids)
                        .take_while(|(a, b)| a == b)
                        .count();
                    let mut reused = common.min(req.ids.len() - 1);
                    // a saved session (a `strata_prefix` pin, S10-R011) may reach farther than the live rollback
                    let mut seed = None;
                    let mut from_checkpoint = false;
                    if let Some((len, checkpoint, bytes)) = self.best_snapshot(&req.ids)
                        && len > reused
                    {
                        match d.load_slot(self.gpu.get(), &bytes) {
                            Ok((_, stored)) => {
                                reused = len;
                                from_checkpoint = checkpoint;
                                if len == req.ids.len() {
                                    seed = Some(stored);
                                }
                            }
                            // a snapshot is a valid state; a failure here is a damaged file, not a rollback
                            Err(e) => return Err(engine_error(e)),
                        }
                    } else {
                        match d.truncate_to(reused) {
                            Ok(()) => {}
                            // a rollback that fails for any reason starts the sequence over, as the HIP engine does; the
                            // `SequenceFailed` of an earlier request was the only case before (D7, ADR 0026 stage 3)
                            Err(_) => {
                                d.reset();
                                reused = 0;
                            }
                        }
                    }
                    (reused, seed, from_checkpoint)
                }
                Live::Qwen4(_) | Live::Qwen35(_) => {
                    let live = h.history().len();
                    let common = h
                        .history()
                        .iter()
                        .zip(&req.ids)
                        .take_while(|(a, b)| a == b)
                        .count();
                    if !h.is_failed() && common == live && req.ids.len() > live {
                        (common, None, false) // the live state already covers the prefix: feed only the rest
                    } else if let Some((_, checkpoint, bytes)) = self.best_snapshot(&req.ids) {
                        match h.load_snapshot(&bytes) {
                            Ok(stored) => {
                                let len = h.history().len();
                                if len == req.ids.len() {
                                    (len, Some(stored), checkpoint)
                                } else {
                                    (len, None, checkpoint)
                                }
                            }
                            Err(DeviceError::SequenceFailed) => {
                                h.reset();
                                (0, None, false)
                            }
                            Err(e) => return Err(engine_error(e)),
                        }
                    } else {
                        h.reset();
                        (0, None, false)
                    }
                }
            }
        };
        // the device steps of this request are the history growth after this point (S08-R013)
        let base = h.history().len();
        req.prefill.start(req.ids.len(), reused);
        tracing::debug!(target: "strata::cache", reused_tokens = reused, prompt_tokens = req.ids.len(),
            "prefix / session decision");
        // child spans of the request span entered by the caller on this worker thread (S23-R008)
        let prefill_span = tracing::debug_span!(target: "strata::engine", "prefill",
            prompt_tokens = req.ids.len())
        .entered();
        let mut logits = seed.unwrap_or_default();
        // the MTP drafter borrows a handle on the weights, so the engine can still be stepped while it exists
        let mtp_model = if mtp_active {
            match &*h {
                Live::Qwen4(d) => Some(d.model_arc()),
                _ => None,
            }
        } else {
            None
        };
        let mut mtp_drafter = match (mtp_source, &mtp_model) {
            (Some(set), Some(model)) => {
                let mut d = MtpDrafter::load(set, model)
                    .map_err(|e| EngineError::Failed(e.to_string()))?
                    .with_options(MtpOptions {
                        adaptive: self.options.spec_adaptive,
                        tuning: self.options.mtp_tuning,
                        ..MtpOptions::default()
                    });
                if let Some(ids) = &self.mtp_draft_ids {
                    // the gathered rows are cached on the engine, so a request does not copy them again
                    let head = match &mtp_model {
                        Some(model) => {
                            let mut g = self
                                .mtp_subset
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner);
                            if g.is_none() {
                                *g = MtpSubsetHead::from_model(model, ids).map(std::sync::Arc::new);
                            }
                            g.clone()
                        }
                        None => None,
                    };
                    d = match head {
                        Some(h) => d.with_subset_head(h),
                        None => d.with_draft_vocab(ids),
                    };
                }
                d.expect_prompt(&req.ids)
                    .map_err(|e| EngineError::Failed(e.to_string()))?;
                Some(d)
            }
            _ => None,
        };
        // Chunked prefill (S19-R106): the dense engines run the prompt in chunks. Only a token whose logits are used goes
        // through the per-token path: the prompt's last token and the token that ends a `strata_prefix` pin (its slot
        // file stores its logits, S10-R011); everything between them is one chunk submission each. Every token of a
        // chunk is still read (the weights once per token, no batched matmul yet), so this saves submissions and host
        // round trips, not weight traffic. The recurrent engines have no chunked prefill and go token by token. The
        // same shape as the HIP engine's prefill loop (ADR 0026 stage 3); the pin used to turn chunking off here.
        let n = req.ids.len();
        let pin = req.pin.filter(|&p| req.checkpoint && p < n && p > reused);
        let mut at = reused;
        while at < n {
            if cancel.load(Ordering::Relaxed) {
                return Ok(GenStats {
                    completion_tokens: 0,
                    cached_tokens: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    steps: StepStats::default(),
                    finish: Finish::Cancelled,
                });
            }
            if let Live::Dense(d) = h {
                let end = match pin {
                    Some(p) if p > at => p - 1,
                    _ => n - 1,
                };
                if end > at {
                    let chunk = &req.ids[at..end];
                    let chunk_start = std::time::Instant::now();
                    d.prefill_prefix(self.gpu.get(), chunk)
                        .map_err(engine_error)?;
                    tracing::debug!(target: "strata::engine", tokens = chunk.len(),
                        ms = (chunk_start.elapsed().as_secs_f64() * 1e4).round() / 10.0, "prefill chunk");
                    req.progress
                        .fetch_add(chunk.len() as u64, Ordering::Relaxed);
                    req.prefill.advance(end);
                    at = end;
                    continue;
                }
            }
            let t = req.ids[at];
            logits = match (&mut mtp_drafter, &mut *h) {
                (Some(d), Live::Qwen4(q)) => {
                    let (_, l, r) = q.step_logits_residual(t).map_err(engine_error)?;
                    d.observe_residuals(&r);
                    l
                }
                _ => h.step(self.gpu.get(), t).map_err(engine_error)?,
            };
            at += 1;
            // a `strata_prefix` pin inside the prompt: save the sequence at that length so a later request that shares
            // the prefix can restore it instead of reading it again (S10-R011, on the device)
            if pin == Some(at) {
                let ids = req.ids[..at].to_vec();
                match h {
                    Live::Dense(d) => {
                        if let Ok(bytes) = d.slot_bytes(self.gpu.get(), &logits) {
                            self.push_snapshot(ids, bytes, true);
                        }
                    }
                    _ => {
                        if let Some(Ok(bytes)) = h.snapshot_bytes(&logits) {
                            self.push_snapshot(ids, bytes, true);
                        }
                    }
                }
            }
            req.progress.fetch_add(1, Ordering::Relaxed);
            req.prefill.advance(at);
        }
        // The state at the prompt's end is a saved session too (S19-R105): an identical repeat or a shorter
        // follow-up reuses it, as the CPU engine's end-of-prompt snapshot does. `logits` is empty only when nothing
        // was fed (a session covering the whole prompt is already saved). `strata_checkpoint: false` (S10-R011) turns
        // every save of this request off, as it does on the CPU engine.
        if h.is_recurrent()
            && req.checkpoint
            && !logits.is_empty()
            && let Some(Ok(bytes)) = h.snapshot_bytes(&logits)
        {
            self.push_snapshot(req.ids.clone(), bytes, false);
        }
        // the server's own decode loop: lookup drafts (S19-R115) when the live engine can verify a window, one token
        // per step otherwise. The text never changes (S06-R001): a draft is kept only when plain decoding would have
        // produced it.
        drop(prefill_span);
        let _decode_span =
            tracing::debug_span!(target: "strata::engine", "decode", max_new = req.max_new)
                .entered();
        let drafting = mtp_active
            || match h {
                // K = N is drafting-capable too since the whole-model window head (S19-R114's open half). The recurrent
                // engines verify a window by feeding it one token at a time and restore with a state snapshot (S19-R116).
                Live::Dense(d) => self.options.spec_draft > 0 && !d.staged_expert_cache(),
                Live::Qwen4(_) | Live::Qwen35(_) => self.options.spec_draft > 0,
            };
        if self.options.spec_draft > 0 && !drafting {
            tracing::info!(
                target: "strata::request",
                "lookup drafts are idle: this engine has no window head (a staged expert-cache engine, S19-R115)"
            );
        }
        let max_draft = if drafting { self.options.spec_draft } else { 0 };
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
        let drafter: &mut dyn strata_engine::speculate::Drafter = match mtp_drafter.as_mut() {
            Some(d) => d,
            None => &mut lookup,
        };
        let mut run = Run {
            gpu: self.gpu.get(),
            h,
            err: None,
            // the logits after the last fed token: the prompt's until a token is fed, for a later slot save (S19-R103)
            last: logits.clone(),
        };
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
        self.adapt_tokens.fetch_add(
            run.h.history().len().saturating_sub(base) as u64,
            Ordering::Relaxed,
        );
        let (produced, ending) = match res {
            Ok(v) => v,
            Err(DecodeError::Model(m)) => {
                return Err(run
                    .err
                    .map_or_else(|| EngineError::Failed(m.to_string()), engine_error));
            }
            Err(DecodeError::Sampler(s)) => return Err(EngineError::Failed(s.to_string())),
        };
        // a rollback after the last window can fail without the loop seeing it: the request fails then, as on HIP
        // (ADR 0026 stage 3), instead of returning text from a sequence in an unknown state
        if let Some(e) = run.err.take() {
            return Err(engine_error(e));
        }
        steps.drafter = (max_draft > 0).then_some(if mtp_drafter.is_some() {
            "mtp"
        } else {
            "lookup"
        });
        steps.layers_on_device = Some(run.h.split_k() as u64);
        let usage = run.h.kv_usage();
        steps.kv_device_bytes = usage.device;
        steps.kv_host_bytes = usage.host;
        steps.device_lost = Some(run.h.lost());
        if let Some(e) = run.h.take_expert_stats() {
            steps.expert_cache_hits = Some(e.hits);
            steps.expert_cache_misses = Some(e.misses);
            steps.expert_cache_read_bytes = Some(e.read_bytes);
        }
        // the live sequence's last logits, for a later slot save (S19-R103)
        let last = run.last.clone();
        self.set_session(Some(last.clone()));
        // keep the recurrent engines' new state as a saved session (S19-R105): the next request of the same chat
        // restores it instead of reading the prompt again
        drop(run);
        if h.is_recurrent()
            && req.checkpoint
            && !h.is_failed()
            && let Some(bytes) = h.snapshot_bytes(&last)
        {
            match bytes {
                Ok(bytes) => self.push_snapshot(h.history().to_vec(), bytes, false),
                Err(e) => {
                    tracing::info!(target: "strata::request", "session snapshot skipped: {e}");
                }
            }
        }
        // an MTP drafter reports its own counters (S06-R016); the lookup wrapper's are zero when it is not the one used
        let mtp_stats = mtp_drafter.as_ref().map(MtpDrafter::stats);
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

/// The decode loop's view of the device: one token per step. A device error is kept in `err` (the loop only sees a
/// model error), and `generate` returns the device error itself.
struct Run<'a> {
    gpu: &'a Gpu,
    h: &'a mut Live,
    err: Option<DeviceError>,
    /// The logits after the last fed token (the slot save's, S19-R103).
    last: Vec<f32>,
}

/// A verify window's starting point (S19-R115/R116): the position on the attention-only engines, where a rollback is a
/// cache truncation, or the recurrent engine's own state snapshot, where there is nothing to truncate.
enum RunCheckpoint {
    /// The attention-only engines: `truncate_to` this position.
    Position(usize),
    /// A recurrent engine: its slot bytes at the checkpoint (`None` when they could not be taken, which fails the
    /// request on the restore).
    Snapshot(Option<Vec<u8>>),
}

impl Decoder for Run<'_> {
    type Checkpoint = RunCheckpoint;
    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        self.h.take_phases()
    }
    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if let Some(e) = &self.err {
            return Err(ModelError::Unsupported(e.to_string()));
        }
        let mut last = None;
        for &t in tokens {
            match self.h.step(self.gpu, t) {
                Ok(logits) => last = Some(logits),
                Err(e) => {
                    self.err = Some(e);
                    return Err(ModelError::Unsupported("the device step failed".into()));
                }
            }
        }
        let logits = last.ok_or_else(|| ModelError::Unsupported("no token to feed".into()))?;
        self.last.clone_from(&logits);
        Ok(logits)
    }
    /// A verify window (S19-R114..R116): the logits after **every** token, in feeding order. A dense device engine
    /// runs the window head — as chunks with a CPU tail (`K < N`), or, on the whole model (`K = N`), the device's own
    /// per-token path with a head readback per row; a staged expert-cache engine and the recurrent engines feed the
    /// tokens one by one and keep every row (on the recurrent engines the rollback is a state snapshot, and the
    /// per-token feed means the drafts do no batched work: correctness, not a speed claim).
    /// The MTP path's input (S06-R015, S19-R116): a qwen4exp device engine returns the residual stream of every token
    /// it feeds (`HC * E` values), which the drafter pairs with the token ids; the other engines have none.
    fn feed_traced(
        &mut self,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        if let Some(e) = &self.err {
            return Err(ModelError::Unsupported(e.to_string()));
        }
        if !matches!(self.h, Live::Qwen4(_)) {
            let logits = if all_rows {
                self.feed_all(tokens)?
            } else {
                self.feed(tokens)?
            };
            return Ok((logits, None));
        }
        let mut rows = Vec::new();
        let mut residuals = Vec::new();
        let mut last = Vec::new();
        let mut failed = None;
        if let Live::Qwen4(h) = self.h {
            for &t in tokens {
                match h.step_logits_residual(t) {
                    Ok((_, l, r)) => {
                        if all_rows {
                            rows.extend_from_slice(&l);
                        }
                        last = l;
                        residuals.extend_from_slice(&r);
                    }
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
        }
        if let Some(e) = failed {
            self.err = Some(e);
            return Err(ModelError::Unsupported("the device step failed".into()));
        }
        self.last.clone_from(&last);
        Ok((if all_rows { rows } else { last }, Some(residuals)))
    }

    fn feed_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if let Some(e) = &self.err {
            return Err(ModelError::Unsupported(e.to_string()));
        }
        if let Live::Dense(d) = self.h
            && !d.staged_expert_cache()
        {
            return match d.window_logits(self.gpu, tokens) {
                Ok(rows) => {
                    let n = rows.len() / tokens.len();
                    self.last
                        .clone_from(&rows[(tokens.len() - 1) * n..].to_vec());
                    Ok(rows)
                }
                Err(e) => {
                    self.err = Some(e);
                    Err(ModelError::Unsupported("the device window failed".into()))
                }
            };
        }
        let mut rows = Vec::new();
        let mut last = Vec::new();
        for &t in tokens {
            match self.h.step(self.gpu, t) {
                Ok(logits) => {
                    rows.extend_from_slice(&logits);
                    last = logits;
                }
                Err(e) => {
                    self.err = Some(e);
                    return Err(ModelError::Unsupported("the device step failed".into()));
                }
            }
        }
        self.last.clone_from(&last);
        Ok(rows)
    }
    fn checkpoint(&self) -> RunCheckpoint {
        match &*self.h {
            Live::Dense(d) => RunCheckpoint::Position(d.positions()),
            // the recurrent engines have no rollback (S19-R101): the checkpoint is a full state snapshot, its own slot
            // bytes, and the restore puts them back (S19-R116)
            Live::Qwen4(h) => RunCheckpoint::Snapshot(h.slot_bytes(&self.last).ok()),
            Live::Qwen35(h) => RunCheckpoint::Snapshot(h.slot_bytes(&self.last).ok()),
        }
    }
    fn restore(&mut self, ck: &RunCheckpoint) {
        match (&mut *self.h, ck) {
            (Live::Dense(d), RunCheckpoint::Position(n)) => {
                d.truncate_to(*n)
                    .expect("a draft checkpoint is a position the engine held (S19-R115)");
            }
            (Live::Qwen4(_) | Live::Qwen35(_), RunCheckpoint::Snapshot(Some(bytes))) => {
                match Live::load_snapshot(&mut *self.h, bytes) {
                    Ok(logits) => self.last = logits,
                    Err(e) => self.err = Some(e),
                }
            }
            (_, RunCheckpoint::Snapshot(None)) => {
                self.err = Some(DeviceError::Gpu(GpuError::Unsupported(
                    "a recurrent engine could not snapshot its state for the draft rollback".into(),
                )));
            }
            _ => unreachable!("the checkpoint and the engine agree on the kind"),
        }
    }
}

/// A slot error of the device engine as a slot failure (S19-R103): a foreign or damaged file, or one longer than the
/// context, is a refusal (400); anything else is a failure (500).
fn slot_fail(e: DeviceError) -> SlotFail {
    match &e {
        DeviceError::Gpu(GpuError::Unsupported(m)) => SlotFail::Refused(m.clone()),
        DeviceError::ContextFull { .. } => {
            SlotFail::Refused("the saved session is longer than this engine's context".into())
        }
        _ => SlotFail::Failed(e.to_string()),
    }
}

fn engine_error(e: DeviceError) -> EngineError {
    match e {
        DeviceError::ContextFull { pos, max } => EngineError::ContextFull { pos, max },
        other => EngineError::Failed(other.to_string()),
    }
}

fn refusal(e: DeviceError) -> Refusal {
    match e {
        DeviceError::NoAdapter => Refusal::NoAdapter,
        DeviceError::WouldExceedBudget { need, budget } => Refusal::OverBudget { need, budget },
        DeviceError::Load(LoadError::Arch(m)) => Refusal::Architecture(m),
        DeviceError::Load(LoadError::Unsupported(m)) => Refusal::Unsupported(m),
        DeviceError::Load(LoadError::Model(m)) => Refusal::Unsupported(m.to_string()),
        other => Refusal::Failed(other.to_string()),
    }
}
