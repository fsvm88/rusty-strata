//! The engine boundary of the server (spec S12): token ids in, token ids out, cooperative cancellation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use strata_engine::metrics::{CpuPoolCounts, DeviceCounters, HostCacheStats};

use strata_engine::model::ModelError;
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{Decoder, TopRow};
use strata_template::ChatTemplate;
use strata_tok::Tokenizer;

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// An end-of-turn token was produced.
    Stop,
    /// `max_new` tokens were produced.
    Length,
    /// The caller cancelled.
    Cancelled,
}

/// Outcome of one generation.
#[derive(Debug, Clone, Copy)]
pub struct GenStats {
    /// Tokens generated.
    pub completion_tokens: usize,
    /// Why it ended.
    pub finish: Finish,
    /// Prompt tokens served from the prefix cache instead of being recomputed.
    pub cached_tokens: usize,
    /// Draft tokens the drafter proposed in this request: the MTP drafter's on the CPU engine (0 without `--mtp`,
    /// S06-R016) and the device engine's own lookup counts (S19-R115).
    pub draft_proposed: usize,
    /// Draft tokens the decode loop kept (verified equal to the sampled token, S06-R001).
    pub draft_accepted: usize,
    /// Per-request step accounting (S23-R010); all-`None` where the backend measured nothing.
    pub steps: StepStats,
}

/// A step phase of a forward pass (S23-R010). The label values of `strata:step_seconds_total{phase}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Token embedding lookup.
    Embed,
    /// The layers that ran on the device (the prefix of a layer split).
    LayersDevice,
    /// The layers that ran on the CPU.
    LayersCpu,
    /// The output norm and head.
    Head,
    /// Sampling from the logits.
    Sample,
    /// A whole forward pass (embed, layers and head) measured as one, by a backend that cannot split it.
    Forward,
}

impl Phase {
    /// Every phase, in rendering order.
    pub const ALL: [Phase; 6] = [
        Self::Embed,
        Self::LayersDevice,
        Self::LayersCpu,
        Self::Head,
        Self::Sample,
        Self::Forward,
    ];

    /// The `phase` label value.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::LayersDevice => "layers_device",
            Self::LayersCpu => "layers_cpu",
            Self::Head => "head",
            Self::Sample => "sample",
            Self::Forward => "forward",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// What the engine measured while serving one request (S23-R010): plain data the server records; the engines never
/// touch global metrics. A phase or counter the backend cannot supply stays `None` and is not rendered (never a fake
/// zero). Merging adds the two sides (`None` + `None` stays `None`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepStats {
    /// Seconds per [`Phase`], `None` when not measured.
    pub phase_seconds: [Option<f64>; 6],
    /// Expert-cache hits (a backend with an expert cache).
    pub expert_cache_hits: Option<u64>,
    /// Expert-cache misses.
    pub expert_cache_misses: Option<u64>,
    /// Bytes read for the missed experts.
    pub expert_cache_read_bytes: Option<u64>,
    /// Layers on the device (the split point `K`); a level, not a sum: the last value wins on merge.
    pub layers_on_device: Option<u64>,
    /// Allocation retries with fewer layers.
    pub oom_retries: Option<u64>,
    /// Verify windows run (speculation rounds); `None` when the request did not draft.
    pub spec_rounds: Option<u64>,
    /// The drafter of the request (`lookup` or `mtp`); `None` when it did not draft. The later value wins on merge.
    pub drafter: Option<&'static str>,
    /// Prompt tokens reused from a prompt-cache checkpoint (spec S23-R014, S10-R011); `None` = the backend does not tell
    /// the checkpoints apart. The other reused tokens are the `prefix` kind.
    pub reused_checkpoint: Option<u64>,
    /// Bytes of attention KV the request's sequence held at its end, on the host (spec S23-R018 `kv_bytes{place=host}`);
    /// `None` = the backend does not report it. A level: the later value wins on merge.
    pub kv_host_bytes: Option<u64>,
    /// Bytes of attention KV the request's sequence holds at its end, on the device (spec S23-R018
    /// `kv_bytes{place=device}`): the cells written so far in the device caches, in their stored format. `None` = the
    /// backend does not report it (the CPU engine, a lost device). A level, as the host one.
    pub kv_device_bytes: Option<u64>,
    /// Bytes of recurrent state the request's sequence holds at its end, on the host (spec S23-R018
    /// `recurrent_state_bytes{place=host}`); `None` = not held there, or not counted. A level.
    pub recurrent_host_bytes: Option<u64>,
    /// As [`Self::recurrent_host_bytes`], on the device.
    pub recurrent_device_bytes: Option<u64>,
    /// The host RAM expert cache (spec S23-R018): since-load figures, and what was staged since the last read.
    pub host_cache: Option<HostCacheStats>,
    /// The CPU expert pool, since the load.
    pub cpu_pool: Option<CpuPoolCounts>,
}

impl StepStats {
    /// Adds `secs` to `phase`.
    pub fn add_phase(&mut self, phase: Phase, secs: f64) {
        let slot = &mut self.phase_seconds[phase.index()];
        *slot = Some(slot.unwrap_or(0.0) + secs);
    }

    /// Seconds of `phase`, `None` when not measured.
    #[must_use]
    pub fn phase(&self, phase: Phase) -> Option<f64> {
        self.phase_seconds[phase.index()]
    }

    /// Adds `other` to `self`: times and counters sum, `layers_on_device` takes `other`'s when it has one.
    pub fn merge(&mut self, other: &Self) {
        fn sum<T: std::ops::Add<Output = T>>(a: Option<T>, b: Option<T>) -> Option<T> {
            match (a, b) {
                (Some(a), Some(b)) => Some(a + b),
                (a, b) => a.or(b),
            }
        }
        for (a, b) in self.phase_seconds.iter_mut().zip(other.phase_seconds) {
            *a = sum(*a, b);
        }
        self.expert_cache_hits = sum(self.expert_cache_hits, other.expert_cache_hits);
        self.expert_cache_misses = sum(self.expert_cache_misses, other.expert_cache_misses);
        self.expert_cache_read_bytes =
            sum(self.expert_cache_read_bytes, other.expert_cache_read_bytes);
        self.oom_retries = sum(self.oom_retries, other.oom_retries);
        self.spec_rounds = sum(self.spec_rounds, other.spec_rounds);
        self.reused_checkpoint = sum(self.reused_checkpoint, other.reused_checkpoint);
        self.kv_host_bytes = other.kv_host_bytes.or(self.kv_host_bytes);
        self.kv_device_bytes = other.kv_device_bytes.or(self.kv_device_bytes);
        self.recurrent_host_bytes = other.recurrent_host_bytes.or(self.recurrent_host_bytes);
        self.recurrent_device_bytes = other.recurrent_device_bytes.or(self.recurrent_device_bytes);
        self.host_cache = match (self.host_cache, other.host_cache) {
            (Some(a), Some(b)) => Some(HostCacheStats {
                staged_bytes: a.staged_bytes + b.staged_bytes,
                staging_ns: a.staging_ns + b.staging_ns,
                ..b
            }),
            (a, b) => b.or(a),
        };
        self.cpu_pool = other.cpu_pool.or(self.cpu_pool);
        self.drafter = other.drafter.or(self.drafter);
        self.layers_on_device = other.layers_on_device.or(self.layers_on_device);
    }
}

/// Times the forward calls of a [`Decoder`] into a [`StepStats`]: `Instant::now` twice per call, no change to what the
/// inner decoder computes (S23-R010).
///
/// A decoder that cannot split a pass (the CPU engine) gets the whole call as `Phase::Forward`. A decoder that
/// reports a split through [`Decoder::take_phase_secs`] (the hybrid device engines) gets those phases, and
/// `Phase::Forward` holds only the rest of the call, the time no phase accounts for, so the two never cover the same
/// seconds. The sampler's time arrives through [`Decoder::note_sample`] as `Phase::Sample`, outside the feed calls.
pub struct Timed<'a, D: Decoder> {
    inner: &'a mut D,
    stats: &'a mut StepStats,
}

impl<'a, D: Decoder> Timed<'a, D> {
    /// Wraps `inner`; the time of each feed goes into `stats`.
    pub fn new(inner: &'a mut D, stats: &'a mut StepStats) -> Self {
        // phase time the inner decoder gathered before this wrapper (the prompt read) is not this call's
        let _ = inner.take_phase_secs();
        Self { inner, stats }
    }

    fn time<T>(&mut self, windows: bool, f: impl FnOnce(&mut D) -> T) -> T {
        let t = std::time::Instant::now();
        let out = f(self.inner);
        let wall = t.elapsed().as_secs_f64();
        if windows {
            self.stats.spec_rounds = Some(self.stats.spec_rounds.unwrap_or(0) + 1);
        }
        match self.inner.take_phase_secs() {
            Some(split) => {
                let mut covered = 0.0;
                for (phase, secs) in [
                    Phase::Embed,
                    Phase::LayersDevice,
                    Phase::LayersCpu,
                    Phase::Head,
                ]
                .into_iter()
                .zip(split)
                {
                    if secs > 0.0 {
                        self.stats.add_phase(phase, secs);
                        covered += secs;
                    }
                }
                if wall > covered {
                    self.stats.add_phase(Phase::Forward, wall - covered);
                }
            }
            None => self.stats.add_phase(Phase::Forward, wall),
        }
        out
    }
}

impl<D: Decoder> Decoder for Timed<'_, D> {
    type Checkpoint = D::Checkpoint;
    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.time(false, |d| d.feed(tokens))
    }
    fn feed_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.time(true, |d| d.feed_all(tokens))
    }
    fn feed_traced(
        &mut self,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        self.time(all_rows, |d| d.feed_traced(tokens, all_rows))
    }
    fn feed_top(&mut self, token: u32, k: usize) -> Option<Result<TopRow, ModelError>> {
        self.time(false, |d| d.feed_top(token, k))
    }
    fn sync_last(&mut self) -> Result<(), ModelError> {
        self.inner.sync_last()
    }
    fn self_draft(&mut self, next: u32, max_draft: usize) -> Option<Vec<u32>> {
        self.inner.self_draft(next, max_draft)
    }
    fn rewind_window(&mut self, ck: &D::Checkpoint, rows_kept: usize, row: &[f32]) -> bool {
        self.inner.rewind_window(ck, rows_kept, row)
    }
    fn checkpoint(&self) -> D::Checkpoint {
        self.inner.checkpoint()
    }
    fn restore(&mut self, ck: &D::Checkpoint) {
        self.inner.restore(ck);
    }
    fn note_sample(&mut self, secs: f64) {
        self.stats.add_phase(Phase::Sample, secs);
        self.inner.note_sample(secs);
    }
    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        None
    }
}

/// What a loaded engine reports about itself (S23-R017).
#[derive(Debug, Clone)]
pub struct LoadInfo {
    /// Architecture name.
    pub arch: String,
    /// `cpu` or `vulkan`.
    pub device: &'static str,
    /// Seconds the load took.
    pub seconds: f64,
    /// The quantisation that holds most of the file's tensor bytes (lower-case GGML type name), when known.
    pub quant: Option<String>,
    /// Device builds retried with fewer layers at load (`Placement::retries`), summed over every load of the engine
    /// (monotonic across unload and reload); `None` where the backend has none.
    pub oom_retries: Option<u64>,
}

/// The GGML type that holds most tensor bytes of `set` (the `quant` label of `strata:model_info`, S23-R017).
#[must_use]
pub fn dominant_quant(set: &strata_gguf::GgufSet) -> Option<String> {
    let mut bytes: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for name in set.tensor_names() {
        if let Some(t) = set.tensor_info(name) {
            *bytes
                .entry(format!("{:?}", t.ty).to_lowercase())
                .or_default() += t.n_bytes().unwrap_or(0);
        }
    }
    bytes.into_iter().max_by_key(|(_, b)| *b).map(|(t, _)| t)
}

/// Engine failures.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// The engine failed while generating.
    #[error("{0}")]
    Failed(String),
    /// The sequence would take a position past the context (spec S19-R072); the device engine reports this.
    #[error("context full: position {pos} of {max} cells")]
    ContextFull {
        /// The position the next token would take.
        pos: usize,
        /// The context length in cells.
        max: usize,
    },
}

/// How far the engine is through reading the prompt (spec S12-R015 `return_progress`).
#[derive(Debug, Default)]
pub struct Prefill {
    /// Prompt tokens in total.
    pub total: std::sync::atomic::AtomicUsize,
    /// Prompt tokens served from a cache instead of being read.
    pub cached: std::sync::atomic::AtomicUsize,
    /// Prompt tokens done so far, cached ones included.
    pub processed: std::sync::atomic::AtomicUsize,
    /// The request ended; no more progress will come.
    pub finished: AtomicBool,
}

impl Prefill {
    /// Records the prompt size and what a cache already covers.
    pub fn start(&self, total: usize, cached: usize) {
        self.total.store(total, Ordering::Relaxed);
        self.cached.store(cached, Ordering::Relaxed);
        self.processed.store(cached, Ordering::Relaxed);
    }

    /// Records that `processed` prompt tokens are done.
    pub fn advance(&self, processed: usize) {
        self.processed.store(processed, Ordering::Relaxed);
    }
}

/// One generation request.
#[derive(Debug, Clone)]
pub struct GenRequest {
    /// Prompt token ids.
    pub ids: Vec<u32>,
    /// Maximum new tokens.
    pub max_new: usize,
    /// Sampling parameters (temperature <= 0 = greedy).
    pub sampling: SamplerParams,
    /// Bumped by the engine whenever it makes progress (a prompt chunk done, a token produced); the server's
    /// watchdog treats a counter that stops moving as a silent engine (spec S13-R005 `engine_silence_s`).
    pub progress: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Prompt-reading progress, for clients that ask to see it.
    pub prefill: std::sync::Arc<Prefill>,
    /// Pin this many prompt tokens as a shared read-only prefix (spec S10-R011, the request's `strata_prefix`): the
    /// snapshot at that length is never evicted while unpinned ones exist. `None` = no pin.
    pub pin: Option<usize>,
    /// Whether the request takes prompt-cache checkpoints (spec S10-R011): `strata_checkpoint: false` turns the
    /// saving off for one call (a one-shot probe no later request will reuse). Reusing a cached prefix is still
    /// allowed; only what this request leaves behind changes.
    pub checkpoint: bool,
}

/// What a slot save or restore moved.
#[derive(Debug, Clone, Copy)]
pub struct SlotInfo {
    /// Prompt tokens in the session.
    pub tokens: usize,
    /// Bytes written or read.
    pub bytes: u64,
}

/// Why a slot operation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotFail {
    /// The engine cannot do this at all.
    Unsupported(String),
    /// The request cannot be honoured (nothing to save, wrong model, damaged file): a 400.
    Refused(String),
    /// Anything else (disk, memory).
    Failed(String),
}

/// A model that can generate tokens. Implementations are blocking; the server runs them on a worker thread.
pub trait Engine: Send + Sync + 'static {
    /// Name reported by `/v1/models`.
    fn model_name(&self) -> &str;
    /// Context length (prompt + generated tokens).
    fn max_context(&self) -> usize;
    /// Where the model file lives, when there is one.
    fn model_path(&self) -> Option<String> {
        None
    }

    /// Whether the engine runs the VRAM governor's between-requests ticks (ADR 0056 G3, S19-R158): the server then
    /// starts a sampler that calls [`Self::governor_tick`]. The default engine has no governor.
    fn governs_vram(&self) -> bool {
        false
    }

    /// One tick of the VRAM governor (ADR 0056 G3, S19-R158) or of the expert store's guard (S27-R025), called between
    /// requests only. The default does nothing.
    fn governor_tick(&self) {}

    /// Resizes the expert cache to leave `reserve_mib` free on the card (S08-R016, `POST /v1/vram`; `None` is the
    /// reserve the engine started with). The default engine
    /// has no expert cache and refuses with the upstream's message; a device engine with one overrides this.
    ///
    /// # Errors
    /// The refusal's sentence (the route answers 400 with it).
    fn resize_expert_cache(&self, _reserve_mib: Option<u64>) -> Result<serde_json::Value, String> {
        Err(
            "VRAM needs an engine with an expert cache (a Vulkan mixture-of-experts engine); this engine has none"
                .to_owned(),
        )
    }
    /// Architecture, device and load seconds once the weights are loaded (S23-R017); `None` when the engine has
    /// not recorded them.
    fn load_info(&self) -> Option<LoadInfo> {
        None
    }
    /// The counters of the matvec offload the loaded model runs with (S27-R009, S27-R010); `None` without one. Never waits
    /// for a load or a generation.
    fn offload_stats(&self) -> Option<strata_engine::offload::OffloadStats> {
        None
    }
    /// What became of that offload's expert store (S27-R025); `None` without an offload. Never waits either.
    fn store_state(&self) -> Option<strata_engine::offload::StoreState> {
        None
    }
    /// The counters the engine keeps between requests (spec S23-R018); `None` for an engine without any. Never waits
    /// for a load or a generation.
    fn device_counters(&self) -> Option<DeviceCounters> {
        None
    }
    /// What that store holds of the card now; `None` while it holds nothing. Never waits either.
    fn store_memory(&self) -> Option<strata_engine::offload::StoreMemory> {
        None
    }
    /// Whether the weights are in memory.
    fn is_loaded(&self) -> bool {
        true
    }
    /// Loads the weights if they are not (idempotent). `generate` loads on demand too.
    ///
    /// # Errors
    /// [`EngineError`] when loading fails; the engine stays unloaded.
    fn load(&self) -> Result<(), EngineError> {
        Ok(())
    }
    /// Frees the weights; the next `generate` or `load` brings them back. Returns whether anything was freed.
    fn unload(&self) -> bool {
        false
    }
    /// Saves the conversation the engine holds to `path` (spec S12f).
    ///
    /// # Errors
    /// [`SlotFail`].
    fn slot_save(&self, _path: &std::path::Path) -> Result<SlotInfo, SlotFail> {
        Err(SlotFail::Unsupported(
            "this engine cannot save sessions".into(),
        ))
    }
    /// Restores a saved conversation from `path`.
    ///
    /// # Errors
    /// [`SlotFail`].
    fn slot_restore(&self, _path: &std::path::Path) -> Result<SlotInfo, SlotFail> {
        Err(SlotFail::Unsupported(
            "this engine cannot restore sessions".into(),
        ))
    }
    /// The tokenizer.
    fn tokenizer(&self) -> &Tokenizer;
    /// The chat template.
    fn chat_template(&self) -> &ChatTemplate;
    /// Teacher-forced logits (the `strata kld` developer command): feeds `tokens` from an empty sequence and calls
    /// `sink(i, logits)` with the logits after token `i` (the prediction of token `i + 1`), for every `i`. The Vulkan
    /// engine implements it; the default refuses.
    ///
    /// # Errors
    /// [`EngineError`]: unsupported by this engine, a context overflow, or a device error.
    fn teacher_logits(
        &self,
        _tokens: &[u32],
        _sink: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        Err(EngineError::Failed(
            "this engine cannot return teacher-forced logits (only the Vulkan engine can)".into(),
        ))
    }
    /// Generates tokens, calling `on_token` for each (not for the end-of-turn token). Must poll `cancel` between tokens.
    ///
    /// # Errors
    /// [`EngineError`].
    fn generate(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError>;
}

/// A scripted engine: replies with canned texts, records requests. The same idea as upstream's `MockEngine`, so every API
/// path is testable without a model.
pub struct MockEngine {
    tok: Tokenizer,
    template: ChatTemplate,
    script: Mutex<Vec<String>>,
    /// Prompt ids of every request received, oldest first.
    pub seen: Mutex<Vec<GenRequest>>,
    /// Delay before each token (to test streaming and cancellation).
    pub delay: Duration,
    context: usize,
    eos: u32,
    /// Outcome of the most recent generation.
    pub last_stats: Mutex<Option<GenStats>>,
    /// Highest number of generations that ran at the same time.
    pub max_concurrent: std::sync::atomic::AtomicUsize,
    active: std::sync::atomic::AtomicUsize,
    loaded: AtomicBool,
    fail_load: AtomicBool,
    stall_after: Mutex<Option<usize>>,
    panic_next: AtomicBool,
    prefill_steps: Mutex<(usize, Duration)>,
    slot: Mutex<Option<usize>>,
    steps: StepStats,
    /// How many times the weights were loaded.
    pub loads: std::sync::atomic::AtomicUsize,
    vram_reserves: Mutex<Vec<Option<u64>>>,
}

/// Locks `m`, taking the data back from a poisoned lock: a request that panicked must not turn every later request into
/// a panic (ADR 0040). The guarded values are plain state with no invariant spanning a panic.
pub(crate) fn lock_recover<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Minimal ChatML template for the mock.
pub const MOCK_TEMPLATE: &str = "{%- for m in messages %}<|im_start|>{{ m.role }}{{ '\\n' }}{{ m.content }}<|im_end|>{{ '\\n' }}{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant{{ '\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}<think>{{ '\\n\\n' }}</think>{{ '\\n\\n' }}{%- else %}<think>{{ '\\n' }}{%- endif %}{%- endif %}";

impl MockEngine {
    /// A mock replying with `script` in turn (cycling), with a 4096-token context.
    ///
    /// # Panics
    /// Never for the built-in vocabulary.
    #[must_use]
    #[allow(
        clippy::expect_used,
        reason = "test double: the built-in mock vocabulary and template always compile (ADR 0040)"
    )]
    pub fn new(script: &[&str]) -> Self {
        let mut tokens: Vec<String> = (0..=255u8)
            .map(|b| strata_tok::byte_to_char(b).to_string())
            .collect();
        let mut types = vec![1; 256];
        for (lit, ty) in [
            ("<|im_start|>", 3),
            ("<|im_end|>", 3),
            ("<|endoftext|>", 3),
            ("<think>", 4),
            ("</think>", 4),
        ] {
            tokens.push(lit.to_owned());
            types.push(ty);
        }
        let tok = Tokenizer::new(tokens, vec![], Some(types), "qwen35").expect("mock vocabulary");
        let eos = tok.token_id("<|im_end|>").expect("eos");
        Self {
            tok,
            template: ChatTemplate::new(MOCK_TEMPLATE).expect("mock template"),
            script: Mutex::new(script.iter().map(|s| (*s).to_owned()).collect()),
            seen: Mutex::new(Vec::new()),
            delay: Duration::ZERO,
            context: 4096,
            eos,
            last_stats: Mutex::new(None),
            max_concurrent: std::sync::atomic::AtomicUsize::new(0),
            active: std::sync::atomic::AtomicUsize::new(0),
            loaded: AtomicBool::new(true),
            fail_load: AtomicBool::new(false),
            stall_after: Mutex::new(None),
            panic_next: AtomicBool::new(false),
            prefill_steps: Mutex::new((0, Duration::ZERO)),
            slot: Mutex::new(None),
            steps: StepStats::default(),
            loads: std::sync::atomic::AtomicUsize::new(0),
            vram_reserves: Mutex::default(),
        }
    }

    /// Replaces the chat template.
    ///
    /// # Panics
    /// If the template does not compile.
    #[must_use]
    #[allow(
        clippy::expect_used,
        reason = "test double: a template that does not compile is a test bug (ADR 0040)"
    )]
    pub fn with_template(mut self, source: &str) -> Self {
        self.template = ChatTemplate::new(source).expect("template");
        self
    }

    /// Starts with the weights not loaded.
    #[must_use]
    pub fn unloaded(self) -> Self {
        self.loaded.store(false, Ordering::SeqCst);
        self
    }

    /// The first generation stops producing after `n` tokens and hangs until cancelled (a stuck engine).
    #[must_use]
    pub fn with_stall_after(self, n: usize) -> Self {
        *lock_recover(&self.stall_after) = Some(n);
        self
    }

    /// Makes every load attempt fail.
    #[must_use]
    pub fn failing_load(self) -> Self {
        self.fail_load.store(true, Ordering::SeqCst);
        self
    }

    /// Sets the context length.
    #[must_use]
    pub fn with_context(mut self, n: usize) -> Self {
        self.context = n;
        self
    }

    /// Makes the next generation panic, as a bug in a real engine would.
    pub fn panic_on_next(&self) {
        self.panic_next.store(true, Ordering::SeqCst);
    }

    /// Reads the prompt in `steps` slices with `pause` between them, reporting each through [`Prefill`].
    #[must_use]
    pub fn with_prefill_steps(self, steps: usize, pause: Duration) -> Self {
        *lock_recover(&self.prefill_steps) = (steps, pause);
        self
    }

    /// Makes every generation report `steps` (a test double for an engine that measures its phases).
    #[must_use]
    pub fn with_steps(mut self, steps: StepStats) -> Self {
        self.steps = steps;
        self
    }

    /// Sets a per-token delay.
    #[must_use]
    pub fn with_delay(mut self, d: Duration) -> Self {
        self.delay = d;
        self
    }
}

impl MockEngine {
    /// The reserves `POST /v1/vram` asked for, oldest first.
    pub fn vram_reserves(&self) -> Vec<Option<u64>> {
        lock_recover(&self.vram_reserves).clone()
    }
}

impl Engine for MockEngine {
    fn resize_expert_cache(&self, reserve_mib: Option<u64>) -> Result<serde_json::Value, String> {
        lock_recover(&self.vram_reserves).push(reserve_mib);
        Err("this engine has no expert cache".to_owned())
    }

    fn model_name(&self) -> &str {
        "mock-model"
    }
    fn max_context(&self) -> usize {
        self.context
    }
    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }
    fn slot_save(&self, path: &std::path::Path) -> Result<SlotInfo, SlotFail> {
        let n = (*lock_recover(&self.slot))
            .ok_or_else(|| SlotFail::Refused("there is no session to save yet".into()))?;
        let text = format!("MOCKSLOT {n}\n");
        crate::slots::write_atomic(path, text.as_bytes())
            .map_err(|e| SlotFail::Failed(e.to_string()))?;
        Ok(SlotInfo {
            tokens: n,
            bytes: text.len() as u64,
        })
    }
    fn slot_restore(&self, path: &std::path::Path) -> Result<SlotInfo, SlotFail> {
        let text = std::fs::read_to_string(path).map_err(|e| SlotFail::Failed(e.to_string()))?;
        let n = text
            .strip_prefix("MOCKSLOT ")
            .and_then(|r| r.trim().parse::<usize>().ok())
            .ok_or_else(|| {
                SlotFail::Refused(
                    "the file is not a session of this model (fingerprint mismatch)".into(),
                )
            })?;
        *lock_recover(&self.slot) = Some(n);
        Ok(SlotInfo {
            tokens: n,
            bytes: text.len() as u64,
        })
    }
    fn load(&self) -> Result<(), EngineError> {
        if self.fail_load.load(Ordering::SeqCst) {
            return Err(EngineError::Failed(
                "the model file could not be loaded".into(),
            ));
        }
        if !self.loaded.swap(true, Ordering::SeqCst) {
            self.loads.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }
    fn unload(&self) -> bool {
        self.loaded.swap(false, Ordering::SeqCst)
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
        assert!(
            !self.panic_next.swap(false, Ordering::SeqCst),
            "injected engine panic"
        );
        let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_concurrent.fetch_max(now, Ordering::SeqCst);
        let res = self.generate_inner(req, cancel, on_token);
        self.active.fetch_sub(1, Ordering::SeqCst);
        if let Ok(stats) = &res {
            *lock_recover(&self.last_stats) = Some(*stats);
        }
        res
    }
}

impl MockEngine {
    fn generate_inner(
        &self,
        req: &GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        let (steps, pause) = *lock_recover(&self.prefill_steps);
        req.prefill.start(req.ids.len(), 0);
        for i in 1..=steps {
            std::thread::sleep(pause);
            req.prefill.advance(req.ids.len() * i / steps);
            // the real engines poll the flag between prefill chunks too (S12-R016): a client that goes away must stop
            // the prompt read, not only the next token write
            if cancel.load(Ordering::Relaxed) {
                return Ok(GenStats {
                    completion_tokens: 0,
                    cached_tokens: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    steps: self.steps,
                    finish: Finish::Cancelled,
                });
            }
        }
        // mimics a prefix cache: the leading tokens shared with the previous request count as reused
        let cached = {
            let mut seen = lock_recover(&self.seen);
            let n = seen.last().map_or(0, |p| {
                p.ids
                    .iter()
                    .zip(&req.ids)
                    .take_while(|(a, b)| a == b)
                    .count()
            });
            seen.push(req.clone());
            n
        };
        *lock_recover(&self.slot) = Some(req.ids.len());
        let text = {
            let mut s = lock_recover(&self.script);
            if s.is_empty() {
                String::new()
            } else {
                let t = s.remove(0);
                s.push(t.clone());
                t
            }
        };
        let mut ids = self
            .tok
            .encode(&text, true)
            .map_err(|e| EngineError::Failed(e.to_string()))?;
        ids.push(self.eos);
        let mut produced = 0;
        for id in ids {
            if cancel.load(Ordering::Relaxed) {
                return Ok(GenStats {
                    completion_tokens: produced,
                    cached_tokens: cached,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    steps: self.steps,
                    finish: Finish::Cancelled,
                });
            }
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            if id == self.eos {
                return Ok(GenStats {
                    completion_tokens: produced,
                    cached_tokens: cached,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    steps: self.steps,
                    finish: Finish::Stop,
                });
            }
            if produced >= req.max_new {
                return Ok(GenStats {
                    completion_tokens: produced,
                    cached_tokens: cached,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    steps: self.steps,
                    finish: Finish::Length,
                });
            }
            let stall = {
                let mut g = lock_recover(&self.stall_after);
                if *g == Some(produced) {
                    g.take();
                    true
                } else {
                    false
                }
            };
            if stall {
                while !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(10));
                }
                return Ok(GenStats {
                    completion_tokens: produced,
                    cached_tokens: cached,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    steps: self.steps,
                    finish: Finish::Cancelled,
                });
            }
            on_token(id);
            req.progress.fetch_add(1, Ordering::Relaxed);
            produced += 1;
        }
        Ok(GenStats {
            completion_tokens: produced,
            cached_tokens: cached,
            draft_proposed: 0,
            draft_accepted: 0,
            steps: self.steps,
            finish: Finish::Stop,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_adds_times_and_counters_and_keeps_absence() {
        let mut a = StepStats::default();
        a.add_phase(Phase::Forward, 0.5);
        a.expert_cache_hits = Some(3);
        a.layers_on_device = Some(10);
        let mut b = StepStats::default();
        b.add_phase(Phase::Forward, 0.25);
        b.add_phase(Phase::Head, 0.1);
        b.expert_cache_hits = Some(4);
        b.layers_on_device = Some(12);
        a.merge(&b);
        assert_eq!(a.phase(Phase::Forward), Some(0.75));
        assert_eq!(a.phase(Phase::Head), Some(0.1));
        assert_eq!(a.phase(Phase::Embed), None, "unmeasured stays absent");
        assert_eq!(a.expert_cache_hits, Some(7));
        assert_eq!(a.expert_cache_misses, None);
        assert_eq!(
            a.layers_on_device,
            Some(12),
            "a level: the later value wins"
        );
    }

    #[test]
    fn merging_the_default_changes_nothing() {
        let mut a = StepStats::default();
        a.add_phase(Phase::Sample, 1.0);
        a.oom_retries = Some(2);
        let before = a;
        a.merge(&StepStats::default());
        assert_eq!(a, before);
        let mut z = StepStats::default();
        z.merge(&StepStats::default());
        assert_eq!(z, StepStats::default());
    }

    #[test]
    fn phase_names_are_distinct_and_cover_all() {
        let names: std::collections::BTreeSet<_> = Phase::ALL.iter().map(|p| p.name()).collect();
        assert_eq!(names.len(), Phase::ALL.len());
    }
}
