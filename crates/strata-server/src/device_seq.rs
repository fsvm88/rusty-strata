//! The request path both device engines share (ADR 0026 stage 3).
//!
//! `gpu.rs` (wgpu) and `hip.rs` (HIP) used to carry the same request algorithm twice: prefix reuse by rollback or by a
//! saved session, chunked prefill around a `strata_prefix` pin, the MTP and prompt-lookup drafters, the decode loop with
//! its window checkpoint, and the end-of-request session save. It lives here once, over [`DeviceSeq`], which describes one
//! live sequence on a device model. Each backend implements the trait for its own sequence type and keeps everything that
//! differs (loading, locking, the expert tier, device loss) around the call to [`run_request`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use strata_engine::attention::KvUsage;
use strata_engine::model::ModelError;
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::{MtpDrafter, MtpOptions, MtpSubsetHead, MtpTuning};
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{
    DecodeError, DecodeParams, Decoder, DraftAccept, Drafter, Ending, TopRow, decode,
};
use strata_gguf::GgufSet;

use crate::engine::{EngineError, Finish, GenRequest, GenStats, StepStats, Timed};
use crate::prompt_cache::usable_prefix;
use crate::spec_support::{CountedDrafter, SnapshotCache};

/// The shortest turn-boundary prefix worth a session (S19-R118): a shorter one is read again faster than a device read-back.
pub const DEVICE_TURN_MIN: usize = 256;
/// How many saved sessions a device engine keeps (S19-R105), as the CPU engine's snapshot count (`DEFAULT_PROMPT_CACHE`,
/// S10-R005): a prompt end and an end of reply per conversation.
pub const SNAPSHOT_ENTRIES: usize = 6;
/// The byte budget of those sessions (S19-R105), as the CPU engine's snapshot budget (S10-R005): a `qwen4exp` session is
/// around 120 MB on the real pack, so two fit and several small-model sessions do.
pub const SNAPSHOT_BYTES: usize = 1 << 30;
/// The most memory the saved sessions may take by default (S19-R119).
const SNAPSHOT_BYTES_MAX: usize = 8 << 30;

/// The byte budget of a device engine's saved sessions (S19-R119): `env_mib` (`STRATA_SNAPSHOT_MIB`) when it is a number, else
/// a quarter of the host's available memory, clamped to [`SNAPSHOT_BYTES`]..8 GiB (1 GiB when `/proc/meminfo` is unreadable).
#[must_use]
pub fn snapshot_budget_from(env_mib: Option<&str>, meminfo: Option<&str>) -> usize {
    if let Some(mib) = env_mib.and_then(|v| v.trim().parse::<usize>().ok()) {
        return mib.saturating_mul(1 << 20);
    }
    let avail = meminfo
        .and_then(crate::hardware::parse_meminfo)
        .and_then(|(_, avail)| usize::try_from(avail).ok());
    avail.map_or(SNAPSHOT_BYTES, |a| {
        (a / 4).clamp(SNAPSHOT_BYTES, SNAPSHOT_BYTES_MAX)
    })
}

/// [`snapshot_budget_from`] for this process: `STRATA_SNAPSHOT_MIB` and `/proc/meminfo`.
#[must_use]
#[cfg_attr(
    not(any(feature = "gpu", feature = "hip", feature = "vulkan")),
    allow(dead_code)
)]
pub fn snapshot_budget() -> usize {
    snapshot_budget_from(
        std::env::var("STRATA_SNAPSHOT_MIB").ok().as_deref(),
        std::fs::read_to_string("/proc/meminfo").ok().as_deref(),
    )
}

/// One live sequence on a device model, as the request path uses it. The backends implement it for their own sequence
/// type (`GpuSeq` in `gpu.rs`, `Seq` in `hip.rs`).
/// A session read from the sequence and still to be encoded into slot bytes ([`DeviceSeq::slot_encoder`], S19-R125).
pub type SlotEncoder = Box<dyn FnOnce() -> Vec<u8> + Send>;

/// The sessions a request read on its prompt path, encoding on worker threads (S19-R125). [`Self::flush`], or the drop at
/// any other exit of the request, waits for them and puts them in the session cache in the order they were read, as the
/// synchronous saves did.
struct Deferred<'a> {
    snapshots: &'a Mutex<SnapshotCache>,
    pending: Vec<(Vec<u32>, bool, std::thread::JoinHandle<Vec<u8>>)>,
}

impl<'a> Deferred<'a> {
    fn new(snapshots: &'a Mutex<SnapshotCache>) -> Self {
        Self {
            snapshots,
            pending: Vec::new(),
        }
    }

    /// Encodes `enc` on a worker thread; the session of `ids` is kept at the next [`Self::flush`].
    fn spawn(&mut self, ids: Vec<u32>, pinned: bool, enc: SlotEncoder) {
        let tokens = ids.len();
        let work = move || {
            let began = std::time::Instant::now();
            let bytes = enc();
            tracing::debug!(target: "strata::cache", tokens, bytes = bytes.len(),
                ms = began.elapsed().as_millis(), "session encoded");
            bytes
        };
        match std::thread::Builder::new()
            .name("strata-session".into())
            .spawn(work)
        {
            Ok(h) => self.pending.push((ids, pinned, h)),
            Err(e) => tracing::warn!(target: "strata::cache", error = %e,
                "no thread for a session encoding; the session is not kept"),
        }
    }

    fn flush(&mut self) {
        for (ids, pinned, h) in self.pending.drain(..) {
            match h.join() {
                Ok(bytes) => lock(self.snapshots).push(ids, bytes, pinned),
                Err(_) => tracing::warn!(target: "strata::cache",
                    "a session encoding failed; the session is not kept"),
            }
        }
    }
}

impl Drop for Deferred<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

pub trait DeviceSeq {
    /// The backend's error.
    type Error: std::fmt::Display;

    /// A device error as the engine error of a request. `position` is the sequence's position, for a context overflow.
    fn engine_error(&self, e: Self::Error) -> EngineError;
    /// An error of this backend carrying `msg`, for a state the trait itself finds unusable.
    fn unsupported(msg: &str) -> Self::Error;

    /// One token through the model; the logits of its position. Appends it to the history.
    ///
    /// # Errors
    /// The backend's step error; the sequence is then failed or reset by the backend.
    fn step(&mut self, token: u32) -> Result<Vec<f32>, Self::Error>;
    /// Reads `tokens` without producing logits. The default feeds them one by one.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), Self::Error> {
        for &t in tokens {
            self.step(t)?;
        }
        Ok(())
    }
    /// The most tokens one [`Self::prefill`] call takes, so a cancel is seen between calls.
    fn prefill_piece(&self) -> usize;
    /// Called once after the prompt is prefilled and before decoding starts. Backends with a layer-major expert scan
    /// use it to restore the ranked expert placement the prompt evicted; the default does nothing.
    ///
    /// # Errors
    /// A device fault.
    fn finish_prefill(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
    /// The logits after every token of `tokens`, row after row (a verify window, S19-R115). The default feeds the tokens
    /// one by one.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Self::Error> {
        let mut rows = Vec::new();
        for &t in tokens {
            rows.extend_from_slice(&self.step(t)?);
        }
        Ok(rows)
    }
    /// Takes a device-side rollback point of a recurrent sequence (recurrent buffers copied device-to-device, no host
    /// transfer); `false` when the backend has none, and the window checkpoint falls back to a full slot snapshot.
    fn device_mark(&self) -> bool {
        false
    }
    /// After a verify window fed since the last [`Self::device_mark`], returns to the state after its first `rows_kept` rows
    /// (history included) without running them again; `false` when the backend cannot (the caller then rolls back to the mark
    /// and feeds the kept rows again).
    ///
    /// # Errors
    /// A device fault.
    fn rewind_window(&mut self, _rows_kept: usize) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Returns to the point of the last successful [`Self::device_mark`], history included.
    ///
    /// # Errors
    /// No point was taken, or a device fault.
    fn device_rollback(&mut self) -> Result<(), Self::Error> {
        Err(Self::unsupported(
            "this backend has no device rollback point",
        ))
    }
    /// The longest draft the sequence's own draft head proposes (0 = it has none).
    fn self_draft_len(&self) -> usize {
        0
    }
    /// Drafts to follow `next` from the sequence's own draft head, when it has one (the HIP `qwen35` MTP head); `None` otherwise.
    fn self_draft(&mut self, _next: u32, _max_draft: usize) -> Option<Vec<u32>> {
        None
    }
    /// Whether the model returns a residual stream per token for the MTP draft head (`qwen4exp` only).
    fn has_residual(&self) -> bool {
        false
    }
    /// One token with its residual stream (`HC * E` values), `qwen4exp` only.
    ///
    /// # Errors
    /// As [`Self::step`]; the default is an unsupported error.
    fn step_residual(&mut self, _token: u32) -> Result<(Vec<f32>, Vec<f32>), Self::Error> {
        Err(Self::unsupported(
            "only qwen4exp has a residual stream for the MTP draft head",
        ))
    }
    /// Reads `tokens` without logits and returns the residual stream of each, row after row. The default feeds them one
    /// by one through [`Self::step_residual`].
    ///
    /// # Errors
    /// As [`Self::step_residual`].
    fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Self::Error> {
        let mut out = Vec::new();
        for &t in tokens {
            out.extend(self.step_residual(t)?.1);
        }
        Ok(out)
    }
    /// A verify window with the residual stream of every token: the logits after every token and the residual of every
    /// token, row after row. The default feeds the tokens one by one through [`Self::step_residual`].
    ///
    /// # Errors
    /// As [`Self::step_residual`].
    fn window_residual(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), Self::Error> {
        let (mut rows, mut residuals) = (Vec::new(), Vec::new());
        for &t in tokens {
            let (l, r) = self.step_residual(t)?;
            rows.extend_from_slice(&l);
            residuals.extend_from_slice(&r);
        }
        Ok((rows, residuals))
    }
    /// The MTP head's main model (`qwen4exp` only), a handle on the weights the engine can still be stepped beside.
    ///
    /// # Errors
    /// The model could not be bound.
    fn mtp_model(&self) -> Result<Option<Arc<Qwen4Exp<'static>>>, EngineError> {
        Ok(None)
    }

    /// Starts the sequence over (empty history, no failure).
    fn reset(&mut self);
    /// The tokens of the sequence, in order.
    fn history(&self) -> &[u32];
    /// The position a rollback returns to (the cache length).
    fn position(&self) -> usize {
        self.history().len()
    }
    /// Whether an earlier error left the sequence state unknown.
    fn is_failed(&self) -> bool;
    /// Marks the sequence failed after an error the trait's caller saw (a backend that tracks it itself does nothing).
    fn mark_failed(&mut self);
    /// Whether this model has recurrent state: no [`Self::truncate_to`], a prefix is reused from a saved session instead.
    fn is_recurrent(&self) -> bool;
    /// Rolls the sequence back to `n` cells (attention-only models).
    ///
    /// # Errors
    /// The model cannot roll back, or the rollback failed.
    fn truncate_to(&mut self, n: usize) -> Result<(), Self::Error>;
    /// The sequence as slot bytes, with `logits` the logits after its last token.
    ///
    /// # Errors
    /// The state could not be read back.
    fn slot_bytes(&self, logits: &[f32]) -> Result<Vec<u8>, Self::Error>;
    /// [`Self::slot_bytes`] in two steps (S19-R125): the state is read now, the returned closure encodes it and may run on
    /// another thread while the sequence goes on. The default encodes at once.
    ///
    /// # Errors
    /// As [`Self::slot_bytes`].
    fn slot_encoder(&self, logits: &[f32]) -> Result<SlotEncoder, Self::Error> {
        let bytes = self.slot_bytes(logits)?;
        Ok(Box::new(move || bytes))
    }
    /// A lower bound of the bytes [`Self::slot_bytes`] would produce for the sequence as it is now (0 = not known, which
    /// never skips a save). Lets the decode loop skip a save that the session cache would drop for being over its budget:
    /// reading a long recurrent session back (the whole KV cache expanded to f32) costs seconds and gigabytes of host memory.
    fn slot_bytes_estimate(&self) -> usize {
        0
    }
    /// Installs slot bytes; returns the session's token ids and its stored logits. Sets the history.
    ///
    /// # Errors
    /// A foreign or damaged file, or a device fault.
    fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), Self::Error>;
    /// The logits after the last fed token (a slot save stores them).
    fn last(&self) -> &[f32];
    /// Records the logits after the last fed token; an empty row when there are none for the end of the history.
    fn set_last(&mut self, logits: Vec<f32>);
    /// One token, returning the first `k` candidates of its logits instead of the row (S05-R014), when the engine can:
    /// the row stays on the device and [`Self::last`] does not hold it until [`Self::sync_last`]. `None` (the default):
    /// not offered, nothing was run.
    fn step_top(&mut self, token: u32, k: usize) -> Option<Result<TopStep, Self::Error>> {
        let _ = (token, k);
        None
    }
    /// Brings the row of the last [`Self::step_top`] into [`Self::last`]. The default does nothing.
    ///
    /// # Errors
    /// The row could not be read back.
    fn sync_last(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Whether prompt-lookup drafts may run on this engine (a staged expert-cache engine has no window head, S19-R115).
    fn lookup_drafts_ok(&self) -> bool {
        true
    }
    /// The seconds spent per pass phase since the last call (S23-R010), when the model times them.
    fn take_phase_secs(&mut self) -> Option<[f64; 4]>;
    /// The routed-expert counters since the last call (S23-R018), when the model counts them.
    fn take_expert_stats(&mut self) -> Option<strata_engine::expert_plan::ExpertStats>;
    /// Whether those counts are derived from the placement rather than measured on the device (S23-R018).
    fn expert_counts_derived(&self) -> bool {
        false
    }
    /// How many layers run on the device.
    fn layers_on_device(&self) -> usize;
    /// The KV bytes the sequence holds now, by place (S23-R018).
    fn kv_usage(&self) -> KvUsage;
    /// Whether the device was lost (the sequence then runs on the CPU), for backends that can lose it.
    fn device_lost(&self) -> Option<bool> {
        None
    }
}

/// What [`DeviceSeq::step_top`] returns (S05-R014).
#[derive(Debug, Clone, PartialEq)]
pub struct TopStep {
    /// The row's length.
    pub n_vocab: usize,
    /// (value, id) in the sampler's selection order (larger first, lower id on ties, NaN and -inf left out).
    pub candidates: Vec<(f32, u32)>,
    /// The row's first non-finite value (id, value): the step is refused as [`finite`] refuses a full row.
    pub first_bad: Option<(usize, f32)>,
}

/// The MTP draft head of a request: its file and the token subset of the head, when there is one (S16-R007).
pub struct MtpSource {
    /// The mapped file the head's `mtp.*` tensors are read from (`--mtp` or the model file itself).
    pub set: &'static GgufSet,
    /// The draft head's token subset.
    pub draft_ids: Option<Vec<u32>>,
}

/// What a request needs from its engine, beside the sequence.
pub struct RequestCtx<'a> {
    /// The end-of-generation tokens.
    pub stop: &'a [u32],
    /// Sampled tokens by Gumbel-max.
    pub gumbel: bool,
    /// Longest prompt-lookup or MTP draft verified per step (0 = off).
    pub spec_draft: usize,
    /// The adaptive MTP draft length.
    pub spec_adaptive: bool,
    /// The upstream sampled/MTP tuning switches.
    pub mtp_tuning: MtpTuning,
    /// The MTP head, when this model has one and drafting is on. Its presence turns prefix reuse off.
    pub mtp: Option<MtpSource>,
    /// The gathered subset head, cached across requests (S16-R007).
    pub mtp_subset: &'a Mutex<Option<Arc<MtpSubsetHead>>>,
    /// Saved sessions (a `strata_prefix` pin, a prompt end, an end of reply; S10-R011, S19-R105).
    pub snapshots: &'a Mutex<SnapshotCache>,
    /// The chat template's turn marker (S10-R008), `None` when it has none: the last one in a prompt starts the generation
    /// prompt, and the session saved before it is what the next turn of the conversation repeats (S19-R118).
    pub turn: Option<u32>,
}

/// The start-of-request checks both engines make: a prompt with tokens, and room in the context for a reply.
///
/// # Errors
/// An empty prompt, or one that fills the context.
pub fn check_request(req: &GenRequest, context: usize) -> Result<(), EngineError> {
    if req.ids.is_empty() {
        return Err(EngineError::Failed("the prompt has no tokens".into()));
    }
    if req.ids.len() >= context {
        return Err(EngineError::ContextFull {
            pos: req.ids.len(),
            max: context,
        });
    }
    Ok(())
}

fn cancelled() -> GenStats {
    GenStats {
        completion_tokens: 0,
        cached_tokens: 0,
        draft_proposed: 0,
        draft_accepted: 0,
        steps: StepStats::default(),
        finish: Finish::Cancelled,
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs one generation on the live sequence `seq`: prefix reuse, prefill, the decode loop and the end-of-request session
/// save (ADR 0026 stage 3). The caller has checked the request ([`check_request`]), loaded the model, holds the
/// sequence, and did its own start-of-request work (the expert tier's adaptive pass, the failed-sequence reset, the
/// expert counters' reset). `device_steps` receives the tokens the sequence advanced by after the prefix decision (the
/// adaptive tier counts them).
///
/// [`DeviceSeq::last`] belongs to the end of the history on every way out: a request that is cancelled or fails after it
/// moved the history leaves no row.
///
/// # Errors
/// The engine error of a failed device step, a damaged saved session, or a failed rollback after the last window.
pub fn run_request<S: DeviceSeq>(
    ctx: &RequestCtx<'_>,
    seq: &mut S,
    req: &GenRequest,
    cancel: &AtomicBool,
    on_token: &mut dyn FnMut(u32),
    device_steps: &mut u64,
) -> Result<GenStats, EngineError> {
    let out = run_checked(ctx, seq, req, cancel, on_token, device_steps);
    if out.is_err() {
        seq.set_last(Vec::new());
    }
    out
}

#[allow(clippy::too_many_lines)] // one request, top to bottom
fn run_checked<S: DeviceSeq>(
    ctx: &RequestCtx<'_>,
    seq: &mut S,
    req: &GenRequest,
    cancel: &AtomicBool,
    on_token: &mut dyn FnMut(u32),
    device_steps: &mut u64,
) -> Result<GenStats, EngineError> {
    let decided = std::time::Instant::now();
    let mut deferred = Deferred::new(ctx.snapshots);
    let mtp_active = ctx.mtp.is_some();
    let budget = lock(ctx.snapshots).budget();
    if seq.is_failed() {
        seq.reset(); // an earlier failure left the state unknown: start over
    }
    // Prefix reuse. The attention-only models keep the longest common prefix of the prompt with their history by
    // rolling the position back (always feeding the last prompt token: only a fed token has logits, S19-R101); a saved
    // session (a `strata_prefix` pin) may reach farther. The recurrent models cannot roll back: they continue when the
    // live history is a strict prefix of the prompt, and otherwise restore the longest saved session that is one (S19-R105).
    // `seed` carries the logits a restored session already has when it covers the whole prompt.
    let common = crate::prompt_cache::lcp(seq.history(), &req.ids);
    let live_whole = common == seq.history().len();
    let mut seed = None;
    let mut from_checkpoint = false;
    let reused = if mtp_active {
        // the draft head needs the residual of every prompt token (S06-R015) and a reused prefix has none: MTP turns
        // prefix reuse off, as the CPU engine's MTP does
        seq.reset();
        0
    } else if !seq.is_recurrent() {
        let mut reused = common.min(req.ids.len() - 1);
        let saved = lock(ctx.snapshots).best(&req.ids);
        match saved {
            Some((len, checkpoint, bytes)) if len > reused => match seq.load_slot(&bytes) {
                Ok((_, stored)) => {
                    reused = len;
                    from_checkpoint = checkpoint;
                    if len == req.ids.len() {
                        finite(&stored, "session logits")
                            .map_err(|e| EngineError::Failed(e.to_string()))?;
                        seed = Some(stored);
                    }
                }
                // a snapshot is a valid state; a failure here is a damaged file, not a rollback
                Err(e) => {
                    seq.mark_failed();
                    return Err(seq.engine_error(e));
                }
            },
            // a rollback that fails for any reason starts the sequence over
            _ => {
                if seq.truncate_to(reused).is_err() {
                    seq.reset();
                    reused = 0;
                }
            }
        }
        reused
    } else if !seq.history().is_empty() && common == seq.history().len() && req.ids.len() > common {
        common // the live state already covers the prefix: feed only the rest
    } else {
        // the state cannot be rolled back: restore the longest saved session that is a prefix, else start over
        let saved = lock(ctx.snapshots).best(&req.ids);
        seq.reset();
        match saved {
            Some((len, checkpoint, bytes)) => match seq.load_slot(&bytes) {
                Ok((_, stored)) => {
                    tracing::debug!(target: "strata::cache", tokens = len, bytes = bytes.len(),
                        ms = decided.elapsed().as_millis(), "session restored");
                    from_checkpoint = checkpoint;
                    if len == req.ids.len() {
                        finite(&stored, "session logits")
                            .map_err(|e| EngineError::Failed(e.to_string()))?;
                        seed = Some(stored);
                    }
                    len
                }
                Err(e) => {
                    seq.mark_failed();
                    return Err(seq.engine_error(e));
                }
            },
            None => 0,
        }
    };
    // the live state goes on as it is, or it was rolled back, replaced or reset: then the row of its end is gone
    if !live_whole || reused != common {
        seq.set_last(Vec::new());
    }
    // the device steps of this request are the history growth after this point (S08-R013)
    let base = seq.history().len();
    req.prefill.start(req.ids.len(), reused);
    tracing::debug!(target: "strata::cache", reused_tokens = reused, prompt_tokens = req.ids.len(),
        "prefix / session decision");
    // child spans of the request span entered by the caller on this worker thread (S23-R008)
    let prefill_span = tracing::debug_span!(target: "strata::engine", "prefill",
        prompt_tokens = req.ids.len())
    .entered();
    let mut logits = seed.unwrap_or_default();
    // the MTP drafter borrows a handle on the weights, so the engine can still be stepped while it exists
    let mtp_model = match &ctx.mtp {
        Some(_) => seq.mtp_model()?,
        None => None,
    };
    let mut mtp_drafter = match (&ctx.mtp, &mtp_model) {
        (Some(src), Some(model)) => {
            let mut d = MtpDrafter::load(src.set, model)
                .map_err(|e| EngineError::Failed(e.to_string()))?
                .with_options(MtpOptions {
                    adaptive: ctx.spec_adaptive,
                    tuning: ctx.mtp_tuning,
                    ..MtpOptions::default()
                });
            if let Some(ids) = &src.draft_ids {
                // the gathered rows are cached on the engine, so a request does not copy them again
                let head = {
                    let mut g = lock(ctx.mtp_subset);
                    if g.is_none() {
                        *g = MtpSubsetHead::from_model(model, ids).map(Arc::new);
                    }
                    g.clone()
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
    // Chunked prefill: only a token whose logits are used goes through the full path (the prompt's last token, and the
    // token that ends a `strata_prefix` pin, whose slot file stores its logits, S10-R011). The rest are read without the
    // head (`prefill`), in pieces so a cancel is seen between them.
    let n = req.ids.len();
    let mut at = reused;
    // an MTP engine reuses nothing, so a pin has no later request to serve
    let pin = req
        .pin
        .filter(|&p| req.checkpoint && usable_prefix(p, n) && p > reused && !mtp_active);
    // S19-R118: without a pin, the last turn marker of the prompt is the boundary the next turn of the conversation
    // repeats (the generation prompt after it is not). The session saved there replaces the prompt-end one.
    let turn_at = turn_boundary(ctx.turn, &req.ids, 0)
        .filter(|_| pin.is_none() && req.checkpoint && !mtp_active && seq.is_recurrent());
    let boundary = turn_at.filter(|&at| at > reused);
    // the prompt's boundary session exists once this request takes it or restores it: no prompt-end or reply-end session
    // is kept beside it
    let covered = turn_at.is_some();
    let pin = pin.or(boundary);
    if let Some(d) = mtp_drafter.as_mut() {
        // the draft head sees every prompt token's residual stream: the prompt but its last token in pieces (chunked,
        // no logits), then the last token with its logits
        while at + 1 < n {
            if cancel.load(Ordering::Relaxed) {
                return Ok(cancelled());
            }
            seq.set_last(Vec::new());
            let stop = (n - 1).min(at.saturating_add(seq.prefill_piece()));
            let r = seq
                .prefill_residual(&req.ids[at..stop])
                .map_err(|e| seq.engine_error(e))?;
            finite(&r, "residual").map_err(|e| EngineError::Failed(e.to_string()))?;
            d.observe_residuals(&r);
            req.progress
                .fetch_add((stop - at) as u64, Ordering::Relaxed);
            at = stop;
            req.prefill.advance(at);
        }
        while at < n {
            if cancel.load(Ordering::Relaxed) {
                return Ok(cancelled());
            }
            seq.set_last(Vec::new());
            let (l, r) = seq
                .step_residual(req.ids[at])
                .map_err(|e| seq.engine_error(e))?;
            finite(&l, "logits").map_err(|e| EngineError::Failed(e.to_string()))?;
            finite(&r, "residual").map_err(|e| EngineError::Failed(e.to_string()))?;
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
        seq.set_last(Vec::new());
        let needs_logits = |j: usize| j == n - 1 || pin == Some(j + 1);
        let end = (at..n).find(|&j| needs_logits(j)).unwrap_or(n - 1);
        let stop = end.min(at.saturating_add(seq.prefill_piece()));
        if stop > at {
            let began = std::time::Instant::now();
            seq.prefill(&req.ids[at..stop])
                .map_err(|e| seq.engine_error(e))?;
            tracing::debug!(target: "strata::engine", tokens = stop - at,
                ms = (began.elapsed().as_secs_f64() * 1e4).round() / 10.0, "prefill chunk");
            req.progress
                .fetch_add((stop - at) as u64, Ordering::Relaxed);
            req.prefill.advance(stop);
            at = stop;
            continue;
        }
        logits = seq.step(req.ids[at]).map_err(|e| seq.engine_error(e))?;
        finite(&logits, "logits").map_err(|e| EngineError::Failed(e.to_string()))?;
        at += 1;
        // a `strata_prefix` pin inside the prompt: save the sequence at that length so a later request that shares the
        // prefix can restore it instead of reading it again (S10-R011); the state is read here, the encoding runs beside
        // the rest of the request (S19-R125)
        if pin == Some(at) && save_fits(seq, budget) {
            let began = std::time::Instant::now();
            if let Ok(enc) = seq.slot_encoder(&logits) {
                tracing::debug!(target: "strata::cache", tokens = at, ms = began.elapsed().as_millis(),
                    since_request_ms = decided.elapsed().as_millis(), "session read at the pin or turn boundary");
                deferred.spawn(req.ids[..at].to_vec(), true, enc);
            }
        }
        req.progress.fetch_add(1, Ordering::Relaxed);
        req.prefill.advance(at);
    }
    seq.finish_prefill().map_err(|e| seq.engine_error(e))?;
    seq.set_last(logits.clone());
    // The state at the prompt's end is a saved session too (S19-R105): an identical repeat or a shorter follow-up reuses
    // it. `logits` is empty only when nothing was fed (a restored session covering the whole prompt is already saved).
    // `strata_checkpoint: false` (S10-R011) turns every save of this request off, as it does on the CPU engine.
    if seq.is_recurrent()
        && req.checkpoint
        && !covered
        && !logits.is_empty()
        && save_fits(seq, budget)
        && let Ok(enc) = seq.slot_encoder(&logits)
    {
        deferred.spawn(req.ids.clone(), false, enc);
    }
    // The server's own decode loop: lookup drafts (S19-R115) when the engine can verify a window, one token per step
    // otherwise. The text never changes (S06-R001): a draft is kept only when plain decoding would have produced it.
    drop(prefill_span);
    let _decode_span =
        tracing::debug_span!(target: "strata::engine", "decode", max_new = req.max_new).entered();
    // a built-in draft head (the HIP qwen35 MTP head) drafts by default; `--lookup-draft` only shortens its chain
    let own_draft = seq.self_draft_len();
    let drafting = mtp_active || own_draft > 0 || (ctx.spec_draft > 0 && seq.lookup_drafts_ok());
    if ctx.spec_draft > 0 && !drafting {
        tracing::info!(
            target: "strata::request",
            "lookup drafts are idle: this engine has no window head (a staged expert-cache engine, S19-R115)"
        );
    }
    let max_draft = if !drafting {
        0
    } else if own_draft > 0 {
        if ctx.spec_draft > 0 {
            ctx.spec_draft.min(own_draft)
        } else {
            own_draft
        }
    } else {
        ctx.spec_draft
    };
    let sampling = SamplerParams {
        gumbel: ctx.gumbel,
        ..req.sampling
    };
    let params = DecodeParams {
        sampling: &sampling,
        stop: ctx.stop,
        max_new: req.max_new,
        max_draft,
        accept: DraftAccept::Exact,
    };
    let mut lookup = CountedDrafter::new(max_draft);
    let drafter: &mut dyn Drafter = match mtp_drafter.as_mut() {
        Some(d) => d,
        None => &mut lookup,
    };
    let mut run = Run {
        seq,
        err: None,
        self_proposed: 0,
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
    let Run {
        seq,
        mut err,
        self_proposed,
    } = run;
    *device_steps = seq.history().len().saturating_sub(base) as u64;
    let (produced, ending) = match res {
        Ok(v) => v,
        Err(DecodeError::Model(m)) => {
            return Err(err.map_or_else(
                || EngineError::Failed(m.to_string()),
                |e| seq.engine_error(e),
            ));
        }
        Err(DecodeError::Sampler(s)) => return Err(EngineError::Failed(s.to_string())),
    };
    // a rollback after the last window can fail without the loop seeing it: the request fails then, instead of
    // returning text from a sequence in an unknown state
    if let Some(e) = err.take() {
        seq.mark_failed();
        return Err(seq.engine_error(e));
    }
    // the sessions read on the prompt path, encoded meanwhile (S19-R125), go into the cache before the reply-end one
    deferred.flush();
    // keep a recurrent model's new state as a saved session: the next request of the same chat restores it. A request that
    // took a turn-boundary session (S19-R118) keeps no reply-end one: the next turn restores the boundary and reads the reply
    // again (a few hundred tokens), where this read-back costs seconds at depth after the last token.
    if seq.is_recurrent()
        && req.checkpoint
        && !covered
        && !seq.is_failed()
        && save_fits(seq, budget)
        && let Ok(bytes) = seq.slot_bytes(seq.last())
    {
        lock(ctx.snapshots).push(seq.history().to_vec(), bytes, false);
    }
    // an MTP drafter reports its own counters (S06-R016); the lookup wrapper's are zero when it is not the one used
    let mtp_stats = mtp_drafter.as_ref().map(MtpDrafter::stats);
    steps.layers_on_device = Some(seq.layers_on_device() as u64);
    steps.device_lost = seq.device_lost();
    if let Some(e) = seq.take_expert_stats() {
        steps.expert_cache_hits = Some(e.hits);
        steps.expert_cache_misses = Some(e.misses);
        steps.expert_cache_read_bytes = Some(e.read_bytes);
        steps.expert_counts_derived = seq.expert_counts_derived();
    }
    let usage = seq.kv_usage();
    steps.kv_device_bytes = usage.device;
    steps.kv_host_bytes = usage.host;
    // a sequence with its own draft head (the Vulkan engine) proposes through `self_draft`, not through the lookup drafter
    steps.drafter = (max_draft > 0).then_some(if mtp_drafter.is_some() || own_draft > 0 {
        "mtp"
    } else {
        "lookup"
    });
    Ok(GenStats {
        completion_tokens: produced,
        cached_tokens: reused,
        draft_proposed: mtp_stats.map_or(lookup.proposed + self_proposed, |s| s.proposed),
        draft_accepted: mtp_stats.map_or(lookup.accepted, |s| s.accepted),
        steps,
        finish: match ending {
            Ending::Length => Finish::Length,
            Ending::Stop => Finish::Stop,
            Ending::Cancelled => Finish::Cancelled,
        },
    })
}

/// The position of the prompt's last turn marker when a session there is worth taking (S19-R118): past what was reused,
/// at least [`DEVICE_TURN_MIN`] tokens in, and not the last token.
fn turn_boundary(turn: Option<u32>, ids: &[u32], reused: usize) -> Option<usize> {
    let turn = turn?;
    let at = ids.iter().rposition(|&t| t == turn)?;
    (at >= DEVICE_TURN_MIN && at > reused && usable_prefix(at, ids.len())).then_some(at)
}

/// Whether a saved session of the sequence can fit the session cache at all ([`DeviceSeq::slot_bytes_estimate`] against
/// [`SNAPSHOT_BYTES`]): a session over the budget is dropped by the cache, so reading it back first only costs time and memory
/// (a 33k-token Bonsai session read back as f32 is about 4 GB and took about 4 s, at the prompt end and again at the end of
/// the reply).
fn save_fits<S: DeviceSeq>(seq: &S, budget: usize) -> bool {
    seq.slot_bytes_estimate() <= budget
}

/// The decode loop's view of the sequence: one token per step, a window as the backend's `window`. A device error is
/// kept in `err` (the loop only sees a model error), and `run_request` returns the device error itself.
struct Run<'a, S: DeviceSeq> {
    seq: &'a mut S,
    err: Option<S::Error>,
    /// Draft tokens the sequence's own head proposed (`self_draft`), which bypass the counting drafter.
    self_proposed: usize,
}

/// A verify window's starting point (S19-R115/R116): the position on the attention-only models, where a rollback is a
/// cache truncation, or the recurrent model's own state snapshot, where there is nothing to truncate.
enum RunCheckpoint {
    /// The attention-only models: `truncate_to` this position.
    Position(usize),
    /// A recurrent model: its slot bytes at the checkpoint (`None` when they could not be taken, which fails the
    /// request on the restore).
    Snapshot(Option<Vec<u8>>),
    /// A recurrent model with a device-side rollback point: the logits after its last token.
    Device(Vec<f32>),
}

/// Refuses a values block a device step returned with a NaN or infinity. The CPU engine runs `ensure_finite` inside every
/// layer; the HIP kernels have no per-layer check (a full pass per layer would cost more than the gate is worth), so the
/// shared host layer checks what they return, before a poisoned logit reaches the sampler (S11-R012).
fn finite(values: &[f32], what: &'static str) -> Result<(), ModelError> {
    // Each chunk is checked without an early exit, so the check vectorises; only a chunk that holds a non-finite value is
    // scanned for the first one. The decode thread runs this on every token's 248k logits while the device idles: 102 us
    // as one `position` scan, ~15 us chunked (S19-R163).
    const CHUNK: usize = 256;
    let first = values.chunks(CHUNK).enumerate().find_map(|(c, chunk)| {
        let bad = chunk.iter().fold(false, |acc, v| acc | !v.is_finite());
        if bad {
            chunk
                .iter()
                .position(|v| !v.is_finite())
                .map(|i| c * CHUNK + i)
        } else {
            None
        }
    });
    match first {
        Some(index) => Err(ModelError::DeviceNonFinite {
            what,
            value: values[index],
            index,
            len: values.len(),
        }),
        None => Ok(()),
    }
}

impl<S: DeviceSeq> Run<'_, S> {
    fn fail(&mut self, e: S::Error) -> ModelError {
        self.err = Some(e);
        ModelError::Unsupported("the device step failed".into())
    }

    fn earlier_failure(&self) -> Result<(), ModelError> {
        if self.err.is_some() {
            return Err(ModelError::Unsupported(
                "an earlier device step failed".into(),
            ));
        }
        Ok(())
    }
}

impl<S: DeviceSeq> Decoder for Run<'_, S> {
    type Checkpoint = RunCheckpoint;

    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        self.seq.take_phase_secs()
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.earlier_failure()?;
        let mut last = None;
        for &t in tokens {
            match self.seq.step(t) {
                Ok(l) => last = Some(l),
                Err(e) => return Err(self.fail(e)),
            }
        }
        let logits = last.ok_or_else(|| ModelError::Unsupported("no token to feed".into()))?;
        finite(&logits, "logits")?;
        self.seq.set_last(logits.clone());
        Ok(logits)
    }

    fn feed_top(&mut self, token: u32, k: usize) -> Option<Result<TopRow, ModelError>> {
        if let Err(e) = self.earlier_failure() {
            return Some(Err(e));
        }
        Some(match self.seq.step_top(token, k)? {
            Ok(top) => match top.first_bad {
                // the error `finite` gives for the same row
                Some((index, value)) => Err(ModelError::DeviceNonFinite {
                    what: "logits",
                    value,
                    index,
                    len: top.n_vocab,
                }),
                None => Ok(TopRow {
                    n_vocab: top.n_vocab,
                    candidates: top.candidates,
                }),
            },
            Err(e) => Err(self.fail(e)),
        })
    }

    fn sync_last(&mut self) -> Result<(), ModelError> {
        self.seq.sync_last().map_err(|e| self.fail(e))
    }

    /// A verify window: the logits after **every** token, row after row (the backend's `window`).
    fn feed_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.earlier_failure()?;
        match self.seq.window(tokens) {
            Ok(rows) => {
                finite(&rows, "logits")?;
                if !tokens.is_empty() {
                    let n = rows.len() / tokens.len();
                    self.seq.set_last(rows[(tokens.len() - 1) * n..].to_vec());
                }
                Ok(rows)
            }
            Err(e) => Err(self.fail(e)),
        }
    }

    /// The MTP head's input: a `qwen4exp` sequence returns the residual stream of every token it feeds.
    fn feed_traced(
        &mut self,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        self.earlier_failure()?;
        if !self.seq.has_residual() {
            let logits = if all_rows {
                self.feed_all(tokens)?
            } else {
                self.feed(tokens)?
            };
            return Ok((logits, None));
        }
        match self.seq.window_residual(tokens) {
            Ok((rows, residuals)) => {
                finite(&rows, "logits")?;
                finite(&residuals, "residual")?;
                let n = rows.len().checked_div(tokens.len()).unwrap_or(0);
                let last = rows[rows.len() - n..].to_vec();
                self.seq.set_last(last.clone());
                Ok((if all_rows { rows } else { last }, Some(residuals)))
            }
            Err(e) => Err(self.fail(e)),
        }
    }

    fn self_draft(&mut self, next: u32, max_draft: usize) -> Option<Vec<u32>> {
        let d = self.seq.self_draft(next, max_draft);
        self.self_proposed += d.as_ref().map_or(0, Vec::len);
        d
    }

    fn rewind_window(&mut self, ck: &RunCheckpoint, rows_kept: usize, row: &[f32]) -> bool {
        if !matches!(ck, RunCheckpoint::Device(_)) {
            return false;
        }
        match self.seq.rewind_window(rows_kept) {
            Ok(true) => {
                self.seq.set_last(row.to_vec());
                true
            }
            Ok(false) => false,
            Err(e) => {
                self.err = Some(e);
                true
            }
        }
    }

    fn checkpoint(&self) -> RunCheckpoint {
        if self.seq.is_recurrent() {
            if self.seq.device_mark() {
                return RunCheckpoint::Device(self.seq.last().to_vec());
            }
            // a recurrent model has no rollback (S19-R101): the checkpoint is a full state snapshot, its own slot bytes,
            // and the restore puts them back (S19-R116)
            RunCheckpoint::Snapshot(self.seq.slot_bytes(self.seq.last()).ok())
        } else {
            RunCheckpoint::Position(self.seq.position())
        }
    }

    fn restore(&mut self, ck: &RunCheckpoint) {
        match ck {
            RunCheckpoint::Position(n) => {
                if let Err(e) = self.seq.truncate_to(*n) {
                    self.err = Some(e);
                }
            }
            RunCheckpoint::Device(logits) => match self.seq.device_rollback() {
                Ok(()) => self.seq.set_last(logits.clone()),
                Err(e) => self.err = Some(e),
            },
            RunCheckpoint::Snapshot(Some(bytes)) => match self.seq.load_slot(bytes) {
                Ok((_, logits)) => self.seq.set_last(logits),
                Err(e) => self.err = Some(e),
            },
            RunCheckpoint::Snapshot(None) => {
                self.err = Some(S::unsupported(
                    "a recurrent model could not snapshot its state for the draft rollback",
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Prefill;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn finite_names_the_first_non_finite_value_in_any_chunk() {
        for n in [1usize, 255, 256, 257, 1000, 248_320] {
            assert!(finite(&vec![0.5f32; n], "x").is_ok(), "{n} finite values");
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for at in [0, n / 2, n.saturating_sub(1), 255, 256, 511] {
                    if at >= n {
                        continue;
                    }
                    let mut v = vec![0.5f32; n];
                    v[at] = bad;
                    // a later bad value must not be the one reported
                    if at + 300 < n {
                        v[at + 300] = f32::NAN;
                    }
                    match finite(&v, "x") {
                        Err(ModelError::DeviceNonFinite { index, len, .. }) => {
                            assert_eq!((index, len), (at, n), "{bad} at {at} of {n}");
                        }
                        other => panic!("{bad} at {at} of {n}: {other:?}"),
                    }
                }
            }
        }
    }

    const V: usize = 16;

    #[derive(Debug)]
    struct MockErr(String);
    impl std::fmt::Display for MockErr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    /// A device sequence with no device: the next token is always `(last + 1) % V`, so a greedy reply is predictable.
    /// Slot bytes are the history as little-endian words.
    #[derive(Default)]
    struct Mock {
        /// Set by the next `prefill` call: a client that leaves while its prompt is read.
        cancel_in_prefill: Option<Arc<AtomicBool>>,
        recurrent: bool,
        piece: usize,
        history: Vec<u32>,
        last: Vec<f32>,
        failed: bool,
        truncate_fails: bool,
        load_fails: bool,
        slot_fails: bool,
        /// What `slot_bytes_estimate` answers (0 = unknown).
        slot_estimate: usize,
        /// A device rollback point exists (the recurrent model's `device_mark`); the history length it was taken at.
        device_point: std::cell::Cell<Option<usize>>,
        device_marks: bool,
        prefill_fails: bool,
        /// Fail the step whose input index (count of tokens fed so far) equals this.
        fail_step_at: Option<usize>,
        /// Return a NaN logit for the step whose input index equals this (a poisoned weight).
        nan_step_at: Option<usize>,
        /// `step_residual` returns a residual row (`qwen4exp`).
        residual: bool,
        /// `lookup_drafts_ok` is false (a staged expert-cache engine).
        no_lookup: bool,
        /// The sequence's own draft head proposes this many tokens (`self_draft_len`); its drafts are the mock's own next tokens.
        own_draft: usize,
        lost: Option<bool>,
        stats: Option<strata_engine::expert_plan::ExpertStats>,
        derived: bool,
        on_device: usize,
        kv_device: u64,
        kv_host: u64,
        truncated_to: Vec<usize>,
        prefill_calls: Vec<usize>,
        fed: Vec<u32>,
        /// The threads the session encodings ran on (S19-R125).
        encode_threads: Arc<Mutex<Vec<std::thread::ThreadId>>>,
        /// Offer `step_top` (S05-R014): the row stays "on the device" (`pending`) until `sync_last`, and `last()` reads
        /// as empty meanwhile, as the HIP sequence does.
        top: bool,
        pending: Option<Vec<f32>>,
        top_steps: usize,
        /// The logits every session read was given.
        saved_logits: std::cell::RefCell<Vec<Vec<f32>>>,
    }

    fn row(token: u32) -> Vec<f32> {
        let mut l = vec![0.0; V];
        l[(token as usize + 1) % V] = 10.0;
        l
    }

    impl DeviceSeq for Mock {
        type Error = MockErr;
        fn engine_error(&self, e: MockErr) -> EngineError {
            EngineError::Failed(e.0)
        }
        fn unsupported(msg: &str) -> MockErr {
            MockErr(msg.into())
        }
        fn step(&mut self, token: u32) -> Result<Vec<f32>, MockErr> {
            if self.fail_step_at == Some(self.fed.len()) {
                self.failed = true;
                return Err(MockErr("the device step failed".into()));
            }
            self.history.push(token);
            self.fed.push(token);
            let mut logits = row(token);
            if self.nan_step_at == Some(self.fed.len() - 1) {
                logits[3] = f32::NAN;
            }
            Ok(logits)
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<(), MockErr> {
            if self.prefill_fails {
                self.failed = true;
                return Err(MockErr("the prefill failed".into()));
            }
            self.prefill_calls.push(tokens.len());
            if let Some(c) = &self.cancel_in_prefill {
                c.store(true, Ordering::Relaxed);
            }
            self.history.extend_from_slice(tokens);
            self.fed.extend_from_slice(tokens);
            Ok(())
        }
        fn lookup_drafts_ok(&self) -> bool {
            !self.no_lookup
        }
        fn self_draft_len(&self) -> usize {
            self.own_draft
        }
        fn self_draft(&mut self, next: u32, max_draft: usize) -> Option<Vec<u32>> {
            (self.own_draft > 0).then(|| {
                (1..=max_draft.min(self.own_draft))
                    .map(|i| (next + i as u32) % V as u32)
                    .collect()
            })
        }
        fn has_residual(&self) -> bool {
            self.residual
        }
        fn device_mark(&self) -> bool {
            if self.device_marks {
                self.device_point.set(Some(self.history.len()));
            }
            self.device_marks
        }
        fn device_rollback(&mut self) -> Result<(), MockErr> {
            let n = self
                .device_point
                .get()
                .ok_or_else(|| MockErr("no point".into()))?;
            self.history.truncate(n);
            Ok(())
        }
        fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), MockErr> {
            if !self.residual {
                return Err(MockErr("no residual stream".into()));
            }
            let logits = self.step(token)?;
            Ok((logits, vec![0.25; 4]))
        }
        fn device_lost(&self) -> Option<bool> {
            self.lost
        }
        fn layers_on_device(&self) -> usize {
            self.on_device
        }
        fn kv_usage(&self) -> KvUsage {
            KvUsage {
                device: (self.kv_device > 0).then_some(self.kv_device),
                host: (self.kv_host > 0).then_some(self.kv_host),
            }
        }
        fn take_expert_stats(&mut self) -> Option<strata_engine::expert_plan::ExpertStats> {
            self.stats.take()
        }
        fn prefill_piece(&self) -> usize {
            self.piece
        }
        fn reset(&mut self) {
            self.history.clear();
            self.last.clear();
            self.failed = false;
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
            self.recurrent
        }
        fn truncate_to(&mut self, n: usize) -> Result<(), MockErr> {
            self.truncated_to.push(n);
            if self.truncate_fails {
                return Err(MockErr("rollback failed".into()));
            }
            self.history.truncate(n);
            Ok(())
        }
        fn slot_bytes_estimate(&self) -> usize {
            self.slot_estimate
        }
        fn slot_bytes(&self, logits: &[f32]) -> Result<Vec<u8>, MockErr> {
            self.saved_logits.borrow_mut().push(logits.to_vec());
            if self.slot_fails {
                return Err(MockErr("the state could not be read back".into()));
            }
            Ok(self.history.iter().flat_map(|t| t.to_le_bytes()).collect())
        }
        fn slot_encoder(&self, logits: &[f32]) -> Result<SlotEncoder, MockErr> {
            // the read happens now; the encoding records the thread it runs on
            let bytes = self.slot_bytes(logits)?;
            let threads = Arc::clone(&self.encode_threads);
            Ok(Box::new(move || {
                threads.lock().unwrap().push(std::thread::current().id());
                bytes
            }))
        }
        fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), MockErr> {
            if self.load_fails {
                return Err(MockErr("damaged session".into()));
            }
            let ids: Vec<u32> = bytes
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            self.history.clone_from(&ids);
            let logits = row(*ids.last().unwrap());
            Ok((ids, logits))
        }
        fn last(&self) -> &[f32] {
            if self.pending.is_some() {
                &[]
            } else {
                &self.last
            }
        }
        fn set_last(&mut self, logits: Vec<f32>) {
            self.last = logits;
            self.pending = None;
        }
        fn step_top(&mut self, token: u32, k: usize) -> Option<Result<TopStep, MockErr>> {
            if !self.top {
                return None;
            }
            self.pending = None;
            self.top_steps += 1;
            Some(self.step(token).map(|row| {
                let first_bad = row.iter().position(|v| !v.is_finite()).map(|i| (i, row[i]));
                let mut c: Vec<(f32, u32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (v, i as u32))
                    .filter(|e| e.0 > f32::NEG_INFINITY)
                    .collect();
                c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                c.truncate(k);
                let n_vocab = row.len();
                self.pending = Some(row);
                TopStep {
                    n_vocab,
                    candidates: if first_bad.is_some() { Vec::new() } else { c },
                    first_bad,
                }
            }))
        }
        fn sync_last(&mut self) -> Result<(), MockErr> {
            if let Some(row) = self.pending.take() {
                self.last = row;
            }
            Ok(())
        }
        fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
            None
        }
        fn expert_counts_derived(&self) -> bool {
            self.derived
        }
    }

    struct Fixture {
        snapshots: Mutex<SnapshotCache>,
        subset: Mutex<Option<Arc<MtpSubsetHead>>>,
        spec_draft: usize,
        turn: Option<u32>,
        /// An MTP source whose head the mock does not provide (`mtp_model` is the default `None`): the request path's
        /// MTP gating runs, but no drafter is loaded.
        mtp: Option<&'static GgufSet>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                snapshots: Mutex::new(SnapshotCache::new(SNAPSHOT_ENTRIES, SNAPSHOT_BYTES)),
                subset: Mutex::new(None),
                spec_draft: 0,
                turn: None,
                mtp: None,
            }
        }
        fn ctx(&self) -> RequestCtx<'_> {
            RequestCtx {
                stop: &[],
                gumbel: false,
                spec_draft: self.spec_draft,
                spec_adaptive: false,
                mtp_tuning: MtpTuning::default(),
                mtp: self.mtp.map(|set| MtpSource {
                    set,
                    draft_ids: None,
                }),
                mtp_subset: &self.subset,
                snapshots: &self.snapshots,
                turn: self.turn,
            }
        }
    }

    /// A valid, empty GGUF set for the MTP-gating cases: the mock's `mtp_model` is `None`, so no tensor is read.
    fn empty_set() -> &'static GgufSet {
        static SET: std::sync::OnceLock<&'static GgufSet> = std::sync::OnceLock::new();
        SET.get_or_init(|| {
            let bytes = strata_gguf::writer::write_gguf(&[], &[], 32);
            Box::leak(Box::new(
                GgufSet::from_bytes(bytes).expect("an empty GGUF set"),
            ))
        })
    }

    fn request(ids: &[u32], max_new: usize, pin: Option<usize>) -> GenRequest {
        GenRequest {
            ids: ids.to_vec(),
            max_new,
            sampling: SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
            progress: Arc::new(AtomicU64::new(0)),
            prefill: Arc::new(Prefill::default()),
            pin,
            checkpoint: true,
        }
    }

    fn run(
        fx: &Fixture,
        seq: &mut Mock,
        req: &GenRequest,
    ) -> Result<(GenStats, Vec<u32>), EngineError> {
        let mut out = Vec::new();
        let mut steps = 0;
        run_request(
            &fx.ctx(),
            seq,
            req,
            &AtomicBool::new(false),
            &mut |t| out.push(t),
            &mut steps,
        )
        .map(|s| (s, out))
    }

    #[test]
    fn a_request_checks_its_prompt_and_context() {
        let e = check_request(&request(&[], 1, None), 8).unwrap_err();
        assert!(matches!(e, EngineError::Failed(_)));
        let e = check_request(&request(&[1; 8], 1, None), 8).unwrap_err();
        assert!(matches!(e, EngineError::ContextFull { pos: 8, max: 8 }));
        assert!(check_request(&request(&[1; 7], 1, None), 8).is_ok());
    }

    // covers S19-R101
    #[test]
    fn an_attention_only_sequence_keeps_the_common_prefix_by_rollback() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: usize::MAX,
            history: vec![1, 2, 3, 4],
            ..Mock::default()
        };
        let (stats, out) = run(&fx, &mut seq, &request(&[1, 2, 3, 9], 3, None)).unwrap();
        assert_eq!(seq.truncated_to, [3]);
        assert_eq!(stats.cached_tokens, 3);
        assert_eq!(out, [10, 11, 12]); // the model continues the last prompt token + 1
        // the last prompt token is always fed (only a fed token has logits)
        assert_eq!(&seq.fed[..1], &[9]);
    }

    // covers S19-R101
    #[test]
    fn a_failed_rollback_starts_the_sequence_over() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: usize::MAX,
            history: vec![1, 2, 3, 4],
            truncate_fails: true,
            ..Mock::default()
        };
        let (stats, _) = run(&fx, &mut seq, &request(&[1, 2, 3, 9], 2, None)).unwrap();
        assert_eq!(stats.cached_tokens, 0);
        assert_eq!(&seq.history[..4], &[1, 2, 3, 9]);
    }

    // covers S19-R105
    #[test]
    fn a_recurrent_sequence_restores_the_prompt_end_session() {
        let fx = Fixture::new();
        let mut seq = Mock {
            recurrent: true,
            piece: 1,
            ..Mock::default()
        };
        run(&fx, &mut seq, &request(&[1, 2, 3], 2, None)).unwrap();
        assert!(seq.history.len() > 3);
        // an identical prompt: the live history is longer than the prompt, so the saved prompt-end session is restored
        let (stats, _) = run(&fx, &mut seq, &request(&[1, 2, 3], 2, None)).unwrap();
        assert_eq!(stats.cached_tokens, 3);
        // a longer prompt that extends the live history is fed from where the live state stands
        let live = seq.history.clone();
        let mut longer = live.clone();
        longer.push(5);
        let (stats, _) = run(&fx, &mut seq, &request(&longer, 1, None)).unwrap();
        assert_eq!(stats.cached_tokens, live.len());
    }

    // covers S19-R105
    #[test]
    fn a_damaged_session_fails_the_request_and_the_sequence() {
        let fx = Fixture::new();
        fx.snapshots
            .lock()
            .unwrap()
            .push(vec![1, 2], vec![0; 8], false);
        let mut seq = Mock {
            recurrent: true,
            piece: 1,
            load_fails: true,
            ..Mock::default()
        };
        let e = run(&fx, &mut seq, &request(&[1, 2, 3], 2, None)).unwrap_err();
        assert!(matches!(&e, EngineError::Failed(m) if m == "damaged session"));
        assert!(seq.failed);
        // the next request starts over instead of trusting the state
        seq.load_fails = false;
        fx.snapshots.lock().unwrap().clear();
        let (stats, _) = run(&fx, &mut seq, &request(&[1, 2, 3], 1, None)).unwrap();
        assert_eq!(stats.cached_tokens, 0);
        assert!(!seq.failed);
    }

    // covers S11-R012
    #[test]
    fn a_non_finite_logit_from_a_device_step_stops_the_request() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: usize::MAX,
            nan_step_at: Some(3), // the first decode step (fed index 3: 1, 2 prefill, 3 step, then 4)
            ..Mock::default()
        };
        let e = run(&fx, &mut seq, &request(&[1, 2, 3], 3, None)).unwrap_err();
        let text = e.to_string();
        assert!(
            text.contains("non-finite") && text.contains("logits") && text.contains("index 3"),
            "{text}"
        );
    }

    // covers S10-R011
    #[test]
    fn a_pin_splits_the_prefill_and_saves_a_checkpoint_a_later_request_reuses() {
        let fx = Fixture::new();
        let ids: Vec<u32> = (1..=8).collect();
        let mut seq = Mock {
            piece: 2,
            ..Mock::default()
        };
        run(&fx, &mut seq, &request(&ids, 1, Some(5))).unwrap();
        // pieces of at most two tokens, the pin token (index 4) and the last token (index 7) go through `step`
        assert_eq!(seq.prefill_calls, [2, 2, 2]);
        assert_eq!(seq.fed[..4], [1, 2, 3, 4]);
        let (len, checkpoint, _) = fx.snapshots.lock().unwrap().best(&ids[..5]).unwrap();
        assert_eq!((len, checkpoint), (5, true));
        // a fresh sequence reuses the checkpoint and reports it
        let mut fresh = Mock {
            piece: 2,
            ..Mock::default()
        };
        let (stats, _) = run(&fx, &mut fresh, &request(&ids, 1, None)).unwrap();
        assert_eq!(stats.cached_tokens, 5);
        assert_eq!(stats.steps.reused_checkpoint, Some(5));
    }

    /// Runs `req` with a cancel flag the callback can set, collecting the produced tokens.
    fn run_cancel(
        fx: &Fixture,
        seq: &mut Mock,
        req: &GenRequest,
        on: &mut dyn FnMut(u32),
    ) -> Result<GenStats, EngineError> {
        let cancel = AtomicBool::new(false);
        let mut steps = 0;
        let mut on = |t: u32| {
            on(t);
            cancel.store(true, Ordering::Relaxed);
        };
        run_request(&fx.ctx(), seq, req, &cancel, &mut on, &mut steps)
    }

    #[test]
    fn a_cancel_seen_before_the_first_piece_ends_the_request() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: 2,
            ..Mock::default()
        };
        let cancel = AtomicBool::new(true);
        let mut out = Vec::new();
        let mut steps = 0;
        let stats = run_request(
            &fx.ctx(),
            &mut seq,
            &request(&[1, 2, 3], 2, None),
            &cancel,
            &mut |t| out.push(t),
            &mut steps,
        )
        .unwrap();
        assert_eq!(stats.finish, Finish::Cancelled);
        assert_eq!(stats.completion_tokens, 0);
        assert!(out.is_empty());
        assert!(seq.prefill_calls.is_empty());
    }

    // the row a session file takes along belongs to the end of the history, or there is none
    #[test]
    fn the_last_logits_never_outlive_the_history_they_belong_to() {
        for recurrent in [false, true] {
            let fx = Fixture::new();
            let fresh = || {
                let mut seq = Mock {
                    recurrent,
                    piece: 2,
                    ..Mock::default()
                };
                run(&fx, &mut seq, &request(&[1, 2, 3], 1, None)).unwrap();
                assert_eq!(seq.last, row(*seq.history.last().unwrap()));
                seq
            };
            let ask = |seq: &mut Mock, ids: &[u32], cancel: &AtomicBool| {
                run_request(
                    &fx.ctx(),
                    seq,
                    &request(ids, 1, None),
                    cancel,
                    &mut |_| {},
                    &mut 0,
                )
            };
            // cancelled inside a prompt that extends the live state, and inside one that replaces it
            for extends in [true, false] {
                let mut seq = fresh();
                let mut ids = if extends {
                    seq.history.clone()
                } else {
                    vec![9]
                };
                ids.extend([4, 5, 6, 7, 8]);
                let cancel = Arc::new(AtomicBool::new(false));
                seq.cancel_in_prefill = Some(cancel.clone());
                let stats = ask(&mut seq, &ids, &cancel).unwrap();
                assert_eq!(stats.finish, Finish::Cancelled);
                assert!(seq.last.is_empty(), "{recurrent} {extends}: {:?}", seq.last);
            }
            // cancelled before anything was read: the live state and its row are as they were
            let mut seq = fresh();
            let mut ids = seq.history.clone();
            ids.push(4);
            ask(&mut seq, &ids, &AtomicBool::new(true)).unwrap();
            assert_eq!(seq.last, row(*seq.history.last().unwrap()));
            // a failed step
            let mut seq = fresh();
            // the prompt's last token: one of the four is reused where the state can be rolled back
            seq.fail_step_at = Some(seq.fed.len() + if recurrent { 3 } else { 2 });
            assert!(ask(&mut seq, &[1, 9, 9, 9], &AtomicBool::new(false)).is_err());
            assert!(seq.last.is_empty(), "{recurrent}: {:?}", seq.last);
        }
    }

    #[test]
    fn a_cancel_during_decode_keeps_the_tokens_already_produced() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: usize::MAX,
            ..Mock::default()
        };
        let mut out = Vec::new();
        let stats = run_cancel(&fx, &mut seq, &request(&[1, 2, 3], 4, None), &mut |t| {
            out.push(t)
        })
        .unwrap();
        // the flag is set by the first callback: the loop's next check stops the request
        assert_eq!(stats.finish, Finish::Cancelled);
        assert_eq!(stats.completion_tokens, 1);
        assert_eq!(out, [4]);
    }

    #[test]
    fn lookup_drafts_verify_a_window_and_report_their_counts() {
        let mut fx = Fixture::new();
        fx.spec_draft = 1;
        // the trigram [2, 3, 4] was followed by 5 earlier, so the drafter proposes 5 and the mock's own next
        // token after 4 is 5 too
        let mut seq = Mock {
            piece: usize::MAX,
            ..Mock::default()
        };
        let (stats, out) = run(&fx, &mut seq, &request(&[2, 3, 4, 5, 1, 2, 3], 2, None)).unwrap();
        assert_eq!(out, [4, 5]);
        assert_eq!(stats.draft_proposed, 1);
        assert_eq!(stats.draft_accepted, 1);
        assert_eq!(stats.steps.spec_rounds, Some(1));
        assert_eq!(stats.steps.drafter, Some("lookup"));
    }

    #[test]
    fn a_sequences_own_draft_head_is_counted_and_named() {
        let fx = Fixture::new();
        // no lookup drafts asked for: the head's own proposals are what the loop verifies (the Vulkan engine); they must show up
        // in the counts and the drafter's name, not as `proposed 0, accepted N, lookup`
        let mut seq = Mock {
            piece: usize::MAX,
            own_draft: 3,
            ..Mock::default()
        };
        let (stats, out) = run(&fx, &mut seq, &request(&[2, 3, 4], 6, None)).unwrap();
        assert_eq!(out, [5, 6, 7, 8, 9, 10]);
        assert!(
            stats.draft_proposed > 0,
            "proposed {}",
            stats.draft_proposed
        );
        // the last window may propose past `max_new`, so accepted can be below proposed
        assert!(stats.draft_accepted > 0 && stats.draft_accepted <= stats.draft_proposed);
        assert_eq!(stats.steps.drafter, Some("mtp"));
    }

    #[test]
    fn a_staged_engine_without_a_window_head_does_not_draft() {
        let mut fx = Fixture::new();
        fx.spec_draft = 1;
        let mut seq = Mock {
            piece: usize::MAX,
            no_lookup: true,
            ..Mock::default()
        };
        let (stats, out) = run(&fx, &mut seq, &request(&[2, 3, 4, 5, 1, 2, 3], 2, None)).unwrap();
        assert_eq!(out, [4, 5]);
        assert_eq!(stats.draft_proposed, 0);
        assert_eq!(stats.draft_accepted, 0);
        assert_eq!(stats.steps.spec_rounds, None);
        assert_eq!(stats.steps.drafter, None);
    }

    #[test]
    fn a_step_failure_during_the_prompt_is_the_backends_own_error() {
        let fx = Fixture::new();
        // the pin at 2 makes the second prompt token go through `step` (its logits are stored)
        let mut seq = Mock {
            piece: usize::MAX,
            fail_step_at: Some(1),
            ..Mock::default()
        };
        let e = run(&fx, &mut seq, &request(&[1, 2, 3, 4], 1, Some(2))).unwrap_err();
        assert!(matches!(&e, EngineError::Failed(m) if m == "the device step failed"));
        assert!(seq.failed);
        assert_eq!(seq.history, [1]);
    }

    #[test]
    fn a_prefill_piece_failure_is_returned_and_the_sequence_is_failed() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: 2,
            prefill_fails: true,
            ..Mock::default()
        };
        let e = run(&fx, &mut seq, &request(&[1, 2, 3, 4, 5], 1, None)).unwrap_err();
        assert!(matches!(&e, EngineError::Failed(m) if m == "the prefill failed"));
        assert!(seq.failed);
        assert!(seq.prefill_calls.is_empty());
    }

    #[test]
    fn a_step_failure_during_decode_is_returned_after_the_tokens_produced() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: usize::MAX,
            fail_step_at: Some(3),
            ..Mock::default()
        };
        let mut out = Vec::new();
        let mut steps = 0;
        let e = run_request(
            &fx.ctx(),
            &mut seq,
            &request(&[1, 2, 3], 2, None),
            &AtomicBool::new(false),
            &mut |t| out.push(t),
            &mut steps,
        )
        .unwrap_err();
        assert!(matches!(&e, EngineError::Failed(m) if m == "the device step failed"));
        assert_eq!(out, [4]); // the first token was sampled, then the feed after it failed
        assert!(seq.failed);
    }

    #[test]
    fn the_backend_statistics_reach_the_request_stats() {
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: usize::MAX,
            on_device: 7,
            lost: Some(true),
            derived: true,
            kv_device: 11,
            kv_host: 13,
            stats: Some(strata_engine::expert_plan::ExpertStats {
                hits: 2,
                misses: 3,
                read_bytes: 4,
            }),
            ..Mock::default()
        };
        let (stats, _) = run(&fx, &mut seq, &request(&[1, 2, 3], 1, None)).unwrap();
        assert_eq!(stats.steps.layers_on_device, Some(7));
        assert_eq!(stats.steps.device_lost, Some(true));
        assert_eq!(stats.steps.expert_cache_hits, Some(2));
        assert_eq!(stats.steps.expert_cache_misses, Some(3));
        assert_eq!(stats.steps.expert_cache_read_bytes, Some(4));
        assert!(stats.steps.expert_counts_derived);
        assert_eq!(stats.steps.kv_device_bytes, Some(11));
        assert_eq!(stats.steps.kv_host_bytes, Some(13));
        assert_eq!(stats.steps.drafter, None);
    }

    #[test]
    fn a_recurrent_reply_end_session_serves_a_longer_follow_up() {
        let fx = Fixture::new();
        let mut seq = Mock {
            recurrent: true,
            piece: usize::MAX,
            ..Mock::default()
        };
        run(&fx, &mut seq, &request(&[1, 2, 3], 2, None)).unwrap();
        // the two decoded tokens are 4 and 5; only 4 was fed (the loop stops on the budget), so the saved state
        // covers [1, 2, 3, 4]
        let reply_end = seq.history.clone();
        assert_eq!(reply_end, [1, 2, 3, 4]);
        let mut next = reply_end.clone();
        next.push(5);
        let mut fresh = Mock {
            recurrent: true,
            piece: usize::MAX,
            ..Mock::default()
        };
        let (stats, _) = run(&fx, &mut fresh, &request(&next, 1, None)).unwrap();
        assert_eq!(stats.cached_tokens, 4);
    }

    // covers S05-R014
    #[test]
    fn the_candidate_steps_give_the_same_tokens_and_save_the_last_row() {
        for sampling in [
            SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
            SamplerParams {
                temperature: 1.0,
                top_k: 3,
                seed: 5,
                ..SamplerParams::default()
            },
        ] {
            let mut outs = Vec::new();
            for top in [false, true] {
                let fx = Fixture::new();
                let mut seq = Mock {
                    recurrent: true,
                    piece: usize::MAX,
                    top,
                    ..Mock::default()
                };
                let req = GenRequest {
                    sampling,
                    ..request(&[1, 2, 3], 4, None)
                };
                let (_, out) = run(&fx, &mut seq, &req).unwrap();
                assert_eq!(seq.top_steps > 0, top);
                // the reply-end session read got the row after the last fed token, never an empty or older one
                let saved = seq
                    .saved_logits
                    .borrow()
                    .last()
                    .cloned()
                    .expect("a reply-end session");
                assert_eq!(saved, row(*seq.history.last().unwrap()), "top {top}");
                assert!(seq.pending.is_none(), "synced");
                outs.push((out, seq.history.clone()));
            }
            assert_eq!(outs[0], outs[1], "{sampling:?}");
        }
        // a non-finite logit fails the request with the full-row check's error
        let fx = Fixture::new();
        let mut seq = Mock {
            piece: usize::MAX,
            top: true,
            nan_step_at: Some(3),
            ..Mock::default()
        };
        let text = run(&fx, &mut seq, &request(&[1, 2, 3], 3, None))
            .unwrap_err()
            .to_string();
        assert!(
            text.contains("non-finite") && text.contains("logits") && text.contains("index 3"),
            "{text}"
        );
    }

    #[test]
    fn strata_checkpoint_false_saves_no_session_and_no_pin() {
        let fx = Fixture::new();
        let mut req = request(&[1, 2, 3, 4], 1, Some(3));
        req.checkpoint = false;
        let mut seq = Mock {
            recurrent: true,
            piece: 1,
            ..Mock::default()
        };
        run(&fx, &mut seq, &req).unwrap();
        assert!(fx.snapshots.lock().unwrap().best(&[1, 2, 3, 4]).is_none());
        assert!(fx.snapshots.lock().unwrap().best(&seq.history).is_none());
    }

    #[test]
    fn an_mtp_request_reuses_no_prefix_and_no_pin() {
        let mut fx = Fixture::new();
        fx.mtp = Some(empty_set());
        fx.snapshots
            .lock()
            .unwrap()
            .push(vec![1, 2], vec![1, 0, 0, 0, 2, 0, 0, 0], false);
        let mut seq = Mock {
            piece: usize::MAX,
            history: vec![1, 2, 3],
            ..Mock::default()
        };
        let (stats, _) = run(&fx, &mut seq, &request(&[1, 2, 3, 4], 1, Some(2))).unwrap();
        // the draft head needs the residual of every prompt token: the sequence starts over
        assert_eq!(stats.cached_tokens, 0);
        assert_eq!(&seq.history[..4], &[1, 2, 3, 4]);
        // no pin was saved: the only session is the one the test put there
        assert_eq!(
            fx.snapshots.lock().unwrap().best(&[1, 2, 3, 4]).unwrap().0,
            2
        );
    }

    #[test]
    fn a_session_covering_the_whole_prompt_seeds_the_logits() {
        let fx = Fixture::new();
        let ids: [u32; 3] = [1, 2, 3];
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        fx.snapshots
            .lock()
            .unwrap()
            .push(ids.to_vec(), bytes, false);
        let mut seq = Mock {
            piece: usize::MAX,
            ..Mock::default()
        };
        let (stats, out) = run(&fx, &mut seq, &request(&ids, 2, None)).unwrap();
        assert_eq!(stats.cached_tokens, 3);
        assert_eq!(stats.steps.reused_checkpoint, Some(0));
        // nothing of the prompt was fed: the stored logits start the decode, whose first feed is its own token
        assert_eq!(seq.fed, [4]);
        assert_eq!(out, [4, 5]);
    }

    #[test]
    fn the_decoder_adapter_feeds_a_window_and_keeps_the_last_row() {
        let mut m = Mock::default();
        let mut run = Run {
            seq: &mut m,
            err: None,
            self_proposed: 0,
        };
        assert!(run.feed(&[]).is_err());
        assert_eq!(run.feed(&[1, 2]).unwrap(), row(2));
        assert_eq!(run.seq.last, row(2));
        let rows = run.feed_all(&[3, 4]).unwrap();
        assert_eq!(rows.len(), 2 * V);
        assert_eq!(&rows[..V], row(3));
        assert_eq!(&rows[V..], row(4));
        assert_eq!(run.seq.last, row(4));
        assert!(run.feed_all(&[]).unwrap().is_empty());
    }

    #[test]
    fn the_decoder_adapter_delegates_and_returns_residuals() {
        let mut m = Mock::default();
        let mut run = Run {
            seq: &mut m,
            err: None,
            self_proposed: 0,
        };
        let (logits, res) = run.feed_traced(&[1], false).unwrap();
        assert_eq!(logits, row(1));
        assert!(res.is_none());
        let (rows, res) = run.feed_traced(&[1, 2], true).unwrap();
        assert_eq!(rows.len(), 2 * V);
        assert!(res.is_none());
        // a `qwen4exp` sequence returns a residual row per token
        run.seq.residual = true;
        let (rows, res) = run.feed_traced(&[3, 4], true).unwrap();
        assert_eq!(rows.len(), 2 * V);
        assert_eq!(res.unwrap().len(), 8);
        let (last, res) = run.feed_traced(&[5], false).unwrap();
        assert_eq!(last, row(5));
        assert_eq!(res.unwrap(), [0.25; 4]);
    }

    // covers S19-R105 (a saved session is built only when the session cache can keep it)
    #[test]
    fn a_session_over_the_cache_budget_is_not_read_back() {
        let small = Mock::default();
        assert!(
            save_fits(&small, 1000),
            "an unknown or small estimate never skips a save"
        );
        let at_budget = Mock {
            slot_estimate: 1000,
            ..Mock::default()
        };
        assert!(save_fits(&at_budget, 1000));
        let over = Mock {
            slot_estimate: 1001,
            ..Mock::default()
        };
        assert!(
            !save_fits(&over, 1000),
            "a session the cache would drop is not built"
        );
    }

    // covers S19-R119
    #[test]
    fn the_session_budget_follows_the_environment_then_the_host_memory() {
        let gib = |n: u64| {
            format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (n * 2) << 20,
                n << 20
            )
        };
        // an explicit number of MiB wins
        assert_eq!(snapshot_budget_from(Some("512"), Some(&gib(40))), 512 << 20);
        // a quarter of what is available, between 1 and 8 GiB
        assert_eq!(snapshot_budget_from(None, Some(&gib(24))), 6 << 30);
        assert_eq!(snapshot_budget_from(None, Some(&gib(53))), 8 << 30);
        assert_eq!(snapshot_budget_from(None, Some(&gib(2))), 1 << 30);
        // unreadable or unparsable: the 1 GiB floor
        assert_eq!(snapshot_budget_from(None, None), 1 << 30);
        assert_eq!(snapshot_budget_from(Some("lots"), Some("junk")), 1 << 30);
    }

    const TURN: u32 = 9;

    /// A chat prompt: `head` ordinary tokens, the turn marker, then a three-token generation prompt.
    fn chat_prompt(head: &[u32]) -> Vec<u32> {
        let mut v = head.to_vec();
        v.extend_from_slice(&[TURN, 50, 51, 52]);
        v
    }

    fn recurrent() -> Mock {
        Mock {
            recurrent: true,
            piece: usize::MAX,
            ..Mock::default()
        }
    }

    // covers S19-R118
    #[test]
    fn the_next_turn_of_a_chat_restores_the_turn_boundary_session() {
        let mut fx = Fixture::new();
        fx.turn = Some(TURN);
        let head: Vec<u32> = (100..400).collect();
        let turn1 = chat_prompt(&head);
        let mut seq = recurrent();
        run(&fx, &mut seq, &request(&turn1, 3, None)).unwrap();
        // the session saved is the one before the generation prompt, and the prompt-end one is not kept
        let (len, _, _) = fx.snapshots.lock().unwrap().best(&turn1).unwrap();
        assert_eq!(len, head.len(), "the boundary session, not the prompt end");
        // no reply-end session is kept beside the boundary one: it would cost a second device read-back after the last token
        // (seconds at 16k) to save re-reading the reply, which the boundary restore does in a few milliseconds
        let mut extended = seq.history().to_vec();
        extended.push(777);
        let (len, _, _) = fx.snapshots.lock().unwrap().best(&extended).unwrap();
        assert_eq!(len, head.len(), "the boundary session, not the reply end");
        // an identical repeat restores the boundary session and takes no new one; it must not keep a reply-end session either
        let mut again = recurrent();
        let (stats, _) = run(&fx, &mut again, &request(&turn1, 3, None)).unwrap();
        assert_eq!(stats.cached_tokens, head.len());
        let mut extended = again.history.clone();
        extended.push(777);
        let (len, _, _) = fx.snapshots.lock().unwrap().best(&extended).unwrap();
        assert_eq!(len, head.len(), "a repeat keeps no reply-end session");
        // turn 2 re-renders the reply, so it shares only the first turn's head
        let mut turn2 = head.clone();
        turn2.extend_from_slice(&[TURN, 600, 601, TURN, 602]);
        let turn2 = chat_prompt(&turn2);
        let (stats, _) = run(&fx, &mut seq, &request(&turn2, 2, None)).unwrap();
        assert_eq!(stats.cached_tokens, head.len());
        // turn 2 saved its own boundary session, so a repeat of it on a fresh sequence restores that one (a turn-3 prompt
        // would share it)
        let mut fresh = recurrent();
        let (stats, _) = run(&fx, &mut fresh, &request(&turn2, 2, None)).unwrap();
        assert_eq!(stats.cached_tokens, turn2.len() - 4);
    }

    // covers S19-R125
    #[test]
    fn prompt_path_sessions_encode_off_the_request_thread_and_stay_when_the_request_fails() {
        let head: Vec<u32> = (100..400).collect();
        let prompt = chat_prompt(&head);
        let n = prompt.len();
        let me = std::thread::current().id();
        // a pin and the prompt end: two sessions read on the prompt path, both encoded on worker threads
        let fx = Fixture::new();
        let mut seq = recurrent();
        run(&fx, &mut seq, &request(&prompt, 2, Some(150))).unwrap();
        let threads = seq.encode_threads.lock().unwrap().clone();
        assert_eq!(threads.len(), 2, "the pin and the prompt end");
        assert!(
            threads.iter().all(|&t| t != me),
            "encoded off the request thread"
        );
        let best = |fx: &Fixture, ids: &[u32]| fx.snapshots.lock().unwrap().best(ids).unwrap().0;
        assert_eq!(best(&fx, &prompt[..n - 1]), 150, "the pin session is kept");
        assert_eq!(best(&fx, &prompt), n, "the prompt-end session is kept");
        let mut extended = seq.history().to_vec();
        extended.push(777);
        assert_eq!(
            best(&fx, &extended),
            seq.history().len(),
            "the reply-end session after them"
        );
        // the first decode feed fails: the sessions read before it are kept, as the synchronous saves kept them
        let fx = Fixture::new();
        let mut seq = Mock {
            fail_step_at: Some(n),
            ..recurrent()
        };
        assert!(run(&fx, &mut seq, &request(&prompt, 2, Some(150))).is_err());
        assert_eq!(
            best(&fx, &prompt[..n - 1]),
            150,
            "the pin session survives the failure"
        );
        assert_eq!(
            best(&fx, &prompt),
            n,
            "the prompt-end session survives the failure"
        );
    }

    // covers S19-R118
    #[test]
    fn without_a_marker_or_below_the_minimum_the_prompt_end_session_stays() {
        let head: Vec<u32> = (100..400).collect();
        // no template marker
        let fx = Fixture::new();
        run(
            &fx,
            &mut recurrent(),
            &request(&chat_prompt(&head), 2, None),
        )
        .unwrap();
        let (len, _, _) = fx
            .snapshots
            .lock()
            .unwrap()
            .best(&chat_prompt(&head))
            .unwrap();
        assert_eq!(len, head.len() + 4, "no marker: the prompt end");
        // a boundary under DEVICE_TURN_MIN tokens
        let mut fx = Fixture::new();
        fx.turn = Some(TURN);
        let short = chat_prompt(&head[..100]);
        run(&fx, &mut recurrent(), &request(&short, 2, None)).unwrap();
        let (len, _, _) = fx.snapshots.lock().unwrap().best(&short).unwrap();
        assert_eq!(len, short.len(), "a short prompt: the prompt end");
    }

    // covers S19-R118
    #[test]
    fn a_pin_wins_over_the_turn_boundary_and_checkpoint_false_saves_nothing() {
        let mut fx = Fixture::new();
        fx.turn = Some(TURN);
        let head: Vec<u32> = (100..400).collect();
        let prompt = chat_prompt(&head);
        run(&fx, &mut recurrent(), &request(&prompt, 2, Some(150))).unwrap();
        // below the prompt end (still saved, S19-R105) the only session is the pin: no boundary session at 300
        let below_end = &prompt[..prompt.len() - 1];
        let (len, _, _) = fx.snapshots.lock().unwrap().best(below_end).unwrap();
        assert_eq!(len, 150, "the pin, not the boundary");
        let mut fx = Fixture::new();
        fx.turn = Some(TURN);
        let mut req = request(&prompt, 2, None);
        req.checkpoint = false;
        run(&fx, &mut recurrent(), &req).unwrap();
        assert!(fx.snapshots.lock().unwrap().best(&prompt).is_none());
    }

    #[test]
    fn a_recurrent_model_with_a_device_point_rolls_back_without_a_snapshot() {
        let mut m = Mock {
            recurrent: true,
            device_marks: true,
            slot_fails: true,
            history: vec![1, 2],
            last: row(2),
            ..Mock::default()
        };
        let mut run = Run {
            seq: &mut m,
            err: None,
            self_proposed: 0,
        };
        let ck = run.checkpoint();
        assert!(matches!(&ck, RunCheckpoint::Device(l) if *l == row(2)));
        run.feed(&[3, 4]).unwrap();
        run.restore(&ck);
        assert!(run.err.is_none());
        assert_eq!(run.seq.history, [1, 2]);
        assert_eq!(run.seq.last, row(2));
    }

    #[test]
    fn the_decoder_adapter_checkpoints_and_restores_each_state_kind() {
        // attention-only: a position rollback
        let mut m = Mock {
            history: vec![1, 2, 3],
            last: row(3),
            ..Mock::default()
        };
        let mut run = Run {
            seq: &mut m,
            err: None,
            self_proposed: 0,
        };
        let ck = run.checkpoint();
        assert!(matches!(ck, RunCheckpoint::Position(3)));
        run.restore(&ck);
        assert_eq!(run.seq.truncated_to, [3]);
        run.seq.truncate_fails = true;
        run.restore(&ck);
        assert!(matches!(
            run.feed(&[1]),
            Err(ModelError::Unsupported(m)) if m == "an earlier device step failed"
        ));
        // recurrent: a state snapshot
        let mut m = Mock {
            recurrent: true,
            history: vec![1, 2],
            last: row(2),
            ..Mock::default()
        };
        let mut run = Run {
            seq: &mut m,
            err: None,
            self_proposed: 0,
        };
        let ck = run.checkpoint();
        assert!(matches!(&ck, RunCheckpoint::Snapshot(Some(_))));
        run.seq.history.clear();
        run.restore(&ck);
        assert_eq!(run.seq.history, [1, 2]);
        assert_eq!(run.seq.last, row(2));
        // a snapshot that could not be taken fails the restore
        run.seq.slot_fails = true;
        let ck = run.checkpoint();
        assert!(matches!(&ck, RunCheckpoint::Snapshot(None)));
        run.restore(&ck);
        assert!(run.feed(&[1]).is_err());
    }
}
