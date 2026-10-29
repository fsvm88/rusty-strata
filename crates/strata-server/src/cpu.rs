//! The real engine: GGUF model on the reference CPU backend.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use strata_engine::arch::{Arch, ArchError};
use strata_engine::attention::KvFormat;
use strata_engine::model::{ModelError, Qwen35Moe, SeqState};
use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_engine::prefix_cache::PrefixCache;
use strata_engine::sampler::SamplerParams;
use strata_engine::slotfile::Slot;
use strata_engine::speculate::{DecodeError, DecodeParams, Decoder, Ending, LookupDrafter, decode};
use strata_gguf::{GgufError, GgufSet};
use strata_template::{ChatTemplate, TemplateError};
use strata_tok::{TokError, Tokenizer};

use crate::engine::{Engine, EngineError, Finish, GenRequest, GenStats, SlotFail, SlotInfo};

/// Errors loading a model.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// GGUF problem.
    #[error(transparent)]
    Gguf(#[from] GgufError),
    /// Tokenizer problem.
    #[error(transparent)]
    Tok(#[from] TokError),
    /// Template problem.
    #[error(transparent)]
    Template(#[from] TemplateError),
    /// Model problem.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Unsupported architecture.
    #[error(transparent)]
    Arch(#[from] ArchError),
    /// Anything else.
    #[error("{0}")]
    Other(String),
}

/// Prompt tokens processed per pass when the setting is `auto` or absent (spec S09-R002: chunked prefill,
/// bit-identical to token-by-token for any chunk size). `auto` does not size by memory yet.
pub const DEFAULT_PREFILL_CHUNK: usize = 64;

/// Parses a prefill setting (`--prefill`, `model.prefill`): `auto` gives [`DEFAULT_PREFILL_CHUNK`], otherwise a
/// whole number of tokens of at least 1 (spec S09-R002).
///
/// # Errors
/// A message naming the valid spellings, for anything else (including 0 and negative numbers).
pub fn parse_prefill(text: &str) -> Result<usize, String> {
    let t = text.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok(DEFAULT_PREFILL_CHUNK);
    }
    match t.parse::<usize>() {
        Ok(n) if n >= 1 => Ok(n),
        Ok(_) => Err(format!(
            "prefill chunk must be at least 1 token (got {t:?}); choose auto or a whole number of tokens"
        )),
        Err(_) => Err(format!(
            "unknown prefill setting {t:?}; choose auto or a whole number of tokens"
        )),
    }
}

/// Memory ran out while reading a prompt chunk (spec S09-R006). The reference engine never reports this itself: a
/// Rust allocation failure aborts the process. Only the test seam [`PrefillProbe`] produces it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutOfMemory;

/// Runs before each prefill pass with the prompt tokens already done and the chunk about to be fed. `Err` fails that
/// pass as out of memory, so the engine retries the chunk at half size (spec S09-R006). Also a seam for observing
/// progress (spec S09-R004). A test seam, not a configuration surface.
pub type PrefillProbe = Arc<dyn Fn(usize, &[u32]) -> Result<(), OutOfMemory> + Send + Sync>;

/// Memory the prompt snapshots may use, and how many are kept (spec S10-R005).
const CACHE_BYTES: usize = 1 << 30;
const CACHE_ENTRIES: usize = 6;

/// The architectures the reference engine runs.
enum AnyModel {
    Qwen35(Box<Qwen35Moe<'static>>),
    Qwen4(Box<Qwen4Exp<'static>>),
}

#[derive(Clone)]
enum AnyState {
    Qwen35(SeqState),
    Qwen4(SeqState4),
}

/// A rollback point of an [`AnyState`].
enum AnyCheckpoint {
    Qwen35(strata_engine::model::Checkpoint),
    Qwen4(strata_engine::model4::Checkpoint4),
}

impl AnyState {
    fn checkpoint(&self) -> AnyCheckpoint {
        match self {
            Self::Qwen35(s) => AnyCheckpoint::Qwen35(s.checkpoint()),
            Self::Qwen4(s) => AnyCheckpoint::Qwen4(s.checkpoint()),
        }
    }

    fn restore(&mut self, ck: &AnyCheckpoint) {
        match (self, ck) {
            (Self::Qwen35(s), AnyCheckpoint::Qwen35(c)) => s.restore(c),
            (Self::Qwen4(s), AnyCheckpoint::Qwen4(c)) => s.restore(c),
            _ => unreachable!("a checkpoint belongs to the state it was taken from"),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Qwen35(s) => s.bytes(),
            Self::Qwen4(s) => s.bytes(),
        }
    }
}

impl AnyModel {
    fn new_state(&self, kv: KvFormat) -> AnyState {
        match self {
            Self::Qwen35(m) => AnyState::Qwen35(m.new_state_with(kv)),
            Self::Qwen4(m) => AnyState::Qwen4(m.new_state_with(kv)),
        }
    }

    /// Feeds `tokens` (a chunk) and returns the logits after the last one.
    fn feed(&self, st: &mut AnyState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        match (self, st) {
            (Self::Qwen35(m), AnyState::Qwen35(s)) => m.forward_batch(s, tokens),
            (Self::Qwen4(m), AnyState::Qwen4(s)) => m.forward_batch(s, tokens),
            _ => unreachable!("state kind matches the model kind"),
        }
    }

    /// As [`Self::feed`], with the logits after every token of the chunk.
    fn feed_all(&self, st: &mut AnyState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        match (self, st) {
            (Self::Qwen35(m), AnyState::Qwen35(s)) => m.forward_batch_all(s, tokens),
            (Self::Qwen4(m), AnyState::Qwen4(s)) => m.forward_batch_all(s, tokens),
            _ => unreachable!("state kind matches the model kind"),
        }
    }
}

/// The weights and the mapping they borrow. `model` is declared first so it drops before `set`.
struct Loaded {
    /// Fingerprint session files are bound to (spec S16-R002).
    model_id: String,
    /// Snapshots of processed prompts (spec S10); dies with the weights.
    cache: Mutex<PrefixCache<AnyState>>,
    model: AnyModel,
    #[allow(dead_code)] // owned only to keep the mapping alive
    // Boxed so its address is stable while `model` borrows it; never exposed.
    set: Box<GgufSet>,
}

impl Loaded {
    #[allow(unsafe_code)] // the self-referential mapping; see the SAFETY comment inside
    fn open(path: &Path) -> Result<Self, LoadError> {
        let set = Box::new(GgufSet::open(path)?);
        // a cut-short file would crash the process (SIGBUS) mid-generation: refuse it here (spec S16-R005)
        set.check_complete()?;
        // SAFETY: `set` is heap-allocated and owned by the returned `Loaded`, which drops `model` (the only borrower)
        // before `set`; the 'static lifetime never escapes this struct's methods.
        let static_set: &'static GgufSet = unsafe { &*std::ptr::from_ref::<GgufSet>(&*set) };
        let model = match static_set
            .get_str("general.architecture")
            .unwrap_or_default()
        {
            "qwen4exp" => AnyModel::Qwen4(Box::new(Qwen4Exp::load(static_set)?)),
            _ => AnyModel::Qwen35(Box::new(Qwen35Moe::load(static_set)?)),
        };
        let model_id = static_set.model_id().to_string();
        Ok(Self {
            model_id,
            cache: Mutex::new(PrefixCache::new(CACHE_BYTES, CACHE_ENTRIES)),
            model,
            set,
        })
    }
}

/// Reference CPU engine (`qwen35moe` and `qwen4exp`). The tokenizer and template stay resident; the weights can be
/// unloaded and are loaded again on demand (spec S13-R005).
pub struct CpuEngine {
    tok: Tokenizer,
    template: ChatTemplate,
    model: Mutex<Option<Arc<Loaded>>>,
    name: String,
    file: std::path::PathBuf,
    path: String,
    context: usize,
    stop: Vec<u32>,
    /// Program run before each load (spec S13-R006).
    before_load: Vec<String>,
    /// Chat turn marker: prompt snapshots are taken before the last one.
    turn: Option<u32>,
    /// Storage precision of the attention KV cache (spec S07-R004).
    kv: KvFormat,
    /// Longest prompt-lookup draft verified per step; 0 turns speculation off (spec S06).
    spec_draft: usize,
    /// Draw sampled tokens by Gumbel-max (spec S05-R010); greedy decoding ignores it.
    gumbel: bool,
    /// Prompt tokens per prefill pass (spec S09-R002).
    prefill_chunk: usize,
    /// Test seam run before each prefill pass (spec S09-R004/R006); `None` in production.
    prefill_probe: Option<PrefillProbe>,
    /// Prompt tokens served from the cache by the latest request (for tests and diagnostics).
    pub last_reused: std::sync::atomic::AtomicUsize,
}

impl CpuEngine {
    /// Reads the tokenizer and template and loads the weights.
    ///
    /// # Errors
    /// [`LoadError`].
    pub fn load(path: &Path, name: &str, context: usize) -> Result<Self, LoadError> {
        let e = Self::open_lazy(path, name, context)?;
        Engine::load(&e).map_err(|err| match err {
            EngineError::Failed(m) => LoadError::Other(m),
        })?;
        Ok(e)
    }

    /// Reads the tokenizer and template only; the weights load on first use.
    ///
    /// # Errors
    /// [`LoadError`].
    pub fn open_lazy(path: &Path, name: &str, context: usize) -> Result<Self, LoadError> {
        let set = GgufSet::open(path)?;
        set.check_complete()?;
        Arch::from_name(set.get_str("general.architecture").unwrap_or_default())?;
        let tok = Tokenizer::from_gguf(&set)?;
        let template = ChatTemplate::from_gguf(&set)?;
        let stop = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| tok.token_id(s))
            .collect();
        let tok_turn = tok.token_id("<|im_start|>");
        Ok(Self {
            tok,
            template,
            model: Mutex::new(None),
            name: name.to_owned(),
            file: path.to_owned(),
            path: path.display().to_string(),
            context,
            stop,
            before_load: Vec::new(),
            turn: tok_turn,
            kv: KvFormat::default(),
            spec_draft: 0,
            gumbel: false,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            prefill_probe: None,
            last_reused: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Sets the KV cache precision for new sessions (default full precision; `Int8` needs a quarter of the memory).
    #[must_use]
    pub fn with_kv(mut self, kv: KvFormat) -> Self {
        self.kv = kv;
        self
    }

    /// Sets the prompt tokens per prefill pass (spec S09-R002); the text does not change with it. Values below 1
    /// count as 1.
    #[must_use]
    pub fn with_prefill(mut self, tokens: usize) -> Self {
        self.prefill_chunk = tokens.max(1);
        self
    }

    /// Installs the test seam [`PrefillProbe`] (spec S09-R004/R006). Not a configuration surface.
    #[doc(hidden)]
    #[must_use]
    pub fn with_prefill_probe(mut self, probe: PrefillProbe) -> Self {
        self.prefill_probe = Some(probe);
        self
    }

    /// Runs the probe for one prefill pass; `Err` means that pass is out of memory.
    fn probe_pass(&self, done: usize, chunk: &[u32]) -> Result<(), OutOfMemory> {
        self.prefill_probe
            .as_ref()
            .map_or(Ok(()), |p| p(done, chunk))
    }

    /// Verifies up to `n` prompt-lookup draft tokens per step (0 = off). The text never changes: a draft is kept
    /// only when plain decoding would have produced it (spec S06-R001/R002).
    #[must_use]
    pub fn with_speculation(mut self, n: usize) -> Self {
        self.spec_draft = n;
        self
    }

    /// Draws sampled tokens by Gumbel-max instead of the Philox inverse-CDF (spec S05-R010) for every request. Greedy
    /// decoding is unchanged.
    #[must_use]
    pub fn with_gumbel(mut self, on: bool) -> Self {
        self.gumbel = on;
        self
    }

    /// Sets the hook run before every load of the weights; a failing hook blocks the load.
    #[must_use]
    pub fn with_before_load(mut self, argv: Vec<String>) -> Self {
        self.before_load = argv;
        self
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Option<Arc<Loaded>>> {
        self.model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn weights(&self) -> Result<Arc<Loaded>, EngineError> {
        let mut slot = self.slot();
        if let Some(m) = slot.as_ref() {
            return Ok(m.clone());
        }
        if !self.before_load.is_empty() {
            let out = crate::hook::run(&self.before_load, std::time::Duration::from_secs(120))
                .map_err(EngineError::Failed)?;
            if !out.trim().is_empty() {
                eprintln!("before_load: {}", out.trim());
            }
        }
        let m = Arc::new(Loaded::open(&self.file).map_err(|e| EngineError::Failed(e.to_string()))?);
        *slot = Some(m.clone());
        Ok(m)
    }
}

impl Engine for CpuEngine {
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
    fn load(&self) -> Result<(), EngineError> {
        self.weights().map(|_| ())
    }
    fn slot_save(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let w = self.slot().clone().ok_or_else(|| {
            SlotFail::Refused("there is no session to save: the model is not loaded".into())
        })?;
        let latest = w
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .latest();
        let (ids, state, logits) =
            latest.ok_or_else(|| SlotFail::Refused("there is no session to save yet".into()))?;
        let bytes = match &state {
            AnyState::Qwen35(s) => Slot::encode_qwen35(&w.model_id, &ids, s, &logits),
            AnyState::Qwen4(s) => Slot::encode_qwen4(&w.model_id, &ids, s, &logits),
        };
        crate::slots::write_atomic(path, &bytes)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        Ok(SlotInfo {
            tokens: ids.len(),
            bytes: bytes.len() as u64,
        })
    }
    fn slot_restore(&self, path: &Path) -> Result<SlotInfo, SlotFail> {
        let bytes = std::fs::read(path)
            .map_err(|e| SlotFail::Failed(format!("{}: {e}", path.display())))?;
        let w = self
            .weights()
            .map_err(|e| SlotFail::Failed(e.to_string()))?;
        let slot =
            Slot::decode(&bytes, &w.model_id).map_err(|e| SlotFail::Refused(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let state = match &w.model {
            AnyModel::Qwen35(m) => slot.into_qwen35(m).map(AnyState::Qwen35),
            AnyModel::Qwen4(m) => slot.into_qwen4(m).map(AnyState::Qwen4),
        }
        .map_err(|e| SlotFail::Refused(e.to_string()))?;
        let size = state.bytes();
        let n = ids.len();
        w.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ids, state, Some(logits), size);
        Ok(SlotInfo {
            tokens: n,
            bytes: bytes.len() as u64,
        })
    }
    fn unload(&self) -> bool {
        // a running generation keeps its own Arc, so the memory goes when that one ends
        self.slot().take().is_some()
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
        let fail = |e: ModelError| EngineError::Failed(e.to_string());
        let weights = self.weights()?;
        let model = &weights.model;
        let cancelled = || GenStats {
            completion_tokens: 0,
            cached_tokens: 0,
            finish: Finish::Cancelled,
        };
        let cache = &weights.cache;
        let hit = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .lookup(&req.ids);
        let (mut st, start, mut logits) = match hit {
            Some(h) => (h.state, h.len, h.logits.unwrap_or_default()),
            None => (model.new_state(self.kv), 0, Vec::new()),
        };
        self.last_reused.store(start, Ordering::Relaxed);
        req.prefill.start(req.ids.len(), start);
        let snapshot = |st: &AnyState, upto: usize, logits: Option<Vec<f32>>| {
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(req.ids[..upto].to_vec(), st.clone(), logits, st.bytes());
        };
        // a snapshot before the last chat turn survives the next request re-rendering the reply; one at the end
        // serves an identical or extended prompt
        let boundary = self
            .turn
            .and_then(|t| req.ids.iter().rposition(|&i| i == t))
            .filter(|&b| b > start);
        let mut at = start;
        // the chunk size in effect; a pass that runs out of memory halves it for the rest of the prompt (S09-R006)
        let mut size = self.prefill_chunk;
        for end in boundary
            .into_iter()
            .chain([req.ids.len()])
            .filter(|&e| e > start)
        {
            while at < end {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(cancelled());
                }
                let to = (at + size).min(end);
                if self.probe_pass(at, &req.ids[at..to]).is_err() {
                    if to - at > 1 {
                        // the failed pass ran nothing: the state is as before it, so retry the same tokens smaller
                        size = ((to - at) / 2).max(1);
                        continue;
                    }
                    return Err(EngineError::Failed(
                        "out of memory while reading the prompt, even one token per pass".into(),
                    ));
                }
                logits = model.feed(&mut st, &req.ids[at..to]).map_err(fail)?;
                req.progress.fetch_add(1, Ordering::Relaxed);
                req.prefill.advance(to);
                at = to;
            }
            snapshot(&st, end, (end == req.ids.len()).then(|| logits.clone()));
        }
        struct Run<'a> {
            model: &'a AnyModel,
            st: &'a mut AnyState,
        }
        impl Decoder for Run<'_> {
            type Checkpoint = AnyCheckpoint;
            fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
                self.model.feed(self.st, t)
            }
            fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
                self.model.feed_all(self.st, t)
            }
            fn checkpoint(&self) -> AnyCheckpoint {
                self.st.checkpoint()
            }
            fn restore(&mut self, ck: &AnyCheckpoint) {
                self.st.restore(ck);
            }
        }
        let sampling = SamplerParams {
            gumbel: self.gumbel,
            ..req.sampling
        };
        let params = DecodeParams {
            sampling: &sampling,
            stop: &self.stop,
            max_new: req.max_new,
            max_draft: self.spec_draft,
        };
        let (produced, ending) = decode(
            &mut Run { model, st: &mut st },
            // prompt lookup is the default drafter (S06-R030); `spec_draft` 0 means plain decoding
            &mut LookupDrafter::new(self.spec_draft),
            &req.ids,
            logits,
            &params,
            &|| cancel.load(Ordering::Relaxed),
            &mut |id| {
                on_token(id);
                req.progress.fetch_add(1, Ordering::Relaxed);
            },
        )
        .map_err(|e| match e {
            DecodeError::Model(m) => fail(m),
            DecodeError::Sampler(s) => EngineError::Failed(s.to_string()),
        })?;
        Ok(GenStats {
            completion_tokens: produced,
            cached_tokens: start,
            finish: match ending {
                Ending::Length => Finish::Length,
                Ending::Stop => Finish::Stop,
                Ending::Cancelled => Finish::Cancelled,
            },
        })
    }
}
