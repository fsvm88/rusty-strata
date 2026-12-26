//! The real engine: GGUF model on the reference CPU backend.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError, Weak};

use strata_engine::arch::{Arch, ArchError};
use strata_engine::attention::KvFormat;
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::deepseek2::Deepseek2;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek4::{Dspark, DsparkDrafter};
use strata_engine::deepseek41::Deepseek41;
use strata_engine::gemma4::Gemma4;
use strata_engine::gptoss::GptOss;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::{ModelError, Qwen35Moe, SeqState};
use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_engine::mtp::{
    MtpDrafter, MtpOptions, MtpStats, MtpSubsetHead, MtpTuning, draft_head_report,
};
use strata_engine::nemochonk::NemoChonk;
use strata_engine::nemotron_h::NemotronH;
use strata_engine::offload::{MatvecOffload, OffloadStats, StoreMemory, StoreState};
use strata_engine::prefix_cache::{PrefixCache, Role};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::rope::{RopeScaling, RopeScalingArgs};
use strata_engine::sampler::SamplerParams;
use strata_engine::seq_lm::SeqLm;
use strata_engine::slotfile::Slot;
use strata_engine::speculate::{
    DecodeError, DecodeParams, Decoder, Drafter, Ending, LookupDrafter, decode,
};
use strata_gguf::{GgufError, GgufSet};
use strata_template::{ChatTemplate, TemplateError};
use strata_tok::{SpecialTokens, TokError, Tokenizer};

use crate::device::{Refusal, Skipped};
use crate::offload_device::{AutoOffload, Offload};
use crate::prompt_cache::Schedule;
use crate::vram_governor::{StoreAction, StoreGuard};

use crate::engine::{
    Engine, EngineError, Finish, GenRequest, GenStats, LoadInfo, Phase, SlotFail, SlotInfo,
    StepStats, Timed,
};

/// The probe user text the turn derivation looks for in the rendered template (spec S10-R008).
const TURN_PROBE_USER: &str = "strata-turn-probe-user";
/// The probe assistant reply the end-of-turn derivation looks for in the rendered template (spec S10-R009).
const TURN_PROBE_REPLY: &str = "strata-turn-probe-reply";

/// Derives from the chat template the prompt-cache turn marker and the token that closes an assistant turn (spec
/// S10-R008/R009). The probe renders one user message and one assistant reply. The marker is the last special token
/// before the probe user text; the end-of-turn token is the first special token after the probe reply. Each is `None`
/// when the render fails or the probe does not show it. A wrong or missing marker costs prompt-cache reuse only, never
/// output (S10-R001).
#[must_use]
pub fn template_turn_tokens(
    tok: &Tokenizer,
    template: &ChatTemplate,
) -> (Option<u32>, Option<u32>) {
    let mut ctx = serde_json::json!({
        "messages": [
            {"role": "user", "content": TURN_PROBE_USER},
            {"role": "assistant", "content": TURN_PROBE_REPLY},
        ],
        "add_generation_prompt": false,
    });
    crate::template_special_vars(tok, &mut ctx);
    let Ok(rendered) = template.render(&ctx) else {
        return (None, None);
    };
    let specials = |text: &str| -> Vec<u32> {
        tok.encode(text, true)
            .unwrap_or_default()
            .into_iter()
            .filter(|&id| tok.is_special(id))
            .collect()
    };
    let turn = rendered
        .find(TURN_PROBE_USER)
        .and_then(|p| specials(&rendered[..p]).last().copied());
    let end = rendered.find(TURN_PROBE_REPLY).and_then(|p| {
        specials(&rendered[p + TURN_PROBE_REPLY.len()..])
            .first()
            .copied()
    });
    (turn, end)
}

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

/// Memory the prompt snapshots may use when nothing says otherwise (spec S10-R005, upstream
/// `--conversation-cache-mib`: the "parked conversations" of a different chat live in the same snapshot cache, so its
/// byte budget is the parking budget). Enough for a `nemochonk` chat of 65,000 tokens and its checkpoints (1.3 GiB a snapshot).
pub const DEFAULT_PROMPT_CACHE_MIB: usize = 4096;
/// How many prompt snapshots are kept when nothing says otherwise (spec S10-R005; the upstream `--prompt-cache` slot
/// count). 0 turns the cache off.
pub const DEFAULT_PROMPT_CACHE: usize = 6;

/// The architectures the reference engine runs: every family behind [`SeqLm`], and `qwen4exp`.
enum AnyModel {
    Seq(Box<dyn SeqLm>),
    Qwen4(Box<Qwen4Exp<'static>>),
}

#[derive(Clone)]
enum AnyState {
    /// The shared [`SeqState`] of every [`SeqLm`] family: `qwen35moe` (recurrent and attention layers), `qwen3moe`,
    /// `qwen2moe`, `llama` with experts (`mixtral`), `gpt-oss` and `deepseek2` (attention-only; windowed layers keep
    /// every cell, and one latent row per position on the key side), and `deepseek4` / `deepseek41` (window and
    /// compressor state, `LayerState::Dsv4`).
    Seq(SeqState),
    Qwen4(SeqState4),
}

/// A rollback point of an [`AnyState`].
enum AnyCheckpoint {
    Seq(strata_engine::model::Checkpoint),
    Qwen4(strata_engine::model4::Checkpoint4),
}

/// A decode state of one model kind handed to a model of the other (cannot happen: a state is built by its model).
fn kind_mismatch() -> ModelError {
    ModelError::Unsupported("decode state does not belong to this model (internal error)".into())
}

impl AnyState {
    fn checkpoint(&self) -> AnyCheckpoint {
        match self {
            Self::Seq(s) => AnyCheckpoint::Seq(s.checkpoint()),
            Self::Qwen4(s) => AnyCheckpoint::Qwen4(s.checkpoint()),
        }
    }

    #[allow(
        clippy::unreachable,
        reason = "a checkpoint is only ever restored into the state it was taken from; the trait cannot return an error (ADR 0040)"
    )]
    fn restore(&mut self, ck: &AnyCheckpoint) {
        match (self, ck) {
            (Self::Seq(s), AnyCheckpoint::Seq(c)) => s.restore(c),
            (Self::Qwen4(s), AnyCheckpoint::Qwen4(c)) => s.restore(c),
            _ => unreachable!("a checkpoint belongs to the state it was taken from"),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Seq(s) => s.bytes(),
            Self::Qwen4(s) => s.bytes(),
        }
    }

    /// The attention KV bytes of the sequence (S23-R018): every family reports them, `qwen4exp` through its own
    /// `SeqState4::kv_bytes` (the same rule as the other families).
    fn kv_bytes(&self) -> Option<usize> {
        match self {
            Self::Seq(s) => Some(s.kv_bytes()),
            Self::Qwen4(s) => Some(s.kv_bytes()),
        }
    }
}

impl AnyModel {
    /// The rope scaling the file carries (spec S20), before the flags/config override.
    fn rope_scaling(&self) -> RopeScaling {
        match self {
            Self::Seq(m) => m.rope_scaling(),
            Self::Qwen4(m) => m.rope_scaling(),
        }
    }

    /// Installs the run's resolved rope scaling (spec S20), before any token is fed.
    fn set_rope_scaling(&mut self, scaling: RopeScaling) -> Result<(), ModelError> {
        match self {
            Self::Seq(m) => m.set_rope_scaling(scaling),
            Self::Qwen4(m) => m.set_rope_scaling(scaling),
        }
    }

    /// Feeds `tokens` like [`Self::feed`] (`all_rows` false) or [`Self::feed_all`] (true), and returns the residual rows
    /// too when the model has them (S06-R015). The [`SeqLm`] families have none (no MTP for them).
    fn feed_traced(
        &self,
        st: &mut AnyState,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        match (self, st) {
            (Self::Seq(m), AnyState::Seq(s)) => {
                let logits = if all_rows {
                    m.forward_batch_all(s, tokens)?
                } else {
                    m.forward_batch(s, tokens)?
                };
                Ok((logits, None))
            }
            (Self::Qwen4(m), AnyState::Qwen4(s)) => {
                let (logits, res) = if all_rows {
                    m.forward_batch_all_residuals(s, tokens)?
                } else {
                    m.forward_batch_residuals(s, tokens)?
                };
                Ok((logits, Some(res)))
            }
            _ => Err(kind_mismatch()),
        }
    }

    /// As [`Self::feed_traced`] for the DSpark drafter (spec S25-R007): the "residual rows" are the target's stacked taps of `layers`.
    fn feed_taps(
        &self,
        st: &mut AnyState,
        tokens: &[u32],
        layers: &[usize],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        match (self, st) {
            (Self::Seq(m), AnyState::Seq(s)) => {
                let (logits, taps) = m.forward_batch_taps(s, tokens, layers, all_rows)?;
                Ok((logits, Some(taps)))
            }
            _ => Err(ModelError::Unsupported(
                "this model has no hidden-state taps".into(),
            )),
        }
    }

    fn new_state(&self, kv: KvFormat) -> AnyState {
        match self {
            Self::Seq(m) => AnyState::Seq(m.new_state_with(kv)),
            Self::Qwen4(m) => AnyState::Qwen4(m.new_state_with(kv)),
        }
    }

    /// Feeds `tokens` (a chunk) and returns the logits after the last one.
    fn feed(&self, st: &mut AnyState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        match (self, st) {
            (Self::Seq(m), AnyState::Seq(s)) => m.forward_batch(s, tokens),
            (Self::Qwen4(m), AnyState::Qwen4(s)) => m.forward_batch(s, tokens),
            _ => Err(kind_mismatch()),
        }
    }

    /// As [`Self::feed`], with the logits after every token of the chunk.
    fn feed_all(&self, st: &mut AnyState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        match (self, st) {
            (Self::Seq(m), AnyState::Seq(s)) => m.forward_batch_all(s, tokens),
            (Self::Qwen4(m), AnyState::Qwen4(s)) => m.forward_batch_all(s, tokens),
            _ => Err(kind_mismatch()),
        }
    }
}

/// The weights and the mapping they borrow. `model` is declared first so it drops before `set`.
struct Loaded {
    /// The device offload of this model's matrices (S27-R009); declared first so it is gone before the mapping is.
    offload: Option<strata_engine::offload::Registration>,
    /// That offload and the guard of its expert store, for the requests that run on these weights (S27-R025).
    guarded: Option<(Weak<dyn MatvecOffload>, StoreGuard)>,
    /// Fingerprint session files are bound to (spec S16-R002).
    model_id: String,
    /// Snapshots of processed prompts (spec S10); dies with the weights.
    cache: Mutex<PrefixCache<AnyState>>,
    model: AnyModel,
    /// The DSpark drafter bound to this model (spec S25); declared before `set` so it drops first.
    dspark: Option<DsparkBinding>,
    /// The model file itself carries the draft head (S17-R006: `qwen4exp` with `mtp.*` tensors): with drafting on and
    /// no `--mtp`, the engine opens the main file again as its own draft source.
    mtp_embedded: bool,
    #[allow(dead_code)] // owned only to keep the mapping alive
    // Boxed so its address is stable while `model` borrows it; never exposed.
    set: Box<GgufSet>,
}

/// A DSpark drafter and the mapping it borrows (spec S25-R007).
struct DsparkBinding {
    drafter: Dspark<'static>,
    #[allow(dead_code)] // owned only to keep the mapping alive; drops after `drafter`
    set: Box<GgufSet>,
}

impl Loaded {
    #[allow(unsafe_code)] // the self-referential mapping; see the SAFETY comment inside
    #[allow(clippy::too_many_arguments)]
    fn open(
        path: &Path,
        mtp: Option<&Path>,
        dspark: Option<&Path>,
        rope: &RopeScalingArgs,
        cache_entries: usize,
        cache_bytes: usize,
    ) -> Result<Self, LoadError> {
        let set = Box::new(GgufSet::open(path)?);
        // a cut-short file would crash the process (SIGBUS) mid-generation: refuse it here (spec S16-R005)
        set.check_complete()?;
        // SAFETY: `set` is heap-allocated and owned by the returned `Loaded`, which drops `model` (the only borrower)
        // before `set`; the 'static lifetime never escapes this struct's methods.
        let static_set: &'static GgufSet = unsafe { &*std::ptr::from_ref::<GgufSet>(&*set) };
        // exhaustive on the registry: a new family is a compile error here until it is wired in
        let mut model = match Arch::from_gguf(static_set)? {
            Arch::Qwen35Moe | Arch::Qwen35 => AnyModel::Seq(Box::new(Qwen35Moe::load(static_set)?)),
            Arch::Qwen4Exp => AnyModel::Qwen4(Box::new(Qwen4Exp::load(static_set)?)),
            Arch::Gemma4 => AnyModel::Seq(Box::new(Gemma4::load(static_set)?)),
            Arch::Lfm2Moe => AnyModel::Seq(Box::new(Lfm2Moe::load(static_set)?)),
            Arch::NemotronHMoe => AnyModel::Seq(Box::new(NemotronH::load(static_set)?)),
            Arch::Nemochonk => AnyModel::Seq(Box::new(NemoChonk::load(static_set)?)),
            Arch::Granitehybrid => AnyModel::Seq(Box::new(GraniteHybrid::load(static_set)?)),
            Arch::Bailingmoe3 => AnyModel::Seq(Box::new(BailingMoe3::load(static_set)?)),
            Arch::Qwen3Moe | Arch::Qwen3 => AnyModel::Seq(Box::new(Qwen3Moe::load(static_set)?)),
            Arch::Qwen2Moe => AnyModel::Seq(Box::new(Qwen2Moe::load(static_set)?)),
            Arch::Mixtral => AnyModel::Seq(Box::new(Mixtral::load(static_set)?)),
            Arch::GptOss => AnyModel::Seq(Box::new(GptOss::load(static_set)?)),
            Arch::Deepseek2 | Arch::Deepseek32 => {
                AnyModel::Seq(Box::new(Deepseek2::load(static_set)?))
            }
            Arch::Deepseek4 => AnyModel::Seq(Box::new(Deepseek4::load(static_set)?)),
            Arch::Deepseek41 => AnyModel::Seq(Box::new(Deepseek41::load(static_set)?)),
        };
        // the rope config resolves here, before any token exists: flags/config over the model file's keys over the
        // defaults (spec S20). The KV cache stores keys after rotation, so this can only happen before the first feed.
        let resolved = rope
            .resolve(&model.rope_scaling())
            .map_err(LoadError::Other)?;
        model.set_rope_scaling(resolved)?;
        if let Some(mtp) = mtp {
            // bind the draft file once now, so a wrong file is a load error and not a failure mid-request
            let mtp_set = GgufSet::open(mtp)?;
            mtp_set.check_complete()?;
            match &model {
                AnyModel::Qwen4(m) => {
                    MtpDrafter::load(&mtp_set, m)?;
                }
                AnyModel::Seq(_) => {
                    return Err(LoadError::Other(
                        "--mtp needs a qwen4exp model; this model is not qwen4exp".into(),
                    ));
                }
            }
        }
        let dspark = match dspark {
            None => None,
            Some(path) => {
                // bound once now, so a wrong drafter is a load error and not a failure mid-request (S25-R001, R008)
                let dset = Box::new(GgufSet::open(path)?);
                dset.check_complete()?;
                // SAFETY: as for `set`: the binding owns `dset` and drops the drafter (the only borrower) first.
                let static_dset: &'static GgufSet =
                    unsafe { &*std::ptr::from_ref::<GgufSet>(&*dset) };
                if Arch::from_gguf(static_set)? != Arch::Deepseek4 {
                    return Err(LoadError::Other(
                        "--dspark needs a deepseek4 model (DeepSeek V4 Flash); this model is another architecture".into(),
                    ));
                }
                // a second view of the same mapping: the drafter copies the target's embedding and output matrices
                let target = Deepseek4::load(static_set)?;
                Some(DsparkBinding {
                    drafter: Dspark::load(static_dset, &target)?,
                    set: dset,
                })
            }
        };
        let model_id = static_set.model_id().to_string();
        let mtp_embedded = draft_head_report(static_set, None).embedded;
        Ok(Self {
            offload: None,
            guarded: None,
            model_id,
            cache: Mutex::new(PrefixCache::new(cache_bytes, cache_entries)),
            model,
            dspark,
            mtp_embedded,
            set,
        })
    }
}

impl Loaded {
    /// Puts the matrices `factory` picks on its device and registers them for this model's products.
    #[allow(unsafe_code)] // the same self-reference as `open`
    fn attach(&mut self, offload: &Offload) -> Result<(Weak<dyn MatvecOffload>, String), String> {
        // SAFETY: as in `open`: `set` is heap-allocated and owned by `self`, and the registration (which keeps the offload) is the
        // first field, so it drops before `set`. A `/metrics` scrape may hold the offload a moment longer (`offload_stats`): it
        // reads counters and the store's state only, and the offloads keep addresses of the mapping to compare, never references to read.
        let set: &'static GgufSet = unsafe { &*std::ptr::from_ref::<GgufSet>(&*self.set) };
        let (device, summary) = (offload.factory)(set)?;
        let attached = Arc::downgrade(&device);
        self.offload = Some(strata_engine::offload::register(device));
        Ok((attached, summary))
    }
}

/// The device that serves a load, its offload and the guard of its expert store.
type Serving = (
    &'static str,
    Option<Weak<dyn MatvecOffload>>,
    Option<StoreGuard>,
);

/// How often a running request asks for the card's free memory (S27-R025).
const LOOK_EVERY: std::time::Duration = std::time::Duration::from_secs(2);

fn warn_dropped(free_mib: u64) {
    tracing::warn!(target: "strata::device",
        "only {free_mib} MiB free on the card, less than device.vram_reserve_mib: the expert store is off and holds no \
         memory; the CPU computes the routed experts until there is room again");
}

/// Gives the expert store's memory back inside a request (S27-R025): that of the request's own weights, also when others were
/// loaded meanwhile. It takes none of the engine's locks, and never lets a store come back.
struct StoreWatch<'a> {
    guarded: Option<&'a (Weak<dyn MatvecOffload>, StoreGuard)>,
    looked: Option<std::time::Instant>,
    /// The MiB that were free when the card was found short, while another request keeps the store from being dropped.
    short: Option<u64>,
}

impl<'a> StoreWatch<'a> {
    fn new(weights: &'a Loaded) -> Self {
        Self {
            guarded: weights.guarded.as_ref(),
            looked: None,
            short: None,
        }
    }

    /// Before each pass of the request, when it does not use the device itself.
    fn before_pass(&mut self) {
        let Some((offload, guard)) = self.guarded else {
            return;
        };
        let Some(offload) = offload.upgrade() else {
            return;
        };
        if offload.store_state() != StoreState::On {
            self.short = None;
            return;
        }
        if self.short.is_none() && self.looked.is_none_or(|t| t.elapsed() >= LOOK_EVERY) {
            self.looked = Some(std::time::Instant::now());
            self.short = offload
                .card_free()
                .filter(|&free| guard.short(Some(free)))
                .map(|free| free >> 20);
        }
        if let Some(mib) = self.short
            && offload.drop_store()
        {
            self.short = None;
            warn_dropped(mib);
        }
    }
}

/// Runs opt-in profile maintenance when a request returns, including early returns and errors.
struct ProfileRequestEnd<'a>(&'a CpuEngine);

impl Drop for ProfileRequestEnd<'_> {
    fn drop(&mut self) {
        if let Some(offload) = self.0.attached() {
            offload.profile_tick();
        }
    }
}

/// Reference CPU engine (`qwen35moe`, `qwen4exp`, `qwen3moe` and `qwen2moe`). The tokenizer and template stay resident; the weights can be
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
    /// Longest draft verified per step; 0 turns speculation off (spec S06).
    spec_draft: usize,
    /// The DSpark drafter file (spec S25-R007); when set and `spec_draft` > 0, it is the draft source (`deepseek4` only).
    dspark: Option<std::path::PathBuf>,
    /// The MTP draft layer file (spec S06-R016); when set and `spec_draft` > 0, it is the draft source (qwen4exp only).
    mtp: Option<std::path::PathBuf>,
    /// The draft head's token subset (S16-R007's `draft_vocab.bin`): the drafter masks every logit outside it before
    /// picking. `None` allows the whole vocabulary.
    mtp_draft_vocab: Option<Vec<u32>>,
    /// The gathered subset head cached across requests (S16-R007); built on the first request that has the model.
    mtp_subset: std::sync::Mutex<Option<std::sync::Arc<MtpSubsetHead>>>,
    /// Counters of the MTP drafter in the latest request (`None` when that request had no MTP drafter).
    pub last_mtp: std::sync::Mutex<Option<MtpStats>>,
    /// Draw sampled tokens by Gumbel-max (spec S05-R010); greedy decoding ignores it.
    gumbel: bool,
    /// The adaptive MTP draft length (S06 Part B): the drafter's window follows the measured acceptance rate. Draft-only.
    spec_adaptive: bool,
    /// The upstream sampled/MTP tuning switches (S06 Part B: `--spec-min-p`, `STRATA_SPEC_MIN_TEMP`,
    /// `STRATA_SPEC_PROB_GATE`, `STRATA_SPEC_PROB_DT`). Draft-only.
    mtp_tuning: MtpTuning,
    /// How sampled drafts are accepted (spec S06-R021, config `speculation.accept`, S13-R011); `Exact` by default.
    accept: strata_engine::speculate::DraftAccept,
    /// Prompt tokens per prefill pass (spec S09-R002).
    prefill_chunk: usize,
    /// Test seam run before each prefill pass (spec S09-R004/R006); `None` in production.
    prefill_probe: Option<PrefillProbe>,
    /// The rope scaling the flags/config ask for (spec S20); resolved over the model file's keys at load.
    rope: RopeScalingArgs,
    /// The prompt-cache checkpoint schedule (spec S10-R011).
    prompt_cache: Schedule,
    /// How many snapshots the cache keeps (spec S10-R005, upstream `--prompt-cache`); 0 turns it off.
    prompt_cache_entries: usize,
    /// The cache's byte budget (spec S10-R005, `model.prompt_cache_mib`): the parked conversations' budget.
    prompt_cache_bytes: usize,
    /// Prompt tokens served from the cache by the latest request (for tests and diagnostics).
    pub last_reused: std::sync::atomic::AtomicUsize,
    /// Architecture and load time of the loaded model (S23-R017).
    load_info: Mutex<Option<LoadInfo>>,
    /// The devices that may compute the dense matrices, tried in order at every load, or why one is ruled out (S27-R009,
    /// S27-R011); empty for a plain CPU engine.
    offloads: Vec<Result<Offload, Skipped>>,
    /// `auto`: a device that cannot load is skipped, and the CPU serves when none is left. Else its error refuses the load.
    auto: bool,
    /// The devices that the latest load skipped.
    skipped: Mutex<Vec<Skipped>>,
    /// The offload of the loaded weights: the registration in [`Loaded`] is what keeps it. Changed under the `model` lock.
    attached: Mutex<Option<Weak<dyn MatvecOffload>>>,
    /// Keeps the card's reserve between requests (S27-R025): that of the device which serves; and the origin of its time.
    guard: Mutex<Option<StoreGuard>>,
    guard_clock: std::time::Instant,
}

impl CpuEngine {
    /// Reads the tokenizer and template and loads the weights.
    ///
    /// # Errors
    /// [`LoadError`].
    pub fn load(path: &Path, name: &str, context: usize) -> Result<Self, LoadError> {
        let e = Self::open_lazy(path, name, context)?;
        Engine::load(&e).map_err(|err| LoadError::Other(err.to_string()))?;
        Ok(e)
    }

    /// Reads the tokenizer and template only; the weights load on first use.
    ///
    /// # Errors
    /// [`LoadError`].
    pub fn open_lazy(path: &Path, name: &str, context: usize) -> Result<Self, LoadError> {
        let set = GgufSet::open(path)?;
        set.check_complete()?;
        Arch::from_gguf(&set)?;
        let tok = Tokenizer::from_gguf(&set)?;
        let template = ChatTemplate::from_gguf(&set)?;
        // stop tokens from the metadata and llama.cpp's text list (S02-R021); turn marker from the template (S10-R008)
        let special = SpecialTokens::from_gguf(&set, &tok)?;
        let (turn, end_of_turn) = template_turn_tokens(&tok, &template);
        for w in &special.warnings {
            tracing::warn!(target: "strata::load", "{w}");
        }
        if let Some(e) = end_of_turn.filter(|&e| !special.is_eog(e)) {
            let text = tok.decode(&[e]).unwrap_or_default();
            tracing::warn!(target: "strata::load", "the chat template ends each assistant turn with {text:?} (id {e}), which is not an end-of-generation token: generation will not stop at it");
        }
        let stop = special.eog;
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
            turn,
            kv: KvFormat::default(),
            spec_draft: 0,
            dspark: None,
            mtp: None,
            mtp_draft_vocab: None,
            mtp_subset: std::sync::Mutex::new(None),
            last_mtp: std::sync::Mutex::new(None),
            gumbel: false,
            spec_adaptive: false,
            mtp_tuning: MtpTuning::default(),
            accept: strata_engine::speculate::DraftAccept::Exact,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            prefill_probe: None,
            rope: RopeScalingArgs::default(),
            prompt_cache: Schedule::default(),
            prompt_cache_entries: DEFAULT_PROMPT_CACHE,
            prompt_cache_bytes: DEFAULT_PROMPT_CACHE_MIB << 20,
            last_reused: std::sync::atomic::AtomicUsize::new(0),
            load_info: Mutex::new(None),
            offloads: Vec::new(),
            auto: false,
            skipped: Mutex::new(Vec::new()),
            attached: Mutex::new(None),
            guard: Mutex::new(None),
            guard_clock: std::time::Instant::now(),
        })
    }

    /// The end-of-generation ids in use (spec S02-R021). A test seam, not a configuration surface.
    #[doc(hidden)]
    #[must_use]
    pub fn stop_set(&self) -> &[u32] {
        &self.stop
    }

    /// The prompt-cache turn marker in use, derived from the template (spec S10-R008). A test seam.
    #[doc(hidden)]
    #[must_use]
    pub fn turn_marker(&self) -> Option<u32> {
        self.turn
    }

    /// Serves with the dense matrices on a device (spec S27-R009); the device is opened at each load of the weights.
    #[must_use]
    pub fn with_offload(mut self, offload: Offload) -> Self {
        self.offloads = vec![Ok(offload)];
        self.auto = false;
        self
    }

    /// Serves with the first backend of `auto` that loads, tried in order at each load of the weights, else on the CPU
    /// (S27-R011).
    #[must_use]
    pub fn with_auto_offload(mut self, auto: AutoOffload) -> Self {
        self.offloads = auto.into_order();
        self.auto = true;
        self
    }

    /// The devices that the latest load skipped under `auto`, in order, with their reasons (S27-R011).
    #[must_use]
    pub fn skipped_devices(&self) -> Vec<Skipped> {
        self.skipped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Sets the KV cache precision for new sessions (default full precision; `Int8` needs a quarter of the memory).
    #[must_use]
    pub fn with_kv(mut self, kv: KvFormat) -> Self {
        self.kv = kv;
        self
    }

    /// Sets the rope scaling the flags and the config file ask for (spec S20). The model file's `rope.scaling.*`
    /// keys are the defaults; a value here overrides them, and `none` opts out. The scaling is fixed for the whole
    /// run: the engine caches keys after rotating them, so setting it is only meaningful before the first token.
    #[must_use]
    pub fn with_rope_scaling(mut self, rope: RopeScalingArgs) -> Self {
        self.rope = rope;
        self
    }

    /// Sets the prompt tokens per prefill pass (spec S09-R002); the text does not change with it. Values below 1
    /// count as 1.
    #[must_use]
    pub fn with_prefill(mut self, tokens: usize) -> Self {
        self.prefill_chunk = tokens.max(1);
        self
    }

    /// Sets the prompt-cache snapshot count, checkpoint schedule and byte budget (spec S10-R005/R011; upstream
    /// `--prompt-cache`, `--prompt-cache-every`, `--prompt-cache-root`, `--prompt-cache-tail` and the parked
    /// conversations' `--conversation-cache-mib`). `entries` 0 turns the cache off; `bytes` bounds the snapshots'
    /// memory (0 keeps none). The text never changes with any of these; only how much of a prompt has to be read
    /// again.
    #[must_use]
    pub fn with_prompt_cache(mut self, entries: usize, bytes: usize, schedule: Schedule) -> Self {
        self.prompt_cache_entries = entries;
        self.prompt_cache_bytes = bytes;
        self.prompt_cache = schedule;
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

    /// Uses the draft source `path` as the draft layer (spec S06-R016) instead of prompt lookup, for qwen4exp models;
    /// the draft length is still the one set by [`Self::with_speculation`]. The file may be a `qwen4exp-mtp` draft file
    /// or a `qwen4exp` model carrying its own `mtp.*` tensors (S17-R006). It is checked against the model when the
    /// weights load.
    ///
    /// # Errors
    /// [`LoadError`] when the file is missing, carries no draft head, or the model is not `qwen4exp`. With no
    /// `--mtp`, a qwen4exp model whose own file carries `mtp.*` is used as its own draft source automatically.
    pub fn with_mtp(mut self, path: &Path) -> Result<Self, LoadError> {
        if self.dspark.is_some() {
            return Err(LoadError::Other(
                "--mtp and --dspark are two draft sources: pick one".into(),
            ));
        }
        let main = GgufSet::open(&self.file)?;
        let arch = main.get_str("general.architecture").unwrap_or_default();
        if arch != "qwen4exp" {
            return Err(LoadError::Other(format!(
                "--mtp needs a qwen4exp model; {} is {arch:?}",
                self.file.display()
            )));
        }
        let set = GgufSet::open(path)?;
        if !draft_head_report(&set, None).embedded
            && set.get_str("general.architecture") != Some("qwen4exp-mtp")
        {
            return Err(LoadError::Other(format!(
                "{} is not a draft source (expected architecture \"qwen4exp-mtp\", or \"qwen4exp\" with mtp.* tensors)",
                path.display()
            )));
        }
        self.mtp = Some(path.to_owned());
        Ok(self)
    }

    /// Uses the DSpark drafter `path` (spec S25-R007) as the draft source for a `deepseek4` model; the draft length is the one set by
    /// [`Self::with_speculation`] (at most the drafter's block size) and the confidence cut is `--spec-min-p`. The file is bound to the
    /// model when the weights load.
    ///
    /// # Errors
    /// [`LoadError`] when the model is not `deepseek4` (`deepseek41` has no drafter), `--mtp` is also set, or the file is not a `dflash` drafter.
    pub fn with_dspark(mut self, path: &Path) -> Result<Self, LoadError> {
        let main = GgufSet::open(&self.file)?;
        let arch = main.get_str("general.architecture").unwrap_or_default();
        if arch != "deepseek4" {
            return Err(LoadError::Other(format!(
                "--dspark needs a deepseek4 model; {} is {arch:?}{}",
                self.file.display(),
                if arch == "deepseek41" {
                    " (no DSpark drafter exists for V4.1)"
                } else {
                    ""
                }
            )));
        }
        if self.mtp.is_some() {
            return Err(LoadError::Other(
                "--dspark and --mtp are two draft sources: pick one".into(),
            ));
        }
        let set = GgufSet::open(path)?;
        if set.get_str("general.architecture") != Some("dflash") {
            return Err(LoadError::Other(format!(
                "{} is not a DSpark drafter (expected architecture \"dflash\")",
                path.display()
            )));
        }
        self.dspark = Some(path.to_owned());
        Ok(self)
    }

    /// Restricts the MTP draft head to the token subset in `path` (S16-R007's `data/draft_vocab.bin`: a little-endian
    /// `i32` id list). A proposal outside the subset is impossible; the text is unchanged (the verify loop still decides
    /// every token). The file is checked against the model's vocabulary now, so a wrong file is a load error.
    ///
    /// # Errors
    /// [`LoadError`] when the file is missing or malformed, or an id is outside the model's vocabulary.
    pub fn with_mtp_draft_vocab(mut self, path: &Path) -> Result<Self, LoadError> {
        let bytes = std::fs::read(path)
            .map_err(|e| LoadError::Other(format!("{}: {e}", path.display())))?;
        let vocab = strata_tok::DraftVocab::from_bytes(&bytes)
            .map_err(|e| LoadError::Other(format!("{}: {e}", path.display())))?;
        let set = GgufSet::open(&self.file)?;
        // the bound is the model's vocabulary (the embedding rows), which a test tokenizer may under-report
        let n_vocab = match set
            .tensor_info("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
        {
            Some(v) => v as usize,
            None => Tokenizer::from_gguf(&set).map_or(0, |t| t.vocab_size()),
        };
        vocab
            .check(n_vocab)
            .map_err(|e| LoadError::Other(format!("{}: {e}", path.display())))?;
        self.mtp_draft_vocab = Some(vocab.ids().to_vec());
        Ok(self)
    }

    /// Sets the upstream sampled/MTP tuning switches (S06 Part B: `--spec-min-p` and the `STRATA_SPEC_*` variables).
    /// Draft-only: they change the window, never the emitted tokens (S06-R001).
    #[must_use]
    pub fn with_mtp_tuning(mut self, tuning: MtpTuning) -> Self {
        self.mtp_tuning = tuning;
        self
    }

    /// Lets the MTP draft window follow the measured acceptance rate instead of the fixed length (S06 Part B,
    /// `speculation.adaptive`). It changes only how many drafts are chained: the emitted tokens are plain decoding's
    /// (S06-R001).
    #[must_use]
    pub fn with_adaptive_draft(mut self, on: bool) -> Self {
        self.spec_adaptive = on;
        self
    }

    /// Draws sampled tokens by Gumbel-max instead of the Philox inverse-CDF (spec S05-R010) for every request. Greedy
    /// decoding is unchanged.
    #[must_use]
    pub fn with_gumbel(mut self, on: bool) -> Self {
        self.gumbel = on;
        self
    }

    /// Sets how sampled drafts are accepted for every request (spec S06-R021, S13-R011). `Exact` (the default) is spec
    /// S06-R002; `Prob` keeps the same output distribution but a seed no longer gives the exact-mode text.
    #[must_use]
    pub fn with_accept(mut self, accept: strata_engine::speculate::DraftAccept) -> Self {
        self.accept = accept;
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

    /// The offload of the loaded weights. Never waits for a load or a generation.
    fn attached(&self) -> Option<Arc<dyn MatvecOffload>> {
        self.attached
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()?
            .upgrade()
    }

    fn guard(&self) -> std::sync::MutexGuard<'_, Option<StoreGuard>> {
        self.guard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Puts the matrices on the first device that takes them: its name (`cpu` without one), its offload and its guard. A device
    /// asked for by its name that cannot take them fails the load: no silent serving on the CPU (S27-R009, S27-R011).
    fn attach_first(&self, loaded: &mut Loaded) -> Result<Serving, EngineError> {
        let mut skipped = Vec::new();
        let mut serving = ("cpu", None, None);
        for offload in &self.offloads {
            let why = match offload {
                Err(ruled_out) => ruled_out.clone(),
                Ok(o) => match loaded.attach(o) {
                    Ok((attached, summary)) => {
                        tracing::info!(target: "strata::device", "{summary}");
                        loaded.guarded = o.guard.clone().map(|guard| (attached.clone(), guard));
                        serving = (o.device, Some(attached), o.guard.clone());
                        break;
                    }
                    Err(e) if !self.auto => return Err(EngineError::Failed(e)),
                    Err(e) => Skipped {
                        backend: o.device,
                        reason: Refusal::Offload(e),
                    },
                },
            };
            tracing::info!(target: "strata::device", "device auto: skipped {why}");
            skipped.push(why);
        }
        if self.auto && serving.1.is_none() {
            tracing::warn!(target: "strata::device",
                "device auto: no device took the model; the CPU engine serves it until it is loaded again");
        }
        *self
            .skipped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = skipped;
        Ok(serving)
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
                tracing::info!(target: "strata::load", "before_load hook output: {}", out.trim());
            }
        }
        let _load =
            tracing::info_span!(target: "strata::load", "load", model = %self.name).entered();
        let began = std::time::Instant::now();
        let mut loaded = Loaded::open(
            &self.file,
            self.mtp.as_deref(),
            self.dspark.as_deref(),
            &self.rope,
            self.prompt_cache_entries,
            self.prompt_cache_bytes,
        )
        .map_err(|e| EngineError::Failed(e.to_string()))?;
        let (device, attached, guard) = self.attach_first(&mut loaded)?;
        *self.guard() = guard;
        let m = Arc::new(loaded);
        let arch = Arch::from_gguf(&m.set).ok();
        let threads = strata_engine::threads::workers();
        // the only model with a side pool (S27-R024)
        let side_threads =
            (arch == Some(Arch::Nemochonk)).then(|| strata_engine::threads::side_threads(threads));
        tracing::info!(target: "strata::load", model = %self.name, device,
            arch = arch.map_or("unknown", Arch::name), threads, side_threads,
            file_bytes = std::fs::metadata(&self.file).map_or(0, |md| md.len()),
            seconds = (began.elapsed().as_secs_f64() * 1e3).round() / 1e3, "model loaded");
        *self
            .attached
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = attached;
        *self
            .load_info
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(LoadInfo {
            arch: arch.map_or("unknown", Arch::name).to_owned(),
            device,
            seconds: began.elapsed().as_secs_f64(),
            quant: crate::engine::dominant_quant(&m.set),
            oom_retries: None,
        });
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
    fn load_info(&self) -> Option<LoadInfo> {
        self.load_info
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
    fn offload_stats(&self) -> Option<OffloadStats> {
        Some(self.attached()?.stats())
    }
    fn store_state(&self) -> Option<StoreState> {
        Some(self.attached()?.store_state())
    }
    fn store_memory(&self) -> Option<StoreMemory> {
        self.attached()?.store_memory()
    }
    /// Asked once, when the server starts: a later load may bring the guard (S27-R011).
    fn governs_vram(&self) -> bool {
        self.offloads.iter().flatten().any(|o| o.guard.is_some())
    }
    /// S27-R025: gives the expert store's memory back when the card is short of its reserve, or lets the store take memory
    /// again.
    fn governor_tick(&self) {
        let mut guard = self.guard();
        let Some(guard) = guard.as_mut() else {
            return;
        };
        // held to the end, so that no request starts meanwhile
        let slot = match self.model.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::Poisoned(slot)) => slot.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        // a request holds its own `Arc` of the weights
        if slot.as_ref().is_none_or(|w| Arc::strong_count(w) > 1) {
            return;
        }
        let Some(offload) = self.attached() else {
            return;
        };
        let free = offload.card_free();
        let now = self.guard_clock.elapsed().as_secs_f64();
        let mib = free.unwrap_or_default() >> 20;
        guard.retries(offload.store_failures());
        match guard.observe(now, free, offload.store_state()) {
            StoreAction::Drop if offload.drop_store() => warn_dropped(mib),
            StoreAction::Rebuild if offload.rebuild_store() => {
                tracing::info!(target: "strata::device",
                    "{mib} MiB free on the card: the next request may allocate the expert store again");
            }
            _ => {}
        }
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
        let bytes = match (&w.model, &state) {
            (AnyModel::Seq(m), AnyState::Seq(s)) => m.slot_encode(&w.model_id, &ids, s, &logits),
            (AnyModel::Qwen4(_), AnyState::Qwen4(s)) => {
                Slot::encode_qwen4(&w.model_id, &ids, s, &logits)
            }
            _ => {
                return Err(SlotFail::Failed(
                    "the cached session does not belong to this model".into(),
                ));
            }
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
        // a session file with a short logits row would be parked as a full prompt-end snapshot: a later hit would
        // sample from a truncated distribution (or fail with EmptyVocab) instead of restoring
        // the model's vocabulary is the embedding's row count (a test tokenizer may report a smaller one)
        let vocab = w
            .set
            .tensor_info("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or_else(|| self.tok.vocab_size());
        if slot.logits.len() != vocab {
            return Err(SlotFail::Refused(format!(
                "the saved session has {} logits, the model has {vocab}",
                slot.logits.len()
            )));
        }
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let state = match &w.model {
            AnyModel::Seq(m) => m.slot_decode(slot).map(AnyState::Seq),
            AnyModel::Qwen4(m) => slot.into_qwen4(m).map(AnyState::Qwen4),
        }
        .map_err(|e| SlotFail::Refused(e.to_string()))?;
        let size = state
            .bytes()
            .saturating_add(ids.len().saturating_mul(4))
            .saturating_add(logits.len().saturating_mul(4));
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
        // held to the end: a load beside this one must not lose its `attached`
        let mut slot = self.slot();
        let freed = slot.take().is_some();
        *self
            .load_info
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        freed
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
        // requests one after the other leave the sampler no gap (S27-R025)
        self.governor_tick();
        let weights = self.weights()?;
        // Periodic profile writes happen only at this boundary, never beside a token or device call.
        let _profile_end = ProfileRequestEnd(self);
        if let Some(offload) = self.attached() {
            offload.profile_tick();
        }
        let model = &weights.model;
        let cancelled = || GenStats {
            completion_tokens: 0,
            cached_tokens: 0,
            draft_proposed: 0,
            draft_accepted: 0,
            steps: StepStats::default(),
            finish: Finish::Cancelled,
        };
        let cache = &weights.cache;
        // the MTP drafter needs the residual rows of every prompt position (S06-R015/R017), which the prefix snapshots
        // do not keep: with MTP on, the prompt is always read from the start (no prefix reuse for that request). The
        // drafter is told the prompt tokens up front, so each prefill chunk's rows go into its cache as they arrive
        // (S06-R017, memory) instead of being held until decoding starts.
        let mtp_set = match (&self.mtp, self.spec_draft) {
            (Some(path), n) if n > 0 => {
                let set = GgufSet::open(path).map_err(|e| EngineError::Failed(e.to_string()))?;
                set.check_complete()
                    .map_err(|e| EngineError::Failed(e.to_string()))?;
                Some(set)
            }
            // S17-R006: no `--mtp`, but the model file carries the head: it is its own draft source
            (None, n) if n > 0 && weights.mtp_embedded => {
                let set =
                    GgufSet::open(&self.file).map_err(|e| EngineError::Failed(e.to_string()))?;
                set.check_complete()
                    .map_err(|e| EngineError::Failed(e.to_string()))?;
                Some(set)
            }
            _ => None,
        };
        let mut mtp = match (&mtp_set, model) {
            (Some(set), AnyModel::Qwen4(m)) => {
                let mut d = MtpDrafter::load(set, m)
                    .map_err(|e| EngineError::Failed(e.to_string()))?
                    .with_options(MtpOptions {
                        adaptive: self.spec_adaptive,
                        tuning: self.mtp_tuning,
                        ..MtpOptions::default()
                    });
                if let Some(ids) = &self.mtp_draft_vocab {
                    // the gathered rows are cached on the engine, so a request does not copy them again
                    let head = {
                        let mut g = self
                            .mtp_subset
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if g.is_none() {
                            *g = MtpSubsetHead::from_model(m, ids).map(std::sync::Arc::new);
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
            (Some(_), AnyModel::Seq(_)) => {
                return Err(EngineError::Failed("--mtp needs a qwen4exp model".into()));
            }
            (None, _) => None,
        };
        // The DSpark drafter reads the target's taps of every position, which the prefix snapshots do not keep: as with MTP, the prompt is
        // read from the start for that request (S25-R007). Its prompt rows go to the drafter as each prefill chunk arrives.
        let tap_layers: Option<Vec<usize>> = weights
            .dspark
            .as_ref()
            .filter(|_| self.spec_draft > 0)
            .map(|b| b.drafter.target_layers().to_vec());
        let mut dspark = weights
            .dspark
            .as_ref()
            .filter(|_| self.spec_draft > 0)
            .map(|b| DsparkDrafter::new(&b.drafter, self.mtp_tuning.min_p));
        // child spans of the request span entered by the caller on this worker thread (S23-R008)
        let prefill_span = tracing::debug_span!(target: "strata::engine", "prefill",
            prompt_tokens = req.ids.len())
        .entered();
        let hit = if mtp.is_some() || dspark.is_some() {
            None
        } else {
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .lookup(&req.ids)
        };
        let from_checkpoint = hit.as_ref().is_some_and(|h| h.checkpoint);
        let (mut st, start, mut logits) = match hit {
            Some(h) => (h.state, h.len, h.logits.unwrap_or_default()),
            None => (model.new_state(self.kv), 0, Vec::new()),
        };
        self.last_reused.store(start, Ordering::Relaxed);
        tracing::debug!(target: "strata::cache", reused_tokens = start, prompt_tokens = req.ids.len(),
            mtp = mtp.is_some(), "prefix lookup");
        req.prefill.start(req.ids.len(), start);
        let snapshot =
            |st: &AnyState, upto: usize, logits: Option<&[f32]>, role: Role, checkpoint: bool| {
                if !req.checkpoint {
                    return; // `strata_checkpoint: false`: this request leaves no checkpoint behind (spec S10-R011)
                }
                let mut c = cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // the budget must include what the entry retains besides the state: the ids and the prompt-end logits
                let retained = st
                    .bytes()
                    .saturating_add(upto.saturating_mul(4))
                    .saturating_add(logits.map_or(0, |l| l.len() * 4));
                if checkpoint {
                    c.insert_checkpoint(&req.ids[..upto], st, logits, retained, role);
                } else {
                    c.insert_with(&req.ids[..upto], st, logits, retained, role);
                }
            };
        // The checkpoint schedule (spec S10-R011): the root before the system prompt ends, the periodic points, the
        // opt-in message boundary and tail, and the last turn boundary - a snapshot before that one survives the next
        // request re-rendering the reply; the prompt's own end serves an identical or extended prompt.
        let turn_at = self
            .turn
            .and_then(|t| req.ids.iter().rposition(|&i| i == t))
            .filter(|&b| b > start);
        // The request's pin (`strata_prefix`, upstream `pin=N`): a prefix shorter than the prompt, and only when the
        // cache can hold the root, the pin and a rotating checkpoint (upstream: `--prompt-cache 3` or more) and this
        // request may checkpoint at all. A pin inside the reused prefix pins the checkpoint already there.
        let pin = req
            .pin
            .filter(|&p| p + 1 < req.ids.len())
            .filter(|_| req.checkpoint)
            .filter(|_| self.prompt_cache_entries >= 3);
        if let Some(p) = req.pin
            && pin.is_none()
        {
            tracing::info!(target: "strata::request", pin = p,
                "strata_prefix pin ignored: it needs prompt-cache checkpoints and 3 or more snapshots");
        }
        if let Some(p) = pin.filter(|&p| p <= start) {
            let found = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .set_pin(Some(p));
            if !found {
                tracing::info!(target: "strata::request", pin = p,
                    "strata_prefix pin: the cache holds no checkpoint at that length");
            }
        }
        let mut store = StoreWatch::new(&weights);
        // a longer pass would keep the card's memory from another program for longer than the watch looks at it (S27-R025)
        let chunk = match weights.guarded {
            Some(_) => self.prefill_chunk.min(DEFAULT_PREFILL_CHUNK),
            None => self.prefill_chunk,
        };
        let cuts = self.prompt_cache.cuts(
            &req.ids,
            start,
            self.turn,
            turn_at,
            chunk,
            pin.filter(|&p| p > start),
        );
        let mut steps = StepStats {
            reused_checkpoint: Some(if from_checkpoint { start as u64 } else { 0 }),
            ..StepStats::default()
        };
        let mut at = start;
        // the chunk size in effect; a pass that runs out of memory halves it for the rest of the prompt (S09-R006)
        let mut size = chunk;
        let pieces = cuts
            .into_iter()
            .map(|(end, role)| (end, Some(role)))
            .chain([(req.ids.len(), None)]);
        for (end, role) in pieces.filter(|&(e, _)| e > start) {
            while at < end {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(cancelled());
                }
                let to = (at + size).min(end);
                if self.probe_pass(at, &req.ids[at..to]).is_err() {
                    if to - at > 1 {
                        // the failed pass ran nothing: the state is as before it, so retry the same tokens smaller
                        size = ((to - at) / 2).max(1);
                        tracing::debug!(target: "strata::engine", chunk_tokens = size,
                            "prefill pass out of memory: retrying with a smaller chunk");
                        continue;
                    }
                    return Err(EngineError::Failed(
                        "out of memory while reading the prompt, even one token per pass".into(),
                    ));
                }
                store.before_pass();
                let chunk_start = std::time::Instant::now();
                logits = match (mtp.as_mut(), dspark.as_mut(), tap_layers.as_deref()) {
                    (Some(d), _, _) => {
                        let (l, res) = model
                            .feed_traced(&mut st, &req.ids[at..to], false)
                            .map_err(fail)?;
                        if let Some(res) = res {
                            d.observe_residuals(&res);
                        }
                        l
                    }
                    (None, Some(d), Some(layers)) => {
                        let (l, taps) = model
                            .feed_taps(&mut st, &req.ids[at..to], layers, false)
                            .map_err(fail)?;
                        if let Some(taps) = taps {
                            d.observe_residuals(&taps);
                        }
                        l
                    }
                    _ => model.feed(&mut st, &req.ids[at..to]).map_err(fail)?,
                };
                steps.add_phase(Phase::Forward, chunk_start.elapsed().as_secs_f64());
                tracing::debug!(target: "strata::engine", tokens = to - at, at,
                    ms = (chunk_start.elapsed().as_secs_f64() * 1e4).round() / 10.0, "prefill chunk");
                req.progress.fetch_add(1, Ordering::Relaxed);
                req.prefill.advance(to);
                at = to;
            }
            match role {
                Some(role) => snapshot(&st, end, None, role, true),
                None => snapshot(&st, end, Some(&logits), Role::PLAIN, false),
            }
        }
        drop(prefill_span);
        let _decode_span =
            tracing::debug_span!(target: "strata::engine", "decode", max_new = req.max_new)
                .entered();
        struct Run<'a> {
            model: &'a AnyModel,
            st: &'a mut AnyState,
            /// The target layers whose taps the DSpark drafter reads, when it is the draft source.
            taps: Option<&'a [usize]>,
            store: &'a mut StoreWatch<'a>,
            /// What the last pass, a window of drafts, left for a rewind.
            window: Option<strata_engine::nemochonk::Window>,
        }
        impl Decoder for Run<'_> {
            type Checkpoint = AnyCheckpoint;
            fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
                self.store.before_pass();
                self.window = None;
                self.model.feed(self.st, t)
            }
            fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
                self.store.before_pass();
                self.window = None;
                match (self.model, &mut *self.st) {
                    (AnyModel::Seq(m), AnyState::Seq(st)) => {
                        let (rows, window) = m.forward_window(st, t)?;
                        self.window = window;
                        Ok(rows)
                    }
                    (_, st) => self.model.feed_all(st, t),
                }
            }
            fn rewind_window(&mut self, ck: &AnyCheckpoint, kept: usize, _row: &[f32]) -> bool {
                match (self.model, &mut *self.st, ck, self.window.take()) {
                    (AnyModel::Seq(m), AnyState::Seq(st), AnyCheckpoint::Seq(ck), Some(w)) => {
                        m.rewind(st, ck, &w, kept)
                    }
                    _ => false,
                }
            }
            fn feed_traced(
                &mut self,
                t: &[u32],
                all_rows: bool,
            ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
                if all_rows && self.taps.is_none() && matches!(self.model, AnyModel::Seq(_)) {
                    return Ok((self.feed_all(t)?, None));
                }
                self.store.before_pass();
                self.window = None;
                match self.taps {
                    Some(layers) => self.model.feed_taps(self.st, t, layers, all_rows),
                    None => self.model.feed_traced(self.st, t, all_rows),
                }
            }
            fn checkpoint(&self) -> AnyCheckpoint {
                self.st.checkpoint()
            }
            fn restore(&mut self, ck: &AnyCheckpoint) {
                self.st.restore(ck);
            }
            // the engine notes embed/layers/head per pass for the architectures that do (qwen3moe so far); the
            // others leave zeros and `Timed` books the whole call as `forward`
            fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
                let [embed, layers, head] = strata_engine::phases::take();
                (embed + layers + head > 0.0).then_some([embed, 0.0, layers, head])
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
            accept: self.accept,
        };
        // MTP when configured (S06-R016), else prompt lookup, the default drafter (S06-R030); `spec_draft` 0 means
        // plain decoding
        let mut lookup = LookupDrafter::new(self.spec_draft);
        let drafter: &mut dyn Drafter = match (dspark.as_mut(), mtp.as_mut()) {
            (Some(d), _) => d,
            (None, Some(d)) => d,
            (None, None) => &mut lookup,
        };
        let mut run = Run {
            model,
            st: &mut st,
            taps: tap_layers.as_deref(),
            store: &mut store,
            window: None,
        };
        let (produced, ending) = decode(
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
        )
        .map_err(|e| match e {
            DecodeError::Model(m) => fail(m),
            DecodeError::Sampler(s) => EngineError::Failed(s.to_string()),
        })?;
        *self
            .last_mtp
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            mtp.as_ref().map(MtpDrafter::stats);
        let mut drafts = mtp.as_ref().map(MtpDrafter::stats).unwrap_or_default();
        if let Some(d) = &dspark {
            if d.failures() > 0 {
                tracing::warn!(target: "strata::request", failures = d.failures(),
                    "dspark: injecting the target's taps failed; the drafter stopped proposing");
            }
            (drafts.proposed, drafts.accepted) = d.stats();
            tracing::info!(target: "strata::request", draft_proposed = drafts.proposed,
                draft_accepted = drafts.accepted, "dspark drafts");
        }
        steps.drafter = (self.spec_draft > 0).then_some(if dspark.is_some() {
            "dspark"
        } else if mtp.is_some() {
            "mtp"
        } else {
            "lookup"
        });
        if mtp.is_some() {
            tracing::info!(target: "strata::request", draft_proposed = drafts.proposed,
                draft_accepted = drafts.accepted, draft_rounds = drafts.rounds,
                draft_ms = (drafts.draft_ns as f64 / 1e6 * 10.0).round() / 10.0, "mtp draft time");
        }
        steps.kv_host_bytes = st.kv_bytes().map(|b| b as u64);
        Ok(GenStats {
            completion_tokens: produced,
            cached_tokens: start,
            draft_proposed: drafts.proposed,
            draft_accepted: drafts.accepted,
            steps,
            finish: match ending {
                Ending::Length => Finish::Length,
                Ending::Stop => Finish::Stop,
                Ending::Cancelled => Finish::Cancelled,
            },
        })
    }
}
