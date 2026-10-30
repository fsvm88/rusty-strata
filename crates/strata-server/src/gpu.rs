//! The device engine as a server engine (spec S19-R072): a `HybridEngine` of strata-gpu, built only with the `gpu`
//! feature. Plain generation only; what it refuses is in S19-R073. The policy that chooses it is `device.rs`.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use strata_engine::model::ModelError;
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{
    DecodeError, DecodeParams, Decoder, DraftAccept, Ending, LookupDrafter, decode,
};
use strata_gguf::GgufSet;
use strata_gpu::{
    DevicePlacement, EngineError as DeviceError, EngineOptions, Gpu, HybridEngine, LoadError, Split,
};
use strata_template::ChatTemplate;
use strata_tok::{SpecialTokens, Tokenizer};

use crate::device::Refusal;
use crate::engine::{Engine, EngineError, Finish, GenRequest, GenStats, SlotFail, SlotInfo};

/// Slot files are not on the device (S19-R073).
const NO_SLOTS: &str = "slot files are not implemented for the device engine (S19-R073); run with --device cpu to save sessions";

/// How the device engine is built (S19-R071).
#[derive(Debug, Clone, Copy)]
pub struct GpuOptions {
    /// `Refuse` for `gpu` (the whole model on the device), `Auto` for `auto` (the largest leading prefix that fits).
    pub split: Split,
    /// Free device memory kept free, in bytes (`device.vram_reserve_mib`).
    pub reserve_bytes: u64,
    /// Hard cap on the device bytes (`device.vram_budget_mib`), `None` for no cap.
    pub cap_bytes: Option<u64>,
    /// Sampled tokens by Gumbel-max, as the CPU engine's `gumbel`.
    pub gumbel: bool,
}

/// A model on the device behind the server's `Engine` trait (S19-R072).
pub struct GpuBackedEngine {
    gpu: Gpu,
    /// The mapped file. Leaked once per engine: `HybridEngine` borrows it for `'static`, and the server keeps one engine.
    set: &'static GgufSet,
    name: String,
    path: String,
    context: usize,
    options: GpuOptions,
    tok: Tokenizer,
    template: ChatTemplate,
    stop: Vec<u32>,
    /// The device engine while loaded; `None` after `unload` (and `load` builds it again).
    live: Mutex<Option<HybridEngine<'static>>>,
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
        if !before_load.is_empty() {
            let out =
                crate::hook::run(before_load, Duration::from_secs(120)).map_err(Refusal::Failed)?;
            if !out.trim().is_empty() {
                eprintln!("before_load: {}", out.trim());
            }
        }
        let gpu = Gpu::new(false)
            .map_err(|e| Refusal::Failed(e.to_string()))?
            .ok_or(Refusal::NoAdapter)?;
        let file_err =
            |e: &dyn std::fmt::Display| Refusal::Failed(format!("{}: {e}", path.display()));
        let set = GgufSet::open(path).map_err(|e| file_err(&e))?;
        set.check_complete().map_err(|e| file_err(&e))?;
        let set: &'static GgufSet = Box::leak(Box::new(set));
        let tok = Tokenizer::from_gguf(set).map_err(|e| Refusal::Failed(e.to_string()))?;
        let template = ChatTemplate::from_gguf(set).map_err(|e| Refusal::Failed(e.to_string()))?;
        let special =
            SpecialTokens::from_gguf(set, &tok).map_err(|e| Refusal::Failed(e.to_string()))?;
        for w in &special.warnings {
            tracing::warn!(target: "strata::load", "{w}");
        }
        let engine = Self {
            gpu,
            set,
            name: name.to_owned(),
            path: path.display().to_string(),
            context,
            options,
            tok,
            template,
            stop: special.eog,
            live: Mutex::new(None),
        };
        let live = engine.build()?;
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

    fn slot(&self) -> MutexGuard<'_, Option<HybridEngine<'static>>> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Builds the device stack. `Auto` takes the largest prefix that fits the free memory minus the reserve, and a
    /// prefix of 0 layers is a refusal (the CPU engine runs instead); `Refuse` needs the whole model to fit (S19-R071).
    fn build(&self) -> Result<HybridEngine<'static>, Refusal> {
        let reserve = self.options.reserve_bytes;
        let free = self.gpu.free_bytes().ok_or(Refusal::VramUnknown)?;
        let cap = self.options.cap_bytes.unwrap_or(u64::MAX);
        let budget = match self.options.split {
            Split::Auto => cap,
            _ => free.saturating_sub(reserve).min(cap),
        };
        let opts = EngineOptions {
            budget,
            kv_capacity: self.context,
        };
        let live = HybridEngine::load_with(
            &self.gpu,
            self.set,
            opts,
            self.options.split,
            &self.gpu,
            reserve,
        )
        .map_err(refusal)?;
        if self.options.split == Split::Auto && live.split_k() == 0 {
            return Err(Refusal::NoLayerFits { free, reserve });
        }
        Ok(live)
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
    fn load(&self) -> Result<(), EngineError> {
        let mut g = self.slot();
        if g.is_none() {
            *g = Some(
                self.build()
                    .map_err(|r| EngineError::Failed(r.to_string()))?,
            );
        }
        Ok(())
    }
    fn unload(&self) -> bool {
        // the device stack is dropped; a generation in progress holds the lock, so `unload` waits for it
        self.slot().take().is_some()
    }
    fn slot_save(&self, _path: &Path) -> Result<SlotInfo, SlotFail> {
        Err(SlotFail::Unsupported(NO_SLOTS.into()))
    }
    fn slot_restore(&self, _path: &Path) -> Result<SlotInfo, SlotFail> {
        Err(SlotFail::Unsupported(NO_SLOTS.into()))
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
        let mut guard = self.slot();
        let h = guard
            .as_mut()
            .ok_or_else(|| EngineError::Failed("the device engine is not loaded".into()))?;
        // no prefix reuse: every request starts at position 0 (cached_tokens is 0, S19-R072)
        h.reset();
        req.prefill.start(req.ids.len(), 0);
        let mut logits = Vec::new();
        for (i, &t) in req.ids.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(GenStats {
                    completion_tokens: 0,
                    cached_tokens: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    finish: Finish::Cancelled,
                });
            }
            let (_, l) = h.step_logits(&self.gpu, t).map_err(engine_error)?;
            logits = l;
            req.progress.fetch_add(1, Ordering::Relaxed);
            req.prefill.advance(i + 1);
        }
        // the server's own decode loop with no drafts: one token per step, the engine sampler on the host logits
        let sampling = SamplerParams {
            gumbel: self.options.gumbel,
            ..req.sampling
        };
        let params = DecodeParams {
            sampling: &sampling,
            stop: &self.stop,
            max_new: req.max_new,
            max_draft: 0,
            accept: DraftAccept::Exact,
        };
        let mut lookup = LookupDrafter::new(0);
        let mut run = Run {
            gpu: &self.gpu,
            h,
            err: None,
        };
        let res = decode(
            &mut run,
            &mut lookup,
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
                return Err(run
                    .err
                    .map_or_else(|| EngineError::Failed(m.to_string()), engine_error));
            }
            Err(DecodeError::Sampler(s)) => return Err(EngineError::Failed(s.to_string())),
        };
        Ok(GenStats {
            completion_tokens: produced,
            cached_tokens: 0,
            draft_proposed: 0,
            draft_accepted: 0,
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
    h: &'a mut HybridEngine<'static>,
    err: Option<DeviceError>,
}

impl Decoder for Run<'_> {
    type Checkpoint = ();
    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        let mut last = None;
        for &t in tokens {
            match self.h.step_logits(self.gpu, t) {
                Ok((_, logits)) => last = Some(logits),
                Err(e) => {
                    self.err = Some(e);
                    return Err(ModelError::Unsupported("the device step failed".into()));
                }
            }
        }
        last.ok_or_else(|| ModelError::Unsupported("no token to feed".into()))
    }
    fn feed_all(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        // only a verify window (for a draft) calls this, and the device engine proposes no drafts (S19-R073)
        Err(ModelError::Unsupported(
            "the device engine feeds no verify windows".into(),
        ))
    }
    fn checkpoint(&self) {}
    fn restore(&mut self, _ck: &()) {
        unreachable!("no checkpoint is taken without drafts")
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
