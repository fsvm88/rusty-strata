//! The HIP (ROCm) engine: a whole `qwen3moe` model on the AMD device behind the `hip` feature (spec S11-R013, ADR 0009).
//!
//! Scope of the first slice: one `qwen3moe` file whose tensor kinds the HIP kernels cover (F32/F16/BF16/Q8_0 exactly,
//! the vendored native quantised matvecs for Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/Q2_0), a f32 KV cache, greedy or sampled
//! decoding, and no speculation, prefix cache, slot files, KV window or expert cache. Requests are serialized by a
//! mutex (one sequence state).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use strata_engine::arch::Arch;
use strata_engine::sampler::sample_token;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::qwen3moe::HipQwen3Moe;
use strata_template::ChatTemplate;
use strata_tok::{SpecialTokens, Tokenizer};

use crate::engine::{Engine, EngineError, Finish, GenRequest, GenStats};

/// Errors opening the HIP engine.
#[derive(Debug, thiserror::Error)]
pub enum HipLoadError {
    /// This build has no HIP backend.
    #[error("this build has no HIP support (rebuild strata-cli with --features hip)")]
    NotBuilt,
    /// No AMD GPU is visible to the ROCm runtime.
    #[error("no AMD GPU visible to the ROCm runtime")]
    NoDevice,
    /// The file is not a `qwen3moe` model.
    #[error("{0}")]
    Architecture(String),
    /// A tensor kind or feature the HIP slice does not run.
    #[error("{0}")]
    Unsupported(String),
    /// GGUF, tokenizer, template or device failure.
    #[error("{0}")]
    Failed(String),
}

/// A loaded model: the HIP sequence state and the mapping it borrows.
struct Loaded {
    model: Mutex<HipQwen3Moe<'static>>,
    #[allow(dead_code)] // owned only to keep the mapping alive; drops after `model`
    set: Box<GgufSet>,
}

impl Loaded {
    #[allow(unsafe_code)] // the self-referential mapping; see the SAFETY comment inside
    fn open(
        path: &Path,
        context: usize,
        reserve_bytes: u64,
        cap_bytes: Option<u64>,
    ) -> Result<Self, HipLoadError> {
        let set = Box::new(
            GgufSet::open(path)
                .map_err(|e| HipLoadError::Failed(format!("{}: {e}", path.display())))?,
        );
        set.check_complete()
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let arch = Arch::from_gguf(&set).map_err(|e| HipLoadError::Architecture(e.to_string()))?;
        if arch != Arch::Qwen3Moe {
            return Err(HipLoadError::Architecture(format!(
                "the HIP engine runs qwen3moe only, not {}",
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
        let split =
            strata_hip::qwen3moe::plan_split(&set, context, budget).map_err(|e| match e {
                strata_hip::HipError::Unsupported(what) => HipLoadError::Unsupported(what),
                other => HipLoadError::Failed(other.to_string()),
            })?;
        // SAFETY: `set` is heap-allocated and owned by the returned `Loaded`, which drops `model` (the only borrower)
        // before `set`; the 'static lifetime never escapes this struct's methods.
        let static_set: &'static GgufSet = unsafe { &*std::ptr::from_ref::<GgufSet>(&*set) };
        let model =
            HipQwen3Moe::load_split(hip, static_set, context, split).map_err(|e| match e {
                strata_hip::HipError::Unsupported(what) => HipLoadError::Unsupported(what),
                other => HipLoadError::Failed(other.to_string()),
            })?;
        Ok(Self {
            model: Mutex::new(model),
            set,
        })
    }
}

/// A `qwen3moe` model served by the HIP backend.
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
    stop: Vec<u32>,
}

impl HipEngine {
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
        let set = GgufSet::open(path)
            .map_err(|e| HipLoadError::Failed(format!("{}: {e}", path.display())))?;
        set.check_complete()
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let tok = Tokenizer::from_gguf(&set).map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let template =
            ChatTemplate::from_gguf(&set).map_err(|e| HipLoadError::Failed(e.to_string()))?;
        let special = SpecialTokens::from_gguf(&set, &tok)
            .map_err(|e| HipLoadError::Failed(e.to_string()))?;
        drop(set);
        let loaded = Arc::new(Loaded::open(path, context, reserve_bytes, cap_bytes)?);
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
            stop: special.eog,
        })
    }

    /// A one-line report for `strata serve`.
    #[must_use]
    pub fn describe(&self) -> String {
        match self.model.lock().expect("model mutex").as_ref() {
            Some(l) => {
                let m = l.model.lock().expect("model mutex");
                let info = m.hip().info();
                format!(
                    "HIP {} ({} MiB free): {} of {} layers on the device, context {}",
                    info.name,
                    info.free_bytes >> 20,
                    m.device_layers(),
                    m.total_layers(),
                    self.context
                )
            }
            None => "HIP (unloaded)".to_owned(),
        }
    }

    fn loaded(&self) -> Result<Arc<Loaded>, EngineError> {
        self.model
            .lock()
            .expect("model mutex")
            .clone()
            .ok_or_else(|| EngineError::Failed("the HIP engine is not loaded".into()))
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

    fn load(&self) -> Result<(), EngineError> {
        if self.is_loaded() {
            return Ok(());
        }
        let loaded = Loaded::open(&self.file, self.context, self.reserve_bytes, self.cap_bytes)
            .map_err(|e| EngineError::Failed(e.to_string()))?;
        *self.model.lock().expect("model mutex") = Some(Arc::new(loaded));
        Ok(())
    }

    fn unload(&self) -> bool {
        self.model.lock().expect("model mutex").take().is_some()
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
        if req.ids.is_empty() {
            return Err(EngineError::Failed("the prompt has no tokens".into()));
        }
        if req.ids.len() >= self.context {
            return Err(EngineError::ContextFull {
                pos: req.ids.len(),
                max: self.context,
            });
        }
        let loaded = self.loaded()?;
        let mut model = loaded.model.lock().expect("model mutex");
        model.reset();
        req.prefill.start(req.ids.len(), 0);
        req.prefill.total.store(req.ids.len(), Ordering::Relaxed);
        let mut history: Vec<i32> = req.ids.iter().map(|&i| i as i32).collect();
        let mut logits = Vec::new();
        for (i, &token) in req.ids.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                req.prefill.finished.store(true, Ordering::Relaxed);
                return Ok(GenStats {
                    completion_tokens: 0,
                    finish: Finish::Cancelled,
                    cached_tokens: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                });
            }
            logits = model.forward(token).map_err(map_step)?;
            req.prefill.processed.store(i + 1, Ordering::Relaxed);
            req.progress.fetch_add(1, Ordering::Relaxed);
        }
        let mut produced = 0usize;
        let mut finish = Finish::Length;
        while produced < req.max_new {
            if cancel.load(Ordering::Relaxed) {
                finish = Finish::Cancelled;
                break;
            }
            let next = sample_token(&logits, &history, &req.sampling, produced as u64)
                .map_err(|e| EngineError::Failed(e.to_string()))?;
            if self.stop.contains(&next) {
                finish = Finish::Stop;
                break;
            }
            on_token(next);
            produced += 1;
            history.push(next as i32);
            req.progress.fetch_add(1, Ordering::Relaxed);
            if produced >= req.max_new {
                break;
            }
            match model.forward(next) {
                Ok(l) => logits = l,
                Err(strata_hip::HipError::Invalid(msg)) if msg.contains("context") => {
                    return Err(EngineError::ContextFull {
                        pos: model.position(),
                        max: self.context,
                    });
                }
                Err(e) => return Err(map_step(e)),
            }
        }
        req.prefill.finished.store(true, Ordering::Relaxed);
        Ok(GenStats {
            completion_tokens: produced,
            finish,
            cached_tokens: 0,
            draft_proposed: 0,
            draft_accepted: 0,
        })
    }
}

fn map_step(e: strata_hip::HipError) -> EngineError {
    EngineError::Failed(e.to_string())
}
