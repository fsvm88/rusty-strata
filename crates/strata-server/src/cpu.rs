//! The real engine: GGUF model on the reference CPU backend.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use strata_engine::model::{ModelError, Qwen35Moe, SeqState};
use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_engine::sampler::sample_token;
use strata_gguf::{GgufError, GgufSet};
use strata_template::{ChatTemplate, TemplateError};
use strata_tok::{TokError, Tokenizer};

use crate::engine::{Engine, EngineError, Finish, GenRequest, GenStats};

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
}

/// Prompt tokens processed per pass (spec S09: chunked prefill, bit-identical to token-by-token).
const PREFILL_CHUNK: usize = 64;

/// The architectures the reference engine runs.
enum AnyModel {
    Qwen35(Box<Qwen35Moe<'static>>),
    Qwen4(Box<Qwen4Exp<'static>>),
}

enum AnyState {
    Qwen35(SeqState),
    Qwen4(SeqState4),
}

impl AnyModel {
    fn new_state(&self) -> AnyState {
        match self {
            Self::Qwen35(m) => AnyState::Qwen35(m.new_state()),
            Self::Qwen4(m) => AnyState::Qwen4(m.new_state()),
        }
    }

    /// Feeds `tokens` (a chunk) and returns the logits after the last one.
    fn feed(&self, st: &mut AnyState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        match (self, st) {
            (Self::Qwen35(m), AnyState::Qwen35(s)) => m.forward_batch(s, tokens),
            (Self::Qwen4(m), AnyState::Qwen4(s)) => {
                let mut last = Vec::new();
                for &t in tokens {
                    last = m.forward(s, t, None)?;
                }
                Ok(last)
            }
            _ => unreachable!("state kind matches the model kind"),
        }
    }
}

/// Reference CPU engine (`qwen35moe` and `qwen4exp`).
pub struct CpuEngine {
    tok: Tokenizer,
    template: ChatTemplate,
    model: AnyModel,
    name: String,
    path: String,
    context: usize,
    stop: Vec<u32>,
}

impl CpuEngine {
    /// Loads the model at `path`. The mapping is intentionally leaked: the model borrows it for the process lifetime
    /// (unloading is a lifecycle feature, S13, which needs an owning model type).
    ///
    /// # Errors
    /// [`LoadError`].
    pub fn load(path: &Path, name: &str, context: usize) -> Result<Self, LoadError> {
        let set: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path)?));
        let tok = Tokenizer::from_gguf(set)?;
        let template = ChatTemplate::from_gguf(set)?;
        let model = match set.get_str("general.architecture").unwrap_or_default() {
            "qwen4exp" => AnyModel::Qwen4(Box::new(Qwen4Exp::load(set)?)),
            _ => AnyModel::Qwen35(Box::new(Qwen35Moe::load(set)?)),
        };
        let stop = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| tok.token_id(s))
            .collect();
        Ok(Self {
            tok,
            template,
            model,
            name: name.to_owned(),
            path: path.display().to_string(),
            context,
            stop,
        })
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
        let mut st = self.model.new_state();
        let mut logits = Vec::new();
        for chunk in req.ids.chunks(PREFILL_CHUNK) {
            if cancel.load(Ordering::Relaxed) {
                return Ok(GenStats {
                    completion_tokens: 0,
                    finish: Finish::Cancelled,
                });
            }
            logits = self.model.feed(&mut st, chunk).map_err(fail)?;
        }
        let mut history: Vec<i32> = req.ids.iter().map(|&i| i as i32).collect();
        let mut produced = 0;
        while produced < req.max_new {
            if cancel.load(Ordering::Relaxed) {
                return Ok(GenStats {
                    completion_tokens: produced,
                    finish: Finish::Cancelled,
                });
            }
            let next = sample_token(&logits, &history, &req.sampling, produced as u64)
                .map_err(|e| EngineError::Failed(e.to_string()))?;
            if self.stop.contains(&next) {
                return Ok(GenStats {
                    completion_tokens: produced,
                    finish: Finish::Stop,
                });
            }
            on_token(next);
            produced += 1;
            history.push(next as i32);
            if produced < req.max_new {
                logits = self.model.feed(&mut st, &[next]).map_err(fail)?;
            }
        }
        Ok(GenStats {
            completion_tokens: produced,
            finish: Finish::Length,
        })
    }
}
