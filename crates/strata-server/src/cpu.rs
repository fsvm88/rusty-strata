//! The real engine: GGUF model on the reference CPU backend.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use strata_engine::model::{ModelError, Qwen35Moe};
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

/// Reference CPU engine for `qwen35moe` models.
pub struct CpuEngine {
    tok: Tokenizer,
    template: ChatTemplate,
    model: Qwen35Moe<'static>,
    name: String,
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
        let model = Qwen35Moe::load(set)?;
        let stop = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| tok.token_id(s))
            .collect();
        Ok(Self {
            tok,
            template,
            model,
            name: name.to_owned(),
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
            logits = self.model.forward_batch(&mut st, chunk).map_err(fail)?;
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
                logits = self.model.forward(&mut st, next, None).map_err(fail)?;
            }
        }
        Ok(GenStats {
            completion_tokens: produced,
            finish: Finish::Length,
        })
    }
}
