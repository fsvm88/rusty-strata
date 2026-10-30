//! `GpuEngine`: a model file on the device with greedy decoding, one submission per token (spec S19-R053..R055). The
//! loader is `model.rs`; the graph is [`Stack`]. This is a test-only engine: it is not wired into the server or the CLI
//! (S19-R058), and it has no residency fallback (G3c).

use std::path::Path;

use strata_engine::arch::Arch;
use strata_gguf::GgufSet;

use crate::gpu::{Gpu, GpuError};
use crate::kquant::{AttnKinds, MoeKinds};
use crate::layer::AttnBias;
use crate::model::{LoadError, MemoryPlan, Spec};
use crate::moe_layer::{MoeLayerWeights, MoeShape, SharedWeights};
use crate::ops::Ops;
use crate::stack::{Embedding, Head, Stack, StackLayer, StackMemory};

/// Options of a [`GpuEngine`] (S19-R053, S19-R055).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineOptions {
    /// The device budget in bytes for the stack (weights, KV cache, arena and buffers). A load whose plan exceeds it is
    /// refused before any device buffer is created.
    pub budget: u64,
    /// KV cache capacity in cells (positions).
    pub kv_capacity: usize,
}

/// Errors of the GPU engine (S19-R055). Each carries its numbers or its context.
#[derive(Debug)]
pub enum EngineError {
    /// No Vulkan adapter on this machine (the callers skip, S19-R035).
    NoAdapter,
    /// The file could not be opened or parsed as GGUF.
    Open(String),
    /// The loader refused the file (architecture, engine validation, or a type with no device form).
    Load(LoadError),
    /// The plan of the stack exceeds the budget. Nothing was created on the device.
    WouldExceedBudget {
        /// The bytes the stack would hold.
        need: u64,
        /// The budget given.
        budget: u64,
    },
    /// The KV cache is full: the token would take position `pos` of `max` cells. Nothing was written.
    ContextFull {
        /// The position the token would take.
        pos: usize,
        /// The capacity in cells.
        max: usize,
    },
    /// A token id outside the vocabulary.
    TokenOutOfRange {
        /// The id given.
        token: u32,
        /// The vocabulary size.
        vocab: usize,
    },
    /// A device error (typed, S19-R035).
    Gpu(GpuError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no wgpu adapter on this machine"),
            Self::Open(m) => write!(f, "open: {m}"),
            Self::Load(e) => write!(f, "load: {e}"),
            Self::WouldExceedBudget { need, budget } => write!(
                f,
                "the stack would hold {need} bytes of device memory, over the budget of {budget} bytes; nothing was created"
            ),
            Self::ContextFull { pos, max } => {
                write!(f, "context full: position {pos} of {max} cells")
            }
            Self::TokenOutOfRange { token, vocab } => {
                write!(f, "token {token} is outside the vocabulary of {vocab} rows")
            }
            Self::Gpu(e) => write!(f, "gpu: {e}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<LoadError> for EngineError {
    fn from(e: LoadError) -> Self {
        Self::Load(e)
    }
}

impl From<GpuError> for EngineError {
    fn from(e: GpuError) -> Self {
        match e {
            GpuError::ContextFull { pos, max } => Self::ContextFull { pos, max },
            other => Self::Gpu(other),
        }
    }
}

/// A loaded stack and what it was loaded from.
pub struct Loaded {
    /// The device stack, one submission per token.
    pub stack: Stack,
    /// The plan the budget check used.
    pub plan: MemoryPlan,
    /// The family.
    pub arch: Arch,
    /// Vocabulary size.
    pub vocab: usize,
}

/// Loads `set` onto `gpu` (S19-R053): validates it, computes the plan, refuses a plan over the budget before any device
/// buffer exists, then uploads the weights once and builds the one-token graph.
///
/// # Errors
/// [`EngineError::Load`], [`EngineError::WouldExceedBudget`], or a device error.
pub fn load_on(gpu: &Gpu, set: &GgufSet, opts: EngineOptions) -> Result<Loaded, EngineError> {
    load_on_traced(gpu, set, opts, false)
}

/// As [`load_on`], with the per-layer trace taps of [`Stack::trace`] when `trace` is set (test builds: the taps are
/// extra copies in the same submission, so the values are those of the untraced graph; timing is not meaningful).
///
/// # Errors
/// As [`load_on`].
pub fn load_on_traced(
    gpu: &Gpu,
    set: &GgufSet,
    opts: EngineOptions,
    trace: bool,
) -> Result<Loaded, EngineError> {
    let spec = Spec::from_set(set)?;
    spec.check_limits(opts.kv_capacity)?;
    let plan = spec.plan(opts.kv_capacity);
    if plan.total() > opts.budget {
        return Err(EngineError::WouldExceedBudget {
            need: plan.total(),
            budget: opts.budget,
        });
    }
    let ops = Ops::new(gpu);
    let shape = spec.moe_shape(opts.kv_capacity);
    let layers: Vec<StackLayer> = spec
        .layers
        .iter()
        .map(|l| StackLayer::Moe {
            // each layer's own router type (S19-R052): the shape is common, the router is not
            shape: MoeShape {
                router: l.router_type,
                ..shape
            },
            w: MoeLayerWeights {
                kinds: MoeKinds {
                    attn: AttnKinds {
                        q: l.attn_kinds.q,
                        k: l.attn_kinds.k,
                        v: l.attn_kinds.v,
                        o: l.attn_kinds.o,
                    },
                    gate: l.expert_kinds[0],
                    up: l.expert_kinds[1],
                    down: l.expert_kinds[2],
                    shared: l.shared.as_ref().map_or(l.expert_kinds[0], |s| s.kind),
                },
                attn_norm: &l.attn_norm,
                bias: AttnBias {
                    q: &l.bias_q,
                    k: &l.bias_k,
                    v: &l.bias_v,
                },
                q_norm: &l.q_norm,
                k_norm: &l.k_norm,
                ffn_norm: &l.ffn_norm,
                q: l.q,
                k: l.k,
                v: l.v,
                o: l.o,
                router: &l.router,
                gate: l.gate,
                up: l.up,
                down: l.down,
                shared: l.shared.as_ref().map(|s| SharedWeights {
                    gate_inp: &s.gate_inp,
                    gate: s.gate,
                    up: s.up,
                    down: s.down,
                }),
            },
        })
        .collect();
    let embed = Embedding {
        kind: spec.embed.kind,
        table: spec.embed.table,
        vocab: spec.n_vocab,
        tied: spec.embed.tied,
    };
    let head = Head {
        kind: spec.head_kind,
        vocab: spec.n_vocab,
        norm: &spec.out_norm,
        w: spec.head_w,
        eps: spec.layer.eps,
    };
    let stack = Stack::new_with_embedding(&ops, &layers, &embed, &head, trace)?;
    Ok(Loaded {
        stack,
        plan,
        arch: spec.arch,
        vocab: spec.n_vocab,
    })
}

/// A model on the device with greedy decoding (S19-R054, S19-R055). One token is one submission: the input is the token
/// id, the output is the greedy token.
pub struct GpuEngine {
    gpu: Gpu,
    stack: Stack,
    arch: Arch,
    vocab: usize,
    plan: MemoryPlan,
}

impl GpuEngine {
    /// Opens a GGUF file of a supported family on the first adapter and loads it (S19-R053).
    ///
    /// # Errors
    /// [`EngineError::NoAdapter`] without an adapter; the errors of [`load_on`].
    pub fn new(path: &Path, opts: EngineOptions) -> Result<Self, EngineError> {
        let set = GgufSet::open(path)
            .map_err(|e| EngineError::Open(format!("{}: {e}", path.display())))?;
        let gpu = Gpu::new(false)?.ok_or(EngineError::NoAdapter)?;
        let loaded = load_on(&gpu, &set, opts)?;
        Ok(Self {
            gpu,
            stack: loaded.stack,
            arch: loaded.arch,
            vocab: loaded.vocab,
            plan: loaded.plan,
        })
    }

    /// The family.
    #[must_use]
    pub fn arch(&self) -> Arch {
        self.arch
    }

    /// Vocabulary size.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The device this engine runs on (for measurements).
    #[must_use]
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The plan the budget check used.
    #[must_use]
    pub fn plan(&self) -> MemoryPlan {
        self.plan
    }

    /// Device bytes by category (S19-R040): the buffers the stack created.
    #[must_use]
    pub fn memory(&self) -> StackMemory {
        self.stack.memory()
    }

    /// Tokens processed since the last [`GpuEngine::reset`] (the next position).
    #[must_use]
    pub fn positions(&self) -> usize {
        self.stack.pos()
    }

    /// Starts a new sequence (S19-R055).
    pub fn reset(&mut self) {
        self.stack.reset();
    }

    /// Runs one token and returns the greedy next token (S19-R054).
    ///
    /// # Errors
    /// [`EngineError::TokenOutOfRange`], [`EngineError::ContextFull`] (nothing is written), or a device error.
    pub fn step(&mut self, token: u32) -> Result<u32, EngineError> {
        if token as usize >= self.vocab {
            return Err(EngineError::TokenOutOfRange {
                token,
                vocab: self.vocab,
            });
        }
        Ok(self.stack.forward_token(&self.gpu, token)?.token)
    }

    /// As [`GpuEngine::step`], then reads the device logits of the token back (test readback, S19-R054).
    ///
    /// # Errors
    /// As [`GpuEngine::step`], and the readback errors.
    pub fn step_logits(&mut self, token: u32) -> Result<(u32, Vec<f32>), EngineError> {
        let next = self.step(token)?;
        let logits = self.stack.logits_host(&self.gpu)?;
        Ok((next, logits))
    }
}
