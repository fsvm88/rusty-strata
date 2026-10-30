//! `GpuEngine`: a model file on the device with greedy decoding, one submission per token (spec S19-R053..R055). The
//! loader is `model.rs`; the graph is [`Stack`]. This is a test-only engine: it is not wired into the server or the CLI
//! (S19-R058), and it has no residency fallback (G3c).

use std::path::Path;

use strata_engine::arch::Arch;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

use crate::gpu::{Gpu, GpuError};
use crate::kquant::{AttnKinds, MoeKinds};
use crate::layer::AttnBias;
use crate::model::{LoadError, MemoryPlan, Spec};
use crate::moe_layer::{MoeLayerWeights, MoeShape, SharedWeights};
use crate::ops::Ops;
use crate::stack::{Embedding, Head, Stack, StackLayer, StackMemory};

/// How many leading layers run on the device (S19-R060, S19-R063, D4). The default is [`Split::Refuse`]: today's
/// behaviour, the whole model or a refusal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Split {
    /// The whole model on the device, or [`EngineError::WouldExceedBudget`] (S19-R053).
    #[default]
    Refuse,
    /// The largest prefix whose plan fits the budget (S19-R063); `0` (the CPU alone) when no device layer fits.
    Auto,
    /// Exactly this many leading layers on the device; more than the model has is [`EngineError::SplitOutOfRange`].
    Layers(usize),
}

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
    /// `Split::Layers(k)` with `k` past the model's layers (S19-R060).
    SplitOutOfRange {
        /// The device layers asked for.
        k: usize,
        /// The layers of the model.
        layers: usize,
    },
    /// The CPU engine refused a step of the tail (S19-R061).
    Cpu(ModelError),
    /// An earlier error in this sequence left the device one position ahead; [`HybridEngine::reset`] first (D7).
    SequenceFailed,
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
            Self::SplitOutOfRange { k, layers } => {
                write!(f, "{k} device layers asked of a model with {layers} layers")
            }
            Self::Cpu(e) => write!(f, "cpu: {e}"),
            Self::SequenceFailed => write!(
                f,
                "an earlier error in this sequence left the device one position ahead; reset first"
            ),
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
    let stack = build_device(gpu, &spec, opts.kv_capacity, spec.layers.len(), trace)?;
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

/// The layers of a model as the device stack takes them (S19-R041): all share the MoE shape at `kv` cells, each with its
/// own router type (S19-R052).
fn stack_layers<'s>(spec: &'s Spec<'_>, kv: usize) -> Vec<StackLayer<'s>> {
    let shape = spec.moe_shape(kv);
    spec.layers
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
        .collect()
}

/// The device stack of the first `k` layers of `spec` (S19-R060): all `N` layers with the head when `k = N` (the G3b
/// path), otherwise a prefix with the embedding gathered on the device (S19-R062). `k` must be in `1..=N`.
fn build_device(
    gpu: &Gpu,
    spec: &Spec<'_>,
    kv: usize,
    k: usize,
    trace: bool,
) -> Result<Stack, EngineError> {
    let ops = Ops::new(gpu);
    let layers = stack_layers(spec, kv);
    let embed = Embedding {
        kind: spec.embed.kind,
        table: spec.embed.table,
        vocab: spec.n_vocab,
        tied: spec.embed.tied,
    };
    if k >= layers.len() {
        let head = Head {
            kind: spec.head_kind,
            vocab: spec.n_vocab,
            norm: &spec.out_norm,
            w: spec.head_w,
            eps: spec.layer.eps,
        };
        Ok(Stack::new_with_embedding(
            &ops, &layers, &embed, &head, trace,
        )?)
    } else {
        Ok(Stack::new_prefix_with_embedding(
            &ops,
            &layers[..k],
            &embed,
            trace,
        )?)
    }
}

/// The device layer count of `split` (S19-R063): refusals are checked against the plans, before any device buffer.
fn resolve_split(spec: &Spec<'_>, opts: EngineOptions, split: Split) -> Result<usize, EngineError> {
    let (n, kv, budget) = (spec.layers.len(), opts.kv_capacity, opts.budget);
    match split {
        Split::Refuse => {
            let need = spec.plan(kv).total();
            if need > budget {
                return Err(EngineError::WouldExceedBudget { need, budget });
            }
            Ok(n)
        }
        Split::Auto => Ok(spec.largest_prefix(kv, budget)),
        Split::Layers(k) => {
            if k > n {
                return Err(EngineError::SplitOutOfRange { k, layers: n });
            }
            let need = spec.plan_prefix(kv, k).total();
            if need > budget {
                return Err(EngineError::WouldExceedBudget { need, budget });
            }
            Ok(k)
        }
    }
}

/// The CPU engine of a family, borrowing the caller's file (S19-R061). Private: the hybrid is the only user.
enum CpuModel<'a> {
    Qwen3Moe(Qwen3Moe<'a>),
    Qwen2Moe(Qwen2Moe<'a>),
    Mixtral(Mixtral<'a>),
}

impl<'a> CpuModel<'a> {
    fn load(set: &'a GgufSet, arch: Arch) -> Result<Self, EngineError> {
        let load = |e: ModelError| EngineError::Load(LoadError::Model(e));
        Ok(match arch {
            Arch::Qwen3Moe => Self::Qwen3Moe(Qwen3Moe::load(set).map_err(load)?),
            Arch::Qwen2Moe => Self::Qwen2Moe(Qwen2Moe::load(set).map_err(load)?),
            Arch::Mixtral => Self::Mixtral(Mixtral::load(set).map_err(load)?),
            other => {
                return Err(EngineError::Load(LoadError::Arch(format!(
                    "{} has no device path (S19-R047)",
                    other.name()
                ))));
            }
        })
    }

    fn new_state(&self) -> SeqState {
        match self {
            Self::Qwen3Moe(m) => m.new_state(),
            Self::Qwen2Moe(m) => m.new_state(),
            Self::Mixtral(m) => m.new_state(),
        }
    }

    fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen3Moe(m) => m.embed(token),
            Self::Qwen2Moe(m) => m.embed(token),
            Self::Mixtral(m) => m.embed(token),
        }
    }

    fn forward_layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: std::ops::Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen3Moe(m) => m.forward_layers(st, hidden, layers, pos),
            Self::Qwen2Moe(m) => m.forward_layers(st, hidden, layers, pos),
            Self::Mixtral(m) => m.forward_layers(st, hidden, layers, pos),
        }
    }

    fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen3Moe(m) => m.head(hidden),
            Self::Qwen2Moe(m) => m.head(hidden),
            Self::Mixtral(m) => m.head(hidden),
        }
    }
}

/// The CPU tail of a hybrid: the model, and the sequence state whose caches are the layers `K..N` (S19-R064).
struct Tail<'a> {
    model: CpuModel<'a>,
    state: SeqState,
}

/// A model split between the device (layers `0..K`) and the CPU engine (layers `K..N`, the head), with greedy decoding
/// and teacher forcing as [`GpuEngine`] (S19-R060). `K = N` is the device path of [`GpuEngine`]; `K = 0` is the CPU
/// engine alone. Test-only, like the rest of this crate (S19-R058): nothing is wired into the server or the CLI.
pub struct HybridEngine<'a> {
    /// The CPU tail: `None` when `K = N` (the device has the head).
    tail: Option<Tail<'a>>,
    /// The device prefix: `None` when `K = 0` (no device layer; S19-R060).
    device: Option<Stack>,
    arch: Arch,
    n: usize,
    k: usize,
    vocab: usize,
    kv_capacity: usize,
    /// The residual width: the typed check of every hidden state that crosses to the CPU tail.
    n_embd: usize,
    pos: usize,
    plan: MemoryPlan,
    failed: bool,
}

impl<'a> HybridEngine<'a> {
    /// Loads `set` with `split` device layers (S19-R060, S19-R063). The refusals are checked before any device buffer
    /// exists: [`EngineError::WouldExceedBudget`], [`EngineError::SplitOutOfRange`].
    ///
    /// # Errors
    /// [`EngineError::Load`], [`EngineError::WouldExceedBudget`], [`EngineError::SplitOutOfRange`], or a device error.
    pub fn load(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
    ) -> Result<Self, EngineError> {
        let spec = Spec::from_set(set)?;
        spec.check_limits(opts.kv_capacity)?;
        let n = spec.layers.len();
        let k = resolve_split(&spec, opts, split)?;
        let plan = spec.plan_prefix(opts.kv_capacity, k);
        let device = if k == 0 {
            None
        } else {
            Some(build_device(gpu, &spec, opts.kv_capacity, k, false)?)
        };
        let tail = if k < n {
            let model = CpuModel::load(set, spec.arch)?;
            let state = model.new_state();
            Some(Tail { model, state })
        } else {
            None
        };
        Ok(Self {
            tail,
            device,
            arch: spec.arch,
            n,
            k,
            vocab: spec.n_vocab,
            kv_capacity: opts.kv_capacity,
            n_embd: spec.layer.n_embd,
            pos: 0,
            plan,
            failed: false,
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

    /// Layers of the model (`N`).
    #[must_use]
    pub fn layers(&self) -> usize {
        self.n
    }

    /// Layers on the device (`K`).
    #[must_use]
    pub fn split_k(&self) -> usize {
        self.k
    }

    /// The device plan of this split (S19-R063); zero when `K = 0`.
    #[must_use]
    pub fn device_plan(&self) -> MemoryPlan {
        self.plan
    }

    /// Device bytes by category of the device stack, `None` when `K = 0`.
    #[must_use]
    pub fn device_memory(&self) -> Option<StackMemory> {
        self.device.as_ref().map(Stack::memory)
    }

    /// Tokens processed since the last [`HybridEngine::reset`] (the next position).
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    /// Starts a new sequence (S19-R064): both sides go back to position 0, and the CPU caches are fresh.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.failed = false;
        if let Some(d) = &mut self.device {
            d.reset();
        }
        if let Some(t) = &mut self.tail {
            t.state = t.model.new_state();
        }
    }

    /// Runs one token and returns the greedy next token and its logits (S19-R060). With `0 < K < N` the device runs
    /// layers `0..K` from the gathered embedding and returns the residual in one readback; the CPU runs `K..N` on it at
    /// the same position, then the head.
    ///
    /// # Errors
    /// [`EngineError::TokenOutOfRange`] and [`EngineError::ContextFull`] (nothing is written); the device and CPU errors.
    /// An error inside the run (device or CPU) leaves the sequence failed: [`EngineError::SequenceFailed`] until a reset
    /// (D7). The refusals before the run (token, context) do not.
    pub fn step_logits(&mut self, gpu: &Gpu, token: u32) -> Result<(u32, Vec<f32>), EngineError> {
        if self.failed {
            return Err(EngineError::SequenceFailed);
        }
        if token as usize >= self.vocab {
            return Err(EngineError::TokenOutOfRange {
                token,
                vocab: self.vocab,
            });
        }
        if self.pos >= self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: self.pos,
                max: self.kv_capacity,
            });
        }
        let r = self.run(gpu, token);
        if r.is_err() {
            self.failed = true;
        }
        r
    }

    fn run(&mut self, gpu: &Gpu, token: u32) -> Result<(u32, Vec<f32>), EngineError> {
        match (self.device.as_mut(), self.tail.as_mut()) {
            (Some(dev), None) => {
                let out = dev.forward_token(gpu, token)?;
                let logits = dev.logits_host(gpu)?;
                self.pos += 1;
                Ok((out.token, logits))
            }
            (device, Some(tail)) => {
                let x = match device {
                    Some(dev) => dev.forward_prefix(gpu, token)?.hidden,
                    None => tail.model.embed(token).map_err(EngineError::Cpu)?,
                };
                if x.len() != self.n_embd {
                    return Err(EngineError::Gpu(GpuError::Shape(format!(
                        "residual has {} values, want {}",
                        x.len(),
                        self.n_embd
                    ))));
                }
                let pos = tail.state.pos;
                let x = tail
                    .model
                    .forward_layers(&mut tail.state, x, self.k..self.n, pos)
                    .map_err(EngineError::Cpu)?;
                let logits = tail.model.head(&x).map_err(EngineError::Cpu)?;
                tail.state.pos += 1;
                self.pos += 1;
                Ok((greedy(&logits), logits))
            }
            (None, None) => Err(EngineError::Gpu(GpuError::Unsupported(
                "a hybrid engine has a device or a CPU tail".into(),
            ))),
        }
    }
}

/// The greedy token: the lowest index among the largest logits (as `strata_engine::sampler`).
fn greedy(x: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}
