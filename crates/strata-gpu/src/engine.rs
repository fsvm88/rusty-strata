//! `GpuEngine`: a model file on the device with greedy decoding, one submission per token (spec S19-R053..R055). The
//! loader is `model.rs`; the graph is [`Stack`]. This is a test-only engine: it is not wired into the server or the CLI
//! (S19-R058), and it has no residency fallback (G3c).
#![allow(
    clippy::expect_used,
    clippy::unreachable,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use std::path::Path;
pub use strata_engine::expert_plan::ExpertStats;

use strata_engine::arch::Arch;
use strata_engine::attention::{KvCache, KvFormat, KvStore, KvUsage};
use strata_engine::mixtral::Mixtral;
use strata_engine::model::{LayerState, ModelError, SeqState};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::expert_residency::ExpertResidency;
use crate::gpu::{Gpu, GpuError, free_vram_from};
use crate::kquant::{AttnKinds, MoeKinds, WeightKind};
use crate::layer::AttnBias;
use crate::model::{LoadError, MemoryPlan, Spec};
use crate::moe_layer::{MoeLayerWeights, MoeShape, SharedWeights};
use crate::ops::Ops;
use crate::stack::{Embedding, ExpertUse, Head, Stack, StackLayer, StackMemory};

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
    /// [`HybridEngine::truncate_to`] past the current position (S19-R101). Nothing was changed.
    TruncateOutOfRange {
        /// The position asked for.
        n: usize,
        /// The current position.
        pos: usize,
    },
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
            Self::TruncateOutOfRange { n, pos } => {
                write!(f, "truncate_to({n}) is past the current position of {pos}")
            }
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
    let stack = build_device(
        gpu,
        &spec,
        opts.kv_capacity,
        spec.layers.len(),
        trace,
        None,
        None,
    )?;
    Ok(Loaded {
        stack,
        plan,
        arch: spec.arch,
        vocab: spec.n_vocab,
    })
}

/// The device prefix of the first `k` layers (S19-R062), traced (test builds): the real-file bisect reads each layer's
/// stages with [`Stack::trace`], and the prefix's residual is the input the CPU tail takes in [`HybridEngine`]. `k` must
/// be below the layer count. Not a backend.
///
/// # Errors
/// As [`load_on`]; [`EngineError::WouldExceedBudget`] when the prefix's plan is over the budget.
#[doc(hidden)]
pub fn load_prefix_traced(
    gpu: &Gpu,
    set: &GgufSet,
    opts: EngineOptions,
    k: usize,
) -> Result<Stack, EngineError> {
    let spec = Spec::from_set(set)?;
    spec.check_limits(opts.kv_capacity)?;
    let plan = spec.plan_prefix(opts.kv_capacity, k);
    if plan.total() > opts.budget {
        return Err(EngineError::WouldExceedBudget {
            need: plan.total(),
            budget: opts.budget,
        });
    }
    build_device(gpu, &spec, opts.kv_capacity, k, true, None, None)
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
    /// Builds the chunk (tiled prefill) graph (S19-R108) with a capacity of `t` tokens: [`GpuEngine::step_logits`]
    /// keeps the per-token path; the chunk graph serves callers that prefill chunks through [`load_on`]'s stack.
    ///
    /// # Errors
    /// As [`Stack::build_chunk`].
    pub fn build_chunk(&mut self, t: usize) -> Result<(), GpuError> {
        let ops = Ops::new(&self.gpu);
        self.stack.build_chunk(&ops, t)
    }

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

/// The residency of the last device layer (`k - 1`) for an expert-cache budget (ADR 0018, S08-R011): the planner's
/// prefix over a uniform profile (no routing counts are kept here), with the bytes of one expert of that layer.
fn last_layer_residency(spec: &Spec<'_>, kv: usize, k: usize, bytes: u64) -> ExpertResidency {
    use strata_engine::expert_plan::{Profile, plan};
    let shape = spec.moe_shape(kv);
    let (e, f) = (shape.layer.n_embd, shape.layer.ffn);
    let kinds = spec.layers[k - 1].expert_kinds;
    let one = |rows: usize, cols: usize, kind: WeightKind| -> u64 {
        (rows * (cols / kind.block()) * kind.block_bytes()) as u64
    };
    let expert_bytes = one(f, e, kinds[0]) + one(f, e, kinds[1]) + one(e, f, kinds[2]);
    let profile = Profile::from_counts(1, shape.n_expert as u32, 0, &vec![1u64; shape.n_expert]);
    let placement = plan(bytes, u64::MAX, &profile, &|_l: u16| expert_bytes, None);
    ExpertResidency::from_placement(&placement, 1, shape.n_expert)
}

/// One stack per device layer (ADR 0018 option (1)): the first gathers the token, the rest take the previous layer's
/// residual, and each carries the same expert residency so the host can complete it between layers.
fn build_staged_device(
    gpu: &Gpu,
    spec: &Spec<'_>,
    kv: usize,
    k: usize,
    residencies: Option<Vec<ExpertResidency>>,
    kv_window: Option<usize>,
) -> Result<Vec<Stack>, EngineError> {
    let ops = Ops::new(gpu);
    // one table per layer: layer `i` reads `residencies[i]` (the same table repeated when the caller has one budget)
    let n_expert = spec.moe_shape(kv).n_expert;
    let mut layers = stack_layers(spec, kv, k, None, false).into_iter();
    let mut tables = residencies.unwrap_or_default().into_iter();
    let embed = Embedding {
        kind: spec.embed.kind,
        table: spec.embed.table,
        vocab: spec.n_vocab,
        tied: spec.embed.tied,
    };
    let mut stacks = Vec::with_capacity(k);
    for i in 0..k {
        let mut layer = layers.next().ok_or_else(|| {
            EngineError::Gpu(GpuError::Shape("a staged device needs K layers".into()))
        })?;
        if let StackLayer::Moe { residency, .. } = &mut layer {
            *residency = tables.next();
        }
        let _ = n_expert;
        let stack = match (i, kv_window) {
            (0, Some(w)) => {
                Stack::new_prefix_with_embedding_window(&ops, &[layer], &embed, false, w)?
            }
            (0, None) => Stack::new_prefix_with_embedding(&ops, &[layer], &embed, false)?,
            (_, Some(w)) => Stack::new_host_prefix_window(&ops, &[layer], false, w)?,
            (_, None) => Stack::new_host_prefix(&ops, &[layer], false)?,
        };
        stacks.push(stack);
    }
    Ok(stacks)
}

/// A one-layer residency table holding exactly `ids`, in slot order (ADR 0018: the shape both the resize and the
/// adaptive tier hand to a staged layer).
fn residency_for_layer(n_expert: usize, ids: &[u32]) -> ExpertResidency {
    let resident: Vec<(u16, u16)> = ids
        .iter()
        .filter(|&&e| (e as usize) < n_expert)
        .map(|&e| (0u16, e as u16))
        .collect();
    let placement = strata_engine::expert_plan::Placement {
        resident,
        resident_bytes: 0,
        host_bytes: 0,
        expected_hit_rate: None,
        fits_host: true,
    };
    ExpertResidency::from_placement(&placement, 1, n_expert)
}

/// Bytes of one expert of layer `k - 1` (gate, up and down) for a file, without an engine.
fn last_layer_expert_bytes_of(set: &GgufSet, kv: usize, k: usize) -> u64 {
    let Ok(spec) = Spec::from_set(set) else {
        return 0;
    };
    let shape = spec.moe_shape(kv);
    let (e, f) = (shape.layer.n_embd, shape.layer.ffn);
    let kinds = spec.layers[k - 1].expert_kinds;
    let one = |rows: usize, cols: usize, kind: WeightKind| {
        (rows * (cols / kind.block()) * kind.block_bytes()) as u64
    };
    one(f, e, kinds[0]) + one(f, e, kinds[1]) + one(e, f, kinds[2])
}

/// The layers of a model as the device stack takes them (S19-R041): all share the MoE shape at `kv` cells, each with its
/// own router type (S19-R052).
fn stack_layers<'s>(
    spec: &'s Spec<'_>,
    kv: usize,
    k: usize,
    residency: Option<ExpertResidency>,
    staged: bool,
) -> Vec<StackLayer<'s>> {
    let shape = spec.moe_shape(kv);
    spec.layers
        .iter()
        .enumerate()
        .map(|(il, l)| StackLayer::Moe {
            // each layer's own router type (S19-R052): the shape is common, the router is not
            shape: MoeShape {
                router: l.router_type,
                ..shape
            },
            // only the last device layer may be split: the host merge happens after the stack returns
            residency: if staged || il + 1 == k {
                residency.clone()
            } else {
                None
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
                    sh_gate: l.shared.as_ref().map_or(l.expert_kinds[0], |s| s.kinds[0]),
                    sh_up: l.shared.as_ref().map_or(l.expert_kinds[1], |s| s.kinds[1]),
                    sh_down: l.shared.as_ref().map_or(l.expert_kinds[2], |s| s.kinds[2]),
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
    expert_cache: Option<u64>,
    kv_window: Option<usize>,
) -> Result<Stack, EngineError> {
    let ops = Ops::new(gpu);
    // ADR 0018 slice 4 option (2): only the **last** device layer may hold a subset of its experts, because the host
    // merge happens after the stack returns.
    let residency = expert_cache.map(|bytes| last_layer_residency(spec, kv, k, bytes));
    let layers = stack_layers(spec, kv, k, residency, false);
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
        Ok(match kv_window {
            Some(w) => Stack::new_with_embedding_window(&ops, &layers, &embed, &head, trace, w)?,
            None => Stack::new_with_embedding(&ops, &layers, &embed, &head, trace)?,
        })
    } else {
        Ok(match kv_window {
            Some(w) => {
                Stack::new_prefix_with_embedding_window(&ops, &layers[..k], &embed, trace, w)?
            }
            None => Stack::new_prefix_with_embedding(&ops, &layers[..k], &embed, trace)?,
        })
    }
}

/// The device-side choices of a load, read from the device (S19-R063, D11, D12). `Gpu` reads free memory from sysfs and
/// has no failure seam; tests implement this trait to inject both (deterministic, no VRAM is exhausted).
pub trait DevicePlacement {
    /// Free device memory in bytes, card-wide (total minus used), or `None` when it cannot be read.
    fn free_bytes(&self) -> Option<u64> {
        None
    }

    /// Test seam: an error returned in place of building the device layers `0..k` (S19-R063). `None` builds.
    fn fail_build(&self, _k: usize) -> Option<GpuError> {
        None
    }
}

impl DevicePlacement for Gpu {
    fn free_bytes(&self) -> Option<u64> {
        free_vram_from(Path::new("/"), &self.info().device_pci_bus_id)
    }
}

/// The reserve kept free by `Split::Auto` by default: 1,024 MiB, as the `device.vram_reserve_mib` default (D11; 700 MiB
///, raised by ADR 0056).
pub const DEFAULT_VRAM_RESERVE: u64 = 1024 << 20;

/// What a load chose and why (S19-R063): read with [`HybridEngine::placement`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The device layers the engine runs (`K`).
    pub k: usize,
    /// Free device memory the load read, `None` when unknown.
    pub free: Option<u64>,
    /// The limit the planner used: `min(budget, free - reserve)` under `Auto` (the budget alone when `free` is unknown),
    /// the budget otherwise.
    pub limit: u64,
    /// The reserve subtracted from the free memory.
    pub reserve: u64,
    /// Device builds that failed with `OutOfMemory` and were retried with fewer layers (`Auto` only, D12).
    pub retries: usize,
}

/// The device loss the engine handled (S19-R065, D9, D10): the record is kept across [`HybridEngine::reset`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceLoss {
    reason: String,
    at_position: usize,
    replayed: usize,
}

impl DeviceLoss {
    /// The record of a loss handled by a hybrid engine (S19-R065); shared by the qwen3moe and qwen4exp hybrids.
    pub(crate) fn new(reason: String, at_position: usize, replayed: usize) -> Self {
        Self {
            reason,
            at_position,
            replayed,
        }
    }

    /// The reason the device reported (for a forced loss, `Destroyed: Gpu::destroy`).
    #[must_use]
    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// The position of the token that met the loss (the tokens before it were on the device).
    #[must_use]
    pub fn at_position(&self) -> usize {
        self.at_position
    }

    /// The tokens replayed into the CPU state (all of them: the history of the sequence).
    #[must_use]
    pub fn replayed(&self) -> usize {
        self.replayed
    }
}

/// The device layer count of `split` (S19-R063, D4): refusals are checked against the plans, before any device buffer.
/// `Auto` takes the largest prefix that fits `limit`.
fn resolve_split(
    spec: &Spec<'_>,
    kv: usize,
    limit: u64,
    split: Split,
    staged: bool,
) -> Result<usize, EngineError> {
    let n = spec.layers.len();
    let plan = |k: usize, staged: bool| {
        if staged {
            spec.plan_prefix_staged(kv, k)
        } else {
            spec.plan_prefix(kv, k)
        }
    };
    match split {
        Split::Refuse => {
            let need = plan(n, staged).total();
            if need > limit {
                return Err(EngineError::WouldExceedBudget {
                    need,
                    budget: limit,
                });
            }
            Ok(n)
        }
        Split::Auto => Ok(if staged {
            spec.largest_prefix_staged(kv, limit)
        } else {
            spec.largest_prefix(kv, limit)
        }),
        Split::Layers(k) => {
            if k > n {
                return Err(EngineError::SplitOutOfRange { k, layers: n });
            }
            let need = plan(k, staged).total();
            if need > limit {
                return Err(EngineError::WouldExceedBudget {
                    need,
                    budget: limit,
                });
            }
            Ok(k)
        }
    }
}

/// The device layer count of `split` for a hybrid engine (S19-R063, D4), shared by the qwen4exp and qwen35moe hybrids.
/// `k_max` is the prefix the device can take at all (S19-R094); `plan(k)` is the plan total of `k` layers; `limit` is the
/// budget or the free-memory limit. `Refuse` and explicit splits are refused, never reduced.
pub(crate) fn resolve(
    n: usize,
    k_max: usize,
    kv: usize,
    limit: u64,
    split: Split,
    plan: impl Fn(usize) -> u64,
) -> Result<usize, EngineError> {
    let not_on_device = |layer: usize| {
        EngineError::Load(LoadError::Unsupported(format!(
            "layer {layer} cannot run on the device at {kv} cells (a sparse layer past its dense range)"
        )))
    };
    match split {
        Split::Refuse => {
            if k_max < n {
                return Err(not_on_device(k_max));
            }
            let need = plan(n);
            if need > limit {
                return Err(EngineError::WouldExceedBudget {
                    need,
                    budget: limit,
                });
            }
            Ok(n)
        }
        // the plan is monotone in K, so the largest prefix that fits is the first from the top that fits
        Split::Auto => Ok((0..=k_max).rev().find(|&k| plan(k) <= limit).unwrap_or(0)),
        Split::Layers(k) => {
            if k > n {
                return Err(EngineError::SplitOutOfRange { k, layers: n });
            }
            if k > k_max {
                return Err(not_on_device(k_max));
            }
            let need = plan(k);
            if need > limit {
                return Err(EngineError::WouldExceedBudget {
                    need,
                    budget: limit,
                });
            }
            Ok(k)
        }
    }
}

/// What [`place`] chose: the layer count, the device side built for it (`None` at `K = 0`), and the placement record.
pub(crate) struct Placed<D> {
    /// The device layers (`K`).
    pub k: usize,
    /// The device side of `K` layers, `None` when `K = 0`.
    pub device: Option<D>,
    /// What the load read and chose (S19-R063).
    pub placement: Placement,
}

/// The placement of a hybrid engine (S19-R063, D11, D12), shared by the qwen4exp and qwen35moe hybrids. The limit is the
/// budget, or under `Auto` `min(budget, free - reserve)` when the free memory is known. [`resolve`] chooses `K`, which
/// refuses before any device buffer exists. `build(k)` creates the device side of the first `k` layers; under `Auto` an
/// `OutOfMemory` build is retried with `k - 1` down to 0 (D12). `probe` injects the free memory and build failures.
///
/// # Errors
/// The refusals of [`resolve`], or the error of a build that is not retried.
#[allow(clippy::too_many_arguments)]
pub(crate) fn place<D>(
    n: usize,
    k_max: usize,
    kv: usize,
    budget: u64,
    split: Split,
    probe: &dyn DevicePlacement,
    reserve: u64,
    plan: impl Fn(usize) -> u64,
    build: impl Fn(usize) -> Result<D, EngineError>,
) -> Result<Placed<D>, EngineError> {
    let free = probe.free_bytes();
    let limit = match (split, free) {
        (Split::Auto, Some(f)) => budget.min(f.saturating_sub(reserve)),
        _ => budget,
    };
    let mut k = resolve(n, k_max, kv, limit, split, &plan)?;
    let mut retries = 0usize;
    let mut device = None;
    while k > 0 {
        let built = match probe.fail_build(k) {
            Some(e) => Err(EngineError::Gpu(e)),
            None => build(k),
        };
        match built {
            Ok(d) => {
                device = Some(d);
                break;
            }
            Err(EngineError::Gpu(GpuError::OutOfMemory { .. })) if split == Split::Auto => {
                k -= 1;
                retries += 1;
                tracing::debug!(target: "strata::device", layers = k, "device build out of memory: retrying with fewer layers");
            }
            Err(e) => return Err(e),
        }
    }
    Ok(Placed {
        k,
        device,
        placement: Placement {
            k,
            free,
            limit,
            reserve,
            retries,
        },
    })
}

/// The CPU engine of a family, borrowing the caller's file (S19-R061). Private: the hybrid is the only user.
enum CpuModel<'a> {
    Qwen3Moe(Qwen3Moe<'a>),
    Qwen2Moe(Qwen2Moe<'a>),
    Mixtral(Mixtral<'a>),
}

impl<'a> CpuModel<'a> {
    /// Layer `il`'s routed experts (ADR 0018 slice 4: the host side of a partially resident last device layer).
    fn routed_moe(&self, il: usize) -> Option<strata_engine::moe::RoutedMoe<'_>> {
        match self {
            Self::Qwen3Moe(m) => m.routed_moe(il),
            Self::Qwen2Moe(m) => m.routed_moe(il),
            Self::Mixtral(m) => m.routed_moe(il),
        }
    }

    fn load(set: &'a GgufSet, arch: Arch) -> Result<Self, EngineError> {
        let load = |e: ModelError| EngineError::Load(LoadError::Model(e));
        Ok(match arch {
            Arch::Qwen3Moe | Arch::Qwen3 => Self::Qwen3Moe(Qwen3Moe::load(set).map_err(load)?),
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

    /// Values of one side of one KV cell of a layer (`n_kv_head * head_dim`), for the position-based truncation of
    /// [`Tail::truncate_to`] (S19-R101).
    fn kv_width(&self) -> usize {
        match self {
            Self::Qwen3Moe(m) => m.hp.n_head_kv * m.hp.head_dim,
            Self::Qwen2Moe(m) => m.hp.n_head_kv * m.hp.head_dim,
            Self::Mixtral(m) => m.hp.n_head_kv * m.hp.head_dim,
        }
    }
}

/// The CPU tail of a hybrid: the model, and the sequence state whose caches are the layers `K..N` (S19-R064). After a
/// device loss it holds the caches of all `N` layers (D9).
struct Tail<'a> {
    model: CpuModel<'a>,
    state: SeqState,
}

impl Tail<'_> {
    /// Rolls the CPU caches of the tail back to `n` tokens (S19-R101): every attention layer drops the cells past the
    /// first `n` values of each side, and the position follows. The layers below `K` hold no cells (D6) and stay empty;
    /// after a device loss the state holds all `N` layers (D9). A layer with recurrent state cannot be rolled back
    /// without a snapshot, so it is refused (the architecture check of [`HybridEngine::truncate_to`] excludes it).
    fn truncate_to(&mut self, n: usize) -> Result<(), EngineError> {
        let values = n * self.model.kv_width();
        for l in &mut self.state.layers {
            match l {
                LayerState::Attn(k) => k.truncate(values, n),
                LayerState::Dsv4(_) | LayerState::Dsv41(_) => {
                    return Err(EngineError::Gpu(GpuError::Unsupported(
                        "a deepseek4 or deepseek41 layer has no device path".into(),
                    )));
                }
                LayerState::Linear(_) => {
                    return Err(EngineError::Gpu(GpuError::Unsupported(
                        "a linear layer has recurrent state that cannot be rolled back (S19-R101)"
                            .into(),
                    )));
                }
            }
        }
        self.state.pos = n as u32;
        Ok(())
    }
}

/// The device prefix: one stack for all `K` layers, or (ADR 0018 option (1)) **one stack per layer**, staged through the
/// residual so the host completes a partial layer between them.
pub(crate) enum DeviceStacks {
    /// The normal shape: one submission per token over all `K` layers (S19-R001). Boxed: the staged variant is small
    /// and every engine carries this one.
    Single(Box<Stack>),
    /// One stack per layer; only the expert-cache path builds this (`device.expert_cache_mib` with `K > 1`).
    Staged(Vec<Stack>),
}

impl DeviceStacks {
    /// The KV bytes after `pos` tokens over every stack: `(device, host, windowed)` (see `Stack::kv_written`).
    fn kv_written(&self, pos: usize) -> (u64, u64, bool) {
        let stacks: &[Stack] = match self {
            Self::Single(s) => std::slice::from_ref(s.as_ref()),
            Self::Staged(v) => v,
        };
        stacks
            .iter()
            .map(|s| s.kv_written(pos))
            .fold((0, 0, false), |a, b| (a.0 + b.0, a.1 + b.1, a.2 || b.2))
    }

    /// The single stack, when this device is not staged (the paths that assume one submission per token).
    fn single(&self) -> Option<&Stack> {
        match self {
            Self::Single(s) => Some(s),
            Self::Staged(_) => None,
        }
    }

    fn single_mut(&mut self) -> Option<&mut Stack> {
        match self {
            Self::Single(s) => Some(s),
            Self::Staged(_) => None,
        }
    }

    fn is_staged(&self) -> bool {
        matches!(self, Self::Staged(_))
    }

    fn weight_bytes(&self) -> u64 {
        match self {
            Self::Single(s) => s.memory().weights,
            Self::Staged(v) => v.iter().map(|s| s.memory().weights).sum(),
        }
    }
}

/// The answer of [`HybridEngine::resize_expert_cache`] (S08-R016, the `POST /v1/vram` body of `docs/VRAM_ELASTIC.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertCacheStatus {
    /// The reserve the caller asked for, in MiB.
    pub reserve_mib: u64,
    /// Experts each split device layer keeps resident now.
    pub expert_slots: usize,
    /// Experts each split device layer has in all.
    pub expert_slots_full: usize,
    /// Bytes each split device layer keeps resident now, in MiB.
    pub expert_cache_mib: u64,
    /// Bytes all of its experts would need, in MiB.
    pub expert_cache_full_mib: u64,
    /// Free card memory after the resize, in MiB (0 when the driver figure is unavailable).
    pub vram_free_mib: u64,
    /// Tokens per prompt chunk of the prompt path (informational; ours is fixed by the KV capacity).
    pub prompt_chunk: usize,
}

/// What one adaptive-tier call changed (S08-R013): the swaps, and the resident count per device layer after them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptReport {
    /// `(layer, expert brought in, expert evicted)` per swap, in the order they were made.
    pub swaps: Vec<(usize, u32, u32)>,
    /// Resident experts of each device layer after the call.
    pub resident: Vec<usize>,
}

/// A model split between the device (layers `0..K`) and the CPU engine (layers `K..N`, the head), with greedy decoding
/// and teacher forcing as [`GpuEngine`] (S19-R060). `K = N` is the device path of [`GpuEngine`]; `K = 0` is the CPU
/// engine alone. A device loss mid-stream is replayed on the CPU and the sequence goes on with `K = 0` (S19-R065).
/// Test-only, like the rest of this crate (S19-R058): nothing is wired into the server or the CLI.
pub struct HybridEngine<'a> {
    /// The borrowed file, kept for the CPU replay after a device loss (D9).
    set: &'a GgufSet,
    /// The CPU tail: `None` while `K = N` (the device has the head) and no loss happened.
    tail: Option<Tail<'a>>,
    /// The device prefix: `None` when `K = 0`, and after a device loss (D10).
    device: Option<DeviceStacks>,
    arch: Arch,
    n: usize,
    k: usize,
    vocab: usize,
    kv_capacity: usize,
    /// The residual width: the typed check of every hidden state that crosses to the CPU tail.
    n_embd: usize,
    /// Key/value heads and head dimension, for binding a restored slot (S19-R103).
    n_kv_head: usize,
    head_dim: usize,
    pos: usize,
    plan: MemoryPlan,
    failed: bool,
    /// The tokens of this sequence, in order, after each successful step. Its length is `pos`, so it is at most the
    /// KV capacity (S19-R064) and it is cleared by [`HybridEngine::reset`].
    history: Vec<u32>,
    placement: Placement,
    device_lost: Option<DeviceLoss>,
    /// The last device layer holds a subset of its experts and the host completes them (ADR 0018 slice 4).
    expert_cache: bool,
    /// The expert bytes each split device layer currently keeps resident, when the cache is on (S08-R016).
    expert_cache_bytes: Option<u64>,
    /// The expert bytes every split device layer would need to hold all of its experts.
    expert_cache_full_bytes: u64,
    /// Resident expert ids of each device layer, in slot order (ADR 0018 slice 5b); empty when not staged.
    expert_resident: Vec<Vec<u32>>,
    /// Routed-expert counts per device layer and expert since the load (S08-R013); empty when not staged.
    expert_counts: Vec<Vec<u64>>,
    /// Nanoseconds the per-token path (`step_logits`) spent in `[embed, device layers, CPU layers, head]` since the
    /// last [`HybridEngine::take_phase_secs`] (S23-R010); read-only profiling, no numeric effect.
    phase_ns: [u64; 4],
    /// Expert-cache use of the device's residencies since the last [`HybridEngine::take_expert_stats`] (S23-R012);
    /// `None` until one was used.
    expert_use: Option<ExpertStats>,
    /// Stored bytes of one routed expert of each layer (gate, up and down); zero for a layer without experts.
    expert_layer_bytes: Vec<u64>,
}

/// Stored bytes of one routed expert of `layer` (gate, up and down, ADR 0018 slice 4).
fn expert_bytes_of_layer(spec: &Spec, kv: usize, layer: usize) -> u64 {
    let shape = spec.moe_shape(kv);
    let (e, f) = (shape.layer.n_embd, shape.layer.ffn);
    let kinds = spec.layers[layer].expert_kinds;
    let one = |rows: usize, cols: usize, kind: WeightKind| {
        (rows * (cols / kind.block()) * kind.block_bytes()) as u64
    };
    one(f, e, kinds[0]) + one(f, e, kinds[1]) + one(e, f, kinds[2])
}

/// Adds one token's expert-cache use of a layer to `total` (S23-R012).
fn add_expert_use(total: &mut Option<ExpertStats>, u: ExpertUse, layer_expert_bytes: u64) {
    let t = total.get_or_insert_with(ExpertStats::default);
    t.hits += u.routed.saturating_sub(u.missed) as u64;
    t.misses += u.missed as u64;
    t.read_bytes += u.missed as u64 * layer_expert_bytes;
}

impl<'a> HybridEngine<'a> {
    /// Loads `set` with `split` device layers (S19-R060, S19-R063). The refusals are checked before any device buffer
    /// exists: [`EngineError::WouldExceedBudget`], [`EngineError::SplitOutOfRange`]. Free device memory is read from the
    /// device (D11) with the default reserve; see [`HybridEngine::load_with`].
    ///
    /// # Errors
    /// [`EngineError::Load`], [`EngineError::WouldExceedBudget`], [`EngineError::SplitOutOfRange`], or a device error.
    pub fn load(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
    ) -> Result<Self, EngineError> {
        Self::load_with(gpu, set, opts, split, gpu, DEFAULT_VRAM_RESERVE)
    }

    /// As [`HybridEngine::load`], with an expert cache on the **last device layer** (ADR 0018 slice 4, option 2): that
    /// layer holds the planner's prefix of its experts that fits in `cache_bytes`, and the rest are computed on the CPU
    /// and merged into the residual after the stack returns (S08-R010). This is a correctness path with per-token
    /// readbacks when something is missing, not a speed feature.
    ///
    /// # Errors
    /// As [`HybridEngine::load`].
    pub fn load_with_expert_cache(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        cache_bytes: u64,
    ) -> Result<Self, EngineError> {
        Self::load_inner_cached(
            gpu,
            set,
            opts,
            split,
            gpu,
            DEFAULT_VRAM_RESERVE,
            false,
            Some(cache_bytes),
            None,
        )
    }

    /// [`HybridEngine::load_with_expert_cache`] with the device placement given (the server's path, S19-R063).
    ///
    /// # Errors
    /// As [`HybridEngine::load_with`].
    pub fn load_with_cached(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        probe: &dyn DevicePlacement,
        reserve: u64,
        cache_bytes: u64,
    ) -> Result<Self, EngineError> {
        Self::load_inner_cached(
            gpu,
            set,
            opts,
            split,
            probe,
            reserve,
            false,
            Some(cache_bytes),
            None,
        )
    }

    /// As [`HybridEngine::load_with`], with a KV residency window (S07-R005): the device keeps the newest `window` cells
    /// of each device layer and the older cells in host-visible memory, so the device KV is `window` cells per layer
    /// instead of the context length. `window` is clamped to `1..=kv_capacity`; the logits are the full cache's bit for
    /// bit. A window and an expert cache are refused together (a staged engine has no per-token window path).
    ///
    /// # Errors
    /// As [`HybridEngine::load_with`], and [`GpuError::Unsupported`] for a window with an expert cache.
    pub fn load_with_kv_window(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        probe: &dyn DevicePlacement,
        reserve: u64,
        window: usize,
    ) -> Result<Self, EngineError> {
        if window == 0 {
            return Err(EngineError::Gpu(GpuError::Shape(
                "a KV residency window of 0 cells".into(),
            )));
        }
        Self::load_inner_cached(
            gpu,
            set,
            opts,
            split,
            probe,
            reserve,
            false,
            None,
            Some(window),
        )
    }

    /// As [`HybridEngine::load`], with the device placement given (S19-R063, D12): `probe` supplies the free memory and
    /// the test seam, and `reserve` is kept free from the `Auto` limit. Under [`Split::Auto`] the limit is
    /// `min(budget, free - reserve)`, and a device build that fails with `OutOfMemory` is retried with `K - 1` down to 0.
    ///
    /// # Errors
    /// As [`HybridEngine::load`]; `OutOfMemory` of the build is returned under `Refuse` and `Layers` (no retry).
    pub fn load_with(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        probe: &dyn DevicePlacement,
        reserve: u64,
    ) -> Result<Self, EngineError> {
        Self::load_inner(gpu, set, opts, split, probe, reserve, false)
    }

    /// As [`HybridEngine::load`], with the device prefix traced (test builds, S19-R083): [`HybridEngine::device_trace`]
    /// reads the taps of the last token. The taps are extra copies in the same submission, so the logits are those of
    /// the untraced graph. Not a backend.
    ///
    /// # Errors
    /// As [`HybridEngine::load`].
    #[doc(hidden)]
    pub fn load_traced(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
    ) -> Result<Self, EngineError> {
        Self::load_inner(gpu, set, opts, split, gpu, DEFAULT_VRAM_RESERVE, true)
    }

    /// The traced values of the last token of the device prefix (test seam, S19-R083), built by
    /// [`HybridEngine::load_traced`]. `None` when there is no device prefix (`K = 0`, or after a device loss).
    ///
    /// # Errors
    /// A device error of the readback.
    #[doc(hidden)]
    pub fn device_trace(&self, gpu: &Gpu) -> Result<Option<crate::stack::StackTrace>, EngineError> {
        match &self.device {
            Some(dev) => match dev.single() {
                Some(s) => Ok(Some(s.trace(gpu)?)),
                None => Err(EngineError::Gpu(GpuError::Unsupported(
                    "a staged (expert-cache) engine has no whole-prefix trace".into(),
                ))),
            },
            None => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_inner(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        probe: &dyn DevicePlacement,
        reserve: u64,
        trace: bool,
    ) -> Result<Self, EngineError> {
        Self::load_inner_cached(gpu, set, opts, split, probe, reserve, trace, None, None)
    }

    /// [`HybridEngine::load_inner`] with an expert cache on the last device layer (ADR 0018 slice 4 option 2).
    #[allow(clippy::too_many_arguments)]
    fn load_inner_cached(
        gpu: &Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        probe: &dyn DevicePlacement,
        reserve: u64,
        trace: bool,
        expert_cache: Option<u64>,
        kv_window: Option<usize>,
    ) -> Result<Self, EngineError> {
        let spec = Spec::from_set(set)?;
        spec.check_limits(opts.kv_capacity)?;
        let n = spec.layers.len();
        let kv = opts.kv_capacity;
        let free = probe.free_bytes();
        let limit = match (split, free) {
            (Split::Auto, Some(f)) => opts.budget.min(f.saturating_sub(reserve)),
            _ => opts.budget,
        };
        let mut k = resolve_split(&spec, kv, limit, split, expert_cache.is_some())?;
        // The cache completes the *last device layer* on the host, which needs a CPU tail. With every layer on the
        // device there is nowhere to complete it (and the staged build has no head), so keep the last layer on the CPU.
        if expert_cache.is_some() && k == n && n > 0 {
            k -= 1;
            tracing::debug!(
                target: "strata::device",
                layers = k,
                "expert cache: leaving the last layer on the CPU"
            );
        }
        let mut retries = 0usize;
        let device = loop {
            if k == 0 {
                break None;
            }
            let staged = expert_cache.is_some() && k > 1;
            let built = match probe.fail_build(k) {
                Some(e) => Err(EngineError::Gpu(e)),
                None if staged => {
                    let tables = expert_cache
                        .map(|bytes| vec![last_layer_residency(&spec, kv, k, bytes); k]);
                    build_staged_device(gpu, &spec, kv, k, tables, kv_window)
                        .map(DeviceStacks::Staged)
                }
                None => build_device(gpu, &spec, kv, k, trace, expert_cache, kv_window)
                    .map(|s| DeviceStacks::Single(Box::new(s))),
            };
            match built {
                Ok(stack) => break Some(stack),
                Err(EngineError::Gpu(GpuError::OutOfMemory { .. })) if split == Split::Auto => {
                    k -= 1;
                    retries += 1;
                    tracing::debug!(target: "strata::device", layers = k, "device build out of memory: retrying with fewer layers");
                }
                Err(e) => return Err(e),
            }
        };
        let plan = if expert_cache.is_some() && k > 1 {
            spec.plan_prefix_staged(kv, k)
        } else {
            spec.plan_prefix(kv, k)
        };
        let tail = if k < n {
            let model = CpuModel::load(set, spec.arch)?;
            let state = model.new_state();
            Some(Tail { model, state })
        } else {
            None
        };
        Ok(Self {
            set,
            expert_cache: expert_cache.is_some() && k > 0 && k < n,
            expert_cache_bytes: expert_cache
                .zip((expert_cache.is_some() && k > 0 && k < n).then_some(()))
                .map(|(b, ())| b),
            expert_resident: if expert_cache.is_some() && k > 1 {
                // every split layer starts with the planner's prefix; the ids are the model order (slot order)
                let n_expert = Spec::from_set(set)?.moe_shape(kv).n_expert;
                let slots = (expert_cache.unwrap_or(0)
                    / last_layer_expert_bytes_of(set, kv, k).max(1))
                    as usize;
                (0..k)
                    .map(|_| (0..slots.min(n_expert) as u32).collect())
                    .collect()
            } else {
                Vec::new()
            },
            expert_counts: if expert_cache.is_some() && k > 1 {
                let n_expert = Spec::from_set(set)?.moe_shape(kv).n_expert;
                vec![vec![0u64; n_expert]; k]
            } else {
                Vec::new()
            },
            expert_cache_full_bytes: if k > 0 {
                let spec = Spec::from_set(set)?;
                let shape = spec.moe_shape(kv);
                let (e, f) = (shape.layer.n_embd, shape.layer.ffn);
                let kinds = spec.layers[k - 1].expert_kinds;
                let one = |rows: usize, cols: usize, kind: WeightKind| {
                    (rows * (cols / kind.block()) * kind.block_bytes()) as u64
                };
                (one(f, e, kinds[0]) + one(f, e, kinds[1]) + one(e, f, kinds[2]))
                    * shape.n_expert as u64
            } else {
                0
            },
            tail,
            device,
            arch: spec.arch,
            n,
            k,
            vocab: spec.n_vocab,
            kv_capacity: kv,
            n_embd: spec.layer.n_embd,
            n_kv_head: spec.layer.n_kv_head,
            head_dim: spec.layer.head_dim,
            pos: 0,
            plan,
            failed: false,
            history: Vec::with_capacity(kv),
            placement: Placement {
                k,
                free,
                limit,
                reserve,
                retries,
            },
            device_lost: None,
            phase_ns: [0; 4],
            expert_use: None,
            expert_layer_bytes: (0..n)
                .map(|i| expert_bytes_of_layer(&spec, kv, i))
                .collect(),
        })
    }

    /// The seconds the per-token path (`step_logits`) spent in `[embed, layers_device, layers_cpu, head]` since the
    /// last call, then zero (S23-R010). The device prefix embeds on the device, so `embed` is only the CPU lookup of
    /// an engine with no device layers (`K = 0`), and a whole-model device engine (`K = N`) has its head in
    /// `layers_device`. The verify-window and prompt paths are not split: their time is in no phase.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }

    /// The expert-cache counters since the last call, then cleared (S23-R012). `None` when no residency was used since
    /// then (no expert cache, or a model without routed experts). The counts cover the per-token steps since then. On the
    /// single-layer path the chunked prompt read (`prefill_prefix_host`) is not counted, so only the last prompt token of
    /// the prompt is; the staged path feeds its prompt per token and counts all of it.
    pub fn take_expert_stats(&mut self) -> Option<ExpertStats> {
        self.expert_use.take()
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

    /// The chunk (tiled prefill) capacity of the device prefix (S19-R108); `None` without a device or before
    /// [`HybridEngine::build_chunk`].
    #[must_use]
    pub fn chunk_capacity(&self) -> Option<usize> {
        self.device
            .as_ref()
            .and_then(DeviceStacks::single)
            .and_then(Stack::chunk_capacity)
    }

    /// Builds the chunk (tiled prefill) graph (S19-R108) on the device prefix, with a capacity of `t` tokens
    /// (`1..=KQ_MAX_T`): [`HybridEngine::prefill_prefix`] then runs full `t`-token sub-chunks through the tiled kernels
    /// (every weight block read once per sub-chunk) and keeps the S19-R106 staged path for the remainder. Without a
    /// device (`K = 0`, or after a device loss) it does nothing. The build failure is returned so a caller can ignore
    /// it and keep the staged path.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a capacity outside `1..=KQ_MAX_T`; [`GpuError::Unsupported`] for a traced stack; the
    /// allocation errors of the chunk graph.
    pub fn build_chunk(&mut self, gpu: &Gpu, t: usize) -> Result<(), GpuError> {
        match self.device.as_mut().and_then(DeviceStacks::single_mut) {
            Some(dev) => {
                let ops = Ops::new(gpu);
                dev.build_chunk(&ops, t)
            }
            None => Ok(()),
        }
    }

    /// Layers on the device (`K`); `0` after a device loss (D10).
    #[must_use]
    pub fn split_k(&self) -> usize {
        self.k
    }

    /// What the load chose: `K`, the free memory read, the limit, the reserve and the retries (S19-R063).
    #[must_use]
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// The device loss this engine handled (S19-R065), or `None`. Kept across [`HybridEngine::reset`].
    #[must_use]
    pub fn device_lost(&self) -> Option<&DeviceLoss> {
        self.device_lost.as_ref()
    }

    /// The device plan of this split (S19-R063); zero when `K = 0`.
    #[must_use]
    pub fn device_plan(&self) -> MemoryPlan {
        self.plan
    }

    /// Tokens processed since the last [`HybridEngine::reset`] (the next position).
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`). Arithmetic on the position and the cache
    /// shapes: no readback. The device half is absent after a device loss (the replay holds the whole state on the CPU).
    #[must_use]
    pub fn kv_usage(&self) -> KvUsage {
        let (device, windowed) = match &self.device {
            Some(d) => {
                let (dev, host, win) = d.kv_written(self.pos);
                (Some((dev, host)), win)
            }
            None => (None, false),
        };
        let cpu = self.tail.as_ref().map(|t| t.state.kv_bytes() as u64);
        let host_window = device.map_or(0, |(_, h)| h);
        KvUsage {
            device: device.map(|(d, _)| d),
            host: (cpu.is_some() || windowed).then(|| cpu.unwrap_or(0) + host_window),
        }
    }

    /// The tokens of this sequence, in order (one per successful step; its length is [`HybridEngine::positions`]).
    /// [`HybridEngine::reset`] clears it and [`HybridEngine::truncate_to`] shortens it.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// The stored f32 values of one side of the CPU tail's KV cache of `layer`, `None` when there is no CPU tail
    /// (`K = N` before a loss) or the layer holds something else (test seam for the truncate check, S19-R101).
    #[doc(hidden)]
    #[must_use]
    pub fn cpu_tail_kv_values(&self, layer: usize) -> Option<usize> {
        match self.tail.as_ref()?.state.layers.get(layer)? {
            LayerState::Attn(k) => Some(k.k.len()),
            LayerState::Linear(_) | LayerState::Dsv4(_) | LayerState::Dsv41(_) => None,
        }
    }

    /// Starts a new sequence (S19-R064): both sides go back to position 0, and the CPU caches are fresh.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.failed = false;
        self.history.clear();
        if let Some(d) = self.device.as_mut() {
            match d {
                DeviceStacks::Single(s) => s.reset(),
                DeviceStacks::Staged(v) => v.iter_mut().for_each(Stack::reset),
            }
        }
        if let Some(t) = &mut self.tail {
            t.state = t.model.new_state();
        }
    }

    /// Rolls this sequence back to its first `n` tokens (S19-R101), so a request can reuse a shared prefix instead of
    /// re-feeding it. [`Stack::truncate_to`] sets the device position to `n` (the cells past it are dead, S19-R007),
    /// [`Tail::truncate_to`] drops the CPU caches' cells past `n`, and `pos` and [`HybridEngine::history`] are
    /// shortened, so a later device-loss replay replays only those tokens. The engines with recurrent state
    /// (`qwen4exp`, `qwen35moe`) have no `truncate_to`: they are `Hybrid4Engine`/`Hybrid35Engine` (R094, R099), which
    /// keep [`HybridEngine::reset`] as their only rollback.
    ///
    /// # Errors
    /// [`EngineError::TruncateOutOfRange`] when `n` is past [`HybridEngine::positions`] (nothing is changed);
    /// [`EngineError::SequenceFailed`] when an earlier error left the sequence failed (D7): reset first.
    pub fn truncate_to(&mut self, n: usize) -> Result<(), EngineError> {
        match self.arch {
            Arch::Qwen3Moe | Arch::Qwen3 | Arch::Qwen2Moe | Arch::Mixtral => {}
            other => {
                return Err(EngineError::Gpu(GpuError::Unsupported(format!(
                    "{} has recurrent state; truncate_to is for the attention-only engines (S19-R101)",
                    other.name()
                ))));
            }
        }
        if self.failed {
            return Err(EngineError::SequenceFailed);
        }
        if n > self.pos {
            return Err(EngineError::TruncateOutOfRange { n, pos: self.pos });
        }
        match self.device.as_mut() {
            Some(DeviceStacks::Single(d)) => d.truncate_to(n)?,
            // the staged engine (ADR 0018 option 1) has one stack per device layer, and each keeps its own position:
            // every one rolls back, or the next sequence attends over the cells of the one before it
            Some(DeviceStacks::Staged(stacks)) => {
                for s in stacks.iter_mut() {
                    s.truncate_to(n)?;
                }
            }
            None => {}
        }
        if let Some(t) = &mut self.tail {
            t.truncate_to(n)?;
        }
        self.pos = n;
        self.history.truncate(n);
        Ok(())
    }

    /// The sequence as slot bytes (S19-R103): one host state over all `N` layers (the device KV of layers `0..K` is read
    /// back, the tail's caches are taken as they are) encoded with this architecture's slot kind for the file's model
    /// id. `logits` are the logits of the last step (the caller holds them; the format stores them, S10-R004). The
    /// architecture check mirrors [`HybridEngine::truncate_to`]: only the attention-only engines have a slot kind.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] for an architecture without a slot kind; a device readback error.
    pub fn slot_bytes(&self, gpu: &Gpu, logits: &[f32]) -> Result<Vec<u8>, EngineError> {
        if self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
            return Err(EngineError::Gpu(GpuError::Unsupported(
                "a staged (expert-cache) engine has no slot file (ADR 0018 option 1)".into(),
            )));
        }
        let state = self.slot_state(gpu)?;
        let id = self.set.model_id().to_string();
        Ok(match self.arch {
            Arch::Qwen3Moe | Arch::Qwen3 => Slot::encode_qwen3(&id, &self.history, &state, logits),
            Arch::Qwen2Moe => Slot::encode_qwen2(&id, &self.history, &state, logits),
            Arch::Mixtral => Slot::encode_mixtral(&id, &self.history, &state, logits),
            other => {
                return Err(EngineError::Gpu(GpuError::Unsupported(format!(
                    "{} has no slot kind (S19-R103)",
                    other.name()
                ))));
            }
        })
    }

    /// Replaces the sequence with a saved session (S19-R103): the host KV of layers `0..K` is uploaded into the device
    /// caches, the tail takes the layers `K..N` (all of them when `K = 0`), and the position and history become the
    /// slot's. Returns the session's token ids and the logits stored with it (so a resave round-trips). The cells past
    /// the slot's position stay dead (S19-R007).
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] for a foreign or damaged file (the message names why) or an architecture without a
    /// slot kind; [`EngineError::ContextFull`] when the slot is longer than this engine's context; device errors.
    pub fn load_slot(
        &mut self,
        gpu: &Gpu,
        bytes: &[u8],
    ) -> Result<(Vec<u32>, Vec<f32>), EngineError> {
        if self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
            return Err(EngineError::Gpu(GpuError::Unsupported(
                "a staged (expert-cache) engine takes no slot file (ADR 0018 option 1)".into(),
            )));
        }
        let slot = Slot::decode(bytes, &self.set.model_id().to_string()).map_err(slot_error)?;
        let ids = slot.ids.clone();
        let logits = slot.logits.clone();
        let state = match self.arch {
            Arch::Qwen3Moe | Arch::Qwen3 => {
                slot.into_qwen3_shape(self.n, self.head_dim, self.n_kv_head)
            }
            Arch::Qwen2Moe => slot.into_qwen2_shape(self.n, self.head_dim, self.n_kv_head),
            Arch::Mixtral => slot.into_mixtral_shape(self.n, self.head_dim, self.n_kv_head),
            other => {
                return Err(EngineError::Gpu(GpuError::Unsupported(format!(
                    "{} has no slot kind (S19-R103)",
                    other.name()
                ))));
            }
        }
        .map_err(slot_error)?;
        if state.pos as usize > self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: state.pos as usize,
                max: self.kv_capacity,
            });
        }
        self.install_slot_state(gpu, state, ids.clone())?;
        Ok((ids, logits))
    }

    /// One host state over all `N` layers for [`HybridEngine::slot_bytes`]: layers `0..K` read back from the device as
    /// f32 caches, every other layer taken from the tail (with `K = N` or after a device loss there are no device
    /// layers to read; D9, D10).
    fn slot_state(&self, gpu: &Gpu) -> Result<SeqState, EngineError> {
        let width = self.n_kv_head * self.head_dim;
        let mut layers = Vec::with_capacity(self.n);
        for l in 0..self.n {
            if l < self.k
                && let Some(d) = self.device.as_ref().and_then(DeviceStacks::single)
            {
                let (k, v) = d.kv_host(gpu, l, self.pos)?;
                layers.push(LayerState::Attn(KvCache {
                    format: KvFormat::F32,
                    k: KvStore::from_f32(KvFormat::F32, &k, width),
                    v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                    index: strata_engine::qsa::IndexCache::default(),
                }));
                continue;
            }
            let Some(t) = &self.tail else {
                return Err(EngineError::Gpu(GpuError::Unsupported(
                    "no layer holds this cell of the sequence".into(),
                )));
            };
            layers.push(t.state.layers[l].clone());
        }
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// Installs a state from [`HybridEngine::load_slot`]: uploads the device layers, rebuilds the tail's state, and sets
    /// the position and history.
    fn install_slot_state(
        &mut self,
        gpu: &Gpu,
        state: SeqState,
        ids: Vec<u32>,
    ) -> Result<(), EngineError> {
        if state.layers.len() != self.n {
            return Err(EngineError::Gpu(GpuError::Unsupported(format!(
                "the slot has {} layers, the model {}",
                state.layers.len(),
                self.n
            ))));
        }
        if let Some(d) = self.device.as_mut().and_then(DeviceStacks::single_mut) {
            for (l, layer) in state.layers.iter().enumerate().take(self.k) {
                let LayerState::Attn(c) = layer else {
                    return Err(EngineError::Gpu(GpuError::Unsupported(format!(
                        "layer {l} of the slot is not an attention cache"
                    ))));
                };
                d.kv_upload(gpu, l, state.pos as usize, &c.k.to_f32(), &c.v.to_f32())?;
            }
        }
        if let Some(d) = self.device.as_mut().and_then(DeviceStacks::single_mut) {
            d.set_position(state.pos as usize)?;
        }
        if let Some(t) = &mut self.tail {
            t.state = t.model.new_state();
            for (l, layer) in state.layers.into_iter().enumerate() {
                // the device layers stay empty in the tail (D6); after a loss (K = 0) it holds every layer (D9)
                if self.k == 0 || l >= self.k {
                    t.state.layers[l] = layer;
                }
            }
            t.state.pos = state.pos;
        }
        self.pos = state.pos as usize;
        self.history = ids;
        self.failed = false;
        Ok(())
    }

    /// Feeds a chunk of prompt tokens (S19-R106, device prefill). The device prefix runs the whole chunk in **one
    /// submission**; with `0 < K < N` the residual of every token is read back once and the CPU tail's layers `K..N`
    /// run on the host, token by token, so both sides end at the chunk's end. The caller that needs the logits after
    /// the last token feeds that token with [`HybridEngine::step_logits`] instead of including it here (only a fed
    /// token has logits).
    ///
    /// The chunk is checked before anything is written: an empty chunk or an id outside the vocabulary is
    /// [`EngineError::TokenOutOfRange`]/[`GpuError::Shape`], a chunk that does not fit the context is
    /// [`EngineError::ContextFull`], and a traced stack refuses (S19-R106).
    ///
    /// # Errors
    /// As above and the device or CPU errors of the chunk.
    pub fn prefill_prefix(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<(), EngineError> {
        if self.failed {
            return Err(EngineError::SequenceFailed);
        }
        if tokens.is_empty() {
            return Err(EngineError::Gpu(GpuError::Shape(
                "cannot prefill an empty chunk".into(),
            )));
        }
        for &t in tokens {
            if t as usize >= self.vocab {
                return Err(EngineError::TokenOutOfRange {
                    token: t,
                    vocab: self.vocab,
                });
            }
        }
        if self.pos + tokens.len() > self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: self.pos,
                max: self.kv_capacity,
            });
        }
        let r = match self.prefill_run(gpu, tokens) {
            Err(EngineError::Gpu(GpuError::DeviceLost { reason })) if self.device.is_some() => {
                // the chunk did not reach the CPU; the history is replayed and the chunk runs on the CPU
                match self.fall_back(reason) {
                    Ok(()) => self.prefill_run(gpu, tokens),
                    Err(e) => Err(e),
                }
            }
            other => other,
        };
        match r {
            Ok(()) => {
                // The staged arm runs one `run` per token, and `run` advances the position itself (the staged chain has
                // no chunk path, S19-R106); bumping it again here would double-count positions and history.
                if !self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
                    self.pos += tokens.len();
                    self.history.extend_from_slice(tokens);
                }
                Ok(())
            }
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    /// Runs a window of tokens and returns the logits **after every token** (`tokens.len() * vocab` values, in
    /// feeding order; S19-R114). The dense attention-only engines only: with `0 < K < N` the device prefix runs the
    /// window as S19-R108 chunks (one submission per chunk) and the CPU tail runs its layers and the head once per
    /// token on the returned residuals; with `K = 0` (after a device loss) the whole window runs on the CPU tail. The
    /// sequence advances exactly as feeding the tokens one by one would, and a device loss inside the window replays
    /// the history and re-runs it on the CPU (S19-R065). The server's speculative loop verifies drafts with this; the
    /// text never changes because the drafts only decide which tokens are fed together (S06-R001).
    ///
    /// # Errors
    /// [`EngineError::TokenOutOfRange`] and [`EngineError::ContextFull`] before anything is written;
    /// [`EngineError::Gpu(GpuError::Unsupported)`] for an empty window, a recurrent architecture, or no CPU tail
    /// (`K = N`: the whole-model window head is not built); [`EngineError::SequenceFailed`] after a failed sequence;
    /// the device and CPU errors of the run.
    pub fn window_logits(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        match self.arch {
            Arch::Qwen3Moe | Arch::Qwen3 | Arch::Qwen2Moe | Arch::Mixtral => {}
            other => {
                return Err(EngineError::Gpu(GpuError::Unsupported(format!(
                    "{} has recurrent state; window logits are for the attention-only engines (S19-R114)",
                    other.name()
                ))));
            }
        }
        if self.failed {
            return Err(EngineError::SequenceFailed);
        }
        if tokens.is_empty() {
            return Err(EngineError::Gpu(GpuError::Shape(
                "a window needs at least one token".into(),
            )));
        }
        for &t in tokens {
            if t as usize >= self.vocab {
                return Err(EngineError::TokenOutOfRange {
                    token: t,
                    vocab: self.vocab,
                });
            }
        }
        if self.pos + tokens.len() > self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: self.pos,
                max: self.kv_capacity,
            });
        }
        // K = N: the whole model is on the device, so the window is the device's own per-token path with a head
        // (S19-R114's whole-model half); a staged engine has no window at all (ADR 0018 option 1)
        let r = match self.window_run(gpu, tokens) {
            Err(EngineError::Gpu(GpuError::DeviceLost { reason })) if self.device.is_some() => {
                // the device work of the window did not reach the CPU: replay and run it on the CPU (S19-R065)
                match self.fall_back(reason) {
                    Ok(()) => self.window_run(gpu, tokens),
                    Err(e) => Err(e),
                }
            }
            other => other,
        };
        match r {
            Ok(logits) => {
                self.pos += tokens.len();
                self.history.extend_from_slice(tokens);
                Ok(logits)
            }
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    /// The body of [`HybridEngine::window_logits`]: the device prefix as chunks, then the CPU tail (layers and head)
    /// per token on the residuals. Without a device (`K = 0`, and after a device loss, D10) the whole window runs on
    /// the CPU tail, exactly as [`HybridEngine::step_logits`] runs one token there.
    fn window_run(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        if self.tail.is_none() {
            // the whole model on the device: the normal per-token path, one logits row per token (bit-for-bit its own)
            let Some(dev) = self.device.as_mut().and_then(DeviceStacks::single_mut) else {
                return Err(EngineError::Gpu(GpuError::Unsupported(
                    "a window needs a device prefix".into(),
                )));
            };
            return Ok(dev.window_tokens(gpu, tokens)?);
        }
        let e = self.n_embd;
        if self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
            return Err(EngineError::Gpu(GpuError::Unsupported(
                "a staged (expert-cache) engine has no whole-prefix verify window (ADR 0018 option 1)".into(),
            )));
        }
        let residuals = match self.device.as_mut().and_then(DeviceStacks::single_mut) {
            Some(dev) => dev.prefill_prefix_host(gpu, tokens)?,
            None => Vec::new(),
        };
        let tail = self.tail.as_mut().expect("window_logits checks the tail");
        let mut out = Vec::with_capacity(tokens.len() * self.vocab);
        if residuals.is_empty() {
            // no device (K = 0, or after a device loss): the CPU tail holds every layer
            for &t in tokens {
                let x = tail.model.embed(t).map_err(EngineError::Cpu)?;
                let pos = tail.state.pos;
                let x = tail
                    .model
                    .forward_layers(&mut tail.state, x, 0..self.n, pos)
                    .map_err(EngineError::Cpu)?;
                let logits = tail.model.head(&x).map_err(EngineError::Cpu)?;
                tail.state.pos += 1;
                out.extend(logits);
            }
            return Ok(out);
        }
        if residuals.len() != e * tokens.len() {
            return Err(EngineError::Gpu(GpuError::Shape(format!(
                "the device returned {} residuals, want {}",
                residuals.len(),
                e * tokens.len()
            ))));
        }
        for chunk in residuals.chunks_exact(e) {
            let pos = tail.state.pos;
            let x = tail
                .model
                .forward_layers(&mut tail.state, chunk.to_vec(), self.k..self.n, pos)
                .map_err(EngineError::Cpu)?;
            let logits = tail.model.head(&x).map_err(EngineError::Cpu)?;
            tail.state.pos += 1;
            out.extend(logits);
        }
        Ok(out)
    }

    /// The body of [`HybridEngine::prefill_prefix`]: the device chunk and, with a tail, the CPU layers on the
    /// residuals it returns. Without a device (`K = 0`, and after a device loss, D10) the whole chunk runs on the CPU
    /// tail, exactly as [`HybridEngine::step_logits`] runs one token there.
    fn prefill_run(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<(), EngineError> {
        if self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
            // the staged chain has no chunk: the staged path is the per-token one (S19-R106), merge included
            for &t in tokens {
                self.run(gpu, t)?;
                self.history.push(t);
            }
            return Ok(());
        }
        match (self.device.as_mut(), self.tail.as_mut()) {
            (Some(dev), None) => match dev.single_mut() {
                Some(s) => s.prefill_tokens(gpu, tokens).map_err(EngineError::from),
                None => unreachable!("staged is handled above"),
            },
            (Some(dev), Some(tail)) => {
                let residuals = match dev.single_mut() {
                    Some(s) => s.prefill_prefix_host(gpu, tokens)?,
                    None => unreachable!("staged is handled above"),
                };
                let e = self.n_embd;
                if residuals.len() != e * tokens.len() {
                    return Err(EngineError::Gpu(GpuError::Shape(format!(
                        "the device returned {} residuals, want {}",
                        residuals.len(),
                        e * tokens.len()
                    ))));
                }
                for chunk in residuals.chunks_exact(e) {
                    let pos = tail.state.pos;
                    // the head is not needed during a prefill; the caller steps the last token for its logits
                    let _ = tail
                        .model
                        .forward_layers(&mut tail.state, chunk.to_vec(), self.k..self.n, pos)
                        .map_err(EngineError::Cpu)?;
                    tail.state.pos += 1;
                }
                Ok(())
            }
            (None, Some(tail)) => {
                // a device loss left K = 0: the CPU holds every layer (`run` uses the same arm for one token)
                for &t in tokens {
                    let x = tail.model.embed(t).map_err(EngineError::Cpu)?;
                    let pos = tail.state.pos;
                    let _ = tail
                        .model
                        .forward_layers(&mut tail.state, x, 0..self.n, pos)
                        .map_err(EngineError::Cpu)?;
                    tail.state.pos += 1;
                }
                Ok(())
            }
            (None, None) => Err(EngineError::Gpu(GpuError::Unsupported(
                "a hybrid engine has a device or a CPU tail".into(),
            ))),
        }
    }

    /// Runs one token and returns the greedy next token and its logits (S19-R060). With `0 < K < N` the device runs
    /// layers `0..K` from the gathered embedding and returns the residual in one readback; the CPU runs `K..N` on it at
    /// the same position, then the head. A device loss (`GpuError::DeviceLost`) is not an error for the caller: the
    /// tokens so far are replayed on the CPU, the device is dropped, and this token runs on the CPU (S19-R065, D9, D10).
    ///
    /// # Errors
    /// [`EngineError::TokenOutOfRange`] and [`EngineError::ContextFull`] (nothing is written); the device and CPU errors.
    /// An error inside the run (device or CPU, other than a loss) leaves the sequence failed: [`EngineError::SequenceFailed`]
    /// until a reset (D7). The refusals before the run (token, context) do not.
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
        let r = match self.run(gpu, token) {
            Err(EngineError::Gpu(GpuError::DeviceLost { reason })) if self.device.is_some() => {
                // the device work of this token did not reach the CPU, so the CPU state is at `pos`
                match self.fall_back(reason) {
                    Ok(()) => self.run(gpu, token),
                    Err(e) => Err(e),
                }
            }
            other => other,
        };
        if r.is_err() {
            self.failed = true;
        } else {
            self.history.push(token);
        }
        r
    }

    /// Replays the history into a fresh CPU state of all `N` layers, drops the device stack and sets `K = 0` (D9, D10).
    /// The replay runs `embed` and `forward_layers(0..N)` per stored token and advances the position by one per token,
    /// as `forward` does (S19-R061), without the head: the state is the one a pure CPU run would have.
    fn fall_back(&mut self, reason: String) -> Result<(), EngineError> {
        self.device = None;
        let model = CpuModel::load(self.set, self.arch)?;
        let mut state = model.new_state();
        for &t in &self.history {
            let x = model.embed(t).map_err(EngineError::Cpu)?;
            let pos = state.pos;
            model
                .forward_layers(&mut state, x, 0..self.n, pos)
                .map_err(EngineError::Cpu)?;
            state.pos += 1;
        }
        tracing::debug!(target: "strata::device", reason = %reason, at_position = self.pos,
            replayed = self.history.len(), "device lost: history replayed on the CPU");
        self.device_lost = Some(DeviceLoss {
            reason,
            at_position: self.pos,
            replayed: self.history.len(),
        });
        self.tail = Some(Tail { model, state });
        self.k = 0;
        Ok(())
    }

    /// Resizes the expert cache to leave `reserve_mib` free on the card (S08-R016, ADR 0018 slice 5a).
    ///
    /// Only a staged expert-cache engine (option (1), `K > 1` with `device.expert_cache_mib`) can do this: the device
    /// prefix is rebuilt with the new per-layer expert budget and the history is replayed into it, so the sequence
    /// continues exactly as a fresh engine would. The card's free figure picks the budget: `free - reserve`, clamped to
    /// at least one expert and at most all of them. A staged engine refuses when it has no expert cache.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] for an engine that is not staged with an expert cache; the build errors of the rebuild.
    pub fn resize_expert_cache(
        &mut self,
        gpu: &Gpu,
        reserve_mib: u64,
    ) -> Result<ExpertCacheStatus, EngineError> {
        if !self.expert_cache || !self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
            return Err(EngineError::Gpu(GpuError::Unsupported(
                "VRAM needs an expert-cache engine (ADR 0018 option 1: K > 1 with device.expert_cache_mib)".into(),
            )));
        }
        let expert_bytes = self.last_layer_expert_bytes().max(1);
        let free =
            free_vram_from(std::path::Path::new("/"), &gpu.info().device_pci_bus_id).unwrap_or(0);
        let reserve = reserve_mib * (1 << 20);
        // the budget is what is free beyond the reserve, in whole experts
        let budget = free.saturating_sub(reserve);
        let slots = (budget / expert_bytes).max(1) as usize;
        let spec = Spec::from_set(self.set)?;
        let n_expert = spec.moe_shape(self.kv_capacity).n_expert;
        let slots = slots.min(n_expert);
        let cache_bytes = slots as u64 * expert_bytes;

        // rebuild the staged prefix with the new residency and replay the live sequence into it
        let ids: Vec<u32> = (0..slots as u32).collect();
        let tables: Vec<ExpertResidency> = (0..self.k)
            .map(|_| residency_for_layer(n_expert, &ids))
            .collect();
        self.rebuild_staged(gpu, &spec, tables)?;
        self.expert_resident = (0..self.k).map(|_| ids.clone()).collect();
        self.expert_cache_bytes = Some(cache_bytes);
        let free_after =
            free_vram_from(std::path::Path::new("/"), &gpu.info().device_pci_bus_id).unwrap_or(0);
        Ok(ExpertCacheStatus {
            reserve_mib,
            expert_slots: slots,
            expert_slots_full: n_expert,
            expert_cache_mib: cache_bytes >> 20,
            expert_cache_full_mib: self.expert_cache_full_bytes >> 20,
            vram_free_mib: free_after >> 20,
            prompt_chunk: self.kv_capacity,
        })
    }

    /// Swaps hot **non-resident** experts in for cold **resident** ones on every split device layer, at most
    /// `max_swaps` swaps per layer, using the routing counts gathered since the load (S08-R013, ADR 0018 slice 5b).
    ///
    /// The swap is the resize path: the staged prefix is rebuilt with the new per-layer tables and the history is
    /// replayed, so the sequence continues on the new placement (S08-R010). A layer with no count yet, or whose hot
    /// non-resident expert is no hotter than its coldest resident one, keeps its table.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] for an engine that is not staged with an expert cache; the rebuild errors.
    pub fn adapt_expert_tier(
        &mut self,
        gpu: &Gpu,
        max_swaps: usize,
    ) -> Result<AdaptReport, EngineError> {
        if !self.expert_cache || !self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
            return Err(EngineError::Gpu(GpuError::Unsupported(
                "the adaptive tier needs an expert-cache engine (ADR 0018 option 1)".into(),
            )));
        }
        let spec = Spec::from_set(self.set)?;
        let n_expert = spec.moe_shape(self.kv_capacity).n_expert;
        let mut swaps = Vec::new();
        let mut tables = Vec::with_capacity(self.k);
        for layer in 0..self.k {
            let counts = self.expert_counts.get(layer).cloned().unwrap_or_default();
            let mut resident = self.expert_resident.get(layer).cloned().unwrap_or_default();
            for _ in 0..max_swaps {
                let hot = (0..n_expert)
                    .filter(|e| !resident.contains(&(*e as u32)))
                    .max_by_key(|&e| counts.get(e).copied().unwrap_or(0));
                let cold = resident
                    .iter()
                    .copied()
                    .min_by_key(|&e| counts.get(e as usize).copied().unwrap_or(0));
                let (Some(hot), Some(cold)) = (hot, cold) else {
                    break;
                };
                let hot_n = counts.get(hot).copied().unwrap_or(0);
                let cold_n = counts.get(cold as usize).copied().unwrap_or(0);
                if hot_n <= cold_n {
                    break;
                }
                let at = resident.iter().position(|&e| e == cold).unwrap_or(0);
                resident[at] = hot as u32;
                swaps.push((layer, hot as u32, cold));
            }
            tables.push(residency_for_layer(n_expert, &resident));
            if let Some(slot) = self.expert_resident.get_mut(layer) {
                *slot = resident;
            }
        }
        if !swaps.is_empty() {
            self.rebuild_staged(gpu, &spec, tables)?;
        }
        Ok(AdaptReport {
            swaps,
            resident: self.expert_resident.iter().map(Vec::len).collect(),
        })
    }

    /// The routing counts per device layer since the engine was built (S08-R013): `[layer][expert]`, empty without an
    /// expert cache (`expert_counts` is only kept for a staged engine with a residency).
    #[must_use]
    pub fn expert_counts(&self) -> Vec<Vec<u64>> {
        self.expert_counts.clone()
    }

    /// Adds routing counts carried from an earlier build of the same model (the server's unload and reload keep one
    /// learned tier). Ignored unless the shape matches this engine's counts.
    pub fn seed_expert_counts(&mut self, counts: &[Vec<u64>]) {
        let same = counts.len() == self.expert_counts.len()
            && counts
                .iter()
                .zip(&self.expert_counts)
                .all(|(a, b)| a.len() == b.len());
        if !same {
            return;
        }
        for (mine, carried) in self.expert_counts.iter_mut().zip(counts) {
            for (m, c) in mine.iter_mut().zip(carried) {
                *m += c;
            }
        }
    }

    /// Saves the routing counts as a `strata_engine::expert_plan::Profile` file (`expert_profile_save`, S08-R013).
    ///
    /// # Errors
    /// The write error, or [`GpuError::Unsupported`] when the engine has no expert cache.
    pub fn expert_profile_save(&self, path: &std::path::Path) -> Result<(), EngineError> {
        if self.expert_counts.is_empty() {
            return Err(EngineError::Gpu(GpuError::Unsupported(
                "no expert profile: the engine has no expert cache".into(),
            )));
        }
        let n_expert = self.expert_counts[0].len();
        let slots: u32 = self.expert_resident.iter().map(|v| v.len() as u32).sum();
        let flat: Vec<u64> = self.expert_counts.iter().flatten().copied().collect();
        let profile = strata_engine::expert_plan::Profile::from_counts(
            self.k as u32,
            n_expert as u32,
            slots,
            &flat,
        );
        // atomic (S08-R013): a kill mid-write leaves the previous profile, never a torn one
        strata_engine::expert_plan::write_atomic(path, &profile.to_bytes()).map_err(|e| {
            EngineError::Gpu(GpuError::Unsupported(format!(
                "writing the expert profile: {e}"
            )))
        })
    }

    /// Rebuilds the staged prefix with the given per-layer tables and replays the live sequence (the resize path).
    fn rebuild_staged(
        &mut self,
        gpu: &Gpu,
        spec: &Spec<'_>,
        tables: Vec<ExpertResidency>,
    ) -> Result<(), EngineError> {
        let history = std::mem::take(&mut self.history);
        // a failed build leaves the old device and its sequence in place: the history goes back with them
        let stacks =
            match build_staged_device(gpu, spec, self.kv_capacity, self.k, Some(tables), None) {
                Ok(stacks) => stacks,
                Err(e) => {
                    self.history = history;
                    return Err(e);
                }
            };
        self.device = Some(DeviceStacks::Staged(stacks));
        self.pos = 0;
        if let Some(t) = &mut self.tail {
            t.state = t.model.new_state();
        }
        for &token in &history {
            self.run(gpu, token)?;
            self.history.push(token);
        }
        Ok(())
    }

    /// Experts of one MoE layer of this model (the fixture check and the engine tests).
    #[must_use]
    pub fn n_expert(&self) -> usize {
        Spec::from_set(self.set)
            .map(|s| s.moe_shape(self.kv_capacity).n_expert)
            .unwrap_or(0)
    }

    /// Whether the device prefix is the staged expert-cache shape (ADR 0018 option (1)), which has no window head.
    #[must_use]
    pub fn staged_expert_cache(&self) -> bool {
        self.device.as_ref().is_some_and(DeviceStacks::is_staged)
    }

    /// Whether the last device layer carries an expert residency (ADR 0018 slice 4).
    #[must_use]
    pub fn expert_cache_active(&self) -> bool {
        self.expert_cache
    }

    /// Bytes of one expert of the last device layer (gate, up and down), for a caller sizing an expert cache.
    #[must_use]
    pub fn last_layer_expert_bytes(&self) -> u64 {
        let Ok(spec) = Spec::from_set(self.set) else {
            return 0;
        };
        if self.k == 0 {
            return 0;
        }
        let shape = spec.moe_shape(self.kv_capacity);
        let (e, f) = (shape.layer.n_embd, shape.layer.ffn);
        let kinds = spec.layers[self.k - 1].expert_kinds;
        let one = |rows: usize, cols: usize, kind: WeightKind| {
            (rows * (cols / kind.block()) * kind.block_bytes()) as u64
        };
        one(f, e, kinds[0]) + one(f, e, kinds[1]) + one(e, f, kinds[2])
    }

    /// Weight bytes the device stack actually holds (with a residency, the resident expert stacks only).
    #[must_use]
    pub fn device_expert_bytes(&self) -> u64 {
        self.device.as_ref().map_or(0, DeviceStacks::weight_bytes)
    }

    fn run(&mut self, gpu: &Gpu, token: u32) -> Result<(u32, Vec<f32>), EngineError> {
        if self.device.as_ref().is_some_and(DeviceStacks::is_staged) {
            // ADR 0018 option (1): one stack per layer, each completed on the host before the next reads its residual
            let Some(tail) = self.tail.as_mut() else {
                return Err(EngineError::Gpu(GpuError::Unsupported(
                    "a staged expert-cache engine needs a CPU tail".into(),
                )));
            };
            let Some(DeviceStacks::Staged(stacks)) = self.device.as_mut() else {
                unreachable!("checked above")
            };
            let mut hidden = Vec::new();
            let t_dev = std::time::Instant::now();
            for (i, st) in stacks.iter_mut().enumerate() {
                let host = tail.model.routed_moe(i);
                let out = if i == 0 {
                    st.forward_prefix_with_host(gpu, token, host.as_ref())?
                } else {
                    st.forward_residual_with_host(gpu, &hidden, host.as_ref())?
                };
                if let Some(u) = out.expert {
                    add_expert_use(
                        &mut self.expert_use,
                        u,
                        self.expert_layer_bytes.get(i).copied().unwrap_or(0),
                    );
                }
                // S08-R013: count this layer's routed experts for the adaptive tier
                if let Some(ids) = out.routes.first()
                    && let Some(counts) = self.expert_counts.get_mut(i)
                {
                    for &e in ids {
                        if let Some(c) = counts.get_mut(e as usize) {
                            *c += 1;
                        }
                    }
                }
                hidden = out.hidden;
            }
            if hidden.len() != self.n_embd {
                return Err(EngineError::Gpu(GpuError::Shape(format!(
                    "residual has {} values, want {}",
                    hidden.len(),
                    self.n_embd
                ))));
            }
            let t_cpu = std::time::Instant::now();
            let pos = tail.state.pos;
            let x = tail
                .model
                .forward_layers(&mut tail.state, hidden, self.k..self.n, pos)
                .map_err(EngineError::Cpu)?;
            let t_head = std::time::Instant::now();
            let logits = tail.model.head(&x).map_err(EngineError::Cpu)?;
            self.phase_ns[1] += (t_cpu - t_dev).as_nanos() as u64;
            self.phase_ns[2] += (t_head - t_cpu).as_nanos() as u64;
            self.phase_ns[3] += t_head.elapsed().as_nanos() as u64;
            tail.state.pos += 1;
            self.pos += 1;
            crate::gpu::finite_logits(&logits)?;
            return Ok((greedy(&logits), logits));
        }
        match (self.device.as_mut(), self.tail.as_mut()) {
            (Some(dev), None) => {
                let Some(dev) = dev.single_mut() else {
                    return Err(EngineError::Gpu(GpuError::Unsupported(
                        "a staged expert-cache engine needs a CPU tail".into(),
                    )));
                };
                let t = std::time::Instant::now();
                let out = dev.forward_token(gpu, token)?;
                let logits = dev.logits_host(gpu)?;
                self.phase_ns[1] += t.elapsed().as_nanos() as u64;
                self.pos += 1;
                Ok((out.token, logits))
            }
            (device, Some(tail)) => {
                // ADR 0018 slice 4: the last device layer's missing experts are completed on the host from the same
                // CPU model's routed set, and merged into the residual the stack returns.
                let host = if self.expert_cache {
                    tail.model.routed_moe(self.k.saturating_sub(1))
                } else {
                    None
                };
                let host = host.as_ref();
                let t0 = std::time::Instant::now();
                let on_device = device.is_some();
                let x = match device {
                    Some(dev) => match dev.single_mut() {
                        Some(s) => {
                            let out = s.forward_prefix_with_host(gpu, token, host)?;
                            if let Some(u) = out.expert {
                                let bytes = self.expert_layer_bytes.get(self.k - 1).copied();
                                add_expert_use(&mut self.expert_use, u, bytes.unwrap_or(0));
                            }
                            out.hidden
                        }
                        None => unreachable!("staged is handled above"),
                    },
                    None => tail.model.embed(token).map_err(EngineError::Cpu)?,
                };
                if x.len() != self.n_embd {
                    return Err(EngineError::Gpu(GpuError::Shape(format!(
                        "residual has {} values, want {}",
                        x.len(),
                        self.n_embd
                    ))));
                }
                let t1 = std::time::Instant::now();
                let pos = tail.state.pos;
                let x = tail
                    .model
                    .forward_layers(&mut tail.state, x, self.k..self.n, pos)
                    .map_err(EngineError::Cpu)?;
                let t2 = std::time::Instant::now();
                let logits = tail.model.head(&x).map_err(EngineError::Cpu)?;
                self.phase_ns[usize::from(on_device)] += (t1 - t0).as_nanos() as u64;
                self.phase_ns[2] += (t2 - t1).as_nanos() as u64;
                self.phase_ns[3] += t2.elapsed().as_nanos() as u64;
                tail.state.pos += 1;
                self.pos += 1;
                crate::gpu::finite_logits(&logits)?;
                Ok((greedy(&logits), logits))
            }
            (None, None) => Err(EngineError::Gpu(GpuError::Unsupported(
                "a hybrid engine has a device or a CPU tail".into(),
            ))),
        }
    }
}

/// A slot file error as an engine error: a foreign or damaged file, or a state of the wrong shape, is
/// [`GpuError::Unsupported`] (S19-R103); the caller maps it to a refusal.
pub(crate) fn slot_error(e: strata_engine::slotfile::SlotError) -> EngineError {
    EngineError::Gpu(GpuError::Unsupported(e.to_string()))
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
