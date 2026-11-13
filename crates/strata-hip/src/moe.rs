//! The attention-only MoE architectures on the HIP device: `qwen3moe`, `qwen2moe` and `mixtral` (spec S11-R013,
//! ADRs 0009 and 0019).
//!
//! The tensors are uploaded once; a token's graph is the CPU engine's with the same arithmetic orders: exact
//! F32/F16/BF16/Q8_0 matvecs, the CPU's RMS norm and RoPE, GQA decode attention, router softmax and top-k, and SwiGLU
//! experts. Quantised kinds other than Q8_0 use the vendored `native_mmvq` kernels (Q8_1 activations), so they are
//! tolerance-bounded rather than bit-identical; Q8_0 and the f32 kinds are the exact path.
//!
//! One graph serves the three families, with these differences: `qwen3moe` has QK norm (one fused norm-and-rotate
//! kernel) and renormalised top-k weights; `qwen2moe` has QKV biases, a shared expert with a `silu(z)/z` gate and
//! unnormalised top-k weights; `mixtral` uses NORM (adjacent-pair) RoPE, optional QKV biases and renormalised weights.
//! The families without QK norm use a rotate-only kernel. The layer split, budget plan, host embedding rows and CPU
//! tail are common. The expert-bucketed chunk path (`bucket_ok`) runs for `qwen3moe` only: it was built and measured
//! there, and the other two families have not been run through it.

use std::ops::Range;

use strata_engine::arch::Arch;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::dense_seq::Kv;
use crate::expert_place;
use crate::mat::{CHUNK_ROWS, ChunkDims, ChunkWork, Mat, f32_vec, model_error, silu_mul_rows};
use crate::shared_impl::{
    expert_slots_fn, forward_fn, prefill_moe_fn, session_state_methods, take_expert_stats_fn,
    take_route_counts_fn,
};
use crate::{
    Buffer, ExpertCount, ExpertStats, Hip, HipError, RouteCounts, f32_buffer, f32_buffer_of,
};

/// The three architectures this module runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeFamily {
    /// `qwen3moe`: QK norm, renormalised routing, NEOX rope, tied head when `output.weight` is absent.
    Qwen3,
    /// `qwen2moe`: QKV biases, shared expert, unnormalised routing, NEOX rope.
    Qwen2,
    /// `mixtral` (the `llama` architecture with experts): optional QKV biases, renormalised routing, NORM rope, tied head
    /// when `output.weight` is absent.
    Mixtral,
}

impl MoeFamily {
    /// The family of `arch`, or `None` when another module owns it.
    #[must_use]
    pub fn from_arch(arch: Arch) -> Option<Self> {
        match arch {
            Arch::Qwen3Moe | Arch::Qwen3 => Some(Self::Qwen3),
            Arch::Qwen2Moe => Some(Self::Qwen2),
            Arch::Mixtral => Some(Self::Mixtral),
            _ => None,
        }
    }

    /// The name the reports use.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3moe",
            Self::Qwen2 => "qwen2moe",
            Self::Mixtral => "mixtral",
        }
    }
}

/// The common hyperparameters of the three families.
#[derive(Debug, Clone, Copy)]
pub struct MoeHp {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_head_kv: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// Experts per layer.
    pub n_expert: usize,
    /// Experts per token.
    pub n_expert_used: usize,
    /// Routed expert width.
    pub n_ff: usize,
    /// Shared expert width (`qwen2moe` only; 0 for the others).
    pub n_ff_shared: usize,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// Whether the weights are renormalised to sum one (qwen3moe, mixtral) or used as the softmax probabilities
    /// (qwen2moe).
    pub norm_topk: bool,
    /// A dense model (`qwen3`): one always-selected "expert" per layer, the plain `ffn_gate`/`ffn_up`/`ffn_down` tensors
    /// and a zero router (S17-R008, queue item Q1b). `n_expert` and `n_expert_used` are 1 and `n_ff` is the dense width.
    pub dense: bool,
}

/// The CPU reference behind the loader and the tail.
pub enum CpuMoe<'a> {
    /// `qwen3moe`.
    Qwen3(Qwen3Moe<'a>),
    /// `qwen2moe`.
    Qwen2(Qwen2Moe<'a>),
    /// `mixtral`.
    Mixtral(Mixtral<'a>),
}

impl<'a> CpuMoe<'a> {
    fn family(&self) -> MoeFamily {
        match self {
            Self::Qwen3(_) => MoeFamily::Qwen3,
            Self::Qwen2(_) => MoeFamily::Qwen2,
            Self::Mixtral(_) => MoeFamily::Mixtral,
        }
    }

    /// The common hyperparameters of the loaded model.
    pub fn hp(&self) -> MoeHp {
        match self {
            Self::Qwen3(m) => {
                let dense = m.hp.n_expert == 0;
                MoeHp {
                    n_layer: m.hp.n_layer,
                    n_embd: m.hp.n_embd,
                    n_head: m.hp.n_head,
                    n_head_kv: m.hp.n_head_kv,
                    head_dim: m.hp.head_dim,
                    n_expert: if dense { 1 } else { m.hp.n_expert },
                    n_expert_used: if dense { 1 } else { m.hp.n_expert_used },
                    n_ff: if dense { m.hp.n_ff } else { m.hp.n_ff_exp },
                    n_ff_shared: 0,
                    n_vocab: m.hp.n_vocab,
                    eps: m.hp.eps,
                    norm_topk: true,
                    dense,
                }
            }
            Self::Qwen2(m) => MoeHp {
                n_layer: m.hp.n_layer,
                n_embd: m.hp.n_embd,
                n_head: m.hp.n_head,
                n_head_kv: m.hp.n_head_kv,
                head_dim: m.hp.head_dim,
                n_expert: m.hp.n_expert,
                n_expert_used: m.hp.n_expert_used,
                n_ff: m.hp.n_ff_exp,
                n_ff_shared: m.hp.n_ff_shexp,
                n_vocab: m.hp.n_vocab,
                eps: m.hp.eps,
                norm_topk: false,
                dense: false,
            },
            Self::Mixtral(m) => MoeHp {
                n_layer: m.hp.n_layer,
                n_embd: m.hp.n_embd,
                n_head: m.hp.n_head,
                n_head_kv: m.hp.n_head_kv,
                head_dim: m.hp.head_dim,
                n_expert: m.hp.n_expert,
                n_expert_used: m.hp.n_expert_used,
                n_ff: m.hp.n_ff,
                n_ff_shared: 0,
                n_vocab: m.hp.n_vocab,
                eps: m.hp.eps,
                norm_topk: true,
                dense: false,
            },
        }
    }

    /// Replaces the file's RoPE scaling (the flags resolved against it).
    pub fn set_rope_scaling(
        &mut self,
        scaling: strata_engine::rope::RopeScaling,
    ) -> Result<(), ModelError> {
        match self {
            Self::Qwen3(m) => m.set_rope_scaling(scaling),
            Self::Qwen2(m) => m.set_rope_scaling(scaling),
            Self::Mixtral(m) => m.set_rope_scaling(scaling),
        }
    }

    /// A fresh CPU reference sequence state with the given KV storage format.
    pub fn new_state_with(&self, kv: strata_engine::attention::KvFormat) -> SeqState {
        match self {
            Self::Qwen3(m) => m.new_state_with(kv),
            Self::Qwen2(m) => m.new_state_with(kv),
            Self::Mixtral(m) => m.new_state_with(kv),
        }
    }

    /// A fresh CPU reference sequence state.
    pub fn new_state(&self) -> SeqState {
        match self {
            Self::Qwen3(m) => m.new_state(),
            Self::Qwen2(m) => m.new_state(),
            Self::Mixtral(m) => m.new_state(),
        }
    }

    /// Runs one token through the CPU reference.
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen3(m) => m.forward(st, token),
            Self::Qwen2(m) => m.forward(st, token),
            Self::Mixtral(m) => m.forward(st, token),
        }
    }

    /// Runs a layer range on the CPU reference (the tail of the split).
    pub fn forward_layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen3(m) => m.forward_layers(st, hidden, layers, pos),
            Self::Qwen2(m) => m.forward_layers(st, hidden, layers, pos),
            Self::Mixtral(m) => m.forward_layers(st, hidden, layers, pos),
        }
    }

    /// The CPU reference output norm and head.
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen3(m) => m.head(hidden),
            Self::Qwen2(m) => m.head(hidden),
            Self::Mixtral(m) => m.head(hidden),
        }
    }

    fn rope_scaling(&self) -> strata_engine::rope::RopeScaling {
        match self {
            Self::Qwen3(m) => m.rope_scaling(),
            Self::Qwen2(m) => m.rope_scaling(),
            Self::Mixtral(m) => m.rope_scaling(),
        }
    }
}

/// Loads the CPU reference of `family`.
///
/// # Errors
/// [`HipError::Invalid`] for the other architecture or a loader error.
pub fn cpu_model<'a>(set: &'a GgufSet, family: MoeFamily) -> Result<CpuMoe<'a>, HipError> {
    match family {
        MoeFamily::Qwen3 => Qwen3Moe::load(set).map(CpuMoe::Qwen3).map_err(model_error),
        MoeFamily::Qwen2 => Qwen2Moe::load(set).map(CpuMoe::Qwen2).map_err(model_error),
        MoeFamily::Mixtral => Mixtral::load(set).map(CpuMoe::Mixtral).map_err(model_error),
    }
}

/// The number of leading layers whose weights fit `budget` bytes (the device embedding table, the output head when
/// present, the per-layer KV and a 64 MiB scratch allowance included). Returns `n_layer` when the whole model fits; at
/// least one layer, or an error when even one does not. A layer's weights are every tensor named `blk.<n>.*`.
///
/// # Errors
/// [`HipError::Unsupported`] when the first layer alone is over the budget.
pub fn plan_split(
    set: &GgufSet,
    context: usize,
    budget: u64,
    family: MoeFamily,
) -> Result<usize, HipError> {
    let cpu = cpu_model(set, family)?;
    let hp = cpu.hp();
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    let bytes = |name: &str| -> u64 {
        set.tensor_info(name).map_or(0, |i| {
            (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
        })
    };
    let kv = (context * hp.n_head_kv * hp.head_dim * 4 * 2) as u64;
    let base = bytes("token_embd.weight")
        + bytes("output_norm.weight")
        + bytes("output.weight")
        + 64 * 1024 * 1024;
    let mut used = base;
    for il in 0..hp.n_layer {
        let prefix = format!("blk.{il}.");
        let mut layer = kv;
        for name in set.tensor_names().filter(|n| n.starts_with(&prefix)) {
            layer += bytes(name);
        }
        if used + layer > budget {
            if il == 0 {
                return Err(HipError::Unsupported(format!(
                    "one {} layer needs {layer} bytes and the HIP budget is {budget}",
                    family.name()
                )));
            }
            return Ok(il);
        }
        used += layer;
    }
    Ok(hp.n_layer)
}

/// The shared expert of one `qwen2moe` layer.
struct Shared {
    gate: Mat,
    up: Mat,
    down: Mat,
    /// The scalar gate projection (`ffn_gate_inp_shexp`), one row of `n_embd`.
    gate_inp: Mat,
}

/// One layer's device tensors.
struct Layer {
    attn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    /// The Q and K norm gains of `qwen3moe` (`head_dim` values each); `None` for the families without QK norm.
    qk_norm: Option<(Buffer, Buffer)>,
    bq: Option<Buffer>,
    bk: Option<Buffer>,
    bv: Option<Buffer>,
    ffn_norm: Buffer,
    router: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    shared: Option<Shared>,
}

/// Reusable activation buffers.
struct Work {
    token: Buffer,
    x: Buffer,
    cur: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    att: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    scores: Buffer,
    scalar: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

/// The shapes the buffers are sized for.
struct Shape {
    e: usize,
    hd: usize,
    n_head: usize,
    nkv: usize,
    qdim: usize,
    kvdim: usize,
    ff: usize,
    experts: usize,
    used: usize,
    vocab: usize,
    context: usize,
    /// The widest input any matvec quantises (the activation scratch size).
    q8_n: usize,
}

impl Work {
    fn new(hip: &Hip, w: &Shape) -> Result<Self, HipError> {
        let f = |n: usize| f32_buffer(hip, n);
        Ok(Self {
            token: hip.alloc(4)?,
            x: f(w.e)?,
            cur: f(w.e)?,
            qraw: f(w.qdim)?,
            kraw: f(w.kvdim)?,
            vraw: f(w.kvdim)?,
            q: f(w.qdim)?,
            k: f(w.kvdim)?,
            att: f(w.qdim)?,
            mixed: f(w.e)?,
            ffn: f(w.e)?,
            tmp: f(w.e)?,
            gate: f(w.ff)?,
            up: f(w.ff)?,
            logits: f(w.vocab)?,
            probs: f(w.experts)?,
            ids: hip.alloc(w.used * 4)?,
            wts: hip.alloc(w.used * 4)?,
            scores: f(w.context * w.n_head)?,
            scalar: f(1)?,
            q8d: hip.alloc(w.q8_n.div_ceil(32) * 2)?,
            q8s: hip.alloc(w.q8_n.div_ceil(32) * 32)?,
        })
    }
}

/// A `qwen3moe`, `qwen2moe` or `mixtral` model bound to the HIP device: the first `split` layers on the device, the rest
/// and the head on the CPU when `split < n_layer`, with one sequence state. `split == n_layer` is the whole model on
/// the device.
pub struct HipMoe<'a> {
    cpu: CpuMoe<'a>,
    cpu_state: SeqState,
    /// Nanoseconds the per-token step spent in `[embed, device, CPU layers, head]` since the last
    /// [`take_phase_secs`](Self::take_phase_secs) (S23-R010); read-only profiling, no numeric effect.
    phase_ns: [u64; 4],
    hip: Hip,
    context: usize,
    split: usize,
    theta_scale: f32,
    norm_rope: bool,
    tok_embd: Mat,
    /// The host row bytes when the embedding kind has no device gather (dequantised per token, one row).
    embed_host: Option<&'a [u8]>,
    output_norm: Option<Buffer>,
    output: Option<Mat>,
    layers: Vec<Layer>,
    kv: Vec<Kv>,
    work: Work,
    /// Routed-expert bytes in pinned host memory (expert offload), 0 when every expert is resident.
    offloaded: u64,
    /// The routed-expert counts of the expert offload (S23-R018); counts nothing without an expert budget.
    experts: ExpertCount,
    /// The device routed-expert counters (S08-R013); `None` unless counting is on.
    routes: Option<RouteCounts>,
    /// The per-expert placement's accounting (ADR 0021 D9); `None` for the per-tensor placement.
    placed: Option<expert_place::Account>,
    /// Buffers of the token-batched path; `None` when some matrix has no exact kernel (the one-token path runs).
    chunk: Option<ChunkWork>,
    /// `-inf` sink logits for the fast sink-softmax attention of prompt chunks (a plain causal softmax; ADR 0034): fast mode, an f32
    /// unwindowed cache and a head size dividing 256.
    neg_sinks: Option<Buffer>,
    shape: Shape,
    hp: MoeHp,
    pos: usize,
}

impl<'a> HipMoe<'a> {
    /// Loads every layer onto `hip` (the whole-model slice).
    ///
    /// # Errors
    /// As [`Self::load_split`].
    pub fn load(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        family: MoeFamily,
    ) -> Result<Self, HipError> {
        let n = cpu_model(set, family)?.hp().n_layer;
        Self::load_split(hip, set, context, n, family)
    }

    /// Loads every layer onto the device with at most `expert_vram_bytes` of routed-expert weights in video memory: the
    /// experts of the first layers stay resident, the rest sit in pinned host memory and are read over the bus by the
    /// same kernels (expert offload; the attention, router and head weights are always resident). The token-batched
    /// path runs the whole model, so there is no CPU tail.
    ///
    /// # Errors
    /// As [`Self::load_split`]; [`HipError::Unsupported`] when a matrix has no exact kernel (the offload needs the
    /// device-side routing).
    pub fn load_offload(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        expert_vram_bytes: u64,
        family: MoeFamily,
    ) -> Result<Self, HipError> {
        let n = cpu_model(set, family)?.hp().n_layer;
        hip.set_expert_vram_budget(expert_vram_bytes);
        Self::load_split(hip, set, context, n, family)
    }

    /// Loads the first `split` layers onto `hip`; when `split < n_layer` the rest and the head run on the CPU. The
    /// device still holds the embedding table (a tied head's matvec and, where supported, the gather).
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a weight kind without a kernel or a split outside `1..=n_layer`; [`HipError::Invalid`]
    /// for a shape mismatch.
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        split: usize,
        family: MoeFamily,
    ) -> Result<Self, HipError> {
        let mut cpu = cpu_model(set, family)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = cpu.hp();
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if split == 0 || split > hp.n_layer {
            return Err(HipError::Invalid(format!(
                "split {split} outside 1..={}",
                hp.n_layer
            )));
        }
        let theta_scale = (scaling.freq_base as f32).powf(-2.0 / hp.head_dim as f32);
        let (e, hd, nh, nkv, ne, nff, nsh, nv) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_expert,
            hp.n_ff,
            hp.n_ff_shared,
            hp.n_vocab,
        );
        let ff = nff.max(nsh);
        let shape = Shape {
            e,
            hd,
            n_head: nh,
            nkv,
            qdim: nh * hd,
            kvdim: nkv * hd,
            ff,
            experts: ne,
            used: hp.n_expert_used,
            vocab: nv,
            context,
            q8_n: e.max(ff).max(nh * hd).max(nkv * hd),
        };
        let tok_embd = Mat::load(&hip, set, "token_embd.weight", e, nv, 1)?;
        let embed_host = if matches!(
            tok_embd.kind,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0
        ) {
            None
        } else {
            Some(
                set.tensor_data("token_embd.weight")
                    .map_err(|e| HipError::Invalid(format!("token_embd.weight: {e}")))?,
            )
        };
        // the head and the final norm live on the device only when every layer does
        let (output_norm, output) = if split == hp.n_layer {
            let norm = f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?;
            let output = if set.tensor_info("output.weight").is_some() {
                Some(Mat::load(&hip, set, "output.weight", e, nv, 1)?)
            } else if family == MoeFamily::Qwen2 {
                return Err(HipError::Invalid(
                    "qwen2moe requires output.weight (no tied fallback)".into(),
                ));
            } else {
                None
            };
            (Some(norm), output)
        } else {
            (None, None)
        };
        if hp.dense && (hip.expert_offload_set() || hip.expert_profile().is_some()) {
            return Err(HipError::Unsupported(
                "a dense model has no routed experts: expert offload and per-expert placement do not apply".into(),
            ));
        }
        // ADR 0021 stage 2: with a profile, the device layers' experts are placed one by one (None: as before)
        let device: Vec<bool> = (0..hp.n_layer).map(|il| il < split).collect();
        let (layers, planned) = expert_place::load_placed(&hip, set, &device, ne, |planned| {
            let mut layers = Vec::with_capacity(split);
            for il in 0..split {
                let t = |s: &str| format!("blk.{il}.{s}");
                // `qwen3moe` has no QKV biases (the CPU engine reads none)
                let bias = |name: &str, n: usize| -> Result<Option<Buffer>, HipError> {
                    if family != MoeFamily::Qwen3 && set.tensor_info(name).is_some() {
                        Ok(Some(f32_buffer_of(&hip, &f32_vec(set, name, n)?)?))
                    } else {
                        Ok(None)
                    }
                };
                let shared = if family == MoeFamily::Qwen2 {
                    Some(Shared {
                        gate: Mat::load(&hip, set, &t("ffn_gate_shexp.weight"), e, nsh, 1)?,
                        up: Mat::load(&hip, set, &t("ffn_up_shexp.weight"), e, nsh, 1)?,
                        down: Mat::load(&hip, set, &t("ffn_down_shexp.weight"), nsh, e, 1)?,
                        gate_inp: Mat::load(&hip, set, &t("ffn_gate_inp_shexp.weight"), e, 1, 1)?,
                    })
                } else {
                    None
                };
                let qk_norm = if family == MoeFamily::Qwen3 {
                    Some((
                        f32_buffer_of(&hip, &f32_vec(set, &t("attn_q_norm.weight"), hd)?)?,
                        f32_buffer_of(&hip, &f32_vec(set, &t("attn_k_norm.weight"), hd)?)?,
                    ))
                } else {
                    None
                };
                layers.push(Layer {
                    attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                    q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                    k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                    v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                    o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                    qk_norm,
                    bq: bias(&t("attn_q.bias"), nh * hd)?,
                    bk: bias(&t("attn_k.bias"), nkv * hd)?,
                    bv: bias(&t("attn_v.bias"), nkv * hd)?,
                    ffn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("ffn_norm.weight"), e)?)?,
                    router: if hp.dense {
                        Mat::zeros_f32(&hip, e, ne)?
                    } else {
                        Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?
                    },
                    gate: if hp.dense {
                        Mat::load(&hip, set, &t("ffn_gate.weight"), e, nff, 1)?
                    } else {
                        Mat::load_routed(
                            &hip,
                            set,
                            planned,
                            &t("ffn_gate_exps.weight"),
                            e,
                            nff,
                            ne,
                            il,
                            0,
                        )?
                    },
                    up: if hp.dense {
                        Mat::load(&hip, set, &t("ffn_up.weight"), e, nff, 1)?
                    } else {
                        Mat::load_routed(
                            &hip,
                            set,
                            planned,
                            &t("ffn_up_exps.weight"),
                            e,
                            nff,
                            ne,
                            il,
                            1,
                        )?
                    },
                    down: if hp.dense {
                        Mat::load(&hip, set, &t("ffn_down.weight"), nff, e, 1)?
                    } else {
                        Mat::load_routed(
                            &hip,
                            set,
                            planned,
                            &t("ffn_down_exps.weight"),
                            nff,
                            e,
                            ne,
                            il,
                            2,
                        )?
                    },
                    shared,
                });
            }
            Ok(layers)
        })?;
        let mut kv = Vec::with_capacity(split);
        for _ in 0..split {
            kv.push(Kv::new(&hip, context, shape.nkv, shape.hd)?);
        }
        let work = Work::new(&hip, &shape)?;
        // the token-batched path needs an exact kernel for every matrix it touches
        let exact = tok_embd.exact()
            && output.as_ref().is_none_or(Mat::exact)
            && layers.iter().all(|l| {
                [&l.q, &l.k, &l.v, &l.o, &l.router, &l.gate, &l.up, &l.down]
                    .iter()
                    .all(|m| m.exact())
                    && l.shared.as_ref().is_none_or(|sh| {
                        [&sh.gate, &sh.up, &sh.down, &sh.gate_inp]
                            .iter()
                            .all(|m| m.exact())
                    })
            });
        // ADR 0034: big prompt chunks of a MoE model run the routed experts as grouped tiles; every device layer must qualify
        let grouped = !hp.dense
            && exact
            && hip.chunk_rows() > CHUNK_ROWS
            && hip.kv_window().is_none()
            && layers.iter().all(|l| {
                [&l.gate, &l.up, &l.down].iter().all(|m| m.grouped_ok())
                    && [&l.q, &l.k, &l.v, &l.o, &l.router]
                        .iter()
                        .all(|m| m.fast_rows_ok())
                    && l.shared.as_ref().is_none_or(|sh| {
                        [&sh.gate, &sh.up, &sh.down, &sh.gate_inp]
                            .iter()
                            .all(|m| m.fast_rows_ok())
                    })
            });
        let offloaded = hip.offloaded_expert_bytes();
        // the placement of every device layer's routed experts (S23-R018): fixed at load. A per-expert placement counts
        // its uses on the device instead (ADR 0021 D9), so the per-tensor count stays off for it.
        let mut experts = ExpertCount::new(hip.expert_offload_set() && planned.is_none());
        for l in &layers {
            experts.add_layer(
                shape.used as u64,
                [l.gate.placement(), l.up.placement(), l.down.placement()],
            );
        }
        let placed = planned.as_ref().map(expert_place::Account::new);
        let routes = RouteCounts::new(&hip, hp.n_layer, ne)?;
        let chunk = if exact {
            Some(ChunkWork::new(
                &hip,
                &ChunkDims {
                    e: shape.e,
                    qdim: shape.qdim,
                    kvdim: shape.kvdim,
                    ff: shape.ff,
                    experts: shape.experts,
                    used: shape.used,
                    n_head: shape.n_head,
                    context: shape.context,
                    q8_n: shape.q8_n,
                    // a dense model batches big prompt chunks through the fp16 GEMM (ADR 0030), and a MoE model whose every matrix
                    // has a fast kernel through the grouped expert launch (ADR 0034); otherwise the routed paths stay at 16
                    rows: if hp.dense || grouped {
                        hip.chunk_rows()
                    } else {
                        CHUNK_ROWS
                    },
                },
            )?)
        } else {
            None
        };
        if hip.kv_window().is_some() && chunk.is_none() {
            return Err(HipError::Unsupported(
                "a KV window needs an exact kernel for every matrix (the token-batched path)"
                    .into(),
            ));
        }
        if hp.dense {
            // the one expert of a dense layer: id 0, weight 1.0, for every row and slot (the router is skipped)
            let ones = |b: &Buffer| vec![1.0f32; b.bytes / 4];
            hip.upload(&work.ids, &vec![0u8; work.ids.bytes])?;
            hip.upload_f32(&work.wts, &ones(&work.wts))?;
            if let Some(c) = &chunk {
                hip.upload(&c.ids, &vec![0u8; c.ids.bytes])?;
                hip.upload_f32(&c.wts, &ones(&c.wts))?;
            }
        }
        let neg_sinks = if hip.fast_matvec()
            && hip.kv_window().is_none()
            && hip.kv_format_codes() == (0, 0)
            && shape.hd.is_multiple_of(4)
            && shape.hd <= 256
            && chunk.is_some()
        {
            Some(f32_buffer_of(&hip, &vec![f32::NEG_INFINITY; shape.n_head])?)
        } else {
            None
        };
        let cpu_state = cpu.new_state_with(hip.kv_format());
        Ok(Self {
            cpu,
            cpu_state,
            hip,
            context,
            phase_ns: [0; 4],
            offloaded,
            experts,
            routes,
            placed,
            split,
            theta_scale,
            norm_rope: family == MoeFamily::Mixtral,
            tok_embd,
            embed_host,
            output_norm,
            output,
            layers,
            kv,
            work,
            chunk,
            neg_sinks,
            shape,
            hp,
            pos: 0,
        })
    }

    /// The architecture.
    #[must_use]
    pub fn family(&self) -> MoeFamily {
        self.cpu.family()
    }

    /// Routed-expert bytes held in pinned host memory (expert offload).
    #[must_use]
    pub fn offloaded_bytes(&self) -> u64 {
        self.offloaded
    }

    /// Whether prompts and tokens take the token-batched device path (every matrix has an exact kernel, and for
    /// `qwen4exp` the whole model is on the device).
    #[must_use]
    pub fn token_batched(&self) -> bool {
        self.chunk.is_some()
    }

    /// The token rows one batched chunk carries (1 without the token-batched path; above 16 only when the grouped expert launch
    /// serves prompt chunks, ADR 0034).
    #[must_use]
    pub fn chunk_capacity(&self) -> usize {
        self.chunk.as_ref().map_or(1, |c| c.cap)
    }

    /// Native (fast mode) matvec launches made on the device so far.
    #[must_use]
    pub fn fast_launches(&self) -> u64 {
        self.hip.fast_launches()
    }

    /// The seconds the per-token step spent in `[embed, layers_device, layers_cpu, head]` since the last call, then zero
    /// (S23-R010). `layers_device` covers the host embedding (when the table is read on the host), the device layers
    /// and, at `K = N`, the device head, each up to a readback; the prompt prefill is not reported by the server's timer.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }

    take_expert_stats_fn! {
    /// The routed-expert counts since the last call, then zero (S23-R018). `None` when the model was loaded without an
    /// expert budget. Counts every token row the device layers route, prompt rows included; no device readback.
    }

    take_route_counts_fn!();

    expert_slots_fn! {
    /// The expert slots of the profile: device layers whose experts are all in video memory, times the experts per
    /// layer. Zero unless counting is on. Under a per-expert placement, the experts placed in video memory.
    #[must_use]
    }

    /// Whether the routed experts of every device layer are eligible for the expert-bucketed path (`qwen3moe`; Q4_K,
    /// Q5_K or Q6_K expert matrices and widths that are multiples of 256; see `bucket_ok`). The path itself runs in
    /// chunks of two or more rows and only when the experts are offloaded (`offloaded_bytes() > 0`): the measured gain
    /// is there, and on VRAM-resident experts it was not (ADR 0019 addendum). Always `false` for the other families.
    #[must_use]
    pub fn expert_bucketed(&self) -> bool {
        let s = &self.shape;
        self.family() == MoeFamily::Qwen3
            && self
                .layers
                .iter()
                .all(|l| [&l.gate, &l.up, &l.down].iter().all(|m| m.bucketable()))
            && s.e.is_multiple_of(256)
            && s.ff.is_multiple_of(256)
            && s.experts <= 256
    }

    /// One expert swap pass, run between requests (ADR 0021 stage 3, D6, D7): plans the swaps for `counts` (the route
    /// counts, layer-major, as [`Self::take_route_counts`] returns them) with at most `max_swaps` per layer, and applies
    /// them to the device placement. The output does not change (D8); the sequence state is untouched.
    ///
    /// # Errors
    /// [`HipError::RequestOpen`] while a request is open on the handle ([`Hip::begin_request`]); [`HipError::Invalid`]
    /// when the model was not placed per expert or the counts do not fit; see `expert_place::swap_pass` for the rest.
    pub fn expert_swap_pass(
        &mut self,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<expert_place::SwapReport, HipError> {
        let mats = self
            .layers
            .iter_mut()
            .enumerate()
            .map(|(l, layer)| (l, [&mut layer.gate, &mut layer.up, &mut layer.down]))
            .collect();
        let report = expert_place::swap_pass(
            &self.hip,
            self.placed.as_mut(),
            self.routes.as_ref(),
            mats,
            counts,
            max_swaps,
        )?;
        self.offloaded = report.offloaded;
        Ok(report)
    }

    /// Frees the coldest device segments, at least `need` bytes (ADR 0021 stage 5, D10 shrink); see
    /// `expert_place::shrink_pass`. Between requests; the output does not change.
    ///
    /// # Errors
    /// As `expert_place::shrink_pass`.
    pub fn expert_shrink_pass(
        &mut self,
        counts: &[u64],
        need: u64,
    ) -> Result<expert_place::ResizeReport, HipError> {
        let mats = self
            .layers
            .iter_mut()
            .enumerate()
            .map(|(l, layer)| (l, [&mut layer.gate, &mut layer.up, &mut layer.down]))
            .collect();
        let report = expert_place::shrink_pass(
            &self.hip,
            self.placed.as_mut(),
            self.routes.as_ref(),
            mats,
            counts,
            need,
        )?;
        self.offloaded = report.offloaded;
        Ok(report)
    }

    /// Adds segments of the hottest non-resident experts within `max_bytes` of video memory (ADR 0021 stage 5, D10
    /// grow); see `expert_place::grow_pass`. Between requests; the output does not change.
    ///
    /// # Errors
    /// As `expert_place::grow_pass`.
    pub fn expert_grow_pass(
        &mut self,
        counts: &[u64],
        max_bytes: u64,
    ) -> Result<expert_place::ResizeReport, HipError> {
        let mats = self
            .layers
            .iter_mut()
            .enumerate()
            .map(|(l, layer)| (l, [&mut layer.gate, &mut layer.up, &mut layer.down]))
            .collect();
        let report = expert_place::grow_pass(
            &self.hip,
            self.placed.as_mut(),
            self.routes.as_ref(),
            mats,
            counts,
            max_bytes,
        )?;
        self.offloaded = report.offloaded;
        Ok(report)
    }

    /// The number of layers on the device.
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.split
    }

    /// The number of layers in the model.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        self.hp.n_layer
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }

    /// The next position this sequence will write.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Drops the sequence state (the next token starts at position 0; the KV cells are overwritten).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.cpu_state = self.cpu.new_state_with(self.hip.kv_format());
    }

    forward_fn! {
    /// Runs one token at the current position and returns its logits.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a device fault.
    }

    prefill_moe_fn!();

    fn shape_vocab(&self) -> usize {
        self.shape.vocab
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
        let t0 = std::time::Instant::now();
        let s = &self.shape;
        if token as usize >= s.vocab {
            return Err(HipError::Invalid(format!(
                "token {token} outside the vocabulary {}",
                s.vocab
            )));
        }
        if self.pos >= self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        self.experts.note_rows(1);
        let pos = self.pos;
        let hip = &self.hip;
        let w = &mut self.work;
        let q8 = Some((&w.q8d, &w.q8s));
        // the embedding row: a device gather for the supported kinds, else one host dequantised row
        if let Some(data) = self.embed_host {
            let rb = Mat::row_bytes(self.tok_embd.kind, s.e);
            let at = token as usize * rb;
            let mut row = vec![0f32; s.e];
            dequantize_row(
                self.tok_embd.kind,
                data.get(at..at + rb).ok_or_else(|| {
                    HipError::Invalid(format!("embedding row {token} outside the table"))
                })?,
                &mut row,
            )
            .map_err(|e| HipError::Invalid(format!("embedding row {token}: {e}")))?;
            hip.upload_f32(&w.x, &row)?;
        } else {
            let tok = i32::try_from(token).map_err(|_| HipError::Invalid("token".into()))?;
            hip.upload(&w.token, &tok.to_le_bytes())?;
            hip.embed(
                self.tok_embd.kind,
                &self.tok_embd.buf,
                &w.token,
                1,
                &w.x,
                s.e,
            )?;
        }
        let layers = &self.layers;
        let kv = &mut self.kv;
        for (il, layer) in layers.iter().enumerate() {
            hip.rms_norm(&w.x, &layer.attn_norm, s.e, self.hp.eps, &w.cur)?;
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            layer.q.matvec(hip, None, &w.cur, q8, &w.qraw)?;
            layer.k.matvec(hip, None, &w.cur, q8, &w.kraw)?;
            layer.v.matvec(hip, None, &w.cur, q8, &w.vraw)?;
            if let Some((q_norm, k_norm)) = &layer.qk_norm {
                hip.qk_norm_rope(
                    &w.qraw,
                    q_norm,
                    s.n_head,
                    s.hd,
                    s.hd,
                    self.hp.eps,
                    pos as u32,
                    self.theta_scale,
                    None,
                    &w.q,
                )?;
                hip.qk_norm_rope(
                    &w.kraw,
                    k_norm,
                    s.nkv,
                    s.hd,
                    s.hd,
                    self.hp.eps,
                    pos as u32,
                    self.theta_scale,
                    None,
                    &w.k,
                )?;
            } else {
                if let Some(bq) = &layer.bq {
                    hip.add_inplace(&w.qraw, bq, s.qdim)?;
                }
                if let Some(bk) = &layer.bk {
                    hip.add_inplace(&w.kraw, bk, s.kvdim)?;
                }
                if let Some(bv) = &layer.bv {
                    hip.add_inplace(&w.vraw, bv, s.kvdim)?;
                }
                hip.rope(
                    &w.qraw,
                    s.n_head,
                    s.hd,
                    s.hd,
                    pos as u32,
                    self.theta_scale,
                    self.norm_rope,
                    &w.q,
                )?;
                hip.rope(
                    &w.kraw,
                    s.nkv,
                    s.hd,
                    s.hd,
                    pos as u32,
                    self.theta_scale,
                    self.norm_rope,
                    &w.k,
                )?;
            }
            hip.kv_append(&w.k, &w.vraw, &kv[il].k, &kv[il].v, s.nkv, s.hd, pos)?;
            hip.attention(
                &w.q,
                &kv[il].k,
                &kv[il].v,
                None,
                None,
                pos + 1,
                s.n_head,
                s.nkv,
                s.hd,
                &w.scores,
                &w.att,
            )?;
            hip.quantize_q8_0(&w.att, &w.q8d, &w.q8s, s.qdim)?;
            layer.o.matvec(hip, None, &w.att, q8, &w.mixed)?;
            hip.add_inplace(&w.mixed, &w.x, s.e)?;
            hip.rms_norm(&w.mixed, &layer.ffn_norm, s.e, self.hp.eps, &w.cur)?;
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            // a dense model's one expert is always selected with weight one: the ids and weights are constants set at load
            if !self.hp.dense {
                layer.router.matvec(hip, None, &w.cur, q8, &w.logits)?;
                hip.router(
                    &w.logits,
                    s.experts,
                    s.used,
                    self.hp.norm_topk,
                    &w.probs,
                    &w.ids,
                    &w.wts,
                )?;
            }
            if let Some(r) = &self.routes {
                r.note(hip, il, &w.ids, 1, s.used)?;
            }
            let ids = hip.download_i32(&w.ids, s.used)?;
            let wts = hip.download_f32(&w.wts, s.used)?;
            hip.fill_zero(&w.ffn, s.e)?;
            for (&expert, &weight) in ids.iter().zip(&wts) {
                let expert = usize::try_from(expert)
                    .map_err(|_| HipError::Invalid(format!("negative expert {expert}")))?;
                if expert >= s.experts {
                    return Err(HipError::Invalid(format!(
                        "expert {expert} outside {}",
                        s.experts
                    )));
                }
                // the gate's quantised copy below is the *down* matvec's activation: re-quantise the expert input
                hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
                layer.gate.matvec(hip, Some(expert), &w.cur, q8, &w.gate)?;
                layer.up.matvec(hip, Some(expert), &w.cur, q8, &w.up)?;
                hip.silu_mul(&w.gate, &w.up, self.hp.n_ff)?;
                hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, self.hp.n_ff)?;
                layer.down.matvec(hip, Some(expert), &w.gate, q8, &w.tmp)?;
                hip.axpy_weight(&w.ffn, &w.tmp, weight, s.e)?;
            }
            if let Some(shared) = &layer.shared {
                // the last expert's down matvec left its own activation in the Q8_0 scratch
                hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
                shared.gate.matvec(hip, None, &w.cur, q8, &w.gate)?;
                shared.up.matvec(hip, None, &w.cur, q8, &w.up)?;
                hip.silu_mul(&w.gate, &w.up, self.hp.n_ff_shared)?;
                hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, self.hp.n_ff_shared)?;
                shared.down.matvec(hip, None, &w.gate, q8, &w.tmp)?;
                shared.gate_inp.matvec(hip, None, &w.cur, q8, &w.scalar)?;
                let z = hip.download_f32(&w.scalar, 1)?[0];
                let gate = strata_engine::moe::shared_expert_gate(z);
                hip.axpy_weight(&w.ffn, &w.tmp, gate, s.e)?;
                // the expert loop's last quantised activation is the shared gate's; the next layer re-quantises `cur`
            }
            hip.add_inplace(&w.mixed, &w.ffn, s.e)?;
            std::mem::swap(&mut w.x, &mut w.mixed);
        }
        if self.split < self.hp.n_layer {
            // the CPU tail: the remaining layers and the head read the device's residual stream
            let hidden = hip.download_f32(&w.x, s.e)?;
            let t_dev = std::time::Instant::now();
            let hidden = self
                .cpu
                .forward_layers(
                    &mut self.cpu_state,
                    hidden,
                    self.split..self.hp.n_layer,
                    pos as u32,
                )
                .map_err(model_error)?;
            let t_cpu = std::time::Instant::now();
            let logits = if want_logits {
                self.cpu.head(&hidden).map_err(model_error)?
            } else {
                Vec::new()
            };
            let t_end = std::time::Instant::now();
            self.phase_ns[1] += (t_dev - t0).as_nanos() as u64;
            self.phase_ns[2] += (t_cpu - t_dev).as_nanos() as u64;
            self.phase_ns[3] += (t_end - t_cpu).as_nanos() as u64;
            self.pos += 1;
            return Ok(logits);
        }
        if !want_logits {
            self.pos += 1;
            return Ok(Vec::new());
        }
        let norm = self
            .output_norm
            .as_ref()
            .ok_or_else(|| HipError::Invalid("the whole-model head has no output norm".into()))?;
        hip.rms_norm(&w.x, norm, s.e, self.hp.eps, &w.cur)?;
        hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        head.matvec(hip, None, &w.cur, q8, &w.logits)?;
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
        self.pos += 1;
        Ok(logits)
    }
}

impl HipMoe<'_> {
    session_state_methods!();
}

/// Whether a token-batched chunk of `n` rows takes the expert-bucketed path: at least two rows (one row has no other pair
/// to share an expert block with), every routed matrix a K-quant the tiled kernels cover, and the widths and counts they
/// support (`bucket_build`'s 256 pairs and experts).
fn bucket_ok(n: usize, s: &Shape, layer: &Layer) -> bool {
    n >= 2
        && s.e.is_multiple_of(256)
        && s.ff.is_multiple_of(256)
        && s.experts <= 256
        && n * s.used <= 256
        && [&layer.gate, &layer.up, &layer.down]
            .iter()
            .all(|m| m.bucketable())
}

impl HipMoe<'_> {
    /// The token-batched step: `tokens.len()` consecutive tokens (at most the chunk capacity) through the device layers
    /// in one launch per kernel, the routed experts chosen on the device, the shared expert's gate left on the device.
    /// Every output element is computed by the single-token kernel's arithmetic, so the result equals `tokens.len()`
    /// calls of [`Self::forward`], except that `qwen2moe`'s shared gate `silu(z)/z` uses the device's `expf`. Both
    /// forms take the `z = 0` limit 0.5 (the quotient alone would be `0 / 0`). With
    /// `want_logits` the logits of the **last** token are returned (empty otherwise); on a split model the CPU tail
    /// then runs layer by layer for each token of the chunk, from the residual the device layers produced.
    fn step_rows(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>, HipError> {
        let s = &self.shape;
        let t0 = std::time::Instant::now();
        let c = self
            .chunk
            .as_ref()
            .ok_or_else(|| HipError::Unsupported("no token-batched path for this model".into()))?;
        let n = tokens.len();
        if n == 0 || n > c.cap {
            return Err(HipError::Invalid(format!(
                "{n} tokens outside the chunk capacity 1..={}",
                c.cap
            )));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= s.vocab) {
            return Err(HipError::Invalid(format!(
                "token {t} outside the vocabulary {}",
                s.vocab
            )));
        }
        if self.pos + n > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        self.experts.note_rows(n as u64);
        let pos0 = self.pos;
        let hip = &self.hip;
        let hp = &self.hp;
        let bucket_family = self.cpu.family() == MoeFamily::Qwen3;
        // embeddings: a device gather for the supported kinds, else one host-dequantised row per token
        if let Some(data) = self.embed_host {
            let rb = Mat::row_bytes(self.tok_embd.kind, s.e);
            let mut rows = vec![0f32; n * s.e];
            for (i, &token) in tokens.iter().enumerate() {
                let at = token as usize * rb;
                dequantize_row(
                    self.tok_embd.kind,
                    data.get(at..at + rb).ok_or_else(|| {
                        HipError::Invalid(format!("embedding row {token} outside the table"))
                    })?,
                    &mut rows[i * s.e..(i + 1) * s.e],
                )
                .map_err(|e| HipError::Invalid(format!("embedding row {token}: {e}")))?;
            }
            hip.upload_f32(&c.x, &rows)?;
        } else {
            let ids: Vec<u8> = tokens
                .iter()
                .flat_map(|&t| (t as i32).to_le_bytes())
                .collect();
            hip.upload(&c.tokens, &ids)?;
            hip.embed(
                self.tok_embd.kind,
                &self.tok_embd.buf,
                &c.tokens,
                n,
                &c.x,
                s.e,
            )?;
        }
        // `x` and `mixed` swap roles every layer; keep them as locals
        let (mut x, mut mixed) = (&c.x, &c.mixed);
        let stride = pos0 + n;
        for (il, layer) in self.layers.iter().enumerate() {
            hip.rms_norm_rows(x, &layer.attn_norm, s.e, hp.eps, &c.cur, n)?;
            // each quantisation of the layer input is made once, and only when a matrix reads it
            let qkv = [&layer.q, &layer.k, &layer.v];
            if qkv.iter().any(|m| m.wants_q8_0()) {
                hip.quantize_q8_0(&c.cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let pre = if qkv.iter().any(|m| m.wants_q8_k()) {
                hip.quantize_q8_k(&c.cur, &c.tq_d, &c.tq_qs, n * s.e)?;
                Some((&c.tq_d, &c.tq_qs))
            } else {
                None
            };
            let q8a = Some((&c.q8a_d, &c.q8a_s));
            layer
                .q
                .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.qraw, n)?;
            layer
                .k
                .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.kraw, n)?;
            layer
                .v
                .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.vraw, n)?;
            if let Some((q_norm, k_norm)) = &layer.qk_norm {
                hip.qk_norm_rope_rows(
                    &c.qraw,
                    q_norm,
                    s.n_head,
                    s.hd,
                    s.hd,
                    hp.eps,
                    pos0,
                    self.theta_scale,
                    None,
                    &c.q,
                    n,
                )?;
                hip.qk_norm_rope_rows(
                    &c.kraw,
                    k_norm,
                    s.nkv,
                    s.hd,
                    s.hd,
                    hp.eps,
                    pos0,
                    self.theta_scale,
                    None,
                    &c.k,
                    n,
                )?;
            } else {
                if let Some(bq) = &layer.bq {
                    hip.add_bias_rows(&c.qraw, bq, s.qdim, n)?;
                }
                if let Some(bk) = &layer.bk {
                    hip.add_bias_rows(&c.kraw, bk, s.kvdim, n)?;
                }
                if let Some(bv) = &layer.bv {
                    hip.add_bias_rows(&c.vraw, bv, s.kvdim, n)?;
                }
                hip.rope_rows(
                    &c.qraw,
                    s.n_head,
                    s.hd,
                    s.hd,
                    pos0,
                    self.theta_scale,
                    self.norm_rope,
                    &c.q,
                    n,
                )?;
                hip.rope_rows(
                    &c.kraw,
                    s.nkv,
                    s.hd,
                    s.hd,
                    pos0,
                    self.theta_scale,
                    self.norm_rope,
                    &c.k,
                    n,
                )?;
            }
            let kv = &self.kv[il];
            if let Some((hk, hv)) = &kv.host {
                // a windowed cache: the ring takes the newest cells, the mirror all of them
                hip.kv_append_rows_win(
                    &c.k,
                    &c.vraw,
                    (&kv.k, &kv.v),
                    (hk, hv),
                    s.nkv,
                    s.hd,
                    pos0,
                    n,
                    kv.ring,
                )?;
                hip.attention_rows_win(
                    &c.q,
                    &kv.k,
                    &kv.v,
                    (hk, hv),
                    kv.ring,
                    (pos0 + n).saturating_sub(kv.ring),
                    pos0 + 1,
                    s.n_head,
                    s.nkv,
                    s.hd,
                    &c.scores,
                    stride,
                    &c.att,
                    n,
                )?;
            } else {
                hip.kv_append_rows(&c.k, &c.vraw, &kv.k, &kv.v, s.nkv, s.hd, pos0, n)?;
                match &self.neg_sinks {
                    // a prompt chunk in fast mode: the parallel sink-softmax kernel with -inf sinks is the plain causal softmax
                    Some(ns) if n >= 2 => hip.attention_sink(
                        &c.q,
                        &kv.k,
                        &kv.v,
                        ns,
                        pos0 + 1,
                        s.n_head,
                        s.nkv,
                        s.hd,
                        &c.scores,
                        stride,
                        &c.att,
                        n,
                        0,
                        0.0,
                    )?,
                    _ => hip.attention_rows(
                        &c.q,
                        &kv.k,
                        &kv.v,
                        pos0 + 1,
                        s.n_head,
                        s.nkv,
                        s.hd,
                        &c.scores,
                        stride,
                        &c.att,
                        n,
                    )?,
                }
            }
            if layer.o.wants_q8_0() {
                hip.quantize_q8_0(&c.att, &c.q8b_d, &c.q8b_s, n * s.qdim)?;
            }
            layer
                .o
                .matvec_rows(hip, None, &c.att, Some((&c.q8b_d, &c.q8b_s)), mixed, n)?;
            hip.add_inplace(mixed, x, n * s.e)?;
            hip.rms_norm_rows(mixed, &layer.ffn_norm, s.e, hp.eps, &c.cur, n)?;
            let np = n * s.used;
            let bucketed = bucket_family && self.offloaded > 0 && bucket_ok(n, s, layer);
            // the router, (unless bucketed) every slot's gate and up, and the shared expert read the same input
            let ffn_in = || {
                [&layer.router, &layer.gate, &layer.up].into_iter().chain(
                    layer
                        .shared
                        .iter()
                        .flat_map(|sh| [&sh.gate, &sh.up, &sh.gate_inp]),
                )
            };
            if ffn_in().any(Mat::wants_q8_0) {
                hip.quantize_q8_0(&c.cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let pre = if bucketed || ffn_in().any(Mat::wants_q8_k) {
                hip.quantize_q8_k(&c.cur, &c.tq_d, &c.tq_qs, n * s.e)?;
                Some((&c.tq_d, &c.tq_qs))
            } else {
                None
            };
            let q8a = Some((&c.q8a_d, &c.q8a_s));
            if !hp.dense {
                layer
                    .router
                    .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.logits, n)?;
                hip.router_rows(
                    &c.logits,
                    s.experts,
                    s.used,
                    hp.norm_topk,
                    &c.probs,
                    &c.ids,
                    &c.wts,
                    n,
                )?;
            }
            if let Some(r) = &self.routes {
                r.note(hip, il, &c.ids, n, s.used)?;
            }
            if !hp.dense && n > CHUNK_ROWS {
                // a big prompt chunk (ADR 0034): the pairs sorted by expert and cut into tiles; each weight part is decoded once per tile
                // of up to 8 pairs. The activations are Q8_1 (the native kernels' own), gate and up read the token rows, down the pair rows.
                let mt = Hip::group_max_tiles(np, s.experts);
                let tl = (&c.perm, &c.gtiles, &c.n_gtiles);
                hip.group_build(&c.ids, np, s.experts, &c.perm, &c.gtiles, &c.n_gtiles)?;
                hip.quantize_q8_1(&c.cur, &c.q81x, s.e, n)?;
                layer
                    .gate
                    .matvec_grouped(hip, &c.q81x, s.used, &c.pgate, tl, mt)?;
                layer
                    .up
                    .matvec_grouped(hip, &c.q81x, s.used, &c.pup, tl, mt)?;
                silu_mul_rows(hip, &c.pgate, &c.pup, hp.n_ff, np)?;
                hip.quantize_q8_1(&c.pgate, &c.q81a, hp.n_ff, np)?;
                layer
                    .down
                    .matvec_grouped(hip, &c.q81a, 1, &c.pout, tl, mt)?;
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else if bucketed {
                // the expert-bucketed path: each expert's block is read once per tile of up to four pairs; `tq` holds the
                // Q8_K rows of `cur` made above
                hip.bucket_build(&c.ids, np, s.experts, &c.tiles)?;
                layer
                    .gate
                    .matvec_bucketed(hip, &c.tiles, &c.tq_d, &c.tq_qs, s.used, &c.pgate, np)?;
                layer
                    .up
                    .matvec_bucketed(hip, &c.tiles, &c.tq_d, &c.tq_qs, s.used, &c.pup, np)?;
                silu_mul_rows(hip, &c.pgate, &c.pup, hp.n_ff, np)?;
                hip.quantize_q8_k(&c.pgate, &c.pq_d, &c.pq_qs, np * hp.n_ff)?;
                layer
                    .down
                    .matvec_bucketed(hip, &c.tiles, &c.pq_d, &c.pq_qs, 1, &c.pout, np)?;
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else if n == 1 && s.used <= CHUNK_ROWS {
                // one token: the routed experts as `used` rows of one launch per matrix, instead of one launch per slot and
                // matrix; `combine_pairs` adds the slots in order from 0.0, as fill-zero and the per-slot axpy do
                layer
                    .gate
                    .matvec_slots(hip, &c.ids, &c.cur, q8a, pre, &c.pgate, s.used)?;
                layer
                    .up
                    .matvec_slots(hip, &c.ids, &c.cur, q8a, pre, &c.pup, s.used)?;
                silu_mul_rows(hip, &c.pgate, &c.pup, hp.n_ff, s.used)?;
                if layer.down.wants_q8_0() {
                    hip.quantize_q8_0(&c.pgate, &c.q8b_d, &c.q8b_s, s.used * hp.n_ff)?;
                }
                let down_pre = if layer.down.wants_q8_k() {
                    hip.quantize_q8_k(&c.pgate, &c.pq_d, &c.pq_qs, s.used * hp.n_ff)?;
                    Some((&c.pq_d, &c.pq_qs))
                } else {
                    None
                };
                // row r of `pgate` is slot r's activation (not a broadcast); the expert of row r is `ids[r]`
                layer.down.matvec_rows_pre(
                    hip,
                    Some((&c.ids, 0, 1)),
                    &c.pgate,
                    Some((&c.q8b_d, &c.q8b_s)),
                    down_pre,
                    &c.pout,
                    s.used,
                )?;
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else {
                hip.fill_zero(&c.ffn, n * s.e)?;
                for slot in 0..s.used {
                    let route = Some((&c.ids, slot, s.used));
                    layer
                        .gate
                        .matvec_rows_pre(hip, route, &c.cur, q8a, pre, &c.gate, n)?;
                    layer
                        .up
                        .matvec_rows_pre(hip, route, &c.cur, q8a, pre, &c.up, n)?;
                    silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff, n)?;
                    if layer.down.wants_q8_0() {
                        hip.quantize_q8_0(&c.gate, &c.q8b_d, &c.q8b_s, n * hp.n_ff)?;
                    }
                    layer.down.matvec_rows(
                        hip,
                        route,
                        &c.gate,
                        Some((&c.q8b_d, &c.q8b_s)),
                        &c.tmp,
                        n,
                    )?;
                    hip.axpy_weight_dev(&c.ffn, &c.tmp, &c.wts, slot, s.used, s.e, n)?;
                }
            }
            if let Some(shared) = &layer.shared {
                shared
                    .gate
                    .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.gate, n)?;
                shared
                    .up
                    .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.up, n)?;
                silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff_shared, n)?;
                if shared.down.wants_q8_0() {
                    hip.quantize_q8_0(&c.gate, &c.q8b_d, &c.q8b_s, n * hp.n_ff_shared)?;
                }
                shared.down.matvec_rows(
                    hip,
                    None,
                    &c.gate,
                    Some((&c.q8b_d, &c.q8b_s)),
                    &c.tmp,
                    n,
                )?;
                shared
                    .gate_inp
                    .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.scalar, n)?;
                hip.axpy_silu_gate(&c.ffn, &c.tmp, &c.scalar, s.e, n)?;
            }
            hip.add_inplace(mixed, &c.ffn, n * s.e)?;
            std::mem::swap(&mut x, &mut mixed);
        }
        if self.split < hp.n_layer {
            // the CPU tail: each token's residual from the device layers, in order, through layers split..n and the head
            let hidden_all = hip.download_f32(x, n * s.e)?;
            let t_dev = std::time::Instant::now();
            let mut head_ns: u128 = 0;
            let mut logits = Vec::new();
            for t in 0..n {
                let hidden = hidden_all[t * s.e..(t + 1) * s.e].to_vec();
                let hidden = self
                    .cpu
                    .forward_layers(
                        &mut self.cpu_state,
                        hidden,
                        self.split..hp.n_layer,
                        (pos0 + t) as u32,
                    )
                    .map_err(model_error)?;
                if want_logits && t + 1 == n {
                    let th = std::time::Instant::now();
                    logits = self.cpu.head(&hidden).map_err(model_error)?;
                    head_ns = th.elapsed().as_nanos();
                }
            }
            let t_end = std::time::Instant::now();
            let cpu_ns = (t_end - t_dev).as_nanos().saturating_sub(head_ns);
            self.phase_ns[1] += (t_dev - t0).as_nanos() as u64;
            self.phase_ns[2] += cpu_ns as u64;
            self.phase_ns[3] += head_ns as u64;
            self.pos += n;
            return Ok(logits);
        }
        if !want_logits {
            self.pos += n;
            return Ok(Vec::new());
        }
        let norm = self
            .output_norm
            .as_ref()
            .ok_or_else(|| HipError::Invalid("the whole-model head has no output norm".into()))?;
        // whole model on the device: the head of the last row
        let w = &self.work;
        hip.copy_range(x, (n - 1) * s.e, &w.x, s.e)?;
        hip.rms_norm(&w.x, norm, s.e, hp.eps, &w.cur)?;
        hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        head.matvec(hip, None, &w.cur, q8, &w.logits)?;
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
        self.pos += n;
        Ok(logits)
    }
}
