//! The other attention-only MoE architectures on the HIP device: `qwen2moe` and `mixtral` (spec S11-R013, ADR 0019).
//!
//! These share `qwen3moe`'s graph (RMS norm, GQA decode attention, softmax router + top-k, SwiGLU experts) with three
//! differences: `qwen2moe` adds QKV biases, a shared expert with a `silu(z)/z` gate and unnormalised top-k weights, and
//! `mixtral` uses NORM (adjacent-pair) RoPE and renormalised weights; neither has QK norm. The kernels are the same
//! exact ones (`Mat`, attention, softmax, SiLU), plus a rotate-only kernel for the no-QK-norm path and the router's
//! `norm` flag. The layer split, budget plan, host embedding rows and CPU tail are the same as `qwen3moe`.

use std::ops::Range;

use strata_engine::arch::Arch;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::dense_seq::Kv;
use crate::expert_place;
use crate::qwen3moe::{CHUNK_ROWS, ChunkDims, ChunkWork, Mat, f32_vec, model_error, silu_mul_rows};
use crate::{
    Buffer, ExpertCount, ExpertStats, Hip, HipError, RouteCounts, f32_buffer, f32_buffer_of,
};

/// The two architectures this module runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeFamily {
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
            Arch::Qwen2Moe => Some(Self::Qwen2),
            Arch::Mixtral => Some(Self::Mixtral),
            _ => None,
        }
    }

    /// The name the reports use.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen2 => "qwen2moe",
            Self::Mixtral => "mixtral",
        }
    }
}

/// The common hyperparameters of the two families.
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
    /// Shared expert width (0 for mixtral).
    pub n_ff_shared: usize,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// Whether the weights are renormalised to sum one (mixtral) or used as the softmax probabilities (qwen2moe).
    pub norm_topk: bool,
}

/// The CPU reference behind the loader and the tail.
pub enum CpuMoe<'a> {
    /// `qwen2moe`.
    Qwen2(Qwen2Moe<'a>),
    /// `mixtral`.
    Mixtral(Mixtral<'a>),
}

impl<'a> CpuMoe<'a> {
    fn family(&self) -> MoeFamily {
        match self {
            Self::Qwen2(_) => MoeFamily::Qwen2,
            Self::Mixtral(_) => MoeFamily::Mixtral,
        }
    }

    /// The common hyperparameters of the loaded model.
    pub fn hp(&self) -> MoeHp {
        match self {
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
            },
        }
    }

    /// Replaces the file's RoPE scaling (the flags resolved against it).
    pub fn set_rope_scaling(
        &mut self,
        scaling: strata_engine::rope::RopeScaling,
    ) -> Result<(), ModelError> {
        match self {
            Self::Qwen2(m) => m.set_rope_scaling(scaling),
            Self::Mixtral(m) => m.set_rope_scaling(scaling),
        }
    }

    /// A fresh CPU reference sequence state with the given KV storage format.
    pub fn new_state_with(&self, kv: strata_engine::attention::KvFormat) -> SeqState {
        match self {
            Self::Qwen2(m) => m.new_state_with(kv),
            Self::Mixtral(m) => m.new_state_with(kv),
        }
    }

    /// A fresh CPU reference sequence state.
    pub fn new_state(&self) -> SeqState {
        match self {
            Self::Qwen2(m) => m.new_state(),
            Self::Mixtral(m) => m.new_state(),
        }
    }

    /// Runs one token through the CPU reference.
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        match self {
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
            Self::Qwen2(m) => m.forward_layers(st, hidden, layers, pos),
            Self::Mixtral(m) => m.forward_layers(st, hidden, layers, pos),
        }
    }

    /// The CPU reference output norm and head.
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen2(m) => m.head(hidden),
            Self::Mixtral(m) => m.head(hidden),
        }
    }

    fn rope_scaling(&self) -> strata_engine::rope::RopeScaling {
        match self {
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
        MoeFamily::Qwen2 => Qwen2Moe::load(set).map(CpuMoe::Qwen2).map_err(model_error),
        MoeFamily::Mixtral => Mixtral::load(set).map(CpuMoe::Mixtral).map_err(model_error),
    }
}

/// The number of leading layers whose weights fit `budget` bytes (the embedding table, the output head when present and
/// a 64 MiB scratch allowance included). At least one layer, or an error.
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

/// A `qwen2moe` or `mixtral` model on the HIP device, layer-split like [`crate::qwen3moe::HipQwen3Moe`].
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
    embed_host: Option<&'a [u8]>,
    output_norm: Option<Buffer>,
    output: Option<Mat>,
    layers: Vec<Layer>,
    kv: Vec<Kv>,
    work: Work,
    /// The routed-expert counts of the expert offload (S23-R018); counts nothing without an expert budget.
    experts: ExpertCount,
    /// The device routed-expert counters (S08-R013); `None` unless counting is on.
    routes: Option<RouteCounts>,
    /// The per-expert placement's accounting (ADR 0021 D9); `None` for the per-tensor placement.
    placed: Option<expert_place::Account>,
    /// Buffers of the token-batched path; `None` when some matrix has no exact kernel.
    chunk: Option<ChunkWork>,
    shape: Shape,
    hp: MoeHp,
    pos: usize,
}

impl<'a> HipMoe<'a> {
    /// Loads every layer onto the device.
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

    /// Loads the first `split` layers; the rest and the head run on the CPU when `split < n_layer`.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for an unsupported kind or a split outside `1..=n_layer`; [`HipError::Invalid`] for a
    /// shape mismatch.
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
        // ADR 0021 stage 2: with a profile, the device layers' experts are placed one by one (None: as before)
        let device: Vec<bool> = (0..hp.n_layer).map(|il| il < split).collect();
        let (layers, planned) = expert_place::load_placed(&hip, set, &device, ne, |planned| {
            let mut layers = Vec::with_capacity(split);
            for il in 0..split {
                let t = |s: &str| format!("blk.{il}.{s}");
                let bias = |name: &str, n: usize| -> Result<Option<Buffer>, HipError> {
                    if set.tensor_info(name).is_some() {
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
                layers.push(Layer {
                    attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                    q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                    k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                    v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                    o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                    bq: bias(&t("attn_q.bias"), nh * hd)?,
                    bk: bias(&t("attn_k.bias"), nkv * hd)?,
                    bv: bias(&t("attn_v.bias"), nkv * hd)?,
                    ffn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("ffn_norm.weight"), e)?)?,
                    router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                    gate: Mat::load_routed(
                        &hip,
                        set,
                        planned,
                        &t("ffn_gate_exps.weight"),
                        e,
                        nff,
                        ne,
                        il,
                        0,
                    )?,
                    up: Mat::load_routed(
                        &hip,
                        set,
                        planned,
                        &t("ffn_up_exps.weight"),
                        e,
                        nff,
                        ne,
                        il,
                        1,
                    )?,
                    down: Mat::load_routed(
                        &hip,
                        set,
                        planned,
                        &t("ffn_down_exps.weight"),
                        nff,
                        e,
                        ne,
                        il,
                        2,
                    )?,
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
        // the placement of every device layer's routed experts (S23-R018): fixed at load
        // a per-expert placement counts its uses on the device (ADR 0021 D9): the per-tensor count stays off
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
        let cpu_state = cpu.new_state_with(hip.kv_format());
        Ok(Self {
            cpu,
            cpu_state,
            hip,
            context,
            phase_ns: [0; 4],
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

    /// Whether prompts and tokens take the token-batched device path (every matrix has an exact kernel, and for
    /// `qwen4exp` the whole model is on the device).
    #[must_use]
    pub fn token_batched(&self) -> bool {
        self.chunk.is_some()
    }

    /// The seconds the per-token step spent in `[embed, layers_device, layers_cpu, head]` since the last call, then zero
    /// (S23-R010). `layers_device` covers the host embedding (when the table is read on the host), the device layers
    /// and, at `K = N`, the device head, each up to a readback; the prompt prefill is not reported by the server's timer.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }

    /// The routed-expert counts since the last call, then zero (S23-R018); `None` without an expert budget.
    pub fn take_expert_stats(&mut self) -> Option<ExpertStats> {
        match &self.placed {
            // a failed counter readback reports nothing for the request (ADR 0021 D9)
            Some(a) => a.take_stats(&self.hip, self.routes.as_ref()).ok().flatten(),
            None => self.experts.take(),
        }
    }

    /// The routed-expert counts of every layer, layer-major, since the last call (S08-R013); `None` unless counting is on
    /// (`HipEngine` enables it with the tier). Reads and zeroes the device counters (one download).
    pub fn take_route_counts(&self) -> Result<Option<Vec<u64>>, HipError> {
        match &self.placed {
            Some(a) => a.take_counts(&self.hip, self.routes.as_ref()),
            None => self.routes.as_ref().map(|r| r.take(&self.hip)).transpose(),
        }
    }

    /// The expert slots of the profile: device layers whose experts are all in video memory, times the experts per
    /// layer. Zero unless counting is on.
    #[must_use]
    pub fn expert_slots(&self) -> u64 {
        match &self.placed {
            Some(a) => self.routes.as_ref().map_or(0, |_| a.slots()),
            None => self
                .routes
                .as_ref()
                .map_or(0, |r| self.experts.resident_layers() * r.n_expert() as u64),
        }
    }

    /// One expert swap pass between requests (ADR 0021 stage 3); see `HipQwen3Moe::expert_swap_pass`.
    ///
    /// # Errors
    /// As `HipQwen3Moe::expert_swap_pass`.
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
        expert_place::swap_pass(
            &self.hip,
            self.placed.as_mut(),
            self.routes.as_ref(),
            mats,
            counts,
            max_swaps,
        )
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

    /// Drops the sequence state.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.cpu_state = self.cpu.new_state_with(self.hip.kv_format());
    }

    /// Runs one token and returns its logits.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a device fault.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        if self.chunk.is_some() {
            return self.step_rows(&[token], true);
        }
        self.step(token, true)
    }

    /// Reads `tokens` into the sequence without computing logits (prompt prefill: the head, and on a split model the
    /// CPU tail's head matvec, are skipped; the state ends exactly as after [`Self::forward`] on each token).
    ///
    /// The chunk is checked before anything is written.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a chunk that does not fit the context; a device fault.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if self.pos + tokens.len() > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.shape_vocab()) {
            return Err(HipError::Invalid(format!(
                "token {t} outside the vocabulary {}",
                self.shape_vocab()
            )));
        }
        if let Some(cap) = self.chunk.as_ref().map(|c| c.cap) {
            for piece in tokens.chunks(cap) {
                self.step_rows(piece, false)?;
            }
            return Ok(());
        }
        for &t in tokens {
            self.step(t, false)?;
        }
        Ok(())
    }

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
                let gate = strata_engine::ops::silu(z) / z;
                hip.axpy_weight(&w.ffn, &w.tmp, gate, s.e)?;
                // the expert loop's last quantised activation is the shared gate's; the next layer re-quantises `cur`
            }
            hip.add_inplace(&w.mixed, &w.ffn, s.e)?;
            std::mem::swap(&mut w.x, &mut w.mixed);
        }
        if self.split < self.hp.n_layer {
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
    fn kv_refs(&self) -> Vec<crate::dense_seq::KvRef<'_>> {
        self.kv
            .iter()
            .map(|c| crate::dense_seq::KvRef {
                k: &c.k,
                v: &c.v,
                host: c.host.as_ref().map(|(a, b)| (a, b)),
                ring: c.ring,
            })
            .collect()
    }

    /// Rolls the sequence back to its first `n` positions (rejected drafts, prefix reuse; S19-R101 on HIP). The device
    /// cells past `n` stay dead (attention reads `pos + 1` cells) and the CPU tail's caches are truncated.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is past the current position.
    pub fn truncate_to(&mut self, n: usize) -> Result<(), HipError> {
        if n > self.pos {
            return Err(HipError::Invalid(format!(
                "cannot roll back to {n}: the position is {}",
                self.pos
            )));
        }
        crate::dense_seq::truncate_cpu(&mut self.cpu_state, n, self.shape.kvdim);
        crate::dense_seq::refill_rings(
            &self.hip,
            &self.kv_refs(),
            self.split,
            self.shape.kvdim,
            n,
        )?;
        self.pos = n;
        Ok(())
    }

    /// The sequence as one host state over all layers (device KV read back, the tail taken as it is), for a slot file
    /// or a saved session (S19-R103 on HIP).
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        crate::dense_seq::read_state(
            &self.hip,
            &self.kv_refs(),
            self.split,
            self.shape.kvdim,
            self.shape.hd,
            self.pos,
            &self.cpu_state,
        )
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot: uploads the device layers and replaces the tail's.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
        let pos = state.pos as usize;
        let mut tail = self.cpu.new_state_with(self.hip.kv_format());
        crate::dense_seq::install_state(
            &self.hip,
            &self.kv_refs(),
            self.split,
            self.shape.kvdim,
            self.shape.hd,
            self.context,
            state,
            &mut tail,
        )?;
        self.cpu_state = tail;
        self.pos = pos;
        Ok(())
    }

    /// The KV heads and head dimension, for binding a decoded slot to this model.
    #[must_use]
    pub fn kv_shape(&self) -> (usize, usize) {
        (self.shape.kvdim / self.shape.hd, self.shape.hd)
    }

    /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`); see [`crate::dense_seq::kv_usage`].
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        crate::dense_seq::kv_usage(
            &self.kv_refs(),
            self.split,
            self.pos,
            self.kv_shape(),
            self.hip.kv_format_codes(),
            &self.cpu_state,
            self.split < self.layers.len(),
        )
    }
}

impl HipMoe<'_> {
    /// The token-batched step (see `HipQwen3Moe::step_rows`): `tokens.len()` consecutive tokens in one launch per
    /// kernel, the routed experts chosen on the device, the shared expert's gate left on the device. Bit-identical to
    /// the one-token path's arithmetic except that the shared gate's `silu(z)/z` uses the device's `expf`.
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
                hip.attention_rows(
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
                )?;
            }
            if layer.o.wants_q8_0() {
                hip.quantize_q8_0(&c.att, &c.q8b_d, &c.q8b_s, n * s.qdim)?;
            }
            layer
                .o
                .matvec_rows(hip, None, &c.att, Some((&c.q8b_d, &c.q8b_s)), mixed, n)?;
            hip.add_inplace(mixed, x, n * s.e)?;
            hip.rms_norm_rows(mixed, &layer.ffn_norm, s.e, hp.eps, &c.cur, n)?;
            // the router, every slot's gate and up and the shared expert read the same input
            let mut ffn_in = vec![&layer.router, &layer.gate, &layer.up];
            if let Some(sh) = &layer.shared {
                ffn_in.extend([&sh.gate, &sh.up, &sh.gate_inp]);
            }
            if ffn_in.iter().any(|m| m.wants_q8_0()) {
                hip.quantize_q8_0(&c.cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let pre = if ffn_in.iter().any(|m| m.wants_q8_k()) {
                hip.quantize_q8_k(&c.cur, &c.tq_d, &c.tq_qs, n * s.e)?;
                Some((&c.tq_d, &c.tq_qs))
            } else {
                None
            };
            let q8a = Some((&c.q8a_d, &c.q8a_s));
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
            if let Some(r) = &self.routes {
                r.note(hip, il, &c.ids, n, s.used)?;
            }
            if n == 1 && s.used <= CHUNK_ROWS {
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
