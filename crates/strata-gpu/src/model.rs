//! The model loader (spec S19-R047..R051): a GGUF file of `qwen3moe`, `qwen2moe` or `mixtral` becomes the inputs of a
//! device [`Stack`](crate::Stack). The file is validated by the engine's own loaders (S19-R047); every tensor is mapped
//! to a device kind (S19-R048); small f32-consumed tensors are dequantised on the host (exact for F16 and BF16); the
//! embedding table and the head are described for the device (S19-R050, S19-R051). [`Spec::plan`] computes the device
//! bytes the stack will need, before anything is uploaded (S19-R053).

use std::borrow::Cow;

use strata_engine::arch::Arch;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::ModelError;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::kquant::{AttnKinds, WeightKind};
use crate::layer::{AttnArch, LayerShape};
use crate::moe_layer::{MoeShape, RouterType};
use crate::ops::{EmbedKind, RopeStyle};
use crate::scratch::{Scratch, ScratchDims};
use crate::stack::MAX_VOCAB;

/// Why a file cannot be loaded onto the device (S19-R055). The engine's own errors pass through as `Model`.
#[derive(Debug)]
pub enum LoadError {
    /// The file is not a GGUF file, or a tensor could not be read.
    Gguf(String),
    /// The architecture is not one the device runs (qwen3moe, qwen2moe and mixtral only, S19-R047).
    Arch(String),
    /// The engine refused the file (hyperparameters, tensor names or shapes, unsupported features).
    Model(ModelError),
    /// A tensor type with no device form: a projection type without a kernel, an embedding table without a gather, a
    /// tied head without a matvec (S19-R048, S19-R050, S19-R051).
    Unsupported(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(m) => write!(f, "gguf: {m}"),
            Self::Arch(m) => write!(f, "architecture: {m}"),
            Self::Model(e) => write!(f, "model: {e}"),
            Self::Unsupported(m) => write!(f, "unsupported on the device: {m}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<ModelError> for LoadError {
    fn from(e: ModelError) -> Self {
        Self::Model(e)
    }
}

/// Device bytes by category, computed before any upload (S19-R053). Every upload is counted at the padding of
/// `Gpu::upload` (`len + 8` rounded up to a multiple of 4). The plan leaves out the kernel lookup tables that `Ops`
/// uploads once per device (about 31 KB, measured in `gpu_model.rs`), so the counter's increase is the plan plus that.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Weights, gains, biases, routers, the embedding table, the head and its norm.
    pub weights: u64,
    /// KV caches of all layers at the planned capacity.
    pub kv: u64,
    /// The shared activation arena (S19-R039).
    pub arena: u64,
    /// Per-layer outputs and routes, the logits, the token inputs and the readback buffers.
    pub per_layer: u64,
}

impl MemoryPlan {
    /// The total the stack will hold.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.kv + self.arena + self.per_layer
    }
}

/// The token embedding table (S19-R050, S19-R051).
#[derive(Clone, Copy)]
pub struct EmbedSpec<'a> {
    /// Table type.
    pub kind: EmbedKind,
    /// Raw GGUF bytes.
    pub table: &'a [u8],
    /// The output head is this table (no `output.weight` in the file).
    pub tied: bool,
}

/// One layer as the device takes it.
pub struct LayerSpec<'a> {
    /// Attention input norm gain `[n_embd]`.
    pub attn_norm: Vec<f32>,
    /// FFN input norm gain `[n_embd]`.
    pub ffn_norm: Vec<f32>,
    /// Query norm gain `[head_dim]` (qwen3moe; empty otherwise).
    pub q_norm: Vec<f32>,
    /// Key norm gain `[head_dim]` (qwen3moe; empty otherwise).
    pub k_norm: Vec<f32>,
    /// Biases (empty when absent).
    pub bias_q: Vec<f32>,
    /// Key bias (empty when absent).
    pub bias_k: Vec<f32>,
    /// Value bias (empty when absent).
    pub bias_v: Vec<f32>,
    /// Attention projections as GGUF bytes.
    pub q: &'a [u8],
    /// Key projection.
    pub k: &'a [u8],
    /// Value projection.
    pub v: &'a [u8],
    /// Output projection.
    pub o: &'a [u8],
    /// Kinds of q, k, v, o.
    pub attn_kinds: AttnKinds,
    /// Router rows: raw bytes (F32 or Q8_0), or host-dequantised F32 bytes for F16 and BF16 routers.
    pub router: Cow<'a, [u8]>,
    /// Router type.
    pub router_type: RouterType,
    /// Expert gate, up and down stacks, and their kinds.
    pub gate: &'a [u8],
    /// Expert up stack.
    pub up: &'a [u8],
    /// Expert down stack.
    pub down: &'a [u8],
    /// The kinds of gate, up and down.
    pub expert_kinds: [WeightKind; 3],
    /// The shared expert (qwen2moe): its gate vector and matrices, and the kind of each matrix (S19-R102).
    pub shared: Option<SharedSpec<'a>>,
}

/// The shared expert of a layer (qwen2moe, S19-R017, S19-R102).
pub struct SharedSpec<'a> {
    /// Gate logit vector `[n_embd]` (f32).
    pub gate_inp: Vec<f32>,
    /// Shared gate, up and down matrices.
    pub gate: &'a [u8],
    /// Shared up matrix.
    pub up: &'a [u8],
    /// Shared down matrix.
    pub down: &'a [u8],
    /// Kinds of gate, up and down.
    pub kinds: [WeightKind; 3],
}

/// A model as the device stack takes it: shapes, per-layer tensors and the head (S19-R041..R042).
pub struct Spec<'a> {
    /// The family.
    pub arch: Arch,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// Attention shape and widths (`ffn` is the expert width).
    pub layer: LayerShape,
    /// Experts per layer, experts used, renormalised routing, shared width.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_used: usize,
    /// Renormalise the selected weights.
    pub norm: bool,
    /// Shared expert width (0 for none).
    pub shared_ffn: usize,
    /// The token embedding.
    pub embed: EmbedSpec<'a>,
    /// Final norm gain `[n_embd]`.
    pub out_norm: Vec<f32>,
    /// Head kind.
    pub head_kind: WeightKind,
    /// Head bytes (empty when tied).
    pub head_w: &'a [u8],
    /// The layers, in order.
    pub layers: Vec<LayerSpec<'a>>,
}

/// The upload rule of `Gpu::upload`: `len + 8` rounded up to a multiple of 4.
fn padded(bytes: u64) -> u64 {
    (bytes + 8).div_ceil(4) * 4
}

fn tensor<'a>(set: &'a GgufSet, name: &str) -> Result<(GgmlType, &'a [u8]), LoadError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| LoadError::Model(ModelError::Tensor(name.to_owned())))?;
    let data = set
        .tensor_data(name)
        .map_err(|e| LoadError::Gguf(format!("{name}: {e}")))?;
    Ok((info.ty, data))
}

/// The device kind of a GGML type, or `Unsupported` (S19-R048).
fn kind_of(name: &str, ty: GgmlType) -> Result<WeightKind, LoadError> {
    if ty == GgmlType::F32 {
        return Ok(WeightKind::F32);
    }
    WeightKind::ALL
        .iter()
        .copied()
        .find(|k| k.ggml() == ty)
        .ok_or_else(|| {
            LoadError::Unsupported(format!(
                "tensor {name} has type {ty:?}, which has no device kernel (S19-R048)"
            ))
        })
}

/// The f32 values of a small tensor of `n` values, dequantised on the host (exact for F32, F16 and BF16).
fn f32_of(set: &GgufSet, name: &str, n: usize) -> Result<Vec<f32>, LoadError> {
    let (ty, data) = tensor(set, name)?;
    let mut out = vec![0f32; n];
    dequantize_row(ty, data, &mut out).map_err(|e| LoadError::Gguf(format!("{name}: {e}")))?;
    Ok(out)
}

fn opt_f32_of(set: &GgufSet, name: &str, n: usize) -> Result<Vec<f32>, LoadError> {
    if set.tensor_info(name).is_some() {
        f32_of(set, name, n)
    } else {
        Ok(Vec::new())
    }
}

/// A router as the device takes it (S19-R013): F32 and Q8_0 are used as stored; F16 and BF16 are dequantised once.
fn router_of<'a>(
    set: &'a GgufSet,
    name: &str,
    n: usize,
) -> Result<(Cow<'a, [u8]>, RouterType), LoadError> {
    let (ty, data) = tensor(set, name)?;
    match ty {
        GgmlType::F32 => Ok((Cow::Borrowed(data), RouterType::F32)),
        GgmlType::Q8_0 => Ok((Cow::Borrowed(data), RouterType::Q8_0)),
        GgmlType::F16 | GgmlType::Bf16 => {
            let f = f32_of(set, name, n)?;
            let rt = if ty == GgmlType::F16 {
                RouterType::F16
            } else {
                RouterType::Bf16
            };
            Ok((
                Cow::Owned(f.iter().flat_map(|v| v.to_le_bytes()).collect()),
                rt,
            ))
        }
        other => Err(LoadError::Unsupported(format!(
            "router {name} has type {other:?}; the device router is F32, F16, BF16 or Q8_0 (S19-R013)"
        ))),
    }
}

impl<'a> Spec<'a> {
    /// Validates `set` with the engine's loader of its family, then maps every tensor (S19-R047, S19-R048).
    ///
    /// # Errors
    /// [`LoadError`]: the architecture, the engine's refusal, or a type with no device form.
    pub fn from_set(set: &'a GgufSet) -> Result<Self, LoadError> {
        let arch = Arch::from_gguf(set).map_err(|e| LoadError::Arch(e.to_string()))?;
        // The device path has no scaled-rope kernels: a file whose rope scaling is configured is refused here,
        // the CPU engine being the way to run it (spec S20). The base only fills a default the check ignores.
        {
            let p = |s: &str| format!("{}.{s}", arch.name());
            let scaling = strata_engine::rope::read_rope_scaling(set, &p, 10_000.0)?;
            if !scaling.is_none() {
                return Err(LoadError::Unsupported(format!(
                    "{} carries rope scaling ({}); the device path runs the unscaled rotation only (spec S20)",
                    arch.name(),
                    scaling.kind.name()
                )));
            }
        }
        match arch {
            Arch::Qwen3Moe => {
                let hp = Qwen3Moe::load(set)?.hp.clone();
                let n = hp.n_layer;
                Self::build(
                    set,
                    arch,
                    n,
                    Common {
                        n_vocab: hp.n_vocab,
                        n_embd: hp.n_embd,
                        n_head: hp.n_head,
                        n_kv_head: hp.n_head_kv,
                        head_dim: hp.head_dim,
                        n_expert: hp.n_expert,
                        n_used: hp.n_expert_used,
                        expert_ffn: hp.n_ff_exp,
                        shared_ffn: 0,
                        eps: hp.eps,
                        rope_base: hp.rope_base,
                        attn: AttnArch {
                            rope: RopeStyle::Neox,
                            qk_norm: true,
                        },
                        norm: true,
                    },
                )
            }
            // the dense `qwen3` (Qwen3-4B/8B/14B/32B): every layer is a one-expert "MoE" with a constant router (zero rows: softmax over
            // one expert is 1.0), the dense gate, up and down matrices as the expert stacks
            Arch::Qwen3 => {
                let hp = Qwen3Moe::load(set)?.hp.clone();
                let n = hp.n_layer;
                Self::build(
                    set,
                    arch,
                    n,
                    Common {
                        n_vocab: hp.n_vocab,
                        n_embd: hp.n_embd,
                        n_head: hp.n_head,
                        n_kv_head: hp.n_head_kv,
                        head_dim: hp.head_dim,
                        n_expert: 1,
                        n_used: 1,
                        expert_ffn: hp.n_ff,
                        shared_ffn: 0,
                        eps: hp.eps,
                        rope_base: hp.rope_base,
                        attn: AttnArch {
                            rope: RopeStyle::Neox,
                            qk_norm: true,
                        },
                        norm: true,
                    },
                )
            }
            Arch::Qwen2Moe => {
                let hp = Qwen2Moe::load(set)?.hp.clone();
                let n = hp.n_layer;
                Self::build(
                    set,
                    arch,
                    n,
                    Common {
                        n_vocab: hp.n_vocab,
                        n_embd: hp.n_embd,
                        n_head: hp.n_head,
                        n_kv_head: hp.n_head_kv,
                        head_dim: hp.head_dim,
                        n_expert: hp.n_expert,
                        n_used: hp.n_expert_used,
                        expert_ffn: hp.n_ff_exp,
                        shared_ffn: hp.n_ff_shexp,
                        eps: hp.eps,
                        rope_base: hp.rope_base,
                        attn: AttnArch {
                            rope: RopeStyle::Neox,
                            qk_norm: false,
                        },
                        norm: false,
                    },
                )
            }
            Arch::Mixtral => {
                let hp = Mixtral::load(set)?.hp.clone();
                let n = hp.n_layer;
                Self::build(
                    set,
                    arch,
                    n,
                    Common {
                        n_vocab: hp.n_vocab,
                        n_embd: hp.n_embd,
                        n_head: hp.n_head,
                        n_kv_head: hp.n_head_kv,
                        head_dim: hp.head_dim,
                        n_expert: hp.n_expert,
                        n_used: hp.n_expert_used,
                        expert_ffn: hp.n_ff,
                        shared_ffn: 0,
                        eps: hp.eps,
                        rope_base: hp.rope_base,
                        attn: AttnArch {
                            rope: RopeStyle::Norm,
                            qk_norm: false,
                        },
                        norm: true,
                    },
                )
            }
            other => Err(LoadError::Arch(format!(
                "{} is not on the device yet; the device runs qwen3moe, qwen2moe and mixtral (S19-R047, S19-R058)",
                other.name()
            ))),
        }
    }

    fn build(set: &'a GgufSet, arch: Arch, n_layer: usize, c: Common) -> Result<Self, LoadError> {
        let (e, nh, nkv, hd) = (c.n_embd, c.n_head, c.n_kv_head, c.head_dim);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let (ne, k, nff, nsh) = (c.n_expert, c.n_used, c.expert_ffn, c.shared_ffn);

        let (embed_ty, embed_data) = tensor(set, "token_embd.weight")?;
        let embed_kind = EmbedKind::from_ggml(embed_ty).ok_or_else(|| {
            LoadError::Unsupported(format!(
                "token_embd.weight has type {embed_ty:?}; the device gathers every type with a CPU row dequantiser (S19-R050, S19-R075, S19-R100)"
            ))
        })?;
        let tied = set.tensor_info("output.weight").is_none();
        let (head_kind, head_w): (WeightKind, &[u8]) = if tied {
            let kind = embed_kind.head_kind().ok_or_else(|| {
                LoadError::Unsupported(format!(
                    "tied head of {embed_ty:?} weights has no device matvec (S19-R051)"
                ))
            })?;
            (kind, &[])
        } else {
            let (ty, data) = tensor(set, "output.weight")?;
            (kind_of("output.weight", ty)?, data)
        };
        let out_norm = f32_of(set, "output_norm.weight", e)?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let kind = |s: &str| -> Result<WeightKind, LoadError> {
                let name = t(s);
                let (ty, _) = tensor(set, &name)?;
                kind_of(&name, ty)
            };
            let data = |s: &str| -> Result<&'a [u8], LoadError> { Ok(tensor(set, &t(s))?.1) };
            let dense = arch == Arch::Qwen3;
            let (router, router_type) = if dense {
                (Cow::Owned(vec![0u8; ne * e * 4]), RouterType::F32)
            } else {
                router_of(set, &t("ffn_gate_inp.weight"), ne * e)?
            };
            // a dense layer's gate, up and down are its one expert's stacks
            let (gate_n, up_n, down_n) = if dense {
                ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
            } else {
                (
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                )
            };
            let shared = if nsh > 0 {
                Some(SharedSpec {
                    gate_inp: f32_of(set, &t("ffn_gate_inp_shexp.weight"), e)?,
                    gate: data("ffn_gate_shexp.weight")?,
                    up: data("ffn_up_shexp.weight")?,
                    down: data("ffn_down_shexp.weight")?,
                    kinds: [
                        kind("ffn_gate_shexp.weight")?,
                        kind("ffn_up_shexp.weight")?,
                        kind("ffn_down_shexp.weight")?,
                    ],
                })
            } else {
                None
            };
            let is_qkn = c.attn.qk_norm;
            layers.push(LayerSpec {
                attn_norm: f32_of(set, &t("attn_norm.weight"), e)?,
                ffn_norm: f32_of(set, &t("ffn_norm.weight"), e)?,
                q_norm: if is_qkn {
                    f32_of(set, &t("attn_q_norm.weight"), hd)?
                } else {
                    Vec::new()
                },
                k_norm: if is_qkn {
                    f32_of(set, &t("attn_k_norm.weight"), hd)?
                } else {
                    Vec::new()
                },
                bias_q: opt_f32_of(set, &t("attn_q.bias"), qdim)?,
                bias_k: opt_f32_of(set, &t("attn_k.bias"), kvdim)?,
                bias_v: opt_f32_of(set, &t("attn_v.bias"), kvdim)?,
                q: data("attn_q.weight")?,
                k: data("attn_k.weight")?,
                v: data("attn_v.weight")?,
                o: data("attn_output.weight")?,
                attn_kinds: AttnKinds {
                    q: kind("attn_q.weight")?,
                    k: kind("attn_k.weight")?,
                    v: kind("attn_v.weight")?,
                    o: kind("attn_output.weight")?,
                },
                router,
                router_type,
                gate: data(gate_n)?,
                up: data(up_n)?,
                down: data(down_n)?,
                expert_kinds: [kind(gate_n)?, kind(up_n)?, kind(down_n)?],
                shared,
            });
        }
        Ok(Self {
            arch,
            n_vocab: c.n_vocab,
            layer: LayerShape {
                n_embd: e,
                n_head: nh,
                n_kv_head: nkv,
                head_dim: hd,
                ffn: nff,
                max_ctx: 1,
                eps: c.eps,
                rope_base: c.rope_base,
                arch: c.attn,
            },
            n_expert: ne,
            n_used: k,
            norm: c.norm,
            shared_ffn: nsh,
            embed: EmbedSpec {
                kind: embed_kind,
                table: embed_data,
                tied,
            },
            out_norm,
            head_kind,
            head_w,
            layers,
        })
    }

    /// The attention shape of the layers at `kv_capacity` cells.
    #[must_use]
    pub fn shape_at(&self, kv_capacity: usize) -> LayerShape {
        LayerShape {
            max_ctx: kv_capacity,
            ..self.layer
        }
    }

    /// The MoE shape of every layer (all layers share it, S19-R041).
    #[must_use]
    pub fn moe_shape(&self, kv_capacity: usize) -> MoeShape {
        MoeShape {
            layer: self.shape_at(kv_capacity),
            n_expert: self.n_expert,
            n_used: self.n_used,
            norm: self.norm,
            shared_ffn: self.shared_ffn,
            router: self
                .layers
                .first()
                .map_or(RouterType::F32, |l| l.router_type),
        }
    }

    /// The device bytes the stack will hold at `kv_capacity` cells (S19-R053), counted as the uploads and buffers of
    /// the stack do. Pure host arithmetic. This is [`Spec::plan_prefix`] at `K = N`.
    #[must_use]
    pub fn plan(&self, kv_capacity: usize) -> MemoryPlan {
        self.plan_prefix(kv_capacity, self.layers.len())
    }

    /// The device bytes of a stack of the first `k` layers (S19-R063). For `k = 0` nothing is held (no device stack).
    /// For `0 < k < N` the stack has no head: no head weights, no head norm, no logits; its readback is the residual
    /// and the routes. For `k = N` it is the full stack of S19-R053 (`plan()`). The caller checks `k <= N`; a larger `k`
    /// is the plan of all `N` layers.
    ///
    /// This is the one-stack shape. A staged device (ADR 0018 option (1), the expert cache) builds one stack per device
    /// layer and so allocates one arena per layer: use [`Self::plan_prefix_staged`] for it.
    #[must_use]
    pub fn plan_prefix(&self, kv_capacity: usize, k: usize) -> MemoryPlan {
        let n = self.layers.len();
        if k == 0 || n == 0 {
            return MemoryPlan::default();
        }
        let head = k >= n;
        let l = self.shape_at(kv_capacity);
        let (e, hd, nkv) = (l.n_embd as u64, l.head_dim as u64, l.n_kv_head as u64);
        let mut weights = 0u64;
        let mut kv = 0u64;
        let mut per_layer = 0u64;
        for lay in self.layers.iter().take(k) {
            weights += padded(4 * lay.attn_norm.len() as u64)
                + padded(4 * lay.q_norm.len() as u64)
                + padded(4 * lay.k_norm.len() as u64)
                + padded(4 * lay.ffn_norm.len() as u64);
            weights += padded(lay.q.len() as u64)
                + padded(lay.k.len() as u64)
                + padded(lay.v.len() as u64)
                + padded(lay.o.len() as u64);
            for b in [&lay.bias_q, &lay.bias_k, &lay.bias_v] {
                if !b.is_empty() {
                    weights += padded(4 * b.len() as u64);
                }
            }
            weights += padded(lay.router.len() as u64)
                + padded(lay.gate.len() as u64)
                + padded(lay.up.len() as u64)
                + padded(lay.down.len() as u64);
            if let Some(sh) = &lay.shared {
                weights += padded(4 * sh.gate_inp.len() as u64)
                    + padded(sh.gate.len() as u64)
                    + padded(sh.up.len() as u64)
                    + padded(sh.down.len() as u64);
            }
            kv += 2 * (l.max_ctx as u64) * nkv * hd * 4;
            per_layer += 4 * e; // the residual output of the layer
        }
        // the expert ids and weights of every device MoE layer (2 * k words each)
        let sum_k = (k * self.n_used) as u64;
        // the embedding table is on the device whenever a device layer runs (S19-R060, the device gathers)
        weights += padded(self.embed.table.len() as u64);
        if head {
            if !self.embed.tied {
                weights += padded(self.head_w.len() as u64);
            }
            weights += padded(4 * self.out_norm.len() as u64);
        }
        let arena = Scratch::planned_bytes(self.arena_dims(kv_capacity));
        per_layer += 2 * sum_k * 4 // ids and weights
            + 4 * e // the input embedding (x_in)
            + 4; // the token id
        // the readback buffer and its staging copy: the token, its logit and the ids (full stack), or the residual and
        // the ids (prefix)
        per_layer += if head {
            4 * self.n_vocab as u64 // logits
                + 2 * (2 + sum_k) * 4
        } else {
            2 * (e + sum_k) * 4
        };
        MemoryPlan {
            weights,
            kv,
            arena,
            per_layer,
        }
    }

    /// [`Self::plan_prefix`] for a staged device (ADR 0018 option (1)): one stack per device layer, each with its own
    /// scratch arena, so the arena is counted `k` times. Without this the plan undercounts a staged device by that
    /// factor (the split check and the reported plan would both be too small).
    #[must_use]
    pub fn plan_prefix_staged(&self, kv_capacity: usize, k: usize) -> MemoryPlan {
        let mut plan = self.plan_prefix(kv_capacity, k);
        if k > 1 {
            plan.arena = plan.arena.saturating_mul(k as u64);
            // each stack also has its own readback buffer, staging copy (`(e + routes) * 4` each) and residual input
            // (`x_in`, `4 * e`); the one-stack plan counts them once
            let e = self.shape_at(kv_capacity).n_embd as u64;
            plan.per_layer = plan
                .per_layer
                .saturating_add((k as u64 - 1) * (2 * e + e) * 4);
        }
        plan
    }

    /// The largest `K` in `0..=N` whose [`Spec::plan_prefix`] fits `budget` (S19-R063, `Split::Auto`), by a scan from
    /// `N` down; `0` when no device layer fits (the CPU then runs alone). No monotonicity in `K` is assumed.
    #[must_use]
    pub fn largest_prefix(&self, kv_capacity: usize, budget: u64) -> usize {
        (0..=self.layers.len())
            .rev()
            .find(|&k| self.plan_prefix(kv_capacity, k).total() <= budget)
            .unwrap_or(0)
    }

    /// [`Self::largest_prefix`] with the staged arena count ([`Self::plan_prefix_staged`]).
    #[must_use]
    pub fn largest_prefix_staged(&self, kv_capacity: usize, budget: u64) -> usize {
        (0..=self.layers.len())
            .rev()
            .find(|&k| self.plan_prefix_staged(kv_capacity, k).total() <= budget)
            .unwrap_or(0)
    }

    /// The arena sizes of the stack: the maximum over its layers (S19-R039), as `Stack::new` computes them.
    #[must_use]
    pub(crate) fn arena_dims(&self, kv_capacity: usize) -> ScratchDims {
        self.moe_shape(kv_capacity).scratch_dims()
    }

    /// Checks the loader's own limits: the vocabulary and the cache capacity (S19-R055).
    ///
    /// # Errors
    /// [`LoadError::Unsupported`] for a vocabulary past the device's head limit.
    pub fn check_limits(&self, kv_capacity: usize) -> Result<(), LoadError> {
        if kv_capacity == 0 {
            return Err(LoadError::Unsupported("a KV capacity of 0 cells".into()));
        }
        if self.n_vocab == 0 || self.n_vocab > MAX_VOCAB {
            return Err(LoadError::Unsupported(format!(
                "vocabulary of {} rows is outside 1..={MAX_VOCAB}",
                self.n_vocab
            )));
        }
        Ok(())
    }
}

/// Attention and width values common to the layers of one family.
struct Common {
    n_vocab: usize,
    n_embd: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    n_expert: usize,
    n_used: usize,
    expert_ffn: usize,
    shared_ffn: usize,
    eps: f32,
    rope_base: f32,
    attn: AttnArch,
    norm: bool,
}
