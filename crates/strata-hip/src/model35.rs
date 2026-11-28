//! `qwen35moe` on the HIP device: GDN recurrent layers, gated full-attention layers and the shared-expert MoE
//! (spec S11-R013, ADR 0019).
//!
//! The graph mirrors `strata_engine::model::Qwen35Moe`: attention layers use QK norm + RoPE on the first `n_rot`
//! dimensions and a sigmoid output gate; recurrent layers run the causal conv, the L2 norms, the delta-rule recurrence
//! and the gated head norm; every layer ends in the renormalised top-k MoE with a `silu(z)/z` shared expert. The device
//! kernels use the CPU reference's orders (f64 RMS sums, the llama f32 dot, libm exp for the gates), so the synthetic
//! comparison is strict; imported kinds can be the exact F32/F16/BF16/Q8_0/K-quant/IQ2_XXS/IQ3_XXS path or the native
//! kernels for IQ4_XS/Q2_0.
#![allow(
    clippy::expect_used,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

mod mtp;
use mtp::Mtp35;
use rayon::prelude::*;
use strata_engine::attention::KvFormat;
use strata_engine::hadamard::{Hadamard, Transform};
use strata_engine::model::{Qwen35Moe, SeqState};
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::expert_place;
use crate::kvfmt::cell_bytes;
use crate::mat::{CHUNK_ROWS, Mat, f32_vec, model_error, silu_mul_rows};
use crate::shared_impl::expert_resize_methods;
use crate::shared_impl::{
    expert_slots_fn, forward_fn, prefill_moe_fn, take_expert_stats_fn, take_route_counts_fn,
};
use crate::{
    Buffer, ExpertCount, ExpertStats, Hip, HipError, RouteCounts, f32_buffer, f32_buffer_of,
};

/// The common hyperparameters and the GDN shape.
#[derive(Debug, Clone, Copy)]
pub struct Hp35 {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_head_kv: usize,
    /// Attention head dimension.
    pub head_dim: usize,
    /// Rotated dimensions per attention head.
    pub n_rot: usize,
    /// Experts per layer.
    pub n_expert: usize,
    /// Experts per token.
    pub n_expert_used: usize,
    /// Routed expert width.
    pub n_ff_exp: usize,
    /// Shared expert width (0 for a dense model).
    pub n_ff_shexp: usize,
    /// A dense model (`qwen35`, queue item Q1b): the FFN is one always-selected "expert" per layer (`n_expert` and
    /// `n_expert_used` are 1, `n_ff_exp` the dense width) with a zero router, and there is no shared expert.
    pub dense: bool,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// Convolution width (4).
    pub conv_kernel: usize,
    /// GDN state size (128).
    pub ssm_head_dim: usize,
    /// GDN key heads.
    pub n_k_heads: usize,
    /// GDN value heads.
    pub n_v_heads: usize,
    /// Every `interval`-th layer is full attention.
    pub interval: usize,
}

impl Hp35 {
    /// `2 * key_dim + value_dim`.
    #[must_use]
    pub fn conv_dim(&self) -> usize {
        2 * self.n_k_heads * self.ssm_head_dim + self.n_v_heads * self.ssm_head_dim
    }
    /// `n_v_heads * head_dim`.
    #[must_use]
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.ssm_head_dim
    }
    /// Whether layer `il` is full attention (the CPU engine's `(il + 1) % interval != 0` rule is the inverse).
    #[must_use]
    pub fn is_attention(&self, il: usize) -> bool {
        (il + 1).is_multiple_of(self.interval)
    }
}

/// The MoE tensors of one layer.
pub(crate) struct Moe35 {
    pub(crate) router: Mat,
    pub(crate) gate: Mat,
    pub(crate) up: Mat,
    pub(crate) down: Mat,
    pub(crate) sh_gate: Mat,
    pub(crate) sh_up: Mat,
    pub(crate) sh_down: Mat,
    pub(crate) sh_gate_inp: Mat,
    /// A dense layer: the one routed "expert" is the whole FFN and the shared expert (zero stubs here) is skipped.
    pub(crate) dense: bool,
}

/// One attention layer's device tensors.
struct Attn35 {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
}

/// One GDN layer's device tensors.
struct Linear35 {
    qkv: Mat,
    gate: Mat,
    conv_w: Buffer,
    dt_bias: Buffer,
    a: Buffer,
    beta: Mat,
    alpha: Mat,
    norm: Buffer,
    out: Mat,
}

/// One layer's mixer.
enum Mixer35 {
    Attn(Box<Attn35>),
    Linear(Box<Linear35>),
}

/// One layer.
/// The three routed-expert matrices of a layer, for the resize passes.
fn resize_mats(layer: &mut Layer35) -> [&mut Mat; 3] {
    [&mut layer.moe.gate, &mut layer.moe.up, &mut layer.moe.down]
}

struct Layer35 {
    attn_norm: Buffer,
    post_norm: Buffer,
    mixer: Mixer35,
    moe: Moe35,
}

/// The KV cache of one attention layer.
pub(crate) struct Kv35 {
    pub(crate) k: Buffer,
    pub(crate) v: Buffer,
}

/// The recurrent state of one GDN layer.
pub(crate) struct Gdn35 {
    pub(crate) conv: Buffer,
    pub(crate) s: Buffer,
}

/// The activation buffers.
struct Work35 {
    token: Buffer,
    x: Buffer,
    cur: Buffer,
    /// The Hadamard-transformed copy of `cur` (folded files only; `cur` stays raw for the unfolded gate matrices).
    hx: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    qfull: Buffer,
    q: Buffer,
    gate_a: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    k: Buffer,
    att: Buffer,
    scores: Buffer,
    qkv: Buffer,
    z: Buffer,
    beta_raw: Buffer,
    alpha_raw: Buffer,
    g: Buffer,
    beta: Buffer,
    conv_out: Buffer,
    delta: Buffer,
    normed: Buffer,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    scalar: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

/// The buffer shapes.
struct Shape35 {
    e: usize,
    n_head: usize,
    qdim: usize,
    kvdim: usize,
    vdim: usize,
    conv_dim: usize,
    n_v: usize,
    ff: usize,
    experts: usize,
    used: usize,
    vocab: usize,
    context: usize,
    q8_n: usize,
}

impl Work35 {
    fn new(hip: &Hip, s: &Shape35) -> Result<Self, HipError> {
        let f = |n: usize| f32_buffer(hip, n);
        Ok(Self {
            token: hip.alloc(4)?,
            x: f(s.e)?,
            cur: f(s.e)?,
            hx: f(s.e)?,
            mixed: f(s.e)?,
            ffn: f(s.e)?,
            tmp: f(s.e)?,
            gate: f(s.ff)?,
            up: f(s.ff)?,
            qfull: f(s.qdim)?,
            q: f(s.qdim / 2)?,
            gate_a: f(s.qdim / 2)?,
            kraw: f(s.kvdim)?,
            vraw: f(s.kvdim)?,
            k: f(s.kvdim)?,
            att: f(s.qdim / 2)?,
            scores: f(s.context * s.n_head)?,
            qkv: f(s.conv_dim)?,
            z: f(s.vdim)?,
            beta_raw: f(s.n_v)?,
            alpha_raw: f(s.n_v)?,
            g: f(s.n_v)?,
            beta: f(s.n_v)?,
            conv_out: f(s.conv_dim)?,
            delta: f(s.vdim)?,
            normed: f(s.vdim)?,
            logits: f(s.vocab)?,
            probs: f(s.experts)?,
            ids: hip.alloc(s.used * 4)?,
            wts: hip.alloc(s.used * 4)?,
            scalar: f(1)?,
            q8d: hip.alloc(s.q8_n.div_ceil(32) * 2)?,
            q8s: hip.alloc(s.q8_n.div_ceil(32) * 32)?,
        })
    }
}

/// The number of leading layers whose weights and state fit `budget` bytes; at least one.
///
/// # Errors
/// [`HipError::Unsupported`] when the first layer alone is over the budget.
pub fn plan_split(
    set: &GgufSet,
    context: usize,
    budget: u64,
    kv: KvFormat,
) -> Result<usize, HipError> {
    let cpu = Qwen35Moe::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    let bytes = |name: &str| -> u64 {
        set.tensor_info(name).map_or(0, |i| {
            (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
        })
    };
    let base = bytes("token_embd.weight")
        + bytes("output_norm.weight")
        + bytes("output.weight")
        + 64 * 1024 * 1024
        // the batched prompt path's 16-row score block over the cached cells
        + 16 * (hp.n_head * context) as u64 * 4;
    let h = Hp35 {
        n_layer: hp.n_layer,
        n_embd: hp.n_embd,
        n_head: hp.n_head,
        n_head_kv: hp.n_head_kv,
        head_dim: hp.head_dim,
        n_rot: hp.n_rot,
        n_expert: if hp.n_expert == 0 { 1 } else { hp.n_expert },
        n_expert_used: if hp.n_expert == 0 {
            1
        } else {
            hp.n_expert_used
        },
        n_ff_exp: if hp.n_expert == 0 {
            hp.n_ff
        } else {
            hp.n_ff_exp
        },
        n_ff_shexp: hp.n_ff_shexp,
        dense: hp.n_expert == 0,
        n_vocab: hp.n_vocab,
        eps: hp.eps,
        conv_kernel: hp.linear.conv_kernel,
        ssm_head_dim: hp.linear.head_dim,
        n_k_heads: hp.linear.n_k_heads,
        n_v_heads: hp.linear.n_v_heads,
        interval: hp.full_attention_interval,
    };
    let mut used = base;
    for il in 0..h.n_layer {
        let prefix = format!("blk.{il}.");
        let mut layer = 0u64;
        for name in set.tensor_names().filter(|n| n.starts_with(&prefix)) {
            layer += bytes(name);
        }
        if h.is_attention(il) {
            // the device cache is `kv_cache_buffer`'s: both sides in the configured format (this engine takes no window)
            layer += context as u64 * cell_bytes(kv, h.n_head_kv, h.head_dim);
        } else {
            layer += ((h.conv_kernel - 1) * h.conv_dim() * 4
                + h.n_v_heads * h.ssm_head_dim * h.ssm_head_dim * 4) as u64;
        }
        if used + layer > budget {
            if il == 0 {
                return Err(HipError::Unsupported(format!(
                    "one qwen35moe layer needs {layer} bytes and the HIP budget is {budget}"
                )));
            }
            return Ok(il);
        }
        used += layer;
    }
    Ok(h.n_layer)
}

impl<'a> HipQwen35<'a> {
    /// Loads the whole model.
    ///
    /// # Errors
    /// As [`Self::load_split`].
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let n = Qwen35Moe::load(set).map_err(model_error)?.hp.n_layer;
        Self::load_split(hip, set, context, n)
    }

    /// Loads the first `split` layers; the rest and the head run on the CPU when `split < n_layer`.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for rope scaling/imrope or a weight kind without a kernel; [`HipError::Invalid`] for a
    /// bad split or shape.
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        split: usize,
    ) -> Result<Self, HipError> {
        let mut cpu = Qwen35Moe::load(set).map_err(model_error)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = &cpu.hp;
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if split == 0 || split > hp.n_layer {
            return Err(HipError::Invalid(format!(
                "split {split} outside 1..={}",
                hp.n_layer
            )));
        }
        // `k_gdn_delta`/`k_gdn_delta_rows` update state rows with a 128-thread block: a wider state would be decayed
        // but only half-updated, silently. The CPU engine supports any width, so this is a device limit.
        if hp.linear.head_dim > 128 {
            return Err(HipError::Unsupported(format!(
                "ssm.state_size {} exceeds the 128-row GDN delta kernel",
                hp.linear.head_dim
            )));
        }
        let h = Hp35 {
            n_layer: hp.n_layer,
            n_embd: hp.n_embd,
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_rot: hp.n_rot,
            n_expert: if hp.n_expert == 0 { 1 } else { hp.n_expert },
            n_expert_used: if hp.n_expert == 0 {
                1
            } else {
                hp.n_expert_used
            },
            n_ff_exp: if hp.n_expert == 0 {
                hp.n_ff
            } else {
                hp.n_ff_exp
            },
            n_ff_shexp: hp.n_ff_shexp,
            dense: hp.n_expert == 0,
            n_vocab: hp.n_vocab,
            eps: hp.eps,
            conv_kernel: hp.linear.conv_kernel,
            ssm_head_dim: hp.linear.head_dim,
            n_k_heads: hp.linear.n_k_heads,
            n_v_heads: hp.linear.n_v_heads,
            interval: hp.full_attention_interval,
        };
        let sections = cpu.rope_sections().map(|s| {
            let mut bytes = Vec::with_capacity(16);
            for v in s {
                bytes.extend_from_slice(&(v as i32).to_le_bytes());
            }
            bytes
        });
        let sections = match sections {
            Some(bytes) => Some(hip.buffer(&bytes)?),
            None => None,
        };
        let scaling = cpu.rope_scaling();
        let theta_scale = (scaling.freq_base as f32).powf(-2.0 / h.n_rot as f32);
        let (e, ne, nff, nsh, nv) = (h.n_embd, h.n_expert, h.n_ff_exp, h.n_ff_shexp, h.n_vocab);
        let shape = Shape35 {
            e,
            n_head: h.n_head,
            qdim: 2 * h.head_dim * h.n_head,
            kvdim: h.n_head_kv * h.head_dim,
            vdim: h.value_dim(),
            conv_dim: h.conv_dim(),
            n_v: h.n_v_heads,
            ff: nff.max(nsh),
            experts: ne,
            used: h.n_expert_used,
            vocab: nv,
            context,
            q8_n: e
                .max(h.value_dim())
                .max(h.conv_dim())
                .max(2 * h.head_dim * h.n_head)
                // the MoE paths quantise the expert and shared-expert FFN widths into this scratch
                .max(h.n_ff_exp)
                .max(h.n_ff_shexp),
        };
        let tok_embd = Mat::load(&hip, set, "token_embd.weight", e, nv, 1)?;
        let hd = HdSites::load(&hip, set, &h)?;
        // a rotated (latent) embedding table is mapped back on the host, so it never takes the device gather
        let embed_host = if hd.as_ref().is_none_or(|x| x.embed.is_none())
            && matches!(
                tok_embd.kind,
                GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0
            ) {
            None
        } else {
            Some(
                set.tensor_data("token_embd.weight")
                    .map_err(|err| HipError::Invalid(format!("token_embd.weight: {err}")))?,
            )
        };
        let (output_norm, output) = if split == h.n_layer {
            let norm = f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?;
            let output = if set.tensor_info("output.weight").is_some() {
                Some(Mat::load(&hip, set, "output.weight", e, nv, 1)?)
            } else {
                None
            };
            (Some(norm), output)
        } else {
            (None, None)
        };
        // ADR 0021 stage 2: with a profile, the device layers' experts are placed one by one (None: as before)
        let device: Vec<bool> = (0..h.n_layer).map(|il| il < split).collect();
        let ((layers, kv, gdn), planned) =
            expert_place::load_placed(&hip, set, &device, ne, |planned| {
                let mut layers = Vec::with_capacity(split);
                let mut kv = Vec::with_capacity(split);
                let mut gdn = Vec::with_capacity(split);
                for il in 0..split {
                    let t = |name: &str| format!("blk.{il}.{name}");
                    let mixer = if h.is_attention(il) {
                        kv.push(Some(Kv35 {
                            k: hip.kv_cache_buffer(
                                context,
                                h.n_head_kv,
                                h.head_dim,
                                crate::KvSide::Keys,
                            )?,
                            v: hip.kv_cache_buffer(
                                context,
                                h.n_head_kv,
                                h.head_dim,
                                crate::KvSide::Values,
                            )?,
                        }));
                        gdn.push(None);
                        Mixer35::Attn(Box::new(Attn35 {
                            q: Mat::load(
                                &hip,
                                set,
                                &t("attn_q.weight"),
                                e,
                                2 * h.head_dim * h.n_head,
                                1,
                            )?,
                            k: Mat::load(
                                &hip,
                                set,
                                &t("attn_k.weight"),
                                e,
                                h.head_dim * h.n_head_kv,
                                1,
                            )?,
                            v: Mat::load(
                                &hip,
                                set,
                                &t("attn_v.weight"),
                                e,
                                h.head_dim * h.n_head_kv,
                                1,
                            )?,
                            o: Mat::load(
                                &hip,
                                set,
                                &t("attn_output.weight"),
                                h.head_dim * h.n_head,
                                e,
                                1,
                            )?,
                            q_norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("attn_q_norm.weight"), h.head_dim)?,
                            )?,
                            k_norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("attn_k_norm.weight"), h.head_dim)?,
                            )?,
                        }))
                    } else {
                        kv.push(None);
                        gdn.push(Some(Gdn35 {
                            conv: f32_buffer(&hip, (h.conv_kernel - 1) * shape.conv_dim)?,
                            s: f32_buffer(&hip, h.n_v_heads * h.ssm_head_dim * h.ssm_head_dim)?,
                        }));
                        Mixer35::Linear(Box::new(Linear35 {
                            qkv: Mat::load(&hip, set, &t("attn_qkv.weight"), e, shape.conv_dim, 1)?,
                            gate: Mat::load(&hip, set, &t("attn_gate.weight"), e, shape.vdim, 1)?,
                            conv_w: f32_buffer_of(
                                &hip,
                                &f32_vec(
                                    set,
                                    &t("ssm_conv1d.weight"),
                                    h.conv_kernel * shape.conv_dim,
                                )?,
                            )?,
                            dt_bias: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("ssm_dt.bias"), h.n_v_heads)?,
                            )?,
                            a: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_a"), h.n_v_heads)?)?,
                            beta: Mat::load(&hip, set, &t("ssm_beta.weight"), e, h.n_v_heads, 1)?,
                            alpha: Mat::load(&hip, set, &t("ssm_alpha.weight"), e, h.n_v_heads, 1)?,
                            norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("ssm_norm.weight"), h.ssm_head_dim)?,
                            )?,
                            out: Mat::load(&hip, set, &t("ssm_out.weight"), shape.vdim, e, 1)?,
                        }))
                    };
                    let moe = if h.dense {
                        // a dense layer: the FFN is the one expert (zero router, weight one), no shared expert; the
                        // shared matrices are one-row zero stubs that no path touches
                        Moe35 {
                            router: Mat::zeros_f32(&hip, e, ne)?,
                            gate: Mat::load(&hip, set, &t("ffn_gate.weight"), e, nff, 1)?,
                            up: Mat::load(&hip, set, &t("ffn_up.weight"), e, nff, 1)?,
                            down: Mat::load(&hip, set, &t("ffn_down.weight"), nff, e, 1)?,
                            sh_gate: Mat::zeros_f32(&hip, e, 1)?,
                            sh_up: Mat::zeros_f32(&hip, e, 1)?,
                            sh_down: Mat::zeros_f32(&hip, 1, e)?,
                            sh_gate_inp: Mat::zeros_f32(&hip, e, 1)?,
                            dense: true,
                        }
                    } else {
                        Moe35 {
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
                            sh_gate: Mat::load(&hip, set, &t("ffn_gate_shexp.weight"), e, nsh, 1)?,
                            sh_up: Mat::load(&hip, set, &t("ffn_up_shexp.weight"), e, nsh, 1)?,
                            sh_down: Mat::load(&hip, set, &t("ffn_down_shexp.weight"), nsh, e, 1)?,
                            sh_gate_inp: Mat::load(
                                &hip,
                                set,
                                &t("ffn_gate_inp_shexp.weight"),
                                e,
                                1,
                                1,
                            )?,
                            dense: false,
                        }
                    };
                    layers.push(Layer35 {
                        attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                        post_norm: f32_buffer_of(
                            &hip,
                            &f32_vec(set, &t("post_attention_norm.weight"), e)?,
                        )?,
                        mixer,
                        moe,
                    });
                }
                Ok((layers, kv, gdn))
            })?;
        let work = Work35::new(&hip, &shape)?;
        let cpu_state = cpu.new_state_with(hip.kv_format());
        // device allocations are not zeroed: the recurrent and PLE state starts from zeros, as after `reset`
        let exact = tok_embd.exact()
            && output.as_ref().is_none_or(Mat::exact)
            && layers.iter().all(|l| {
                let mixer = match &l.mixer {
                    Mixer35::Attn(a) => [&a.q, &a.k, &a.v, &a.o].iter().all(|m| m.exact()),
                    Mixer35::Linear(x) => [&x.qkv, &x.gate, &x.beta, &x.alpha, &x.out]
                        .iter()
                        .all(|m| m.exact()),
                };
                let m = &l.moe;
                mixer
                    && [
                        &m.router,
                        &m.gate,
                        &m.up,
                        &m.down,
                        &m.sh_gate,
                        &m.sh_up,
                        &m.sh_down,
                        &m.sh_gate_inp,
                    ]
                    .iter()
                    .all(|m| m.exact())
            });
        // ADR 0034: big prompt chunks of a MoE model run the routed experts as grouped tiles; every device layer must qualify
        let grouped = !h.dense
            && exact
            && hip.chunk_rows() > CHUNK_ROWS
            && layers.iter().all(|l| {
                let mixer = match &l.mixer {
                    Mixer35::Attn(a) => [&a.q, &a.k, &a.v, &a.o].iter().all(|m| m.fast_rows_ok()),
                    Mixer35::Linear(x) => [&x.qkv, &x.gate, &x.beta, &x.alpha, &x.out]
                        .iter()
                        .all(|m| m.fast_rows_ok()),
                };
                let m = &l.moe;
                mixer
                    && [&m.gate, &m.up, &m.down].iter().all(|m| m.grouped_ok())
                    && [&m.router, &m.sh_gate, &m.sh_up, &m.sh_down, &m.sh_gate_inp]
                        .iter()
                        .all(|m| m.fast_rows_ok())
            });
        // the placement of every device layer's routed experts (S23-R018): fixed at load
        // a per-expert placement counts its uses on the device (ADR 0021 D9): the per-tensor count stays off
        let mut experts = ExpertCount::new(hip.expert_offload_set() && planned.is_none());
        for l in &layers {
            experts.add_layer(
                h.n_expert_used as u64,
                [
                    l.moe.gate.placement(),
                    l.moe.up.placement(),
                    l.moe.down.placement(),
                ],
            );
        }
        let placed = planned.as_ref().map(expert_place::Account::new);
        let routes = RouteCounts::new(&hip, h.n_layer, ne)?;
        // A folded Bonsai file runs on the int8 matrix cores already (not bit for bit with the CPU engine), so its attention takes the
        // half-precision matrix-core kernel for decode and windows as well as prompt chunks, with one partial record per sweep of
        // 2048 cells for a prompt chunk (the partials no longer grow by a float per cell: a 128k prompt keeps its 256-row chunks).
        let bonsai_attn = hd.is_some() && hip.fast_matvec();
        if bonsai_attn {
            hip.set_attn_matrix_core_rows(1);
        }
        let chunk = if exact {
            Some(Chunk35::new(&hip, &shape, &h, grouped, bonsai_attn)?)
        } else {
            None
        };
        // the decode lane: a folded file fully on the device whose every matrix (the head included) takes the native kernels
        let lane_ok = hd.is_some()
            && chunk.is_some()
            && split == h.n_layer
            && hip.fast_matvec()
            && std::env::var_os("STRATA_BONSAI_LANE").is_none_or(|v| v != "0")
            && output.as_ref().unwrap_or(&tok_embd).has_plain()
            && layers.iter().all(|l| {
                let mixer = match &l.mixer {
                    Mixer35::Attn(a) => [&a.q, &a.k, &a.v, &a.o].iter().all(|m| m.has_plain()),
                    Mixer35::Linear(x) => [&x.qkv, &x.gate, &x.out].iter().all(|m| m.has_plain()),
                };
                mixer
                    && [&l.moe.gate, &l.moe.up, &l.moe.down]
                        .iter()
                        .all(|m| m.has_plain())
            });
        let lane = if lane_ok {
            Some(Lane35::new(&hip, &shape, &h)?)
        } else {
            None
        };
        let needs_q8 = output.as_ref().unwrap_or(&tok_embd).needs_q8_0_input()
            || layers.iter().any(|l| {
                let mixer = match &l.mixer {
                    Mixer35::Attn(a) => [&a.q, &a.k, &a.v, &a.o]
                        .iter()
                        .any(|m| m.needs_q8_0_input()),
                    Mixer35::Linear(x) => [&x.qkv, &x.gate, &x.beta, &x.alpha, &x.out]
                        .iter()
                        .any(|m| m.needs_q8_0_input()),
                };
                let m = &l.moe;
                mixer
                    || [
                        &m.router,
                        &m.gate,
                        &m.up,
                        &m.down,
                        &m.sh_gate,
                        &m.sh_up,
                        &m.sh_down,
                        &m.sh_gate_inp,
                    ]
                    .iter()
                    .any(|m| m.needs_q8_0_input())
            });
        let mut model = Self {
            cpu,
            cpu_state,
            hip,
            context,
            split,
            phase_ns: [0; 4],
            experts,
            routes,
            placed,
            theta_scale,
            sections,
            tok_embd,
            embed_host,
            hd,
            lane,
            win: None,
            mtp: None,
            capture_h: false,
            cap_h: Vec::new(),
            needs_q8,
            output_norm,
            output,
            layers,
            kv,
            gdn,
            work,
            chunk,
            shape,
            hp: h,
            pos: 0,
        };
        if model.hp.dense {
            // the one expert of a dense layer: id 0, weight 1.0, for every row and slot (the router is skipped)
            let hip = &model.hip;
            let ones = |b: &Buffer| vec![1.0f32; b.bytes / 4];
            hip.upload(&model.work.ids, &vec![0u8; model.work.ids.bytes])?;
            hip.upload_f32(&model.work.wts, &ones(&model.work.wts))?;
            if let Some(c) = &model.chunk {
                hip.upload(&c.ids, &vec![0u8; c.ids.bytes])?;
                hip.upload_f32(&c.wts, &ones(&c.wts))?;
            }
        }
        model.reset()?;
        Ok(model)
    }

    /// Whether prompts and tokens take the token-batched device path (every matrix has an exact kernel, and for
    /// `qwen4exp` the whole model is on the device).
    #[must_use]
    pub fn token_batched(&self) -> bool {
        self.chunk.is_some()
    }

    /// The token rows one batched chunk carries (1 without the token-batched path; above 16 only when the grouped expert launch serves
    /// prompt chunks, ADR 0034).
    #[must_use]
    pub fn chunk_capacity(&self) -> usize {
        self.chunk.as_ref().map_or(1, |c| c.cap)
    }

    /// The seconds the per-token step spent in `[embed, layers_device, layers_cpu, head]` since the last call, then zero
    /// (S23-R010). `layers_device` covers the host embedding (when the table is read on the host), the device layers
    /// and, at `K = N`, the device head, each up to a readback; the prompt prefill is not reported by the server's timer.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }

    take_expert_stats_fn! {
    /// The routed-expert counts since the last call, then zero (S23-R018); `None` without an expert budget.
    }

    take_route_counts_fn!();

    expert_slots_fn! {
    /// The expert slots of the profile: device layers whose experts are all in video memory, times the experts per
    /// layer. Zero unless counting is on.
    #[must_use]
    }

    expert_resize_methods!(direct, resize_mats);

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

    /// Drops the sequence state (KV cells are overwritten; the GDN conv and recurrent state are zeroed).
    ///
    /// # Errors
    /// [`HipError::Hip`] when a zeroing launch fails. The sequence must then be reloaded: `hipMalloc` does not promise
    /// zeroed memory, and the next token would read whatever the allocation held.
    pub fn reset(&mut self) -> Result<(), HipError> {
        self.pos = 0;
        self.mtp_reset();
        // the host state is read only for the layers from `split` on (the others are placeholders that keep the layer indexes), so
        // a model wholly on the device has nothing to rebuild: a fresh state costs about 30 ms per request
        if self.split < self.hp.n_layer {
            self.cpu_state = self.cpu.new_state_with(self.hip.kv_format());
        } else {
            self.cpu_state.pos = 0;
        }
        for s in self.gdn.iter().flatten() {
            self.hip
                .fill_zero(&s.conv, (self.hp.conv_kernel - 1) * self.shape.conv_dim)?;
            self.hip.fill_zero(
                &s.s,
                self.hp.n_v_heads * self.hp.ssm_head_dim * self.hp.ssm_head_dim,
            )?;
        }
        Ok(())
    }

    /// Whether verify windows (batched rows with rewind points) are available: a folded file on the decode lane, every layer
    /// on the device.
    #[must_use]
    pub fn can_window(&self) -> bool {
        self.lane.is_some() && self.split == self.hp.n_layer && self.hp.ssm_head_dim == 128
    }

    /// Allocates the rewind points for windows of up to `w` rows (2 to 8): per delta-net layer `w` states plus the conv
    /// history, about 155 MB per row of window on the 27B model. Idempotent for the same or a smaller `w`.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] when windows are not available ([`Self::can_window`]); a device allocation failure.
    pub fn arm_window(&mut self, w: usize) -> Result<(), HipError> {
        if !self.can_window() || !(2..=8).contains(&w) {
            return Err(HipError::Unsupported(
                "verify windows need a folded dense file on the device lane and 2 to 8 rows".into(),
            ));
        }
        if self.win.as_ref().is_some_and(|x| x.w >= w) {
            return Ok(());
        }
        self.win = None;
        let s_len = self.hp.n_v_heads * self.hp.ssm_head_dim * self.hp.ssm_head_dim;
        let conv_len = (self.hp.conv_kernel - 1) * self.shape.conv_dim;
        let (mut s, mut cp, mut ch) = (Vec::new(), Vec::new(), Vec::new());
        for g in &self.gdn {
            if g.is_some() {
                s.push(Some(self.hip.alloc(w * s_len * 4)?));
                cp.push(Some(self.hip.alloc(conv_len * 4)?));
                ch.push(Some(self.hip.alloc(w * self.shape.conv_dim * 4)?));
            } else {
                s.push(None);
                cp.push(None);
                ch.push(None);
            }
        }
        self.win = Some(Win35 {
            w,
            s,
            conv_pre: cp,
            conv_hist: ch,
            logits: self.hip.alloc(w * self.shape.vocab * 4)?,
            active: false,
            base: 0,
            rows: 0,
            out_logits: Vec::new(),
            out_h: Vec::new(),
        });
        Ok(())
    }

    /// Reads `tokens` like [`Self::prefill`] and returns the final normed hidden state of every one of them (`n * n_embd` values,
    /// row after row): the MTP draft head's input for these positions. Needs the chunk path.
    ///
    /// # Errors
    /// As [`Self::prefill`]; [`HipError::Unsupported`] without the token-batched path.
    pub fn prefill_h(&mut self, tokens: &[u32]) -> Result<Vec<f32>, HipError> {
        if self.chunk.is_none() {
            return Err(HipError::Unsupported(
                "no token-batched path for this model".into(),
            ));
        }
        self.cap_h.clear();
        self.capture_h = true;
        let r = self.prefill(tokens);
        self.capture_h = false;
        r?;
        Ok(std::mem::take(&mut self.cap_h))
    }

    /// Whether [`Self::arm_window`] has run.
    #[must_use]
    pub fn window_armed(&self) -> bool {
        self.win.is_some()
    }

    /// A verify window: `tokens` (1 up to the armed size) as one batched step. Returns the logits after every row and the final
    /// normed hidden state of every row (`n * vocab` and `n * n_embd` values), and keeps the rewind points so
    /// [`Self::rewind_window`] can return to the state after any prefix of the rows.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] when not armed or the window is too long; as [`Self::forward`].
    pub fn window_rows(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), HipError> {
        let n = tokens.len();
        let base = self.pos;
        match self.win.as_mut() {
            Some(w) if (1..=w.w).contains(&n) => {
                w.active = true;
                w.base = base;
                w.rows = n;
            }
            _ => {
                return Err(HipError::Unsupported(
                    "the verify window is not armed or longer than armed".into(),
                ));
            }
        }
        let r = self.step_rows(tokens, true);
        let w = self.win.as_mut().expect("armed above");
        w.active = false;
        r?;
        Ok((
            std::mem::take(&mut w.out_logits),
            std::mem::take(&mut w.out_h),
        ))
    }

    /// Returns to the state after the first `kept` rows of the last [`Self::window_rows`] (`kept` 0 = before it; the full
    /// window needs no rewind): the delta-net states and conv states are put back from the rewind points and the position
    /// is reset (the attention cells past it are dead).
    ///
    /// # Errors
    /// [`HipError::Invalid`] without a window or for `kept` past its rows; a device error.
    pub fn rewind_window(&mut self, kept: usize) -> Result<(), HipError> {
        let hip = &self.hip;
        let w = self
            .win
            .as_ref()
            .ok_or_else(|| HipError::Invalid("no verify window to rewind".into()))?;
        if w.rows == 0 || kept >= w.rows {
            return Err(HipError::Invalid(format!(
                "rewind to {kept} rows of a window of {}",
                w.rows
            )));
        }
        let s_len = self.hp.n_v_heads * self.hp.ssm_head_dim * self.hp.ssm_head_dim;
        let cd = self.shape.conv_dim;
        let ck = self.hp.conv_kernel - 1;
        for (il, g) in self.gdn.iter().enumerate() {
            let Some(g) = g else { continue };
            hip.copy_span(
                w.s[il].as_ref().expect("window state"),
                kept * s_len,
                &g.s,
                0,
                s_len,
            )?;
            // the new conv state is rows `kept .. kept + ck` of [conv before the window, the window's conv inputs]
            let (pre, hist) = (
                w.conv_pre[il].as_ref().expect("window conv"),
                w.conv_hist[il].as_ref().expect("window conv"),
            );
            let from_pre = ck.saturating_sub(kept).min(ck);
            if from_pre > 0 {
                hip.copy_span(pre, kept * cd, &g.conv, 0, from_pre * cd)?;
            }
            if from_pre < ck {
                let first = (kept + from_pre).saturating_sub(ck);
                hip.copy_span(
                    hist,
                    first * cd,
                    &g.conv,
                    from_pre * cd,
                    (ck - from_pre) * cd,
                )?;
            }
        }
        self.pos = w.base + kept;
        Ok(())
    }

    forward_fn! {
    /// Runs one token.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a device fault.
    }

    prefill_moe_fn!();

    fn shape_vocab(&self) -> usize {
        self.shape.vocab
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
        let s = &self.shape;
        let t0 = std::time::Instant::now();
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
            if let Some(t) = self.hd.as_ref().and_then(|x| x.embed) {
                row = t.apply(&row);
            }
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
        let kvs = &mut self.kv;
        let gdns = &mut self.gdn;
        for (il, layer) in layers.iter().enumerate() {
            let q8 = Some((&w.q8d, &w.q8s));
            hip.rms_norm(&w.x, &layer.attn_norm, s.e, self.hp.eps, &w.cur)?;
            let xin = match &self.hd {
                Some(hd) => {
                    hd.norm.apply(hip, &w.cur, &w.hx, 1)?;
                    &w.hx
                }
                None => &w.cur,
            };
            hip.quantize_q8_0(xin, &w.q8d, &w.q8s, s.e)?;
            match &layer.mixer {
                Mixer35::Attn(a) => {
                    a.q.matvec(hip, None, xin, q8, &w.qfull)?;
                    a.k.matvec(hip, None, xin, q8, &w.kraw)?;
                    a.v.matvec(hip, None, xin, q8, &w.vraw)?;
                    hip.split_qgate(&w.qfull, &w.q, &w.gate_a, self.hp.n_head, self.hp.head_dim)?;
                    hip.qk_norm_rope(
                        &w.q,
                        &a.q_norm,
                        self.hp.n_head,
                        self.hp.head_dim,
                        self.hp.n_rot,
                        self.hp.eps,
                        pos as u32,
                        self.theta_scale,
                        self.sections.as_ref(),
                        &w.q,
                    )?;
                    hip.qk_norm_rope(
                        &w.kraw,
                        &a.k_norm,
                        self.hp.n_head_kv,
                        self.hp.head_dim,
                        self.hp.n_rot,
                        self.hp.eps,
                        pos as u32,
                        self.theta_scale,
                        self.sections.as_ref(),
                        &w.k,
                    )?;
                    let cache = kvs[il].as_ref().expect("attention layer cache");
                    hip.kv_append(
                        &w.k,
                        &w.vraw,
                        &cache.k,
                        &cache.v,
                        self.hp.n_head_kv,
                        self.hp.head_dim,
                        pos,
                    )?;
                    hip.attention(
                        &w.q,
                        &cache.k,
                        &cache.v,
                        Some(&w.gate_a),
                        None,
                        pos + 1,
                        self.hp.n_head,
                        self.hp.n_head_kv,
                        self.hp.head_dim,
                        &w.scores,
                        &w.att,
                    )?;
                    if let Some(hd) = &self.hd {
                        hd.att.apply(hip, &w.att, &w.att, 1)?;
                    }
                    hip.quantize_q8_0(&w.att, &w.q8d, &w.q8s, self.hp.head_dim * self.hp.n_head)?;
                    a.o.matvec(hip, None, &w.att, q8, &w.mixed)?;
                }
                Mixer35::Linear(l) => {
                    l.qkv.matvec(hip, None, xin, q8, &w.qkv)?;
                    l.gate.matvec(hip, None, xin, q8, &w.z)?;
                    // the two gate matrices are never folded: they read the raw normed activation (loader-checked float kinds)
                    l.beta.matvec(hip, None, &w.cur, q8, &w.beta_raw)?;
                    l.alpha.matvec(hip, None, &w.cur, q8, &w.alpha_raw)?;
                    // the gates stay on the device (the glibc `exp`/`log` port: bit-identical to the host values)
                    hip.gdn_gates_rows(
                        &w.beta_raw,
                        &w.alpha_raw,
                        &l.dt_bias,
                        &l.a,
                        &w.beta,
                        &w.g,
                        self.hp.n_v_heads,
                        1,
                    )?;
                    let state = gdns[il].as_ref().expect("GDN layer state");
                    hip.gdn_conv(
                        &state.conv,
                        &w.qkv,
                        &l.conv_w,
                        &w.conv_out,
                        s.conv_dim,
                        self.hp.conv_kernel,
                    )?;
                    let key = self.hp.n_k_heads * self.hp.ssm_head_dim;
                    hip.gdn_l2_at(
                        &w.conv_out,
                        0,
                        self.hp.n_k_heads,
                        self.hp.ssm_head_dim,
                        self.hp.eps,
                    )?;
                    hip.gdn_l2_at(
                        &w.conv_out,
                        key * 4,
                        self.hp.n_k_heads,
                        self.hp.ssm_head_dim,
                        self.hp.eps,
                    )?;
                    let scale = 1.0 / (self.hp.ssm_head_dim as f32).sqrt();
                    hip.gdn_scale_at(&w.conv_out, 0, key, scale)?;
                    hip.gdn_delta_at(
                        &state.s,
                        &w.conv_out,
                        0,
                        key * 4,
                        2 * key * 4,
                        &w.g,
                        &w.beta,
                        &w.delta,
                        self.hp.n_v_heads,
                        self.hp.n_k_heads,
                        self.hp.ssm_head_dim,
                    )?;
                    hip.gdn_norm_gate(
                        &w.delta,
                        &w.z,
                        &l.norm,
                        self.hp.eps,
                        self.hp.n_v_heads,
                        self.hp.ssm_head_dim,
                        false,
                        &w.normed,
                    )?;
                    // a folded file reads the reordered, transformed gated output; the reorder needs another buffer
                    // (`delta` is spent once the gated norm has run)
                    let outin = match &self.hd {
                        Some(hd) => {
                            let dst = if hd.ssm.perm.is_some() {
                                &w.delta
                            } else {
                                &w.normed
                            };
                            hd.ssm.apply(hip, &w.normed, dst, 1)?;
                            dst
                        }
                        None => &w.normed,
                    };
                    hip.quantize_q8_0(outin, &w.q8d, &w.q8s, self.hp.value_dim())?;
                    l.out.matvec(hip, None, outin, q8, &w.mixed)?;
                }
            }
            hip.add_inplace(&w.mixed, &w.x, s.e)?;
            hip.rms_norm(&w.mixed, &layer.post_norm, s.e, self.hp.eps, &w.cur)?;
            let xin = match &self.hd {
                Some(hd) => {
                    hd.norm.apply(hip, &w.cur, &w.hx, 1)?;
                    &w.hx
                }
                None => &w.cur,
            };
            hip.quantize_q8_0(xin, &w.q8d, &w.q8s, s.e)?;
            moe_forward(
                hip,
                &layer.moe,
                xin,
                w,
                s,
                self.hp.n_ff_exp,
                self.hp.n_ff_shexp,
                self.hp.n_expert_used,
                self.routes.as_ref().map(|r| (r, il)),
                self.hd.as_ref().map(|x| &x.ffn),
            )?;
            hip.add_inplace(&w.mixed, &w.ffn, s.e)?;
            std::mem::swap(&mut w.x, &mut w.mixed);
        }
        if self.split < self.hp.n_layer {
            let mut hidden = hip.download_f32(&w.x, s.e)?;
            let t_dev = std::time::Instant::now();
            self.cpu
                .forward_layers(
                    &mut self.cpu_state,
                    &mut hidden,
                    self.split..self.hp.n_layer,
                    None,
                )
                .map_err(model_error)?;
            let t_cpu = std::time::Instant::now();
            let logits = if want_logits {
                self.cpu.head(&hidden, None).map_err(model_error)?
            } else {
                Vec::new()
            };
            // the tail's layers read the token's position from the CPU state: advance it once per token
            self.cpu.advance(&mut self.cpu_state);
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
        let xin = match &self.hd {
            Some(hd) => {
                hd.head.apply(hip, &w.cur, &w.hx, 1)?;
                &w.hx
            }
            None => &w.cur,
        };
        hip.quantize_q8_0(xin, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        head.matvec(hip, None, xin, q8, &w.logits)?;
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
        self.pos += 1;
        Ok(logits)
    }
}

/// Whether the delta rule of chunks and windows on a folded file uses the four-lane split (default yes; `STRATA_GDN_SPLIT=0` keeps
/// the one-thread-per-row kernel).
fn gdn_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_GDN_SPLIT").is_none_or(|v| v != "0"))
}

/// Whether the prompt path's delta rule runs in chunks of 16 tokens (`STRATA_GDN_CHUNK=1`; default NO: measured 24% slower than the
/// sequential four-lane kernel at pp2048, ai-docs/research/bonsai-2-5-hip.md "The chunked delta rule"). Same maths, another float order.
fn gdn_chunk() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_GDN_CHUNK").is_some_and(|v| v == "1"))
}

/// The fewest rows for which the chunked delta rule is used (a shorter piece is mostly one padded chunk).
const GDN_CHUNK_MIN: usize = 16;

/// The rewind points of a speculative verify window on a recurrent model (armed by [`HipQwen35::arm_window`]): per delta-net
/// layer the state before every window row (written by the delta-rule launch), the conv state before the window and the
/// window's conv inputs, so the model can return to the state after any prefix of the window without running it again.
struct Win35 {
    /// The most rows a window may have.
    w: usize,
    s: Vec<Option<Buffer>>,
    conv_pre: Vec<Option<Buffer>>,
    conv_hist: Vec<Option<Buffer>>,
    /// Logits of the rows of a window (`w * vocab` values).
    logits: Buffer,
    /// A window is being run: `step_rows` records the rewind points and returns every row's logits and hidden state.
    active: bool,
    /// The position the last window started at and its row count.
    base: usize,
    rows: usize,
    out_logits: Vec<f32>,
    out_h: Vec<f32>,
}

/// The Ternary Bonsai decode lane (up to eight rows on a folded dense file whose matrices all take the native Q8_1 kernels):
/// one fused launch per activation (norm or gated activation, Hadamard transform and Q8_1 quantisation) feeds every matrix
/// that reads it through [`Mat::matvec_pre`]. `STRATA_BONSAI_LANE=0` turns it off.
struct Lane35 {
    /// The normed hidden state (width `n_embd`).
    qe: Buffer,
    /// The attention output.
    qatt: Buffer,
    /// The delta net's gated output.
    qssm: Buffer,
    /// The FFN activation.
    qffn: Buffer,
}

impl Lane35 {
    fn new(hip: &Hip, s: &Shape35, h: &Hp35) -> Result<Self, HipError> {
        // up to a whole prompt chunk of rows (Q8_1 for windows, one scale per 128 values for chunks: the same bytes per value)
        let q = |width: usize| hip.alloc(Hip::q8_1_rows_bytes(width, 256));
        Ok(Self {
            qe: q(s.e)?,
            qatt: q(h.head_dim * h.n_head)?,
            qssm: q(s.vdim)?,
            qffn: q(h.n_ff_exp)?,
        })
    }
}

/// One Hadamard input transform on the device (S17-R009): the sign vector of the site's width and the block size, plus the
/// optional value-head reorder of `ssm_out`.
struct HdSite {
    width: usize,
    block: usize,
    signs: Option<Buffer>,
    perm: Option<(usize, usize, usize)>,
}

impl HdSite {
    fn new(hip: &Hip, t: &Transform) -> Result<Self, HipError> {
        let signs = match t.signs() {
            Some(v) => Some(f32_buffer_of(hip, v)?),
            None => None,
        };
        Ok(Self {
            width: t.width(),
            block: t.block(),
            signs,
            perm: t.perm(),
        })
    }

    /// `out = H (D x)` for `rows` rows. `out` may be `x` unless the site reorders.
    fn apply(&self, hip: &Hip, x: &Buffer, out: &Buffer, rows: usize) -> Result<(), HipError> {
        hip.hadamard_rows(
            x,
            self.signs.as_ref(),
            self.width,
            self.block,
            self.perm,
            out,
            rows,
        )
    }
}

/// The Hadamard transforms of a folded dense `qwen35` file (Ternary Bonsai), one per distinct activation: the normed
/// hidden state (attention, delta net and FFN inputs and the head), the attention output, the delta net's gated output
/// (with the reorder) and the FFN activation.
struct HdSites {
    norm: HdSite,
    att: HdSite,
    ssm: HdSite,
    ffn: HdSite,
    head: HdSite,
    /// The embedding table is stored in the rotated basis: each looked-up row is mapped back on the host.
    embed: Option<&'static Transform>,
}

impl HdSites {
    /// The sites of `set`, or `None` for an unfolded file.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a folded MoE file or a folded file where only some weights of one input are folded.
    fn load(hip: &Hip, set: &GgufSet, h: &Hp35) -> Result<Option<Self>, HipError> {
        let Some(hd) = Hadamard::from_gguf(set).map_err(model_error)? else {
            return Ok(None);
        };
        if !h.dense {
            return Err(HipError::Unsupported(
                "prism.hadamard: folded expert stacks are not implemented (qwen35moe)".into(),
            ));
        }
        let gdn = Some((h.n_v_heads, h.n_k_heads));
        let e = h.n_embd;
        let (att_w, ssm_w, ffn_w) = (h.head_dim * h.n_head, h.value_dim(), h.n_ff_exp);
        let site = |name: &str, width: usize| -> Result<HdSite, HipError> {
            let t = hd
                .input_for(name, width, gdn)
                .map_err(model_error)?
                .ok_or_else(|| {
                    HipError::Unsupported(format!(
                        "prism.hadamard: {name} is not listed as folded, but its input shares a transform"
                    ))
                })?;
            HdSite::new(hip, t)
        };
        // every weight that reads one activation must be folded, or the shared transform would corrupt the others; the delta
        // net's two gate matrices (`ssm_alpha`, `ssm_beta`) are the exception the format makes: float kinds, never folded,
        // reading the raw normed activation
        for il in 0..h.n_layer {
            let t = |n: &str| format!("blk.{il}.{n}.weight");
            let names: &[(&str, usize)] = if h.is_attention(il) {
                &[
                    ("attn_q", e),
                    ("attn_k", e),
                    ("attn_v", e),
                    ("attn_output", att_w),
                    ("ffn_gate", e),
                    ("ffn_up", e),
                    ("ffn_down", ffn_w),
                ]
            } else {
                for n in ["ssm_alpha", "ssm_beta"] {
                    let name = t(n);
                    let float = set.tensor_info(&name).is_some_and(|i| {
                        matches!(i.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
                    });
                    if !float || hd.input_for(&name, e, gdn).map_err(model_error)?.is_some() {
                        return Err(HipError::Unsupported(format!(
                            "prism.hadamard: {name} must be an unfolded float matrix"
                        )));
                    }
                }
                &[
                    ("attn_qkv", e),
                    ("attn_gate", e),
                    ("ssm_out", ssm_w),
                    ("ffn_gate", e),
                    ("ffn_up", e),
                    ("ffn_down", ffn_w),
                ]
            };
            for (n, w) in names {
                site(&t(n), *w)?;
            }
        }
        let head_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let attn_layer = h.interval.saturating_sub(1);
        Ok(Some(Self {
            norm: site("blk.0.ffn_gate.weight", e)?,
            att: site(&format!("blk.{attn_layer}.attn_output.weight"), att_w)?,
            ssm: site("blk.0.ssm_out.weight", ssm_w)?,
            ffn: site("blk.0.ffn_down.weight", ffn_w)?,
            head: site(head_name, e)?,
            embed: hd.row_for("token_embd.weight", e).map_err(model_error)?,
        }))
    }
}

/// The MoE half of one layer (renormalised top-k + shared expert with `silu(z)/z`).
#[allow(clippy::too_many_arguments)]
fn moe_forward(
    hip: &Hip,
    moe: &Moe35,
    xin: &Buffer,
    w: &Work35,
    s: &Shape35,
    n_ff: usize,
    n_sh: usize,
    used: usize,
    route: Option<(&RouteCounts, usize)>,
    hd: Option<&HdSite>,
) -> Result<(), HipError> {
    let q8 = Some((&w.q8d, &w.q8s));
    if !moe.dense {
        moe.router.matvec(hip, None, &w.cur, q8, &w.logits)?;
        hip.router(&w.logits, s.experts, used, true, &w.probs, &w.ids, &w.wts)?;
    }
    if let Some((r, il)) = route {
        r.note(hip, il, &w.ids, 1, used)?;
    }
    let ids = hip.download_i32(&w.ids, used)?;
    let wts = hip.download_f32(&w.wts, used)?;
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
        hip.quantize_q8_0(xin, &w.q8d, &w.q8s, s.e)?;
        moe.gate.matvec(hip, Some(expert), xin, q8, &w.gate)?;
        moe.up.matvec(hip, Some(expert), xin, q8, &w.up)?;
        hip.silu_mul(&w.gate, &w.up, n_ff)?;
        if let Some(hd) = hd {
            hd.apply(hip, &w.gate, &w.gate, 1)?;
        }
        hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_ff)?;
        moe.down.matvec(hip, Some(expert), &w.gate, q8, &w.tmp)?;
        hip.axpy_weight(&w.ffn, &w.tmp, weight, s.e)?;
    }
    if moe.dense {
        return Ok(());
    }
    hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
    moe.sh_gate.matvec(hip, None, &w.cur, q8, &w.gate)?;
    moe.sh_up.matvec(hip, None, &w.cur, q8, &w.up)?;
    hip.silu_mul(&w.gate, &w.up, n_sh)?;
    hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_sh)?;
    moe.sh_down.matvec(hip, None, &w.gate, q8, &w.tmp)?;
    moe.sh_gate_inp.matvec(hip, None, &w.cur, q8, &w.scalar)?;
    hip.axpy_silu_gate(&w.ffn, &w.tmp, &w.scalar, s.e, 1)?;
    Ok(())
}

/// A `qwen35moe` model on the HIP device.
pub struct HipQwen35<'a> {
    cpu: Qwen35Moe<'a>,
    cpu_state: SeqState,
    /// Nanoseconds the per-token step spent in `[embed, device, CPU layers, head]` since the last
    /// [`take_phase_secs`](Self::take_phase_secs) (S23-R010); read-only profiling, no numeric effect.
    phase_ns: [u64; 4],
    hip: Hip,
    context: usize,
    split: usize,
    theta_scale: f32,
    sections: Option<Buffer>,
    tok_embd: Mat,
    embed_host: Option<&'a [u8]>,
    /// The Hadamard transforms of a folded file (`None`: unfolded).
    hd: Option<HdSites>,
    /// The decode lane of a folded file (see [`Lane35`]).
    lane: Option<Lane35>,
    /// The verify-window rewind points ([`Self::arm_window`]); `None` until armed.
    win: Option<Win35>,
    /// The MTP draft head ([`Self::arm_mtp`]).
    mtp: Option<Mtp35>,
    /// Keep the final normed hidden state of every row a chunk step reads ([`Self::prefill_h`]).
    capture_h: bool,
    cap_h: Vec<f32>,
    /// Does any matrix read a Q8_0 quantisation of its input made outside the matrix (a kind without a native kernel)? When
    /// none does, the dense paths skip those launches: the native kernels quantise their own Q8_1.
    needs_q8: bool,
    output_norm: Option<Buffer>,
    output: Option<Mat>,
    layers: Vec<Layer35>,
    /// The routed-expert counts of the expert offload (S23-R018); counts nothing without an expert budget.
    experts: ExpertCount,
    /// The device routed-expert counters (S08-R013); `None` unless counting is on.
    routes: Option<RouteCounts>,
    /// The per-expert placement's accounting (ADR 0021 D9); `None` for the per-tensor placement.
    placed: Option<expert_place::Account>,
    kv: Vec<Option<Kv35>>,
    gdn: Vec<Option<Gdn35>>,
    work: Work35,
    /// Buffers of the token-batched path; `None` when some matrix has no exact kernel.
    chunk: Option<Chunk35>,
    shape: Shape35,
    hp: Hp35,
    pos: usize,
}

impl HipQwen35<'_> {
    /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`): the device's attention layers (their written
    /// cells in the stored format, as [`crate::dense_seq::kv_usage`] counts a dense cache) and the CPU layers' attention
    /// KV, each present when such a layer exists (a delta-net layer holds no KV, so a device of delta-net layers reports
    /// 0). Arithmetic on the position and the shapes: no readback.
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        let codes = self.hip.kv_format_codes();
        let (nkv, hd) = (self.hp.n_head_kv, self.hp.head_dim);
        let device: u64 = self
            .kv
            .iter()
            .flatten()
            .map(|_| crate::dense_seq::kv_cells_bytes(self.pos, codes, nkv, hd))
            .sum();
        let host: u64 = self.cpu_state.layers[self.split..]
            .iter()
            .map(|l| match l {
                strata_engine::model::LayerState::Attn(c) => c.bytes() as u64,
                strata_engine::model::LayerState::Linear(_)
                | strata_engine::model::LayerState::Dsv4(_)
                | strata_engine::model::LayerState::Dsv41(_) => 0,
            })
            .sum();
        strata_engine::attention::KvUsage {
            device: (self.split > 0).then_some(device),
            host: (self.split < self.hp.n_layer).then_some(host),
        }
    }

    /// A lower bound of the bytes a saved session of the sequence takes ([`Self::slot_state`] reads the attention caches back
    /// as f32 whatever their device format): `pos` cells of keys and values for every device attention layer, the recurrent
    /// state of every device delta-net layer, and the logits.
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let conv_len = (self.hp.conv_kernel - 1) * self.shape.conv_dim;
        let s_len = self.hp.n_v_heads * self.hp.ssm_head_dim * self.hp.ssm_head_dim;
        let attn = (0..self.split.min(self.kv.len()))
            .filter(|&l| self.kv[l].is_some())
            .count();
        let gdn = (0..self.split.min(self.gdn.len()))
            .filter(|&l| self.gdn[l].is_some())
            .count();
        attn.saturating_mul(2 * self.pos)
            .saturating_mul(self.shape.kvdim)
            .saturating_mul(4)
            .saturating_add(gdn.saturating_mul((conv_len + s_len) * 4))
            .saturating_add(self.shape.vocab * 4)
    }

    /// The sequence as one host state over all layers: device layers `0..split` read back (attention KV cells and the
    /// GDN conv/recurrent state), the others taken from the CPU tail. For slot files and saved sessions (S19-R104 on
    /// HIP); the recurrent state cannot be rolled back, so a session is restored rather than truncated.
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        use strata_engine::attention::{KvCache, KvFormat, KvStore};
        use strata_engine::deltanet::LinearState;
        use strata_engine::model::LayerState;
        let width = self.shape.kvdim;
        let conv_len = (self.hp.conv_kernel - 1) * self.shape.conv_dim;
        let s_len = self.hp.n_v_heads * self.hp.ssm_head_dim * self.hp.ssm_head_dim;
        let mut layers = Vec::with_capacity(self.cpu_state.layers.len());
        for (l, tail) in self.cpu_state.layers.iter().enumerate() {
            if l >= self.split {
                layers.push(tail.clone());
            } else if let Some(kv) = &self.kv[l] {
                let k = self
                    .hip
                    .kv_read(&kv.k, self.pos, self.hp.n_head_kv, self.hp.head_dim)?;
                let v = self
                    .hip
                    .kv_read(&kv.v, self.pos, self.hp.n_head_kv, self.hp.head_dim)?;
                layers.push(LayerState::Attn(KvCache {
                    format: KvFormat::F32,
                    k: KvStore::from_f32(KvFormat::F32, &k, width),
                    v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                    index: strata_engine::qsa::IndexCache::default(),
                }));
            } else if let Some(g) = &self.gdn[l] {
                layers.push(LayerState::Linear(LinearState {
                    conv: self.hip.download_f32(&g.conv, conv_len)?,
                    s: self.hip.download_f32(&g.s, s_len)?,
                }));
            } else {
                return Err(HipError::Invalid(format!("layer {l} has no device state")));
            }
        }
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
        use strata_engine::model::LayerState;
        let pos = state.pos as usize;
        if state.layers.len() != self.cpu_state.layers.len() {
            return Err(HipError::Invalid(format!(
                "the slot has {} layers, the model {}",
                state.layers.len(),
                self.cpu_state.layers.len()
            )));
        }
        if pos > self.context {
            return Err(HipError::Invalid(format!(
                "the slot holds {pos} cells, the context is {}",
                self.context
            )));
        }
        let width = self.shape.kvdim;
        let conv_len = (self.hp.conv_kernel - 1) * self.shape.conv_dim;
        let s_len = self.hp.n_v_heads * self.hp.ssm_head_dim * self.hp.ssm_head_dim;
        let mut tail = self.cpu.new_state_with(self.hip.kv_format());
        // validate every layer before writing any: a refusal on layer N must not leave layers 0..N with the new
        // sequence and N.. with the old one (the position and the CPU tail are not touched either)
        for (l, layer) in state.layers.iter().enumerate() {
            if l >= self.split {
                if std::mem::discriminant(layer) != std::mem::discriminant(&tail.layers[l]) {
                    return Err(HipError::Invalid(format!(
                        "layer {l} of the slot is of the wrong kind"
                    )));
                }
                continue;
            }
            match (layer, &self.kv[l], &self.gdn[l]) {
                (LayerState::Attn(c), Some(_), _) => {
                    if c.k.len() != pos * width || c.v.len() != pos * width {
                        return Err(HipError::Invalid(format!(
                            "layer {l} of the slot holds {} values, expected {}",
                            c.k.len(),
                            pos * width
                        )));
                    }
                }
                (LayerState::Linear(ls), _, Some(_)) => {
                    if ls.conv.len() != conv_len || ls.s.len() != s_len {
                        return Err(HipError::Invalid(format!(
                            "layer {l} of the slot has a recurrent state of another shape"
                        )));
                    }
                }
                _ => {
                    return Err(HipError::Invalid(format!(
                        "layer {l} of the slot is of the wrong kind"
                    )));
                }
            }
        }
        for (l, layer) in state.layers.into_iter().enumerate() {
            if l >= self.split {
                tail.layers[l] = layer;
                continue;
            }
            match (layer, &self.kv[l], &self.gdn[l]) {
                (LayerState::Attn(c), Some(kv), _) => {
                    let (k, v) = (c.k.to_f32(), c.v.to_f32());
                    self.hip
                        .kv_write(&kv.k, crate::KvSide::Keys, &k, self.hp.head_dim)?;
                    self.hip
                        .kv_write(&kv.v, crate::KvSide::Values, &v, self.hp.head_dim)?;
                }
                (LayerState::Linear(ls), _, Some(g)) => {
                    self.hip.upload_f32(&g.conv, &ls.conv)?;
                    self.hip.upload_f32(&g.s, &ls.s)?;
                }
                _ => {
                    return Err(HipError::Invalid(format!(
                        "layer {l} of the slot is of the wrong kind"
                    )));
                }
            }
        }
        tail.pos = state.pos;
        self.cpu_state = tail;
        self.pos = pos;
        Ok(())
    }

    /// The model, for binding a decoded slot to it.
    #[must_use]
    pub fn cpu(&self) -> &Qwen35Moe<'_> {
        &self.cpu
    }
}

/// Buffers of the token-batched path: `cap` token rows of every activation.
struct Chunk35 {
    cap: usize,
    /// See [`Chunk35::scores_stride`].
    stride: usize,
    /// The scores stride of a prompt chunk (16 rows or more) in Bonsai attention mode.
    stride_prompt: usize,
    tokens: Buffer,
    x: Buffer,
    cur: Buffer,
    hx: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    qfull: Buffer,
    q: Buffer,
    gate_a: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    k: Buffer,
    att: Buffer,
    scores: Buffer,
    qkv: Buffer,
    z: Buffer,
    beta_raw: Buffer,
    alpha_raw: Buffer,
    beta: Buffer,
    g: Buffer,
    conv_out: Buffer,
    delta: Buffer,
    normed: Buffer,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    /// The shared expert's gate projection and its `silu(z)/z`, one value per row.
    scalar: Buffer,
    /// One token's routed experts as rows (`used` rows of the expert width, and of the model width for the outputs).
    pgate: Buffer,
    pup: Buffer,
    pout: Buffer,
    q8a_d: Buffer,
    q8a_s: Buffer,
    q8b_d: Buffer,
    q8b_s: Buffer,
    /// The grouped expert launch (ADR 0034): the pairs sorted by expert, the tile table and its count, the Q8_1 rows of the token
    /// activations and of the pair activations.
    perm: Buffer,
    gtiles: Buffer,
    n_gtiles: Buffer,
    q81x: Buffer,
    q81a: Buffer,
}

impl Chunk35 {
    /// Floats per (row, head) of the attention `scores` scratch: the cells plus the room the split-KV kernel needs for its per-256-cell
    /// partials (`ceil(n / 256) * (hd + 2)` floats, about `n * 1.008 + 258`).
    fn scores_stride(&self, rows: usize, bonsai: bool) -> usize {
        if bonsai && rows >= 16 {
            self.stride_prompt
        } else {
            self.stride
        }
    }

    fn new(
        hip: &Hip,
        s: &Shape35,
        hp: &Hp35,
        grouped: bool,
        compact: bool,
    ) -> Result<Self, HipError> {
        // a dense model batches big prompt chunks through the fp16 GEMM (ADR 0030), and a MoE model whose every matrix has a fast
        // kernel through the grouped expert launch (ADR 0034); otherwise the routed paths stay at 16
        let rows = if hp.dense || grouped {
            hip.chunk_rows()
        } else {
            CHUNK_ROWS
        };
        // Decode and windows (fewer than 16 rows) need `ceil(n / 256)` partial records per (row, head), about a float per cell; a prompt
        // chunk of a folded file (`compact`) sweeps 2048 cells per record, so it needs an eighth of that and keeps its full row count
        // at any context.
        let stride = s.context + rows + s.context / 64 + 1024;
        let stride_prompt = if compact {
            (s.context.div_ceil(256 * 8) + 1) * (hp.head_dim + 2) + 4096
        } else {
            stride
        };
        let per_row = stride_prompt * s.n_head * 4;
        // the partials of a prompt chunk: enough for the full chunk at the configured context, between 128 MiB and 512 MiB (a prompt of
        // 33k tokens with a 128 MiB scratch read 160-row chunks: every weight was dequantised 1.6 times more often, 957 against
        // 1,134 tok/s with full 256-row chunks; a 512-row chunk gains nothing). `STRATA_HIP_SCORES_MIB` overrides.
        let budget_mib = std::env::var("STRATA_HIP_SCORES_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| (((rows * per_row) >> 20) + 1).clamp(128, 512));
        let cap = ((budget_mib << 20) / per_row.max(1)).clamp(1, rows);
        // the scratch holds the larger of a prompt chunk's partials and the 15 rows a window or decode step may take
        let score_floats = (cap * stride_prompt).max(15.min(rows) * stride) * s.n_head;
        let f = |n: usize| f32_buffer(hip, n * cap);
        let ff = hp.n_ff_exp.max(hp.n_ff_shexp);
        let wide = s.q8_n.max(s.qdim * 2);
        Ok(Self {
            cap,
            tokens: hip.alloc(4 * cap)?,
            x: f(s.e)?,
            cur: f(s.e)?,
            hx: f(s.e)?,
            mixed: f(s.e)?,
            ffn: f(s.e)?,
            tmp: f(s.e)?,
            gate: f(ff)?,
            up: f(ff)?,
            qfull: f(s.qdim * 2)?,
            q: f(s.qdim)?,
            gate_a: f(s.qdim)?,
            kraw: f(s.kvdim)?,
            vraw: f(s.kvdim)?,
            k: f(s.kvdim)?,
            att: f(s.qdim)?,
            scores: f32_buffer(hip, score_floats)?,
            stride,
            stride_prompt,
            qkv: f(s.conv_dim)?,
            z: f(s.vdim)?,
            beta_raw: f(s.n_v)?,
            alpha_raw: f(s.n_v)?,
            beta: f(s.n_v)?,
            g: f(s.n_v)?,
            conv_out: f(s.conv_dim)?,
            delta: f(s.vdim)?,
            normed: f(s.vdim)?,
            logits: f(s.experts)?,
            probs: f(s.experts)?,
            ids: hip.alloc(s.used * 4 * cap)?,
            wts: hip.alloc(s.used * 4 * cap)?,
            scalar: f(1)?,
            pgate: f32_buffer(hip, ff * s.used * cap)?,
            pup: f32_buffer(hip, ff * s.used * cap)?,
            pout: f32_buffer(hip, s.e * s.used * cap)?,
            q8a_d: hip.alloc(s.e.div_ceil(32) * 2 * cap)?,
            q8a_s: hip.alloc(s.e.div_ceil(32) * 32 * cap)?,
            q8b_d: hip.alloc(wide.div_ceil(32) * 2 * cap.max(s.used))?,
            q8b_s: hip.alloc(wide.div_ceil(32) * 32 * cap.max(s.used))?,
            perm: hip.alloc((s.used * cap).max(1) * 4)?,
            gtiles: hip.alloc(Hip::group_tile_bytes(Hip::group_max_tiles(
                (s.used * cap).max(1),
                s.experts.max(1),
            )))?,
            n_gtiles: hip.alloc(4)?,
            q81x: hip.alloc(Hip::q8_1_rows_bytes(s.e.next_multiple_of(32), cap))?,
            q81a: hip.alloc(Hip::q8_1_rows_bytes(
                hp.n_ff_exp.next_multiple_of(32),
                (s.used * cap).max(1),
            ))?,
        })
    }
}

impl HipQwen35<'_> {
    /// The token-batched step (see `HipMoe::step_rows`) for the gated-attention and GDN layers: the matvecs, norms,
    /// rope, attention and MoE run across the token rows; the GDN recurrence runs the tokens in order inside its
    /// kernels; the gates that use `exp`/`ln` are computed on the host (one download
    /// per layer per chunk) so they are the CPU's. Equal to `tokens.len()` calls of the one-token path.
    fn step_rows(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>, HipError> {
        // the draft head's pending rows are about to overflow: turn them into cells first
        if let Some(mut m) = self.mtp.take() {
            let full = m.pending() + tokens.len() > mtp::PEND;
            let r = if full {
                self.mtp_catch_up_all(&mut m)
            } else {
                Ok(())
            };
            self.mtp = Some(m);
            r?;
        }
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
        // a step that is not a verify window leaves no rewind points behind
        if let Some(w) = self.win.as_mut()
            && !w.active
        {
            w.rows = 0;
        }
        let hip = &self.hip;
        let hp = &self.hp;
        // the decode lane takes up to eight rows of a folded file that sits wholly on the device
        // (a prompt chunk of more than 16 rows uses the lane too, with one activation scale per 128 values)
        // (not with unrepacked PTQ1_0 matrices: the per-128 product takes Q2_0 and PQ2_0 only)
        let chunk_lane = crate::mat::ptq1_repack_enabled();
        let lane = self
            .lane
            .as_ref()
            .filter(|_| n <= 8 || (n > 16 && chunk_lane));
        // (a verify window of 2 to 8 rows takes it too only with `STRATA_MMQ128_WINDOWS=1`)
        let q128 =
            chunk_lane && (n > 16 || ((2..=8).contains(&n) && Hip::mmq128_windows_enabled()));
        if let Some(data) = self.embed_host {
            let rb = Mat::row_bytes(self.tok_embd.kind, s.e);
            let mut rows = vec![0f32; n * s.e];
            let embed_t = self.hd.as_ref().and_then(|x| x.embed);
            let kind = self.tok_embd.kind;
            // the rows are independent (a prompt chunk is 256 of them, about 6 ms one after the other): one per task
            rows.par_chunks_mut(s.e)
                .zip(tokens.par_iter())
                .try_for_each(|(out, &token)| -> Result<(), HipError> {
                    let at = token as usize * rb;
                    dequantize_row(
                        kind,
                        data.get(at..at + rb).ok_or_else(|| {
                            HipError::Invalid(format!("embedding row {token} outside the table"))
                        })?,
                        out,
                    )
                    .map_err(|e| HipError::Invalid(format!("embedding row {token}: {e}")))?;
                    if let Some(t) = embed_t {
                        let r = t.apply(out);
                        out.copy_from_slice(&r);
                    }
                    Ok(())
                })?;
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
        // the lane's deferred residual add: (the FFN output, the mid-layer stream) of the layer before
        let mut pending: Option<(&Buffer, &Buffer)> = None;
        // The scores scratch is allocated with room for the split-KV kernels' per-256-cell partials, so every step (decode, windows, prompt
        // chunks) can take the matrix-core attention (`k_attn_wmma_part`, which reads f32, f16, q8_0 and q4_0 caches): decode at 8192
        // cells 43 -> 45 (f32), 37 -> 47 (q8_0 and q4_0), 42 -> 47 (f16) tok/s. The per-head split kernel is slower than the generic one
        // on this shape (24 heads over 4 KV heads, head size 256), so a stride too small for the partials stays the generic fallback.
        let stride = c.scores_stride(n, hip.attn_matrix_core_rows() == 1);
        let hd = hp.head_dim;
        for (il, layer) in self.layers.iter().enumerate() {
            let linear = matches!(layer.mixer, Mixer35::Linear(_));
            let (xin, q8a) = if let (Some(l), Some(h)) = (lane, &self.hd) {
                // one launch: norm, transform and Q8_1 quantisation; the raw normed row only for the delta net's gate matrices
                // the previous layer's FFN output is added to the residual stream here (no `add_inplace` launch)
                let (a, res, sum) = match pending {
                    Some((ffn, mid)) => (ffn, Some(mid), Some(x)),
                    None => (x, None, None),
                };
                hip.norm_had_q8(
                    (a, res),
                    &layer.attn_norm,
                    hp.eps,
                    h.norm.signs.as_ref(),
                    (s.e, h.norm.block),
                    (linear.then_some(&c.cur), sum),
                    &l.qe,
                    n,
                    q128,
                )?;
                (&c.cur, None)
            } else {
                hip.rms_norm_rows(x, &layer.attn_norm, s.e, hp.eps, &c.cur, n)?;
                let xin = match &self.hd {
                    Some(hd) => {
                        hd.norm.apply(hip, &c.cur, &c.hx, n)?;
                        &c.hx
                    }
                    None => &c.cur,
                };
                if self.needs_q8 {
                    hip.quantize_q8_0(xin, &c.q8a_d, &c.q8a_s, n * s.e)?;
                }
                (xin, Some((&c.q8a_d, &c.q8a_s)))
            };
            // a matrix reads the lane's pre-quantised activation when there is one, else `xin`
            let mv = |m: &Mat, xq: Option<&Buffer>, y: &Buffer| -> Result<(), HipError> {
                match xq {
                    Some(q) => m.matvec_pre(hip, q, y, n, q128),
                    None => m.matvec_rows(hip, None, xin, q8a, y, n),
                }
            };
            let qe = lane.map(|l| &l.qe);
            match &layer.mixer {
                Mixer35::Attn(a) => {
                    match qe {
                        // q, k and v on the lane: one launch for a decode row
                        Some(q) => a.q.matvec_pre_triple(
                            (&a.k, &a.v),
                            hip,
                            q,
                            (&c.qfull, &c.kraw, &c.vraw),
                            n,
                            q128,
                        )?,
                        None => {
                            mv(&a.q, qe, &c.qfull)?;
                            mv(&a.k, qe, &c.kraw)?;
                            mv(&a.v, qe, &c.vraw)?;
                        }
                    }
                    hip.split_qgate_rows(&c.qfull, &c.q, &c.gate_a, hp.n_head, hd, n)?;
                    hip.qk_norm_rope_rows(
                        &c.q,
                        &a.q_norm,
                        hp.n_head,
                        hd,
                        hp.n_rot,
                        hp.eps,
                        pos0,
                        self.theta_scale,
                        self.sections.as_ref(),
                        &c.q,
                        n,
                    )?;
                    hip.qk_norm_rope_rows(
                        &c.kraw,
                        &a.k_norm,
                        hp.n_head_kv,
                        hd,
                        hp.n_rot,
                        hp.eps,
                        pos0,
                        self.theta_scale,
                        self.sections.as_ref(),
                        &c.k,
                        n,
                    )?;
                    let cache = self.kv[il].as_ref().expect("attention layer cache");
                    hip.kv_append_rows(
                        &c.k,
                        &c.vraw,
                        &cache.k,
                        &cache.v,
                        hp.n_head_kv,
                        hd,
                        pos0,
                        n,
                    )?;
                    hip.attention_rows_gated(
                        &c.q,
                        &cache.k,
                        &cache.v,
                        &c.gate_a,
                        pos0 + 1,
                        hp.n_head,
                        hp.n_head_kv,
                        hd,
                        &c.scores,
                        stride,
                        &c.att,
                        n,
                    )?;
                    if let (Some(l), Some(h)) = (lane, &self.hd) {
                        hip.had_q8(
                            &c.att,
                            h.att.signs.as_ref(),
                            (h.att.width, h.att.block),
                            None,
                            &l.qatt,
                            n,
                            q128,
                        )?;
                        a.o.matvec_pre(hip, &l.qatt, mixed, n, q128)?;
                    } else {
                        if let Some(h) = &self.hd {
                            h.att.apply(hip, &c.att, &c.att, n)?;
                        }
                        if self.needs_q8 {
                            hip.quantize_q8_0(&c.att, &c.q8b_d, &c.q8b_s, n * hd * hp.n_head)?;
                        }
                        a.o.matvec_rows(hip, None, &c.att, Some((&c.q8b_d, &c.q8b_s)), mixed, n)?;
                    }
                }
                Mixer35::Linear(l) => {
                    match qe {
                        // the two projections of the normed row, one launch for a decode row
                        Some(q) => {
                            l.qkv
                                .matvec_pre_pair(&l.gate, hip, q, (&c.qkv, &c.z), n, q128)?
                        }
                        None => {
                            mv(&l.qkv, qe, &c.qkv)?;
                            mv(&l.gate, qe, &c.z)?;
                        }
                    }
                    // the two gate matrices are float kinds that always read the raw normed row
                    l.beta.matvec_rows_pair_f32(
                        &l.alpha,
                        hip,
                        &c.cur,
                        q8a,
                        (&c.beta_raw, &c.alpha_raw),
                        n,
                    )?;
                    let nv = hp.n_v_heads;
                    let state = self.gdn[il].as_ref().expect("GDN layer state");
                    let key = hp.n_k_heads * hp.ssm_head_dim;
                    let scale = 1.0 / (hp.ssm_head_dim as f32).sqrt();
                    // a verify window keeps its rewind points: the conv state before it and the conv inputs of its rows
                    let snap = self
                        .win
                        .as_ref()
                        .filter(|w| w.active && n >= 2 && n <= w.w && hp.ssm_head_dim == 128);
                    if let Some(wn) = snap {
                        hip.copy_span(
                            &state.conv,
                            0,
                            wn.conv_pre[il].as_ref().expect("window conv"),
                            0,
                            (hp.conv_kernel - 1) * s.conv_dim,
                        )?;
                        hip.copy_span(
                            &c.qkv,
                            0,
                            wn.conv_hist[il].as_ref().expect("window conv"),
                            0,
                            n * s.conv_dim,
                        )?;
                    }
                    let conv_args = (&state.conv, &c.qkv, &l.conv_w, &c.conv_out);
                    // the gates stay on the device (the glibc `exp`/`log` port: bit-identical to the host values); the conv, the
                    // gates and the q/k normalisation share one launch (one token) or the conv and the gates do (a chunk), both
                    // bit for bit what the separate launches compute
                    if n == 1 && hp.ssm_head_dim == 128 {
                        hip.gdn_conv_gates_l2(
                            conv_args,
                            (s.conv_dim, hp.conv_kernel),
                            (&c.beta_raw, &c.alpha_raw, &l.dt_bias, &l.a, &c.beta, &c.g),
                            nv,
                            (2 * hp.n_k_heads, hp.eps, hp.n_k_heads, scale),
                        )?;
                    } else {
                        hip.gdn_conv_gates_rows(
                            conv_args,
                            (s.conv_dim, hp.conv_kernel),
                            (&c.beta_raw, &c.alpha_raw, &l.dt_bias, &l.a, &c.beta, &c.g),
                            nv,
                            n,
                        )?;
                        hip.gdn_l2_scale_rows(
                            &c.conv_out,
                            2 * hp.n_k_heads,
                            hp.ssm_head_dim,
                            hp.eps,
                            s.conv_dim,
                            n,
                            hp.n_k_heads,
                            scale,
                        )?;
                    }
                    if n == 1 && hp.ssm_head_dim == 128 {
                        // one token: the delta rule with the gated head norm as its epilogue
                        hip.gdn_delta_norm_gate(
                            (&state.s, &c.conv_out),
                            (0, key, 2 * key, s.conv_dim),
                            (&c.g, &c.beta, &c.z, &l.norm),
                            (hp.eps, false),
                            &c.normed,
                            (nv, hp.n_k_heads),
                        )?;
                    } else {
                        if self.hd.is_some()
                            && hp.ssm_head_dim == 128
                            && snap.is_none()
                            && n >= GDN_CHUNK_MIN
                            && gdn_chunk()
                        {
                            // a folded file is never bit-exact with the CPU engine: the chunked form of the delta rule
                            hip.gdn_delta_rows_chunk(
                                (&state.s, &c.conv_out),
                                (0, key, 2 * key),
                                s.conv_dim,
                                (&c.g, &c.beta, &c.delta),
                                (nv, hp.n_k_heads),
                                n,
                            )?;
                        } else if self.hd.is_some() && hp.ssm_head_dim == 128 && gdn_split() {
                            // a folded file is never bit-exact with the CPU engine: the faster four-lane split of the state rows
                            hip.gdn_delta_rows_x4(
                                (&state.s, &c.conv_out),
                                (0, key, 2 * key),
                                s.conv_dim,
                                (&c.g, &c.beta, &c.delta),
                                (nv, hp.n_k_heads),
                                n,
                                snap.map(|wn| wn.s[il].as_ref().expect("window state")),
                            )?;
                        } else if let Some(wn) = snap {
                            hip.gdn_delta_rows_snap(
                                (&state.s, &c.conv_out),
                                (0, key, 2 * key),
                                s.conv_dim,
                                (&c.g, &c.beta, &c.delta),
                                (nv, hp.n_k_heads),
                                n,
                                wn.s[il].as_ref().expect("window state"),
                            )?;
                        } else {
                            hip.gdn_delta_rows(
                                &state.s,
                                &c.conv_out,
                                (0, key, 2 * key),
                                s.conv_dim,
                                &c.g,
                                &c.beta,
                                &c.delta,
                                nv,
                                hp.n_k_heads,
                                hp.ssm_head_dim,
                                n,
                            )?;
                        }
                        hip.gdn_norm_gate_rows(
                            &c.delta,
                            &c.z,
                            &l.norm,
                            hp.eps,
                            nv,
                            hp.ssm_head_dim,
                            false,
                            &c.normed,
                            n,
                        )?;
                    }
                    if let (Some(ln), Some(h)) = (lane, &self.hd) {
                        // the reorder, transform and quantisation in one launch (the reorder reads `normed`, so `y` is another buffer)
                        hip.had_q8(
                            &c.normed,
                            h.ssm.signs.as_ref(),
                            (h.ssm.width, h.ssm.block),
                            h.ssm.perm,
                            &ln.qssm,
                            n,
                            q128,
                        )?;
                        l.out.matvec_pre(hip, &ln.qssm, mixed, n, q128)?;
                    } else {
                        let outin = match &self.hd {
                            Some(h) => {
                                let dst = if h.ssm.perm.is_some() {
                                    &c.delta
                                } else {
                                    &c.normed
                                };
                                h.ssm.apply(hip, &c.normed, dst, n)?;
                                dst
                            }
                            None => &c.normed,
                        };
                        if self.needs_q8 {
                            hip.quantize_q8_0(outin, &c.q8b_d, &c.q8b_s, n * hp.value_dim())?;
                        }
                        l.out.matvec_rows(
                            hip,
                            None,
                            outin,
                            Some((&c.q8b_d, &c.q8b_s)),
                            mixed,
                            n,
                        )?;
                    }
                }
            }
            if lane.is_none() {
                hip.add_inplace(mixed, x, n * s.e)?;
            }
            if let (Some(ln), Some(h)) = (lane, &self.hd) {
                // the dense FFN on the lane: norm + transform + quantise once, gate and up from it, the gated activation
                // transformed and quantised in one launch, then down
                let moe = &layer.moe;
                // the mixer output plus the stream, normed; the sum (the mid-layer stream) goes to `tmp`
                hip.norm_had_q8(
                    (mixed, Some(x)),
                    &layer.post_norm,
                    hp.eps,
                    h.norm.signs.as_ref(),
                    (s.e, h.norm.block),
                    (None, Some(&c.tmp)),
                    &ln.qe,
                    n,
                    q128,
                )?;
                moe.gate
                    .matvec_pre_pair(&moe.up, hip, &ln.qe, (&c.gate, &c.up), n, q128)?;
                hip.silu_had_q8(
                    &c.gate,
                    &c.up,
                    h.ffn.signs.as_ref(),
                    (h.ffn.width, h.ffn.block),
                    &ln.qffn,
                    n,
                    q128,
                )?;
                moe.down.matvec_pre(hip, &ln.qffn, &c.ffn, n, q128)?;
                pending = Some((&c.ffn, &c.tmp));
                continue;
            }
            hip.rms_norm_rows(mixed, &layer.post_norm, s.e, hp.eps, &c.cur, n)?;
            let xin = match &self.hd {
                Some(hd) => {
                    hd.norm.apply(hip, &c.cur, &c.hx, n)?;
                    &c.hx
                }
                None => &c.cur,
            };
            if self.needs_q8 {
                hip.quantize_q8_0(xin, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let q8a = Some((&c.q8a_d, &c.q8a_s));
            let moe = &layer.moe;
            // a dense layer's one expert is always selected with weight one: the ids and weights are constants set at load
            if !hp.dense {
                moe.router
                    .matvec_rows(hip, None, &c.cur, q8a, &c.logits, n)?;
                hip.router_rows(
                    &c.logits, s.experts, s.used, true, &c.probs, &c.ids, &c.wts, n,
                )?;
            }
            if let Some(r) = &self.routes {
                r.note(hip, il, &c.ids, n, s.used)?;
            }
            if !hp.dense && n > CHUNK_ROWS {
                // a big prompt chunk (ADR 0034): the pairs sorted by expert and cut into tiles, each weight part decoded once per tile
                let np = n * s.used;
                let mt = Hip::group_max_tiles(np, s.experts);
                let tl = (&c.perm, &c.gtiles, &c.n_gtiles);
                hip.group_build(&c.ids, np, s.experts, &c.perm, &c.gtiles, &c.n_gtiles)?;
                hip.quantize_q8_1(&c.cur, &c.q81x, s.e, n)?;
                moe.gate
                    .matvec_grouped(hip, &c.q81x, s.used, &c.pgate, tl, mt)?;
                moe.up
                    .matvec_grouped(hip, &c.q81x, s.used, &c.pup, tl, mt)?;
                silu_mul_rows(hip, &c.pgate, &c.pup, hp.n_ff_exp, np)?;
                hip.quantize_q8_1(&c.pgate, &c.q81a, hp.n_ff_exp, np)?;
                moe.down.matvec_grouped(hip, &c.q81a, 1, &c.pout, tl, mt)?;
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else if n == 1 && s.used <= CHUNK_ROWS {
                // one token: the routed experts as `used` rows of one launch per matrix, instead of one launch per slot and
                // matrix; `combine_pairs` adds the slots in order from 0.0, as fill-zero and the per-slot axpy do
                moe.gate
                    .matvec_slots(hip, &c.ids, xin, q8a, None, &c.pgate, s.used)?;
                moe.up
                    .matvec_slots(hip, &c.ids, xin, q8a, None, &c.pup, s.used)?;
                silu_mul_rows(hip, &c.pgate, &c.pup, hp.n_ff_exp, s.used)?;
                if let Some(h) = &self.hd {
                    h.ffn.apply(hip, &c.pgate, &c.pgate, s.used)?;
                }
                if moe.down.wants_q8_0() {
                    hip.quantize_q8_0(&c.pgate, &c.q8b_d, &c.q8b_s, s.used * hp.n_ff_exp)?;
                }
                // row r of `pgate` is slot r's activation (not a broadcast); the expert of row r is `ids[r]`
                moe.down.matvec_rows_pre(
                    hip,
                    Some((&c.ids, 0, 1)),
                    &c.pgate,
                    Some((&c.q8b_d, &c.q8b_s)),
                    None,
                    &c.pout,
                    s.used,
                )?;
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else {
                hip.fill_zero(&c.ffn, n * s.e)?;
                for slot in 0..s.used {
                    let route = Some((&c.ids, slot, s.used));
                    moe.gate.matvec_rows(hip, route, xin, q8a, &c.gate, n)?;
                    moe.up.matvec_rows(hip, route, xin, q8a, &c.up, n)?;
                    silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff_exp, n)?;
                    if let Some(h) = &self.hd {
                        h.ffn.apply(hip, &c.gate, &c.gate, n)?;
                    }
                    if self.needs_q8 {
                        hip.quantize_q8_0(&c.gate, &c.q8b_d, &c.q8b_s, n * hp.n_ff_exp)?;
                    }
                    moe.down.matvec_rows(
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
            if !moe.dense {
                moe.sh_gate
                    .matvec_rows(hip, None, &c.cur, q8a, &c.gate, n)?;
                moe.sh_up.matvec_rows(hip, None, &c.cur, q8a, &c.up, n)?;
                silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff_shexp, n)?;
                hip.quantize_q8_0(&c.gate, &c.q8b_d, &c.q8b_s, n * hp.n_ff_shexp)?;
                moe.sh_down.matvec_rows(
                    hip,
                    None,
                    &c.gate,
                    Some((&c.q8b_d, &c.q8b_s)),
                    &c.tmp,
                    n,
                )?;
                moe.sh_gate_inp
                    .matvec_rows(hip, None, &c.cur, q8a, &c.scalar, n)?;
                // the shared expert's gate `silu(z)/z` stays on the device (the glibc `expf` port)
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
                let mut hidden = hidden_all[t * s.e..(t + 1) * s.e].to_vec();
                self.cpu
                    .forward_layers(
                        &mut self.cpu_state,
                        &mut hidden,
                        self.split..hp.n_layer,
                        None,
                    )
                    .map_err(model_error)?;
                if want_logits && t + 1 == n {
                    let th = std::time::Instant::now();
                    logits = self.cpu.head(&hidden, None).map_err(model_error)?;
                    head_ns = th.elapsed().as_nanos();
                }
                self.cpu.advance(&mut self.cpu_state);
            }
            let t_end = std::time::Instant::now();
            let cpu_ns = (t_end - t_dev).as_nanos().saturating_sub(head_ns);
            self.phase_ns[1] += (t_dev - t0).as_nanos() as u64;
            self.phase_ns[2] += cpu_ns as u64;
            self.phase_ns[3] += head_ns as u64;
            self.pos += n;
            return Ok(logits);
        }
        if self.capture_h || self.mtp.is_some() {
            // the final normed hidden state of every row (the MTP draft head's input for these prompt positions)
            let norm = self.output_norm.as_ref().ok_or_else(|| {
                HipError::Invalid("the whole-model head has no output norm".into())
            })?;
            let (xx, pend) = match pending {
                Some((ffn, mid)) => {
                    hip.add_inplace(mid, ffn, n * s.e)?;
                    (mid, true)
                }
                None => (x, false),
            };
            hip.rms_norm_rows(xx, norm, s.e, hp.eps, &c.cur, n)?;
            if self.capture_h {
                self.cap_h.extend(hip.download_f32(&c.cur, n * s.e)?);
            }
            if let Some(m) = self.mtp.as_mut() {
                m.record(hip, s.e, tokens, pos0, &c.cur)?;
            }
            if pend && want_logits {
                // the stream already holds the last layer's FFN output: the head below must not add it again
                pending = None;
                x = xx;
            }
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
        if let Some((ffn, mid)) = pending {
            // the last layer's FFN output joins the stream before the head reads its last row
            hip.add_inplace(mid, ffn, n * s.e)?;
            x = mid;
        }
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        // a verify window: every row's logits and its final normed hidden state (the MTP draft head's input)
        if let (Some(wn), Some(ln), Some(h)) = (self.win.as_mut(), lane, &self.hd)
            && (wn.active || self.mtp.is_some())
            && n <= wn.w
        {
            hip.norm_had_q8(
                (x, None),
                norm,
                hp.eps,
                h.head.signs.as_ref(),
                (s.e, h.head.block),
                (Some(&c.cur), None),
                &ln.qe,
                n,
                false,
            )?;
            head.matvec_pre(hip, &ln.qe, &wn.logits, n, false)?;
            if let Some(m) = self.mtp.as_mut() {
                // the draft head's input for these positions stays on the device
                m.record(hip, s.e, tokens, pos0, &c.cur)?;
            }
            wn.out_logits = hip.download_f32(&wn.logits, n * s.vocab)?;
            let last = wn.out_logits[(n - 1) * s.vocab..].to_vec();
            if wn.active {
                wn.out_h = hip.download_f32(&c.cur, n * s.e)?;
            } else {
                wn.out_logits = Vec::new();
            }
            self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
            self.pos += n;
            return Ok(last);
        }
        hip.copy_range(x, (n - 1) * s.e, &w.x, s.e)?;
        if let (Some(ln), Some(h)) = (lane, &self.hd) {
            hip.norm_had_q8(
                (&w.x, None),
                norm,
                hp.eps,
                h.head.signs.as_ref(),
                (s.e, h.head.block),
                (None, None),
                &ln.qe,
                1,
                false,
            )?;
            head.matvec_pre(hip, &ln.qe, &w.logits, 1, false)?;
        } else {
            hip.rms_norm(&w.x, norm, s.e, hp.eps, &w.cur)?;
            let xin = match &self.hd {
                Some(hd) => {
                    hd.head.apply(hip, &w.cur, &w.hx, 1)?;
                    &w.hx
                }
                None => &w.cur,
            };
            if self.needs_q8 {
                hip.quantize_q8_0(xin, &w.q8d, &w.q8s, s.e)?;
            }
            let q8 = Some((&w.q8d, &w.q8s));
            head.matvec(hip, None, xin, q8, &w.logits)?;
        }
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
        self.pos += n;
        Ok(logits)
    }
}
