//! `qwen4exp` on the HIP device: hyper-connection streams, the sigmoid-gated delta net, gated attention and the
//! renormalised shared-expert MoE (spec S11-R013, ADR 0019).
//!
//! The device plan is per layer (not a prefix): every layer that fits the budget runs on the device, including the
//! per-layer-embedding (PLE) layer and the hyper-connection head. QSA runs on the device too: the indexer key/query
//! projections, the block pooling, the per-head norm + rope and the `sum(relu(q . k))` block scores are device kernels;
//! the cell set is the engine's own `selection` over the downloaded scores (the top-k itself is a few hundred floats of
//! host work), and the masked attention over those cells is the device attention kernel. Before the cache passes the
//! indexer's `top_k + ratio - 1` width the layer is plain dense attention, as on the CPU. The tensor kinds the Swift pack
//! uses (BF16/F16/F32, Q2_0, Q6_K, Q8_0, IQ1_M, IQ2_XXS, IQ2_S, IQ3_S, IQ4_NL, IQ4_XS) are all on the exact or native
//! path.

use strata_engine::model4::{PleHp, Qwen4Exp};
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::model35::Moe35;
use crate::qwen3moe::{Mat, f32_vec, model_error};
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

/// One device QSA selection, for the tests: the layer, the position, the layer input, the selected cells and the block
/// scores.
#[derive(Debug, Clone)]
pub struct Selection4 {
    /// Layer index.
    pub layer: usize,
    /// Token position.
    pub pos: usize,
    /// The layer input the indexer scored.
    pub cur: Vec<f32>,
    /// The selected cell indices, ascending.
    pub cells: Vec<usize>,
    /// One score per complete block.
    pub scores: Vec<f32>,
}

/// A hyper-connection block on the device.
struct Hc4 {
    norm: Buffer,
    down: Mat,
    up: Mat,
    inject: Option<Mat>,
}

/// One attention layer.
struct Attn4 {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    /// The sparse-attention indexer, when this layer has one.
    index: Option<Index4>,
}

/// A QSA indexer on the device: the projections, the norm gains and the per-sequence key stores.
struct Index4 {
    q_proj: Mat,
    k_proj: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    /// Raw keys, `[cell][dim]`.
    raw: Buffer,
    /// Pooled, normalised, rotated keys of the complete blocks.
    pooled: Buffer,
    /// One score per complete block.
    scores: Buffer,
}

/// One delta-net layer.
struct Linear4 {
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

/// One mixer.
enum Mixer4 {
    Attn(Attn4),
    Linear(Linear4),
}

/// The PLE block of the one layer that has it.
struct Ple4 {
    key: Mat,
    value: Mat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv_w: Buffer,
}

/// One device layer.
struct Layer4 {
    hc_attn: Hc4,
    hc_ffn: Hc4,
    mixer: Mixer4,
    moe: Moe35,
}

/// One layer's mixer state.
enum State4 {
    Attn(crate::model35::Kv35),
    Linear(crate::model35::Gdn35),
}

/// Activation buffers.
struct Work4 {
    x: Buffer,
    res: Buffer,
    xn: Buffer,
    hc_gate: Buffer,
    hc_lo: Buffer,
    hc_cur: Buffer,
    hc_inject: Buffer,
    block: Buffer,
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
    ple_key: Buffer,
    ple_query: Buffer,
    ple_value: Buffer,
    ple_gated: Buffer,
    ple_norm: Buffer,
    ple_conv: Buffer,
    ple_gates: Buffer,
    cells: Buffer,
    idx_q: Buffer,
    idx_qn: Buffer,
    idx_k: Buffer,
    idx_mean: Buffer,
    idx_pooled: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

/// The buffer shapes.
struct Shape4 {
    e: usize,
    hc: usize,
    index_max: usize,
    index_dim: usize,
    rank: usize,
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

impl Work4 {
    fn new(hip: &Hip, s: &Shape4) -> Result<Self, HipError> {
        let f = |n: usize| f32_buffer(hip, n);
        Ok(Self {
            x: f(s.e)?,
            res: f(s.hc * s.e)?,
            xn: f(s.hc * s.e)?,
            hc_gate: f(s.hc * s.e)?,
            hc_lo: f(s.rank)?,
            hc_cur: f(s.e)?,
            hc_inject: f(s.hc)?,
            block: f(s.e)?,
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
            ple_key: f(s.hc * s.e)?,
            ple_query: f(s.hc * s.e)?,
            ple_value: f(s.e)?,
            ple_gated: f(s.hc * s.e)?,
            ple_norm: f(s.hc * s.e)?,
            ple_conv: f(s.hc * s.e)?,
            ple_gates: f(s.hc)?,
            cells: hip.alloc(s.context * 4)?,
            idx_q: f(s.index_max.max(1))?,
            idx_qn: f(s.index_max.max(1))?,
            idx_k: f(s.index_dim.max(1))?,
            idx_mean: f(s.index_dim.max(1))?,
            idx_pooled: f(s.index_dim.max(1))?,
            q8d: hip.alloc(s.q8_n.div_ceil(32) * 2)?,
            q8s: hip.alloc(s.q8_n.div_ceil(32) * 32)?,
        })
    }
}

/// The common qwen4exp shapes.
#[derive(Debug, Clone, Copy)]
pub struct Hp4 {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Hyper-connection streams.
    pub hc: usize,
    /// Bottleneck rank.
    pub rank: usize,
    /// Attention heads.
    pub n_head: usize,
    /// KV heads.
    pub n_head_kv: usize,
    /// Attention head dimension.
    pub head_dim: usize,
    /// Rotated dimensions.
    pub n_rot: usize,
    /// Experts.
    pub n_expert: usize,
    /// Experts per token.
    pub n_used: usize,
    /// Routed width.
    pub n_ff: usize,
    /// Shared width.
    pub n_sh: usize,
    /// Vocabulary.
    pub n_vocab: usize,
    /// Epsilon.
    pub eps: f32,
    /// Delta-net state size.
    pub ssm_head: usize,
    /// Key heads.
    pub n_k: usize,
    /// Value heads.
    pub n_v: usize,
    /// Convolution width.
    pub conv_kernel: usize,
    /// PLE layer (kept on the CPU).
    pub ple_layer: Option<usize>,
    /// Dense attention limit.
    pub dense_limit: usize,
}

impl Hp4 {
    fn conv_dim(&self) -> usize {
        2 * self.n_k * self.ssm_head + self.n_v * self.ssm_head
    }
    fn value_dim(&self) -> usize {
        self.n_v * self.ssm_head
    }
}

/// Chooses the device layers under `budget` (every layer, the PLE layer included, is a candidate).
///
/// # Errors
/// [`HipError::Unsupported`] when no other layer fits.
pub fn plan_layers(set: &GgufSet, context: usize, budget: u64) -> Result<Vec<bool>, HipError> {
    let cpu = Qwen4Exp::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    let bytes = |name: &str| -> u64 {
        set.tensor_info(name).map_or(0, |i| {
            (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
        })
    };
    let h = Hp4 {
        n_layer: hp.n_layer,
        n_embd: hp.n_embd,
        hc: hp.hc,
        rank: hp.hc_rank,
        n_head: hp.n_head,
        n_head_kv: hp.n_head_kv,
        head_dim: hp.head_dim,
        n_rot: hp.n_rot,
        n_expert: hp.n_expert,
        n_used: hp.n_expert_used,
        n_ff: hp.n_ff_exp,
        n_sh: hp.n_ff_shexp,
        n_vocab: hp.n_vocab,
        eps: hp.eps,
        ssm_head: hp.linear.head_dim,
        n_k: hp.linear.n_k_heads,
        n_v: hp.linear.n_v_heads,
        conv_kernel: hp.linear.conv_kernel,
        ple_layer: hp.ple.as_ref().map(|p| p.layer),
        dense_limit: hp.dense_limit,
    };
    let kv = (context * h.n_head_kv * h.head_dim * 4 * 2) as u64;
    let linear_state =
        ((h.conv_kernel - 1) * h.conv_dim() * 4 + h.n_v * h.ssm_head * h.ssm_head * 4) as u64;
    let head = bytes("output_hc_norm.weight")
        + bytes("output_hc_down.weight")
        + bytes("output_hc_up.weight")
        + bytes("output_norm.weight")
        + if bytes("output.weight") > 0 {
            bytes("output.weight")
        } else {
            bytes("token_embd.weight")
        };
    let mut used = head + 64 * 1024 * 1024;
    let mut mask = vec![false; h.n_layer];
    for (il, slot) in mask.iter_mut().enumerate() {
        let prefix = format!("blk.{il}.");
        let mut layer = 0u64;
        for name in set.tensor_names().filter(|n| n.starts_with(&prefix)) {
            layer += bytes(name);
        }
        layer += if hp.recurrent[il] { linear_state } else { kv };
        if let Some((_, dim, _)) = hp.index {
            let r = hp.ratios.get(il).copied().unwrap_or(0);
            if let Some(blocks) = context.checked_div(r) {
                let blocks = blocks + 1;
                layer += (context * dim * 4 + blocks * dim * 4 + blocks * 4) as u64;
            }
        }
        if used + layer <= budget {
            *slot = true;
            used += layer;
        }
    }
    if !mask.iter().any(|&b| b) {
        return Err(HipError::Unsupported(
            "no qwen4exp layer fits the HIP budget".into(),
        ));
    }
    Ok(mask)
}

impl<'a> HipQwen4<'a> {
    /// Loads the device layers chosen by `mask`.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a kind without a kernel; [`HipError::Invalid`] for a bad mask.
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        mask: &[bool],
    ) -> Result<Self, HipError> {
        let cpu = Qwen4Exp::load(set).map_err(model_error)?;
        let hp = &cpu.hp;
        if context == 0 || mask.len() != hp.n_layer {
            return Err(HipError::Invalid("bad qwen4exp context/mask".into()));
        }
        if !cpu.rope_scaling().is_none() {
            return Err(HipError::Unsupported(
                "rope scaling is not ported to the HIP qwen4exp kernels".into(),
            ));
        }
        let h = Hp4 {
            n_layer: hp.n_layer,
            n_embd: hp.n_embd,
            hc: hp.hc,
            rank: hp.hc_rank,
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_rot: hp.n_rot,
            n_expert: hp.n_expert,
            n_used: hp.n_expert_used,
            n_ff: hp.n_ff_exp,
            n_sh: hp.n_ff_shexp,
            n_vocab: hp.n_vocab,
            eps: hp.eps,
            ssm_head: hp.linear.head_dim,
            n_k: hp.linear.n_k_heads,
            n_v: hp.linear.n_v_heads,
            conv_kernel: hp.linear.conv_kernel,
            ple_layer: hp.ple.as_ref().map(|p| p.layer),
            dense_limit: hp.dense_limit,
        };
        let theta_scale = (cpu.rope_scaling().freq_base as f32).powf(-2.0 / h.n_rot as f32);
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
        let tok = match set.tensor_data("token_embd.weight") {
            Ok(data) => data,
            Err(e) => return Err(HipError::Invalid(format!("token_embd.weight: {e}"))),
        };
        let tok_kind = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| HipError::Invalid("missing token_embd.weight".into()))?
            .ty;
        let (index_heads, index_dim, _) = hp.index.unwrap_or((0, 0, 0));
        let shape = Shape4 {
            e: h.n_embd,
            hc: h.hc,
            index_max: index_heads * index_dim,
            index_dim,
            rank: h.rank,
            n_head: h.n_head,
            qdim: 2 * h.head_dim * h.n_head,
            kvdim: h.head_dim * h.n_head_kv,
            vdim: h.value_dim(),
            conv_dim: h.conv_dim(),
            n_v: h.n_v,
            ff: h.n_ff.max(h.n_sh),
            experts: h.n_expert,
            used: h.n_used,
            vocab: h.n_vocab,
            context,
            q8_n: h
                .n_embd
                .max(h.value_dim())
                .max(h.conv_dim())
                .max(2 * h.head_dim * h.n_head)
                .max(h.hc * h.n_embd)
                .max(h.rank),
        };
        let mut layers: Vec<Option<Layer4>> = (0..h.n_layer).map(|_| None).collect();
        let mut states: Vec<Option<State4>> = (0..h.n_layer).map(|_| None).collect();
        for il in 0..h.n_layer {
            if !mask[il] {
                continue;
            }
            let t = |name: &str| format!("blk.{il}.{name}");
            let hc = |prefix: &str| -> Result<Hc4, HipError> {
                Ok(Hc4 {
                    norm: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &format!("{prefix}_norm.weight"), h.hc * h.n_embd)?,
                    )?,
                    down: Mat::load(
                        &hip,
                        set,
                        &format!("{prefix}_down.weight"),
                        h.hc * h.n_embd,
                        h.rank,
                        1,
                    )?,
                    up: Mat::load(
                        &hip,
                        set,
                        &format!("{prefix}_up.weight"),
                        h.rank,
                        h.hc * h.n_embd,
                        1,
                    )?,
                    inject: Some(Mat::load(
                        &hip,
                        set,
                        &format!("{prefix}_inject.weight"),
                        h.hc * h.n_embd,
                        h.hc,
                        1,
                    )?),
                })
            };
            let mixer = if hp.recurrent[il] {
                states[il] = Some(State4::Linear(crate::model35::Gdn35 {
                    conv: f32_buffer(&hip, (h.conv_kernel - 1) * shape.conv_dim)?,
                    s: f32_buffer(&hip, h.n_v * h.ssm_head * h.ssm_head)?,
                }));
                Mixer4::Linear(Linear4 {
                    qkv: Mat::load(
                        &hip,
                        set,
                        &t("attn_qkv.weight"),
                        h.n_embd,
                        shape.conv_dim,
                        1,
                    )?,
                    gate: Mat::load(&hip, set, &t("attn_gate.weight"), h.n_embd, shape.vdim, 1)?,
                    conv_w: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ssm_conv1d.weight"), h.conv_kernel * shape.conv_dim)?,
                    )?,
                    dt_bias: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_dt.bias"), h.n_v)?)?,
                    a: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_a"), h.n_v)?)?,
                    beta: Mat::load(&hip, set, &t("ssm_beta.weight"), h.n_embd, h.n_v, 1)?,
                    alpha: Mat::load(&hip, set, &t("ssm_alpha.weight"), h.n_embd, h.n_v, 1)?,
                    norm: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_norm.weight"), h.ssm_head)?)?,
                    out: Mat::load(&hip, set, &t("ssm_out.weight"), shape.vdim, h.n_embd, 1)?,
                })
            } else {
                states[il] = Some(State4::Attn(crate::model35::Kv35 {
                    k: f32_buffer(&hip, context * shape.kvdim)?,
                    v: f32_buffer(&hip, context * shape.kvdim)?,
                }));
                let ratio = hp.ratios.get(il).copied().unwrap_or(0);
                let index = match (hp.index, ratio) {
                    (Some((heads, dim, _)), r)
                        if r > 0 && set.tensor_info(&t("indexer.q_proj.weight")).is_some() =>
                    {
                        let blocks = context / r + 1;
                        Some(Index4 {
                            q_proj: Mat::load(
                                &hip,
                                set,
                                &t("indexer.q_proj.weight"),
                                h.n_embd,
                                heads * dim,
                                1,
                            )?,
                            k_proj: Mat::load(
                                &hip,
                                set,
                                &t("indexer.k_proj.weight"),
                                h.n_embd,
                                dim,
                                1,
                            )?,
                            q_norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("indexer.q_norm.weight"), dim)?,
                            )?,
                            k_norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("indexer.k_norm.weight"), dim)?,
                            )?,
                            raw: f32_buffer(&hip, context * dim)?,
                            pooled: f32_buffer(&hip, blocks * dim)?,
                            scores: f32_buffer(&hip, blocks)?,
                        })
                    }
                    _ => None,
                };
                Mixer4::Attn(Attn4 {
                    q: Mat::load(&hip, set, &t("attn_q.weight"), h.n_embd, shape.qdim, 1)?,
                    k: Mat::load(&hip, set, &t("attn_k.weight"), h.n_embd, shape.kvdim, 1)?,
                    v: Mat::load(&hip, set, &t("attn_v.weight"), h.n_embd, shape.kvdim, 1)?,
                    o: Mat::load(
                        &hip,
                        set,
                        &t("attn_output.weight"),
                        shape.qdim / 2,
                        h.n_embd,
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
                    index,
                })
            };
            let moe = Moe35 {
                router: Mat::load(
                    &hip,
                    set,
                    &t("ffn_gate_inp.weight"),
                    h.n_embd,
                    h.n_expert,
                    1,
                )?,
                gate: Mat::load_expert(
                    &hip,
                    set,
                    &t("ffn_gate_exps.weight"),
                    h.n_embd,
                    h.n_ff,
                    h.n_expert,
                )?,
                up: Mat::load_expert(
                    &hip,
                    set,
                    &t("ffn_up_exps.weight"),
                    h.n_embd,
                    h.n_ff,
                    h.n_expert,
                )?,
                down: Mat::load_expert(
                    &hip,
                    set,
                    &t("ffn_down_exps.weight"),
                    h.n_ff,
                    h.n_embd,
                    h.n_expert,
                )?,
                sh_gate: Mat::load(&hip, set, &t("ffn_gate_shexp.weight"), h.n_embd, h.n_sh, 1)?,
                sh_up: Mat::load(&hip, set, &t("ffn_up_shexp.weight"), h.n_embd, h.n_sh, 1)?,
                sh_down: Mat::load(&hip, set, &t("ffn_down_shexp.weight"), h.n_sh, h.n_embd, 1)?,
                sh_gate_inp: Mat::load(&hip, set, &t("ffn_gate_inp_shexp.weight"), h.n_embd, 1, 1)?,
            };
            layers[il] = Some(Layer4 {
                hc_attn: hc(&t("hc_attn"))?,
                hc_ffn: hc(&t("hc_ffn"))?,
                mixer,
                moe,
            });
        }
        let ple = match (
            &hp.ple,
            hp.ple.as_ref().map(|p| mask[p.layer]).unwrap_or(false),
        ) {
            (Some(p), true) => {
                let t = |name: &str| format!("blk.{}.{name}", p.layer);
                let dh = h.hc * h.n_embd;
                Some(Ple4 {
                    key: Mat::load(&hip, set, &t("ple_key.weight"), h.n_embd, dh, 1)?,
                    value: Mat::load(&hip, set, &t("ple_value.weight"), h.n_embd, h.n_embd, 1)?,
                    norm_key: f32_buffer_of(&hip, &f32_vec(set, &t("ple_norm_key.weight"), dh)?)?,
                    norm_query: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ple_norm_query.weight"), dh)?,
                    )?,
                    norm_conv: f32_buffer_of(&hip, &f32_vec(set, &t("ple_norm_conv.weight"), dh)?)?,
                    conv_w: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ple_conv1d.weight"), p.conv_kernel * dh)?,
                    )?,
                })
            }
            _ => None,
        };
        let ple_hist = match &ple {
            Some(_) => {
                let p = hp.ple.as_ref().expect("PLE hp");
                Some(f32_buffer(
                    &hip,
                    (p.conv_kernel - 1) * p.ngram * h.hc * h.n_embd,
                )?)
            }
            None => None,
        };
        let head_hc = Hc4 {
            norm: f32_buffer_of(
                &hip,
                &f32_vec(set, "output_hc_norm.weight", h.hc * h.n_embd)?,
            )?,
            down: Mat::load(
                &hip,
                set,
                "output_hc_down.weight",
                h.hc * h.n_embd,
                h.rank,
                1,
            )?,
            up: Mat::load(&hip, set, "output_hc_up.weight", h.rank, h.hc * h.n_embd, 1)?,
            inject: None,
        };
        let output = if set.tensor_info("output.weight").is_some() {
            Mat::load(&hip, set, "output.weight", h.n_embd, h.n_vocab, 1)?
        } else {
            Mat::load(&hip, set, "token_embd.weight", h.n_embd, h.n_vocab, 1)?
        };
        let ple_hp = hp.ple.clone();
        let index_hp = hp.index;
        let ratios = hp.ratios.clone();
        let work = Work4::new(&hip, &shape)?;
        let cpu_state = cpu.new_state();
        // device allocations are not zeroed: the recurrent and PLE state starts from zeros, as after `reset`
        let mut model = Self {
            cpu,
            cpu_state,
            hip,
            context,
            mask: mask.to_vec(),
            index_hp,
            ratios,
            record_selections: false,
            last_selections: Vec::new(),
            ple,
            ple_hist,
            ple_hp,
            head_hc,
            output,
            theta_scale,
            sections,
            tok,
            tok_kind,
            layers,
            states,
            qsa_calls: 0,
            work,
            shape,
            hp: h,
            pos: 0,
            residual: None,
            keep_residual: false,
        };
        model.reset();
        Ok(model)
    }

    /// Number of layers on the device.
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.mask.iter().filter(|&&b| b).count()
    }
    /// The model's layer count.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        self.hp.n_layer
    }
    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }
    /// The next position.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Records the QSA selections of each token (diagnostic; the inference path records nothing by default).
    #[doc(hidden)]
    pub fn debug_record_selections(&mut self, on: bool) {
        self.record_selections = on;
        if !on {
            self.last_selections.clear();
        }
    }

    /// The device QSA selections of the last token (empty unless [`Self::debug_record_selections`] is on).
    #[doc(hidden)]
    #[must_use]
    pub fn debug_last_selections(&self) -> &[Selection4] {
        &self.last_selections
    }

    /// The number of QSA selections this sequence has made on the device (diagnostic).
    #[doc(hidden)]
    #[must_use]
    pub fn debug_qsa_calls(&self) -> usize {
        self.qsa_calls
    }

    /// Resets the sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.qsa_calls = 0;
        self.last_selections.clear();
        self.cpu_state = self.cpu.new_state();
        if let Some(hist) = &self.ple_hist {
            let p = self.ple_hp.as_ref().expect("PLE hp");
            let _ = self.hip.fill_zero(
                hist,
                (p.conv_kernel - 1) * p.ngram * self.shape.hc * self.shape.e,
            );
        }
        for s in self.states.iter().flatten() {
            match s {
                State4::Linear(g) => {
                    let _ = self
                        .hip
                        .fill_zero(&g.conv, (self.hp.conv_kernel - 1) * self.shape.conv_dim);
                    let _ = self
                        .hip
                        .fill_zero(&g.s, self.hp.n_v * self.hp.ssm_head * self.hp.ssm_head);
                }
                State4::Attn(_) => {}
            }
        }
    }

    /// Runs one token.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a fault.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        self.step(token, true)
    }

    /// Runs one token and returns its logits with the residual stream after the last layer (`hc * e` values), which an
    /// MTP draft head pairs with the token ids (S06-R015).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), HipError> {
        self.keep_residual = true;
        let r = self.step(token, true);
        self.keep_residual = false;
        let logits = r?;
        Ok((logits, self.residual.take().unwrap_or_default()))
    }

    /// Reads `tokens` into the sequence without computing logits (prompt prefill: the hyper-connection head and the
    /// output matvec are skipped; the state ends exactly as after [`Self::forward`] on each token).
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
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.shape.vocab) {
            return Err(HipError::Invalid(format!(
                "token {t} outside the vocabulary {}",
                self.shape.vocab
            )));
        }
        for &t in tokens {
            self.step(t, false)?;
        }
        Ok(())
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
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
        let pos = self.pos;
        self.last_selections.clear();
        let hip = &self.hip;
        let w = &mut self.work;
        // start the stream: a device layer 0 repeats the host gather, otherwise the CPU embed runs
        if self.mask[0] {
            let rb = Mat::row_bytes(self.tok_kind, s.e);
            let at = token as usize * rb;
            let mut row = vec![0f32; s.e];
            dequantize_row(
                self.tok_kind,
                self.tok.get(at..at + rb).ok_or_else(|| {
                    HipError::Invalid(format!("embedding row {token} outside the table"))
                })?,
                &mut row,
            )
            .map_err(|e| HipError::Invalid(format!("embedding row {token}: {e}")))?;
            hip.upload_f32(&w.x, &row)?;
            hip.repeat(&w.x, s.e, s.hc, &w.res)?;
        } else {
            let res = self
                .cpu
                .embed(&mut self.cpu_state, token, None)
                .map_err(model_error)?;
            hip.upload_f32(&w.res, &res)?;
        }
        self.cpu_state.pos = pos as u32;
        for il in 0..self.hp.n_layer {
            if let (Some(ple), Some(hist), Some(ph)) = (&self.ple, &self.ple_hist, &self.ple_hp)
                && ph.layer == il
                && let Some(emb) = self.cpu.ple_embedding_for(&self.cpu_state, token)
            {
                hip.upload_f32(&w.x, &emb)?;
                ple_block(hip, ple, ph, w, s, hist, self.hp.eps)?;
            }
            if self.mask[il] {
                let layer = self.layers[il].as_ref().expect("device layer weights");
                device_layer(
                    hip,
                    layer,
                    &mut self.states[il],
                    w,
                    s,
                    &self.hp,
                    self.index_hp,
                    self.ratios.get(il).copied().unwrap_or(0),
                    &mut self.qsa_calls,
                    self.record_selections,
                    &mut self.last_selections,
                    il,
                    pos,
                    self.theta_scale,
                    self.sections.as_ref(),
                )?;
            } else {
                let mut res = hip.download_f32(&w.res, s.hc * s.e)?;
                self.cpu
                    .forward_layers(&mut self.cpu_state, &mut res, il..il + 1, token, None)
                    .map_err(model_error)?;
                hip.upload_f32(&w.res, &res)?;
            }
        }
        if !want_logits {
            self.cpu.advance(&mut self.cpu_state, token);
            self.pos += 1;
            return Ok(Vec::new());
        }
        if self.keep_residual {
            self.residual = Some(hip.download_f32(&w.res, s.hc * s.e)?);
        }
        // the hyper-connection head on the device
        hc_mix(hip, &self.head_hc, w, s, self.hp.eps)?;
        hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        self.output.matvec(hip, None, &w.hc_cur, q8, &w.logits)?;
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.cpu.advance(&mut self.cpu_state, token);
        self.pos += 1;
        Ok(logits)
    }
}

/// One device layer.
#[allow(clippy::too_many_arguments)]
fn device_layer(
    hip: &Hip,
    layer: &Layer4,
    state: &mut Option<State4>,
    w: &mut Work4,
    s: &Shape4,
    hp: &Hp4,
    index_hp: Option<(usize, usize, usize)>,
    ratio: usize,
    qsa_calls: &mut usize,
    record: bool,
    last_selections: &mut Vec<Selection4>,
    il: usize,
    pos: usize,
    theta_scale: f32,
    sections: Option<&Buffer>,
) -> Result<(), HipError> {
    // hyper-connection read
    hc_mix(hip, &layer.hc_attn, w, s, hp.eps)?;
    hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
    match &layer.mixer {
        Mixer4::Attn(a) => {
            // QSA: the indexer projections, pooling, norm/rope and block scores run on the device; the cell set is the
            // engine's own `selection` over the downloaded scores, so the device and the CPU reference select alike.
            let (heads, dim, top_k) = index_hp.unwrap_or((0, 0, 0));
            let n_cells = pos + 1;
            let (cells_arg, n_sel) = if let Some(idx) = &a.index {
                let q8 = Some((&w.q8d, &w.q8s));
                idx.k_proj.matvec(hip, None, &w.hc_cur, q8, &w.idx_k)?;
                hip.indexer_append(&idx.raw, &w.idx_k, pos, dim)?;
                let ratio = ratio.max(1);
                if n_cells.is_multiple_of(ratio) {
                    let block = n_cells / ratio - 1;
                    let first = block * ratio;
                    hip.indexer_pool(&idx.raw, first, ratio, dim, &w.idx_mean)?;
                    hip.qk_norm_rope(
                        &w.idx_mean,
                        &idx.k_norm,
                        1,
                        dim,
                        hp.n_rot,
                        hp.eps,
                        first as u32,
                        theta_scale,
                        None,
                        &w.idx_pooled,
                    )?;
                    hip.copy_at(&w.idx_pooled, &idx.pooled, block * dim, dim)?;
                }
                let width = top_k + ratio.saturating_sub(1);
                if n_cells > width {
                    idx.q_proj.matvec(hip, None, &w.hc_cur, q8, &w.idx_q)?;
                    hip.qk_norm_rope(
                        &w.idx_q,
                        &idx.q_norm,
                        heads,
                        dim,
                        hp.n_rot,
                        hp.eps,
                        pos as u32,
                        theta_scale,
                        sections,
                        &w.idx_qn,
                    )?;
                    let n_blocks = n_cells / ratio;
                    hip.indexer_scores(&w.idx_qn, &idx.pooled, n_blocks, heads, dim, &idx.scores)?;
                    let scores = hip.download_f32(&idx.scores, n_blocks)?;
                    let cells = strata_engine::qsa::selection(&scores, n_cells, ratio, width);
                    if cells.len() * 4 > w.cells.bytes {
                        return Err(HipError::Invalid("QSA cell set outside the buffer".into()));
                    }
                    let mut bytes = Vec::with_capacity(cells.len() * 4);
                    for &cell in &cells {
                        bytes.extend_from_slice(&(cell as i32).to_le_bytes());
                    }
                    hip.upload(&w.cells, &bytes)?;
                    *qsa_calls += 1;
                    if record {
                        last_selections.push(Selection4 {
                            layer: il,
                            pos,
                            cur: hip.download_f32(&w.hc_cur, s.e)?,
                            cells: cells.clone(),
                            scores: scores.clone(),
                        });
                    }
                    (Some(&w.cells), cells.len())
                } else {
                    (None, n_cells)
                }
            } else {
                (None, n_cells)
            };
            let q8 = Some((&w.q8d, &w.q8s));
            a.q.matvec(hip, None, &w.hc_cur, q8, &w.qfull)?;
            a.k.matvec(hip, None, &w.hc_cur, q8, &w.kraw)?;
            a.v.matvec(hip, None, &w.hc_cur, q8, &w.vraw)?;
            hip.split_qgate(&w.qfull, &w.q, &w.gate_a, hp.n_head, hp.head_dim)?;
            hip.qk_norm_rope(
                &w.q,
                &a.q_norm,
                hp.n_head,
                hp.head_dim,
                hp.n_rot,
                hp.eps,
                pos as u32,
                theta_scale,
                sections,
                &w.q,
            )?;
            hip.qk_norm_rope(
                &w.kraw,
                &a.k_norm,
                hp.n_head_kv,
                hp.head_dim,
                hp.n_rot,
                hp.eps,
                pos as u32,
                theta_scale,
                sections,
                &w.k,
            )?;
            let State4::Attn(cache) = state.as_ref().expect("attention state") else {
                return Err(HipError::Invalid("attention state kind".into()));
            };
            hip.kv_append(
                &w.k,
                &w.vraw,
                &cache.k,
                &cache.v,
                hp.n_head_kv,
                hp.head_dim,
                pos,
            )?;
            hip.attention(
                &w.q,
                &cache.k,
                &cache.v,
                Some(&w.gate_a),
                cells_arg,
                n_sel,
                hp.n_head,
                hp.n_head_kv,
                hp.head_dim,
                &w.scores,
                &w.att,
            )?;
            hip.quantize_q8_0(&w.att, &w.q8d, &w.q8s, s.qdim / 2)?;
            a.o.matvec(hip, None, &w.att, q8, &w.block)?;
        }
        Mixer4::Linear(l) => {
            let q8 = Some((&w.q8d, &w.q8s));
            l.qkv.matvec(hip, None, &w.hc_cur, q8, &w.qkv)?;
            l.gate.matvec(hip, None, &w.hc_cur, q8, &w.z)?;
            l.beta.matvec(hip, None, &w.hc_cur, q8, &w.beta_raw)?;
            l.alpha.matvec(hip, None, &w.hc_cur, q8, &w.alpha_raw)?;
            let braw = hip.download_f32(&w.beta_raw, hp.n_v)?;
            let araw = hip.download_f32(&w.alpha_raw, hp.n_v)?;
            let dt = hip.download_f32(&l.dt_bias, hp.n_v)?;
            let aa = hip.download_f32(&l.a, hp.n_v)?;
            let mut beta = vec![0f32; hp.n_v];
            let mut g = vec![0f32; hp.n_v];
            for h in 0..hp.n_v {
                beta[h] = 1.0 / (1.0 + (-braw[h]).exp());
                let x = araw[h] + dt[h];
                let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                g[h] = sp * aa[h];
            }
            hip.upload_f32(&w.beta, &beta)?;
            hip.upload_f32(&w.g, &g)?;
            let State4::Linear(st) = state.as_ref().expect("linear state") else {
                return Err(HipError::Invalid("linear state kind".into()));
            };
            hip.gdn_conv(
                &st.conv,
                &w.qkv,
                &l.conv_w,
                &w.conv_out,
                s.conv_dim,
                hp.conv_kernel,
            )?;
            let key = hp.n_k * hp.ssm_head;
            hip.gdn_l2_at(&w.conv_out, 0, hp.n_k, hp.ssm_head, hp.eps)?;
            hip.gdn_l2_at(&w.conv_out, key * 4, hp.n_k, hp.ssm_head, hp.eps)?;
            let scale = 1.0 / (hp.ssm_head as f32).sqrt();
            hip.gdn_scale_at(&w.conv_out, 0, key, scale)?;
            hip.gdn_delta_at(
                &st.s,
                &w.conv_out,
                0,
                key * 4,
                2 * key * 4,
                &w.g,
                &w.beta,
                &w.delta,
                hp.n_v,
                hp.n_k,
                hp.ssm_head,
            )?;
            hip.gdn_norm_gate(
                &w.delta,
                &w.z,
                &l.norm,
                hp.eps,
                hp.n_v,
                hp.ssm_head,
                true,
                &w.normed,
            )?;
            hip.quantize_q8_0(&w.normed, &w.q8d, &w.q8s, s.vdim)?;
            l.out.matvec(hip, None, &w.normed, q8, &w.block)?;
        }
    }
    hip.hc_combine(&w.res, &w.block, &w.hc_inject, s.e, s.hc)?;
    // FFN half
    hc_mix(hip, &layer.hc_ffn, w, s, hp.eps)?;
    hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
    moe4(hip, &layer.moe, w, s, hp.n_ff, hp.n_sh, hp.n_used)?;
    hip.hc_combine(&w.res, &w.ffn, &w.hc_inject, s.e, s.hc)?;
    Ok(())
}

/// The PLE block: key/value projections, the per-stream gate, the dilated conv and the stream add.
fn ple_block(
    hip: &Hip,
    ple: &Ple4,
    ph: &PleHp,
    w: &mut Work4,
    s: &Shape4,
    hist: &Buffer,
    eps: f32,
) -> Result<(), HipError> {
    hip.quantize_q8_0(&w.x, &w.q8d, &w.q8s, s.e)?;
    let q8 = Some((&w.q8d, &w.q8s));
    ple.key.matvec(hip, None, &w.x, q8, &w.ple_key)?;
    ple.value.matvec(hip, None, &w.x, q8, &w.ple_value)?;
    hip.hc_norm(&w.ple_key, &ple.norm_key, s.e, s.hc, eps, &w.ple_gated)?;
    hip.hc_norm(&w.res, &ple.norm_query, s.e, s.hc, eps, &w.ple_query)?;
    let scale = 1.0 / (s.e as f32).sqrt();
    hip.ple_gates(&w.ple_gated, &w.ple_query, s.e, s.hc, scale, &w.ple_gates)?;
    hip.ple_gated(&w.ple_value, &w.ple_gates, s.e, s.hc, &w.ple_gated)?;
    hip.hc_norm(&w.ple_gated, &ple.norm_conv, s.e, s.hc, eps, &w.ple_norm)?;
    hip.ple_conv(
        hist,
        &w.ple_norm,
        &ple.conv_w,
        &w.ple_conv,
        s.hc * s.e,
        ph.conv_kernel,
        ph.ngram,
    )?;
    hip.ple_add(&w.res, &w.ple_gated, &w.ple_conv, s.hc * s.e)?;
    Ok(())
}

/// The hyper-connection read: norm, bottleneck, gate, sum, inject.
fn hc_mix(hip: &Hip, hc: &Hc4, w: &mut Work4, s: &Shape4, eps: f32) -> Result<(), HipError> {
    hip.hc_norm(&w.res, &hc.norm, s.e, s.hc, eps, &w.xn)?;
    hip.quantize_q8_0(&w.xn, &w.q8d, &w.q8s, s.hc * s.e)?;
    let q8 = Some((&w.q8d, &w.q8s));
    hc.down.matvec(hip, None, &w.xn, q8, &w.hc_lo)?;
    hip.silu_scale(&w.hc_lo, s.rank, 1.0 / s.hc as f32)?;
    // the up projection is 16-bit in every known pack, so a rank that is not a whole Q8_0 block is fine there
    if s.rank.is_multiple_of(32) {
        hip.quantize_q8_0(&w.hc_lo, &w.q8d, &w.q8s, s.rank)?;
    }
    let q8 = Some((&w.q8d, &w.q8s));
    hc.up.matvec(hip, None, &w.hc_lo, q8, &w.hc_gate)?;
    hip.hc_sum(&w.xn, &w.hc_gate, s.e, s.hc, &w.hc_cur)?;
    if let Some(inj) = &hc.inject {
        hip.quantize_q8_0(&w.xn, &w.q8d, &w.q8s, s.hc * s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        inj.matvec(hip, None, &w.xn, q8, &w.hc_inject)?;
    } else {
        hip.fill_zero(&w.hc_inject, s.hc)?;
    }
    Ok(())
}

/// The MoE half, duplicated from `model35`'s shape (the work buffers are structurally identical).
fn moe4(
    hip: &Hip,
    moe: &Moe35,
    w: &mut Work4,
    s: &Shape4,
    n_ff: usize,
    n_sh: usize,
    used: usize,
) -> Result<(), HipError> {
    let q8 = Some((&w.q8d, &w.q8s));
    moe.router.matvec(hip, None, &w.hc_cur, q8, &w.logits)?;
    hip.router(&w.logits, s.experts, used, true, &w.probs, &w.ids, &w.wts)?;
    let ids = hip.download_i32(&w.ids, used)?;
    let wts = hip.download_f32(&w.wts, used)?;
    hip.fill_zero(&w.ffn, s.e)?;
    for (&expert, &weight) in ids.iter().zip(&wts) {
        let expert =
            usize::try_from(expert).map_err(|_| HipError::Invalid("negative expert".into()))?;
        if expert >= s.experts {
            return Err(HipError::Invalid(format!(
                "expert {expert} outside {}",
                s.experts
            )));
        }
        hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
        moe.gate.matvec(hip, Some(expert), &w.hc_cur, q8, &w.gate)?;
        moe.up.matvec(hip, Some(expert), &w.hc_cur, q8, &w.up)?;
        hip.silu_mul(&w.gate, &w.up, n_ff)?;
        hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_ff)?;
        moe.down.matvec(hip, Some(expert), &w.gate, q8, &w.tmp)?;
        hip.axpy_weight(&w.ffn, &w.tmp, weight, s.e)?;
    }
    hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
    moe.sh_gate.matvec(hip, None, &w.hc_cur, q8, &w.gate)?;
    moe.sh_up.matvec(hip, None, &w.hc_cur, q8, &w.up)?;
    hip.silu_mul(&w.gate, &w.up, n_sh)?;
    hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_sh)?;
    moe.sh_down.matvec(hip, None, &w.gate, q8, &w.tmp)?;
    moe.sh_gate_inp
        .matvec(hip, None, &w.hc_cur, q8, &w.scalar)?;
    let z = hip.download_f32(&w.scalar, 1)?[0];
    let gate = strata_engine::ops::silu(z) / z;
    hip.axpy_weight(&w.ffn, &w.tmp, gate, s.e)?;
    Ok(())
}

/// A `qwen4exp` model on the HIP device with the PLE layer on the CPU.
pub struct HipQwen4<'a> {
    cpu: Qwen4Exp<'a>,
    cpu_state: strata_engine::model4::SeqState4,
    hip: Hip,
    context: usize,
    mask: Vec<bool>,
    index_hp: Option<(usize, usize, usize)>,
    ratios: Vec<usize>,
    record_selections: bool,
    last_selections: Vec<Selection4>,
    ple: Option<Ple4>,
    ple_hist: Option<Buffer>,
    ple_hp: Option<PleHp>,
    head_hc: Hc4,
    output: Mat,
    theta_scale: f32,
    sections: Option<Buffer>,
    tok: &'a [u8],
    tok_kind: GgmlType,
    layers: Vec<Option<Layer4>>,
    states: Vec<Option<State4>>,
    qsa_calls: usize,
    work: Work4,
    shape: Shape4,
    hp: Hp4,
    pos: usize,
    /// The residual stream (`hc * e` values) of the token just run, kept for an MTP draft head when requested.
    residual: Option<Vec<f32>>,
    keep_residual: bool,
}

impl HipQwen4<'_> {
    /// The sequence as one host state over all layers: device layers read back (attention KV cells with the indexer's
    /// raw and pooled keys, delta-net conv/recurrent state, the PLE history when its block is on the device), the
    /// others taken from the CPU tail. For slot files and saved sessions (S19-R104 on HIP).
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<strata_engine::model4::SeqState4, HipError> {
        use strata_engine::attention::{KvCache, KvFormat, KvStore};
        use strata_engine::deltanet::LinearState;
        use strata_engine::model::LayerState;
        let width = self.shape.kvdim;
        let conv_len = (self.hp.conv_kernel - 1) * self.shape.conv_dim;
        let s_len = self.hp.n_v * self.hp.ssm_head * self.hp.ssm_head;
        let mut layers = Vec::with_capacity(self.cpu_state.layers.len());
        for (l, tail) in self.cpu_state.layers.iter().enumerate() {
            if !self.mask[l] {
                layers.push(tail.clone());
                continue;
            }
            match &self.states[l] {
                Some(State4::Attn(kv)) => {
                    let k = self.hip.download_f32(&kv.k, self.pos * width)?;
                    let v = self.hip.download_f32(&kv.v, self.pos * width)?;
                    let mut index = strata_engine::qsa::IndexCache::default();
                    if let (Some(Mixer4::Attn(a)), Some((_, dim, _))) =
                        (self.layers[l].as_ref().map(|x| &x.mixer), self.index_hp)
                        && let Some(idx) = &a.index
                        && self.pos > 0
                    {
                        let ratio = self.ratios.get(l).copied().unwrap_or(0).max(1);
                        index.dim = dim;
                        index.ratio = ratio;
                        index.raw = self.hip.download_f32(&idx.raw, self.pos * dim)?;
                        index.pooled =
                            self.hip.download_f32(&idx.pooled, self.pos / ratio * dim)?;
                    }
                    layers.push(LayerState::Attn(KvCache {
                        format: KvFormat::F32,
                        k: KvStore::from_f32(KvFormat::F32, &k, width),
                        v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                        index,
                    }));
                }
                Some(State4::Linear(g)) => layers.push(LayerState::Linear(LinearState {
                    conv: self.hip.download_f32(&g.conv, conv_len)?,
                    s: self.hip.download_f32(&g.s, s_len)?,
                })),
                None => {
                    return Err(HipError::Invalid(format!("layer {l} has no device state")));
                }
            }
        }
        let ple_hist = match (&self.ple_hist, &self.ple_hp) {
            (Some(h), Some(p)) => self.hip.download_f32(
                h,
                (p.conv_kernel - 1) * p.ngram * self.shape.hc * self.shape.e,
            )?,
            _ => self.cpu_state.ple_hist.clone(),
        };
        Ok(strata_engine::model4::SeqState4 {
            pos: self.pos as u32,
            layers,
            ple_hist,
            prev: self.cpu_state.prev.clone(),
        })
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(
        &mut self,
        state: strata_engine::model4::SeqState4,
    ) -> Result<(), HipError> {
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
        let s_len = self.hp.n_v * self.hp.ssm_head * self.hp.ssm_head;
        let f32_bytes = |d: &[f32]| -> Vec<u8> { d.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let mut tail = self.cpu.new_state();
        for (l, layer) in state.layers.into_iter().enumerate() {
            if !self.mask[l] {
                tail.layers[l] = layer;
                continue;
            }
            match (layer, &self.states[l]) {
                (LayerState::Attn(c), Some(State4::Attn(kv))) => {
                    let (k, v) = (c.k.to_f32(), c.v.to_f32());
                    if k.len() != pos * width || v.len() != pos * width {
                        return Err(HipError::Invalid(format!(
                            "layer {l} of the slot holds {} values, expected {}",
                            k.len(),
                            pos * width
                        )));
                    }
                    for (buf, data) in [(&kv.k, &k), (&kv.v, &v)] {
                        if !data.is_empty() {
                            self.hip.upload_at(buf, 0, &f32_bytes(data))?;
                        }
                    }
                    if let Some(Mixer4::Attn(a)) = self.layers[l].as_ref().map(|x| &x.mixer)
                        && let Some(idx) = &a.index
                    {
                        if !c.index.raw.is_empty() {
                            self.hip.upload_at(&idx.raw, 0, &f32_bytes(&c.index.raw))?;
                        }
                        if !c.index.pooled.is_empty() {
                            self.hip
                                .upload_at(&idx.pooled, 0, &f32_bytes(&c.index.pooled))?;
                        }
                    }
                }
                (LayerState::Linear(ls), Some(State4::Linear(g))) => {
                    if ls.conv.len() != conv_len || ls.s.len() != s_len {
                        return Err(HipError::Invalid(format!(
                            "layer {l} of the slot has a recurrent state of another shape"
                        )));
                    }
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
        if let (Some(h), Some(p)) = (&self.ple_hist, &self.ple_hp) {
            let want = (p.conv_kernel - 1) * p.ngram * self.shape.hc * self.shape.e;
            if state.ple_hist.len() != want {
                return Err(HipError::Invalid(
                    "the slot's PLE history is of another shape".into(),
                ));
            }
            self.hip.upload_f32(h, &state.ple_hist)?;
        }
        tail.pos = state.pos;
        tail.ple_hist = state.ple_hist;
        tail.prev = state.prev;
        self.cpu_state = tail;
        self.pos = pos;
        Ok(())
    }

    /// The model, for binding a decoded slot to it.
    #[must_use]
    pub fn cpu(&self) -> &strata_engine::model4::Qwen4Exp<'_> {
        &self.cpu
    }
}
