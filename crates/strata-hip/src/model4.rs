//! `qwen4exp` on the HIP device: hyper-connection streams, the sigmoid-gated delta net, gated attention and the
//! renormalised shared-expert MoE (spec S11-R013, ADR 0019).
//!
//! This slice keeps the per-layer-embedding (PLE) layer on the CPU and runs the other layers on the device one at a time,
//! transferring the hyper-connection stream at each boundary. Attention is dense; the CPU engine guarantees that dense
//! attention is exactly the sparse QSA selection while the cache is within `dense_limit`, so the context is refused past
//! that limit. The tensor kinds the Swift pack uses (BF16/F16/F32, Q2_0, Q6_K, Q8_0, IQ1_M, IQ2_XXS, IQ2_S, IQ3_S,
//! IQ4_NL, IQ4_XS) are all on the exact or native path.

use strata_engine::model4::Qwen4Exp;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::model35::Moe35;
use crate::qwen3moe::{Mat, f32_vec, model_error};
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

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
    q8d: Buffer,
    q8s: Buffer,
}

/// The buffer shapes.
struct Shape4 {
    e: usize,
    hc: usize,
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

/// The dense-attention cell budget: the indexer's `top_k` plus the largest compress ratio minus one; unlimited when the
/// model has no indexer (then the CPU's own `dense_limit` is used).
fn device_dense_limit(hp: &strata_engine::model4::Hp4) -> usize {
    match hp.index {
        Some((_, _, top)) => {
            let ratio = hp.ratios.iter().copied().max().unwrap_or(1);
            top.saturating_add(ratio.saturating_sub(1))
        }
        None => hp.dense_limit,
    }
}

/// Chooses the device layers under `budget`; the PLE layer stays on the CPU.
///
/// # Errors
/// [`HipError::Unsupported`] when no other layer fits.
pub fn plan_layers(set: &GgufSet, context: usize, budget: u64) -> Result<Vec<bool>, HipError> {
    let cpu = Qwen4Exp::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    let dense = device_dense_limit(hp);
    if context > dense {
        return Err(HipError::Unsupported(format!(
            "qwen4exp context {context} needs QSA on the device (dense limit {dense})"
        )));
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
    let mut used = 64 * 1024 * 1024;
    let mut mask = vec![false; h.n_layer];
    for (il, slot) in mask.iter_mut().enumerate() {
        if Some(il) == h.ple_layer {
            continue;
        }
        let prefix = format!("blk.{il}.");
        let mut layer = 0u64;
        for name in set.tensor_names().filter(|n| n.starts_with(&prefix)) {
            layer += bytes(name);
        }
        layer += if hp.recurrent[il] { linear_state } else { kv };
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
        let dense = device_dense_limit(hp);
        if context == 0 || mask.len() != hp.n_layer || context > dense {
            return Err(HipError::Invalid(format!(
                "bad qwen4exp context/mask (dense limit {dense})"
            )));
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
        if h.ple_layer == Some(0) {
            return Err(HipError::Unsupported(
                "a PLE block on layer 0 would need the device PLE kernels".into(),
            ));
        }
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
        let shape = Shape4 {
            e: h.n_embd,
            hc: h.hc,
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
                .max(2 * h.head_dim * h.n_head),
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
                gate: Mat::load(
                    &hip,
                    set,
                    &t("ffn_gate_exps.weight"),
                    h.n_embd,
                    h.n_ff,
                    h.n_expert,
                )?,
                up: Mat::load(
                    &hip,
                    set,
                    &t("ffn_up_exps.weight"),
                    h.n_embd,
                    h.n_ff,
                    h.n_expert,
                )?,
                down: Mat::load(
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
        let work = Work4::new(&hip, &shape)?;
        let cpu_state = cpu.new_state();
        Ok(Self {
            cpu,
            cpu_state,
            hip,
            context,
            dense_limit: dense,
            mask: mask.to_vec(),
            theta_scale,
            sections,
            tok,
            tok_kind,
            layers,
            states,
            work,
            shape,
            hp: h,
            pos: 0,
        })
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

    /// Resets the sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.cpu_state = self.cpu.new_state();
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
        let s = &self.shape;
        if token as usize >= s.vocab {
            return Err(HipError::Invalid(format!(
                "token {token} outside the vocabulary {}",
                s.vocab
            )));
        }
        if self.pos >= self.context.min(self.dense_limit) {
            return Err(HipError::Invalid(format!(
                "context {} is full (dense limit {})",
                self.context, self.dense_limit
            )));
        }
        let pos = self.pos;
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
            if self.mask[il] {
                let layer = self.layers[il].as_ref().expect("device layer weights");
                device_layer(
                    hip,
                    layer,
                    &mut self.states[il],
                    w,
                    s,
                    &self.hp,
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
        let logits = {
            let res = hip.download_f32(&w.res, s.hc * s.e)?;
            self.cpu.advance(&mut self.cpu_state, token);
            self.cpu.head(&res, None).map_err(model_error)?
        };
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
    pos: usize,
    theta_scale: f32,
    sections: Option<&Buffer>,
) -> Result<(), HipError> {
    // hyper-connection read
    hc_mix(hip, &layer.hc_attn, w, s, hp.eps)?;
    match &layer.mixer {
        Mixer4::Attn(a) => {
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
                pos + 1,
                hp.n_head,
                hp.n_head_kv,
                hp.head_dim,
                &w.scores,
                &w.att,
            )?;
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

/// The hyper-connection read: norm, bottleneck, gate, sum, inject.
fn hc_mix(hip: &Hip, hc: &Hc4, w: &mut Work4, s: &Shape4, eps: f32) -> Result<(), HipError> {
    let q8 = Some((&w.q8d, &w.q8s));
    hip.hc_norm(&w.res, &hc.norm, s.e, s.hc, eps, &w.xn)?;
    hc.down.matvec(hip, None, &w.xn, q8, &w.hc_lo)?;
    hip.silu_scale(&w.hc_lo, s.rank, 1.0 / s.hc as f32)?;
    hc.up.matvec(hip, None, &w.hc_lo, q8, &w.hc_gate)?;
    hip.hc_sum(&w.xn, &w.hc_gate, s.e, s.hc, &w.hc_cur)?;
    if let Some(inj) = &hc.inject {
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
    dense_limit: usize,
    mask: Vec<bool>,
    theta_scale: f32,
    sections: Option<Buffer>,
    tok: &'a [u8],
    tok_kind: GgmlType,
    layers: Vec<Option<Layer4>>,
    states: Vec<Option<State4>>,
    work: Work4,
    shape: Shape4,
    hp: Hp4,
    pos: usize,
}
