//! `qwen35moe` on the HIP device: GDN recurrent layers, gated full-attention layers and the shared-expert MoE
//! (spec S11-R013, ADR 0019).
//!
//! The graph mirrors `strata_engine::model::Qwen35Moe`: attention layers use QK norm + RoPE on the first `n_rot`
//! dimensions and a sigmoid output gate; recurrent layers run the causal conv, the L2 norms, the delta-rule recurrence
//! and the gated head norm; every layer ends in the renormalised top-k MoE with a `silu(z)/z` shared expert. The device
//! kernels use the CPU reference's orders (f64 RMS sums, the llama f32 dot, libm exp for the gates), so the synthetic
//! comparison is strict; imported kinds can be the exact F32/F16/BF16/Q8_0/K-quant/IQ2_XXS/IQ3_XXS path or the native
//! kernels for IQ4_XS/Q2_0.

use strata_engine::model::{Qwen35Moe, SeqState};
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::qwen3moe::{Mat, f32_vec, model_error};
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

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
    /// Shared expert width.
    pub n_ff_shexp: usize,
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
    Attn(Attn35),
    Linear(Linear35),
}

/// One layer.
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
pub fn plan_split(set: &GgufSet, context: usize, budget: u64) -> Result<usize, HipError> {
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
        + 64 * 1024 * 1024;
    let h = Hp35 {
        n_layer: hp.n_layer,
        n_embd: hp.n_embd,
        n_head: hp.n_head,
        n_head_kv: hp.n_head_kv,
        head_dim: hp.head_dim,
        n_rot: hp.n_rot,
        n_expert: hp.n_expert,
        n_expert_used: hp.n_expert_used,
        n_ff_exp: hp.n_ff_exp,
        n_ff_shexp: hp.n_ff_shexp,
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
            layer += (context * h.n_head_kv * h.head_dim * 4 * 2) as u64;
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
        let cpu = Qwen35Moe::load(set).map_err(model_error)?;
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
        if !cpu.rope_scaling().is_none() {
            return Err(HipError::Unsupported(
                "rope scaling (linear/yarn) is not ported to the HIP qwen35moe kernels".into(),
            ));
        }
        let h = Hp35 {
            n_layer: hp.n_layer,
            n_embd: hp.n_embd,
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_rot: hp.n_rot,
            n_expert: hp.n_expert,
            n_expert_used: hp.n_expert_used,
            n_ff_exp: hp.n_ff_exp,
            n_ff_shexp: hp.n_ff_shexp,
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
                .max(2 * h.head_dim * h.n_head),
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
        let mut layers = Vec::with_capacity(split);
        let mut kv = Vec::with_capacity(split);
        let mut gdn = Vec::with_capacity(split);
        for il in 0..split {
            let t = |name: &str| format!("blk.{il}.{name}");
            let mixer = if h.is_attention(il) {
                kv.push(Some(Kv35 {
                    k: f32_buffer(&hip, context * shape.kvdim)?,
                    v: f32_buffer(&hip, context * shape.kvdim)?,
                }));
                gdn.push(None);
                Mixer35::Attn(Attn35 {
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
                })
            } else {
                kv.push(None);
                gdn.push(Some(Gdn35 {
                    conv: f32_buffer(&hip, (h.conv_kernel - 1) * shape.conv_dim)?,
                    s: f32_buffer(&hip, h.n_v_heads * h.ssm_head_dim * h.ssm_head_dim)?,
                }));
                Mixer35::Linear(Linear35 {
                    qkv: Mat::load(&hip, set, &t("attn_qkv.weight"), e, shape.conv_dim, 1)?,
                    gate: Mat::load(&hip, set, &t("attn_gate.weight"), e, shape.vdim, 1)?,
                    conv_w: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ssm_conv1d.weight"), h.conv_kernel * shape.conv_dim)?,
                    )?,
                    dt_bias: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_dt.bias"), h.n_v_heads)?)?,
                    a: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_a"), h.n_v_heads)?)?,
                    beta: Mat::load(&hip, set, &t("ssm_beta.weight"), e, h.n_v_heads, 1)?,
                    alpha: Mat::load(&hip, set, &t("ssm_alpha.weight"), e, h.n_v_heads, 1)?,
                    norm: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ssm_norm.weight"), h.ssm_head_dim)?,
                    )?,
                    out: Mat::load(&hip, set, &t("ssm_out.weight"), shape.vdim, e, 1)?,
                })
            };
            let moe = Moe35 {
                router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                gate: Mat::load_expert(&hip, set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                up: Mat::load_expert(&hip, set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                down: Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                sh_gate: Mat::load(&hip, set, &t("ffn_gate_shexp.weight"), e, nsh, 1)?,
                sh_up: Mat::load(&hip, set, &t("ffn_up_shexp.weight"), e, nsh, 1)?,
                sh_down: Mat::load(&hip, set, &t("ffn_down_shexp.weight"), nsh, e, 1)?,
                sh_gate_inp: Mat::load(&hip, set, &t("ffn_gate_inp_shexp.weight"), e, 1, 1)?,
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
        let work = Work35::new(&hip, &shape)?;
        let cpu_state = cpu.new_state();
        // device allocations are not zeroed: the recurrent and PLE state starts from zeros, as after `reset`
        let mut model = Self {
            cpu,
            cpu_state,
            hip,
            context,
            split,
            theta_scale,
            sections,
            tok_embd,
            embed_host,
            output_norm,
            output,
            layers,
            kv,
            gdn,
            work,
            shape,
            hp: h,
            pos: 0,
        };
        model.reset();
        Ok(model)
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

    /// Drops the sequence state (KV cells are overwritten; the GDN conv and recurrent state are zeroed).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.cpu_state = self.cpu.new_state();
        for s in self.gdn.iter().flatten() {
            let _ = self
                .hip
                .fill_zero(&s.conv, (self.hp.conv_kernel - 1) * self.shape.conv_dim);
            let _ = self.hip.fill_zero(
                &s.s,
                self.hp.n_v_heads * self.hp.ssm_head_dim * self.hp.ssm_head_dim,
            );
        }
    }

    /// Runs one token.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a device fault.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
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
        for &t in tokens {
            self.step(t, false)?;
        }
        Ok(())
    }

    fn shape_vocab(&self) -> usize {
        self.shape.vocab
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
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            match &layer.mixer {
                Mixer35::Attn(a) => {
                    a.q.matvec(hip, None, &w.cur, q8, &w.qfull)?;
                    a.k.matvec(hip, None, &w.cur, q8, &w.kraw)?;
                    a.v.matvec(hip, None, &w.cur, q8, &w.vraw)?;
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
                    hip.quantize_q8_0(&w.att, &w.q8d, &w.q8s, self.hp.head_dim * self.hp.n_head)?;
                    a.o.matvec(hip, None, &w.att, q8, &w.mixed)?;
                }
                Mixer35::Linear(l) => {
                    l.qkv.matvec(hip, None, &w.cur, q8, &w.qkv)?;
                    l.gate.matvec(hip, None, &w.cur, q8, &w.z)?;
                    l.beta.matvec(hip, None, &w.cur, q8, &w.beta_raw)?;
                    l.alpha.matvec(hip, None, &w.cur, q8, &w.alpha_raw)?;
                    let braw = hip.download_f32(&w.beta_raw, self.hp.n_v_heads)?;
                    let araw = hip.download_f32(&w.alpha_raw, self.hp.n_v_heads)?;
                    let dt = hip.download_f32(&l.dt_bias, self.hp.n_v_heads)?;
                    let aa = hip.download_f32(&l.a, self.hp.n_v_heads)?;
                    let mut beta = vec![0f32; self.hp.n_v_heads];
                    let mut g = vec![0f32; self.hp.n_v_heads];
                    for h in 0..self.hp.n_v_heads {
                        beta[h] = 1.0 / (1.0 + (-braw[h]).exp());
                        let x = araw[h] + dt[h];
                        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                        g[h] = sp * aa[h];
                    }
                    hip.upload_f32(&w.beta, &beta)?;
                    hip.upload_f32(&w.g, &g)?;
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
                    hip.quantize_q8_0(&w.normed, &w.q8d, &w.q8s, self.hp.value_dim())?;
                    l.out.matvec(hip, None, &w.normed, q8, &w.mixed)?;
                }
            }
            hip.add_inplace(&w.mixed, &w.x, s.e)?;
            hip.rms_norm(&w.mixed, &layer.post_norm, s.e, self.hp.eps, &w.cur)?;
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            moe_forward(
                hip,
                &layer.moe,
                w,
                s,
                self.hp.n_ff_exp,
                self.hp.n_ff_shexp,
                self.hp.n_expert_used,
            )?;
            hip.add_inplace(&w.mixed, &w.ffn, s.e)?;
            std::mem::swap(&mut w.x, &mut w.mixed);
        }
        if self.split < self.hp.n_layer {
            let mut hidden = hip.download_f32(&w.x, s.e)?;
            self.cpu
                .forward_layers(
                    &mut self.cpu_state,
                    &mut hidden,
                    self.split..self.hp.n_layer,
                    None,
                )
                .map_err(model_error)?;
            let logits = if want_logits {
                self.cpu.head(&hidden, None).map_err(model_error)?
            } else {
                Vec::new()
            };
            // the tail's layers read the token's position from the CPU state: advance it once per token
            self.cpu.advance(&mut self.cpu_state);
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
        self.pos += 1;
        Ok(logits)
    }
}

/// The MoE half of one layer (renormalised top-k + shared expert with `silu(z)/z`).
fn moe_forward(
    hip: &Hip,
    moe: &Moe35,
    w: &mut Work35,
    s: &Shape35,
    n_ff: usize,
    n_sh: usize,
    used: usize,
) -> Result<(), HipError> {
    let q8 = Some((&w.q8d, &w.q8s));
    moe.router.matvec(hip, None, &w.cur, q8, &w.logits)?;
    hip.router(&w.logits, s.experts, used, true, &w.probs, &w.ids, &w.wts)?;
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
        hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
        moe.gate.matvec(hip, Some(expert), &w.cur, q8, &w.gate)?;
        moe.up.matvec(hip, Some(expert), &w.cur, q8, &w.up)?;
        hip.silu_mul(&w.gate, &w.up, n_ff)?;
        hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_ff)?;
        moe.down.matvec(hip, Some(expert), &w.gate, q8, &w.tmp)?;
        hip.axpy_weight(&w.ffn, &w.tmp, weight, s.e)?;
    }
    hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
    moe.sh_gate.matvec(hip, None, &w.cur, q8, &w.gate)?;
    moe.sh_up.matvec(hip, None, &w.cur, q8, &w.up)?;
    hip.silu_mul(&w.gate, &w.up, n_sh)?;
    hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_sh)?;
    moe.sh_down.matvec(hip, None, &w.gate, q8, &w.tmp)?;
    moe.sh_gate_inp.matvec(hip, None, &w.cur, q8, &w.scalar)?;
    let z = hip.download_f32(&w.scalar, 1)?[0];
    let gate = strata_engine::ops::silu(z) / z;
    hip.axpy_weight(&w.ffn, &w.tmp, gate, s.e)?;
    Ok(())
}

/// A `qwen35moe` model on the HIP device.
pub struct HipQwen35<'a> {
    cpu: Qwen35Moe<'a>,
    cpu_state: SeqState,
    hip: Hip,
    context: usize,
    split: usize,
    theta_scale: f32,
    sections: Option<Buffer>,
    tok_embd: Mat,
    embed_host: Option<&'a [u8]>,
    output_norm: Option<Buffer>,
    output: Option<Mat>,
    layers: Vec<Layer35>,
    kv: Vec<Option<Kv35>>,
    gdn: Vec<Option<Gdn35>>,
    work: Work35,
    shape: Shape35,
    hp: Hp35,
    pos: usize,
}

impl HipQwen35<'_> {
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
                let k = self.hip.download_f32(&kv.k, self.pos * width)?;
                let v = self.hip.download_f32(&kv.v, self.pos * width)?;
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
        let mut tail = self.cpu.new_state();
        for (l, layer) in state.layers.into_iter().enumerate() {
            if l >= self.split {
                tail.layers[l] = layer;
                continue;
            }
            match (layer, &self.kv[l], &self.gdn[l]) {
                (LayerState::Attn(c), Some(kv), _) => {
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
                            let bytes: Vec<u8> =
                                data.iter().flat_map(|x| x.to_le_bytes()).collect();
                            self.hip.upload_at(buf, 0, &bytes)?;
                        }
                    }
                }
                (LayerState::Linear(ls), _, Some(g)) => {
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
