//! `lfm2moe` (Liquid LFM2 MoE) on the HIP device (spec S24-R017, ADR 0035), fast mode only.
//!
//! The whole model lives on the device: short-convolution layers (an in-projection, a causal depthwise convolution over a per-sequence
//! window of `l_cache - 1` positions, an out-projection), attention layers (QK-normed NEOX rope, a device KV cache, the usual softmax
//! attention) and FFNs that are dense (the leading layers) or routed (sigmoid or softmax gating with a selection bias, the selected weights
//! renormalised, native expert-indexed launches). The path is not bit-identical to the CPU engine (fast-mode kernels, Q8_1 activations,
//! parallel float order). A model that does not fit, a KV format other than f32 and exact mode are refused with
//! [`HipError::Unsupported`], so the server falls back to the CPU engine.
#![allow(
    clippy::expect_used,
    clippy::unreachable,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::model::{LayerState, SeqState};
use strata_gguf::GgufSet;

use crate::chunk::{GroupBufs, mm_rows, view as cview};
use crate::dense_seq::Kv;
use crate::mat::{Mat, f32_vec, model_error, silu_mul_rows};
use crate::{Buffer, Hip, HipError, KvSide, f32_buffer, f32_buffer_of};

/// One layer's mixer.
#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum DMixer {
    Conv {
        in_proj: Mat,
        conv_w: Buffer,
        out_proj: Mat,
        /// The window of the last `l_cache - 1` values of `b * x` per channel, `[k][e]`, oldest first.
        state: Buffer,
    },
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
        q_norm: Buffer,
        k_norm: Buffer,
        kv: Kv,
    },
}

/// One layer's feed-forward network.
#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum DFfn {
    Dense {
        gate: Mat,
        up: Mat,
        down: Mat,
    },
    Moe {
        router: Mat,
        bias: Buffer,
        gate: Mat,
        up: Mat,
        down: Mat,
    },
}

struct DLayer {
    attn_norm: Buffer,
    mixer: DMixer,
    ffn_norm: Buffer,
    ffn: DFfn,
}

/// Reusable activation buffers of the one-token step.
struct Work {
    x: Buffer,
    cur: Buffer,
    bcx: Buffer,
    y: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    att: Buffer,
    scores: Buffer,
    gate: Buffer,
    up: Buffer,
    logits_r: Buffer,
    ids: Buffer,
    wts: Buffer,
    pg: Buffer,
    pu: Buffer,
    pd: Buffer,
    out: Buffer,
    q8d: Buffer,
    q8s: Buffer,
    q8ad: Buffer,
    q8as: Buffer,
}

/// An `lfm2moe` model on the HIP device.
pub struct HipLfm2<'a> {
    hip: Hip,
    cpu: Lfm2Moe<'a>,
    layers: Vec<DLayer>,
    out_norm: Buffer,
    output: Mat,
    work: Work,
    /// `-inf` sink logits: the sink-softmax attention kernel with them is the plain causal softmax.
    neg_sinks: Buffer,
    theta_scale: f32,
    pos: usize,
    context: usize,
    /// The convolution windows must be zeroed before the next token (set by [`HipLfm2::reset`]).
    dirty: bool,
    /// The batched prompt path (ADR 0035): chunks of up to 256 rows; `None` when a matrix has no row-batched fast kernel.
    chunk: Option<Chunk>,
}

/// Buffers of the batched prompt path.
struct Chunk {
    rows: usize,
    x: Buffer,
    cur: Buffer,
    bcx: Buffer,
    y: Buffer,
    mixed: Buffer,
    inp: Buffer,
    ffn: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    att: Buffer,
    scores: Buffer,
    gate: Buffer,
    up: Buffer,
    group: GroupBufs,
    q8d: Buffer,
    q8s: Buffer,
}

/// Whether the whole model (weights, caches and scratch) fits `budget` bytes.
///
/// # Errors
/// [`HipError::Unsupported`] when it does not; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_fit(set: &GgufSet, context: usize, budget: u64) -> Result<(), HipError> {
    let cpu = Lfm2Moe::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    let mut total = 128u64 << 20;
    for t in set.tensor_names() {
        if let Some(i) = set.tensor_info(t) {
            total += (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64;
        }
    }
    let attn_layers = (0..hp.n_layer).filter(|&il| !cpu.is_conv(il)).count() as u64;
    total += attn_layers * context as u64 * 2 * (hp.n_head_kv * hp.head_dim) as u64 * 4;
    total += (hp.n_head * context) as u64 * 4;
    if total > budget {
        return Err(HipError::Unsupported(format!(
            "the whole lfm2moe model needs about {} MiB of video memory, {} MiB are available (no layer split on this engine)",
            total >> 20,
            budget >> 20
        )));
    }
    Ok(())
}

impl<'a> HipLfm2<'a> {
    /// Loads the whole model onto the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses or a zero context; [`HipError::Unsupported`] outside fast mode, for a KV window
    /// or a KV format other than f32, a head size over 256, or a routed expert kind without a native expert-indexed kernel.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let mut cpu = Lfm2Moe::load(set).map_err(model_error)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = cpu.hp.clone();
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if !hip.fast_matvec() {
            return Err(HipError::Unsupported(
                "the lfm2moe HIP engine needs the fast kernels (STRATA_HIP_EXACT is set)".into(),
            ));
        }
        if hip.kv_window().is_some() || hip.kv_format_codes() != (0, 0) {
            return Err(HipError::Unsupported(
                "the lfm2moe HIP engine keeps an f32 KV cache without a window".into(),
            ));
        }
        if hp.head_dim > 256 || !hp.head_dim.is_multiple_of(4) {
            return Err(HipError::Unsupported(format!(
                "head size {} is outside the attention kernel's range",
                hp.head_dim
            )));
        }
        let (e, nh, nkv, hd, l) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim, hp.l_cache);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if cpu.is_conv(il) {
                DMixer::Conv {
                    in_proj: Mat::load(&hip, set, &t("shortconv.in_proj.weight"), e, 3 * e, 1)?,
                    conv_w: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("shortconv.conv.weight"), e * l)?,
                    )?,
                    out_proj: Mat::load(&hip, set, &t("shortconv.out_proj.weight"), e, e, 1)?,
                    state: f32_buffer(&hip, (l - 1) * e)?,
                }
            } else {
                DMixer::Attn {
                    q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                    k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                    v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                    o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                    q_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_q_norm.weight"), hd)?)?,
                    k_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_k_norm.weight"), hd)?)?,
                    kv: Kv::new(&hip, context, nkv, hd)?,
                }
            };
            let ffn = if il >= hp.n_dense_lead {
                let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
                let m = DFfn::Moe {
                    router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                    bias: f32_buffer_of(&hip, &f32_vec(set, &t("exp_probs_b.bias"), ne)?)?,
                    gate: Mat::load_expert(&hip, set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                    up: Mat::load_expert(&hip, set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                    down: Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                };
                if let DFfn::Moe { gate, up, down, .. } = &m
                    && !(gate.fast_ids_ok() && up.fast_ids_ok() && down.fast_ids_ok())
                {
                    return Err(HipError::Unsupported(format!(
                        "layer {il}: the routed expert kinds have no native expert-indexed kernel"
                    )));
                }
                m
            } else {
                DFfn::Dense {
                    gate: Mat::load(&hip, set, &t("ffn_gate.weight"), e, hp.n_ff, 1)?,
                    up: Mat::load(&hip, set, &t("ffn_up.weight"), e, hp.n_ff, 1)?,
                    down: Mat::load(&hip, set, &t("ffn_down.weight"), hp.n_ff, e, 1)?,
                }
            };
            layers.push(DLayer {
                attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                mixer,
                ffn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("ffn_norm.weight"), e)?)?,
                ffn,
            });
        }
        let output_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = Mat::load(&hip, set, output_name, e, hp.n_vocab, 1)?;
        let out_norm = f32_buffer_of(&hip, &f32_vec(set, "token_embd_norm.weight", e)?)?;
        let used = hp.n_expert_used;
        let wide = e.max(nh * hd).max(hp.n_ff).max(hp.n_ff_exp);
        let f = |n: usize| f32_buffer(&hip, n.max(1));
        let work = Work {
            x: f(e)?,
            cur: f(e)?,
            bcx: f(3 * e)?,
            y: f(e)?,
            mixed: f(e)?,
            ffn: f(e)?,
            qraw: f(nh * hd)?,
            kraw: f(nkv * hd)?,
            vraw: f(nkv * hd)?,
            q: f(nh * hd)?,
            k: f(nkv * hd)?,
            att: f(nh * hd)?,
            scores: f(nh * context)?,
            gate: f(hp.n_ff)?,
            up: f(hp.n_ff)?,
            logits_r: f(hp.n_expert)?,
            ids: hip.alloc(used.max(1) * 4)?,
            wts: hip.alloc(used.max(1) * 4)?,
            pg: f(used * hp.n_ff_exp)?,
            pu: f(used * hp.n_ff_exp)?,
            pd: f(used * e)?,
            out: f(hp.n_vocab)?,
            q8d: hip.alloc(wide.div_ceil(32) * 2)?,
            q8s: hip.alloc(wide.div_ceil(32) * 32)?,
            q8ad: hip.alloc((used * hp.n_ff_exp).div_ceil(32).max(1) * 2)?,
            q8as: hip.alloc((used * hp.n_ff_exp).div_ceil(32).max(1) * 32)?,
        };
        let neg_sinks = f32_buffer_of(&hip, &vec![f32::NEG_INFINITY; nh])?;
        let theta_scale = (cpu.rope_scaling().freq_base as f32).powf(-2.0 / hd as f32);
        // the batched prompt path: every matrix with a row-batched fast kernel, the routed experts grouped
        let rows = hip.chunk_rows();
        let chunk_ok = rows > 16
            && layers.iter().all(|l| {
                (match &l.mixer {
                    DMixer::Conv {
                        in_proj, out_proj, ..
                    } => in_proj.fast_rows_ok() && out_proj.fast_rows_ok(),
                    DMixer::Attn { q, k, v, o, .. } => {
                        [q, k, v, o].iter().all(|m| m.fast_rows_ok())
                    }
                }) && match &l.ffn {
                    DFfn::Dense { gate, up, down } => {
                        [gate, up, down].iter().all(|m| m.fast_rows_ok())
                    }
                    DFfn::Moe {
                        router,
                        gate,
                        up,
                        down,
                        ..
                    } => router.fast_rows_ok() && [gate, up, down].iter().all(|m| m.grouped_ok()),
                }
            })
            && output.fast_rows_ok();
        let chunk = if chunk_ok {
            let g = |n: usize| f32_buffer(&hip, (n * rows).max(1));
            Some(Chunk {
                rows,
                x: g(e)?,
                cur: g(e)?,
                bcx: g(3 * e)?,
                y: g(e)?,
                mixed: g(e)?,
                inp: g(e)?,
                ffn: g(e)?,
                qraw: g(nh * hd)?,
                kraw: g(nkv * hd)?,
                vraw: g(nkv * hd)?,
                q: g(nh * hd)?,
                k: g(nkv * hd)?,
                att: g(nh * hd)?,
                scores: f32_buffer(&hip, 16 * nh * context)?,
                gate: g(hp.n_ff)?,
                up: g(hp.n_ff)?,
                group: GroupBufs::new(&hip, rows, (e, used, hp.n_ff_exp, hp.n_expert))?,
                q8d: hip.alloc((rows * wide).div_ceil(32) * 2)?,
                q8s: hip.alloc((rows * wide).div_ceil(32) * 32)?,
            })
        } else {
            None
        };
        Ok(Self {
            hip,
            cpu,
            layers,
            out_norm,
            output,
            work,
            neg_sinks,
            theta_scale,
            pos: 0,
            context,
            dirty: true,
            chunk,
        })
    }

    /// The token rows of one batched prompt chunk (1 when the batched path is off).
    #[must_use]
    pub fn chunk_capacity(&self) -> usize {
        self.chunk.as_ref().map_or(1, |c| c.rows)
    }

    /// The CPU engine (the hyperparameters, the embedding).
    #[must_use]
    pub fn cpu(&self) -> &Lfm2Moe<'a> {
        &self.cpu
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }

    /// Tokens consumed so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Forgets the sequence (the convolution windows are zeroed before the next token; the KV cells past the position are dead).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.dirty = true;
    }

    /// The layers on the device (all of them).
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.layers.len()
    }

    /// The layers of the model.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        self.cpu.hp.n_layer
    }

    fn zero_conv_state(&self) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        for layer in &self.layers {
            if let DMixer::Conv { state, .. } = &layer.mixer {
                self.hip
                    .upload_f32(state, &vec![0f32; (hp.l_cache - 1) * hp.n_embd])?;
            }
        }
        Ok(())
    }

    /// `y = m * x` for one token; the Q8_0 activation is made when the kind wants one and the fast kernel does not take the call.
    fn mv(hip: &Hip, w: &Work, m: &Mat, x: &Buffer, y: &Buffer) -> Result<(), HipError> {
        if m.wants_q8_0_matvec() {
            hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
        }
        m.matvec(hip, None, x, Some((&w.q8d, &w.q8s)), y)
    }

    /// One token through every layer; the residual stream is left in `work.x`.
    fn layers_step(&mut self, pos: usize) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (e, nh, nkv, hd, l, eps) = (
            hp.n_embd,
            hp.n_head,
            hp.n_head_kv,
            hp.head_dim,
            hp.l_cache,
            hp.eps,
        );
        let hip = &self.hip;
        let w = &mut self.work;
        for layer in &self.layers {
            hip.rms_norm(&w.x, &layer.attn_norm, e, eps, &w.cur)?;
            match &layer.mixer {
                DMixer::Conv {
                    in_proj,
                    conv_w,
                    out_proj,
                    state,
                } => {
                    Self::mv(hip, w, in_proj, &w.cur, &w.bcx)?;
                    hip.lfm2_conv(&w.bcx, conv_w, state, &w.y, e, l)?;
                    Self::mv(hip, w, out_proj, &w.y, &w.mixed)?;
                }
                DMixer::Attn {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    kv,
                } => {
                    Self::mv(hip, w, q, &w.cur, &w.qraw)?;
                    Self::mv(hip, w, k, &w.cur, &w.kraw)?;
                    Self::mv(hip, w, v, &w.cur, &w.vraw)?;
                    hip.qk_norm_rope_rows(
                        &w.qraw,
                        q_norm,
                        nh,
                        hd,
                        hd,
                        eps,
                        pos,
                        self.theta_scale,
                        None,
                        &w.q,
                        1,
                    )?;
                    hip.qk_norm_rope_rows(
                        &w.kraw,
                        k_norm,
                        nkv,
                        hd,
                        hd,
                        eps,
                        pos,
                        self.theta_scale,
                        None,
                        &w.k,
                        1,
                    )?;
                    hip.kv_append_rows(&w.k, &w.vraw, &kv.k, &kv.v, nkv, hd, pos, 1)?;
                    hip.attention_sink(
                        &w.q,
                        &kv.k,
                        &kv.v,
                        &self.neg_sinks,
                        pos + 1,
                        nh,
                        nkv,
                        hd,
                        &w.scores,
                        self.context,
                        &w.att,
                        1,
                        0,
                        0.0,
                    )?;
                    Self::mv(hip, w, o, &w.att, &w.mixed)?;
                }
            }
            // the FFN input is the mixer output plus the residual
            hip.add_inplace(&w.mixed, &w.x, e)?;
            hip.rms_norm(&w.mixed, &layer.ffn_norm, e, eps, &w.cur)?;
            match &layer.ffn {
                DFfn::Dense { gate, up, down } => {
                    Self::mv(hip, w, gate, &w.cur, &w.gate)?;
                    Self::mv(hip, w, up, &w.cur, &w.up)?;
                    silu_mul_rows(hip, &w.gate, &w.up, hp.n_ff, 1)?;
                    Self::mv(hip, w, down, &w.gate, &w.ffn)?;
                }
                DFfn::Moe {
                    router,
                    bias,
                    gate,
                    up,
                    down,
                } => {
                    let (used, nff) = (hp.n_expert_used, hp.n_ff_exp);
                    Self::mv(hip, w, router, &w.cur, &w.logits_r)?;
                    hip.route_ds2(
                        &w.logits_r,
                        Some(bias),
                        hp.n_expert,
                        used,
                        hp.sigmoid_gating,
                        (1, 0),
                        true,
                        hp.weights_scale,
                        &w.ids,
                        &w.wts,
                        1,
                    )?;
                    if gate.wants_q8_0_ids() || up.wants_q8_0_ids() {
                        hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, e)?;
                    }
                    let q8 = Some((&w.q8d, &w.q8s));
                    gate.matvec_slots(hip, &w.ids, &w.cur, q8, None, &w.pg, used)?;
                    up.matvec_slots(hip, &w.ids, &w.cur, q8, None, &w.pu, used)?;
                    silu_mul_rows(hip, &w.pg, &w.pu, nff, used)?;
                    if down.wants_q8_0_ids() {
                        hip.quantize_q8_0(&w.pg, &w.q8ad, &w.q8as, used * nff)?;
                    }
                    down.matvec_rows(
                        hip,
                        Some((&w.ids, 0, 1)),
                        &w.pg,
                        Some((&w.q8ad, &w.q8as)),
                        &w.pd,
                        used,
                    )?;
                    hip.combine_pairs(&w.ffn, &w.pd, &w.wts, used, e, 1)?;
                }
            }
            hip.add_inplace(&w.ffn, &w.mixed, e)?;
            std::mem::swap(&mut w.x, &mut w.ffn);
        }
        Ok(())
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
        if self.pos >= self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        if self.dirty {
            self.zero_conv_state()?;
            self.dirty = false;
        }
        let row = self.cpu.embed(token).map_err(model_error)?;
        self.hip.upload_f32(&self.work.x, &row)?;
        self.layers_step(self.pos)?;
        self.pos += 1;
        if !want_logits {
            return Ok(Vec::new());
        }
        let hp = &self.cpu.hp;
        let w = &self.work;
        self.hip
            .rms_norm(&w.x, &self.out_norm, hp.n_embd, hp.eps, &w.cur)?;
        Self::mv(&self.hip, w, &self.output, &w.cur, &w.out)?;
        self.hip.download_f32(&w.out, hp.n_vocab)
    }

    /// One token: the logits for the next.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; any device error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        self.step(token, true)
    }

    /// Consumes `tokens` without computing logits (one token at a time: the recurrence and the small model leave little to batch).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if self.pos + tokens.len() > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        let rows = self.chunk.as_ref().map_or(1, |c| c.rows);
        for piece in tokens.chunks(rows) {
            if piece.len() == 1 || self.chunk.is_none() {
                for &t in piece {
                    self.step(t, false)?;
                }
            } else {
                self.prefill_chunk(piece)?;
            }
        }
        Ok(())
    }

    /// A prompt chunk of `tokens.len()` rows (ADR 0035): the projections are row-batched launches, the short convolutions run token by
    /// token on the device, the attention in pieces of 16 rows, the routed experts as grouped tiles.
    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if self.dirty {
            self.zero_conv_state()?;
            self.dirty = false;
        }
        let hp = &self.cpu.hp;
        let (e, nh, nkv, hd, l, eps) = (
            hp.n_embd,
            hp.n_head,
            hp.n_head_kv,
            hp.head_dim,
            hp.l_cache,
            hp.eps,
        );
        let (t, base) = (tokens.len(), self.pos);
        let hip = &self.hip;
        let c = self.chunk.as_mut().expect("checked by the caller");
        let mut rows = Vec::with_capacity(t * e);
        for &tok in tokens {
            rows.extend(self.cpu.embed(tok).map_err(model_error)?);
        }
        hip.upload_f32(&c.x, &rows)?;
        for layer in &self.layers {
            hip.rms_norm_rows(&c.x, &layer.attn_norm, e, eps, &c.cur, t)?;
            let q8 = (&c.q8d, &c.q8s);
            match &layer.mixer {
                DMixer::Conv {
                    in_proj,
                    conv_w,
                    out_proj,
                    state,
                } => {
                    mm_rows(hip, q8, in_proj, &c.cur, &c.bcx, t)?;
                    for r in 0..t {
                        hip.lfm2_conv(
                            &cview(&c.bcx, r * 3 * e, 3 * e),
                            conv_w,
                            state,
                            &cview(&c.y, r * e, e),
                            e,
                            l,
                        )?;
                    }
                    mm_rows(hip, q8, out_proj, &c.y, &c.mixed, t)?;
                }
                DMixer::Attn {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    kv,
                } => {
                    mm_rows(hip, q8, q, &c.cur, &c.qraw, t)?;
                    mm_rows(hip, q8, k, &c.cur, &c.kraw, t)?;
                    mm_rows(hip, q8, v, &c.cur, &c.vraw, t)?;
                    hip.qk_norm_rope_rows(
                        &c.qraw,
                        q_norm,
                        nh,
                        hd,
                        hd,
                        eps,
                        base,
                        self.theta_scale,
                        None,
                        &c.q,
                        t,
                    )?;
                    hip.qk_norm_rope_rows(
                        &c.kraw,
                        k_norm,
                        nkv,
                        hd,
                        hd,
                        eps,
                        base,
                        self.theta_scale,
                        None,
                        &c.k,
                        t,
                    )?;
                    hip.kv_append_rows(&c.k, &c.vraw, &kv.k, &kv.v, nkv, hd, base, t)?;
                    let mut r0 = 0;
                    while r0 < t {
                        let n = (t - r0).min(16);
                        hip.attention_sink(
                            &cview(&c.q, r0 * nh * hd, n * nh * hd),
                            &kv.k,
                            &kv.v,
                            &self.neg_sinks,
                            base + r0 + 1,
                            nh,
                            nkv,
                            hd,
                            &c.scores,
                            self.context,
                            &cview(&c.att, r0 * nh * hd, n * nh * hd),
                            n,
                            0,
                            0.0,
                        )?;
                        r0 += n;
                    }
                    mm_rows(hip, q8, o, &c.att, &c.mixed, t)?;
                }
            }
            hip.copy_range(&c.x, 0, &c.inp, t * e)?;
            hip.add_inplace(&c.inp, &c.mixed, t * e)?;
            hip.rms_norm_rows(&c.inp, &layer.ffn_norm, e, eps, &c.cur, t)?;
            match &layer.ffn {
                DFfn::Dense { gate, up, down } => {
                    mm_rows(hip, q8, gate, &c.cur, &c.gate, t)?;
                    mm_rows(hip, q8, up, &c.cur, &c.up, t)?;
                    silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff, t)?;
                    mm_rows(hip, q8, down, &c.gate, &c.ffn, t)?;
                }
                DFfn::Moe {
                    router,
                    bias,
                    gate,
                    up,
                    down,
                } => {
                    let g = &c.group;
                    mm_rows(hip, q8, router, &c.cur, &g.logits, t)?;
                    hip.route_ds2(
                        &g.logits,
                        Some(bias),
                        hp.n_expert,
                        hp.n_expert_used,
                        hp.sigmoid_gating,
                        (1, 0),
                        true,
                        hp.weights_scale,
                        &g.ids,
                        &g.wts,
                        t,
                    )?;
                    g.experts(
                        hip,
                        (gate, up, down),
                        &c.cur,
                        &c.ffn,
                        t,
                        (e, hp.n_expert_used, hp.n_ff_exp, hp.n_expert),
                    )?;
                }
            }
            hip.add_inplace(&c.ffn, &c.inp, t * e)?;
            std::mem::swap(&mut c.x, &mut c.ffn);
        }
        self.pos += t;
        Ok(())
    }

    /// The whole sequence as one host state (convolution windows and KV caches read back), for a slot file or a saved session.
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        let hp = &self.cpu.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let mut state = self.cpu.new_state_with(KvFormat::F32);
        for (il, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &mut state.layers[il]) {
                (DMixer::Conv { state: s, .. }, LayerState::Linear(ls)) => {
                    *ls = LinearState {
                        conv: self.hip.download_f32(s, (hp.l_cache - 1) * hp.n_embd)?,
                        s: Vec::new(),
                    };
                }
                (DMixer::Attn { kv, .. }, LayerState::Attn(c)) => {
                    let k = self
                        .hip
                        .kv_read(&kv.k, self.pos, hp.n_head_kv, hp.head_dim)?;
                    let v = self
                        .hip
                        .kv_read(&kv.v, self.pos, hp.n_head_kv, hp.head_dim)?;
                    *c = KvCache {
                        format: KvFormat::F32,
                        k: KvStore::from_f32(KvFormat::F32, &k, width),
                        v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                        index: strata_engine::qsa::IndexCache::default(),
                    };
                }
                _ => unreachable!("the state kind always matches the layer kind"),
            }
        }
        state.pos = self.pos as u32;
        Ok(state)
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (pos, width) = (state.pos as usize, hp.n_head_kv * hp.head_dim);
        if pos > self.context || state.layers.len() != self.layers.len() {
            return Err(HipError::Invalid(format!(
                "a state of {pos} positions and {} layers does not fit the context {} and {} layers",
                state.layers.len(),
                self.context,
                self.layers.len()
            )));
        }
        // validate every layer before writing any: a refusal on layer N must not leave layers 0..N with the new
        // sequence and N.. with the old one (the position is not advanced either)
        for (il, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &state.layers[il]) {
                (DMixer::Conv { .. }, LayerState::Linear(ls)) => {
                    if ls.conv.len() != (hp.l_cache - 1) * hp.n_embd {
                        return Err(HipError::Invalid(format!(
                            "layer {il}: a convolution window of {} values",
                            ls.conv.len()
                        )));
                    }
                }
                (DMixer::Attn { .. }, LayerState::Attn(c)) => {
                    if c.k.len() != pos * width || c.v.len() != pos * width {
                        return Err(HipError::Invalid(format!(
                            "layer {il}: {} cache values, expected {}",
                            c.k.len(),
                            pos * width
                        )));
                    }
                }
                (DMixer::Conv { .. }, _) | (DMixer::Attn { .. }, _) => {
                    return Err(HipError::Invalid(format!(
                        "layer {il} of the slot is of another kind"
                    )));
                }
            }
        }
        for (il, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &state.layers[il]) {
                (DMixer::Conv { state: s, .. }, LayerState::Linear(ls)) => {
                    self.hip.upload_f32(s, &ls.conv)?;
                }
                (DMixer::Attn { kv, .. }, LayerState::Attn(c)) => {
                    let (k, v) = (c.k.to_f32(), c.v.to_f32());
                    self.hip.kv_write(&kv.k, KvSide::Keys, &k, hp.head_dim)?;
                    self.hip.kv_write(&kv.v, KvSide::Values, &v, hp.head_dim)?;
                }
                _ => {
                    return Err(HipError::Invalid(format!(
                        "layer {il} of the slot is of another kind"
                    )));
                }
            }
        }
        self.pos = pos;
        self.dirty = false;
        Ok(())
    }

    /// The KV bytes the sequence holds now, all on the device (the convolution windows are not KV).
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        let hp = &self.cpu.hp;
        let attn = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, DMixer::Attn { .. }))
            .count();
        strata_engine::attention::KvUsage {
            device: Some((attn * self.pos * 2 * hp.n_head_kv * hp.head_dim * 4) as u64),
            host: None,
        }
    }

    /// The KV heads and head dimension, for binding a decoded slot to this model.
    #[must_use]
    pub fn kv_shape(&self) -> (usize, usize) {
        (self.cpu.hp.n_head_kv, self.cpu.hp.head_dim)
    }
}
