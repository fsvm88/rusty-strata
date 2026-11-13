//! `granitehybrid` (IBM Granite 4.0 hybrid) on the HIP device (spec S24-R018, ADR 0035), fast mode only.
//!
//! The whole model lives on the device: Mamba2 layers ([`crate::mamba2`]) and attention layers (interleaved rope over the first `n_rot`
//! values when the model rotates, a device KV cache, the softmax attention with the model's own score scale), each followed by a dense or
//! routed FFN (softmax gating, normalised weights, an optional shared expert), with the model's residual, embedding and logit scales. Not
//! bit-identical to the CPU engine (fast kernels, Q8_1 activations, parallel float order). A model that does not fit, a KV format other
//! than f32 and exact mode are refused with [`HipError::Unsupported`], so the server falls back to the CPU engine.
#![allow(
    clippy::expect_used,
    clippy::unreachable,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::mamba2::Mamba2Shape;
use strata_engine::model::{LayerState, SeqState};
use strata_gguf::GgufSet;

use crate::chunk::{GroupBufs, mm_rows, view as cview};
use crate::dense_seq::Kv;
use crate::mamba2::{DMamba2, MambaChunk, MambaWork};
use crate::mat::{Mat, model_error, silu_mul_rows};
use crate::{Buffer, Hip, HipError, KvSide, f32_buffer, f32_buffer_of};

/// One layer's mixer.
#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum DMixer {
    Mamba(DMamba2),
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
        kv: Kv,
    },
}

/// A dense SwiGLU FFN.
struct DDense {
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// One layer's feed-forward network.
#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum DFfn {
    Dense(DDense),
    Moe {
        router: Mat,
        gate: Mat,
        up: Mat,
        down: Mat,
        shared: Option<DDense>,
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
    mixed: Buffer,
    inp: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    mamba: MambaWork,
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

/// A `granitehybrid` model on the HIP device.
pub struct HipGranite<'a> {
    hip: Hip,
    cpu: GraniteHybrid<'a>,
    shape: Mamba2Shape,
    layers: Vec<DLayer>,
    out_norm: Buffer,
    output: Mat,
    work: Work,
    /// `-inf` sink logits: the sink-softmax attention kernel with them is the plain causal softmax.
    neg_sinks: Buffer,
    theta_scale: f32,
    pos: usize,
    context: usize,
    /// The recurrent state must be zeroed before the next token (set by [`HipGranite::reset`]).
    dirty: bool,
    /// The batched prompt path (ADR 0035); `None` when a matrix has no row-batched fast kernel.
    chunk: Option<Chunk>,
}

/// Buffers of the batched prompt path.
struct Chunk {
    rows: usize,
    x: Buffer,
    cur: Buffer,
    mixed: Buffer,
    inp: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    mamba: MambaChunk,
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
    let cpu = GraniteHybrid::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    let mut total = 128u64 << 20;
    for t in set.tensor_names() {
        if let Some(i) = set.tensor_info(t) {
            total += (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64;
        }
    }
    let attn_layers = (0..hp.n_layer).filter(|&il| !cpu.is_mamba(il)).count() as u64;
    total += attn_layers * context as u64 * 2 * (hp.n_head_kv * hp.head_dim) as u64 * 4;
    total += (hp.n_head * context) as u64 * 4;
    if total > budget {
        return Err(HipError::Unsupported(format!(
            "the whole granitehybrid model needs about {} MiB of video memory, {} MiB are available (no layer split on this engine)",
            total >> 20,
            budget >> 20
        )));
    }
    Ok(())
}

impl<'a> HipGranite<'a> {
    /// Loads the whole model onto the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses or a zero context; [`HipError::Unsupported`] outside fast mode, for a KV window
    /// or a KV format other than f32, a head size the attention kernel does not take, or a routed expert kind without a native
    /// expert-indexed kernel.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let mut cpu = GraniteHybrid::load(set).map_err(model_error)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = cpu.hp.clone();
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if !hip.fast_matvec() {
            return Err(HipError::Unsupported(
                "the granitehybrid HIP engine needs the fast kernels (STRATA_HIP_EXACT is set)"
                    .into(),
            ));
        }
        if hip.kv_window().is_some() || hip.kv_format_codes() != (0, 0) {
            return Err(HipError::Unsupported(
                "the granitehybrid HIP engine keeps an f32 KV cache without a window".into(),
            ));
        }
        if hp.head_dim > 256
            || !hp.head_dim.is_multiple_of(4)
            || hp.n_rot > hp.head_dim
            || !hp.n_rot.is_multiple_of(2)
        {
            return Err(HipError::Unsupported(format!(
                "head size {} / rotated width {} is outside the attention kernels' range",
                hp.head_dim, hp.n_rot
            )));
        }
        let shape = cpu.mamba_shape();
        let (e, nh, nkv, hd) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if cpu.is_mamba(il) {
                DMixer::Mamba(DMamba2::load(&hip, set, il, &shape, e)?)
            } else {
                DMixer::Attn {
                    q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                    k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                    v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                    o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                    kv: Kv::new(&hip, context, nkv, hd)?,
                }
            };
            let dense = |gate: &str, up: &str, down: &str, ff: usize| -> Result<DDense, HipError> {
                Ok(DDense {
                    gate: Mat::load(&hip, set, &t(gate), e, ff, 1)?,
                    up: Mat::load(&hip, set, &t(up), e, ff, 1)?,
                    down: Mat::load(&hip, set, &t(down), ff, e, 1)?,
                })
            };
            let ffn = if hp.n_expert > 0 {
                let (ne, nff) = (hp.n_expert, hp.n_ff);
                let gate = Mat::load_expert(&hip, set, &t("ffn_gate_exps.weight"), e, nff, ne)?;
                let up = Mat::load_expert(&hip, set, &t("ffn_up_exps.weight"), e, nff, ne)?;
                let down = Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?;
                if !(gate.fast_ids_ok() && up.fast_ids_ok() && down.fast_ids_ok()) {
                    return Err(HipError::Unsupported(format!(
                        "layer {il}: the routed expert kinds have no native expert-indexed kernel"
                    )));
                }
                DFfn::Moe {
                    router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                    gate,
                    up,
                    down,
                    shared: if hp.n_ff_shexp > 0 {
                        Some(dense(
                            "ffn_gate_shexp.weight",
                            "ffn_up_shexp.weight",
                            "ffn_down_shexp.weight",
                            hp.n_ff_shexp,
                        )?)
                    } else {
                        None
                    },
                }
            } else {
                DFfn::Dense(dense(
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                    hp.n_ff,
                )?)
            };
            layers.push(DLayer {
                attn_norm: f32_buffer_of(
                    &hip,
                    &crate::mat::f32_vec(set, &t("attn_norm.weight"), e)?,
                )?,
                mixer,
                ffn_norm: f32_buffer_of(
                    &hip,
                    &crate::mat::f32_vec(set, &t("ffn_norm.weight"), e)?,
                )?,
                ffn,
            });
        }
        let output_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = Mat::load(&hip, set, output_name, e, hp.n_vocab, 1)?;
        let out_norm = f32_buffer_of(&hip, &crate::mat::f32_vec(set, "output_norm.weight", e)?)?;
        let used = hp.n_expert_used;
        let wide = e
            .max(nh * hd)
            .max(hp.n_ff)
            .max(hp.n_ff_shexp)
            .max(shape.d_inner);
        let f = |n: usize| f32_buffer(&hip, n.max(1));
        let work = Work {
            x: f(e)?,
            cur: f(e)?,
            mixed: f(e)?,
            inp: f(e)?,
            ffn: f(e)?,
            tmp: f(e)?,
            mamba: MambaWork::new(&hip, &shape)?,
            qraw: f(nh * hd)?,
            kraw: f(nkv * hd)?,
            vraw: f(nkv * hd)?,
            q: f(nh * hd)?,
            k: f(nkv * hd)?,
            att: f(nh * hd)?,
            scores: f(nh * context)?,
            gate: f(hp.n_ff.max(hp.n_ff_shexp))?,
            up: f(hp.n_ff.max(hp.n_ff_shexp))?,
            logits_r: f(hp.n_expert)?,
            ids: hip.alloc(used.max(1) * 4)?,
            wts: hip.alloc(used.max(1) * 4)?,
            pg: f(used * hp.n_ff)?,
            pu: f(used * hp.n_ff)?,
            pd: f(used * e)?,
            out: f(hp.n_vocab)?,
            q8d: hip.alloc(wide.div_ceil(32) * 2)?,
            q8s: hip.alloc(wide.div_ceil(32) * 32)?,
            q8ad: hip.alloc((used * hp.n_ff).div_ceil(32).max(1) * 2)?,
            q8as: hip.alloc((used * hp.n_ff).div_ceil(32).max(1) * 32)?,
        };
        let neg_sinks = f32_buffer_of(&hip, &vec![f32::NEG_INFINITY; nh])?;
        let theta_scale = (cpu.rope_scaling().freq_base as f32).powf(-2.0 / hp.n_rot.max(2) as f32);
        // the batched prompt path: every matrix with a row-batched fast kernel, the routed experts grouped
        let rows = hip.chunk_rows();
        let rows_ok = |m: &Mat| m.fast_rows_ok();
        let chunk_ok = rows > 16
            && layers.iter().all(|l| {
                (match &l.mixer {
                    DMixer::Mamba(m) => m.rows_ok(),
                    DMixer::Attn { q, k, v, o, .. } => [q, k, v, o].into_iter().all(rows_ok),
                }) && match &l.ffn {
                    DFfn::Dense(d) => [&d.gate, &d.up, &d.down].into_iter().all(rows_ok),
                    DFfn::Moe {
                        router,
                        gate,
                        up,
                        down,
                        shared,
                    } => {
                        rows_ok(router)
                            && [gate, up, down].iter().all(|m| m.grouped_ok())
                            && shared
                                .as_ref()
                                .is_none_or(|d| [&d.gate, &d.up, &d.down].into_iter().all(rows_ok))
                    }
                }
            })
            && rows_ok(&output);
        let chunk = if chunk_ok {
            let g = |n: usize| f32_buffer(&hip, (n * rows).max(1));
            Some(Chunk {
                rows,
                x: g(e)?,
                cur: g(e)?,
                mixed: g(e)?,
                inp: g(e)?,
                ffn: g(e)?,
                tmp: g(e)?,
                mamba: MambaChunk::new(&hip, &shape, rows)?,
                qraw: g(nh * hd)?,
                kraw: g(nkv * hd)?,
                vraw: g(nkv * hd)?,
                q: g(nh * hd)?,
                k: g(nkv * hd)?,
                att: g(nh * hd)?,
                scores: f32_buffer(&hip, 16 * nh * context)?,
                gate: g(hp.n_ff.max(hp.n_ff_shexp))?,
                up: g(hp.n_ff.max(hp.n_ff_shexp))?,
                group: GroupBufs::new(&hip, rows, (e, used, hp.n_ff, hp.n_expert))?,
                q8d: hip.alloc((rows * wide).div_ceil(32) * 2)?,
                q8s: hip.alloc((rows * wide).div_ceil(32) * 32)?,
            })
        } else {
            None
        };
        Ok(Self {
            hip,
            cpu,
            shape,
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

    /// The CPU engine (the hyperparameters, the embedding).
    #[must_use]
    pub fn cpu(&self) -> &GraniteHybrid<'a> {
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

    /// Forgets the sequence (the recurrent state is zeroed before the next token; the KV cells past the position are dead).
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

    fn zero_state(&self) -> Result<(), HipError> {
        for layer in &self.layers {
            if let DMixer::Mamba(m) = &layer.mixer {
                m.zero_state(&self.hip, &self.shape)?;
            }
        }
        Ok(())
    }

    /// `y = m * x` for one token.
    fn mv(hip: &Hip, w: &Work, m: &Mat, x: &Buffer, y: &Buffer) -> Result<(), HipError> {
        if m.wants_q8_0_matvec() {
            hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
        }
        m.matvec(hip, None, x, Some((&w.q8d, &w.q8s)), y)
    }

    /// A dense SwiGLU FFN of width `ff` on `cur`, into `out`.
    fn swiglu(hip: &Hip, w: &Work, d: &DDense, ff: usize, out: &Buffer) -> Result<(), HipError> {
        Self::mv(hip, w, &d.gate, &w.cur, &w.gate)?;
        Self::mv(hip, w, &d.up, &w.cur, &w.up)?;
        silu_mul_rows(hip, &w.gate, &w.up, ff, 1)?;
        Self::mv(hip, w, &d.down, &w.gate, out)
    }

    /// One token through every layer; the residual stream is left in `work.x`.
    fn layers_step(&mut self, pos: usize) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (e, nh, nkv, hd, eps, rs) = (
            hp.n_embd,
            hp.n_head,
            hp.n_head_kv,
            hp.head_dim,
            hp.eps,
            hp.residual_scale,
        );
        let hip = &self.hip;
        let w = &mut self.work;
        for layer in &self.layers {
            hip.rms_norm(&w.x, &layer.attn_norm, e, eps, &w.cur)?;
            match &layer.mixer {
                DMixer::Mamba(m) => {
                    m.token(
                        hip,
                        &self.shape,
                        eps,
                        (&w.q8d, &w.q8s),
                        &w.mamba,
                        &w.cur,
                        &w.mixed,
                    )?;
                }
                DMixer::Attn { q, k, v, o, kv } => {
                    Self::mv(hip, w, q, &w.cur, &w.qraw)?;
                    Self::mv(hip, w, k, &w.cur, &w.kraw)?;
                    Self::mv(hip, w, v, &w.cur, &w.vraw)?;
                    let (qr, kr) = if hp.rope {
                        hip.rope(
                            &w.qraw,
                            nh,
                            hd,
                            hp.n_rot,
                            pos as u32,
                            self.theta_scale,
                            true,
                            &w.q,
                        )?;
                        hip.rope(
                            &w.kraw,
                            nkv,
                            hd,
                            hp.n_rot,
                            pos as u32,
                            self.theta_scale,
                            true,
                            &w.k,
                        )?;
                        (&w.q, &w.k)
                    } else {
                        (&w.qraw, &w.kraw)
                    };
                    hip.kv_append_rows(kr, &w.vraw, &kv.k, &kv.v, nkv, hd, pos, 1)?;
                    hip.attention_sink(
                        qr,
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
                        hp.attention_scale,
                    )?;
                    Self::mv(hip, w, o, &w.att, &w.mixed)?;
                }
            }
            // the FFN input is the (scaled) mixer output plus the residual
            hip.copy_range(&w.x, 0, &w.inp, e)?;
            if rs != 0.0 {
                hip.axpy_weight(&w.inp, &w.mixed, rs, e)?;
            } else {
                hip.add_inplace(&w.inp, &w.mixed, e)?;
            }
            hip.rms_norm(&w.inp, &layer.ffn_norm, e, eps, &w.cur)?;
            match &layer.ffn {
                DFfn::Dense(d) => Self::swiglu(hip, w, d, hp.n_ff, &w.ffn)?,
                DFfn::Moe {
                    router,
                    gate,
                    up,
                    down,
                    shared,
                } => {
                    let (used, nff) = (hp.n_expert_used, hp.n_ff);
                    Self::mv(hip, w, router, &w.cur, &w.logits_r)?;
                    hip.route_ds2(
                        &w.logits_r,
                        None,
                        hp.n_expert,
                        used,
                        false,
                        (1, 0),
                        true,
                        hp.expert_weights_scale,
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
                    if let Some(s) = shared {
                        Self::swiglu(hip, w, s, hp.n_ff_shexp, &w.tmp)?;
                        hip.add_inplace(&w.ffn, &w.tmp, e)?;
                    }
                }
            }
            if rs != 0.0 {
                hip.axpy_weight(&w.inp, &w.ffn, rs, e)?;
            } else {
                hip.add_inplace(&w.inp, &w.ffn, e)?;
            }
            std::mem::swap(&mut w.x, &mut w.inp);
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
            self.zero_state()?;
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
        let mut logits = self.hip.download_f32(&w.out, hp.n_vocab)?;
        if hp.logit_scale != 0.0 {
            let inv = 1.0 / hp.logit_scale;
            logits.iter_mut().for_each(|v| *v *= inv);
        }
        Ok(logits)
    }

    /// One token: the logits for the next.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; any device error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        self.step(token, true)
    }

    /// Consumes `tokens` without computing logits (one token at a time).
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

    /// The token rows of one batched prompt chunk (1 when the batched path is off).
    #[must_use]
    pub fn chunk_capacity(&self) -> usize {
        self.chunk.as_ref().map_or(1, |c| c.rows)
    }

    /// A prompt chunk of `tokens.len()` rows (ADR 0035): row-batched projections, the Mamba2 recurrence token by token on the device, the
    /// attention in pieces of 16 rows, the routed experts as grouped tiles.
    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if self.dirty {
            self.zero_state()?;
            self.dirty = false;
        }
        let hp = &self.cpu.hp;
        let (e, nh, nkv, hd, eps, rs) = (
            hp.n_embd,
            hp.n_head,
            hp.n_head_kv,
            hp.head_dim,
            hp.eps,
            hp.residual_scale,
        );
        let (t, base) = (tokens.len(), self.pos);
        let hip = &self.hip;
        let (w, c) = (
            &self.work,
            self.chunk.as_mut().expect("checked by the caller"),
        );
        let mut rows = Vec::with_capacity(t * e);
        for &tok in tokens {
            rows.extend(self.cpu.embed(tok).map_err(model_error)?);
        }
        hip.upload_f32(&c.x, &rows)?;
        let scale_add = |dst: &Buffer, src: &Buffer| -> Result<(), HipError> {
            if rs != 0.0 {
                hip.axpy_weight(dst, src, rs, t * e)
            } else {
                hip.add_inplace(dst, src, t * e)
            }
        };
        for layer in &self.layers {
            hip.rms_norm_rows(&c.x, &layer.attn_norm, e, eps, &c.cur, t)?;
            let q8 = (&c.q8d, &c.q8s);
            match &layer.mixer {
                DMixer::Mamba(m) => {
                    m.rows(
                        hip,
                        &self.shape,
                        eps,
                        q8,
                        (&w.mamba, &c.mamba),
                        &c.cur,
                        &c.mixed,
                        t,
                    )?;
                }
                DMixer::Attn { q, k, v, o, kv } => {
                    mm_rows(hip, q8, q, &c.cur, &c.qraw, t)?;
                    mm_rows(hip, q8, k, &c.cur, &c.kraw, t)?;
                    mm_rows(hip, q8, v, &c.cur, &c.vraw, t)?;
                    let (qr, kr) = if hp.rope {
                        hip.rope_rows(
                            &c.qraw,
                            nh,
                            hd,
                            hp.n_rot,
                            base,
                            self.theta_scale,
                            true,
                            &c.q,
                            t,
                        )?;
                        hip.rope_rows(
                            &c.kraw,
                            nkv,
                            hd,
                            hp.n_rot,
                            base,
                            self.theta_scale,
                            true,
                            &c.k,
                            t,
                        )?;
                        (&c.q, &c.k)
                    } else {
                        (&c.qraw, &c.kraw)
                    };
                    hip.kv_append_rows(kr, &c.vraw, &kv.k, &kv.v, nkv, hd, base, t)?;
                    let mut r0 = 0;
                    while r0 < t {
                        let n = (t - r0).min(16);
                        hip.attention_sink(
                            &cview(qr, r0 * nh * hd, n * nh * hd),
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
                            hp.attention_scale,
                        )?;
                        r0 += n;
                    }
                    mm_rows(hip, q8, o, &c.att, &c.mixed, t)?;
                }
            }
            hip.copy_range(&c.x, 0, &c.inp, t * e)?;
            scale_add(&c.inp, &c.mixed)?;
            hip.rms_norm_rows(&c.inp, &layer.ffn_norm, e, eps, &c.cur, t)?;
            match &layer.ffn {
                DFfn::Dense(d) => {
                    mm_rows(hip, q8, &d.gate, &c.cur, &c.gate, t)?;
                    mm_rows(hip, q8, &d.up, &c.cur, &c.up, t)?;
                    silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff, t)?;
                    mm_rows(hip, q8, &d.down, &c.gate, &c.ffn, t)?;
                }
                DFfn::Moe {
                    router,
                    gate,
                    up,
                    down,
                    shared,
                } => {
                    let g = &c.group;
                    mm_rows(hip, q8, router, &c.cur, &g.logits, t)?;
                    hip.route_ds2(
                        &g.logits,
                        None,
                        hp.n_expert,
                        hp.n_expert_used,
                        false,
                        (1, 0),
                        true,
                        hp.expert_weights_scale,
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
                        (e, hp.n_expert_used, hp.n_ff, hp.n_expert),
                    )?;
                    if let Some(d) = shared {
                        mm_rows(hip, q8, &d.gate, &c.cur, &c.gate, t)?;
                        mm_rows(hip, q8, &d.up, &c.cur, &c.up, t)?;
                        silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff_shexp, t)?;
                        mm_rows(hip, q8, &d.down, &c.gate, &c.tmp, t)?;
                        hip.add_inplace(&c.ffn, &c.tmp, t * e)?;
                    }
                }
            }
            scale_add(&c.inp, &c.ffn)?;
            std::mem::swap(&mut c.x, &mut c.inp);
        }
        self.pos += t;
        Ok(())
    }

    /// The whole sequence as one host state (recurrent state and KV caches read back), for a slot file or a saved session.
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        let hp = &self.cpu.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let mut state = self.cpu.new_state_with(KvFormat::F32);
        for (il, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &mut state.layers[il]) {
                (DMixer::Mamba(m), LayerState::Linear(ls)) => {
                    *ls = m.read_state(&self.hip, &self.shape)?;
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
                (DMixer::Mamba(m), LayerState::Linear(ls)) => m.check_state(&self.shape, ls)?,
                (DMixer::Attn { .. }, LayerState::Attn(c)) => {
                    if c.k.len() != pos * width || c.v.len() != pos * width {
                        return Err(HipError::Invalid(format!(
                            "layer {il}: {} cache values, expected {}",
                            c.k.len(),
                            pos * width
                        )));
                    }
                }
                (DMixer::Mamba(_), _) | (DMixer::Attn { .. }, _) => {
                    return Err(HipError::Invalid(format!(
                        "layer {il} of the slot is of another kind"
                    )));
                }
            }
        }
        for (il, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &state.layers[il]) {
                (DMixer::Mamba(m), LayerState::Linear(ls)) => {
                    m.write_state(&self.hip, &self.shape, ls)?;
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

    /// The KV bytes the sequence holds now, all on the device (the recurrent state is not KV).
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
