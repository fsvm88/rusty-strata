//! `bailingmoe3` (Ling-3.0) on the HIP device (spec S24-R019, ADR 0035), fast mode only.
//!
//! The whole model lives on the device: Kimi Delta Attention layers (three projections through a causal depthwise convolution with SiLU, a
//! delta-rule state update with a per-key-channel decay, a gated and normalised output), absorbed MLA layers with a per-head sigmoid output
//! gate (the device MLA of ADR 0033, [`crate::mla`]), and a dense or sigmoid-routed MoE FFN with a shared expert (expert groups, selection
//! bias, normalised and scaled weights through `k_route_ds2`). Not bit-identical to the CPU engine (fast kernels, Q8_1 activations, parallel
//! float order). A model that does not fit, a KV format other than f32, exact mode and per-head matrices without a native expert-indexed
//! kernel are refused with [`HipError::Unsupported`], so the server falls back to the CPU engine.
#![allow(
    clippy::expect_used,
    clippy::unreachable,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use strata_engine::attention::{KvFormat, KvStore};
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::deltanet::{LinearShape, LinearState};
use strata_engine::model::{LayerState, SeqState};
use strata_gguf::GgufSet;

use crate::chunk::{GroupBufs, mm_rows, view as cview};
use crate::mat::{Mat, f32_vec, model_error, silu_mul_rows};
use crate::mla::{DMlaW, MlaBufs, MlaChunk, mla_decode, mla_rows, per_head_grouped, per_head_ok};
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

/// The MLA query projection: direct or through a normed latent.
enum Query {
    Plain(Mat),
    Lora { a: Mat, norm: Buffer, b: Mat },
}

/// One layer's mixer.
#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum DMixer {
    Kda {
        wq: Mat,
        wk: Mat,
        wv: Mat,
        conv_w: Buffer,
        f_a: Mat,
        dt_b: Buffer,
        a: Buffer,
        beta: Mat,
        g_a: Mat,
        o_norm: Buffer,
        wo: Mat,
        /// The convolution window `[kernel - 1][3 * di]`.
        conv_state: Buffer,
        /// The delta-rule state `[head][dk][dk]`.
        s_state: Buffer,
    },
    Mla {
        query: Query,
        wkv_a: Mat,
        mla: DMlaW,
        gate: Mat,
        wo: Mat,
        /// The latent cache `[cell][kl + rope]`.
        kc: Buffer,
    },
}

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
        bias: Buffer,
        gate: Mat,
        up: Mat,
        down: Mat,
        shared: DDense,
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
    qkv: Buffer,
    conv_out: Buffer,
    g_raw: Buffer,
    b_raw: Buffer,
    kda_out: Buffer,
    og: Buffer,
    normed: Buffer,
    a: Buffer,
    an: Buffer,
    qraw: Buffer,
    kv: Buffer,
    att: Buffer,
    gl: Buffer,
    mla: MlaBufs,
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

/// A `bailingmoe3` model on the HIP device.
pub struct HipBailing<'a> {
    hip: Hip,
    cpu: BailingMoe3<'a>,
    shape: LinearShape,
    layers: Vec<DLayer>,
    out_norm: Buffer,
    output: Mat,
    work: Work,
    theta_scale: f32,
    pos: usize,
    context: usize,
    /// The recurrent state must be zeroed before the next token (set by [`HipBailing::reset`]).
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
    qkv: Buffer,
    conv_out: Buffer,
    g_raw: Buffer,
    b_raw: Buffer,
    kda_out: Buffer,
    og: Buffer,
    normed: Buffer,
    a: Buffer,
    an: Buffer,
    qraw: Buffer,
    kv: Buffer,
    att: Buffer,
    gl: Buffer,
    mla: MlaChunk,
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
    let cpu = BailingMoe3::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    let mut total = 128u64 << 20;
    for t in set.tensor_names() {
        if let Some(i) = set.tensor_info(t) {
            total += (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64;
        }
    }
    let mla_layers = (0..hp.n_layer).filter(|&il| !cpu.is_kda(il)).count() as u64;
    total += mla_layers * context as u64 * cpu.cache_row_width() as u64 * 4;
    total += Hip::mla_part_floats(context, 1, hp.n_head, hp.kv_lora) as u64 * 4;
    if total > budget {
        return Err(HipError::Unsupported(format!(
            "the whole bailingmoe3 model needs about {} MiB of video memory, {} MiB are available (no layer split on this engine)",
            total >> 20,
            budget >> 20
        )));
    }
    Ok(())
}

impl<'a> HipBailing<'a> {
    /// Loads the whole model onto the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses or a zero context; [`HipError::Unsupported`] outside fast mode, for a KV window
    /// or a KV format other than f32, a KDA head wider than 256, per-head MLA matrices or routed expert kinds without a native expert-indexed
    /// kernel.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let mut cpu = BailingMoe3::load(set).map_err(model_error)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = cpu.hp.clone();
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if !hip.fast_matvec() {
            return Err(HipError::Unsupported(
                "the bailingmoe3 HIP engine needs the fast kernels (STRATA_HIP_EXACT is set)"
                    .into(),
            ));
        }
        if hip.kv_window().is_some() || hip.kv_format_codes() != (0, 0) {
            return Err(HipError::Unsupported(
                "the bailingmoe3 HIP engine keeps an f32 latent cache without a window".into(),
            ));
        }
        if hp.head_dim > 256 || !hp.rope.is_multiple_of(2) {
            return Err(HipError::Unsupported(format!(
                "KDA head width {} / rope width {} is outside the kernels' range",
                hp.head_dim, hp.rope
            )));
        }
        let shape = cpu.linear_shape();
        let (e, nh, nope, rp, kl, vd) =
            (hp.n_embd, hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let di = shape.value_dim();
        let cd = 3 * di;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mat = |name: &str, cols: usize, rows: usize| {
                Mat::load(&hip, set, &t(name), cols, rows, 1)
            };
            let mixer = if cpu.is_kda(il) {
                let mut conv = Vec::with_capacity(cd * hp.d_conv);
                for n in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                    conv.extend(f32_vec(set, &t(&format!("{n}.weight")), di * hp.d_conv)?);
                }
                DMixer::Kda {
                    wq: mat("attn_q.weight", e, di)?,
                    wk: mat("attn_k.weight", e, di)?,
                    wv: mat("attn_v.weight", e, di)?,
                    conv_w: f32_buffer_of(&hip, &conv)?,
                    f_a: mat("ssm_f_a.weight", e, di)?,
                    dt_b: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_dt.bias"), di)?)?,
                    a: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_a"), nh)?)?,
                    beta: mat("ssm_beta.weight", e, nh)?,
                    g_a: mat("ssm_g_a.weight", e, di)?,
                    o_norm: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ssm_norm.weight"), hp.head_dim)?,
                    )?,
                    wo: mat("attn_output.weight", di, e)?,
                    conv_state: f32_buffer(&hip, (hp.d_conv - 1) * cd)?,
                    s_state: f32_buffer(&hip, nh * hp.head_dim * hp.head_dim)?,
                }
            } else {
                if !per_head_ok(set, il, nope, kl) {
                    return Err(HipError::Unsupported(format!(
                        "layer {il}: the per-head MLA matrices have no native expert-indexed kernel"
                    )));
                }
                let query = if hp.q_lora > 0 {
                    Query::Lora {
                        a: mat("attn_q_a.weight", e, hp.q_lora)?,
                        norm: f32_buffer_of(
                            &hip,
                            &f32_vec(set, &t("attn_q_a_norm.weight"), hp.q_lora)?,
                        )?,
                        b: mat("attn_q_b.weight", hp.q_lora, nh * (nope + rp))?,
                    }
                } else {
                    Query::Plain(mat("attn_q.weight", e, nh * (nope + rp))?)
                };
                DMixer::Mla {
                    query,
                    wkv_a: mat("attn_kv_a_mqa.weight", e, kl + rp)?,
                    mla: DMlaW {
                        kv_a_norm: f32_buffer_of(
                            &hip,
                            &f32_vec(set, &t("attn_kv_a_norm.weight"), kl)?,
                        )?,
                        wk_b: Mat::load_expert(&hip, set, &t("attn_k_b.weight"), nope, kl, nh)?,
                        wv_b: Mat::load_expert(&hip, set, &t("attn_v_b.weight"), kl, vd, nh)?,
                    },
                    gate: mat("attn_gate.weight", e, nh)?,
                    wo: mat("attn_output.weight", nh * vd, e)?,
                    kc: f32_buffer(&hip, context * (kl + rp))?,
                }
            };
            let dense = |g: &str, u: &str, d: &str, ff: usize| -> Result<DDense, HipError> {
                Ok(DDense {
                    gate: mat(g, e, ff)?,
                    up: mat(u, e, ff)?,
                    down: mat(d, ff, e)?,
                })
            };
            let ffn = if il < hp.n_dense_lead {
                DFfn::Dense(dense(
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                    hp.n_ff,
                )?)
            } else {
                let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
                let gate = Mat::load_expert(&hip, set, &t("ffn_gate_exps.weight"), e, nff, ne)?;
                let up = Mat::load_expert(&hip, set, &t("ffn_up_exps.weight"), e, nff, ne)?;
                let down = Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?;
                if !(gate.fast_ids_ok() && up.fast_ids_ok() && down.fast_ids_ok()) {
                    return Err(HipError::Unsupported(format!(
                        "layer {il}: the routed expert kinds have no native expert-indexed kernel"
                    )));
                }
                DFfn::Moe {
                    router: mat("ffn_gate_inp.weight", e, ne)?,
                    bias: f32_buffer_of(&hip, &f32_vec(set, &t("exp_probs_b.bias"), ne)?)?,
                    gate,
                    up,
                    down,
                    shared: dense(
                        "ffn_gate_shexp.weight",
                        "ffn_up_shexp.weight",
                        "ffn_down_shexp.weight",
                        hp.n_ff_shexp,
                    )?,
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
        let out_norm = f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?;
        let used = hp.n_expert_used;
        let ffw = hp.n_ff.max(hp.n_ff_shexp);
        let wide = e
            .max(nh * vd)
            .max(di)
            .max(hp.q_lora)
            .max(ffw)
            .max(hp.n_ff_exp);
        let f = |n: usize| f32_buffer(&hip, n.max(1));
        let work = Work {
            x: f(e)?,
            cur: f(e)?,
            mixed: f(e)?,
            inp: f(e)?,
            ffn: f(e)?,
            tmp: f(e)?,
            qkv: f(3 * di)?,
            conv_out: f(3 * di)?,
            g_raw: f(di)?,
            b_raw: f(nh)?,
            kda_out: f(di)?,
            og: f(di)?,
            normed: f(di)?,
            a: f(hp.q_lora)?,
            an: f(hp.q_lora)?,
            qraw: f(nh * (nope + rp))?,
            kv: f(kl + rp)?,
            att: f(nh * vd)?,
            gl: f(nh)?,
            mla: MlaBufs::new(&hip, (nh, nope, rp, kl), context)?,
            gate: f(ffw)?,
            up: f(ffw)?,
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
        let theta_scale = (cpu.rope_scaling().freq_base as f32).powf(-2.0 / rp as f32);
        // the batched prompt path: every matrix with a row-batched fast kernel, the per-head MLA matrices and the routed experts grouped
        let rows = hip.chunk_rows();
        let rows_ok = |m: &Mat| m.fast_rows_ok();
        let chunk_ok = rows > 16
            && layers.iter().all(|l| {
                (match &l.mixer {
                    DMixer::Kda {
                        wq,
                        wk,
                        wv,
                        f_a,
                        beta,
                        g_a,
                        wo,
                        ..
                    } => [wq, wk, wv, f_a, beta, g_a, wo].into_iter().all(rows_ok),
                    DMixer::Mla {
                        query,
                        wkv_a,
                        mla,
                        gate,
                        wo,
                        ..
                    } => {
                        (match query {
                            Query::Plain(m) => rows_ok(m),
                            Query::Lora { a, b, .. } => rows_ok(a) && rows_ok(b),
                        }) && rows_ok(wkv_a)
                            && rows_ok(gate)
                            && rows_ok(wo)
                            && per_head_grouped(mla)
                    }
                }) && match &l.ffn {
                    DFfn::Dense(d) => [&d.gate, &d.up, &d.down].into_iter().all(rows_ok),
                    DFfn::Moe {
                        router,
                        gate,
                        up,
                        down,
                        shared,
                        ..
                    } => {
                        rows_ok(router)
                            && [gate, up, down].iter().all(|m| m.grouped_ok())
                            && [&shared.gate, &shared.up, &shared.down]
                                .into_iter()
                                .all(rows_ok)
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
                qkv: g(3 * di)?,
                conv_out: f32_buffer(&hip, 3 * di)?,
                g_raw: g(di)?,
                b_raw: g(nh)?,
                kda_out: g(di)?,
                og: g(di)?,
                normed: g(di)?,
                a: g(hp.q_lora)?,
                an: g(hp.q_lora)?,
                qraw: g(nh * (nope + rp))?,
                kv: g(kl + rp)?,
                att: g(nh * vd)?,
                gl: g(nh)?,
                mla: MlaChunk::new(&hip, (nh, nope, rp, kl), rows, context)?,
                gate: g(ffw)?,
                up: g(ffw)?,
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
            shape,
            layers,
            out_norm,
            output,
            work,
            theta_scale,
            pos: 0,
            context,
            dirty: true,
            chunk,
        })
    }

    /// The CPU engine (the hyperparameters, the embedding).
    #[must_use]
    pub fn cpu(&self) -> &BailingMoe3<'a> {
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

    /// Forgets the sequence (the recurrent state is zeroed before the next token; the latent cells past the position are dead).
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
        let hp = &self.cpu.hp;
        let cd = 3 * self.shape.value_dim();
        for layer in &self.layers {
            if let DMixer::Kda {
                conv_state,
                s_state,
                ..
            } = &layer.mixer
            {
                self.hip
                    .upload_f32(conv_state, &vec![0f32; (hp.d_conv - 1) * cd])?;
                self.hip
                    .upload_f32(s_state, &vec![0f32; hp.n_head * hp.head_dim * hp.head_dim])?;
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
        let (e, nh, nope, rp, kl, vd, eps) = (
            hp.n_embd, hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim, hp.eps,
        );
        let (dk, di) = (hp.head_dim, self.shape.value_dim());
        let hip = &self.hip;
        let w = &mut self.work;
        let mla_scale = 1.0 / ((nope + rp) as f32).sqrt();
        for layer in &self.layers {
            hip.rms_norm(&w.x, &layer.attn_norm, e, eps, &w.cur)?;
            match &layer.mixer {
                DMixer::Kda {
                    wq,
                    wk,
                    wv,
                    conv_w,
                    f_a,
                    dt_b,
                    a,
                    beta,
                    g_a,
                    o_norm,
                    wo,
                    conv_state,
                    s_state,
                } => {
                    Self::mv(hip, w, wq, &w.cur, &view(&w.qkv, 0, di))?;
                    Self::mv(hip, w, wk, &w.cur, &view(&w.qkv, di, di))?;
                    Self::mv(hip, w, wv, &w.cur, &view(&w.qkv, 2 * di, di))?;
                    // the convolution of the three parts is the Mamba2 convolution without a bias at offset 0
                    hip.mamba2_conv(
                        &w.qkv,
                        conv_w,
                        None,
                        conv_state,
                        &w.conv_out,
                        0,
                        3 * di,
                        hp.d_conv,
                    )?;
                    Self::mv(hip, w, f_a, &w.cur, &w.g_raw)?;
                    Self::mv(hip, w, beta, &w.cur, &w.b_raw)?;
                    hip.kda_step(
                        &w.conv_out,
                        &w.g_raw,
                        (dt_b, a),
                        &w.b_raw,
                        s_state,
                        &w.kda_out,
                        (nh, dk),
                        hp.gate_lower_bound,
                        eps,
                    )?;
                    Self::mv(hip, w, g_a, &w.cur, &w.og)?;
                    hip.kda_out(&w.kda_out, o_norm, &w.og, &w.normed, (nh, dk), eps)?;
                    Self::mv(hip, w, wo, &w.normed, &w.mixed)?;
                }
                DMixer::Mla {
                    query,
                    wkv_a,
                    mla,
                    gate,
                    wo,
                    kc,
                } => {
                    match query {
                        Query::Plain(wq) => Self::mv(hip, w, wq, &w.cur, &w.qraw)?,
                        Query::Lora { a, norm, b } => {
                            Self::mv(hip, w, a, &w.cur, &w.a)?;
                            hip.rms_norm(&w.a, norm, hp.q_lora, eps, &w.an)?;
                            Self::mv(hip, w, b, &w.an, &w.qraw)?;
                        }
                    }
                    Self::mv(hip, w, wkv_a, &w.cur, &w.kv)?;
                    mla_decode(
                        hip,
                        (nh, nope, rp, kl),
                        eps,
                        self.theta_scale,
                        mla_scale,
                        &w.mla,
                        mla,
                        kc,
                        pos,
                        (&w.qraw, &w.kv, &w.att),
                    )?;
                    Self::mv(hip, w, gate, &w.cur, &w.gl)?;
                    hip.head_sigmoid_gate(&w.att, &w.gl, (nh, vd), 1)?;
                    Self::mv(hip, w, wo, &w.att, &w.mixed)?;
                }
            }
            // the FFN input is the mixer output plus the residual
            hip.copy_range(&w.x, 0, &w.inp, e)?;
            hip.add_inplace(&w.inp, &w.mixed, e)?;
            hip.rms_norm(&w.inp, &layer.ffn_norm, e, eps, &w.cur)?;
            match &layer.ffn {
                DFfn::Dense(d) => Self::swiglu(hip, w, d, hp.n_ff, &w.ffn)?,
                DFfn::Moe {
                    router,
                    bias,
                    gate,
                    up,
                    down,
                    shared,
                } => {
                    let (used, nff) = (hp.n_expert_used, hp.n_ff_exp);
                    Self::mv(hip, w, router, &w.cur, &w.logits_r)?;
                    hip.route_ds2(
                        &w.logits_r,
                        Some(bias),
                        hp.n_expert,
                        used,
                        hp.sigmoid_gating,
                        (hp.n_groups, hp.n_group_used),
                        hp.weights_norm,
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
                    Self::swiglu(hip, w, shared, hp.n_ff_shexp, &w.tmp)?;
                    hip.add_inplace(&w.ffn, &w.tmp, e)?;
                }
            }
            hip.add_inplace(&w.ffn, &w.inp, e)?;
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
        self.hip.download_f32(&w.out, hp.n_vocab)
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

    /// A prompt chunk of `tokens.len()` rows (ADR 0035): row-batched projections, the KDA recurrence token by token on the device, the MLA in
    /// batches (grouped per-head launches), the routed experts as grouped tiles.
    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if self.dirty {
            self.zero_state()?;
            self.dirty = false;
        }
        let hp = &self.cpu.hp;
        let (e, nh, nope, rp, kl, vd, eps) = (
            hp.n_embd, hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim, hp.eps,
        );
        let (dk, di) = (hp.head_dim, self.shape.value_dim());
        let (t, base) = (tokens.len(), self.pos);
        let hip = &self.hip;
        let c = self.chunk.as_mut().expect("checked by the caller");
        let mla_scale = 1.0 / ((nope + rp) as f32).sqrt();
        let mut rows = Vec::with_capacity(t * e);
        for &tok in tokens {
            rows.extend(self.cpu.embed(tok).map_err(model_error)?);
        }
        hip.upload_f32(&c.x, &rows)?;
        for layer in &self.layers {
            hip.rms_norm_rows(&c.x, &layer.attn_norm, e, eps, &c.cur, t)?;
            let q8 = (&c.q8d, &c.q8s);
            match &layer.mixer {
                DMixer::Kda {
                    wq,
                    wk,
                    wv,
                    conv_w,
                    f_a,
                    dt_b,
                    a,
                    beta,
                    g_a,
                    o_norm,
                    wo,
                    conv_state,
                    s_state,
                } => {
                    // the three projections go to `[row][q | k | v]`: one launch each into per-part rows, then interleaved by row views
                    // is not needed: the convolution reads each row's parts from three separate buffers, so lay them out per row
                    for (m, part) in [(wq, 0), (wk, 1), (wv, 2)] {
                        mm_rows(hip, q8, m, &c.cur, &c.kda_out, t)?;
                        // copy the part of every row into `[row][part]` of `qkv`
                        for r in 0..t {
                            hip.copy_range(
                                &c.kda_out,
                                r * di,
                                &cview(&c.qkv, r * 3 * di + part * di, di),
                                di,
                            )?;
                        }
                    }
                    mm_rows(hip, q8, f_a, &c.cur, &c.g_raw, t)?;
                    mm_rows(hip, q8, beta, &c.cur, &c.b_raw, t)?;
                    mm_rows(hip, q8, g_a, &c.cur, &c.og, t)?;
                    for r in 0..t {
                        hip.mamba2_conv(
                            &cview(&c.qkv, r * 3 * di, 3 * di),
                            conv_w,
                            None,
                            conv_state,
                            &c.conv_out,
                            0,
                            3 * di,
                            hp.d_conv,
                        )?;
                        let o = cview(&c.kda_out, r * di, di);
                        hip.kda_step(
                            &c.conv_out,
                            &cview(&c.g_raw, r * di, di),
                            (dt_b, a),
                            &cview(&c.b_raw, r * nh, nh),
                            s_state,
                            &o,
                            (nh, dk),
                            hp.gate_lower_bound,
                            eps,
                        )?;
                        hip.kda_out(
                            &o,
                            o_norm,
                            &cview(&c.og, r * di, di),
                            &cview(&c.normed, r * di, di),
                            (nh, dk),
                            eps,
                        )?;
                    }
                    mm_rows(hip, q8, wo, &c.normed, &c.mixed, t)?;
                }
                DMixer::Mla {
                    query,
                    wkv_a,
                    mla,
                    gate,
                    wo,
                    kc,
                } => {
                    match query {
                        Query::Plain(wq) => mm_rows(hip, q8, wq, &c.cur, &c.qraw, t)?,
                        Query::Lora { a, norm, b } => {
                            mm_rows(hip, q8, a, &c.cur, &c.a, t)?;
                            hip.rms_norm_rows(&c.a, norm, hp.q_lora, eps, &c.an, t)?;
                            mm_rows(hip, q8, b, &c.an, &c.qraw, t)?;
                        }
                    }
                    mm_rows(hip, q8, wkv_a, &c.cur, &c.kv, t)?;
                    mla_rows(
                        hip,
                        (nh, nope, rp, kl),
                        eps,
                        self.theta_scale,
                        mla_scale,
                        &c.mla,
                        mla,
                        kc,
                        (base, t),
                        (&c.qraw, &c.kv, &c.att),
                    )?;
                    mm_rows(hip, q8, gate, &c.cur, &c.gl, t)?;
                    hip.head_sigmoid_gate(&c.att, &c.gl, (nh, vd), t)?;
                    mm_rows(hip, q8, wo, &c.att, &c.mixed, t)?;
                }
            }
            hip.copy_range(&c.x, 0, &c.inp, t * e)?;
            hip.add_inplace(&c.inp, &c.mixed, t * e)?;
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
                    bias,
                    gate,
                    up,
                    down,
                    shared,
                } => {
                    let g = &c.group;
                    mm_rows(hip, q8, router, &c.cur, &g.logits, t)?;
                    hip.route_ds2(
                        &g.logits,
                        Some(bias),
                        hp.n_expert,
                        hp.n_expert_used,
                        hp.sigmoid_gating,
                        (hp.n_groups, hp.n_group_used),
                        hp.weights_norm,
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
                    mm_rows(hip, q8, &shared.gate, &c.cur, &c.gate, t)?;
                    mm_rows(hip, q8, &shared.up, &c.cur, &c.up, t)?;
                    silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff_shexp, t)?;
                    mm_rows(hip, q8, &shared.down, &c.gate, &c.tmp, t)?;
                    hip.add_inplace(&c.ffn, &c.tmp, t * e)?;
                }
            }
            hip.add_inplace(&c.ffn, &c.inp, t * e)?;
            std::mem::swap(&mut c.x, &mut c.ffn);
        }
        self.pos += t;
        Ok(())
    }

    /// The whole sequence as one host state (recurrent state and latent caches read back), for a slot file or a saved session.
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        let hp = &self.cpu.hp;
        let width = self.cpu.cache_row_width();
        let cd = 3 * self.shape.value_dim();
        let mut state = self.cpu.new_state_with(KvFormat::F32);
        for (il, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &mut state.layers[il]) {
                (
                    DMixer::Kda {
                        conv_state,
                        s_state,
                        ..
                    },
                    LayerState::Linear(ls),
                ) => {
                    *ls = LinearState {
                        conv: self.hip.download_f32(conv_state, (hp.d_conv - 1) * cd)?,
                        s: self
                            .hip
                            .download_f32(s_state, hp.n_head * hp.head_dim * hp.head_dim)?,
                    };
                }
                (DMixer::Mla { kc, .. }, LayerState::Attn(c)) => {
                    let k = self.hip.download_f32(kc, self.pos * width)?;
                    c.k = KvStore::from_f32(KvFormat::F32, &k, width);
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
        let (pos, width) = (state.pos as usize, self.cpu.cache_row_width());
        let cd = 3 * self.shape.value_dim();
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
                (DMixer::Kda { .. }, LayerState::Linear(ls)) => {
                    if ls.conv.len() != (hp.d_conv - 1) * cd
                        || ls.s.len() != hp.n_head * hp.head_dim * hp.head_dim
                    {
                        return Err(HipError::Invalid(format!(
                            "layer {il}: a recurrent state of {} and {} values does not fit",
                            ls.conv.len(),
                            ls.s.len()
                        )));
                    }
                }
                (DMixer::Mla { .. }, LayerState::Attn(c)) => {
                    if c.k.len() != pos * width {
                        return Err(HipError::Invalid(format!(
                            "layer {il}: {} cache values, expected {}",
                            c.k.len(),
                            pos * width
                        )));
                    }
                }
                (DMixer::Kda { .. }, _) | (DMixer::Mla { .. }, _) => {
                    return Err(HipError::Invalid(format!(
                        "layer {il} of the slot is of another kind"
                    )));
                }
            }
        }
        for (il, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &state.layers[il]) {
                (
                    DMixer::Kda {
                        conv_state,
                        s_state,
                        ..
                    },
                    LayerState::Linear(ls),
                ) => {
                    self.hip.upload_f32(conv_state, &ls.conv)?;
                    self.hip.upload_f32(s_state, &ls.s)?;
                }
                (DMixer::Mla { kc, .. }, LayerState::Attn(c)) => {
                    let k = c.k.to_f32();
                    if !k.is_empty() {
                        self.hip.upload_f32(kc, &k)?;
                    }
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

    /// The KV bytes the sequence holds now (the latent caches of the MLA layers), all on the device.
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        let mla = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, DMixer::Mla { .. }))
            .count();
        strata_engine::attention::KvUsage {
            device: Some((mla * self.pos * self.cpu.cache_row_width() * 4) as u64),
            host: None,
        }
    }

    /// The width of one latent cache row and 1, for binding a decoded slot to this model.
    #[must_use]
    pub fn kv_shape(&self) -> (usize, usize) {
        (1, self.cpu.cache_row_width())
    }
}

/// A non-owning view of `n` f32 values at `at` values into `b`.
fn view(b: &Buffer, at: usize, n: usize) -> std::mem::ManuallyDrop<Buffer> {
    Buffer::borrowed(
        (b.address() + at * 4) as *mut std::os::raw::c_void,
        n * 4,
        false,
    )
}
