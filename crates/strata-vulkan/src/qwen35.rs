//! `qwen35moe` on the native Vulkan layer (queue item 3, V1/V2): one layer on the device: RMS norm + gated delta-net
//! (SiLU out-gate) or gated full attention (Q/K norm, IMRoPE, output gate), residual, post-norm, then a routed MoE FFN
//! with a sigmoid-gated shared expert or the dense SwiGLU FFN. The embedding/head, chunk prefill, slots and MTP are
//! later slices; this module exposes the layer to its parity tests and will become the engine's layer type.

use std::marker::PhantomData;

use strata_engine::model::Qwen35Moe;
use strata_engine::rope::{Sections, pair_on_extra_track, theta_scale};
use strata_gguf::GgufSet;

use crate::weights::{PreparedKind, Q35Role, q35_prep_rows};
use crate::{Bind, Buffer, Pipeline, Recorder, VkError, Vulkan, rust_shader, shader};

fn err(s: impl Into<String>) -> VkError {
    VkError::new(s.into())
}

fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn rope_pairs(n_rot: usize, pos: u32, freq_base: f32, sections: Option<&Sections>) -> Vec<f32> {
    let theta_scale = theta_scale(freq_base, n_rot);
    let mut theta = pos as f32;
    let mut out = Vec::with_capacity(n_rot);
    for pair in 0..n_rot / 2 {
        if sections.is_some_and(|s| pair_on_extra_track(pair, s)) {
            out.extend([1.0, 0.0]);
        } else {
            out.extend([theta.cos(), theta.sin()]);
        }
        theta *= theta_scale;
    }
    out
}

struct MatF32 {
    buf: Buffer,
    rows: usize,
    cols: usize,
    round: Option<u32>,
}

struct Pipes {
    rmsnorm: Pipeline,
    mv32: Pipeline,
    round_act: Pipeline,
    add: Pipeline,
    delta_gates: Option<Pipeline>,
    delta_conv: Option<Pipeline>,
    gdn_gate: Option<Pipeline>,
    attn_split: Option<Pipeline>,
    rope: Option<Pipeline>,
    copy_rows: Option<Pipeline>,
    attention: Option<Pipeline>,
    sigmoid_gate: Option<Pipeline>,
    silu_mul: Pipeline,
    route: Option<Pipeline>,
    moe_combine: Option<Pipeline>,
}

struct ExpertW {
    gate: MatF32,
    up: MatF32,
    down: MatF32,
}

struct DenseW {
    gate: MatF32,
    up: MatF32,
    down: MatF32,
}

struct MoeW {
    router: MatF32,
    sh_gate: MatF32,
    sh_up: MatF32,
    sh_down: MatF32,
    sh_gate_inp: MatF32,
    experts: Vec<ExpertW>,
}

struct MoeScratch {
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    sh_out: Buffer,
    sg: Buffer,
    down_all: Buffer,
    zero: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense(DenseW),
    Moe(MoeW, MoeScratch),
}

struct DeltaW {
    qkv: MatF32,
    gate: MatF32,
    alpha: MatF32,
    beta: MatF32,
    out: MatF32,
    conv_w: Buffer,
    dt_bias: Buffer,
    a_gain: Buffer,
    norm: Buffer,
}

struct DeltaScratch {
    qkv: Buffer,
    z: Buffer,
    alpha: Buffer,
    beta: Buffer,
    conv_out: Buffer,
    gb: Buffer,
    o: Buffer,
    normed: Buffer,
    hist: Buffer,
    state: Buffer,
    snap: Buffer,
}

struct AttnW {
    q: MatF32,
    k: MatF32,
    v: MatF32,
    o: MatF32,
    q_norm: Buffer,
    k_norm: Buffer,
}

struct AttnScratch {
    qfull: Buffer,
    qraw: Buffer,
    gate: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    att: Buffer,
    kc: Buffer,
    vc: Buffer,
    cs: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum Mixer {
    Delta(DeltaW, DeltaScratch),
    Attn(AttnW, AttnScratch),
}

/// One `qwen35moe` layer on the device (V2): norm + mixer + residual + post-norm + MoE/dense FFN.
pub(crate) struct Qwen35Layer<'a> {
    attn_norm: Buffer,
    post_norm: Buffer,
    mixer: Mixer,
    ffn: Ffn,
    pipes: Pipes,
    x: Buffer,
    cur: Buffer,
    mixed: Buffer,
    residual: Buffer,
    cur2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    temp_down: Buffer,
    ffn_out: Buffer,
    final_out: Buffer,
    rounded: Buffer,
    e: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_ff: usize,
    max_ff: usize,
    eps: f32,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rope_base: f32,
    rope_sections: Option<Sections>,
    n_k_heads: usize,
    n_v_heads: usize,
    conv_kernel: usize,
    conv_dim: usize,
    max_ctx: usize,
    pos: usize,
    _set: PhantomData<&'a GgufSet>,
    /// Declared last: the buffers and pipelines above free themselves on drop and need the device alive.
    vk: Vulkan,
}

fn mk(vk: &Vulkan, name: &str, nb: u32, push: u32, sg: Option<u32>) -> Result<Pipeline, VkError> {
    let spv = shader(name).ok_or_else(|| {
        err(format!(
            "shader {name}: glslc was not available at build time"
        ))
    })?;
    let mut p = vk.pipeline(spv, nb, push, sg)?;
    p.set_label(name);
    Ok(p)
}

fn mk_rust(
    vk: &Vulkan,
    key: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Pipeline, VkError> {
    let spv = rust_shader(key).ok_or_else(|| err(format!("rust shader {key} was not built")))?;
    let mut p = vk.pipeline_named(key, spv, nb, push, sg)?;
    p.set_label(key);
    Ok(p)
}

fn opt(
    vk: &Vulkan,
    need: bool,
    name: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Option<Pipeline>, VkError> {
    if need {
        Ok(Some(mk(vk, name, nb, push, sg)?))
    } else {
        Ok(None)
    }
}

fn opt_rust(
    vk: &Vulkan,
    need: bool,
    key: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Option<Pipeline>, VkError> {
    if need {
        Ok(Some(mk_rust(vk, key, nb, push, sg)?))
    } else {
        Ok(None)
    }
}

fn upload_f32(vk: &Vulkan, v: &[f32]) -> Result<Buffer, VkError> {
    let b = vk.buffer((4 * v.len()).max(4) as u64)?;
    vk.upload(&b, &f32s(v))?;
    Ok(b)
}

fn zero(vk: &Vulkan, bytes: u64) -> Result<Buffer, VkError> {
    let b = vk.buffer(bytes.max(4))?;
    vk.fill_zero(&b)?;
    Ok(b)
}

fn vec_f32(vk: &Vulkan, set: &GgufSet, name: &str, len: usize) -> Result<Buffer, VkError> {
    let v = set
        .values(name, len)
        .map_err(|e| err(format!("{name}: {e}")))?;
    upload_f32(vk, &v)
}

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
    role: Q35Role,
) -> Result<MatF32, VkError> {
    let p = q35_prep_rows(set, name, cols, rows, 0, expert, role)?;
    let PreparedKind::F32 = p.kind else {
        return Err(err(format!(
            "{name}: V1/V2 supports F32/F16/BF16 weights only (prepared a quantised weight)"
        )));
    };
    if p.bytes.len() != rows * cols * 4 {
        return Err(err(format!(
            "{name}: prepared {} bytes, expected {}",
            p.bytes.len(),
            rows * cols * 4
        )));
    }
    let round = p.round;
    let buf = vk.buffer(p.bytes.len() as u64)?;
    vk.upload(&buf, &p.bytes)?;
    Ok(MatF32 {
        buf,
        rows,
        cols,
        round,
    })
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: Q35Role,
) -> Result<MatF32, VkError> {
    load_mat_ex(vk, set, name, cols, rows, None, role)
}

fn d(
    vk: &Vulkan,
    rec: &mut Recorder,
    pipe: &Pipeline,
    binds: &[Bind<'_>],
    push: &[u8],
    grid: [u32; 3],
) -> Result<(), VkError> {
    vk.dispatch(rec, pipe, binds, push, grid)?;
    vk.barrier(rec);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, recorder, pipeline, source, gain, destination, width, rows and eps"
)]
fn rmsnorm(
    vk: &Vulkan,
    rec: &mut Recorder,
    pipe: &Pipeline,
    x: &Buffer,
    g: &Buffer,
    y: &Buffer,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<(), VkError> {
    d(
        vk,
        rec,
        pipe,
        &[Bind::all(x), Bind::all(g), Bind::all(y)],
        &pc(&[n as u32, rows as u32, eps.to_bits()]),
        [rows as u32, 1, 1],
    )
}

impl<'a> Qwen35Layer<'a> {
    /// Loads layer `il` of the file's `qwen35moe` weights for token decode (V1: F32/F16/BF16 projections only).
    ///
    /// # Errors
    /// [`VkError`] for an unsupported model/layer/type, a missing device or shader, or an allocation failure.
    pub(crate) fn load(set: &'a GgufSet, il: usize, max_ctx: usize) -> Result<Self, VkError> {
        let model = Qwen35Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if il >= hp.n_layer {
            return Err(err(format!(
                "layer {il} outside the model's {} layers",
                hp.n_layer
            )));
        }
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let t = |s: &str| format!("blk.{il}.{s}");
        let attn = model.is_attention_layer(il);
        let dense = hp.n_expert == 0;
        if !attn && hp.linear.head_dim != 128 {
            return Err(err(format!(
                "the V1 gated delta-net kernel needs ssm.state_size 128, got {}",
                hp.linear.head_dim
            )));
        }
        let pipes = Pipes {
            rmsnorm: mk(&vk, "rmsnorm", 3, 12, None)?,
            mv32: mk(&vk, "matvec_f32_t", 3, 12, None)?,
            round_act: mk_rust(&vk, "round_act::round_act", 2, 16, None)?,
            add: mk(&vk, "add", 3, 4, None)?,
            delta_gates: opt(&vk, !attn, "delta_gates", 5, 8, None)?,
            delta_conv: opt(&vk, !attn, "delta_conv", 5, 16, None)?,
            gdn_gate: opt(&vk, !attn, "gdn_gate", 8, 20, None)?,
            attn_split: opt(&vk, attn, "attn_split", 3, 12, None)?,
            rope: opt(&vk, attn, "rope_neox", 3, 24, None)?,
            copy_rows: opt(&vk, attn, "copy_rows", 2, 12, None)?,
            attention: opt(&vk, attn, "attention_prompt", 4, 24, None)?,
            sigmoid_gate: opt(&vk, attn, "sigmoid_gate", 2, 4, None)?,
            silu_mul: mk(&vk, "silu_mul", 3, 4, None)?,
            route: opt(&vk, !dense, "route_fast", 4, 16, Some(32))?,
            moe_combine: opt_rust(&vk, !dense, "moe::moe_combine", 6, 16, None)?,
        };
        let attn_norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
        let post_norm = vec_f32(&vk, set, &t("post_attention_norm.weight"), e)?;
        let (n_head, n_head_kv, head_dim, n_rot) = (hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot);
        let mut n_k_heads = 0;
        let mut n_v_heads = 0;
        let mut conv_kernel = 0;
        let mut conv_dim = 0;
        let max_cols;
        let mixer = if attn {
            let qdim = n_head * head_dim;
            let kvdim = n_head_kv * head_dim;
            max_cols = e.max(qdim);
            let q = load_mat(&vk, set, &t("attn_q.weight"), e, 2 * qdim, Q35Role::Matrix)?;
            let k = load_mat(&vk, set, &t("attn_k.weight"), e, kvdim, Q35Role::Matrix)?;
            let v = load_mat(&vk, set, &t("attn_v.weight"), e, kvdim, Q35Role::Matrix)?;
            let o = load_mat(&vk, set, &t("attn_output.weight"), qdim, e, Q35Role::Matrix)?;
            let q_norm = vec_f32(&vk, set, &t("attn_q_norm.weight"), head_dim)?;
            let k_norm = vec_f32(&vk, set, &t("attn_k_norm.weight"), head_dim)?;
            let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n as u64) };
            Mixer::Attn(
                AttnW {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                },
                AttnScratch {
                    qfull: b(2 * qdim)?,
                    qraw: b(qdim)?,
                    gate: b(qdim)?,
                    kraw: b(kvdim)?,
                    vraw: b(kvdim)?,
                    qn: b(qdim)?,
                    kn: b(kvdim)?,
                    qrot: b(qdim)?,
                    att: b(qdim)?,
                    kc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                    vc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                    cs: b(n_rot.max(1))?,
                },
            )
        } else {
            let linear = &hp.linear;
            let (cd, vd, nv) = (linear.conv_dim(), linear.value_dim(), linear.n_v_heads);
            max_cols = e.max(vd);
            n_k_heads = linear.n_k_heads;
            n_v_heads = nv;
            conv_kernel = linear.conv_kernel;
            conv_dim = cd;
            let qkv = load_mat(&vk, set, &t("attn_qkv.weight"), e, cd, Q35Role::Matrix)?;
            let gate = load_mat(&vk, set, &t("attn_gate.weight"), e, vd, Q35Role::Matrix)?;
            let alpha = load_mat(&vk, set, &t("ssm_alpha.weight"), e, nv, Q35Role::Half)?;
            let beta = load_mat(&vk, set, &t("ssm_beta.weight"), e, nv, Q35Role::Half)?;
            let out = load_mat(&vk, set, &t("ssm_out.weight"), vd, e, Q35Role::Matrix)?;
            let conv_w = vec_f32(&vk, set, &t("ssm_conv1d.weight"), linear.conv_kernel * cd)?;
            let dt_bias = vec_f32(&vk, set, &t("ssm_dt.bias"), nv)?;
            let a_gain = vec_f32(&vk, set, &t("ssm_a"), nv)?;
            let norm = vec_f32(&vk, set, &t("ssm_norm.weight"), linear.head_dim)?;
            let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n as u64) };
            Mixer::Delta(
                DeltaW {
                    qkv,
                    gate,
                    alpha,
                    beta,
                    out,
                    conv_w,
                    dt_bias,
                    a_gain,
                    norm,
                },
                DeltaScratch {
                    qkv: b(cd)?,
                    z: b(vd)?,
                    alpha: b(nv)?,
                    beta: b(nv)?,
                    conv_out: b(cd)?,
                    gb: b(2 * nv)?,
                    o: b(vd)?,
                    normed: b(vd)?,
                    hist: zero(&vk, 4 * linear.window_len() as u64)?,
                    state: zero(&vk, 4 * linear.state_len() as u64)?,
                    snap: zero(&vk, 4)?,
                },
            )
        };
        let (n_expert, n_expert_used, n_ff) = (hp.n_expert, hp.n_expert_used, hp.n_ff);
        let max_ff = if dense {
            hp.n_ff
        } else {
            hp.n_ff_exp.max(hp.n_ff_shexp)
        };
        let ffn = if dense {
            Ffn::Dense(DenseW {
                gate: load_mat(&vk, set, &t("ffn_gate.weight"), e, hp.n_ff, Q35Role::Matrix)?,
                up: load_mat(&vk, set, &t("ffn_up.weight"), e, hp.n_ff, Q35Role::Matrix)?,
                down: load_mat(&vk, set, &t("ffn_down.weight"), hp.n_ff, e, Q35Role::Matrix)?,
            })
        } else {
            let ne = hp.n_expert;
            let ff = hp.n_ff_exp;
            let sh = hp.n_ff_shexp;
            let router = load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, ne, Q35Role::Router)?;
            let sh_gate = load_mat(
                &vk,
                set,
                &t("ffn_gate_shexp.weight"),
                e,
                sh,
                Q35Role::Matrix,
            )?;
            let sh_up = load_mat(&vk, set, &t("ffn_up_shexp.weight"), e, sh, Q35Role::Matrix)?;
            let sh_down = load_mat(
                &vk,
                set,
                &t("ffn_down_shexp.weight"),
                sh,
                e,
                Q35Role::Matrix,
            )?;
            let sh_gate_inp = MatF32 {
                buf: vec_f32(&vk, set, &t("ffn_gate_inp_shexp.weight"), e)?,
                rows: 1,
                cols: e,
                round: None,
            };
            let mut experts = Vec::with_capacity(ne);
            for ex in 0..ne {
                experts.push(ExpertW {
                    gate: load_mat_ex(
                        &vk,
                        set,
                        &t("ffn_gate_exps.weight"),
                        e,
                        ff,
                        Some((ex, ne)),
                        Q35Role::Matrix,
                    )?,
                    up: load_mat_ex(
                        &vk,
                        set,
                        &t("ffn_up_exps.weight"),
                        e,
                        ff,
                        Some((ex, ne)),
                        Q35Role::Matrix,
                    )?,
                    down: load_mat_ex(
                        &vk,
                        set,
                        &t("ffn_down_exps.weight"),
                        ff,
                        e,
                        Some((ex, ne)),
                        Q35Role::Matrix,
                    )?,
                });
            }
            let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
            let k = hp.n_expert_used;
            Ffn::Moe(
                MoeW {
                    router,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_inp,
                    experts,
                },
                MoeScratch {
                    logits: b(ne)?,
                    probs: b(ne)?,
                    ids: b(k)?,
                    wts: b(k)?,
                    sh_out: b(e)?,
                    sg: b(1)?,
                    down_all: b(k * e)?,
                    zero: zero(&vk, 4 * e as u64)?,
                },
            )
        };
        let b = |n: usize| -> Result<Buffer, VkError> {
            let x = vk.buffer(4 * n as u64)?;
            vk.fill_zero(&x)?;
            Ok(x)
        };
        let rounded = vk.buffer(4 * max_cols as u64)?;
        Ok(Self {
            x: b(e)?,
            cur: b(e)?,
            mixed: b(e)?,
            residual: b(e)?,
            cur2: b(e)?,
            g: b(max_ff)?,
            u: b(max_ff)?,
            act: b(max_ff)?,
            temp_down: b(e)?,
            ffn_out: b(e)?,
            final_out: b(e)?,
            rounded,
            vk,
            attn_norm,
            post_norm,
            mixer,
            ffn,
            pipes,
            e,
            n_expert,
            n_expert_used,
            n_ff,
            max_ff,
            eps: hp.eps,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            rope_base: hp.rope_base,
            rope_sections: model.rope_sections(),
            n_k_heads,
            n_v_heads,
            conv_kernel,
            conv_dim,
            max_ctx,
            pos: 0,
            _set: PhantomData,
        })
    }

    pub(crate) fn positions(&self) -> usize {
        self.pos
    }

    /// Starts a new sequence: clears the delta-net conv/recurrent state or the KV cache and the position.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub(crate) fn reset(&mut self) -> Result<(), VkError> {
        match &self.mixer {
            Mixer::Delta(_, s) => {
                self.vk.fill_zero(&s.hist)?;
                self.vk.fill_zero(&s.state)?;
            }
            Mixer::Attn(_, s) => {
                self.vk.fill_zero(&s.kc)?;
                self.vk.fill_zero(&s.vc)?;
            }
        }
        self.pos = 0;
        Ok(())
    }

    fn matvec(
        &self,
        rec: &mut Recorder,
        m: &MatF32,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), VkError> {
        let input = if let Some(mode) = m.round {
            d(
                &self.vk,
                rec,
                &self.pipes.round_act,
                &[Bind::all(x), Bind::all(&self.rounded)],
                &pc(&[m.cols as u32, mode, 0, 0]),
                [(m.cols as u32).div_ceil(64).max(1), 1, 1],
            )?;
            &self.rounded
        } else {
            x
        };
        d(
            &self.vk,
            rec,
            &self.pipes.mv32,
            &[Bind::all(&m.buf), Bind::all(input), Bind::all(y)],
            &pc(&[m.rows as u32, m.cols as u32, 1]),
            [m.rows as u32, 1, 1],
        )
    }

    fn upload_token(&self, x: &[f32]) -> Result<(), VkError> {
        self.vk.upload(&self.x, &f32s(x))?;
        if let Mixer::Attn(_, s) = &self.mixer {
            let cs = rope_pairs(
                self.n_rot,
                self.pos as u32,
                self.rope_base,
                self.rope_sections.as_ref(),
            );
            self.vk.upload(&s.cs, &f32s(&cs))?;
        }
        Ok(())
    }

    /// Records `rmsnorm(x, attn_norm) -> mixer -> x + mixed` into `self.residual`.
    fn record_mixer(&self, rec: &mut Recorder) -> Result<(), VkError> {
        let e = self.e;
        let eps = self.eps;
        rmsnorm(
            &self.vk,
            rec,
            &self.pipes.rmsnorm,
            &self.x,
            &self.attn_norm,
            &self.cur,
            e,
            1,
            eps,
        )?;
        match &self.mixer {
            Mixer::Delta(w, s) => {
                let (nv, nk, ck, cd) = (
                    self.n_v_heads,
                    self.n_k_heads,
                    self.conv_kernel,
                    self.conv_dim,
                );
                self.matvec(rec, &w.qkv, &self.cur, &s.qkv)?;
                self.matvec(rec, &w.gate, &self.cur, &s.z)?;
                self.matvec(rec, &w.alpha, &self.cur, &s.alpha)?;
                self.matvec(rec, &w.beta, &self.cur, &s.beta)?;
                let gates = self
                    .pipes
                    .delta_gates
                    .as_ref()
                    .ok_or_else(|| err("delta_gates pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    gates,
                    &[
                        Bind::all(&s.beta),
                        Bind::all(&s.alpha),
                        Bind::all(&w.dt_bias),
                        Bind::all(&w.a_gain),
                        Bind::all(&s.gb),
                    ],
                    &pc(&[nv as u32, 1]),
                    [(nv as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let conv = self
                    .pipes
                    .delta_conv
                    .as_ref()
                    .ok_or_else(|| err("delta_conv pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    conv,
                    &[
                        Bind::all(&s.hist),
                        Bind::all(&s.qkv),
                        Bind::all(&w.conv_w),
                        Bind::all(&s.conv_out),
                        Bind::all(&s.snap),
                    ],
                    &pc(&[cd as u32, ck as u32, 1, 0]),
                    [(cd as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let gdn = self
                    .pipes
                    .gdn_gate
                    .as_ref()
                    .ok_or_else(|| err("gdn_gate pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    gdn,
                    &[
                        Bind::all(&s.state),
                        Bind::all(&s.conv_out),
                        Bind::all(&s.gb),
                        Bind::all(&s.o),
                        Bind::all(&s.snap),
                        Bind::all(&s.z),
                        Bind::all(&w.norm),
                        Bind::all(&s.normed),
                    ],
                    &pc(&[nk as u32, nv as u32, 1, eps.to_bits(), 0]),
                    [nv as u32, 1, 1],
                )?;
                self.matvec(rec, &w.out, &s.normed, &self.mixed)?;
            }
            Mixer::Attn(w, s) => {
                let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
                let (qdim, kvdim) = (nh * hd, nkv * hd);
                self.matvec(rec, &w.q, &self.cur, &s.qfull)?;
                self.matvec(rec, &w.k, &self.cur, &s.kraw)?;
                self.matvec(rec, &w.v, &self.cur, &s.vraw)?;
                let split = self
                    .pipes
                    .attn_split
                    .as_ref()
                    .ok_or_else(|| err("attn_split pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    split,
                    &[Bind::all(&s.qfull), Bind::all(&s.qraw), Bind::all(&s.gate)],
                    &pc(&[nh as u32, hd as u32, 1]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                rmsnorm(
                    &self.vk,
                    rec,
                    &self.pipes.rmsnorm,
                    &s.qraw,
                    &w.q_norm,
                    &s.qn,
                    hd,
                    nh,
                    eps,
                )?;
                rmsnorm(
                    &self.vk,
                    rec,
                    &self.pipes.rmsnorm,
                    &s.kraw,
                    &w.k_norm,
                    &s.kn,
                    hd,
                    nkv,
                    eps,
                )?;
                let rope = self
                    .pipes
                    .rope
                    .as_ref()
                    .ok_or_else(|| err("rope_neox pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    rope,
                    &[Bind::all(&s.qn), Bind::all(&s.cs), Bind::all(&s.qrot)],
                    &pc(&[nh as u32, hd as u32, self.n_rot as u32, qdim as u32, 0, 1]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                d(
                    &self.vk,
                    rec,
                    rope,
                    &[Bind::all(&s.kn), Bind::all(&s.cs), Bind::all(&s.kc)],
                    &pc(&[
                        nkv as u32,
                        hd as u32,
                        self.n_rot as u32,
                        kvdim as u32,
                        self.pos as u32,
                        1,
                    ]),
                    [(kvdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let copy = self
                    .pipes
                    .copy_rows
                    .as_ref()
                    .ok_or_else(|| err("copy_rows pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    copy,
                    &[Bind::all(&s.vraw), Bind::all(&s.vc)],
                    &pc(&[kvdim as u32, kvdim as u32, self.pos as u32]),
                    [(kvdim as u32).div_ceil(256).max(1), 1, 1],
                )?;
                let attn = self
                    .pipes
                    .attention
                    .as_ref()
                    .ok_or_else(|| err("attention_prompt pipeline missing"))?;
                let scale = 1.0f32 / (hd as f32).sqrt();
                d(
                    &self.vk,
                    rec,
                    attn,
                    &[
                        Bind::all(&s.qrot),
                        Bind::all(&s.kc),
                        Bind::all(&s.vc),
                        Bind::all(&s.att),
                    ],
                    &pc(&[
                        nh as u32,
                        nkv as u32,
                        hd as u32,
                        self.pos as u32,
                        scale.to_bits(),
                        1,
                    ]),
                    [nh as u32, 1, 1],
                )?;
                let gate = self
                    .pipes
                    .sigmoid_gate
                    .as_ref()
                    .ok_or_else(|| err("sigmoid_gate pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    gate,
                    &[Bind::all(&s.att), Bind::all(&s.gate)],
                    &pc(&[qdim as u32]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                self.matvec(rec, &w.o, &s.att, &self.mixed)?;
            }
        }
        d(
            &self.vk,
            rec,
            &self.pipes.add,
            &[
                Bind::all(&self.x),
                Bind::all(&self.mixed),
                Bind::all(&self.residual),
            ],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn record_post_norm(&self, rec: &mut Recorder) -> Result<(), VkError> {
        rmsnorm(
            &self.vk,
            rec,
            &self.pipes.rmsnorm,
            &self.residual,
            &self.post_norm,
            &self.cur2,
            self.e,
            1,
            self.eps,
        )
    }

    fn silu_mul(&self, rec: &mut Recorder, n: usize) -> Result<(), VkError> {
        d(
            &self.vk,
            rec,
            &self.pipes.silu_mul,
            &[Bind::all(&self.g), Bind::all(&self.u), Bind::all(&self.act)],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn record_dense_ffn(&self, rec: &mut Recorder, w: &DenseW) -> Result<(), VkError> {
        self.matvec(rec, &w.gate, &self.cur2, &self.g)?;
        self.matvec(rec, &w.up, &self.cur2, &self.u)?;
        self.silu_mul(rec, self.n_ff)?;
        self.matvec(rec, &w.down, &self.act, &self.ffn_out)?;
        d(
            &self.vk,
            rec,
            &self.pipes.add,
            &[
                Bind::all(&self.residual),
                Bind::all(&self.ffn_out),
                Bind::all(&self.final_out),
            ],
            &pc(&[self.e as u32]),
            [(self.e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn record_moe_router(
        &self,
        rec: &mut Recorder,
        m: &MoeW,
        s: &MoeScratch,
    ) -> Result<(), VkError> {
        self.matvec(rec, &m.router, &self.cur2, &s.logits)?;
        let route = self
            .pipes
            .route
            .as_ref()
            .ok_or_else(|| err("route_fast pipeline missing"))?;
        d(
            &self.vk,
            rec,
            route,
            &[
                Bind::all(&s.logits),
                Bind::all(&s.probs),
                Bind::all(&s.ids),
                Bind::all(&s.wts),
            ],
            &pc(&[self.n_expert as u32, self.n_expert_used as u32, 1, 0]),
            [1, 1, 1],
        )
    }

    fn record_moe_experts(
        &self,
        rec: &mut Recorder,
        m: &MoeW,
        s: &MoeScratch,
        ids: &[usize],
    ) -> Result<(), VkError> {
        let e = self.e;
        let sh = self.max_ff;
        let ff = m.experts.first().map_or(0, |x| x.gate.rows);
        // shared expert: gate/up -> SwiGLU -> down; its scalar gate rides in `s.sg`.
        self.matvec(rec, &m.sh_gate, &self.cur2, &self.g)?;
        self.matvec(rec, &m.sh_up, &self.cur2, &self.u)?;
        self.silu_mul(rec, sh)?;
        self.matvec(rec, &m.sh_down, &self.act, &s.sh_out)?;
        self.matvec(rec, &m.sh_gate_inp, &self.cur2, &s.sg)?;
        for (slot, &id) in ids.iter().enumerate() {
            let ex = m
                .experts
                .get(id)
                .ok_or_else(|| err(format!("expert {id} outside {} experts", m.experts.len())))?;
            self.matvec(rec, &ex.gate, &self.cur2, &self.g)?;
            self.matvec(rec, &ex.up, &self.cur2, &self.u)?;
            self.silu_mul(rec, ff)?;
            self.matvec(rec, &ex.down, &self.act, &self.temp_down)?;
            self.vk.copy_range(
                rec,
                Bind::all(&self.temp_down),
                Bind::range(&s.down_all, (slot * e * 4) as u64, (e * 4) as u64),
                (e * 4) as u64,
            );
            self.vk.barrier(rec);
        }
        let combine = self
            .pipes
            .moe_combine
            .as_ref()
            .ok_or_else(|| err("moe_combine pipeline missing"))?;
        d(
            &self.vk,
            rec,
            combine,
            &[
                Bind::all(&s.zero),
                Bind::all(&s.down_all),
                Bind::all(&s.wts),
                Bind::all(&s.sh_out),
                Bind::all(&s.sg),
                Bind::all(&self.ffn_out),
            ],
            &pc(&[e as u32, ids.len() as u32, 1, 0]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )?;
        d(
            &self.vk,
            rec,
            &self.pipes.add,
            &[
                Bind::all(&self.residual),
                Bind::all(&self.ffn_out),
                Bind::all(&self.final_out),
            ],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// One token's mixer part: `rmsnorm(x, attn_norm) -> mixer -> x + mixed` (the CPU `attn_residual-{il}` trace).
    ///
    /// # Errors
    /// [`VkError`] for a wrong input length, a full context, or a device failure.
    pub(crate) fn forward_mixer(&mut self, x: &[f32]) -> Result<Vec<f32>, VkError> {
        if x.len() != self.e {
            return Err(err(format!(
                "input has {} values, expected {}",
                x.len(),
                self.e
            )));
        }
        if self.pos >= self.max_ctx {
            return Err(err(format!("context {} exceeded", self.max_ctx)));
        }
        self.upload_token(x)?;
        let mut rec = self.vk.record()?;
        let res = self.record_mixer(&mut rec);
        let done = res
            .and_then(|()| self.vk.finish(&rec))
            .and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        let raw = self.vk.download(&self.residual, 4 * self.e as u64)?;
        let out: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        self.pos += 1;
        Ok(out)
    }

    /// One token through the full layer (mixer + MoE or dense FFN), returning the CPU `l_out-{il}` value.
    ///
    /// # Errors
    /// [`VkError`] for a wrong input length, a full context, a bad route, or a device failure.
    pub(crate) fn forward(&mut self, x: &[f32]) -> Result<Vec<f32>, VkError> {
        if x.len() != self.e {
            return Err(err(format!(
                "input has {} values, expected {}",
                x.len(),
                self.e
            )));
        }
        if self.pos >= self.max_ctx {
            return Err(err(format!("context {} exceeded", self.max_ctx)));
        }
        self.upload_token(x)?;
        match &self.ffn {
            Ffn::Dense(w) => {
                let mut rec = self.vk.record()?;
                let res = self
                    .record_mixer(&mut rec)
                    .and_then(|()| self.record_post_norm(&mut rec))
                    .and_then(|()| self.record_dense_ffn(&mut rec, w))
                    .and_then(|()| self.vk.finish(&rec))
                    .and_then(|()| self.vk.submit(&rec));
                self.vk.free_recorder(rec);
                res?;
            }
            Ffn::Moe(m, s) => {
                let mut rec = self.vk.record()?;
                let res = self
                    .record_mixer(&mut rec)
                    .and_then(|()| self.record_post_norm(&mut rec))
                    .and_then(|()| self.record_moe_router(&mut rec, m, s))
                    .and_then(|()| self.vk.finish(&rec))
                    .and_then(|()| self.vk.submit(&rec));
                self.vk.free_recorder(rec);
                res?;
                let k = self.n_expert_used;
                let raw = self.vk.download(&s.ids, 4 * k as u64)?;
                let ids: Vec<usize> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c) as usize)
                    .collect();
                let mut rec = self.vk.record()?;
                let res = self
                    .record_moe_experts(&mut rec, m, s, &ids)
                    .and_then(|()| self.vk.finish(&rec))
                    .and_then(|()| self.vk.submit(&rec));
                self.vk.free_recorder(rec);
                res?;
            }
        }
        let raw = self.vk.download(&self.final_out, 4 * self.e as u64)?;
        let out: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        self.pos += 1;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_engine::model::Tracer;
    use strata_testkit::device::qwen4::Kinds4;
    use strata_testkit::device::qwen35::{Cfg35, set_of};

    fn config(attn_sections: bool) -> Cfg35 {
        let f32_kinds = Kinds4 {
            mix: strata_gguf::GgmlType::F32,
            exp_gu: strata_gguf::GgmlType::F32,
            exp_down: strata_gguf::GgmlType::F32,
            sh_gu: strata_gguf::GgmlType::F32,
            sh_down: strata_gguf::GgmlType::F32,
        };
        let mut c = Cfg35::base(0x51a7_0035, f32_kinds, strata_gguf::GgmlType::Bf16);
        c.state = 128;
        c.groups = 2;
        c.nv = 2;
        if attn_sections {
            c.sections = Some([8, 4, 4, 0]);
        }
        c
    }

    fn cpu_trace(model: &Qwen35Moe<'_>, il: usize, tokens: &[u32], prefix: &str) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        let key = format!("{prefix}-{il}");
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let mut x = model.embed(tok, None).unwrap();
            let mut got = None;
            {
                let mut tr = |name: &str, data: &[f32]| {
                    if name == key {
                        got = Some(data.to_vec());
                    }
                };
                model
                    .forward_layers(
                        &mut st,
                        &mut x,
                        il..il + 1,
                        Some(&mut tr as &mut dyn Tracer),
                    )
                    .unwrap();
            }
            out.push(got.unwrap_or_else(|| panic!("the CPU trace has {key}")));
            model.advance(&mut st);
        }
        out
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(y.abs()).max(1.0))
        })
    }

    fn check_layer(cfg: &Cfg35, il: usize) -> f64 {
        let set = set_of(cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3];
        let want = cpu_trace(&model, il, &tokens, "attn_residual");
        let inputs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| model.embed(t, None).unwrap())
            .collect();
        let mut layer = Qwen35Layer::load(&set, il, 16).unwrap();
        assert_eq!(layer.positions(), 0);
        let mut worst_rel = 0f64;
        for (x, w) in inputs.iter().zip(&want) {
            let got = layer.forward_mixer(x).unwrap();
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(layer.positions(), tokens.len());
        // resetting forgets the state: the first token again has the first token's result.
        layer.reset().unwrap();
        let again = layer.forward_mixer(&inputs[0]).unwrap();
        assert!(worst(&again, &want[0]) <= worst_rel + 1e-7);
        worst_rel
    }

    fn check_layer_full(cfg: &Cfg35, il: usize) -> f64 {
        let set = set_of(cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3];
        let want = cpu_trace(&model, il, &tokens, "l_out");
        let inputs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| model.embed(t, None).unwrap())
            .collect();
        let mut layer = Qwen35Layer::load(&set, il, 16).unwrap();
        let mut worst_rel = 0f64;
        for (x, w) in inputs.iter().zip(&want) {
            let got = layer.forward(x).unwrap();
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(layer.positions(), tokens.len());
        layer.reset().unwrap();
        let again = layer.forward(&inputs[0]).unwrap();
        assert!(worst(&again, &want[0]) <= worst_rel + 1e-7);
        worst_rel
    }

    #[test]
    fn synthetic_qwen35_moe_layer_matches_cpu() {
        for il in [0usize, 1] {
            let cfg = config(il == 1);
            let worst = check_layer_full(&cfg, il);
            eprintln!("qwen35 moe layer {il} worst rel {worst:e}");
            assert!(
                worst < 2e-4,
                "MoE layer {il} worst relative error {worst:e}"
            );
        }
    }

    #[test]
    fn synthetic_qwen35_dense_ffn_matches_cpu() {
        let mut cfg = config(false);
        cfg.dense = true;
        let worst = check_layer_full(&cfg, 0);
        eprintln!("qwen35 dense layer worst rel {worst:e}");
        assert!(worst < 2e-4, "dense FFN worst relative error {worst:e}");
    }

    #[test]
    fn qwen35_mixer_refuses_a_quantised_projection_in_v1() {
        let mut cfg = config(false);
        cfg.kinds.mix = strata_gguf::GgmlType::Q8_0;
        let set = set_of(&cfg);
        let err = Qwen35Layer::load(&set, 0, 16)
            .err()
            .expect("V1 has F32/F16/BF16 projections only")
            .to_string();
        assert!(
            err.contains("blk.0.attn_qkv.weight") && err.contains("V1"),
            "{err}"
        );
    }

    #[test]
    fn qwen35_layer_refuses_a_bad_router_or_quantised_expert_in_v2() {
        let mut cfg = config(false);
        cfg.router = strata_gguf::GgmlType::F16;
        let set = set_of(&cfg);
        let err = Qwen35Layer::load(&set, 0, 16)
            .err()
            .expect("F16 router refused")
            .to_string();
        assert!(
            err.contains("blk.0.ffn_gate_inp.weight")
                && err.contains("F32 router")
                && err.contains("F16"),
            "{err}"
        );
        let mut cfg = config(false);
        cfg.kinds.exp_gu = strata_gguf::GgmlType::Q8_0;
        let set = set_of(&cfg);
        let err = Qwen35Layer::load(&set, 0, 16)
            .err()
            .expect("quantised expert refused in V2")
            .to_string();
        assert!(
            err.contains("blk.0.ffn_gate_exps.weight") && err.contains("F32/F16/BF16"),
            "{err}"
        );
    }

    #[test]
    fn synthetic_qwen35_delta_mixer_matches_cpu() {
        let cfg = config(false);
        let worst = check_layer(&cfg, 0);
        eprintln!("qwen35 delta mixer worst rel {worst:e}");
        assert!(worst < 2e-4, "delta mixer worst relative error {worst:e}");
    }

    #[test]
    fn synthetic_qwen35_attention_mixer_matches_cpu() {
        let cfg = config(true);
        let worst = check_layer(&cfg, 1);
        eprintln!("qwen35 attention mixer worst rel {worst:e}");
        assert!(
            worst < 2e-4,
            "attention mixer worst relative error {worst:e}"
        );
    }
}
