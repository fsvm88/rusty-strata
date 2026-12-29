//! `qwen35moe` on the native Vulkan layer (queue item 3, V1): one mixer layer (RMS norm of the residual, gated
//! delta-net with SiLU output gate, or gated full attention with Q/K norm, IMRoPE and output gate, then the plain
//! residual add). The FFN, embedding/head, chunk prefill, slots and MTP are later slices; this module exposes the
//! mixer layer to its parity tests and will become the engine's layer type.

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

/// One `qwen35moe` layer's norm + mixer + residual on the device (V1). The FFN is not part of this slice.
pub(crate) struct Qwen35MixerLayer<'a> {
    attn_norm: Buffer,
    mixer: Mixer,
    pipes: Pipes,
    x: Buffer,
    cur: Buffer,
    mixed: Buffer,
    residual: Buffer,
    rounded: Buffer,
    e: usize,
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

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: Q35Role,
) -> Result<MatF32, VkError> {
    let p = q35_prep_rows(set, name, cols, rows, 0, None, role)?;
    let PreparedKind::F32 = p.kind else {
        return Err(err(format!(
            "{name}: V1 mixer supports F32/F16/BF16 projections only (prepared a quantised weight)"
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

impl<'a> Qwen35MixerLayer<'a> {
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
        };
        let attn_norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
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
            rounded,
            vk,
            attn_norm,
            mixer,
            pipes,
            e,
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

    /// One token: `x` is the residual stream entering the layer; returns the residual after the mixer
    /// (`rmsnorm(x, attn_norm) -> mixer -> x + mixed`), which is the CPU engine's `attn_residual-{il}` trace.
    ///
    /// # Errors
    /// [`VkError`] for a wrong input length, a full context, or a device failure.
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
        let e = self.e;
        let eps = self.eps;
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
        let mut rec = self.vk.record()?;
        let vk = &self.vk;
        rmsnorm(
            vk,
            &mut rec,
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
                self.matvec(&mut rec, &w.qkv, &self.cur, &s.qkv)?;
                self.matvec(&mut rec, &w.gate, &self.cur, &s.z)?;
                self.matvec(&mut rec, &w.alpha, &self.cur, &s.alpha)?;
                self.matvec(&mut rec, &w.beta, &self.cur, &s.beta)?;
                let gates = self
                    .pipes
                    .delta_gates
                    .as_ref()
                    .ok_or_else(|| err("delta_gates pipeline missing"))?;
                d(
                    vk,
                    &mut rec,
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
                    vk,
                    &mut rec,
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
                    vk,
                    &mut rec,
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
                self.matvec(&mut rec, &w.out, &s.normed, &self.mixed)?;
            }
            Mixer::Attn(w, s) => {
                let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
                let (qdim, kvdim) = (nh * hd, nkv * hd);
                self.matvec(&mut rec, &w.q, &self.cur, &s.qfull)?;
                self.matvec(&mut rec, &w.k, &self.cur, &s.kraw)?;
                self.matvec(&mut rec, &w.v, &self.cur, &s.vraw)?;
                let split = self
                    .pipes
                    .attn_split
                    .as_ref()
                    .ok_or_else(|| err("attn_split pipeline missing"))?;
                d(
                    vk,
                    &mut rec,
                    split,
                    &[Bind::all(&s.qfull), Bind::all(&s.qraw), Bind::all(&s.gate)],
                    &pc(&[nh as u32, hd as u32, 1]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                rmsnorm(
                    vk,
                    &mut rec,
                    &self.pipes.rmsnorm,
                    &s.qraw,
                    &w.q_norm,
                    &s.qn,
                    hd,
                    nh,
                    eps,
                )?;
                rmsnorm(
                    vk,
                    &mut rec,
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
                    vk,
                    &mut rec,
                    rope,
                    &[Bind::all(&s.qn), Bind::all(&s.cs), Bind::all(&s.qrot)],
                    &pc(&[nh as u32, hd as u32, self.n_rot as u32, qdim as u32, 0, 1]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                d(
                    vk,
                    &mut rec,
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
                    vk,
                    &mut rec,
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
                    vk,
                    &mut rec,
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
                    vk,
                    &mut rec,
                    gate,
                    &[Bind::all(&s.att), Bind::all(&s.gate)],
                    &pc(&[qdim as u32]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                self.matvec(&mut rec, &w.o, &s.att, &self.mixed)?;
            }
        }
        d(
            vk,
            &mut rec,
            &self.pipes.add,
            &[
                Bind::all(&self.x),
                Bind::all(&self.mixed),
                Bind::all(&self.residual),
            ],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )?;
        vk.finish(&rec)?;
        vk.submit(&rec)?;
        vk.free_recorder(rec);
        let raw = vk.download(&self.residual, 4 * e as u64)?;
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

    fn cpu_residual(model: &Qwen35Moe<'_>, il: usize, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        let key = format!("attn_residual-{il}");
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
            out.push(got.expect("the CPU trace has attn_residual"));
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
        let want = cpu_residual(&model, il, &tokens);
        let inputs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| model.embed(t, None).unwrap())
            .collect();
        let mut layer = Qwen35MixerLayer::load(&set, il, 16).unwrap();
        assert_eq!(layer.positions(), 0);
        let mut worst_rel = 0f64;
        for (x, w) in inputs.iter().zip(&want) {
            let got = layer.forward(x).unwrap();
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(layer.positions(), tokens.len());
        // resetting forgets the state: the first token again has the first token's result.
        layer.reset().unwrap();
        let again = layer.forward(&inputs[0]).unwrap();
        assert!(worst(&again, &want[0]) <= worst_rel + 1e-7);
        worst_rel
    }

    #[test]
    fn qwen35_mixer_refuses_a_quantised_projection_in_v1() {
        let mut cfg = config(false);
        cfg.kinds.mix = strata_gguf::GgmlType::Q8_0;
        let set = set_of(&cfg);
        let err = Qwen35MixerLayer::load(&set, 0, 16)
            .err()
            .expect("V1 has F32/F16/BF16 projections only")
            .to_string();
        assert!(
            err.contains("blk.0.attn_qkv.weight") && err.contains("V1"),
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
