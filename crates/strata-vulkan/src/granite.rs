//! `granitehybrid` on the native Vulkan layer (queue item 15): Mamba2 or grouped-query attention mixer layers, each
//! followed by a dense SwiGLU or softmax-routed SwiGLU MoE FFN with an optional shared expert, with Granite's embedding,
//! residual and logit scales. Mamba2 reuses the `nemotron` rust-gpu kernels (conv, selective scan, group norm); attention
//! uses optional interleaved RoPE via `rope::rope_norm` with `rope_pair_cos_sin` tables, the shared sink attention kernel
//! with `-inf` sink and the model's attention scale; routing uses one-thread `lfm2::route_lfm2` in softmax mode with a
//! zero selection bias, renormalised weights, the expert scale applied to the routed output, and an optional SwiGLU
//! shared expert. One token at a time for now; slots use the CPU engine's `granitehybrid` kind
//! (`Slot::encode_granitehybrid`). Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 repack and Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL.

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::mamba2::Mamba2Shape;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::rope::{RopeScaling, rope_pair_cos_sin};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::qwen35::{
    ActScratch, Dev, Mat, Pipes, bytes_f32, d, err, f32s, matvec_rows, pc, rmsnorm, silu_mul_flat,
    vec_f32, zero,
};
use crate::weights::{PreparedKind, WKind, prep_rows};
use crate::{Bind, Buffer, Recorder, VkError, Vulkan};

fn allowed_granite(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q5_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
    )
}

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
) -> Result<Mat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?;
    if !allowed_granite(info.ty) {
        return Err(err(format!(
            "{name}: {:?} is not supported as a matrix weight for granitehybrid on Vulkan",
            info.ty
        )));
    }
    let p = prep_rows(set, name, cols, rows, 0, expert)?;
    let kind = match p.kind {
        PreparedKind::F32 => {
            if p.bytes.len() != rows * cols * 4 {
                return Err(err(format!(
                    "{name}: prepared {} bytes, expected {}",
                    p.bytes.len(),
                    rows * cols * 4
                )));
            }
            WKind::F32
        }
        PreparedKind::Q8_0 => WKind::Q8_0,
        PreparedKind::Quant(k) => WKind::Quant(k),
    };
    if p.bytes.is_empty() {
        return Err(err(format!("{name}: prepared no bytes")));
    }
    let buf = vk.buffer(p.bytes.len() as u64)?;
    vk.upload(&buf, &p.bytes)?;
    Ok(Mat {
        buf,
        rows,
        cols,
        kind,
        round: p.round,
    })
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Mat, VkError> {
    load_mat_ex(vk, set, name, cols, rows, None)
}

struct MambaW {
    ssm_in: Mat,
    conv_w: Buffer,
    conv_b: Option<Buffer>,
    dt_b: Buffer,
    a: Buffer,
    d: Buffer,
    norm: Option<Buffer>,
    out: Mat,
    conv_state: Buffer,
    s_state: Buffer,
}

struct AttnW {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    kc: Buffer,
    vc: Buffer,
}

struct DenseW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct ExpertW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct MoeW {
    router: Mat,
    experts: Vec<ExpertW>,
    shared: Option<DenseW>,
}

#[allow(clippy::large_enum_variant)]
enum GrMixer {
    Mamba(Box<MambaW>),
    Attn(AttnW),
}

#[allow(clippy::large_enum_variant)]
enum GrFfn {
    Dense(DenseW),
    Moe(Box<MoeW>),
}

struct GrLayer {
    attn_norm: Buffer,
    mixer: GrMixer,
    ffn_norm: Buffer,
    ffn: GrFfn,
}

struct Work {
    x: Buffer,
    next: Buffer,
    out: Buffer,
    norm: Buffer,
    residual: Buffer,
    combined: Buffer,
    zxbcdt: Buffer,
    conv_out: Buffer,
    y: Buffer,
    yn: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qrot: Buffer,
    att: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    router_logits: Buffer,
    probs: Buffer,
    route_ids: Buffer,
    wts: Buffer,
    down_all: Buffer,
    zero: Buffer,
}

impl Work {
    #[allow(
        clippy::too_many_arguments,
        reason = "the work buffers are sized from the model's dimensions in one place"
    )]
    fn new(
        vk: &Vulkan,
        e: usize,
        qdim: usize,
        kvdim: usize,
        max_ff: usize,
        shape: &Mamba2Shape,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer((4 * n.max(1)) as u64) };
        let max_zero = e.max(shape.conv_dim()).max(ne);
        Ok(Self {
            x: b(e)?,
            next: b(e)?,
            out: b(e)?,
            norm: b(e)?,
            residual: b(e)?,
            combined: b(e)?,
            zxbcdt: b(shape.in_proj_dim())?,
            conv_out: b(shape.conv_dim())?,
            y: b(shape.d_inner)?,
            yn: b(shape.d_inner)?,
            qraw: b(qdim)?,
            kraw: b(kvdim)?,
            vraw: b(kvdim)?,
            qrot: b(qdim)?,
            att: b(qdim)?,
            g: b(max_ff)?,
            u: b(max_ff)?,
            act: b(max_ff)?,
            ffn: b(e)?,
            tmp: b(e)?,
            router_logits: b(ne)?,
            probs: b(ne)?,
            route_ids: b(k.max(1))?,
            wts: b(k.max(1))?,
            down_all: b(k.max(1) * e)?,
            zero: zero(vk, (4 * max_zero) as u64)?,
        })
    }
}

/// A loaded `granitehybrid` model on one native Vulkan device (queue item 15).
pub struct GraniteVk<'a> {
    model: GraniteHybrid<'a>,
    id: String,
    shape: Mamba2Shape,
    rope_scaling: RopeScaling,
    layers: Vec<GrLayer>,
    pipes: Pipes,
    scratch: ActScratch,
    work: Work,
    cs: Buffer,
    neg_sinks: Buffer,
    output_norm: Buffer,
    output: Mat,
    head_normed: Buffer,
    head_scratch: ActScratch,
    logits: Buffer,
    max_ctx: usize,
    pos: usize,
    /// Declared last: buffers and pipelines above free themselves on drop and need the device alive.
    vk: Vulkan,
}

impl<'a> GraniteVk<'a> {
    /// Loads a `granitehybrid` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported weight kind, a head width above 256, a router outside the kernel's range, or a
    /// shader/device allocation failure.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let model = GraniteHybrid::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        let shape = model.mamba_shape();
        if hp.head_dim > 256 {
            return Err(err(format!(
                "granitehybrid head width {} exceeds the 256 the attention kernel holds",
                hp.head_dim
            )));
        }
        if hp.n_expert > 0 && (hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8) {
            return Err(err(format!(
                "the granite router kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let nh = hp.n_head;
        let nkv = hp.n_head_kv;
        let hd = hp.head_dim;
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let moe = hp.n_expert > 0;
        let pipes = Pipes::load(&vk, false, true, moe, e)?;
        let n_ff = hp.n_ff;
        let shared_ff = hp.n_ff_shexp;
        let max_ff = n_ff.max(shared_ff).max(1);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
            let mixer = if model.is_mamba(il) {
                let cd = shape.conv_dim();
                let conv_w = vec_f32(&vk, set, &t("ssm_conv1d.weight"), cd * shape.d_conv)?;
                let conv_b = if set.tensor_info(&t("ssm_conv1d.bias")).is_some() {
                    Some(vec_f32(&vk, set, &t("ssm_conv1d.bias"), cd)?)
                } else {
                    None
                };
                let dt_b = vec_f32(&vk, set, &t("ssm_dt.bias"), shape.n_head)?;
                let a = vec_f32(&vk, set, &t("ssm_a"), shape.n_head)?;
                let d = vec_f32(&vk, set, &t("ssm_d"), shape.n_head)?;
                let norm_w = if set.tensor_info(&t("ssm_norm.weight")).is_some() {
                    Some(vec_f32(&vk, set, &t("ssm_norm.weight"), shape.d_inner)?)
                } else {
                    None
                };
                GrMixer::Mamba(Box::new(MambaW {
                    ssm_in: load_mat(&vk, set, &t("ssm_in.weight"), e, shape.in_proj_dim())?,
                    conv_w,
                    conv_b,
                    dt_b,
                    a,
                    d,
                    norm: norm_w,
                    out: load_mat(&vk, set, &t("ssm_out.weight"), shape.d_inner, e)?,
                    conv_state: zero(&vk, (4 * shape.window_len()) as u64)?,
                    s_state: zero(&vk, (4 * shape.state_len()) as u64)?,
                }))
            } else {
                GrMixer::Attn(AttnW {
                    q: load_mat(&vk, set, &t("attn_q.weight"), e, qdim)?,
                    k: load_mat(&vk, set, &t("attn_k.weight"), e, kvdim)?,
                    v: load_mat(&vk, set, &t("attn_v.weight"), e, kvdim)?,
                    o: load_mat(&vk, set, &t("attn_output.weight"), qdim, e)?,
                    kc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                    vc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                })
            };
            let ffn_norm = vec_f32(&vk, set, &t("ffn_norm.weight"), e)?;
            let ffn = if moe {
                let ne = hp.n_expert;
                let mut experts = Vec::with_capacity(ne);
                for ex in 0..ne {
                    experts.push(ExpertW {
                        gate: load_mat_ex(
                            &vk,
                            set,
                            &t("ffn_gate_exps.weight"),
                            e,
                            n_ff,
                            Some((ex, ne)),
                        )?,
                        up: load_mat_ex(
                            &vk,
                            set,
                            &t("ffn_up_exps.weight"),
                            e,
                            n_ff,
                            Some((ex, ne)),
                        )?,
                        down: load_mat_ex(
                            &vk,
                            set,
                            &t("ffn_down_exps.weight"),
                            n_ff,
                            e,
                            Some((ex, ne)),
                        )?,
                    });
                }
                let shared = if shared_ff > 0 {
                    Some(DenseW {
                        gate: load_mat(&vk, set, &t("ffn_gate_shexp.weight"), e, shared_ff)?,
                        up: load_mat(&vk, set, &t("ffn_up_shexp.weight"), e, shared_ff)?,
                        down: load_mat(&vk, set, &t("ffn_down_shexp.weight"), shared_ff, e)?,
                    })
                } else {
                    None
                };
                GrFfn::Moe(Box::new(MoeW {
                    router: load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, ne)?,
                    experts,
                    shared,
                }))
            } else {
                GrFfn::Dense(DenseW {
                    gate: load_mat(&vk, set, &t("ffn_gate.weight"), e, n_ff)?,
                    up: load_mat(&vk, set, &t("ffn_up.weight"), e, n_ff)?,
                    down: load_mat(&vk, set, &t("ffn_down.weight"), n_ff, e)?,
                })
            };
            layers.push(GrLayer {
                attn_norm,
                mixer,
                ffn_norm,
                ffn,
            });
        }
        let max_cols = e
            .max(qdim)
            .max(kvdim)
            .max(max_ff)
            .max(shape.in_proj_dim())
            .max(shape.conv_dim())
            .max(shape.d_inner);
        let scratch = ActScratch::new(&vk, max_cols, 1)?;
        let work = Work::new(
            &vk,
            e,
            qdim,
            kvdim,
            max_ff,
            &shape,
            hp.n_expert,
            hp.n_expert_used.max(1),
        )?;
        let cs = zero(&vk, (4 * hp.n_rot.max(1)) as u64)?;
        let neg_sinks = if nh > 0 {
            let b = vk.buffer((4 * nh) as u64)?;
            vk.upload(&b, &f32s(&vec![f32::NEG_INFINITY; nh]))?;
            b
        } else {
            zero(&vk, 4)?
        };
        let output_norm = vec_f32(&vk, set, "output_norm.weight", e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab)?;
        let head_normed = zero(&vk, (4 * e) as u64)?;
        let head_scratch = ActScratch::new(&vk, e, 1)?;
        let logits = zero(&vk, (4 * hp.n_vocab) as u64)?;
        let id = set.model_id().to_string();
        let rope_scaling = model.rope_scaling();
        Ok(Self {
            model,
            id,
            shape,
            rope_scaling,
            layers,
            pipes,
            scratch,
            work,
            cs,
            neg_sinks,
            output_norm,
            output,
            head_normed,
            head_scratch,
            logits,
            max_ctx,
            pos: 0,
            vk,
        })
    }

    /// Tokens already run in the current sequence.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    /// The model fingerprint stored in slot files.
    #[must_use]
    pub fn model_id(&self) -> String {
        self.id.clone()
    }

    /// Vocabulary rows of the model head.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.model.hp.n_vocab
    }

    /// Number of transformer layers.
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// Routed experts per MoE layer (`0` for a dense model).
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes (sequential token loop for now).
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        1
    }

    /// Device bytes of the sequence state: attention f32 KV at the current position plus fixed Mamba2 states.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let mut total = 0usize;
        for layer in &self.layers {
            match &layer.mixer {
                GrMixer::Attn(_) => total += self.pos * width * 2 * 4,
                GrMixer::Mamba(_) => {
                    total += (self.shape.window_len() + self.shape.state_len()) * 4;
                }
            }
        }
        total
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let rec = (self.shape.window_len() + self.shape.state_len()) * 4;
        let mut total = 1024 + self.pos * 4;
        for layer in &self.layers {
            match &layer.mixer {
                GrMixer::Attn(_) => total += 8 * self.pos * width,
                GrMixer::Mamba(_) => total += 8 * rec,
            }
        }
        total
    }

    /// Starts a new sequence: clears every attention cache and Mamba2 state.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        for layer in &self.layers {
            match &layer.mixer {
                GrMixer::Attn(a) => {
                    self.vk.fill_zero(&a.kc)?;
                    self.vk.fill_zero(&a.vc)?;
                }
                GrMixer::Mamba(m) => {
                    self.vk.fill_zero(&m.conv_state)?;
                    self.vk.fill_zero(&m.s_state)?;
                }
            }
        }
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        if tokens.is_empty() {
            return Err(err("no tokens"));
        }
        let n_vocab = self.model.hp.n_vocab;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(err(format!(
                "token {t} outside the vocabulary of {n_vocab}"
            )));
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {} cells",
                self.pos,
                tokens.len(),
                self.max_ctx
            )));
        }
        Ok(())
    }

    fn mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: Bind<'_>,
    ) -> Result<(), VkError> {
        matvec_rows(dev, &self.scratch, rec, m, Bind::all(x), y, 1)
    }

    fn add(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
    ) -> Result<(), VkError> {
        let e = self.model.hp.n_embd;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[Bind::all(a), Bind::all(b), Bind::all(out)],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn scale(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        out: &Buffer,
        n: usize,
        sc: f32,
    ) -> Result<(), VkError> {
        let pipe = dev
            .pipes
            .scale
            .as_ref()
            .ok_or_else(|| err("granite scale pipeline missing"))?;
        d(
            dev.vk,
            rec,
            pipe,
            &[Bind::all(out)],
            &pc(&[n as u32, sc.to_bits()]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn submit(&self, rec: &mut Recorder) -> Result<(), VkError> {
        self.vk.finish(rec).and_then(|()| self.vk.submit(rec))
    }

    fn mamba_step(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &MambaW,
        eps: f32,
    ) -> Result<(), VkError> {
        let sh = self.shape;
        let (di, cd, ds, nh, ng) = (sh.d_inner, sh.conv_dim(), sh.d_state, sh.n_head, sh.n_group);
        let conv = dev
            .pipes
            .mamba2_conv
            .as_ref()
            .ok_or_else(|| err("granite mamba2_conv pipeline missing"))?;
        let cb = m.conv_b.as_ref().unwrap_or(&self.work.zero);
        d(
            dev.vk,
            rec,
            conv,
            &[
                Bind::all(&self.work.zxbcdt),
                Bind::all(&m.conv_w),
                Bind::all(cb),
                Bind::all(&m.conv_state),
                Bind::all(&self.work.conv_out),
            ],
            &pc(&[di as u32, cd as u32, sh.d_conv as u32]),
            [(cd as u32).div_ceil(64).max(1), 1, 1],
        )?;
        let scan = dev
            .pipes
            .mamba2_scan
            .as_ref()
            .ok_or_else(|| err("granite mamba2_scan pipeline missing"))?;
        d(
            dev.vk,
            rec,
            scan,
            &[
                Bind::all(&self.work.zxbcdt),
                Bind::all(&self.work.conv_out),
                Bind::all(&m.dt_b),
                Bind::all(&m.a),
                Bind::all(&m.d),
                Bind::all(&m.s_state),
                Bind::all(&self.work.y),
            ],
            &pc(&[di as u32, cd as u32, ds as u32, nh as u32, ng as u32]),
            [(di as u32).div_ceil(64).max(1), 1, 1],
        )?;
        let ybuf = if let Some(nw) = &m.norm {
            let g = dev
                .pipes
                .group_rms_norm
                .as_ref()
                .ok_or_else(|| err("granite group_rms_norm pipeline missing"))?;
            d(
                dev.vk,
                rec,
                g,
                &[
                    Bind::all(&self.work.y),
                    Bind::all(nw),
                    Bind::all(&self.work.yn),
                ],
                &pc(&[(di / ng) as u32, ng as u32, eps.to_bits()]),
                [ng as u32, 1, 1],
            )?;
            &self.work.yn
        } else {
            &self.work.y
        };
        self.mv(dev, rec, &m.out, ybuf, Bind::all(&self.work.out))
    }

    fn attn_step(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        a: &AttnW,
        pos: usize,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        self.mv(dev, rec, &a.q, &self.work.norm, Bind::all(&self.work.qraw))?;
        self.mv(dev, rec, &a.k, &self.work.norm, Bind::all(&self.work.kraw))?;
        self.mv(dev, rec, &a.v, &self.work.norm, Bind::all(&self.work.vraw))?;
        let qsrc = if hp.rope {
            let rope = dev
                .pipes
                .rope_norm
                .as_ref()
                .ok_or_else(|| err("rope_norm pipeline missing"))?;
            d(
                dev.vk,
                rec,
                rope,
                &[
                    Bind::all(&self.work.qraw),
                    Bind::all(&self.cs),
                    Bind::all(&self.work.qrot),
                ],
                &pc(&[nh as u32, hd as u32, hp.n_rot as u32, qdim as u32, 0, 1]),
                [(qdim as u32).div_ceil(64).max(1), 1, 1],
            )?;
            d(
                dev.vk,
                rec,
                rope,
                &[
                    Bind::all(&self.work.kraw),
                    Bind::all(&self.cs),
                    Bind::all(&a.kc),
                ],
                &pc(&[
                    nkv as u32,
                    hd as u32,
                    hp.n_rot as u32,
                    kvdim as u32,
                    pos as u32,
                    1,
                ]),
                [(kvdim as u32).div_ceil(64).max(1), 1, 1],
            )?;
            &self.work.qrot
        } else {
            let copy = dev
                .pipes
                .copy_rows
                .as_ref()
                .ok_or_else(|| err("copy_rows pipeline missing"))?;
            d(
                dev.vk,
                rec,
                copy,
                &[Bind::all(&self.work.kraw), Bind::all(&a.kc)],
                &pc(&[kvdim as u32, kvdim as u32, pos as u32]),
                [(kvdim as u32).div_ceil(256).max(1), 1, 1],
            )?;
            &self.work.qraw
        };
        let copy = dev
            .pipes
            .copy_rows
            .as_ref()
            .ok_or_else(|| err("copy_rows pipeline missing"))?;
        d(
            dev.vk,
            rec,
            copy,
            &[Bind::all(&self.work.vraw), Bind::all(&a.vc)],
            &pc(&[kvdim as u32, kvdim as u32, pos as u32]),
            [(kvdim as u32).div_ceil(256).max(1), 1, 1],
        )?;
        let scale = if hp.attention_scale == 0.0 {
            1.0f32 / (hd as f32).sqrt()
        } else {
            hp.attention_scale
        };
        let attn_pipe = dev
            .pipes
            .gptoss_attention
            .as_ref()
            .ok_or_else(|| err("granite attention pipeline missing"))?;
        d(
            dev.vk,
            rec,
            attn_pipe,
            &[
                Bind::all(qsrc),
                Bind::all(&a.kc),
                Bind::all(&a.vc),
                Bind::all(&self.work.att),
                Bind::all(&self.neg_sinks),
            ],
            &pc(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                pos as u32,
                scale.to_bits(),
                1,
                0,
            ]),
            [nh as u32, 1, 1],
        )?;
        self.mv(dev, rec, &a.o, &self.work.att, Bind::all(&self.work.out))
    }

    fn swiglu(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        d: &DenseW,
        input: &Buffer,
        out: &Buffer,
        width: usize,
    ) -> Result<(), VkError> {
        self.mv(dev, rec, &d.gate, input, Bind::all(&self.work.g))?;
        self.mv(dev, rec, &d.up, input, Bind::all(&self.work.u))?;
        silu_mul_flat(dev, rec, &self.work.g, &self.work.u, &self.work.act, width)?;
        self.mv(dev, rec, &d.down, &self.work.act, Bind::all(out))
    }

    fn layer_forward(&mut self, il: usize, pos: usize) -> Result<(), VkError> {
        let hp = self.model.hp.clone();
        let e = hp.n_embd;
        let eps = hp.eps;
        let rs = hp.residual_scale;
        let is_moe = matches!(self.layers[il].ffn, GrFfn::Moe(_));
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let mut rec = self.vk.record()?;
        let res = (|| -> Result<(), VkError> {
            let layer = &self.layers[il];
            rmsnorm(
                dev.vk,
                &mut rec,
                &dev.pipes.rmsnorm,
                &self.work.x,
                &layer.attn_norm,
                &self.work.norm,
                e,
                1,
                eps,
            )?;
            match &layer.mixer {
                GrMixer::Mamba(m) => {
                    self.mv(
                        &dev,
                        &mut rec,
                        &m.ssm_in,
                        &self.work.norm,
                        Bind::all(&self.work.zxbcdt),
                    )?;
                    self.mamba_step(&dev, &mut rec, m, eps)?;
                }
                GrMixer::Attn(a) => self.attn_step(&dev, &mut rec, a, pos)?,
            }
            if rs != 0.0 {
                self.scale(&dev, &mut rec, &self.work.out, e, rs)?;
            }
            self.add(
                &dev,
                &mut rec,
                &self.work.out,
                &self.work.x,
                &self.work.residual,
            )?;
            rmsnorm(
                dev.vk,
                &mut rec,
                &dev.pipes.rmsnorm,
                &self.work.residual,
                &layer.ffn_norm,
                &self.work.norm,
                e,
                1,
                eps,
            )?;
            match &layer.ffn {
                GrFfn::Dense(d) => {
                    self.swiglu(&dev, &mut rec, d, &self.work.norm, &self.work.ffn, hp.n_ff)?;
                    if rs != 0.0 {
                        self.scale(&dev, &mut rec, &self.work.ffn, e, rs)?;
                    }
                    self.add(
                        &dev,
                        &mut rec,
                        &self.work.ffn,
                        &self.work.residual,
                        &self.work.next,
                    )?;
                }
                GrFfn::Moe(m) => {
                    self.mv(
                        &dev,
                        &mut rec,
                        &m.router,
                        &self.work.norm,
                        Bind::all(&self.work.router_logits),
                    )?;
                    let route = dev
                        .pipes
                        .route_lfm2
                        .as_ref()
                        .ok_or_else(|| err("route_lfm2 pipeline missing"))?;
                    d(
                        dev.vk,
                        &mut rec,
                        route,
                        &[
                            Bind::all(&self.work.router_logits),
                            Bind::all(&self.work.zero),
                            Bind::all(&self.work.probs),
                            Bind::all(&self.work.route_ids),
                            Bind::all(&self.work.wts),
                        ],
                        &pc(&[hp.n_expert as u32, hp.n_expert_used as u32, 1, 0, 0]),
                        [1, 1, 1],
                    )?;
                }
            }
            Ok(())
        })();
        let sub = res.and_then(|()| self.submit(&mut rec));
        self.vk.free_recorder(rec);
        sub?;
        if !is_moe {
            return Ok(());
        }
        let m = match &self.layers[il].ffn {
            GrFfn::Moe(m) => m,
            _ => return Ok(()),
        };
        let k = hp.n_expert_used;
        let raw = self.vk.download(&self.work.route_ids, (4 * k) as u64)?;
        let ids: Vec<usize> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as usize)
            .collect();
        for &id in &ids {
            if id >= m.experts.len() {
                return Err(err(format!(
                    "granitehybrid router selected expert {id} outside {} experts",
                    m.experts.len()
                )));
            }
        }
        let nff = hp.n_ff;
        let shared_ff = hp.n_ff_shexp;
        let scale_here = hp.expert_weights_scale;
        let mut rec = self.vk.record()?;
        let res = (|| -> Result<(), VkError> {
            let layer = &self.layers[il];
            let GrFfn::Moe(m) = &layer.ffn else {
                return Ok(());
            };
            for (slot, &id) in ids.iter().enumerate() {
                let ex = &m.experts[id];
                self.mv(
                    &dev,
                    &mut rec,
                    &ex.gate,
                    &self.work.norm,
                    Bind::all(&self.work.g),
                )?;
                self.mv(
                    &dev,
                    &mut rec,
                    &ex.up,
                    &self.work.norm,
                    Bind::all(&self.work.u),
                )?;
                silu_mul_flat(
                    &dev,
                    &mut rec,
                    &self.work.g,
                    &self.work.u,
                    &self.work.act,
                    nff,
                )?;
                self.mv(
                    &dev,
                    &mut rec,
                    &ex.down,
                    &self.work.act,
                    Bind::range(&self.work.down_all, (slot * e * 4) as u64, (e * 4) as u64),
                )?;
            }
            let combine = dev
                .pipes
                .moe_combine
                .as_ref()
                .ok_or_else(|| err("moe_combine pipeline missing"))?;
            d(
                dev.vk,
                &mut rec,
                combine,
                &[
                    Bind::all(&self.work.zero),
                    Bind::all(&self.work.down_all),
                    Bind::all(&self.work.wts),
                    Bind::all(&self.work.zero),
                    Bind::all(&self.work.zero),
                    Bind::all(&self.work.ffn),
                ],
                &pc(&[e as u32, k as u32, 0, 0]),
                [(e as u32).div_ceil(64).max(1), 1, 1],
            )?;
            if scale_here != 0.0 && scale_here != 1.0 {
                self.scale(&dev, &mut rec, &self.work.ffn, e, scale_here)?;
            }
            if let Some(s) = &m.shared {
                self.swiglu(
                    &dev,
                    &mut rec,
                    s,
                    &self.work.norm,
                    &self.work.tmp,
                    shared_ff,
                )?;
                self.add(
                    &dev,
                    &mut rec,
                    &self.work.ffn,
                    &self.work.tmp,
                    &self.work.combined,
                )?;
            } else {
                // copy combined from ffn
                let copy = dev
                    .pipes
                    .copy_rows
                    .as_ref()
                    .ok_or_else(|| err("copy_rows pipeline missing"))?;
                d(
                    dev.vk,
                    &mut rec,
                    copy,
                    &[Bind::all(&self.work.ffn), Bind::all(&self.work.combined)],
                    &pc(&[e as u32, e as u32, 0]),
                    [(e as u32).div_ceil(256).max(1), 1, 1],
                )?;
            }
            if rs != 0.0 {
                self.scale(&dev, &mut rec, &self.work.combined, e, rs)?;
            }
            self.add(
                &dev,
                &mut rec,
                &self.work.combined,
                &self.work.residual,
                &self.work.next,
            )?;
            Ok(())
        })();
        let sub = res.and_then(|()| self.submit(&mut rec));
        self.vk.free_recorder(rec);
        sub
    }

    fn head(&self, dev: &Dev) -> Result<Vec<f32>, VkError> {
        let hp = &self.model.hp;
        let mut rec = dev.vk.record()?;
        let res = rmsnorm(
            dev.vk,
            &mut rec,
            &dev.pipes.rmsnorm,
            &self.work.x,
            &self.output_norm,
            &self.head_normed,
            hp.n_embd,
            1,
            hp.eps,
        )
        .and_then(|()| {
            matvec_rows(
                dev,
                &self.head_scratch,
                &mut rec,
                &self.output,
                Bind::all(&self.head_normed),
                Bind::all(&self.logits),
                1,
            )
        })
        .and_then(|()| dev.vk.finish(&rec))
        .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        res?;
        let raw = dev.vk.download(&self.logits, 4 * hp.n_vocab as u64)?;
        let mut logits = bytes_f32(&raw);
        if hp.logit_scale != 0.0 {
            let inv = 1.0 / hp.logit_scale;
            logits.iter_mut().for_each(|v| *v *= inv);
        }
        Ok(logits)
    }

    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        self.vk.upload(&self.work.x, &f32s(&x))?;
        let pos = self.pos;
        if hp.rope {
            let cs = rope_pair_cos_sin(hp.n_rot, pos as u32, &self.rope_scaling, None);
            let table: Vec<f32> = cs.iter().flat_map(|&(c, s)| [c, s]).collect();
            self.vk.upload(&self.cs, &f32s(&table))?;
        }
        for il in 0..self.layers.len() {
            self.layer_forward(il, pos)?;
            std::mem::swap(&mut self.work.x, &mut self.work.next);
        }
        self.pos += 1;
        if !want_logits {
            return Ok(Vec::new());
        }
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        self.head(&dev)
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        self.run_token(token, true)
    }

    /// Feeds a prompt sequentially and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let mut last = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            last = self.run_token(token, i + 1 == tokens.len())?;
        }
        Ok(last)
    }

    /// The sequence as the CPU engine's state: recurrent states for Mamba2 layers, f32 KV caches for attention layers.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.mixer {
                GrMixer::Mamba(m) => {
                    let conv = bytes_f32(
                        &self
                            .vk
                            .download(&m.conv_state, (4 * self.shape.window_len()) as u64)?,
                    );
                    let s = bytes_f32(
                        &self
                            .vk
                            .download(&m.s_state, (4 * self.shape.state_len()) as u64)?,
                    );
                    layers.push(LayerState::Linear(LinearState { conv, s }));
                }
                GrMixer::Attn(a) => {
                    let cells = self.pos * width;
                    let (k, v) = if cells > 0 {
                        (
                            bytes_f32(&self.vk.download(&a.kc, (4 * cells) as u64)?),
                            bytes_f32(&self.vk.download(&a.vc, (4 * cells) as u64)?),
                        )
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    layers.push(LayerState::Attn(KvCache {
                        format: KvFormat::F32,
                        k: KvStore::F32(k),
                        v: KvStore::F32(v),
                        index: Default::default(),
                    }));
                }
            }
        }
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// Replaces the sequence state after checking every layer's shape.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let pos = st.pos as usize;
        if pos > self.max_ctx {
            return Err(err(format!(
                "the state holds {pos} positions, the cache {}",
                self.max_ctx
            )));
        }
        if st.layers.len() != self.layers.len() {
            return Err(err(format!(
                "the state has {} layers, the model {}",
                st.layers.len(),
                self.layers.len()
            )));
        }
        for (il, (layer, ls)) in self.layers.iter().zip(&st.layers).enumerate() {
            match (&layer.mixer, ls) {
                (GrMixer::Mamba(_), LayerState::Linear(s)) => {
                    if s.conv.len() != self.shape.window_len()
                        || s.s.len() != self.shape.state_len()
                    {
                        return Err(err(format!(
                            "the Mamba2 state of layer {il} does not fit the shape"
                        )));
                    }
                }
                (GrMixer::Attn(_), LayerState::Attn(c)) => {
                    if c.index.dim != 0 || !c.index.raw.is_empty() || !c.index.pooled.is_empty() {
                        return Err(err(format!(
                            "attention layer {il} carries indexer keys this model has no use for"
                        )));
                    }
                    let n = pos * width;
                    if c.k.as_f32().len() != n || c.v.as_f32().len() != n {
                        return Err(err(format!(
                            "the KV of attention layer {il} does not hold {pos} cells of {width}"
                        )));
                    }
                }
                _ => return Err(err(format!("layer {il} has the wrong state kind"))),
            }
        }
        for (layer, ls) in self.layers.iter().zip(&st.layers) {
            match (&layer.mixer, ls) {
                (GrMixer::Mamba(m), LayerState::Linear(s)) => {
                    self.vk.upload(&m.conv_state, &f32s(&s.conv))?;
                    self.vk.upload(&m.s_state, &f32s(&s.s))?;
                }
                (GrMixer::Attn(a), LayerState::Attn(c)) => {
                    if pos == 0 {
                        self.vk.fill_zero(&a.kc)?;
                        self.vk.fill_zero(&a.vc)?;
                    } else {
                        self.vk.upload(&a.kc, &f32s(&c.k.as_f32()))?;
                        self.vk.upload(&a.vc, &f32s(&c.v.as_f32()))?;
                    }
                }
                _ => {}
            }
        }
        self.pos = pos;
        Ok(())
    }

    /// The session as a `granitehybrid` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_granitehybrid(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_granitehybrid(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;

    fn set_of(bytes: &[u8]) -> GgufSet {
        GgufSet::from_bytes(bytes.to_vec()).unwrap()
    }

    fn model_bytes() -> Vec<u8> {
        testkit::tiny_granitehybrid_with(11, &[])
    }

    fn cpu_logits(model: &GraniteHybrid<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(scale))
        })
    }

    #[test]
    fn synthetic_granite_decode_and_prefill_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = GraniteHybrid::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = GraniteVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(dev.positions(), tokens.len());
        assert!(worst_rel < 2e-4, "granite decode worst {worst_rel:e}");
        dev.reset().unwrap();
        let again = dev.step(tokens[0]).unwrap();
        assert_eq!(argmax(&again), argmax(&want[0]));
        assert!(worst(&again, &want[0]) < 2e-4);
        let prompt = [7u32, 19, 3];
        let mut st = model.new_state();
        let want_prefill = model.forward_batch(&mut st, &prompt).unwrap();
        dev.reset().unwrap();
        let got_prefill = dev.prefill(&prompt).unwrap();
        assert_eq!(argmax(&got_prefill), argmax(&want_prefill));
        let err = worst(&got_prefill, &want_prefill);
        assert!(err < 2e-4, "granite prefill error {err:e}");
        eprintln!("granite decode worst rel {worst_rel:e}, prefill {err:e}");
    }

    #[test]
    fn synthetic_granite_q8_experts_match_cpu() {
        let bytes = testkit::tiny_granitehybrid_q8(11);
        let set = set_of(&bytes);
        let model = GraniteHybrid::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = GraniteVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "q8 greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-3, "granite q8 decode worst {worst_rel:e}");
        eprintln!("granite q8 decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_granite_with_rope_matches_cpu() {
        let bytes = testkit::tiny_granitehybrid_with(
            11,
            &[("rope.scaling.finetuned", strata_gguf::Value::Bool(true))],
        );
        let set = set_of(&bytes);
        let model = GraniteHybrid::load(&set).unwrap();
        assert!(model.hp.rope);
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = GraniteVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "rope greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-4, "granite rope worst {worst_rel:e}");
        eprintln!("granite rope decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_granite_long_prefill_and_slots_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = GraniteHybrid::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens: Vec<u32> = (0..70u32).map(|i| (i * 7 + 3) % 96).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = GraniteVk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "granite long prefill error {err:e}");
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let decoded = Slot::decode(&slot, &id)
            .unwrap()
            .into_granitehybrid(&model)
            .unwrap();
        assert_eq!(decoded.pos, tokens.len() as u32);
        let mut b = GraniteVk::open(&set, 128).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot);
        let next = b.step(42).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }

    #[test]
    fn granite_engine_refuses_bad_tokens_and_context() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let mut dev = GraniteVk::open(&set, 2).unwrap();
        assert!(
            dev.prefill(&[])
                .unwrap_err()
                .to_string()
                .contains("no tokens")
        );
        assert!(
            dev.step(9999)
                .unwrap_err()
                .to_string()
                .contains("vocabulary")
        );
        dev.step(7).unwrap();
        dev.step(19).unwrap();
        assert!(dev.step(3).unwrap_err().to_string().contains("context"));
    }
}
