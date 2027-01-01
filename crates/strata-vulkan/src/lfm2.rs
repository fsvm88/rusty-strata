//! `lfm2moe` on the native Vulkan layer (queue item 14): short-convolution or GQA-attention mixer layers, each followed by
//! a dense SwiGLU or biased top-k routed MoE FFN (no shared expert), with a residual around each. The short convolution is
//! the new rust-gpu `lfm2::lfm2_conv` kernel; attention uses per-head weighted RMS norms on q/k, NEOX RoPE over the whole
//! head via the shared GLSL `rope_neox` kernel, and the shared sink attention kernel with a `-inf` sink. Routing uses the
//! new one-thread `lfm2::route_lfm2` (sigmoid or softmax with selection bias, renormalised, optional scale). One token at
//! a time for now; slots use the CPU engine's `lfm2moe` kind (`Slot::encode_lfm2`). Matrix kinds: F32/F16/BF16, Q8_0,
//! Q5_0 repack and Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (Q5_1 refused; the real LFM2.5-8B-A1B Q4_K_M file uses Q4_K/Q6_K/F32).

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::rope::{RopeScaling, rope_pair_cos_sin};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::pooled::{Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, Pipes, bytes_f32, d, err, f32s, matvec_rows, pc, rmsnorm, silu_mul_flat,
    vec_f32, zero,
};
use crate::seq::{
    MatShape, WeightRule, check_attn_layer, check_state_shape, load_checked, submit_with,
    upload_kv, validate_tokens,
};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

fn allowed_lfm2(ty: GgmlType) -> bool {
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
    let shape = MatShape {
        cols,
        rows,
        base_row: 0,
        expert,
    };
    let rule = WeightRule {
        arch: "lfm2moe",
        role: "matrix",
        allowed: &allowed_lfm2,
    };
    load_checked(vk, set, name, shape, &rule)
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

struct LfmConvW {
    in_proj: Mat,
    conv_w: Buffer,
    out_proj: Mat,
    state: Buffer,
}

struct LfmAttnW {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    kc: Buffer,
    vc: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum LfmMixer {
    Conv(LfmConvW),
    Attn(LfmAttnW),
}

struct LfmDenseW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct LfmMoeW {
    router: Mat,
    bias: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum LfmFfn {
    Dense(LfmDenseW),
    Moe(LfmMoeW),
}

struct LfmLayer {
    attn_norm: Buffer,
    mixer: LfmMixer,
    ffn_norm: Buffer,
    ffn: LfmFfn,
}

struct Work {
    x: Buffer,
    norm: Buffer,
    mixed: Buffer,
    residual: Buffer,
    bcx: Buffer,
    yconv: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    qrot: Buffer,
    att: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn: Buffer,
    router_logits: Buffer,
    probs: Buffer,
    route_ids: Buffer,
    /// The route ids, copied here by each routed layer's block: the host reads them once that submission has finished.
    route_host: HostBuffer,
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
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer((4 * n.max(1)) as u64) };
        Ok(Self {
            x: b(e)?,
            norm: b(e)?,
            mixed: b(e)?,
            residual: b(e)?,
            bcx: b(3 * e)?,
            yconv: b(e)?,
            qraw: b(qdim)?,
            kraw: b(kvdim)?,
            vraw: b(kvdim)?,
            q: b(qdim)?,
            k: b(kvdim)?,
            qrot: b(qdim)?,
            att: b(qdim)?,
            g: b(max_ff)?,
            u: b(max_ff)?,
            act: b(max_ff)?,
            ffn: b(e)?,
            router_logits: b(ne)?,
            probs: b(ne)?,
            route_ids: b(k.max(1))?,
            route_host: vk.host_readback_mapped((4 * k.max(1)) as u64)?,
            wts: b(k.max(1))?,
            down_all: b(k.max(1) * e)?,
            zero: zero(vk, (4 * e.max(1)) as u64)?,
        })
    }
}

/// A loaded `lfm2moe` model on one native Vulkan device (queue item 14).
pub struct Lfm2Vk<'a> {
    model: Lfm2Moe<'a>,
    id: String,
    rope_scaling: RopeScaling,
    /// `None` for a model without routed experts.
    experts: Option<Experts>,
    set: &'a GgufSet,
    layers: Vec<LfmLayer>,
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

impl<'a> Lfm2Vk<'a> {
    /// Loads an `lfm2moe` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported weight kind, a head width above 256, a router outside the kernel's range, or a
    /// shader/device allocation failure.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        Self::open_pooled(set, max_ctx, u64::MAX)
    }

    /// As [`Self::open`], with at most `expert_budget` bytes of routed experts on the device (ADR 0063): the experts
    /// that fit are loaded now, the others when a token is routed to them.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_pooled(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_budget: u64,
    ) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let model = Lfm2Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        let hd = hp.head_dim;
        if hd > 256 {
            return Err(err(format!(
                "lfm2moe head width {hd} exceeds the 256 the attention kernel holds"
            )));
        }
        if hp.n_expert > 0 && (hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8) {
            return Err(err(format!(
                "the lfm2 router kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let nh = hp.n_head;
        let nkv = hp.n_head_kv;
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let max_ff = hp.n_ff.max(hp.n_ff_exp).max(1);
        let moe = hp.n_expert > 0;
        let pipes = Pipes::load(&vk, false, true, moe, e)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
            let mixer = if model.is_conv(il) {
                let conv_w = vec_f32(&vk, set, &t("shortconv.conv.weight"), e * hp.l_cache)?;
                LfmMixer::Conv(LfmConvW {
                    in_proj: load_mat(&vk, set, &t("shortconv.in_proj.weight"), e, 3 * e)?,
                    conv_w,
                    out_proj: load_mat(&vk, set, &t("shortconv.out_proj.weight"), e, e)?,
                    state: zero(&vk, (4 * (hp.l_cache - 1) * e) as u64)?,
                })
            } else {
                LfmMixer::Attn(LfmAttnW {
                    q: load_mat(&vk, set, &t("attn_q.weight"), e, qdim)?,
                    k: load_mat(&vk, set, &t("attn_k.weight"), e, kvdim)?,
                    v: load_mat(&vk, set, &t("attn_v.weight"), e, kvdim)?,
                    o: load_mat(&vk, set, &t("attn_output.weight"), qdim, e)?,
                    q_norm: vec_f32(&vk, set, &t("attn_q_norm.weight"), hd)?,
                    k_norm: vec_f32(&vk, set, &t("attn_k_norm.weight"), hd)?,
                    kc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                    vc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                })
            };
            let ffn_norm = vec_f32(&vk, set, &t("ffn_norm.weight"), e)?;
            let ffn = if il < hp.n_dense_lead {
                LfmFfn::Dense(LfmDenseW {
                    gate: load_mat(&vk, set, &t("ffn_gate.weight"), e, hp.n_ff)?,
                    up: load_mat(&vk, set, &t("ffn_up.weight"), e, hp.n_ff)?,
                    down: load_mat(&vk, set, &t("ffn_down.weight"), hp.n_ff, e)?,
                })
            } else {
                let ne = hp.n_expert;
                LfmFfn::Moe(LfmMoeW {
                    router: load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, ne)?,
                    bias: vec_f32(&vk, set, &t("exp_probs_b.bias"), ne)?,
                })
            };
            layers.push(LfmLayer {
                attn_norm,
                mixer,
                ffn_norm,
                ffn,
            });
        }
        let max_cols = e.max(qdim).max(kvdim).max(max_ff).max(3 * e);
        let scratch = ActScratch::new(&vk, max_cols, 1)?;
        let work = Work::new(
            &vk,
            e,
            qdim,
            kvdim,
            max_ff,
            hp.n_expert,
            hp.n_expert_used.max(1),
        )?;
        let cs = zero(&vk, (4 * hd.max(1)) as u64)?;
        let neg_sinks = if nh > 0 {
            let b = vk.buffer((4 * nh) as u64)?;
            vk.upload(&b, &f32s(&vec![f32::NEG_INFINITY; nh]))?;
            b
        } else {
            zero(&vk, 4)?
        };
        let output_norm = vec_f32(&vk, set, "token_embd_norm.weight", e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab)?;
        let head_normed = zero(&vk, (4 * e) as u64)?;
        let head_scratch = ActScratch::new(&vk, e, 1)?;
        let logits = zero(&vk, (4 * hp.n_vocab) as u64)?;
        // the experts last: what they may take is what the rest has left
        let (e, ff) = (hp.n_embd, hp.n_ff_exp);
        let tensors = (0..hp.n_layer)
            .map(|il| {
                if set
                    .tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))
                    .is_some()
                {
                    LayerExperts::gate_up_down(il, e, ff)
                } else {
                    LayerExperts(Vec::new())
                }
            })
            .collect();
        let experts = if hp.n_expert > 0 {
            let experts = Experts::new(
                set,
                |set, t, expert| prepare_checked(set, t, expert, "lfm2moe", allowed_lfm2),
                hp.n_expert,
                tensors,
                expert_budget,
            )?;
            experts.fill_all(&vk, set)?;
            Some(experts)
        } else {
            None
        };
        let id = set.model_id().to_string();
        let rope_scaling = model.rope_scaling();
        Ok(Self {
            experts,
            set,
            model,
            id,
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

    /// What [`crate::ExpertTier`] works on.
    pub(crate) fn pooled_parts(&self) -> Option<(&Vulkan, &GgufSet, &Experts)> {
        self.experts.as_ref().map(|x| (&self.vk, self.set, x))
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

    /// Device bytes of the sequence state: attention f32 KV at the current position plus the fixed convolution windows.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let attention = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, LfmMixer::Attn(_)))
            .count();
        attention * self.pos * width * 2 * 4
    }

    /// Bytes of the convolution states.
    #[must_use]
    pub fn recurrent_bytes(&self) -> usize {
        let layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, LfmMixer::Conv(_)))
            .count();
        layers * (self.model.hp.l_cache - 1) * self.model.hp.n_embd * 4
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let conv = (self.model.hp.l_cache - 1) * self.model.hp.n_embd * 4;
        let mut total = 1024 + self.pos * 4;
        for layer in &self.layers {
            match &layer.mixer {
                LfmMixer::Attn(_) => total += 8 * self.pos * width,
                LfmMixer::Conv(_) => total += 8 * conv,
            }
        }
        total
    }

    /// Starts a new sequence: clears every convolution window and attention cache.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        for layer in &self.layers {
            match &layer.mixer {
                LfmMixer::Conv(c) => self.vk.fill_zero(&c.state)?,
                LfmMixer::Attn(a) => {
                    self.vk.fill_zero(&a.kc)?;
                    self.vk.fill_zero(&a.vc)?;
                }
            }
        }
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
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

    fn mixer_step(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        layer: &LfmLayer,
        pos: usize,
        eps: f32,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let e = hp.n_embd;
        let hd = hp.head_dim;
        match &layer.mixer {
            LfmMixer::Conv(c) => {
                self.mv(
                    dev,
                    rec,
                    &c.in_proj,
                    &self.work.norm,
                    Bind::all(&self.work.bcx),
                )?;
                let pipe = dev
                    .pipes
                    .lfm2_conv
                    .as_ref()
                    .ok_or_else(|| err("lfm2_conv pipeline missing"))?;
                d(
                    dev.vk,
                    rec,
                    pipe,
                    &[
                        Bind::all(&self.work.bcx),
                        Bind::all(&c.conv_w),
                        Bind::all(&c.state),
                        Bind::all(&self.work.yconv),
                    ],
                    &pc(&[e as u32, hp.l_cache as u32]),
                    [(e as u32).div_ceil(64).max(1), 1, 1],
                )?;
                self.mv(
                    dev,
                    rec,
                    &c.out_proj,
                    &self.work.yconv,
                    Bind::all(&self.work.mixed),
                )
            }
            LfmMixer::Attn(a) => {
                let (nh, nkv) = (hp.n_head, hp.n_head_kv);
                let (qdim, kvdim) = (nh * hd, nkv * hd);
                self.mv(dev, rec, &a.q, &self.work.norm, Bind::all(&self.work.qraw))?;
                self.mv(dev, rec, &a.k, &self.work.norm, Bind::all(&self.work.kraw))?;
                self.mv(dev, rec, &a.v, &self.work.norm, Bind::all(&self.work.vraw))?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &self.work.qraw,
                    &a.q_norm,
                    &self.work.q,
                    hd,
                    nh,
                    eps,
                )?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &self.work.kraw,
                    &a.k_norm,
                    &self.work.k,
                    hd,
                    nkv,
                    eps,
                )?;
                let rope = dev
                    .pipes
                    .rope
                    .as_ref()
                    .ok_or_else(|| err("rope_neox pipeline missing"))?;
                d(
                    dev.vk,
                    rec,
                    rope,
                    &[
                        Bind::all(&self.work.q),
                        Bind::all(&self.cs),
                        Bind::all(&self.work.qrot),
                    ],
                    &pc(&[nh as u32, hd as u32, hd as u32, qdim as u32, 0, 1]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                d(
                    dev.vk,
                    rec,
                    rope,
                    &[
                        Bind::all(&self.work.k),
                        Bind::all(&self.cs),
                        Bind::all(&a.kc),
                    ],
                    &pc(&[
                        nkv as u32,
                        hd as u32,
                        hd as u32,
                        kvdim as u32,
                        pos as u32,
                        1,
                    ]),
                    [(kvdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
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
                let attn_pipe = dev
                    .pipes
                    .gptoss_attention
                    .as_ref()
                    .ok_or_else(|| err("lfm2 attention pipeline missing"))?;
                let scale = 1.0f32 / (hd as f32).sqrt();
                d(
                    dev.vk,
                    rec,
                    attn_pipe,
                    &[
                        Bind::all(&self.work.qrot),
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
                self.mv(dev, rec, &a.o, &self.work.att, Bind::all(&self.work.mixed))
            }
        }
    }

    /// Records layer `il` at `pos` over the row in `x`: the mixer and the FFN norm, then a dense FFN in full (its residual
    /// add writes `x`), or a routed layer's router and route ids, copied to `route_host` for the host to read once this
    /// submission has finished. Returns whether the layer is routed. Nothing is submitted here.
    fn record_block(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        pos: usize,
    ) -> Result<bool, VkError> {
        let hp = &self.model.hp;
        let (e, eps) = (hp.n_embd, hp.eps);
        let layer = &self.layers[il];
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &self.work.x,
            &layer.attn_norm,
            &self.work.norm,
            e,
            1,
            eps,
        )?;
        self.mixer_step(dev, rec, layer, pos, eps)?;
        self.add(
            dev,
            rec,
            &self.work.mixed,
            &self.work.x,
            &self.work.residual,
        )?;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &self.work.residual,
            &layer.ffn_norm,
            &self.work.norm,
            e,
            1,
            eps,
        )?;
        match &layer.ffn {
            LfmFfn::Dense(d) => {
                self.mv(dev, rec, &d.gate, &self.work.norm, Bind::all(&self.work.g))?;
                self.mv(dev, rec, &d.up, &self.work.norm, Bind::all(&self.work.u))?;
                silu_mul_flat(
                    dev,
                    rec,
                    &self.work.g,
                    &self.work.u,
                    &self.work.act,
                    hp.n_ff,
                )?;
                self.mv(dev, rec, &d.down, &self.work.act, Bind::all(&self.work.ffn))?;
                self.add(dev, rec, &self.work.residual, &self.work.ffn, &self.work.x)?;
                Ok(false)
            }
            LfmFfn::Moe(m) => {
                self.mv(
                    dev,
                    rec,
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
                    rec,
                    route,
                    &[
                        Bind::all(&self.work.router_logits),
                        Bind::all(&m.bias),
                        Bind::all(&self.work.probs),
                        Bind::all(&self.work.route_ids),
                        Bind::all(&self.work.wts),
                    ],
                    &pc(&[
                        hp.n_expert as u32,
                        hp.n_expert_used as u32,
                        1,
                        hp.weights_scale.to_bits(),
                        u32::from(hp.sigmoid_gating),
                    ]),
                    [1, 1, 1],
                )?;
                let bytes = (4 * hp.n_expert_used) as u64;
                dev.vk.copy_range(
                    rec,
                    Bind::range(&self.work.route_ids, 0, bytes),
                    Bind::range(self.work.route_host.buffer(), 0, bytes),
                    bytes,
                );
                dev.vk.barrier(rec);
                Ok(true)
            }
        }
    }

    /// Records layers `from..` at `pos` into `rec`: the dense ones in full, up to and including the first routed layer's
    /// block. Returns that layer; its expert batches are the caller's to submit. After the last layer, returns `None`,
    /// with the head over `x` recorded when `head` is set.
    fn record_span(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        from: usize,
        pos: usize,
        head: bool,
    ) -> Result<Option<usize>, VkError> {
        for il in from..self.layers.len() {
            if self.record_block(dev, rec, il, pos)? {
                return Ok(Some(il));
            }
        }
        if head {
            self.record_head(dev, rec)?;
        }
        Ok(None)
    }

    /// Records the output norm and the head over the row in `x` into `logits`.
    fn record_head(&self, dev: &Dev, rec: &mut Recorder) -> Result<(), VkError> {
        let hp = &self.model.hp;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &self.work.x,
            &self.output_norm,
            &self.head_normed,
            hp.n_embd,
            1,
            hp.eps,
        )?;
        matvec_rows(
            dev,
            &self.head_scratch,
            rec,
            &self.output,
            Bind::all(&self.head_normed),
            Bind::all(&self.logits),
            1,
        )
    }

    /// Runs one token with one host wait per routed layer (ADR 0064, step A). The embedding and the rope table go up in one
    /// submission, then the first span (dense layers, and the prefix of the first routed layer) in a second. Each routed
    /// layer's expert batches run on its host-read route ids: every batch but the last is a submission of its own, and the
    /// last also records the next span, or the head after the last layer. Position advances only after the last submission
    /// has finished.
    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let pos = self.pos;
        let cs = rope_pair_cos_sin(hp.head_dim, pos as u32, &self.rope_scaling, None);
        let table: Vec<f32> = cs.iter().flat_map(|&(c, s)| [c, s]).collect();
        let (xb, tb) = (f32s(&x), f32s(&table));
        self.vk.upload_many_separate(&[
            (&self.work.x, 0, xb.as_slice()),
            (&self.cs, 0, tb.as_slice()),
        ])?;
        let (e, k, n_expert) = (hp.n_embd, hp.n_expert_used, hp.n_expert);
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let mut next = None;
        submit_with(&self.vk, |rec| {
            next = self.record_span(&dev, rec, 0, pos, want_logits)?;
            Ok(())
        })?;
        while let Some(il) = next {
            let raw = self.work.route_host.read(0, 4 * k)?;
            let ids: Vec<usize> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c) as usize)
                .collect();
            for &id in &ids {
                if id >= n_expert {
                    return Err(err(format!(
                        "lfm2moe router selected expert {id} outside {n_expert} experts"
                    )));
                }
            }
            let experts = self
                .experts
                .as_ref()
                .ok_or_else(|| err("a routed layer has no experts"))?;
            // checks the ids, and counts the route
            let routed = Routed::new(std::slice::from_ref(&ids), k, n_expert)?;
            let mut chained = None;
            experts.run_batches(&self.vk, self.set, il, &routed, |held, last| {
                submit_with(&self.vk, |rec| {
                    for &(id, ex) in held {
                        let slot = ids
                            .iter()
                            .position(|&i| i == id)
                            .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
                        self.mv(
                            &dev,
                            rec,
                            &ex.mats[0],
                            &self.work.norm,
                            Bind::all(&self.work.g),
                        )?;
                        self.mv(
                            &dev,
                            rec,
                            &ex.mats[1],
                            &self.work.norm,
                            Bind::all(&self.work.u),
                        )?;
                        silu_mul_flat(
                            &dev,
                            rec,
                            &self.work.g,
                            &self.work.u,
                            &self.work.act,
                            hp.n_ff_exp,
                        )?;
                        self.mv(
                            &dev,
                            rec,
                            &ex.mats[2],
                            &self.work.act,
                            Bind::range(&self.work.down_all, (slot * e * 4) as u64, (e * 4) as u64),
                        )?;
                    }
                    if last {
                        let combine = dev
                            .pipes
                            .moe_combine
                            .as_ref()
                            .ok_or_else(|| err("moe_combine pipeline missing"))?;
                        d(
                            dev.vk,
                            rec,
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
                        self.add(&dev, rec, &self.work.residual, &self.work.ffn, &self.work.x)?;
                        chained = Some(self.record_span(&dev, rec, il + 1, pos, want_logits)?);
                    }
                    Ok(())
                })
            })?;
            next = chained.ok_or_else(|| err("no expert batch ran for a routed layer"))?;
        }
        let logits = if want_logits {
            bytes_f32(&self.vk.download(&self.logits, 4 * hp.n_vocab as u64)?)
        } else {
            Vec::new()
        };
        self.pos += 1;
        Ok(logits)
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

    /// The sequence as the CPU engine's state: convolution windows for the short-conv layers, f32 KV caches for the
    /// attention layers.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.mixer {
                LfmMixer::Conv(c) => {
                    let n = (hp.l_cache - 1) * hp.n_embd;
                    let conv = bytes_f32(&self.vk.download(&c.state, (4 * n) as u64)?);
                    layers.push(LayerState::Linear(LinearState {
                        conv,
                        s: Vec::new(),
                    }));
                }
                LfmMixer::Attn(a) => {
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
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let pos = check_state_shape(st, self.layers.len(), self.max_ctx)?;
        let conv_n = (hp.l_cache - 1) * hp.n_embd;
        for (il, (layer, ls)) in self.layers.iter().zip(&st.layers).enumerate() {
            match (&layer.mixer, ls) {
                (LfmMixer::Conv(_), LayerState::Linear(s)) => {
                    if s.conv.len() != conv_n || !s.s.is_empty() {
                        return Err(err(format!(
                            "the convolution state of layer {il} does not fit"
                        )));
                    }
                }
                (LfmMixer::Attn(_), LayerState::Attn(_)) => {
                    check_attn_layer(il, ls, pos, width)?;
                }
                _ => return Err(err(format!("layer {il} has the wrong state kind"))),
            }
        }
        for (layer, ls) in self.layers.iter().zip(&st.layers) {
            match (&layer.mixer, ls) {
                (LfmMixer::Conv(c), LayerState::Linear(s)) => {
                    self.vk.upload(&c.state, &f32s(&s.conv))?;
                }
                (LfmMixer::Attn(a), LayerState::Attn(c)) => {
                    upload_kv(&self.vk, &a.kc, &a.vc, c, pos)?;
                }
                _ => {}
            }
        }
        self.pos = pos;
        Ok(())
    }

    /// The session as an `lfm2moe` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_lfm2(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_lfm2(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;
    use strata_testkit::moe_trio::argmax;

    fn set_of(bytes: &[u8]) -> GgufSet {
        GgufSet::from_bytes(bytes.to_vec()).unwrap()
    }

    fn model_bytes() -> Vec<u8> {
        testkit::tiny_lfm2moe_with(11, &[])
    }

    fn cpu_logits(model: &Lfm2Moe<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(scale))
        })
    }

    #[test]
    fn synthetic_lfm2_decode_and_prefill_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = Lfm2Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = Lfm2Vk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(dev.positions(), tokens.len());
        assert!(worst_rel < 2e-4, "lfm2 decode worst {worst_rel:e}");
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
        assert!(err < 2e-4, "lfm2 prefill error {err:e}");
        eprintln!("lfm2 decode worst rel {worst_rel:e}, prefill {err:e}");
    }

    #[test]
    fn synthetic_lfm2_q8_experts_match_cpu() {
        let bytes = testkit::tiny_lfm2moe_q8(11);
        let set = set_of(&bytes);
        let model = Lfm2Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = Lfm2Vk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "q8 greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-3, "lfm2 q8 decode worst {worst_rel:e}");
        eprintln!("lfm2 q8 decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_lfm2_softmax_gating_matches_cpu() {
        let bytes =
            testkit::tiny_lfm2moe_with(11, &[("expert_gating_func", strata_gguf::Value::U32(1))]);
        let set = set_of(&bytes);
        let model = Lfm2Moe::load(&set).unwrap();
        assert!(!model.hp.sigmoid_gating);
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = Lfm2Vk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "softmax greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-4, "lfm2 softmax worst {worst_rel:e}");
        eprintln!("lfm2 softmax decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_lfm2_long_prefill_and_slots_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = Lfm2Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens: Vec<u32> = (0..70u32).map(|i| (i * 7 + 3) % 96).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Lfm2Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "lfm2 long prefill error {err:e}");
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let decoded = Slot::decode(&slot, &id).unwrap().into_lfm2(&model).unwrap();
        assert_eq!(decoded.pos, tokens.len() as u32);
        let mut b = Lfm2Vk::open(&set, 128).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot);
        let next = b.step(42).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }

    #[test]
    fn synthetic_lfm2_step_has_one_wait_per_routed_layer() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let mut dev = Lfm2Vk::open(&set, 64).unwrap();
        dev.step(7).unwrap();
        let routed = dev
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, LfmFfn::Moe(_)))
            .count();
        assert!(routed >= 2, "the check needs more than one routed layer");
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the embedding and rope table upload, the first prefix, one wait per routed layer (its last expert batch
        // carries the next prefix, or the head after the last layer), and the logits readback: none per routing step
        assert_eq!(
            waits,
            routed + 3,
            "a step waited {waits} times with {routed} routed layers"
        );
    }
}
