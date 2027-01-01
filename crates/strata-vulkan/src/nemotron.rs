//! `nemotron_h_moe` on the native Vulkan layer (queue item 13): one block per layer behind a pre-norm and a residual,
//! either a Mamba2 mixer, grouped-query attention (interleaved RoPE when the model rotates, no KV window), a dense
//! squared-ReLU FFN, or a sigmoid-routed MoE with a selection bias, optional weight normalisation/scale, optional
//! latent down/up projections, squared-ReLU experts without a gate and a shared squared-ReLU expert. The Mamba2
//! convolution, selective state scan, grouped RMS norm, squared-ReLU and sigmoid router are new rust-gpu kernels in
//! `shaders/rust/src/nemotron.rs`; the attention uses the shared `gptoss::attention_sink_window` with a `-inf` sink and
//! `rope::rope_norm` for the interleaved rotation. One token at a time for now; slots use the CPU engine's
//! `nemotron_h_moe` kind (`Slot::encode_nemotron_h`). Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 repack and
//! Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (Q5_1 refused; the real Nemotron-3-Nano Q4_K_M file uses Q5_1 and is 24.57 GB).

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::mamba2::Mamba2Shape;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemotron_h::{BlockKind, NemotronH};
use strata_engine::rope::{RopeScaling, rope_pair_cos_sin};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::pooled::{Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, Pipes, bytes_f32, d, err, f32s, matvec_rows, pc, rmsnorm, vec_f32, zero,
};
use crate::seq::{
    MatShape, WeightRule, check_attn_layer, check_state_shape, load_checked, submit_with,
    upload_kv, validate_tokens,
};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

fn allowed_nemotron(ty: GgmlType) -> bool {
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
        arch: "nemotron_h_moe",
        role: "matrix",
        allowed: &allowed_nemotron,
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

struct ReluW {
    up: Mat,
    down: Mat,
    width: usize,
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

struct MoeW {
    router: Mat,
    bias: Buffer,
    shared: ReluW,
    latent_down: Option<Mat>,
    latent_up: Option<Mat>,
}

#[allow(clippy::large_enum_variant)]
enum Block {
    Mamba(Box<MambaW>),
    Attn(AttnW),
    Dense(ReluW),
    Moe(Box<MoeW>),
}

struct NmLayer {
    norm: Buffer,
    block: Block,
}

struct Work {
    x: Buffer,
    out: Buffer,
    combined: Buffer,
    norm: Buffer,
    qraw: Buffer,
    qrot: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    att: Buffer,
    zxbcdt: Buffer,
    conv_out: Buffer,
    y: Buffer,
    yn: Buffer,
    hid: Buffer,
    tmp: Buffer,
    lat: Buffer,
    routed: Buffer,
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
        shape: &Mamba2Shape,
        moe_e: usize,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer((4 * n.max(1)) as u64) };
        let max_zero = e.max(shape.conv_dim()).max(moe_e);
        Ok(Self {
            x: b(e)?,
            out: b(e)?,
            combined: b(e)?,
            norm: b(e)?,
            qraw: b(qdim)?,
            qrot: b(qdim)?,
            kraw: b(kvdim)?,
            vraw: b(kvdim)?,
            att: b(qdim)?,
            zxbcdt: b(shape.in_proj_dim())?,
            conv_out: b(shape.conv_dim())?,
            y: b(shape.d_inner)?,
            yn: b(shape.d_inner)?,
            hid: b(max_ff)?,
            tmp: b(e)?,
            lat: b(moe_e)?,
            routed: b(moe_e)?,
            router_logits: b(ne)?,
            probs: b(ne)?,
            route_ids: b(k.max(1))?,
            route_host: vk.host_readback_mapped((4 * k.max(1)) as u64)?,
            wts: b(k.max(1))?,
            down_all: b(k.max(1) * moe_e)?,
            zero: zero(vk, (4 * max_zero) as u64)?,
        })
    }
}

/// A loaded `nemotron_h_moe` model on one native Vulkan device (queue item 13).
pub struct NemotronVk<'a> {
    model: NemotronH<'a>,
    id: String,
    shape: Mamba2Shape,
    rope_scaling: RopeScaling,
    /// `None` for a model without routed experts.
    experts: Option<Experts>,
    set: &'a GgufSet,
    layers: Vec<NmLayer>,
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

impl<'a> NemotronVk<'a> {
    /// Loads a `nemotron_h_moe` file for at most `max_ctx` tokens.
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
        let model = NemotronH::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        let shape = model.mamba_shape();
        if hp.head_dim > 256 {
            return Err(err(format!(
                "nemotron_h_moe head width {} exceeds the 256 the attention kernel holds",
                hp.head_dim
            )));
        }
        if hp.n_expert > 0 && (hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8) {
            return Err(err(format!(
                "the nemotron router kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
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
        let moe_e = if hp.moe_latent > 0 { hp.moe_latent } else { e };
        let moe = hp.n_expert > 0;
        let pipes = Pipes::load(&vk, false, true, moe, e)?;
        let mut max_ff = 1usize;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
            let block = match model.block_kind(il) {
                BlockKind::Mamba => {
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
                    Block::Mamba(Box::new(MambaW {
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
                }
                BlockKind::Attn => Block::Attn(AttnW {
                    q: load_mat(&vk, set, &t("attn_q.weight"), e, qdim)?,
                    k: load_mat(&vk, set, &t("attn_k.weight"), e, kvdim)?,
                    v: load_mat(&vk, set, &t("attn_v.weight"), e, kvdim)?,
                    o: load_mat(&vk, set, &t("attn_output.weight"), qdim, e)?,
                    kc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                    vc: zero(&vk, (4 * max_ctx * kvdim) as u64)?,
                }),
                BlockKind::Dense => {
                    let ff = set
                        .tensor_info(&t("ffn_up.weight"))
                        .and_then(|i| i.dims.get(1).copied())
                        .ok_or_else(|| err(format!("missing tensor {}", t("ffn_up.weight"))))?
                        as usize;
                    max_ff = max_ff.max(ff);
                    Block::Dense(ReluW {
                        up: load_mat(&vk, set, &t("ffn_up.weight"), e, ff)?,
                        down: load_mat(&vk, set, &t("ffn_down.weight"), ff, e)?,
                        width: ff,
                    })
                }
                BlockKind::Moe => {
                    let ne = hp.n_expert;
                    let nff = hp.n_ff_exp;
                    max_ff = max_ff.max(nff).max(hp.n_ff_shexp);
                    Block::Moe(Box::new(MoeW {
                        router: load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, ne)?,
                        bias: vec_f32(&vk, set, &t("exp_probs_b.bias"), ne)?,
                        shared: ReluW {
                            up: load_mat(&vk, set, &t("ffn_up_shexp.weight"), e, hp.n_ff_shexp)?,
                            down: load_mat(
                                &vk,
                                set,
                                &t("ffn_down_shexp.weight"),
                                hp.n_ff_shexp,
                                e,
                            )?,
                            width: hp.n_ff_shexp,
                        },
                        latent_down: if hp.moe_latent > 0 {
                            Some(load_mat(&vk, set, &t("ffn_latent_down.weight"), e, moe_e)?)
                        } else {
                            None
                        },
                        latent_up: if hp.moe_latent > 0 {
                            Some(load_mat(&vk, set, &t("ffn_latent_up.weight"), moe_e, e)?)
                        } else {
                            None
                        },
                    }))
                }
            };
            layers.push(NmLayer { norm, block });
        }
        let max_cols = e
            .max(qdim)
            .max(kvdim)
            .max(max_ff)
            .max(shape.in_proj_dim())
            .max(shape.conv_dim())
            .max(shape.d_inner)
            .max(moe_e);
        let scratch = ActScratch::new(&vk, max_cols, 1)?;
        let work = Work::new(
            &vk,
            e,
            qdim,
            kvdim,
            max_ff,
            &shape,
            moe_e,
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
        // the experts last: what they may take is what the rest has left
        let (e, ff) = (
            if hp.moe_latent > 0 {
                hp.moe_latent
            } else {
                hp.n_embd
            },
            hp.n_ff_exp,
        );
        let tensors = (0..hp.n_layer)
            .map(|il| {
                if set
                    .tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))
                    .is_some()
                {
                    LayerExperts({
                        let mut t = LayerExperts::gate_up_down(il, e, ff).0;
                        t.remove(0);
                        t
                    })
                } else {
                    LayerExperts(Vec::new())
                }
            })
            .collect();
        let experts = if hp.n_expert > 0 {
            let experts = Experts::new(
                set,
                |set, t, expert| {
                    prepare_checked(set, t, expert, "nemotron_h_moe", allowed_nemotron)
                },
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

    /// Device bytes of the sequence state: attention f32 KV cells at the current position plus the fixed Mamba2
    /// convolution and recurrent state of every Mamba2 layer.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let attention = self
            .layers
            .iter()
            .filter(|l| matches!(l.block, Block::Attn(_)))
            .count();
        attention * self.pos * width * 2 * 4
    }

    /// Bytes of the Mamba-2 windows and states.
    #[must_use]
    pub fn recurrent_bytes(&self) -> usize {
        let layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.block, Block::Mamba(_)))
            .count();
        layers * (self.shape.window_len() + self.shape.state_len()) * 4
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let mut total = 1024 + self.pos * 4;
        let rec = (self.shape.window_len() + self.shape.state_len()) * 4;
        for layer in &self.layers {
            match &layer.block {
                Block::Attn(_) => total += 8 * self.pos * width,
                Block::Mamba(_) => total += 8 * rec,
                Block::Dense(_) | Block::Moe(_) => {}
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
            match &layer.block {
                Block::Attn(a) => {
                    self.vk.fill_zero(&a.kc)?;
                    self.vk.fill_zero(&a.vc)?;
                }
                Block::Mamba(m) => {
                    self.vk.fill_zero(&m.conv_state)?;
                    self.vk.fill_zero(&m.s_state)?;
                }
                Block::Dense(_) | Block::Moe(_) => {}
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

    fn relu_sq(&self, dev: &Dev, rec: &mut Recorder, x: &Buffer, n: usize) -> Result<(), VkError> {
        let pipe = dev
            .pipes
            .relu_sq
            .as_ref()
            .ok_or_else(|| err("nemotron relu_sq pipeline missing"))?;
        d(
            dev.vk,
            rec,
            pipe,
            &[Bind::all(x)],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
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
            .ok_or_else(|| err("nemotron mamba2_conv pipeline missing"))?;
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
            .ok_or_else(|| err("nemotron mamba2_scan pipeline missing"))?;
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
                .ok_or_else(|| err("nemotron group_rms_norm pipeline missing"))?;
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
        eps: f32,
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
            .ok_or_else(|| err("nemotron attention pipeline missing"))?;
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
        let _ = eps;
        self.mv(dev, rec, &a.o, &self.work.att, Bind::all(&self.work.out))
    }

    fn relu_ffn(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        f: &ReluW,
        input: &Buffer,
        out: &Buffer,
    ) -> Result<(), VkError> {
        self.mv(dev, rec, &f.up, input, Bind::all(&self.work.hid))?;
        self.relu_sq(dev, rec, &self.work.hid, f.width)?;
        self.mv(dev, rec, &f.down, &self.work.hid, Bind::all(out))
    }

    /// Records layer `il` at `pos` over the row in `x`: the block's mixer or dense FFN, with its residual add writing `x`;
    /// or a routed layer's router and route ids, copied to `route_host` for the host to read once this submission has
    /// finished. Returns whether the layer is routed. Nothing is submitted here.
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
            &layer.norm,
            &self.work.norm,
            e,
            1,
            eps,
        )?;
        match &layer.block {
            Block::Mamba(m) => {
                self.mv(
                    dev,
                    rec,
                    &m.ssm_in,
                    &self.work.norm,
                    Bind::all(&self.work.zxbcdt),
                )?;
                self.mamba_step(dev, rec, m, eps)?;
                self.add(dev, rec, &self.work.out, &self.work.x, &self.work.x)?;
                Ok(false)
            }
            Block::Attn(a) => {
                self.attn_step(dev, rec, a, pos, eps)?;
                self.add(dev, rec, &self.work.out, &self.work.x, &self.work.x)?;
                Ok(false)
            }
            Block::Dense(f) => {
                self.relu_ffn(dev, rec, f, &self.work.norm, &self.work.out)?;
                self.add(dev, rec, &self.work.out, &self.work.x, &self.work.x)?;
                Ok(false)
            }
            Block::Moe(m) => {
                self.mv(
                    dev,
                    rec,
                    &m.router,
                    &self.work.norm,
                    Bind::all(&self.work.router_logits),
                )?;
                let route = dev
                    .pipes
                    .route_sigmoid
                    .as_ref()
                    .ok_or_else(|| err("nemotron route_sigmoid pipeline missing"))?;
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
                        u32::from(hp.weights_norm),
                        hp.weights_scale.to_bits(),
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

    /// Records layers `from..` at `pos` into `rec`: the blocks in full, up to and including the first routed layer's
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
    /// submission, then the first span (blocks up to the first routed layer's prefix) in a second. Each routed layer's
    /// expert batches run on its host-read route ids: every batch but the last is a submission of its own, and the last
    /// also records the shared expert, the residual add and the next span, or the head after the last layer. Position
    /// advances only after the last submission has finished.
    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let pos = self.pos;
        let xb = f32s(&x);
        let mut table_bytes = Vec::new();
        if hp.rope {
            let cs = rope_pair_cos_sin(hp.n_rot, pos as u32, &self.rope_scaling, None);
            let table: Vec<f32> = cs.iter().flat_map(|&(c, s)| [c, s]).collect();
            table_bytes = f32s(&table);
        }
        let mut parts: Vec<(&Buffer, u64, &[u8])> = vec![(&self.work.x, 0, xb.as_slice())];
        if hp.rope {
            parts.push((&self.cs, 0, table_bytes.as_slice()));
        }
        self.vk.upload_many_separate(&parts)?;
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
                        "nemotron router selected expert {id} outside {n_expert} experts"
                    )));
                }
            }
            let moe_e = if hp.moe_latent > 0 { hp.moe_latent } else { e };
            let nff = hp.n_ff_exp;
            let experts = self
                .experts
                .as_ref()
                .ok_or_else(|| err("a routed layer has no experts"))?;
            // checks the ids, and counts the route
            let routed = Routed::new(std::slice::from_ref(&ids), k, n_expert)?;
            let mut first = true;
            let mut chained = None;
            experts.run_batches(&self.vk, self.set, il, &routed, |held, last| {
                let res = submit_with(&self.vk, |rec| {
                    let Block::Moe(m) = &self.layers[il].block else {
                        return Err(err("a routed layer has no router"));
                    };
                    let lat: &Buffer = if m.latent_down.is_some() {
                        &self.work.lat
                    } else {
                        &self.work.norm
                    };
                    if let (true, Some(down)) = (first, &m.latent_down) {
                        self.mv(&dev, rec, down, &self.work.norm, Bind::all(&self.work.lat))?;
                    }
                    for &(id, ex) in held {
                        let slot = ids
                            .iter()
                            .position(|&i| i == id)
                            .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
                        self.mv(&dev, rec, &ex.mats[0], lat, Bind::all(&self.work.hid))?;
                        self.relu_sq(&dev, rec, &self.work.hid, nff)?;
                        self.mv(
                            &dev,
                            rec,
                            &ex.mats[1],
                            &self.work.hid,
                            Bind::range(
                                &self.work.down_all,
                                (slot * moe_e * 4) as u64,
                                (moe_e * 4) as u64,
                            ),
                        )?;
                    }
                    if last {
                        let combine = dev
                            .pipes
                            .moe_combine
                            .as_ref()
                            .ok_or_else(|| err("moe_combine pipeline missing"))?;
                        if let Some(up) = &m.latent_up {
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
                                    Bind::all(&self.work.routed),
                                ],
                                &pc(&[moe_e as u32, k as u32, 0, 0]),
                                [(moe_e as u32).div_ceil(64).max(1), 1, 1],
                            )?;
                            self.mv(&dev, rec, up, &self.work.routed, Bind::all(&self.work.out))?;
                        } else {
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
                                    Bind::all(&self.work.out),
                                ],
                                &pc(&[e as u32, k as u32, 0, 0]),
                                [(e as u32).div_ceil(64).max(1), 1, 1],
                            )?;
                        }
                        self.relu_ffn(&dev, rec, &m.shared, &self.work.norm, &self.work.tmp)?;
                        self.add(
                            &dev,
                            rec,
                            &self.work.out,
                            &self.work.tmp,
                            &self.work.combined,
                        )?;
                        self.add(&dev, rec, &self.work.combined, &self.work.x, &self.work.x)?;
                        chained = Some(self.record_span(&dev, rec, il + 1, pos, want_logits)?);
                    }
                    Ok(())
                });
                first = false;
                res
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

    /// The sequence as the CPU engine's state: recurrent states for Mamba2 layers, attention caches for attention
    /// layers, empty attention caches for dense/MoE layers.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.block {
                Block::Mamba(m) => {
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
                Block::Attn(a) => {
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
                Block::Dense(_) | Block::Moe(_) => layers.push(LayerState::Attn(KvCache {
                    format: KvFormat::F32,
                    k: KvStore::F32(Vec::new()),
                    v: KvStore::F32(Vec::new()),
                    index: Default::default(),
                })),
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
        let pos = check_state_shape(st, self.layers.len(), self.max_ctx)?;
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        for (il, (layer, ls)) in self.layers.iter().zip(&st.layers).enumerate() {
            match (&layer.block, ls) {
                (Block::Mamba(_), LayerState::Linear(s)) => {
                    if s.conv.len() != self.shape.window_len()
                        || s.s.len() != self.shape.state_len()
                    {
                        return Err(err(format!(
                            "the Mamba2 state of layer {il} does not fit the shape"
                        )));
                    }
                }
                (Block::Attn(_), LayerState::Attn(_)) => {
                    check_attn_layer(il, ls, pos, width)?;
                }
                (Block::Dense(_) | Block::Moe(_), LayerState::Attn(_)) => {
                    check_attn_layer(il, ls, 0, 0)?;
                }
                _ => return Err(err(format!("layer {il} has the wrong state kind"))),
            }
        }
        for (layer, ls) in self.layers.iter().zip(&st.layers) {
            match (&layer.block, ls) {
                (Block::Mamba(m), LayerState::Linear(s)) => {
                    self.vk.upload(&m.conv_state, &f32s(&s.conv))?;
                    self.vk.upload(&m.s_state, &f32s(&s.s))?;
                }
                (Block::Attn(a), LayerState::Attn(c)) => {
                    upload_kv(&self.vk, &a.kc, &a.vc, c, pos)?;
                }
                _ => {}
            }
        }
        self.pos = pos;
        Ok(())
    }

    /// The session as a `nemotron_h_moe` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_nemotron_h(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_nemotron_h(&self.model)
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
        testkit::tiny_nemotron_h_with(11, &[])
    }

    fn cpu_logits(model: &NemotronH<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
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
    fn synthetic_nemotron_decode_and_prefill_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = NemotronH::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = NemotronVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(dev.positions(), tokens.len());
        assert!(worst_rel < 2e-4, "nemotron decode worst {worst_rel:e}");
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
        assert!(err < 2e-4, "nemotron prefill error {err:e}");
        eprintln!("nemotron decode worst rel {worst_rel:e}, prefill {err:e}");
    }

    #[test]
    fn synthetic_nemotron_q8_experts_match_cpu() {
        let bytes = testkit::tiny_nemotron_h_q8(11);
        let set = set_of(&bytes);
        let model = NemotronH::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = NemotronVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "q8 greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-3, "nemotron q8 decode worst {worst_rel:e}");
        eprintln!("nemotron q8 decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_nemotron_with_rope_matches_cpu() {
        let bytes = testkit::tiny_nemotron_h_with(
            11,
            &[("rope.scaling.finetuned", strata_gguf::Value::Bool(true))],
        );
        let set = set_of(&bytes);
        let model = NemotronH::load(&set).unwrap();
        assert!(model.hp.rope);
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = NemotronVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "rope greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-4, "nemotron rope worst {worst_rel:e}");
        eprintln!("nemotron rope decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_nemotron_long_prefill_and_slots_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = NemotronH::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens: Vec<u32> = (0..70u32).map(|i| (i * 7 + 3) % 96).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = NemotronVk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "nemotron long prefill error {err:e}");
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let decoded = Slot::decode(&slot, &id)
            .unwrap()
            .into_nemotron_h(&model)
            .unwrap();
        assert_eq!(decoded.pos, tokens.len() as u32);
        let mut b = NemotronVk::open(&set, 128).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot);
        let next = b.step(42).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }

    #[test]
    fn synthetic_nemotron_step_has_one_wait_per_routed_layer() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let mut dev = NemotronVk::open(&set, 64).unwrap();
        dev.step(7).unwrap();
        let routed = dev
            .layers
            .iter()
            .filter(|l| matches!(l.block, Block::Moe(_)))
            .count();
        assert!(routed >= 2, "the check needs more than one routed layer");
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the embedding (and rope table) upload, the first span, one wait per routed layer (its last expert batch
        // carries the next span, or the head after the last layer), and the logits readback: none per routing step
        assert_eq!(
            waits,
            routed + 3,
            "a step waited {waits} times with {routed} routed layers"
        );
    }
}
