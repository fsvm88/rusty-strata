//! `qwen3moe` (queue item 4) and dense `qwen3` (queue item 7) on the native Vulkan layer: ungated GQA attention with
//! QK-norm and NEOX RoPE, then either a softmax-routed MoE feed-forward with no shared expert or a dense SwiGLU FFN. One
//! shared device and pipeline set for the whole model; batched 64-token chunks for prefill and single-token decode both
//! run through the same layer path. The matrices are F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (router F32);
//! cooperative prompt GEMMs run on production widths. Slots use the CPU engine's `qwen3` kind (`Slot::encode_qwen3`), so
//! sessions move between the CPU and Vulkan engines.

use std::marker::PhantomData;

use strata_engine::model::SeqState;
use strata_engine::qwen3moe::{Qwen3Moe, Qwen3MoeHparams};
use strata_engine::rope::RopeScalingType;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::pooled::{ExpertW, Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, Pipes, d, err, f32s, matvec_rows, matvec_rows_shared, need, pc,
    rmsnorm, rope_pairs, silu_mul_flat, vec_f32, zero,
};
use crate::seq::{
    AttnKv, Head, MatShape, Role, download_attn, install_attn, load_role, submit_with,
    validate_tokens,
};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

const CHUNK3: usize = 64;

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: Role,
) -> Result<Mat, VkError> {
    let shape = MatShape {
        cols,
        rows,
        base_row: 0,
        expert: None,
    };
    load_role(vk, set, "qwen3moe", role, name, shape)
}

/// The feed-forward of a dense `qwen3` layer.
struct DenseW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct Chunk3Scratch {
    norm: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    att: Buffer,
    mixed: Buffer,
    residual: Buffer,
    norm2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    router_logits: Buffer,
    route_probs: Buffer,
    route_ids: Buffer,
    wts: Buffer,
    down_all: Buffer,
    zero: Buffer,
    expert_x: Buffer,
    expert_out: Buffer,
    /// Written by the host (the row indices of each expert batch), never read back.
    expert_idx: HostBuffer,
    /// The route ids of the chunk, copied here by the prefix; the host reads them after that submission.
    route_host: HostBuffer,
    kc: Buffer,
    vc: Buffer,
}

impl Chunk3Scratch {
    #[allow(
        clippy::too_many_arguments,
        reason = "the layer's weight dimensions all size one chunk scratch"
    )]
    fn new(
        vk: &Vulkan,
        max_ctx: usize,
        e: usize,
        qdim: usize,
        kvdim: usize,
        ff: usize,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let t = CHUNK3.max(PAD_ROWS);
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        Ok(Self {
            norm: b(t * e)?,
            qraw: b(t * qdim)?,
            kraw: b(t * kvdim)?,
            vraw: b(t * kvdim)?,
            qn: b(t * qdim)?,
            kn: b(t * kvdim)?,
            qrot: b(t * qdim)?,
            att: b(t * qdim)?,
            mixed: b(t * e)?,
            residual: b(t * e)?,
            norm2: b(t * e)?,
            g: b(t * ff)?,
            u: b(t * ff)?,
            act: b(t * ff)?,
            router_logits: b(t * ne)?,
            route_probs: b(t * ne)?,
            route_ids: b(t * k)?,
            wts: b(t * k)?,
            down_all: b(t * k * e)?,
            zero: zero(vk, 4 * e as u64)?,
            expert_x: b(t * e)?,
            expert_out: b(t * e)?,
            // sized for at least one row: a dense layer has no routed experts, so `k` is 0 there
            expert_idx: vk.device_buffer_mapped((8 * t * k).max(8) as u64)?,
            route_host: vk.host_readback_mapped((4 * t * k).max(4) as u64)?,
            kc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
            vc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
        })
    }
}

struct Qwen3Layer<'a> {
    attn_norm: Buffer,
    ffn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    router: Option<Mat>,
    ff: usize,
    dense: Option<DenseW>,
    scratch: ActScratch,
    cs: Chunk3Scratch,
    e: usize,
    n_expert: usize,
    n_expert_used: usize,
    eps: f32,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    pos: usize,
    _set: PhantomData<&'a GgufSet>,
}

impl<'a> Qwen3Layer<'a> {
    fn load(
        vk: &Vulkan,
        set: &'a GgufSet,
        hp: &Qwen3MoeHparams,
        il: usize,
        max_ctx: usize,
    ) -> Result<Self, VkError> {
        let e = hp.n_embd;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let dense = hp.n_expert == 0;
        let ff = if dense { hp.n_ff } else { hp.n_ff_exp };
        let ne = hp.n_expert;
        let t = |s: &str| format!("blk.{il}.{s}");
        let attn_norm = vec_f32(vk, set, &t("attn_norm.weight"), e)?;
        let ffn_norm = vec_f32(vk, set, &t("ffn_norm.weight"), e)?;
        let q = load_mat(vk, set, &t("attn_q.weight"), e, qdim, Role::Matrix)?;
        let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim, Role::Matrix)?;
        let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim, Role::Matrix)?;
        let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e, Role::Matrix)?;
        let q_norm = vec_f32(vk, set, &t("attn_q_norm.weight"), hd)?;
        let k_norm = vec_f32(vk, set, &t("attn_k_norm.weight"), hd)?;
        let (router, dense_w) = if dense {
            let d = DenseW {
                gate: load_mat(vk, set, &t("ffn_gate.weight"), e, ff, Role::Matrix)?,
                up: load_mat(vk, set, &t("ffn_up.weight"), e, ff, Role::Matrix)?,
                down: load_mat(vk, set, &t("ffn_down.weight"), ff, e, Role::Matrix)?,
            };
            (None, Some(d))
        } else {
            let router = load_mat(vk, set, &t("ffn_gate_inp.weight"), e, ne, Role::Router)?;
            (Some(router), None)
        };
        let max_cols = e.max(qdim).max(kvdim).max(ff);
        let scratch = ActScratch::new(vk, max_cols, PAD_ROWS)?;
        let cs = Chunk3Scratch::new(
            vk,
            max_ctx,
            e,
            qdim,
            kvdim,
            ff,
            ne.max(1),
            hp.n_expert_used.max(1),
        )?;
        Ok(Self {
            attn_norm,
            ffn_norm,
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            router,
            ff,
            dense: dense_w,
            scratch,
            cs,
            e,
            n_expert: ne,
            n_expert_used: hp.n_expert_used,
            eps: hp.eps,
            n_head: nh,
            n_head_kv: nkv,
            head_dim: hd,
            pos: 0,
            _set: PhantomData,
        })
    }

    fn reset(&mut self, vk: &Vulkan) -> Result<(), VkError> {
        vk.fill_zero(&self.cs.kc)?;
        vk.fill_zero(&self.cs.vc)?;
        self.pos = 0;
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "device, scratch, recorder, matrix, input/output and row count are in scope"
    )]
    fn mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: &Buffer,
        t: usize,
    ) -> Result<(), VkError> {
        matvec_rows(dev, &self.scratch, rec, m, Bind::all(x), Bind::all(y), t)
    }

    /// The attention block of `t` rows of `hidden` (read) into `cs.residual`, and their FFN norm into `cs.norm2`.
    fn record_attn(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        let (e, nh, nkv, hd) = (self.e, self.n_head, self.n_head_kv, self.head_dim);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let tu = t as u32;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            hidden,
            &self.attn_norm,
            &cs.norm,
            e,
            t,
            self.eps,
        )?;
        matvec_rows_shared(
            dev,
            &self.scratch,
            rec,
            &[
                (&self.q, &cs.qraw),
                (&self.k, &cs.kraw),
                (&self.v, &cs.vraw),
            ],
            &cs.norm,
            t,
        )?;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cs.qraw,
            &self.q_norm,
            &cs.qn,
            hd,
            t * nh,
            self.eps,
        )?;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cs.kraw,
            &self.k_norm,
            &cs.kn,
            hd,
            t * nkv,
            self.eps,
        )?;
        let rope = need(&dev.pipes.rope, "rope_neox")?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.qn), Bind::all(table), Bind::all(&cs.qrot)],
            &pc(&[nh as u32, hd as u32, hd as u32, qdim as u32, 0, tu]),
            [(t * qdim).div_ceil(64).max(1) as u32, 1, 1],
        )?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.kn), Bind::all(table), Bind::all(&cs.kc)],
            &pc(&[
                nkv as u32,
                hd as u32,
                hd as u32,
                kvdim as u32,
                self.pos as u32,
                tu,
            ]),
            [(t * kvdim).div_ceil(64).max(1) as u32, 1, 1],
        )?;
        let copy = need(&dev.pipes.copy_rows, "copy_rows")?;
        d(
            dev.vk,
            rec,
            copy,
            &[Bind::all(&cs.vraw), Bind::all(&cs.vc)],
            &pc(&[(t * kvdim) as u32, kvdim as u32, self.pos as u32]),
            [((t * kvdim) as u32).div_ceil(256).max(1), 1, 1],
        )?;
        let attn = need(&dev.pipes.attention, "attention_prompt")?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        d(
            dev.vk,
            rec,
            attn,
            &[
                Bind::all(&cs.qrot),
                Bind::all(&cs.kc),
                Bind::all(&cs.vc),
                Bind::all(&cs.att),
            ],
            &pc(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                self.pos as u32,
                scale.to_bits(),
                tu,
            ]),
            [nh as u32, tu, 1],
        )?;
        self.mv(dev, rec, &self.o, &cs.att, &cs.mixed, t)?;
        let n = t * e;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(hidden),
                Bind::all(&cs.mixed),
                Bind::all(&cs.residual),
            ],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )?;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cs.residual,
            &self.ffn_norm,
            &cs.norm2,
            e,
            t,
            self.eps,
        )
    }

    /// One layer over `t` rows of `hidden` (updated in place): the attention block, then [`Self::record_moe_prep`].
    fn record_layer(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        self.record_attn(dev, rec, t, hidden, table)?;
        self.record_moe_prep(dev, rec, t, hidden)
    }

    /// The FFN of `t` rows: a dense SwiGLU, or the router and route ids of a routed layer (the expert batches follow).
    /// A dense layer's output is written to `hidden`.
    fn record_moe_prep(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        if let Some(dense) = &self.dense {
            let ff = dense.gate.rows;
            matvec_rows_shared(
                dev,
                &self.scratch,
                rec,
                &[(&dense.gate, &cs.g), (&dense.up, &cs.u)],
                &cs.norm2,
                t,
            )?;
            silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, t * ff)?;
            self.mv(dev, rec, &dense.down, &cs.act, &cs.expert_out, t)?;
            let n = t * self.e;
            return d(
                dev.vk,
                rec,
                &dev.pipes.add,
                &[
                    Bind::all(&cs.residual),
                    Bind::all(&cs.expert_out),
                    Bind::all(hidden),
                ],
                &pc(&[n as u32]),
                [(n as u32).div_ceil(64).max(1), 1, 1],
            );
        }
        let router = self
            .router
            .as_ref()
            .ok_or_else(|| err("routed qwen3 layer has no router"))?;
        let tu = t as u32;
        self.mv(dev, rec, router, &cs.norm2, &cs.router_logits, t)?;
        let push = pc(&[
            self.n_expert as u32,
            self.n_expert_used as u32,
            1,
            if t == 1 { 0 } else { tu },
        ]);
        if t == 1 {
            let route = need(&dev.pipes.route, "route_fast")?;
            d(
                dev.vk,
                rec,
                route,
                &[
                    Bind::all(&cs.router_logits),
                    Bind::all(&cs.route_probs),
                    Bind::all(&cs.route_ids),
                    Bind::all(&cs.wts),
                ],
                &push,
                [1, 1, 1],
            )
        } else {
            let route = need(&dev.pipes.route_t, "route_t")?;
            d(
                dev.vk,
                rec,
                route,
                &[
                    Bind::all(&cs.router_logits),
                    Bind::all(&cs.route_probs),
                    Bind::all(&cs.route_ids),
                    Bind::all(&cs.wts),
                ],
                &push,
                [tu, 1, 1],
            )
        }
    }

    /// The experts of one batch of a routed chunk, and the combine step with the last one (which writes `hidden`).
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, routes, batch, row count, last flag and the hidden buffer are all in scope"
    )]
    fn record_moe_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
        t: usize,
        last: bool,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        let (e, k, ff) = (self.e, self.n_expert_used, self.ff);
        let total_uses = routed.uses();
        let rows = need(&dev.pipes.rows, "rows gather_scatter")?;
        for &(id, ex) in held {
            let (cursor, n_rows) = routed.span(id);
            let n_vals = n_rows * e;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.norm2),
                    Bind::range(
                        cs.expert_idx.buffer(),
                        (cursor * 4) as u64,
                        (n_rows * 4) as u64,
                    ),
                    Bind::all(&cs.expert_x),
                ],
                &pc(&[e as u32, n_rows as u32, 0, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
            matvec_rows_shared(
                dev,
                &self.scratch,
                rec,
                &[(&ex.mats[0], &cs.g), (&ex.mats[1], &cs.u)],
                &cs.expert_x,
                n_rows,
            )?;
            silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, n_rows * ff)?;
            self.mv(dev, rec, &ex.mats[2], &cs.act, &cs.expert_out, n_rows)?;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.expert_out),
                    Bind::range(
                        cs.expert_idx.buffer(),
                        ((total_uses + cursor) * 4) as u64,
                        (n_rows * 4) as u64,
                    ),
                    Bind::all(&cs.down_all),
                ],
                &pc(&[e as u32, n_rows as u32, 1, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
        }
        if !last {
            return Ok(());
        }
        let combine = need(&dev.pipes.moe_combine_t, "moe_combine_t")?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(&cs.zero),
                Bind::all(&cs.zero),
                Bind::all(hidden),
            ],
            &pc(&[e as u32, k as u32, 0, 1, t as u32, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )
    }

    /// The prefix of a routed layer over `t` rows: the attention block, then the router and the route ids, which are
    /// copied to `route_host`. Nothing is submitted here; the caller ends and submits the recording.
    fn record_prefix(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        self.record_layer(dev, rec, t, hidden, table)?;
        let cs = &self.cs;
        let bytes = (4 * t * self.n_expert_used) as u64;
        dev.vk.copy_range(
            rec,
            Bind::range(&cs.route_ids, 0, bytes),
            Bind::range(cs.route_host.buffer(), 0, bytes),
            bytes,
        );
        dev.vk.barrier(rec);
        Ok(())
    }

    /// The route ids of the `t` rows of the last prefix, from `route_host`: valid once that submission has finished.
    fn read_route_ids(&self, t: usize) -> Result<Vec<Vec<usize>>, VkError> {
        let k = self.n_expert_used;
        let raw = self.cs.route_host.read(0, 4 * t * k)?;
        let ids: Vec<usize> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as usize)
            .collect();
        Ok(ids.chunks(k).map(<[usize]>::to_vec).collect())
    }
}

/// A `qwen3moe` or dense `qwen3` model on one native Vulkan device (queue items 4 and 7).
pub struct Qwen3Vk<'a> {
    model: Qwen3Moe<'a>,
    id: String,
    layers: Vec<Qwen3Layer<'a>>,
    /// `None` for dense `qwen3`.
    experts: Option<Experts>,
    set: &'a GgufSet,
    pipes: Pipes,
    head: Head,
    max_ctx: usize,
    pos: usize,
    /// The hidden rows of the chunk in flight: uploaded once per call, updated in place by every layer, read by the head.
    hidden: Buffer,
    /// The RoPE table of the chunk in flight (`head_dim` values per row), the same for every layer.
    rope: Buffer,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    vk: Vulkan,
}

impl<'a> Qwen3Vk<'a> {
    /// Loads a `qwen3moe` or dense `qwen3` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported model/kind/rope scaling, a shader or device allocation failure.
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
        let model = Qwen3Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.n_expert > 0 && (hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8) {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        if model.rope_scaling().kind != RopeScalingType::None {
            return Err(err(
                "rope scaling is not implemented for qwen3/qwen3moe on Vulkan",
            ));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let pipes = Pipes::load(&vk, false, true, hp.n_expert > 0, e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab, Role::Matrix)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(Qwen3Layer::load(&vk, set, &hp, il, max_ctx)?);
        }
        let head = Head::load(&vk, set, output, e)?;
        let rows = CHUNK3.max(PAD_ROWS);
        let hidden = vk.buffer(4 * (rows * e) as u64)?;
        let rope = vk.buffer(4 * (rows * hp.head_dim) as u64)?;
        // the experts last: what they may take is what the rest has left
        let experts = if hp.n_expert > 0 {
            let ff = hp.n_ff_exp;
            let tensors = (0..hp.n_layer)
                .map(|il| LayerExperts::gate_up_down(il, e, ff))
                .collect();
            let experts = Experts::new(
                set,
                |set, t, expert| {
                    prepare_checked(set, t, expert, "qwen3moe", |ty| Role::Matrix.allowed(ty))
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
        Ok(Self {
            model,
            id,
            layers,
            experts,
            set,
            pipes,
            head,
            max_ctx,
            pos: 0,
            hidden,
            rope,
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

    /// Routed experts per layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        CHUNK3
    }

    /// KV bytes the sequence holds at its current position (f32 cells).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.pos * self.model.hp.n_head_kv * self.model.hp.head_dim * 2 * 4 * self.layers.len()
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        1024 + self.pos * 4 + 8 * self.pos * width * self.layers.len()
    }

    /// Starts a new sequence: clears every layer's KV cache and the position.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        for layer in &mut self.layers {
            layer.reset(&self.vk)?;
        }
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
    }

    /// Checks a chunk of `t` rows and returns the bytes of its embedding rows `x` (for `hidden`) and of the RoPE table
    /// of positions `pos..pos + t` (for `rope`). Nothing is uploaded here: [`Self::run_chunk`] records the copies in its
    /// first submission. Every layer has the same head size and RoPE base, so one table serves them all.
    fn row_bytes(&self, x: &[f32], t: usize) -> Result<(Vec<u8>, Vec<u8>), VkError> {
        let (e, hd) = (self.model.hp.n_embd, self.model.hp.head_dim);
        if t == 0 || t > CHUNK3 {
            return Err(err(format!("a chunk holds 1..={CHUNK3} tokens, not {t}")));
        }
        if x.len() != t * e {
            return Err(err(format!(
                "input has {} values, expected {}",
                x.len(),
                t * e
            )));
        }
        if self.pos + t > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {} cells",
                self.pos, t, self.max_ctx
            )));
        }
        let mut table = Vec::with_capacity(t * hd);
        for i in 0..t {
            table.extend_from_slice(&rope_pairs(
                hd,
                (self.pos + i) as u32,
                self.model.hp.rope_base,
                None,
            ));
        }
        Ok((f32s(x), f32s(&table)))
    }

    /// Runs every layer over the `t` rows whose bytes `rows` came from [`Self::row_bytes`]; the output stays in
    /// `hidden`. With `want_logits`, the head then runs over the last row and its logits are returned.
    ///
    /// A dense model's layers and head go into one submission, which first copies `rows` in: nothing is read back
    /// between them, and the scratch buffers are per layer. A routed model takes one host wait per layer (ADR 0064,
    /// step A): the prefix of layer 0 is submitted first, with the copy of `rows` ahead of it; each layer's expert
    /// batches then run on its host-read route ids, and the last batch of a layer also records the next layer's prefix,
    /// or the head after the last layer. Either way `pos` advances only after the submission it depends on has finished.
    fn run_chunk(
        &mut self,
        t: usize,
        want_logits: bool,
        rows: &(Vec<u8>, Vec<u8>),
    ) -> Result<Option<Vec<f32>>, VkError> {
        let last_row = ((t - 1) * self.model.hp.n_embd * 4) as u64;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let upload = [
            (&self.hidden, 0u64, rows.0.as_slice()),
            (&self.rope, 0u64, rows.1.as_slice()),
        ];
        if self.experts.is_none() {
            let head_at = want_logits.then_some(last_row);
            let mut rec = self.vk.record()?;
            let res = self
                .vk
                .record_upload(&mut rec, &upload)
                .and_then(|()| self.record_dense(&dev, &mut rec, t, head_at))
                .and_then(|()| self.vk.finish(&rec))
                .and_then(|()| self.vk.submit(&rec));
            self.vk.free_recorder(rec);
            res?;
            for layer in &mut self.layers {
                layer.pos += t;
            }
            self.pos += t;
            return want_logits.then(|| self.head.read_logits()).transpose();
        }
        let n = self.layers.len();
        if n == 0 {
            return Err(err("the model has no layers"));
        }
        let Some(experts) = self.experts.as_ref() else {
            return Err(err("routed qwen3 layer has no experts"));
        };
        let k = self.model.hp.n_expert_used;
        let n_expert = self.model.hp.n_expert;
        let eps = self.model.hp.eps;
        let (hidden, rope, head_unit) = (&self.hidden, &self.rope, &self.head);
        submit_with(&self.vk, |rec| {
            self.vk.record_upload(rec, &upload)?;
            self.layers[0].record_prefix(&dev, rec, t, hidden, rope)
        })?;
        for il in 0..n {
            let ids = self.layers[il].read_route_ids(t)?;
            let routed = Routed::new(&ids, k, n_expert)?;
            self.layers[il]
                .cs
                .expert_idx
                .write(0, &routed.index_bytes(k))?;
            let next = il + 1;
            let mut chained = false;
            let layers = &self.layers;
            experts.run_batches(&self.vk, self.set, il, &routed, |held, last| {
                chained |= last;
                submit_with(&self.vk, |rec| {
                    layers[il].record_moe_routed(&dev, rec, &routed, held, t, last, hidden)?;
                    if !last {
                        Ok(())
                    } else if next < n {
                        layers[next].record_prefix(&dev, rec, t, hidden, rope)
                    } else if want_logits {
                        head_unit.record_rows(&dev, rec, hidden, last_row, eps)
                    } else {
                        Ok(())
                    }
                })
            })?;
            if !chained {
                return Err(err("no expert batch ran for a layer"));
            }
        }
        let logits = if want_logits {
            Some(self.head.read_logits()?)
        } else {
            None
        };
        for layer in &mut self.layers {
            layer.pos += t;
        }
        self.pos += t;
        Ok(logits)
    }

    /// Records every layer of a dense model over `t` rows, then the head over the row at byte offset `head_at`, if any.
    /// Every layer's `pos` is still the chunk's first position here: it advances only after the submission.
    fn record_dense(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        head_at: Option<u64>,
    ) -> Result<(), VkError> {
        for layer in &self.layers {
            layer.record_layer(dev, rec, t, &self.hidden, &self.rope)?;
        }
        match head_at {
            Some(offset) => {
                self.head
                    .record_rows(dev, rec, &self.hidden, offset, self.model.hp.eps)
            }
            None => Ok(()),
        }
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let rows = self.row_bytes(&x, 1)?;
        self.run_chunk(1, true, &rows)?
            .ok_or_else(|| err("the head produced no logits"))
    }

    /// Feeds a prompt chunk and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let e = self.model.hp.n_embd;
        let mut logits = None;
        let mut parts = tokens.chunks(CHUNK3).peekable();
        while let Some(part) = parts.next() {
            let t = part.len();
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                let row = self
                    .model
                    .embed(token)
                    .map_err(|e| err(format!("embed: {e}")))?;
                x.extend_from_slice(&row);
            }
            let rows = self.row_bytes(&x, t)?;
            logits = self.run_chunk(t, parts.peek().is_none(), &rows)?;
        }
        logits.ok_or_else(|| err("the prompt produced no logits"))
    }

    /// The sequence as the CPU engine's state: one f32 KV cache per layer.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        download_attn(&self.vk, &self.attn_kv(), self.pos)
    }

    /// Replaces the sequence with `st`; every layer must be an attention cache of `pos` whole f32 rows.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let pos = install_attn(&self.vk, &self.attn_kv(), st, self.max_ctx)?;
        for layer in &mut self.layers {
            layer.pos = pos;
        }
        self.pos = pos;
        Ok(())
    }

    fn attn_kv(&self) -> Vec<AttnKv<'_>> {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        self.layers
            .iter()
            .map(|l| AttnKv {
                kc: &l.cs.kc,
                vc: &l.cs.vc,
                width,
            })
            .collect()
    }

    /// The session as a `qwen3` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_qwen3(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_qwen3(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;
    use strata_testkit::parity::{set_of, worst_per_value as worst};
    use testkit::moe_trio::argmax;

    fn model_bytes(quantised: bool) -> Vec<u8> {
        testkit::tiny_qwen3moe_opts(
            11,
            &testkit::Qwen3Opts {
                quantised,
                ..testkit::Qwen3Opts::default()
            },
        )
    }

    fn dense_bytes(quantised: bool) -> Vec<u8> {
        testkit::tiny_qwen3_dense_opts(
            11,
            &testkit::Qwen3Opts {
                quantised,
                ..testkit::Qwen3Opts::default()
            },
        )
    }

    fn cpu_logits(model: &Qwen3Moe<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    // covers S19-R049, S19-R052
    #[test]
    fn synthetic_qwen3moe_decode_f32_and_q8_matches_cpu() {
        for quantised in [false, true] {
            let bytes = model_bytes(quantised);
            let set = set_of(&bytes);
            let model = Qwen3Moe::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Qwen3Vk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(got.len(), w.len());
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            let tol = if quantised { 2e-5 } else { 2e-4 };
            assert!(worst_rel < tol, "qwen3moe decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            assert!(worst(&again, &want[0]) < tol);
            eprintln!("qwen3moe quantised={quantised} decode worst rel {worst_rel:e}");
        }
    }

    // covers S19-R051
    #[test]
    fn synthetic_qwen3moe_tied_output_matches_cpu() {
        let bytes = testkit::tiny_qwen3moe_opts(
            7,
            &testkit::Qwen3Opts {
                quantised: true,
                omit: vec!["output.weight".into()],
                ..testkit::Qwen3Opts::default()
            },
        );
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let want = cpu_logits(&model, &[5, 17]);
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&[5, 17]).unwrap();
        assert_eq!(argmax(&got), argmax(&want[1]));
        let err = worst(&got, &want[1]);
        assert!(err < 2e-5, "tied output prefill error {err:e}");
    }

    #[test]
    fn synthetic_qwen3moe_prefill_and_slots_match_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-5, "prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_qwen3(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-5);
        let mut b = Qwen3Vk::open(&set, 16).unwrap();
        let (ids, logits) = b.load_slot(&slot_bytes).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot_bytes);
        let restored = b.step(42).unwrap();
        assert_eq!(worst(&restored, &got_next), 0.0);
        // A CPU slot restores on the device too.
        let mut cpu_fresh = model.new_state();
        let mut cpu_logits = Vec::new();
        for &tok in &tokens {
            cpu_logits = model.forward(&mut cpu_fresh, tok).unwrap();
        }
        let cpu_slot = Slot::encode_qwen3(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = Qwen3Vk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-5);
    }

    #[test]
    fn synthetic_qwen3moe_multi_chunk_prefill_matches_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNK3 + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Qwen3Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-5, "multi-chunk prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
    }

    #[test]
    fn synthetic_qwen3_dense_decode_matches_cpu() {
        for quantised in [false, true] {
            let bytes = dense_bytes(quantised);
            let set = set_of(&bytes);
            let model = Qwen3Moe::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Qwen3Vk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(got.len(), w.len());
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            let tol = if quantised { 2e-5 } else { 2e-4 };
            assert!(worst_rel < tol, "dense qwen3 decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            assert!(worst(&again, &want[0]) < tol);
            eprintln!("dense qwen3 quantised={quantised} decode worst rel {worst_rel:e}");
        }
    }

    #[test]
    fn synthetic_qwen3_dense_prefill_and_slots_match_cpu() {
        let bytes = dense_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-5, "dense prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_qwen3(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-5);
        let mut b = Qwen3Vk::open(&set, 16).unwrap();
        let (ids, logits) = b.load_slot(&slot_bytes).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        let restored = b.step(42).unwrap();
        assert_eq!(worst(&restored, &got_next), 0.0);
        let mut cpu_fresh = model.new_state();
        let mut cpu_logits = Vec::new();
        for &tok in &tokens {
            cpu_logits = model.forward(&mut cpu_fresh, tok).unwrap();
        }
        let cpu_slot = Slot::encode_qwen3(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = Qwen3Vk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-5);
        let long: Vec<u32> = (0..CHUNK3 + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &long).unwrap();
        let mut dev = Qwen3Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&long).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-5, "dense multi-chunk prefill error {err:e}");
    }

    #[test]
    fn synthetic_qwen3_dense_failed_submission_keeps_the_position() {
        let set = set_of(&dense_bytes(false));
        let mut clean = Qwen3Vk::open(&set, 16).unwrap();
        let want = clean.step(7).unwrap();
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let guard = testkit::faults::lock();
        testkit::faults::arm(testkit::faults::Fault::Record, 0, 1);
        let failed = dev.step(7);
        testkit::faults::disarm();
        drop(guard);
        assert!(
            failed.is_err(),
            "the injected recording failure must surface"
        );
        assert_eq!(dev.positions(), 0, "a failed step must not advance");
        let got = dev.step(7).unwrap();
        assert_eq!(dev.positions(), 1);
        assert_eq!(got, want, "a retry must match a clean engine bit for bit");
    }

    #[test]
    fn synthetic_qwen3_dense_step_has_one_forward_wait() {
        let set = set_of(&dense_bytes(false));
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the one forward submission, which also copies the rows in; the logits are read without a wait: none per layer
        assert_eq!(
            waits,
            1,
            "a dense step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn synthetic_qwen3moe_step_has_one_wait_per_layer() {
        let set = set_of(&model_bytes(true));
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the first submission (the rows copied in, then the prefix of layer 0), one submission per layer (the last of
        // each also carries the next prefix, or the head for the last layer); the logits are read without a wait: none
        // per routing step
        assert_eq!(
            waits,
            dev.n_layer() + 1,
            "a routed step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    // covers S19-R047
    #[test]
    fn qwen3_engine_refuses_another_architecture() {
        let other = testkit::tiny_qwen2moe_opts(11, &testkit::Qwen2Opts::default());
        let set = set_of(&other);
        let e = Qwen3Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}

#[cfg(test)]
mod make_room_tests {
    use strata_testkit::faults::{self, Fault};
    use strata_testkit::{self as testkit, require};

    use super::*;
    use crate::VkEngine;

    fn rows(e: &mut dyn VkEngine) -> Vec<Vec<f32>> {
        e.reset().unwrap();
        e.prefill(&[7, 19, 3, 42, 11, 5, 23, 31]).unwrap();
        (0..4).map(|t| e.step(t + 2).unwrap()).collect()
    }

    // covers S19-R185: a real shortage in the middle of a request is met by the pool, with the same logits
    #[test]
    fn a_card_that_refuses_new_slabs_mid_request_changes_no_logit() {
        if Vulkan::new().is_err() {
            require::missing("vulkan", "no Vulkan device");
            return;
        }
        let bytes = testkit::tiny_qwen3moe_opts(
            11,
            &testkit::Qwen3Opts {
                quantised: false,
                ..Default::default()
            },
        );
        let set = GgufSet::from_bytes(bytes).unwrap();
        let mut e = Qwen3Vk::open_pooled(&set, 32, u64::MAX).unwrap();
        let want = rows(&mut e);
        let total = e.expert_tier().unwrap().expert_total_bytes();
        let all = e.expert_tier().unwrap().expert_resident_slots();

        // from nothing to a third of the experts, then the budget for all of them with the rest not loaded
        let tier = e.expert_tier_mut().unwrap();
        tier.resize_expert_cache_bytes(0).unwrap();
        tier.resize_expert_cache_bytes(total / 3).unwrap();
        tier.preload_hottest(&[], usize::MAX).unwrap();
        tier.resize_expert_cache_bytes(total).unwrap();
        let held = tier.expert_resident_slots();
        assert!(held > 0 && held < all, "{held} of {all}");
        tier.take_expert_stats();
        // from here no video memory is admitted
        e.vk.floor.set(u64::MAX);
        let got = rows(&mut e);
        e.vk.floor.set(0);

        assert_eq!(got, want);
        let tier = e.expert_tier().unwrap();
        assert!(tier.take_expert_stats().misses > 0, "nothing was loaded");
        assert!(tier.expert_resident_slots() <= held);

        // the slab of all is refused: a slab of one is taken, and nothing has to be evicted or fail
        let _one = faults::lock();
        let tier = e.expert_tier_mut().unwrap();
        tier.resize_expert_cache_bytes(0).unwrap();
        tier.resize_expert_cache_bytes(total).unwrap();
        faults::arm(Fault::ExpertNoMemory, 0, 1);
        let got = rows(&mut e);
        assert_eq!(faults::disarm(), 1, "no slab was asked for");
        assert_eq!(got, want);
    }
}
