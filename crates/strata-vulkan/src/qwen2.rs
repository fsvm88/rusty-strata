//! `qwen2moe` on the native Vulkan layer (queue item 5): ungated GQA attention with QKV biases and NEOX RoPE (no QK-norm),
//! then a softmax-routed MoE feed-forward (weights not renormalised) with a sigmoid-gated shared expert. One shared device
//! and pipeline set for the whole model; batched 64-token chunks for prefill and single-token decode both run through the
//! same layer path. The matrices are F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (router F32); cooperative prompt
//! GEMMs run on production widths. Slots use the CPU engine's `qwen2` kind (`Slot::encode_qwen2`), so sessions move
//! between the CPU and Vulkan engines.

use std::marker::PhantomData;

use strata_engine::model::SeqState;
use strata_engine::qwen2moe::{Qwen2Moe, Qwen2MoeHparams};
use strata_engine::rope::RopeScalingType;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::pooled::{ExpertW, Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, Pipes, d, err, f32s, matvec_rows, pc, rmsnorm, rope_pairs,
    silu_mul_flat, vec_f32, zero,
};
use crate::seq::{
    AttnKv, Head, MatShape, WeightRule, download_attn, install_attn, load_checked, validate_tokens,
};
use crate::weights::WKind;
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

const CHUNK2: usize = 64;

#[derive(Clone, Copy)]
enum Q2Role {
    Matrix,
    Router,
}

impl Q2Role {
    fn allowed(self, ty: GgmlType) -> bool {
        match self {
            Self::Matrix => matches!(
                ty,
                GgmlType::F32
                    | GgmlType::F16
                    | GgmlType::Bf16
                    | GgmlType::Q8_0
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Q5_0
                    | GgmlType::Iq4Xs
                    | GgmlType::Iq4Nl
            ),
            Self::Router => ty == GgmlType::F32,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Matrix => "matrix",
            Self::Router => "F32 router",
        }
    }
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: Q2Role,
) -> Result<Mat, VkError> {
    let shape = MatShape {
        cols,
        rows,
        base_row: 0,
        expert: None,
    };
    let rule = WeightRule {
        arch: "qwen2moe",
        role: role.name(),
        allowed: &|ty| role.allowed(ty),
    };
    load_checked(vk, set, name, shape, &rule)
}

struct Chunk2Scratch {
    norm: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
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
    sh_out: Buffer,
    sg: Buffer,
    expert_x: Buffer,
    expert_out: Buffer,
    /// Written by the host (the row indices of each expert batch), never read back.
    expert_idx: HostBuffer,
    /// The route ids of the chunk, copied here by the prefix; the host reads them after that submission.
    route_host: HostBuffer,
    kc: Buffer,
    vc: Buffer,
}

impl Chunk2Scratch {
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
        shff: usize,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let t = CHUNK2.max(PAD_ROWS);
        let max_ff = ff.max(shff);
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        Ok(Self {
            norm: b(t * e)?,
            qraw: b(t * qdim)?,
            kraw: b(t * kvdim)?,
            vraw: b(t * kvdim)?,
            qrot: b(t * qdim)?,
            att: b(t * qdim)?,
            mixed: b(t * e)?,
            residual: b(t * e)?,
            norm2: b(t * e)?,
            g: b(t * max_ff)?,
            u: b(t * max_ff)?,
            act: b(t * max_ff)?,
            router_logits: b(t * ne)?,
            route_probs: b(t * ne)?,
            route_ids: b(t * k)?,
            wts: b(t * k)?,
            down_all: b(t * k * e)?,
            sh_out: b(t * e)?,
            sg: b(t)?,
            expert_x: b(t * e)?,
            expert_out: b(t * e)?,
            expert_idx: vk.device_buffer_mapped((8 * t * k) as u64)?,
            route_host: vk.host_readback_mapped((4 * t * k) as u64)?,
            kc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
            vc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
        })
    }
}

struct Qwen2Layer<'a> {
    attn_norm: Buffer,
    ffn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    bq: Option<Buffer>,
    bk: Option<Buffer>,
    bv: Option<Buffer>,
    router: Mat,
    ff: usize,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    sh_gate_inp: Mat,
    n_ff_shexp: usize,
    scratch: ActScratch,
    cs: Chunk2Scratch,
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

fn opt_vec_f32(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    len: usize,
) -> Result<Option<Buffer>, VkError> {
    if set.tensor_info(name).is_none() {
        Ok(None)
    } else {
        Ok(Some(vec_f32(vk, set, name, len)?))
    }
}

fn add_bias_rows(
    dev: &Dev,
    rec: &mut Recorder,
    x: &Buffer,
    b: &Buffer,
    rows: usize,
    cols: usize,
) -> Result<(), VkError> {
    let n = rows * cols;
    d(
        dev.vk,
        rec,
        &dev.pipes.bias,
        &[Bind::all(x), Bind::all(b)],
        &pc(&[cols as u32, rows as u32]),
        [(n as u32).div_ceil(256).max(1), 1, 1],
    )
}

impl<'a> Qwen2Layer<'a> {
    fn load(
        vk: &Vulkan,
        set: &'a GgufSet,
        hp: &Qwen2MoeHparams,
        il: usize,
        max_ctx: usize,
    ) -> Result<Self, VkError> {
        let e = hp.n_embd;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let ff = hp.n_ff_exp;
        let ne = hp.n_expert;
        let t = |s: &str| format!("blk.{il}.{s}");
        let attn_norm = vec_f32(vk, set, &t("attn_norm.weight"), e)?;
        let ffn_norm = vec_f32(vk, set, &t("ffn_norm.weight"), e)?;
        let q = load_mat(vk, set, &t("attn_q.weight"), e, qdim, Q2Role::Matrix)?;
        let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim, Q2Role::Matrix)?;
        let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim, Q2Role::Matrix)?;
        let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e, Q2Role::Matrix)?;
        let bq = opt_vec_f32(vk, set, &t("attn_q.bias"), qdim)?;
        let bk = opt_vec_f32(vk, set, &t("attn_k.bias"), kvdim)?;
        let bv = opt_vec_f32(vk, set, &t("attn_v.bias"), kvdim)?;
        let router = load_mat(vk, set, &t("ffn_gate_inp.weight"), e, ne, Q2Role::Router)?;
        let shff = hp.n_ff_shexp;
        let sh_gate = load_mat(
            vk,
            set,
            &t("ffn_gate_shexp.weight"),
            e,
            shff,
            Q2Role::Matrix,
        )?;
        let sh_up = load_mat(vk, set, &t("ffn_up_shexp.weight"), e, shff, Q2Role::Matrix)?;
        let sh_down = load_mat(
            vk,
            set,
            &t("ffn_down_shexp.weight"),
            shff,
            e,
            Q2Role::Matrix,
        )?;
        let sh_gate_inp = Mat {
            buf: vec_f32(vk, set, &t("ffn_gate_inp_shexp.weight"), e)?,
            rows: 1,
            cols: e,
            kind: WKind::F32,
            round: None,
        };
        let max_cols = e.max(qdim).max(kvdim).max(ff).max(shff);
        let scratch = ActScratch::new(vk, max_cols, PAD_ROWS)?;
        let cs = Chunk2Scratch::new(vk, max_ctx, e, qdim, kvdim, ff, shff, ne, hp.n_expert_used)?;
        Ok(Self {
            attn_norm,
            ffn_norm,
            q,
            k,
            v,
            o,
            bq,
            bk,
            bv,
            router,
            ff,
            sh_gate,
            sh_up,
            sh_down,
            sh_gate_inp,
            n_ff_shexp: shff,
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
        self.mv(dev, rec, &self.q, &cs.norm, &cs.qraw, t)?;
        self.mv(dev, rec, &self.k, &cs.norm, &cs.kraw, t)?;
        self.mv(dev, rec, &self.v, &cs.norm, &cs.vraw, t)?;
        if let Some(b) = &self.bq {
            add_bias_rows(dev, rec, &cs.qraw, b, t, qdim)?;
        }
        if let Some(b) = &self.bk {
            add_bias_rows(dev, rec, &cs.kraw, b, t, kvdim)?;
        }
        if let Some(b) = &self.bv {
            add_bias_rows(dev, rec, &cs.vraw, b, t, kvdim)?;
        }
        let rope = dev
            .pipes
            .rope
            .as_ref()
            .ok_or_else(|| err("rope_neox pipeline missing"))?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.qraw), Bind::all(table), Bind::all(&cs.qrot)],
            &pc(&[nh as u32, hd as u32, hd as u32, qdim as u32, 0, tu]),
            [(t * qdim).div_ceil(64).max(1) as u32, 1, 1],
        )?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.kraw), Bind::all(table), Bind::all(&cs.kc)],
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
        let copy = dev
            .pipes
            .copy_rows
            .as_ref()
            .ok_or_else(|| err("copy_rows pipeline missing"))?;
        d(
            dev.vk,
            rec,
            copy,
            &[Bind::all(&cs.vraw), Bind::all(&cs.vc)],
            &pc(&[(t * kvdim) as u32, kvdim as u32, self.pos as u32]),
            [((t * kvdim) as u32).div_ceil(256).max(1), 1, 1],
        )?;
        let attn = dev
            .pipes
            .attention
            .as_ref()
            .ok_or_else(|| err("attention_prompt pipeline missing"))?;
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

    fn record_moe_prep(&self, dev: &Dev, rec: &mut Recorder, t: usize) -> Result<(), VkError> {
        let cs = &self.cs;
        let tu = t as u32;
        self.mv(dev, rec, &self.router, &cs.norm2, &cs.router_logits, t)?;
        let push = pc(&[
            self.n_expert as u32,
            self.n_expert_used as u32,
            0,
            if t == 1 { 0 } else { tu },
        ]);
        if t == 1 {
            let route = dev
                .pipes
                .route
                .as_ref()
                .ok_or_else(|| err("route_fast pipeline missing"))?;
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
            )?;
        } else {
            let route = dev
                .pipes
                .route_t
                .as_ref()
                .ok_or_else(|| err("route_t pipeline missing"))?;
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
            )?;
        }
        self.mv(dev, rec, &self.sh_gate, &cs.norm2, &cs.g, t)?;
        self.mv(dev, rec, &self.sh_up, &cs.norm2, &cs.u, t)?;
        silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, t * self.n_ff_shexp)?;
        self.mv(dev, rec, &self.sh_down, &cs.act, &cs.sh_out, t)?;
        self.mv(dev, rec, &self.sh_gate_inp, &cs.norm2, &cs.sg, t)
    }

    /// The prefix of the layer over `t` rows: attention, then the router and the shared expert, then the route ids copied
    /// to `route_host`. Nothing is submitted here; the caller ends and submits the recording.
    fn record_prefix(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        self.record_attn(dev, rec, t, hidden, table)?;
        self.record_moe_prep(dev, rec, t)?;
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
        let rows = dev
            .pipes
            .rows
            .as_ref()
            .ok_or_else(|| err("rows gather_scatter pipeline missing"))?;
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
            self.mv(dev, rec, &ex.mats[0], &cs.expert_x, &cs.g, n_rows)?;
            self.mv(dev, rec, &ex.mats[1], &cs.expert_x, &cs.u, n_rows)?;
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
        let combine = dev
            .pipes
            .moe_combine_t
            .as_ref()
            .ok_or_else(|| err("moe_combine_t pipeline missing"))?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(&cs.sh_out),
                Bind::all(&cs.sg),
                Bind::all(hidden),
            ],
            &pc(&[e as u32, k as u32, 1, 1, t as u32, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )
    }
}

/// Records with `f`, then ends and submits the recording and waits for it; the recorder is freed on every path.
fn submit_with(
    vk: &Vulkan,
    f: impl FnOnce(&mut Recorder) -> Result<(), VkError>,
) -> Result<(), VkError> {
    let mut rec = vk.record()?;
    let res = f(&mut rec)
        .and_then(|()| vk.finish(&rec))
        .and_then(|()| vk.submit(&rec));
    vk.free_recorder(rec);
    res
}

/// A `qwen2moe` model on one native Vulkan device (queue item 5).
pub struct Qwen2Vk<'a> {
    model: Qwen2Moe<'a>,
    id: String,
    layers: Vec<Qwen2Layer<'a>>,
    experts: Experts,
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

impl<'a> Qwen2Vk<'a> {
    /// Loads a `qwen2moe` file for at most `max_ctx` tokens.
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
        let model = Qwen2Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8 {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        if model.rope_scaling().kind != RopeScalingType::None {
            return Err(err(
                "rope scaling is not implemented for qwen2moe on Vulkan",
            ));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let pipes = Pipes::load(&vk, false, true, true, e)?;
        let output = load_mat(&vk, set, "output.weight", e, hp.n_vocab, Q2Role::Matrix)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(Qwen2Layer::load(&vk, set, &hp, il, max_ctx)?);
        }
        let head = Head::load(&vk, set, output, e)?;
        let rows = CHUNK2.max(PAD_ROWS);
        let hidden = vk.buffer(4 * (rows * e) as u64)?;
        let rope = vk.buffer(4 * (rows * hp.head_dim) as u64)?;
        // the experts last: what they may take is what the rest has left
        let ff = hp.n_ff_exp;
        let tensors = (0..hp.n_layer)
            .map(|il| LayerExperts::gate_up_down(il, e, ff))
            .collect();
        let experts = Experts::new(
            set,
            |set, t, expert| {
                prepare_checked(set, t, expert, "qwen2moe", |ty| Q2Role::Matrix.allowed(ty))
            },
            hp.n_expert,
            tensors,
            expert_budget,
        )?;
        experts.fill_all(&vk, set)?;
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
        Some((&self.vk, self.set, &self.experts))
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
        CHUNK2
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

    /// Checks a chunk of `t` rows, then uploads its embedding rows `x` into `hidden` and the RoPE table of positions
    /// `pos..pos + t` into `rope`, in one submission. Every layer has the same head size and RoPE base, so one table
    /// serves them all.
    fn upload_rows(&self, x: &[f32], t: usize) -> Result<(), VkError> {
        let (e, hd) = (self.model.hp.n_embd, self.model.hp.head_dim);
        if t == 0 || t > CHUNK2 {
            return Err(err(format!("a chunk holds 1..={CHUNK2} tokens, not {t}")));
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
        let (x_bytes, table_bytes) = (f32s(x), f32s(&table));
        self.vk.upload_many_separate(&[
            (&self.hidden, 0, x_bytes.as_slice()),
            (&self.rope, 0, table_bytes.as_slice()),
        ])
    }

    /// Runs every layer over the `t` rows uploaded by [`Self::upload_rows`] (the output stays in `hidden`), with one
    /// host wait per layer (ADR 0064, step A). The prefix of layer 0 is submitted first. Each layer's expert batches
    /// then run on the host-read route ids; the last batch of a layer also records the prefix of the next layer, and
    /// after the last layer the head over row `head` (when given), so that submission is the layer's only wait.
    /// Returns the logits when `head` is given. Positions advance only once every submission has finished.
    fn run_chunk(&mut self, t: usize, head: Option<u64>) -> Result<Option<Vec<f32>>, VkError> {
        let n = self.layers.len();
        if n == 0 {
            return Err(err("the model has no layers"));
        }
        let k = self.model.hp.n_expert_used;
        let n_expert = self.model.hp.n_expert;
        let eps = self.model.hp.eps;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let (hidden, rope, head_unit) = (&self.hidden, &self.rope, &self.head);
        submit_with(&self.vk, |rec| {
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
            let (layers, experts) = (&self.layers, &self.experts);
            experts.run_batches(&self.vk, self.set, il, &routed, |held, last| {
                chained |= last;
                submit_with(&self.vk, |rec| {
                    layers[il].record_moe_routed(&dev, rec, &routed, held, t, last, hidden)?;
                    if !last {
                        Ok(())
                    } else if next < n {
                        layers[next].record_prefix(&dev, rec, t, hidden, rope)
                    } else if let Some(offset) = head {
                        head_unit.record_rows(&dev, rec, hidden, offset, eps)
                    } else {
                        Ok(())
                    }
                })
            })?;
            if !chained {
                return Err(err("no expert batch ran for a layer"));
            }
        }
        let logits = match head {
            Some(_) => Some(self.head.read_logits(&dev)?),
            None => None,
        };
        for layer in &mut self.layers {
            layer.pos += t;
        }
        self.pos += t;
        Ok(logits)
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
        self.upload_rows(&x, 1)?;
        self.run_chunk(1, Some(0))?
            .ok_or_else(|| err("the head did not run"))
    }

    /// Feeds a prompt chunk and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let e = self.model.hp.n_embd;
        let mut logits = None;
        for (i, part) in tokens.chunks(CHUNK2).enumerate() {
            let t = part.len();
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                let row = self
                    .model
                    .embed(token)
                    .map_err(|e| err(format!("embed: {e}")))?;
                x.extend_from_slice(&row);
            }
            self.upload_rows(&x, t)?;
            // only the last chunk feeds the head: its last row holds the logits' token
            let last_chunk = i * CHUNK2 + t == tokens.len();
            let head = last_chunk.then(|| ((t - 1) * e * 4) as u64);
            logits = self.run_chunk(t, head)?;
        }
        logits.ok_or_else(|| err("no tokens to run"))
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

    /// The session as a `qwen2` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_qwen2(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_qwen2(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;
    use testkit::moe_trio::argmax;

    fn set_of(bytes: &[u8]) -> GgufSet {
        GgufSet::from_bytes(bytes.to_vec()).unwrap()
    }

    fn model_bytes(quantised: bool) -> Vec<u8> {
        testkit::tiny_qwen2moe_opts(
            11,
            &testkit::Qwen2Opts {
                quantised,
                ..testkit::Qwen2Opts::default()
            },
        )
    }

    fn cpu_logits(model: &Qwen2Moe<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(y.abs()).max(1.0))
        })
    }

    // covers S19-R052
    #[test]
    fn synthetic_qwen2moe_decode_f32_and_q8_matches_cpu() {
        for quantised in [false, true] {
            let bytes = model_bytes(quantised);
            let set = set_of(&bytes);
            let model = Qwen2Moe::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Qwen2Vk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(got.len(), w.len());
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            let tol = if quantised { 2e-5 } else { 2e-4 };
            assert!(worst_rel < tol, "qwen2moe decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            assert!(worst(&again, &want[0]) < tol);
            eprintln!("qwen2moe quantised={quantised} decode worst rel {worst_rel:e}");
        }
    }

    #[test]
    fn qwen2_engine_requires_an_untied_output() {
        let bytes = testkit::tiny_qwen2moe_opts(
            7,
            &testkit::Qwen2Opts {
                quantised: true,
                omit: vec!["output.weight".into()],
                ..testkit::Qwen2Opts::default()
            },
        );
        let set = set_of(&bytes);
        assert!(Qwen2Moe::load(&set).is_err());
        let e = Qwen2Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("output.weight") || e.contains("model:"), "{e}");
    }

    #[test]
    fn synthetic_qwen2moe_prefill_and_slots_match_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen2Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Qwen2Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-5, "prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_qwen2(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-5);
        let mut b = Qwen2Vk::open(&set, 16).unwrap();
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
        let cpu_slot = Slot::encode_qwen2(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = Qwen2Vk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-5);
    }

    #[test]
    fn synthetic_qwen2moe_multi_chunk_prefill_matches_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen2Moe::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNK2 + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Qwen2Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-5, "multi-chunk prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
    }

    #[test]
    fn synthetic_qwen2moe_step_has_one_wait_per_layer() {
        let set = set_of(&model_bytes(true));
        let mut dev = Qwen2Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the staged upload, the prefix of layer 0, one submission per layer (the last of each also carries the next
        // prefix, or the head for the last layer), and the logits readback: none per routing step
        assert_eq!(
            waits,
            dev.n_layer() + 3,
            "a step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn qwen2_engine_refuses_another_architecture() {
        let dense = testkit::tiny_qwen3_dense_opts(11, &testkit::Qwen2Opts::default());
        let set = set_of(&dense);
        let e = Qwen2Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}
