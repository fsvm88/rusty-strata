//! `qwen3moe` (queue item 4) and dense `qwen3` (queue item 7) on the native Vulkan layer: ungated GQA attention with
//! QK-norm and NEOX RoPE, then either a softmax-routed MoE feed-forward with no shared expert or a dense SwiGLU FFN. One
//! shared device and pipeline set for the whole model; batched 64-token chunks for prefill and single-token decode both
//! run through the same layer path. The matrices are F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (router F32);
//! cooperative prompt GEMMs run on production widths. Slots use the CPU engine's `qwen3` kind (`Slot::encode_qwen3`), so
//! sessions move between the CPU and Vulkan engines.

use std::marker::PhantomData;

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::model::{LayerState, SeqState};
use strata_engine::qwen3moe::{Qwen3Moe, Qwen3MoeHparams};
use strata_engine::rope::RopeScalingType;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, Pipes, bytes_f32, d, err, f32s, matvec_rows, pc, rmsnorm,
    rope_pairs, silu_mul_flat, vec_f32, zero,
};
use crate::weights::{PreparedKind, WKind, prep_rows};
use crate::{Bind, Buffer, Recorder, VkError, Vulkan};

const CHUNK3: usize = 64;

#[derive(Clone, Copy)]
enum Q3Role {
    Matrix,
    Router,
}

impl Q3Role {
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

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
    role: Q3Role,
) -> Result<Mat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?;
    if !role.allowed(info.ty) {
        return Err(err(format!(
            "{name}: {:?} is not supported as a {} weight for qwen3moe on Vulkan",
            info.ty,
            role.name()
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
    role: Q3Role,
) -> Result<Mat, VkError> {
    load_mat_ex(vk, set, name, cols, rows, None, role)
}

struct ExpertW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct Chunk3Scratch {
    x: Buffer,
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
    final_out: Buffer,
    router_logits: Buffer,
    route_probs: Buffer,
    route_ids: Buffer,
    wts: Buffer,
    down_all: Buffer,
    zero: Buffer,
    expert_x: Buffer,
    expert_out: Buffer,
    expert_idx: Buffer,
    kc: Buffer,
    vc: Buffer,
    cs: Buffer,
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
        n_rot: usize,
    ) -> Result<Self, VkError> {
        let t = CHUNK3.max(PAD_ROWS);
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        Ok(Self {
            x: b(t * e)?,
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
            final_out: b(t * e)?,
            router_logits: b(t * ne)?,
            route_probs: b(t * ne)?,
            route_ids: b(t * k)?,
            wts: b(t * k)?,
            down_all: b(t * k * e)?,
            zero: zero(vk, 4 * e as u64)?,
            expert_x: b(t * e)?,
            expert_out: b(t * e)?,
            expert_idx: b(2 * t * k)?,
            kc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
            vc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
            cs: b(t * n_rot.max(1))?,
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
    experts: Vec<ExpertW>,
    dense: Option<ExpertW>,
    scratch: ActScratch,
    cs: Chunk3Scratch,
    e: usize,
    n_expert: usize,
    n_expert_used: usize,
    eps: f32,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_base: f32,
    max_ctx: usize,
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
        let q = load_mat(vk, set, &t("attn_q.weight"), e, qdim, Q3Role::Matrix)?;
        let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim, Q3Role::Matrix)?;
        let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim, Q3Role::Matrix)?;
        let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e, Q3Role::Matrix)?;
        let q_norm = vec_f32(vk, set, &t("attn_q_norm.weight"), hd)?;
        let k_norm = vec_f32(vk, set, &t("attn_k_norm.weight"), hd)?;
        let (router, experts, dense_w) = if dense {
            let d = ExpertW {
                gate: load_mat(vk, set, &t("ffn_gate.weight"), e, ff, Q3Role::Matrix)?,
                up: load_mat(vk, set, &t("ffn_up.weight"), e, ff, Q3Role::Matrix)?,
                down: load_mat(vk, set, &t("ffn_down.weight"), ff, e, Q3Role::Matrix)?,
            };
            (None, Vec::new(), Some(d))
        } else {
            let router = load_mat(vk, set, &t("ffn_gate_inp.weight"), e, ne, Q3Role::Router)?;
            let mut experts = Vec::with_capacity(ne);
            for ex in 0..ne {
                experts.push(ExpertW {
                    gate: load_mat_ex(
                        vk,
                        set,
                        &t("ffn_gate_exps.weight"),
                        e,
                        ff,
                        Some((ex, ne)),
                        Q3Role::Matrix,
                    )?,
                    up: load_mat_ex(
                        vk,
                        set,
                        &t("ffn_up_exps.weight"),
                        e,
                        ff,
                        Some((ex, ne)),
                        Q3Role::Matrix,
                    )?,
                    down: load_mat_ex(
                        vk,
                        set,
                        &t("ffn_down_exps.weight"),
                        ff,
                        e,
                        Some((ex, ne)),
                        Q3Role::Matrix,
                    )?,
                });
            }
            (Some(router), experts, None)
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
            hd,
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
            experts,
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
            rope_base: hp.rope_base,
            max_ctx,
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

    fn record_attn(&self, dev: &Dev, rec: &mut Recorder, t: usize) -> Result<(), VkError> {
        let cs = &self.cs;
        let (e, nh, nkv, hd) = (self.e, self.n_head, self.n_head_kv, self.head_dim);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let tu = t as u32;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cs.x,
            &self.attn_norm,
            &cs.norm,
            e,
            t,
            self.eps,
        )?;
        self.mv(dev, rec, &self.q, &cs.norm, &cs.qraw, t)?;
        self.mv(dev, rec, &self.k, &cs.norm, &cs.kraw, t)?;
        self.mv(dev, rec, &self.v, &cs.norm, &cs.vraw, t)?;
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
        let rope = dev
            .pipes
            .rope
            .as_ref()
            .ok_or_else(|| err("rope_neox pipeline missing"))?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.qn), Bind::all(&cs.cs), Bind::all(&cs.qrot)],
            &pc(&[nh as u32, hd as u32, hd as u32, qdim as u32, 0, tu]),
            [(t * qdim).div_ceil(64).max(1) as u32, 1, 1],
        )?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.kn), Bind::all(&cs.cs), Bind::all(&cs.kc)],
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
                Bind::all(&cs.x),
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
        if let Some(dense) = &self.dense {
            let ff = dense.gate.rows;
            self.mv(dev, rec, &dense.gate, &cs.norm2, &cs.g, t)?;
            self.mv(dev, rec, &dense.up, &cs.norm2, &cs.u, t)?;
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
                    Bind::all(&cs.final_out),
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
            )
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
            )
        }
    }

    fn record_moe_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        ids_rows: &[Vec<usize>],
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        let t = ids_rows.len();
        let (e, k, ff) = (self.e, self.n_expert_used, self.experts[0].gate.rows);
        let mut groups: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (ti, ids) in ids_rows.iter().enumerate() {
            if ids.len() != k {
                return Err(err(format!(
                    "route returned {} experts for token {ti}, expected {k}",
                    ids.len()
                )));
            }
            for (slot, &id) in ids.iter().enumerate() {
                if id >= self.experts.len() {
                    return Err(err(format!(
                        "expert {id} outside {} experts",
                        self.experts.len()
                    )));
                }
                if let Some(g) = groups.iter_mut().find(|(gid, _)| *gid == id) {
                    g.1.push((ti, slot));
                } else {
                    groups.push((id, vec![(ti, slot)]));
                }
            }
        }
        groups.sort_by_key(|(id, _)| *id);
        let total_uses: usize = groups.iter().map(|(_, uses)| uses.len()).sum();
        let mut idx = Vec::with_capacity(2 * total_uses * 4);
        for (_, uses) in &groups {
            for &(ti, _) in uses {
                idx.extend_from_slice(&(ti as u32).to_le_bytes());
            }
        }
        for (_, uses) in &groups {
            for &(ti, slot) in uses {
                idx.extend_from_slice(&((ti * k + slot) as u32).to_le_bytes());
            }
        }
        dev.vk.upload(&cs.expert_idx, &idx)?;
        let rows = dev
            .pipes
            .rows
            .as_ref()
            .ok_or_else(|| err("rows gather_scatter pipeline missing"))?;
        let mut cursor = 0usize;
        for (id, uses) in &groups {
            let ex = &self.experts[*id];
            let n_rows = uses.len();
            let n_vals = n_rows * e;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.norm2),
                    Bind::range(&cs.expert_idx, (cursor * 4) as u64, (n_rows * 4) as u64),
                    Bind::all(&cs.expert_x),
                ],
                &pc(&[e as u32, n_rows as u32, 0, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
            self.mv(dev, rec, &ex.gate, &cs.expert_x, &cs.g, n_rows)?;
            self.mv(dev, rec, &ex.up, &cs.expert_x, &cs.u, n_rows)?;
            silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, n_rows * ff)?;
            self.mv(dev, rec, &ex.down, &cs.act, &cs.expert_out, n_rows)?;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.expert_out),
                    Bind::range(
                        &cs.expert_idx,
                        ((total_uses + cursor) * 4) as u64,
                        (n_rows * 4) as u64,
                    ),
                    Bind::all(&cs.down_all),
                ],
                &pc(&[e as u32, n_rows as u32, 1, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
            cursor += n_rows;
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
                Bind::all(&cs.zero),
                Bind::all(&cs.zero),
                Bind::all(&cs.final_out),
            ],
            &pc(&[e as u32, k as u32, 0, 1, t as u32, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )
    }

    pub(crate) fn forward_chunk(
        &mut self,
        dev: &Dev,
        x: &[f32],
        t: usize,
    ) -> Result<Vec<f32>, VkError> {
        if t == 0 || t > CHUNK3 {
            return Err(err(format!("a chunk holds 1..={CHUNK3} tokens, not {t}")));
        }
        if x.len() != t * self.e {
            return Err(err(format!(
                "input has {} values, expected {}",
                x.len(),
                t * self.e
            )));
        }
        if self.pos + t > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {} cells",
                self.pos, t, self.max_ctx
            )));
        }
        dev.vk.upload(&self.cs.x, &f32s(x))?;
        let mut table = Vec::with_capacity(t * self.head_dim);
        for i in 0..t {
            table.extend_from_slice(&rope_pairs(
                self.head_dim,
                (self.pos + i) as u32,
                self.rope_base,
                None,
            ));
        }
        dev.vk.upload(&self.cs.cs, &f32s(&table))?;
        let mut rec = dev.vk.record()?;
        let res = self
            .record_attn(dev, &mut rec, t)
            .and_then(|()| self.record_moe_prep(dev, &mut rec, t))
            .and_then(|()| dev.vk.finish(&rec))
            .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        res?;
        if self.dense.is_none() {
            let k = self.n_expert_used;
            let raw = dev.vk.download(&self.cs.route_ids, (4 * t * k) as u64)?;
            let vals: Vec<usize> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c) as usize)
                .collect();
            let ids_rows: Vec<Vec<usize>> = vals.chunks(k).map(<[usize]>::to_vec).collect();
            let mut rec = dev.vk.record()?;
            let res = self
                .record_moe_routed(dev, &mut rec, &ids_rows)
                .and_then(|()| dev.vk.finish(&rec))
                .and_then(|()| dev.vk.submit(&rec));
            dev.vk.free_recorder(rec);
            res?;
        }
        let raw = dev
            .vk
            .download(&self.cs.final_out, (4 * t * self.e) as u64)?;
        let out = bytes_f32(&raw);
        self.pos += t;
        Ok(out)
    }
}

/// A `qwen3moe` or dense `qwen3` model on one native Vulkan device (queue items 4 and 7).
pub struct Qwen3Vk<'a> {
    model: Qwen3Moe<'a>,
    id: String,
    layers: Vec<Qwen3Layer<'a>>,
    pipes: Pipes,
    output_norm: Buffer,
    output: Mat,
    head_x: Buffer,
    head_normed: Buffer,
    head_scratch: ActScratch,
    logits: Buffer,
    max_ctx: usize,
    pos: usize,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    vk: Vulkan,
}

impl<'a> Qwen3Vk<'a> {
    /// Loads a `qwen3moe` or dense `qwen3` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported model/kind/rope scaling, a shader or device allocation failure.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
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
        let output_norm = vec_f32(&vk, set, "output_norm.weight", e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab, Q3Role::Matrix)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(Qwen3Layer::load(&vk, set, &hp, il, max_ctx)?);
        }
        let head_x = zero(&vk, 4 * e as u64)?;
        let head_normed = zero(&vk, 4 * e as u64)?;
        let head_scratch = ActScratch::new(&vk, e, 1)?;
        let logits = zero(&vk, 4 * hp.n_vocab as u64)?;
        let id = set.model_id().to_string();
        Ok(Self {
            model,
            id,
            layers,
            pipes,
            output_norm,
            output,
            head_x,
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

    fn run_layers(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        let mut x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        for layer in &mut self.layers {
            x = layer.forward_chunk(&dev, &x, 1)?;
        }
        self.pos += 1;
        Ok(x)
    }

    fn head(&self, dev: &Dev, x: &[f32]) -> Result<Vec<f32>, VkError> {
        let hp = &self.model.hp;
        dev.vk.upload(&self.head_x, &f32s(x))?;
        let mut rec = dev.vk.record()?;
        let res = rmsnorm(
            dev.vk,
            &mut rec,
            &dev.pipes.rmsnorm,
            &self.head_x,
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
        Ok(bytes_f32(&raw))
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        let x = self.run_layers(token)?;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        self.head(&dev, &x)
    }

    /// Feeds a prompt chunk and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let e = self.model.hp.n_embd;
        let mut last = Vec::new();
        for part in tokens.chunks(CHUNK3) {
            let t = part.len();
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                let row = self
                    .model
                    .embed(token)
                    .map_err(|e| err(format!("embed: {e}")))?;
                x.extend_from_slice(&row);
            }
            {
                let dev = Dev {
                    vk: &self.vk,
                    pipes: &self.pipes,
                };
                for layer in &mut self.layers {
                    x = layer.forward_chunk(&dev, &x, t)?;
                }
            }
            last = x[(t - 1) * e..t * e].to_vec();
            self.pos += t;
        }
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        self.head(&dev, &last)
    }

    /// The sequence as the CPU engine's state: one f32 KV cache per layer.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let cells = self.pos * width;
        let mut parts: Vec<(&Buffer, u64)> = Vec::new();
        for layer in &self.layers {
            if cells > 0 {
                parts.push((&layer.cs.kc, (4 * cells) as u64));
                parts.push((&layer.cs.vc, (4 * cells) as u64));
            }
        }
        let mut got = self.vk.download_many(&parts)?.into_iter();
        let mut layers = Vec::with_capacity(self.layers.len());
        for _ in &self.layers {
            let (k, v) = if cells > 0 {
                (
                    bytes_f32(&got.next().unwrap_or_default()),
                    bytes_f32(&got.next().unwrap_or_default()),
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
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// Replaces the sequence with `st`; every layer must be an attention cache of `pos` whole f32 rows.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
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
        for (il, ls) in st.layers.iter().enumerate() {
            let LayerState::Attn(c) = ls else {
                return Err(err(format!("layer {il} is not an attention cache")));
            };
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
        let vk = &self.vk;
        for (il, (layer, ls)) in self.layers.iter_mut().zip(&st.layers).enumerate() {
            let LayerState::Attn(c) = ls else {
                return Err(err(format!("layer {il} is not an attention cache")));
            };
            if pos == 0 {
                vk.fill_zero(&layer.cs.kc)?;
                vk.fill_zero(&layer.cs.vc)?;
            } else {
                let k = c.k.as_f32();
                let v = c.v.as_f32();
                vk.upload(&layer.cs.kc, &f32s(&k))?;
                vk.upload(&layer.cs.vc, &f32s(&v))?;
            }
            layer.pos = pos;
        }
        self.pos = pos;
        Ok(())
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

    fn set_of(bytes: &[u8]) -> GgufSet {
        GgufSet::from_bytes(bytes.to_vec()).unwrap()
    }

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

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(y.abs()).max(1.0))
        })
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
    fn qwen3_engine_refuses_bad_tokens_context_and_empty_prefill() {
        let bytes = model_bytes(false);
        let set = set_of(&bytes);
        let mut dev = Qwen3Vk::open(&set, 2).unwrap();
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
        assert!(
            dev.prefill(&[3])
                .unwrap_err()
                .to_string()
                .contains("context")
        );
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

    // covers S19-R047
    #[test]
    fn qwen3_engine_refuses_another_architecture() {
        let other = testkit::tiny_qwen2moe_opts(11, &testkit::Qwen2Opts::default());
        let set = set_of(&other);
        let e = Qwen3Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}
