//! Attention block and chunk scratch shared by the routed-MoE Vulkan engines: `qwen3`/`qwen3moe` (and dense `qwen3`),
//! `qwen2moe` and `mixtral`. The three record the same GQA attention for a chunk of `t` rows: RMS norm, the Q/K/V
//! projections, the step after them, RoPE on q and k, the cache writes, then the prompt attention. What differs between
//! them is data and is carried as data here ([`QkStep`], [`RopeKind`], [`ChunkShape`]); each engine keeps its own layer
//! and its own public type.

use crate::pooled::{ExpertW, Routed};
use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, d, err, matvec_rows, matvec_rows_shared, need, pc, rmsnorm,
    silu_mul_flat, zero,
};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

/// The step between the Q/K/V projections and RoPE. Its weights are in [`AttnWeights`]; they are kept there rather than
/// in the variants so the enum stays small (clippy's `large_enum_variant` rejects a buffer-sized payload).
#[derive(Clone, Copy)]
pub(crate) enum QkStep {
    /// Qwen3 QK-norm: an RMS norm of each head of q and of k. Uses `q_norm` and `k_norm`.
    Norm,
    /// Qwen2 and Mixtral: an optional bias per projection. Uses `bq`, `bk` and `bv`.
    Bias,
}

/// The RoPE kernel for q and k. Qwen3 and Qwen2 use `rope_neox`; Mixtral uses `rope_norm`.
#[derive(Clone, Copy)]
pub(crate) enum RopeKind {
    Neox,
    Norm,
}

/// The attention weights of one layer, with the dimensions they were loaded with.
pub(crate) struct AttnWeights {
    pub(crate) attn_norm: Buffer,
    /// Applied to the residual at the end of the attention block, so it is read by [`record_attn`] and not by the FFN.
    pub(crate) ffn_norm: Buffer,
    pub(crate) q: Mat,
    pub(crate) k: Mat,
    pub(crate) v: Mat,
    pub(crate) o: Mat,
    pub(crate) qk: QkStep,
    /// QK-norm weights (`head_dim` entries each), present exactly when `qk` is [`QkStep::Norm`].
    pub(crate) q_norm: Option<Buffer>,
    pub(crate) k_norm: Option<Buffer>,
    /// Projection biases, present when `qk` is [`QkStep::Bias`]. Each is `None` where the file has no such tensor.
    pub(crate) bq: Option<Buffer>,
    pub(crate) bk: Option<Buffer>,
    pub(crate) bv: Option<Buffer>,
    pub(crate) rope: RopeKind,
    pub(crate) e: usize,
    pub(crate) n_head: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) eps: f32,
}

/// The buffers of a shared expert (Qwen2-MoE): its output and its sigmoid gate, one value per row.
pub(crate) struct SharedBufs {
    pub(crate) out: Buffer,
    pub(crate) gate: Buffer,
}

/// What a [`ChunkScratch`] is sized for. Every engine fills this from its hyper-parameters.
pub(crate) struct ChunkShape {
    /// Rows per chunk before padding to `PAD_ROWS`.
    pub(crate) chunk: usize,
    pub(crate) max_ctx: usize,
    pub(crate) e: usize,
    pub(crate) qdim: usize,
    pub(crate) kvdim: usize,
    /// The routed expert width.
    pub(crate) ff: usize,
    /// Router width (experts). Callers pass at least 1, so the buffers are never empty for a dense layer.
    pub(crate) ne: usize,
    /// Experts per token. Callers pass at least 1.
    pub(crate) k: usize,
    /// Width of the shared expert, when the architecture has one. Sizes the gate/up buffers with `ff`.
    pub(crate) shared_ff: Option<usize>,
    /// QK-norm (Qwen3): the normalised q and k need their own buffers. Otherwise RoPE reads the raw projections.
    pub(crate) qk_norm: bool,
}

/// Per-chunk scratch of one layer. Buffers an architecture does not use are not allocated: `qn`/`kn` exist only with
/// QK-norm, `shared` only with a shared expert, and `zero` only without one.
pub(crate) struct ChunkScratch {
    pub(crate) norm: Buffer,
    pub(crate) qraw: Buffer,
    pub(crate) kraw: Buffer,
    pub(crate) vraw: Buffer,
    pub(crate) qn: Option<Buffer>,
    pub(crate) kn: Option<Buffer>,
    pub(crate) qrot: Buffer,
    pub(crate) att: Buffer,
    pub(crate) mixed: Buffer,
    pub(crate) residual: Buffer,
    pub(crate) norm2: Buffer,
    pub(crate) g: Buffer,
    pub(crate) u: Buffer,
    pub(crate) act: Buffer,
    pub(crate) router_logits: Buffer,
    pub(crate) route_probs: Buffer,
    pub(crate) route_ids: Buffer,
    pub(crate) wts: Buffer,
    pub(crate) down_all: Buffer,
    /// Bound as the shared-expert input of the combine when there is no shared expert. The combine gets a flag
    /// push constant that says whether to read it, so the placeholder is never read.
    pub(crate) zero: Option<Buffer>,
    pub(crate) shared: Option<SharedBufs>,
    pub(crate) expert_x: Buffer,
    pub(crate) expert_out: Buffer,
    /// Written by the host (the row indices of each expert batch), never read back.
    pub(crate) expert_idx: HostBuffer,
    /// The route ids of the chunk, copied here by the prefix; the host reads them after that submission.
    pub(crate) route_host: HostBuffer,
    pub(crate) kc: Buffer,
    pub(crate) vc: Buffer,
}

impl ChunkScratch {
    pub(crate) fn new(vk: &Vulkan, s: &ChunkShape) -> Result<Self, VkError> {
        let t = s.chunk.max(PAD_ROWS);
        let (e, kvdim, ne, k) = (s.e, s.kvdim, s.ne, s.k);
        let max_ff = s.ff.max(s.shared_ff.unwrap_or(0));
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        let qn_kn = |n: usize| -> Result<Option<Buffer>, VkError> {
            if s.qk_norm { Ok(Some(b(n)?)) } else { Ok(None) }
        };
        Ok(Self {
            norm: b(t * e)?,
            qraw: b(t * s.qdim)?,
            kraw: b(t * kvdim)?,
            vraw: b(t * kvdim)?,
            qn: qn_kn(t * s.qdim)?,
            kn: qn_kn(t * kvdim)?,
            qrot: b(t * s.qdim)?,
            att: b(t * s.qdim)?,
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
            zero: match s.shared_ff {
                None => Some(zero(vk, 4 * e as u64)?),
                Some(_) => None,
            },
            shared: match s.shared_ff {
                Some(_) => Some(SharedBufs {
                    out: b(t * e)?,
                    gate: b(t)?,
                }),
                None => None,
            },
            expert_x: b(t * e)?,
            expert_out: b(t * e)?,
            // sized for at least one row: a dense layer has no routed experts, so `k` is 0 there
            expert_idx: vk.device_buffer_mapped((8 * t * k).max(8) as u64)?,
            route_host: vk.host_readback_mapped((4 * t * k).max(4) as u64)?,
            kc: zero(vk, (4 * s.max_ctx * kvdim) as u64)?,
            vc: zero(vk, (4 * s.max_ctx * kvdim) as u64)?,
        })
    }

    /// The zero placeholder of the combine. Errors only if the scratch was sized for a shared expert.
    pub(crate) fn zero_buf(&self) -> Result<&Buffer, VkError> {
        present(
            &self.zero,
            "zero placeholder (the chunk has a shared expert)",
        )
    }

    /// The shared expert's buffers. Errors only if the scratch was sized without a shared expert.
    pub(crate) fn shared_bufs(&self) -> Result<&SharedBufs, VkError> {
        present(&self.shared, "shared expert (the chunk has none)")
    }
}

fn present<'a, T>(v: &'a Option<T>, what: &str) -> Result<&'a T, VkError> {
    v.as_ref()
        .ok_or_else(|| err(format!("{what} buffer missing")))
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

/// The attention block of `t` rows of `hidden` (read) into `cs.residual`, and their FFN norm into `cs.norm2`. The
/// keys and values of the chunk go to the cache from row `pos` on.
#[allow(
    clippy::too_many_arguments,
    reason = "device, recorder, layer weights, scratch, cache position, row count and the two row buffers are all in scope"
)]
pub(crate) fn record_attn(
    dev: &Dev,
    rec: &mut Recorder,
    w: &AttnWeights,
    scratch: &ActScratch,
    cs: &ChunkScratch,
    pos: usize,
    t: usize,
    hidden: &Buffer,
    table: &Buffer,
) -> Result<(), VkError> {
    let (e, nh, nkv, hd) = (w.e, w.n_head, w.n_head_kv, w.head_dim);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let tu = t as u32;
    rmsnorm(
        dev.vk,
        rec,
        &dev.pipes.rmsnorm,
        hidden,
        &w.attn_norm,
        &cs.norm,
        e,
        t,
        w.eps,
    )?;
    matvec_rows_shared(
        dev,
        scratch,
        rec,
        &[(&w.q, &cs.qraw), (&w.k, &cs.kraw), (&w.v, &cs.vraw)],
        &cs.norm,
        t,
    )?;
    // The buffers RoPE reads for q and k: the normalised ones with QK-norm, the raw projections otherwise.
    let (q_src, k_src) = match w.qk {
        QkStep::Norm => {
            let q_norm = present(&w.q_norm, "q_norm")?;
            let k_norm = present(&w.k_norm, "k_norm")?;
            let qn = present(&cs.qn, "qn")?;
            let kn = present(&cs.kn, "kn")?;
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &cs.qraw,
                q_norm,
                qn,
                hd,
                t * nh,
                w.eps,
            )?;
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &cs.kraw,
                k_norm,
                kn,
                hd,
                t * nkv,
                w.eps,
            )?;
            (qn, kn)
        }
        QkStep::Bias => {
            if let Some(b) = &w.bq {
                add_bias_rows(dev, rec, &cs.qraw, b, t, qdim)?;
            }
            if let Some(b) = &w.bk {
                add_bias_rows(dev, rec, &cs.kraw, b, t, kvdim)?;
            }
            if let Some(b) = &w.bv {
                add_bias_rows(dev, rec, &cs.vraw, b, t, kvdim)?;
            }
            (&cs.qraw, &cs.kraw)
        }
    };
    let rope = match w.rope {
        RopeKind::Neox => need(&dev.pipes.rope, "rope_neox")?,
        RopeKind::Norm => need(&dev.pipes.rope_norm, "rope_norm")?,
    };
    d(
        dev.vk,
        rec,
        rope,
        &[Bind::all(q_src), Bind::all(table), Bind::all(&cs.qrot)],
        &pc(&[nh as u32, hd as u32, hd as u32, qdim as u32, 0, tu]),
        [(t * qdim).div_ceil(64).max(1) as u32, 1, 1],
    )?;
    d(
        dev.vk,
        rec,
        rope,
        &[Bind::all(k_src), Bind::all(table), Bind::all(&cs.kc)],
        &pc(&[
            nkv as u32,
            hd as u32,
            hd as u32,
            kvdim as u32,
            pos as u32,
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
        &pc(&[(t * kvdim) as u32, kvdim as u32, pos as u32]),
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
            pos as u32,
            scale.to_bits(),
            tu,
        ]),
        [nh as u32, tu, 1],
    )?;
    matvec_rows(
        dev,
        scratch,
        rec,
        &w.o,
        Bind::all(&cs.att),
        Bind::all(&cs.mixed),
        t,
    )?;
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
        &w.ffn_norm,
        &cs.norm2,
        e,
        t,
        w.eps,
    )
}

/// The shared expert of a layer (Qwen2-MoE): its gated FFN, and the gate vector whose dot product with each row is read
/// by the combine step.
pub(crate) struct SharedFfn {
    pub(crate) gate: Mat,
    pub(crate) up: Mat,
    pub(crate) down: Mat,
    pub(crate) gate_inp: Mat,
    /// Width of the shared expert.
    pub(crate) ff: usize,
}

/// The routed feed-forward of a layer: the router, the expert widths, and the constants of the route and combine steps.
pub(crate) struct RoutedFfn {
    /// Model width.
    pub(crate) e: usize,
    pub(crate) router: Mat,
    /// Width of one routed expert.
    pub(crate) ff: usize,
    /// Routed experts per layer.
    pub(crate) n_expert: usize,
    /// Experts each token is routed to.
    pub(crate) n_expert_used: usize,
    /// Whether the selected weights are renormalised (Qwen3, Mixtral). Qwen2-MoE keeps the softmax as it is.
    pub(crate) renorm: bool,
    /// Boxed so that a layer without a shared expert does not carry four matrices in the enum.
    pub(crate) shared: Option<Box<SharedFfn>>,
}

/// The dense SwiGLU feed-forward of a dense Qwen3 layer.
pub(crate) struct DenseFfn {
    pub(crate) gate: Mat,
    pub(crate) up: Mat,
    pub(crate) down: Mat,
}

/// The feed-forward of one layer: dense (Qwen3 without experts), or routed.
pub(crate) enum Ffn {
    /// Both variants are boxed: each holds matrices, and clippy's `large_enum_variant` rejects a size gap between them.
    Dense(Box<DenseFfn>),
    Routed(Box<RoutedFfn>),
}

/// One layer of a routed GQA engine: the attention weights, the feed-forward, the chunk scratch and the KV cache.
pub(crate) struct RoutedLayer {
    pub(crate) attn: AttnWeights,
    pub(crate) ffn: Ffn,
    pub(crate) scratch: ActScratch,
    pub(crate) cs: ChunkScratch,
    /// Tokens in this layer's cache.
    pub(crate) pos: usize,
}

impl RoutedFfn {
    /// The route step of `t` rows: the router over `cs.norm2` into `router_logits`, the route kernel into `route_probs`,
    /// `route_ids` and `wts`, then the shared expert (if any) into its output and gate buffers.
    pub(crate) fn record_route(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        scratch: &ActScratch,
        cs: &ChunkScratch,
        t: usize,
    ) -> Result<(), VkError> {
        let tu = t as u32;
        matvec_rows(
            dev,
            scratch,
            rec,
            &self.router,
            Bind::all(&cs.norm2),
            Bind::all(&cs.router_logits),
            t,
        )?;
        let push = pc(&[
            self.n_expert as u32,
            self.n_expert_used as u32,
            self.renorm as u32,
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
            )?;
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
            )?;
        }
        if let Some(sh) = &self.shared {
            matvec_rows_shared(
                dev,
                scratch,
                rec,
                &[(&sh.gate, &cs.g), (&sh.up, &cs.u)],
                &cs.norm2,
                t,
            )?;
            silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, t * sh.ff)?;
            let bufs = cs.shared_bufs()?;
            matvec_rows(
                dev,
                scratch,
                rec,
                &sh.down,
                Bind::all(&cs.act),
                Bind::all(&bufs.out),
                t,
            )?;
            matvec_rows(
                dev,
                scratch,
                rec,
                &sh.gate_inp,
                Bind::all(&cs.norm2),
                Bind::all(&bufs.gate),
                t,
            )?;
        }
        Ok(())
    }
}

impl RoutedLayer {
    /// Clears the KV cache and the position.
    pub(crate) fn reset(&mut self, vk: &Vulkan) -> Result<(), VkError> {
        vk.fill_zero(&self.cs.kc)?;
        vk.fill_zero(&self.cs.vc)?;
        self.pos = 0;
        Ok(())
    }

    /// The routed feed-forward of this layer, or an error for a dense one.
    fn routed(&self) -> Result<&RoutedFfn, VkError> {
        match &self.ffn {
            Ffn::Routed(r) => Ok(r),
            Ffn::Dense(_) => Err(err("dense layer has no routed experts")),
        }
    }

    /// One layer over `t` rows of `hidden` (updated in place): the attention block, then the feed-forward. Dense layers
    /// write their output to `hidden`; routed layers stop after the route step (their expert batches follow).
    pub(crate) fn record_layer(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        record_attn(
            dev,
            rec,
            &self.attn,
            &self.scratch,
            &self.cs,
            self.pos,
            t,
            hidden,
            table,
        )?;
        match &self.ffn {
            Ffn::Dense(dense) => {
                let cs = &self.cs;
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
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &dense.down,
                    Bind::all(&cs.act),
                    Bind::all(&cs.expert_out),
                    t,
                )?;
                let n = t * self.attn.e;
                d(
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
                )
            }
            Ffn::Routed(r) => r.record_route(dev, rec, &self.scratch, &self.cs, t),
        }
    }

    /// The prefix of a routed layer over `t` rows: the attention block, then the route step, then the route ids copied
    /// to `route_host`. Nothing is submitted here; the caller ends and submits the recording.
    pub(crate) fn record_prefix(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        record_attn(
            dev,
            rec,
            &self.attn,
            &self.scratch,
            &self.cs,
            self.pos,
            t,
            hidden,
            table,
        )?;
        let r = self.routed()?;
        r.record_route(dev, rec, &self.scratch, &self.cs, t)?;
        let cs = &self.cs;
        let bytes = (4 * t * r.n_expert_used) as u64;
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
    pub(crate) fn read_route_ids(&self, t: usize) -> Result<Vec<Vec<usize>>, VkError> {
        let k = self.routed()?.n_expert_used;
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
    pub(crate) fn record_moe_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
        t: usize,
        last: bool,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let r = self.routed()?;
        let cs = &self.cs;
        let (e, k, ff) = (r.e, r.n_expert_used, r.ff);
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
            matvec_rows(
                dev,
                &self.scratch,
                rec,
                &ex.mats[2],
                Bind::all(&cs.act),
                Bind::all(&cs.expert_out),
                n_rows,
            )?;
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
        // The combine reads the shared expert's output and gate when there is one, and a zero placeholder otherwise.
        // Its flag push constant says which.
        let (shared_out, shared_gate) = match &r.shared {
            Some(_) => {
                let bufs = cs.shared_bufs()?;
                (&bufs.out, &bufs.gate)
            }
            None => {
                let zero = cs.zero_buf()?;
                (zero, zero)
            }
        };
        let combine = need(&dev.pipes.moe_combine_t, "moe_combine_t")?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(shared_out),
                Bind::all(shared_gate),
                Bind::all(hidden),
            ],
            &pc(&[
                e as u32,
                k as u32,
                r.shared.is_some() as u32,
                1,
                t as u32,
                0,
                0,
                0,
            ]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )
    }
}
