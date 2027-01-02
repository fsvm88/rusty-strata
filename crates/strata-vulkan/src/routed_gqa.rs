//! Attention block and chunk scratch shared by the routed-MoE Vulkan engines: `qwen3`/`qwen3moe` (and dense `qwen3`),
//! `qwen2moe` and `mixtral`. The three record the same GQA attention for a chunk of `t` rows: RMS norm, the Q/K/V
//! projections, the step after them, RoPE on q and k, the cache writes, then the prompt attention. What differs between
//! them is data and is carried as data here ([`QkStep`], [`RopeKind`], [`ChunkShape`]); each engine keeps its own layer
//! and its own public type.

use strata_engine::model::SeqState;
use strata_gguf::GgufSet;

use crate::pooled::{ExpertW, Experts, Routed};
use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, Pipes, d, err, f32s, matvec_joined, matvec_rows,
    matvec_rows_shared, need, pc, rmsnorm, rope_pairs, silu_mul_flat, zero,
};
use crate::seq::{AttnKv, Head, download_attn, install_attn, submit_with, validate_tokens};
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

/// The scratch of one routed choice when a single token is run: every choice has its own, so their dispatches overlap.
pub(crate) struct Lane {
    g: Buffer,
    u: Buffer,
    act: Buffer,
    scratch: ActScratch,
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
    /// One per routed choice.
    pub(crate) lanes: Vec<Lane>,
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
            lanes: (0..k)
                .map(|_| {
                    Ok(Lane {
                        g: b(s.ff)?,
                        u: b(s.ff)?,
                        act: b(s.ff)?,
                        scratch: ActScratch::new(vk, s.ff.max(1), 1)?,
                    })
                })
                .collect::<Result<_, VkError>>()?,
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

    /// The experts of one batch for a single token. They all read `norm2`, so gate and up share one quantisation, and
    /// each choice has its own scratch and writes its own row of `down_all`: one barrier a stage instead of several an
    /// expert. The same bits as the chunk path.
    fn record_one_token_experts(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
    ) -> Result<(), VkError> {
        let r = self.routed()?;
        let cs = &self.cs;
        let (e, ff) = (r.e, r.ff);
        let mut picked = Vec::with_capacity(held.len());
        for &(id, ex) in held {
            let choice = routed
                .choice_of(id)
                .ok_or_else(|| VkError::new(format!("expert {id} was not routed to once")))?;
            let lane = cs
                .lanes
                .get(choice)
                .ok_or_else(|| VkError::new("more routed experts than choices".into()))?;
            picked.push((choice, ex, lane));
        }
        let gate_up: Vec<(&Mat, &Buffer)> = picked
            .iter()
            .flat_map(|&(_, ex, lane)| [(&ex.mats[0], &lane.g), (&ex.mats[1], &lane.u)])
            .collect();
        matvec_rows_shared(dev, &self.scratch, rec, &gate_up, &cs.norm2, 1)?;
        for &(_, _, lane) in &picked {
            dev.vk.dispatch(
                rec,
                &dev.pipes.silu_mul,
                &[Bind::all(&lane.g), Bind::all(&lane.u), Bind::all(&lane.act)],
                &pc(&[ff as u32]),
                [(ff as u32).div_ceil(64).max(1), 1, 1],
            )?;
        }
        dev.vk.barrier(rec);
        let row = 4 * e as u64;
        let downs: Vec<(&ActScratch, &Mat, &Buffer, Bind<'_>)> = picked
            .iter()
            .map(|&(choice, ex, lane)| {
                let out = Bind::range(&cs.down_all, choice as u64 * row, row);
                (&lane.scratch, &ex.mats[2], &lane.act, out)
            })
            .collect();
        matvec_joined(dev, rec, &downs)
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
        if t == 1 {
            self.record_one_token_experts(dev, rec, routed, held)?;
        }
        for &(id, ex) in held.iter().filter(|_| t > 1) {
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

/// The per-architecture numbers the shared engine needs. Each public type fills this from its hyper-parameters.
pub(crate) struct Dims {
    /// The architecture's name in error texts (`"qwen3"` for `qwen3moe` and dense `qwen3`).
    pub(crate) label: &'static str,
    /// Rows per chunk before padding.
    pub(crate) chunk: usize,
    pub(crate) e: usize,
    pub(crate) hd: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) n_vocab: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_expert_used: usize,
    pub(crate) eps: f32,
    pub(crate) rope_base: f32,
}

/// The state the three routed GQA engines share: the layers, the routed experts (`None` for dense `qwen3`), the
/// pipelines, the head, the chunk buffers and the sequence position. A public type owns one of these next to its model
/// and its Vulkan device. The device is passed in by the public type, which declares it last so that it outlives every
/// buffer here.
pub(crate) struct RoutedGqaVk<'a> {
    pub(crate) set: &'a GgufSet,
    pub(crate) dims: Dims,
    pub(crate) layers: Vec<RoutedLayer>,
    pub(crate) experts: Option<Experts>,
    pub(crate) pipes: Pipes,
    pub(crate) head: Head,
    pub(crate) max_ctx: usize,
    pub(crate) pos: usize,
    /// The hidden rows of the chunk in flight: uploaded once per call, updated in place by every layer, read by the head.
    pub(crate) hidden: Buffer,
    /// The RoPE table of the chunk in flight (`head_dim` values per row), the same for every layer.
    pub(crate) rope: Buffer,
}

impl RoutedGqaVk<'_> {
    /// Clears every layer's KV cache and the position.
    pub(crate) fn reset(&mut self, vk: &Vulkan) -> Result<(), VkError> {
        for layer in &mut self.layers {
            layer.reset(vk)?;
        }
        self.pos = 0;
        Ok(())
    }

    pub(crate) fn positions(&self) -> usize {
        self.pos
    }

    pub(crate) fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// KV bytes the sequence holds at its current position (f32 cells).
    pub(crate) fn kv_bytes(&self) -> usize {
        self.pos * self.dims.n_head_kv * self.dims.hd * 2 * 4 * self.layers.len()
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    pub(crate) fn slot_bytes_estimate(&self) -> usize {
        let width = self.dims.n_head_kv * self.dims.hd;
        1024 + self.pos * 4 + 8 * self.pos * width * self.layers.len()
    }

    /// The experts with the device and the file, for [`crate::ExpertTier`]; `None` for dense `qwen3`.
    pub(crate) fn pooled_parts<'s>(
        &'s self,
        vk: &'s Vulkan,
    ) -> Option<(&'s Vulkan, &'s GgufSet, &'s Experts)> {
        self.experts.as_ref().map(|x| (vk, self.set, x))
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.dims.n_vocab, self.pos, self.max_ctx)
    }

    /// Checks a chunk of `t` rows and returns the bytes of its embedding rows `x` (for `hidden`) and of the RoPE table
    /// of positions `pos..pos + t` (for `rope`). Nothing is uploaded here: [`Self::run_chunk`] records the copies in its
    /// first submission. Every layer has the same head size and RoPE base, so one table serves them all.
    fn row_bytes(&self, x: &[f32], t: usize) -> Result<(Vec<u8>, Vec<u8>), VkError> {
        let (e, hd, chunk) = (self.dims.e, self.dims.hd, self.dims.chunk);
        if t == 0 || t > chunk {
            return Err(err(format!("a chunk holds 1..={chunk} tokens, not {t}")));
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
                self.dims.rope_base,
                None,
            ));
        }
        Ok((f32s(x), f32s(&table)))
    }

    /// Feeds one token and returns its logits, or `None` when the head did not run (the caller words that error).
    pub(crate) fn step(
        &mut self,
        vk: &Vulkan,
        token: u32,
        embed: impl FnMut(u32) -> Result<Vec<f32>, VkError>,
    ) -> Result<Option<Vec<f32>>, VkError> {
        self.prefill_rows(vk, &[token], embed, 1)
    }

    /// Feeds a prompt and returns the logits after its last token, or `None` when no head ran.
    pub(crate) fn prefill(
        &mut self,
        vk: &Vulkan,
        tokens: &[u32],
        embed: impl FnMut(u32) -> Result<Vec<f32>, VkError>,
    ) -> Result<Option<Vec<f32>>, VkError> {
        let chunk = self.dims.chunk;
        self.prefill_rows(vk, tokens, embed, chunk)
    }

    /// Validates `tokens`, then runs them in pieces of `piece` rows. Only the last piece feeds the head, and its last row
    /// holds the logits' token. `step` is one token, which is a piece of one.
    fn prefill_rows(
        &mut self,
        vk: &Vulkan,
        tokens: &[u32],
        mut embed: impl FnMut(u32) -> Result<Vec<f32>, VkError>,
        piece: usize,
    ) -> Result<Option<Vec<f32>>, VkError> {
        self.validate_tokens(tokens)?;
        let e = self.dims.e;
        let mut logits = None;
        let mut parts = tokens.chunks(piece).peekable();
        while let Some(part) = parts.next() {
            let t = part.len();
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                let row = embed(token)?;
                x.extend_from_slice(&row);
            }
            let rows = self.row_bytes(&x, t)?;
            let head = parts.peek().is_none().then(|| ((t - 1) * e * 4) as u64);
            logits = self.run_chunk(vk, t, head, &rows)?;
        }
        Ok(logits)
    }

    /// Runs every layer over the `t` rows whose bytes `rows` came from [`Self::row_bytes`]; the output stays in `hidden`.
    /// With `head`, the head then runs over the row at that byte offset and its logits are returned.
    ///
    /// A dense model's layers and head go into one submission, which first copies `rows` in: nothing is read back
    /// between them, and the scratch buffers are per layer. A routed model takes one host wait per layer (ADR 0064,
    /// step A): the prefix of layer 0 is submitted first, with the copy of `rows` ahead of it; each layer's expert
    /// batches then run on its host-read route ids, and the last batch of a layer also records the next layer's prefix,
    /// or the head after the last layer. Either way `pos` advances only after the submission it depends on has finished.
    fn run_chunk(
        &mut self,
        vk: &Vulkan,
        t: usize,
        head: Option<u64>,
        rows: &(Vec<u8>, Vec<u8>),
    ) -> Result<Option<Vec<f32>>, VkError> {
        let dev = Dev {
            vk,
            pipes: &self.pipes,
        };
        let upload = [
            (&self.hidden, 0u64, rows.0.as_slice()),
            (&self.rope, 0u64, rows.1.as_slice()),
        ];
        if self.experts.is_none() {
            let mut rec = vk.record()?;
            let res = vk
                .record_upload(&mut rec, &upload)
                .and_then(|()| self.record_dense(&dev, &mut rec, t, head))
                .and_then(|()| vk.finish(&rec))
                .and_then(|()| vk.submit(&rec));
            vk.free_recorder(rec);
            res?;
            for layer in &mut self.layers {
                layer.pos += t;
            }
            self.pos += t;
            return match head {
                Some(_) => Ok(Some(self.head.read_logits()?)),
                None => Ok(None),
            };
        }
        let n = self.layers.len();
        if n == 0 {
            return Err(err("the model has no layers"));
        }
        let Some(experts) = self.experts.as_ref() else {
            return Err(err(format!(
                "routed {} layer has no experts",
                self.dims.label
            )));
        };
        let k = self.dims.n_expert_used;
        let n_expert = self.dims.n_expert;
        let eps = self.dims.eps;
        let (hidden, rope, head_unit) = (&self.hidden, &self.rope, &self.head);
        submit_with(vk, |rec| {
            vk.record_upload(rec, &upload)?;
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
            experts.run_batches(vk, self.set, il, &routed, |held, last| {
                chained |= last;
                submit_with(vk, |rec| {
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
            Some(_) => Some(self.head.read_logits()?),
            None => None,
        };
        for layer in &mut self.layers {
            layer.pos += t;
        }
        self.pos += t;
        Ok(logits)
    }

    /// Records every layer of a dense model over `t` rows, then the head over the row at byte offset `head`, if any.
    /// Every layer's `pos` is still the chunk's first position here: it advances only after the submission.
    fn record_dense(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        head: Option<u64>,
    ) -> Result<(), VkError> {
        for layer in &self.layers {
            layer.record_layer(dev, rec, t, &self.hidden, &self.rope)?;
        }
        match head {
            Some(offset) => self
                .head
                .record_rows(dev, rec, &self.hidden, offset, self.dims.eps),
            None => Ok(()),
        }
    }

    fn attn_kv(&self) -> Vec<AttnKv<'_>> {
        let width = self.dims.n_head_kv * self.dims.hd;
        self.layers
            .iter()
            .map(|l| AttnKv {
                kc: &l.cs.kc,
                vc: &l.cs.vc,
                width,
            })
            .collect()
    }

    /// The sequence as the CPU engine's state: one f32 KV cache per layer.
    pub(crate) fn state(&self, vk: &Vulkan) -> Result<SeqState, VkError> {
        download_attn(vk, &self.attn_kv(), self.pos)
    }

    /// Replaces the sequence with `st`; every layer must be an attention cache of `pos` whole f32 rows.
    pub(crate) fn install_state(&mut self, vk: &Vulkan, st: &SeqState) -> Result<(), VkError> {
        let pos = install_attn(vk, &self.attn_kv(), st, self.max_ctx)?;
        for layer in &mut self.layers {
            layer.pos = pos;
        }
        self.pos = pos;
        Ok(())
    }
}
