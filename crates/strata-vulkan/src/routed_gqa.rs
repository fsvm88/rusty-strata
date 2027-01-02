//! Attention block and chunk scratch shared by the routed-MoE Vulkan engines: `qwen3`/`qwen3moe` (and dense `qwen3`),
//! `qwen2moe` and `mixtral`. The three record the same GQA attention for a chunk of `t` rows: RMS norm, the Q/K/V
//! projections, the step after them, RoPE on q and k, the cache writes, then the prompt attention. What differs between
//! them is data and is carried as data here ([`QkStep`], [`RopeKind`], [`ChunkShape`]); each engine keeps its own layer
//! and its own public type.
//!
//! One token reads its k-quant experts through their device addresses, with one kernel whoever chose them (ADR 0064,
//! step B; S19-R191): the host, or, when every expert is resident and the whole token is one submission, the router on
//! the card. The addresses are in [`CardRoute`].

use strata_engine::attention::KvUsage;
use strata_engine::cpu_expert::CpuExperts;
use strata_engine::kv_window::{KvWindow, Span};
use strata_engine::metrics::CpuPoolCounts;
use strata_engine::model::SeqState;
use strata_gguf::GgufSet;

use crate::cpu_miss::{CpuMiss, SWAP_EVERY, Waiting};
use crate::expert_pool::ExpertPool;
use crate::pooled::{ExpertW, Experts, Routed};
use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, Pipes, act_fmt_code, d, err, f32s, matvec_joined, matvec_rows,
    matvec_rows_shared, mk, need, pc, quantize_act_for, quantize_act_unsynced_for, rmsnorm,
    rope_pairs, silu_mul_flat, zero,
};
use crate::seq::{AttnKv, Head, download_attn, install_attn, submit_with, validate_tokens};
use crate::weights::WKind;
use crate::{Bind, Buffer, HostBuffer, Pipeline, Recorder, VkError, Vulkan};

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
    /// The cells of the resident KV window (ADR 0068); `None` keeps all `max_ctx` cells on the card.
    pub(crate) ring: Option<usize>,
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
    /// The KV cells on the card: all of them, or the ring of a resident window.
    pub(crate) kc: Buffer,
    pub(crate) vc: Buffer,
    /// With a resident window, the rest of the layer's cache.
    pub(crate) host: Option<HostKv>,
}

/// One layer's side of a resident KV window (ADR 0068).
pub(crate) struct HostKv {
    /// All `max_ctx` cells, in host memory.
    kc: Buffer,
    vc: Buffer,
    /// The rotated keys of the chunk, on their way to the host copy and the ring.
    krot: Buffer,
}

/// A resident KV window (S07-R005, ADR 0068): which cells the rings hold, and what every layer shares.
pub(crate) struct ResidentKv {
    window: KvWindow,
    /// What the current chunk copies into the rings.
    spans: [Option<Span>; 2],
    attention: Pipeline,
    /// The cells older than the rings', of the layer being attended.
    old_k: Buffer,
    old_v: Buffer,
    /// Bytes of one cell of one layer, K or V.
    cell: u64,
}

impl ResidentKv {
    /// The window of `cells` cells for a context of `max_ctx`, or `None` where the context fits in it.
    ///
    /// # Errors
    /// [`VkError`] for a window of no cells, a missing kernel or a refused buffer.
    pub(crate) fn new(
        vk: &Vulkan,
        cells: Option<usize>,
        max_ctx: usize,
        kvdim: usize,
    ) -> Result<Option<Self>, VkError> {
        let Some(cells) = cells else {
            return Ok(None);
        };
        if cells == 0 {
            return Err(err("a KV window holds at least one cell"));
        }
        let Some(window) = KvWindow::for_context(cells, max_ctx) else {
            return Ok(None);
        };
        let cell = 4 * kvdim as u64;
        let old = window.staging_cells(max_ctx) as u64 * cell;
        Ok(Some(Self {
            window,
            spans: [None, None],
            attention: mk(vk, "attention_prompt_window", 6, 32, None)?,
            old_k: vk.buffer(old)?,
            old_v: vk.buffer(old)?,
            cell,
        }))
    }

    /// The ring's cells, for [`ChunkShape::ring`].
    pub(crate) fn ring(this: Option<&Self>) -> Option<usize> {
        this.map(|r| r.window.cells())
    }

    /// Copies the cells of `spans` of one layer from the host copy into its rings.
    fn record_ring(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        host: &HostKv,
        cs: &ChunkScratch,
        spans: &[Option<Span>; 2],
    ) {
        for s in spans.iter().flatten() {
            let (from, to, n) = (
                s.cell as u64 * self.cell,
                s.row as u64 * self.cell,
                s.count as u64 * self.cell,
            );
            for (src, dst) in [(&host.kc, &cs.kc), (&host.vc, &cs.vc)] {
                vk.copy_range(rec, Bind::range(src, from, n), Bind::range(dst, to, n), n);
            }
        }
    }

    /// The chunk's `t` cells of one layer (`krot` and `vraw`) to the host copy and the ring, then the layer's older cells
    /// into staging. The ring is filled from the host copy, so a chunk longer than the ring leaves its last cells there.
    fn record_append(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        host: &HostKv,
        cs: &ChunkScratch,
        pos: usize,
        t: usize,
    ) {
        let (at, n) = (pos as u64 * self.cell, t as u64 * self.cell);
        for (src, dst) in [(&host.krot, &host.kc), (&cs.vraw, &host.vc)] {
            vk.copy_range(rec, Bind::range(src, 0, n), Bind::range(dst, at, n), n);
        }
        vk.barrier(rec);
        self.record_ring(vk, rec, host, cs, &self.spans);
        let staged = self.window.staged() as u64 * self.cell;
        if staged > 0 {
            for (src, dst) in [(&host.kc, &self.old_k), (&host.vc, &self.old_v)] {
                vk.copy_range(
                    rec,
                    Bind::range(src, 0, staged),
                    Bind::range(dst, 0, staged),
                    staged,
                );
            }
        }
        vk.barrier(rec);
    }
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
            kc: zero(vk, (4 * s.ring.unwrap_or(s.max_ctx) * kvdim) as u64)?,
            vc: zero(vk, (4 * s.ring.unwrap_or(s.max_ctx) * kvdim) as u64)?,
            host: match s.ring {
                None => None,
                Some(_) => {
                    let full = || -> Result<Buffer, VkError> {
                        let buf = vk.host_only_buffer((4 * s.max_ctx * kvdim) as u64)?;
                        vk.fill_zero(&buf)?;
                        Ok(buf)
                    };
                    Some(HostKv {
                        kc: full()?,
                        vc: full()?,
                        krot: b(t * kvdim)?,
                    })
                }
            },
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
    resident: Option<&ResidentKv>,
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
    // with a window the chunk's keys are rotated into a scratch of their own, from row 0
    let window = match (resident, &cs.host) {
        (Some(r), Some(h)) => Some((r, h)),
        (None, None) => None,
        _ => return Err(err("the KV window and the layer's buffers disagree")),
    };
    let (k_dst, k_row) = match window {
        Some((_, h)) => (&h.krot, 0),
        None => (&cs.kc, pos),
    };
    d(
        dev.vk,
        rec,
        rope,
        &[Bind::all(k_src), Bind::all(table), Bind::all(k_dst)],
        &pc(&[
            nkv as u32,
            hd as u32,
            hd as u32,
            kvdim as u32,
            k_row as u32,
            tu,
        ]),
        [(t * kvdim).div_ceil(64).max(1) as u32, 1, 1],
    )?;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let push = [
        nh as u32,
        nkv as u32,
        hd as u32,
        pos as u32,
        scale.to_bits(),
        tu,
    ];
    let prompt = [Bind::all(&cs.qrot), Bind::all(&cs.kc), Bind::all(&cs.vc)];
    match window {
        Some((r, h)) => {
            r.record_append(dev.vk, rec, h, cs, pos, t);
            let mut push = push.to_vec();
            push.extend([r.window.staged() as u32, r.window.cells() as u32]);
            d(
                dev.vk,
                rec,
                &r.attention,
                &[
                    prompt[0],
                    prompt[1],
                    prompt[2],
                    Bind::all(&cs.att),
                    Bind::all(&r.old_k),
                    Bind::all(&r.old_v),
                ],
                &pc(&push),
                [nh as u32, tu, 1],
            )?;
        }
        None => {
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
            d(
                dev.vk,
                rec,
                attn,
                &[prompt[0], prompt[1], prompt[2], Bind::all(&cs.att)],
                &pc(&push),
                [nh as u32, tu, 1],
            )?;
        }
    }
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
        if let Some(h) = &self.cs.host {
            vk.fill_zero(&h.kc)?;
            vk.fill_zero(&h.vc)?;
        }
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
        resident: Option<&ResidentKv>,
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
            resident,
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
    /// to `route_host`, and with `norm` the FFN input too. Nothing is submitted here; the caller ends and submits the
    /// recording.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, row count, the two row buffers, KV window and host copy are all in scope"
    )]
    pub(crate) fn record_prefix(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
        resident: Option<&ResidentKv>,
        norm: Option<&HostBuffer>,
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
            resident,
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
        if let Some(norm) = norm {
            // the host computes the missing experts of a single token from its FFN input
            let bytes = (4 * t * r.e) as u64;
            dev.vk.copy_range(
                rec,
                Bind::range(&cs.norm2, 0, bytes),
                Bind::range(norm.buffer(), 0, bytes),
                bytes,
            );
        }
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
    ///
    /// With `card` (the card route and this layer's index), a k-quant is read by the id kernel, as the token routed on
    /// the card reads it, so the pool's size does not choose the kernel. [`CardRoute::bind_held`] has run for `held`.
    fn record_one_token_experts(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
        card: Option<(&CardRoute, usize)>,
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
        // the shape of a matrix the id kernel reads here: a k-quant, since `Q8_0` is exact in either kernel
        let by_id = |m: &Mat| {
            card.and(IdMat::of(m))
                .filter(|s| matches!(s.kind, WKind::Quant(_)))
        };
        let n_expert = r.n_expert;

        let mut gate_up: Vec<(&Mat, &Buffer)> = Vec::new();
        let mut gate_up_ids = Vec::new();
        for &(choice, ex, lane) in &picked {
            for (matrix, y) in [(0, &lane.g), (1, &lane.u)] {
                match by_id(&ex.mats[matrix]) {
                    Some(mat) => gate_up_ids.push((choice, mat, matrix, y)),
                    None => gate_up.push((&ex.mats[matrix], y)),
                }
            }
        }
        matvec_rows_shared(dev, &self.scratch, rec, &gate_up, &cs.norm2, 1)?;
        if let (Some((card, il)), Some(&(_, first, _, _))) = (card, gate_up_ids.first()) {
            // every k-quant reads the same activation format
            let x = Bind::all(&cs.norm2);
            quantize_act_for(dev, &self.scratch, rec, x, first.cols, 1, first.fmt)?;
            for (choice, mat, matrix, y) in gate_up_ids {
                let y = Bind::all(y);
                let p = host_routed_product(card, n_expert, il, choice, mat, matrix, y)?;
                dispatch_ids(dev, rec, &self.scratch, card, p)?;
            }
            dev.vk.barrier(rec);
        }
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
        let mut downs: Vec<(&ActScratch, &Mat, &Buffer, Bind<'_>)> = Vec::new();
        let mut down_ids = Vec::new();
        for &(choice, ex, lane) in &picked {
            let out = Bind::range(&cs.down_all, choice as u64 * row, row);
            match by_id(&ex.mats[2]) {
                Some(mat) => down_ids.push((choice, mat, lane, out)),
                None => downs.push((&lane.scratch, &ex.mats[2], &lane.act, out)),
            }
        }
        matvec_joined(dev, rec, &downs)?;
        let Some((card, il)) = card.filter(|_| !down_ids.is_empty()) else {
            return Ok(());
        };
        for &(_, mat, lane, _) in &down_ids {
            let x = Bind::all(&lane.act);
            quantize_act_unsynced_for(dev, &lane.scratch, rec, x, mat.cols, 1, mat.fmt)?;
        }
        dev.vk.barrier(rec);
        for (choice, mat, lane, out) in down_ids {
            let p = host_routed_product(card, n_expert, il, choice, mat, 2, out)?;
            dispatch_ids(dev, rec, &lane.scratch, card, p)?;
        }
        dev.vk.barrier(rec);
        Ok(())
    }

    /// The experts of one batch of a routed chunk, and the combine step with the last one (which writes `hidden`).
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, routes, batch, row count, last flag, card route and hidden buffer are all in scope"
    )]
    pub(crate) fn record_moe_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
        t: usize,
        last: bool,
        card: Option<(&CardRoute, usize)>,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let r = self.routed()?;
        let cs = &self.cs;
        let (e, ff) = (r.e, r.ff);
        let total_uses = routed.uses();
        let rows = need(&dev.pipes.rows, "rows gather_scatter")?;
        if t == 1 {
            self.record_one_token_experts(dev, rec, routed, held, card)?;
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
        self.record_combine(dev, rec, t, hidden)
    }

    /// The weighted sum of `down_all` (`[t][k][e]`), with the shared expert and the residual, into `hidden`.
    fn record_combine(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let r = self.routed()?;
        let cs = &self.cs;
        let (e, k) = (r.e, r.n_expert_used);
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

/// One layer of a decode token with experts that are not resident (S19-R196): `held` run on the card and `missed` on
/// the host, both subsets of `routed`'s distinct experts.
struct MissStep<'s> {
    il: usize,
    routed: &'s Routed,
    held: &'s [usize],
    missed: &'s [usize],
    n_expert: usize,
}

impl MissStep<'_> {
    /// One submission: the resident experts, a wait for the host, the host's rows into `down_all`, the combine, and what
    /// `then` records (the next layer's prefix, or the head). The host computes while the card runs. The prefix of this
    /// layer has finished, so its FFN input is in `cpu.norm`.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, mode state, experts, card route, layer, continuation and hidden buffer are all in scope"
    )]
    fn run(
        &self,
        dev: &Dev,
        cpu: &mut CpuMiss<'_>,
        experts: &Experts,
        card: Option<&mut CardRoute>,
        layer: &RoutedLayer,
        then: impl FnOnce(&mut Recorder, &HostBuffer) -> Result<(), VkError>,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let (vk, il) = (dev.vk, self.il);
        let e = layer.routed()?.e;
        let row = 4 * e as u64;
        let slots = self
            .missed
            .iter()
            .map(|&id| {
                self.routed
                    .choice_of(id)
                    .ok_or_else(|| err(format!("expert {id} was not routed to once")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let x = cpu.norm.read_f32(e)?;
        {
            let mut pool = experts.pool_mut();
            for id in self.routed.ids() {
                pool.count_routes(il, &[id]);
            }
            pool.use_without_loading(il, self.held, self.missed.len());
        }
        let pool = experts.pool();
        let held = self
            .held
            .iter()
            .map(|&id| {
                let ex = pool.get(il, id);
                ex.map(|ex| (id, ex))
                    .ok_or_else(|| err(format!("expert {id} is not resident")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let on_card = match card {
            Some(card) => {
                card.bind_held(il, self.n_expert, self.routed, &held)?;
                Some((&*card, il))
            }
            None => None,
        };
        let mut rec = vk.record()?;
        let recorded = (|| {
            if !held.is_empty() {
                layer.record_one_token_experts(dev, &mut rec, self.routed, &held, on_card)?;
            }
            vk.wait_host_event(&mut rec, &cpu.done);
            for (at, &slot) in slots.iter().enumerate() {
                vk.copy_range(
                    &mut rec,
                    Bind::range(cpu.stage.buffer(), at as u64 * row, row),
                    Bind::range(&layer.cs.down_all, slot as u64 * row, row),
                    row,
                );
            }
            vk.barrier(&mut rec);
            layer.record_combine(dev, &mut rec, 1, hidden)?;
            then(&mut rec, &cpu.norm)?;
            vk.finish(&rec)
        })();
        if let Err(e) = recorded {
            vk.free_recorder(rec);
            return Err(e);
        }
        // from here on every way out sets the event (the guard does it on an error or a panic)
        let mut waiting = Waiting::start(vk, &cpu.done, rec)?;
        #[cfg(test)]
        crate::fault(strata_testkit::faults::Fault::Launch)?;
        let started = std::time::Instant::now();
        let y = cpu.experts.outputs(il, self.missed, &x);
        cpu.counts.job_ns += started.elapsed().as_nanos() as u64;
        cpu.counts.taken += self.missed.len() as u64;
        cpu.stage.write(0, &f32s(&y))?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        waiting.release()
    }
}

/// How the id-indexed kernels read one of a layer's expert matrices; the same for every expert of the layer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct IdMat {
    kind: WKind,
    rows: usize,
    cols: usize,
    /// The activation format ([`act_fmt_code`]).
    fmt: u8,
}

impl IdMat {
    /// `None` for a type without an id kernel. The kinds are listed one by one: `kquant_matvec_rows_ids` writes zeros
    /// for any other, and F32 has none.
    fn of(m: &Mat) -> Option<Self> {
        if !matches!(m.kind, WKind::Q8_0 | WKind::Quant(0..=3)) {
            return None;
        }
        Some(Self {
            kind: m.kind,
            rows: m.rows,
            cols: m.cols,
            fmt: act_fmt_code(m)?,
        })
    }
}

/// Gate, up and down of each layer.
type IdLayers = Vec<[IdMat; 3]>;

/// What the id-indexed expert kernels read besides the weights: the device address of every expert matrix (`uvec2` at
/// `(layer * n_expert + expert) * 3 + matrix`) and, for a token routed on the host, its expert ids. Both are written by
/// the host into mapped buffers, between submissions. A routed engine has it from open on, or never.
pub(crate) struct CardRoute {
    table: HostBuffer,
    /// One buffer of one id per routed choice, for the host-routed token.
    ids: Vec<HostBuffer>,
    /// The layers [`address_table`] found in the pool generation it last filled `table` from (`None` inside: the
    /// experts cannot be selected on the card).
    full: Option<(u64, Option<IdLayers>)>,
}

impl CardRoute {
    /// `None` without buffer device addresses or the id kernels.
    pub(crate) fn new(
        vk: &Vulkan,
        pipes: &Pipes,
        n_layer: usize,
        n_expert: usize,
        k: usize,
    ) -> Result<Option<Self>, VkError> {
        if !vk.buffer_device_address()
            || pipes.q8_ids_rows.is_none()
            || pipes.kquant_ids_rows.is_none()
        {
            return Ok(None);
        }
        Ok(Some(Self {
            table: vk.device_buffer_mapped((n_layer * n_expert * 3 * 8).max(8) as u64)?,
            ids: (0..k)
                .map(|_| vk.device_buffer_mapped(4))
                .collect::<Result<_, _>>()?,
            full: None,
        }))
    }

    /// Writes the ids and the addresses of the experts a host-routed token of layer `il` is about to run.
    fn bind_held(
        &mut self,
        il: usize,
        n_expert: usize,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
    ) -> Result<(), VkError> {
        for &(id, ex) in held {
            // an expert without exactly one choice is refused when the batch is recorded
            let Some(slot) = routed.choice_of(id).and_then(|c| self.ids.get_mut(c)) else {
                continue;
            };
            slot.write(0, &(id as u32).to_le_bytes())?;
            for (matrix, m) in ex.mats.iter().enumerate() {
                let at = ((il * n_expert + id) * 3 + matrix) * 8;
                self.table
                    .write(at, &m.buf.device_address().to_le_bytes())?;
            }
        }
        Ok(())
    }
}

/// The layers and the address table of a full pool, or `None` when a layer has experts of a type without an id kernel,
/// or experts that differ from each other in type or shape.
fn address_table(pool: &ExpertPool<ExpertW>, n_layer: usize) -> Option<(IdLayers, Vec<u8>)> {
    let mut layers = Vec::with_capacity(n_layer);
    let mut table = Vec::with_capacity(n_layer * pool.n_expert() * 3 * 8);
    for il in 0..n_layer {
        let mut first = None;
        for id in 0..pool.n_expert() {
            let [gate, up, down] = pool.get(il, id)?.mats.as_slice() else {
                return None;
            };
            let shape = [IdMat::of(gate)?, IdMat::of(up)?, IdMat::of(down)?];
            if *first.get_or_insert(shape) != shape {
                return None;
            }
            for m in [gate, up, down] {
                let address = m.buf.device_address();
                if address == 0 {
                    return None;
                }
                table.extend_from_slice(&address.to_le_bytes());
            }
        }
        layers.push(first?);
    }
    Some((layers, table))
}

/// One id-indexed expert matrix over `k` slots of one token: `y[slot][row]` of the expert `ids[slot]`.
struct IdsProduct<'a> {
    mat: IdMat,
    /// The table entry of expert 0 of this layer and matrix.
    base: usize,
    /// Slot `slot` reads activation row `slot`; otherwise every slot reads the one row.
    per_slot: bool,
    ids: &'a Buffer,
    y: Bind<'a>,
    k: usize,
}

/// Records `p` over the activation already quantised in `scratch`. No barrier: products with separate outputs overlap.
fn dispatch_ids(
    dev: &Dev,
    rec: &mut Recorder,
    scratch: &ActScratch,
    card: &CardRoute,
    p: IdsProduct<'_>,
) -> Result<(), VkError> {
    let m = p.mat;
    // one token of `k` slots: the grid of the row-batched kernels
    let grid = [p.k as u32, (m.rows as u32).div_ceil(8).max(1), 1];
    let binds = [
        Bind::all(p.ids),
        Bind::all(card.table.buffer()),
        Bind::all(&scratch.q),
        Bind::all(&scratch.d),
        p.y,
        Bind::all(&dev.pipes.kvt),
    ];
    match m.kind {
        WKind::Q8_0 => dev.vk.dispatch(
            rec,
            need(&dev.pipes.q8_ids_rows, "matvec_q8_0_rows_ids")?,
            &binds[..5],
            &pc(&[
                m.rows as u32,
                (m.cols / 32) as u32,
                p.base as u32,
                u32::from(p.per_slot),
                p.k as u32,
            ]),
            grid,
        ),
        WKind::Quant(kind) => dev.vk.dispatch(
            rec,
            need(&dev.pipes.kquant_ids_rows, "kquant_matvec_rows_ids")?,
            &binds,
            &pc(&[
                m.rows as u32,
                m.cols as u32,
                kind | if p.per_slot { 0x100 } else { 0 },
                p.base as u32,
                p.k as u32,
            ]),
            grid,
        ),
        WKind::F32 => Err(err("F32 experts have no id kernel")),
    }
}

/// The id kernel's product of matrix `matrix` (0 gate, 1 up, 2 down) of layer `il` for the one expert a host-routed token
/// has at rank `choice`.
fn host_routed_product<'a>(
    card: &'a CardRoute,
    n_expert: usize,
    il: usize,
    choice: usize,
    mat: IdMat,
    matrix: usize,
    y: Bind<'a>,
) -> Result<IdsProduct<'a>, VkError> {
    let ids = card
        .ids
        .get(choice)
        .ok_or_else(|| err("more routed experts than choices"))?;
    Ok(IdsProduct {
        mat,
        base: il * n_expert * 3 + matrix,
        per_slot: false,
        ids: ids.buffer(),
        y,
        k: 1,
    })
}

impl RoutedLayer {
    /// The experts of one token selected by the router's ids on the card, and the combine step into `hidden`: the
    /// arithmetic of [`Self::record_moe_routed`], with the slot of an expert being its rank in the route.
    fn record_moe_on_card(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        card: &CardRoute,
        il: usize,
        mats: &[IdMat; 3],
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let r = self.routed()?;
        let cs = &self.cs;
        let (k, base) = (r.n_expert_used, il * r.n_expert * 3);
        let [gate, up, down] = *mats;
        let mut fmt = None;
        for (matrix, mat, y) in [(0, gate, &cs.g), (1, up, &cs.u)] {
            if fmt != Some(mat.fmt) {
                if fmt.is_some() {
                    dev.vk.barrier(rec);
                }
                let x = Bind::all(&cs.norm2);
                quantize_act_for(dev, &self.scratch, rec, x, mat.cols, 1, mat.fmt)?;
                fmt = Some(mat.fmt);
            }
            let p = IdsProduct {
                mat,
                base: base + matrix,
                per_slot: false,
                ids: &cs.route_ids,
                y: Bind::all(y),
                k,
            };
            dispatch_ids(dev, rec, &self.scratch, card, p)?;
        }
        dev.vk.barrier(rec);
        silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, k * r.ff)?;
        let x = Bind::all(&cs.act);
        quantize_act_for(dev, &self.scratch, rec, x, down.cols, k, down.fmt)?;
        let p = IdsProduct {
            mat: down,
            base: base + 2,
            per_slot: true,
            ids: &cs.route_ids,
            y: Bind::all(&cs.down_all),
            k,
        };
        dispatch_ids(dev, rec, &self.scratch, card, p)?;
        dev.vk.barrier(rec);
        self.record_combine(dev, rec, 1, hidden)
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
    /// `None` for a dense model and on a device that cannot route on the card.
    pub(crate) card: Option<CardRoute>,
    /// The mode that computes a decode token's missing experts on the host (S19-R196), when asked for and the file
    /// allows it. Owns an event and buffers of the device.
    pub(crate) cpu_miss: Option<Box<CpuMiss<'a>>>,
    /// The resident KV window, when the context is longer than it (ADR 0068).
    pub(crate) resident: Option<ResidentKv>,
}

impl<'a> RoutedGqaVk<'a> {
    /// Clears every layer's KV cache and the position.
    pub(crate) fn reset(&mut self, vk: &Vulkan) -> Result<(), VkError> {
        for layer in &mut self.layers {
            layer.reset(vk)?;
        }
        if let Some(r) = &mut self.resident {
            // the rings were zeroed with the host copies: any cell may be read from them
            r.window.restore(0);
        }
        self.pos = 0;
        Ok(())
    }

    /// Turns the mode of S19-R196 on, or says why this model does not have it (`Ok(false)`).
    pub(crate) fn enable_cpu_misses(&mut self, vk: &Vulkan) -> Result<bool, VkError> {
        let Some((names, dims, n_expert)) =
            self.experts.as_ref().and_then(Experts::gate_up_down_names)
        else {
            return Ok(false);
        };
        let set: &'a GgufSet = self.set;
        match CpuExperts::open(set, &names, dims, n_expert) {
            Ok(cpu) => {
                let (e, k) = (self.dims.e, self.dims.n_expert_used);
                self.cpu_miss = Some(Box::new(CpuMiss::new(vk, cpu, e, k)?));
                Ok(true)
            }
            Err(why) => {
                eprintln!("strata: CPU experts stay off for this file: {why}");
                Ok(false)
            }
        }
    }

    /// [`Self::enable_cpu_misses`] when `STRATA_VK_CPU_MISSES` is `1`.
    pub(crate) fn enable_cpu_misses_if_asked(&mut self, vk: &Vulkan) -> Result<(), VkError> {
        if strata_gguf::switch::equals("STRATA_VK_CPU_MISSES", "1") {
            self.enable_cpu_misses(vk)?;
        }
        Ok(())
    }

    /// The counters of the mode; `None` when it is off.
    pub(crate) fn cpu_miss_counts(&self) -> Option<CpuPoolCounts> {
        self.cpu_miss.as_ref().map(|c| c.counts)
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

    /// Where the cells are (S23-R018): with a resident window the ring's are on the card and the host holds them all.
    pub(crate) fn kv_usage(&self) -> KvUsage {
        let all = self.kv_bytes() as u64;
        match &self.resident {
            None => KvUsage {
                device: Some(all),
                host: None,
            },
            Some(r) => {
                let on_card = 2 * r.window.on_card(self.pos) as u64 * r.cell;
                KvUsage {
                    device: Some(on_card * self.layers.len() as u64),
                    host: Some(all),
                }
            }
        }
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

    /// Whether the next token can be routed on the card: every expert is resident now and of a type with an id kernel.
    /// Fills the address table again after the pool has changed, since an address of a dropped expert points at freed
    /// memory.
    fn card_route_ready(&mut self) -> Result<bool, VkError> {
        let (Some(experts), Some(card)) = (&self.experts, &mut self.card) else {
            return Ok(false);
        };
        let pool = experts.pool();
        if !pool.is_full() {
            return Ok(false);
        }
        let generation = pool.generation();
        if card.full.as_ref().is_none_or(|(g, _)| *g != generation) {
            let layers = match address_table(&pool, self.layers.len()) {
                Some((layers, bytes)) => {
                    card.table.write(0, &bytes)?;
                    Some(layers)
                }
                None => None,
            };
            card.full = Some((generation, layers));
        }
        Ok(matches!(card.full, Some((_, Some(_)))))
    }

    /// One token in one submission: every layer's prefix, experts and combine, then the head. The command buffer is
    /// recorded anew for each token. The route ids of all layers are read back afterwards for the pool's counts and
    /// recency; `pos` advances only when they are a route the host path would have accepted.
    fn run_token_on_card(
        &mut self,
        vk: &Vulkan,
        head: Option<u64>,
        rows: &(Vec<u8>, Vec<u8>),
    ) -> Result<Option<Vec<f32>>, VkError> {
        let dev = Dev {
            vk,
            pipes: &self.pipes,
        };
        let (Some(experts), Some(card)) = (&self.experts, &self.card) else {
            return Err(err("routing on the card was not prepared"));
        };
        let Some((_, Some(mats))) = &card.full else {
            return Err(err("routing on the card was not prepared"));
        };
        submit_with(vk, |rec| {
            vk.record_upload(
                rec,
                &[
                    (&self.hidden, 0u64, rows.0.as_slice()),
                    (&self.rope, 0u64, rows.1.as_slice()),
                ],
            )?;
            for (il, (layer, mats)) in self.layers.iter().zip(mats).enumerate() {
                let resident = self.resident.as_ref();
                layer.record_prefix(&dev, rec, 1, &self.hidden, &self.rope, resident, None)?;
                layer.record_moe_on_card(&dev, rec, card, il, mats, &self.hidden)?;
            }
            match head {
                Some(offset) => {
                    self.head
                        .record_rows(&dev, rec, &self.hidden, offset, self.dims.eps)
                }
                None => Ok(()),
            }
        })?;
        let (k, n_expert) = (self.dims.n_expert_used, self.dims.n_expert);
        let mut routes = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let ids = layer.read_route_ids(1)?;
            let routed = Routed::new(&ids, k, n_expert)?;
            // a router row that is not finite repeats expert 0: the host path refuses that, so this one does too
            if let Some(id) = ids
                .iter()
                .flatten()
                .find(|&&id| routed.choice_of(id).is_none())
            {
                return Err(err(format!("expert {id} was not routed to once")));
            }
            routes.push(routed);
        }
        // every expert is resident, so this only counts the routes and hits and marks the experts as used
        for (il, routed) in routes.iter().enumerate() {
            experts.run_batches(vk, self.set, il, routed, |_, _| Ok(()))?;
        }
        let logits = match head {
            Some(_) => Some(self.head.read_logits()?),
            None => None,
        };
        for layer in &mut self.layers {
            layer.pos += 1;
        }
        self.pos += 1;
        Ok(logits)
    }

    /// Runs every layer over the `t` rows whose bytes `rows` came from [`Self::row_bytes`]; the output stays in `hidden`.
    /// With `head`, the head then runs over the row at that byte offset and its logits are returned.
    ///
    /// One row of a routed model goes to [`Self::run_token_on_card`] when that can run. Otherwise:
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
        // before anything is submitted: a chunk that fails has perhaps overwritten rows of the rings
        if let Some(r) = &mut self.resident {
            r.spans = r.window.append(self.pos, t);
        }
        if t == 1 && self.card_route_ready()? {
            return self.run_token_on_card(vk, head, rows);
        }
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
        let resident = self.resident.as_ref();
        // only a single token computes misses on the host: prompt chunks load them
        let mut cpu = self.cpu_miss.as_deref_mut().filter(|_| t == 1);
        let mut missed_any = false;
        submit_with(vk, |rec| {
            vk.record_upload(rec, &upload)?;
            let norm = cpu.as_deref().map(|c| &c.norm);
            self.layers[0].record_prefix(&dev, rec, t, hidden, rope, resident, norm)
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
            let card = &mut self.card;
            if let Some(cpu) = cpu.as_deref_mut() {
                cpu.counts.layers += 1;
                cpu.counts.routed += k as u64;
                // a repeated route is left to the path below, which refuses it
                let distinct = routed.ids().len() == k;
                let (held, missed): (Vec<usize>, Vec<usize>) = {
                    let pool = experts.pool();
                    routed
                        .ids()
                        .into_iter()
                        .partition(|&id| pool.get(il, id).is_some())
                };
                if distinct && !missed.is_empty() {
                    missed_any = true;
                    let step = MissStep {
                        il,
                        routed: &routed,
                        held: &held,
                        missed: &missed,
                        n_expert,
                    };
                    let card = card.as_mut();
                    step.run(
                        &dev,
                        cpu,
                        experts,
                        card,
                        &layers[il],
                        |rec, norm| {
                            if next < n {
                                let next = &layers[next];
                                next.record_prefix(&dev, rec, t, hidden, rope, resident, Some(norm))
                            } else if let Some(offset) = head {
                                head_unit.record_rows(&dev, rec, hidden, offset, eps)
                            } else {
                                Ok(())
                            }
                        },
                        hidden,
                    )?;
                    continue;
                }
            }
            let norm = cpu.as_deref().map(|c| &c.norm);
            experts.run_batches(vk, self.set, il, &routed, |held, last| {
                chained |= last;
                let on_card = match card {
                    Some(card) if t == 1 => {
                        card.bind_held(il, n_expert, &routed, held)?;
                        Some((&*card, il))
                    }
                    _ => None,
                };
                submit_with(vk, |rec| {
                    let layer = &layers[il];
                    layer.record_moe_routed(&dev, rec, &routed, held, t, last, on_card, hidden)?;
                    if !last {
                        Ok(())
                    } else if next < n {
                        layers[next].record_prefix(&dev, rec, t, hidden, rope, resident, norm)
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
        if missed_any && let Some(cpu) = cpu {
            cpu.missed_tokens += 1;
            if cpu.missed_tokens >= SWAP_EVERY {
                cpu.missed_tokens = 0;
                // the token is done and nothing is in flight; a swap that fails leaves the pool consistent
                let counts = experts.pool().route_counts();
                if let Err(e) = experts.adapt(vk, self.set, &counts, SWAP_EVERY) {
                    eprintln!("strata: expert swaps after a token failed: {e}");
                }
            }
        }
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
            let resident = self.resident.as_ref();
            layer.record_layer(dev, rec, t, &self.hidden, &self.rope, resident)?;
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
            .map(|l| {
                // the cache of all cells: the host copy where the card holds a window of it
                let (kc, vc) = match &l.cs.host {
                    Some(h) => (&h.kc, &h.vc),
                    None => (&l.cs.kc, &l.cs.vc),
                };
                AttnKv { kc, vc, width }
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
        if let Some(r) = &mut self.resident {
            let spans = r.window.restore(pos);
            if pos > 0 {
                submit_with(vk, |rec| {
                    for l in &self.layers {
                        if let Some(h) = &l.cs.host {
                            r.record_ring(vk, rec, h, &l.cs, &spans);
                        }
                    }
                    vk.barrier(rec);
                    Ok(())
                })?;
            }
        }
        for layer in &mut self.layers {
            layer.pos = pos;
        }
        self.pos = pos;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use strata_engine::mixtral::Mixtral;
    use strata_engine::qwen2moe::Qwen2Moe;
    use strata_engine::qwen3moe::Qwen3Moe;
    use strata_gguf::GgmlType;
    use strata_testkit::device::fixture::{Cfg, Family, write};
    use strata_testkit::parity::{set_of, worst_of_row};
    use strata_testkit::{self as testkit, faults};

    use super::*;
    use crate::pooled::TierPool;
    use crate::{MixtralVk, Qwen2Vk, Qwen3Vk, VkEngine};

    trait Engine<'a>: VkEngine + Sized {
        fn open_full(set: &'a GgufSet) -> Self;
        fn core(&self) -> &RoutedGqaVk<'a>;
        /// Asks for the mode of S19-R196; whether this model has it.
        fn cpu_on(&mut self) -> bool;
        /// The CPU engine's logits after each of `tokens`, fed one at a time.
        fn cpu_engine(set: &'a GgufSet, tokens: &[u32]) -> Vec<Vec<f32>>;
    }

    macro_rules! engine {
        ($($ty:ident: $cpu:ident),+) => {$(
            impl<'a> Engine<'a> for $ty<'a> {
                fn open_full(set: &'a GgufSet) -> Self {
                    $ty::open_pooled(set, 64, u64::MAX).unwrap()
                }
                fn core(&self) -> &RoutedGqaVk<'a> {
                    &self.core
                }
                fn cpu_on(&mut self) -> bool {
                    self.core.enable_cpu_misses(&self.vk).unwrap()
                }
                fn cpu_engine(set: &'a GgufSet, tokens: &[u32]) -> Vec<Vec<f32>> {
                    let model = $cpu::load(set).unwrap();
                    let mut st = model.new_state();
                    tokens.iter().map(|&t| model.forward(&mut st, t).unwrap()).collect()
                }
            }
        )+};
    }
    engine!(Qwen3Vk: Qwen3Moe, Qwen2Vk: Qwen2Moe, MixtralVk: Mixtral);

    const PROMPT: [u32; 3] = [7, 19, 3];
    const NEXT: [u32; 4] = [42, 5, 11, 23];

    /// The waits of one step and its logits.
    fn timed(e: &mut dyn VkEngine, token: u32) -> (usize, Vec<f32>) {
        let before = faults::waits();
        let logits = e.step(token).unwrap();
        (faults::waits() - before, logits)
    }

    /// The prompt, one step (which may fill the address table), then [`NEXT`] with the waits of each step.
    fn run(e: &mut dyn VkEngine) -> Vec<(usize, Vec<f32>)> {
        e.reset().unwrap();
        e.prefill(&PROMPT).unwrap();
        let first = (0, e.step(2).unwrap());
        std::iter::once(first)
            .chain(NEXT.map(|t| timed(e, t)))
            .collect()
    }

    fn logits(steps: &[(usize, Vec<f32>)]) -> Vec<&Vec<f32>> {
        steps.iter().map(|(_, l)| l).collect()
    }

    fn route_counts<'a>(e: &impl Engine<'a>) -> Vec<u64> {
        e.core().experts.as_ref().unwrap().route_counts()
    }

    /// A full pool (routed on the card) against a pool one byte short, and against a pool of about one expert, whose
    /// token runs in several batches (both routed on the host).
    fn card_matches_host<'a, E: Engine<'a>>(set: &'a GgufSet, what: &str) {
        card_matches_budget::<E>(set, what, |total, _| total - 1);
        card_matches_budget::<E>(set, what, |total, experts| total / experts);
    }

    fn card_matches_budget<'a, E: Engine<'a>>(
        set: &'a GgufSet,
        what: &str,
        budget: fn(u64, u64) -> u64,
    ) {
        let mut card = E::open_full(set);
        let mut host = E::open_full(set);
        let tier = host.expert_tier().unwrap();
        let total = tier.expert_total_bytes();
        let experts = (tier.n_expert() * host.layer_count()) as u64;
        host.expert_tier_mut()
            .unwrap()
            .resize_expert_cache_bytes(budget(total, experts))
            .unwrap();
        let (on_card, on_host) = (run(&mut card), run(&mut host));
        assert!(
            on_card[1..].iter().all(|(w, _)| *w == 1),
            "{what}: a token routed on the card is one submission"
        );
        assert!(
            on_host[1..].iter().all(|(w, _)| *w > card.layer_count()),
            "{what}: a pool that is not full routes on the host"
        );
        assert_eq!(logits(&on_card), logits(&on_host), "{what}");
        assert_eq!(route_counts(&card), route_counts(&host), "{what}");
        assert_eq!(card.core().positions(), host.core().positions());
        let stats = card.expert_tier().unwrap().take_expert_stats();
        assert_eq!(stats.misses, 0, "{what}");
        assert!(stats.hits > 0, "{what}: the routed uses are counted");
    }

    fn q8_opts() -> testkit::MoeOpts {
        testkit::MoeOpts {
            quantised: true,
            ..testkit::MoeOpts::default()
        }
    }

    fn cfg(family: Family, ty: GgmlType) -> Cfg {
        let mut c = Cfg::base(family, 5);
        c.weight = ty;
        c
    }

    const KQUANTS: [GgmlType; 4] = [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Iq4Xs];

    // covers S19-R191
    #[test]
    fn synthetic_card_routed_q8_tokens_match_the_host_routed_ones() {
        let bytes = testkit::tiny_qwen3moe_opts(11, &q8_opts());
        card_matches_host::<Qwen3Vk>(&set_of(&bytes), "qwen3moe Q8_0");
        let bytes = testkit::tiny_qwen2moe_opts(11, &q8_opts());
        card_matches_host::<Qwen2Vk>(&set_of(&bytes), "qwen2moe Q8_0");
        let bytes = testkit::tiny_mixtral_opts(11, &q8_opts());
        card_matches_host::<MixtralVk>(&set_of(&bytes), "mixtral Q8_0");
    }

    // covers S19-R191
    #[test]
    fn synthetic_card_routed_kquant_tokens_match_the_host_routed_ones() {
        for ty in KQUANTS {
            let bytes = write(&cfg(Family::Qwen3Moe, ty));
            card_matches_host::<Qwen3Vk>(&set_of(&bytes), &format!("qwen3moe {ty:?}"));
        }
        let bytes = write(&cfg(Family::Qwen2Moe, GgmlType::Q4K));
        card_matches_host::<Qwen2Vk>(&set_of(&bytes), "qwen2moe Q4_K");
        let bytes = write(&cfg(Family::Mixtral, GgmlType::Q5K));
        card_matches_host::<MixtralVk>(&set_of(&bytes), "mixtral Q5_K");
    }

    // covers S19-R191: the type may differ between the matrices and between the layers
    #[test]
    fn synthetic_card_routed_mixed_types_match_the_host_routed_ones() {
        let mut c = cfg(Family::Qwen3Moe, GgmlType::Q4K);
        c.overrides = vec![
            ("blk.0.ffn_up_exps.weight".into(), GgmlType::Q8_0),
            ("blk.1.ffn_down_exps.weight".into(), GgmlType::Q8_0),
        ];
        let bytes = write(&c);
        card_matches_host::<Qwen3Vk>(&set_of(&bytes), "qwen3moe mixed");
    }

    fn stays_on_the_host<'a, E: Engine<'a>>(set: &'a GgufSet, what: &str) {
        let mut e = E::open_full(set);
        let layers = e.layer_count();
        assert!(
            run(&mut e)[1..].iter().all(|(w, _)| *w == layers + 1),
            "{what}: an expert type without an id kernel is routed on the host"
        );
    }

    // covers S19-R191
    #[test]
    fn synthetic_uncovered_expert_types_stay_host_routed() {
        let f32s = testkit::MoeOpts::default();
        let bytes = testkit::tiny_qwen3moe_opts(11, &f32s);
        stays_on_the_host::<Qwen3Vk>(&set_of(&bytes), "qwen3moe F32");
        let bytes = write(&Cfg::mixtral_q2k(3));
        stays_on_the_host::<MixtralVk>(&set_of(&bytes), "mixtral Q2_K");
        let bytes = write(&cfg(Family::Qwen2Moe, GgmlType::Iq4Nl));
        stays_on_the_host::<Qwen2Vk>(&set_of(&bytes), "qwen2moe IQ4_NL");
    }

    fn shrink_then_grow<'a, E: Engine<'a>>(set: &'a GgufSet, what: &str) {
        let mut reference = E::open_full(set);
        let want = run(&mut reference);
        let mut e = E::open_full(set);
        let total = e.expert_tier().unwrap().expert_total_bytes();
        e.prefill(&PROMPT).unwrap();
        assert_eq!(e.step(2).unwrap(), want[0].1, "{what}");
        assert_eq!(e.step(NEXT[0]).unwrap(), want[1].1, "{what}");
        let tier = e.expert_tier_mut().unwrap();
        tier.resize_expert_cache_bytes(total / 2).unwrap();
        let (waits, got) = timed(&mut e, NEXT[1]);
        assert!(waits > 1, "{what}: a shrunk pool routes on the host");
        assert_eq!(got, want[2].1, "{what}");
        let tier = e.expert_tier_mut().unwrap();
        tier.resize_expert_cache_bytes(total).unwrap();
        tier.preload_hottest(&[], usize::MAX).unwrap();
        // the experts have new addresses: this token fills the table again
        assert_eq!(e.step(NEXT[2]).unwrap(), want[3].1, "{what}");
        let (waits, got) = timed(&mut e, NEXT[3]);
        assert_eq!(waits, 1, "{what}: a full pool routes on the card again");
        assert_eq!(got, want[4].1, "{what}");
    }

    // covers S19-R191
    #[test]
    fn synthetic_card_routing_follows_a_shrink_and_a_grow() {
        let bytes = write(&cfg(Family::Qwen3Moe, GgmlType::Q4K));
        shrink_then_grow::<Qwen3Vk>(&set_of(&bytes), "qwen3moe Q4_K");
        let bytes = testkit::tiny_qwen2moe_opts(11, &q8_opts());
        shrink_then_grow::<Qwen2Vk>(&set_of(&bytes), "qwen2moe Q8_0");
        let bytes = testkit::tiny_mixtral_opts(11, &q8_opts());
        shrink_then_grow::<MixtralVk>(&set_of(&bytes), "mixtral Q8_0");
    }

    // covers S19-R191
    #[test]
    fn synthetic_card_routed_failed_token_keeps_the_position() {
        let bytes = testkit::tiny_qwen3moe_opts(11, &q8_opts());
        let set = set_of(&bytes);
        let mut clean = Qwen3Vk::open_full(&set);
        clean.step(7).unwrap();
        let want = clean.step(19).unwrap();
        let mut e = Qwen3Vk::open_full(&set);
        e.step(7).unwrap();
        let guard = faults::lock();
        faults::arm(faults::Fault::Record, 0, 1);
        let failed = e.step(19);
        faults::disarm();
        drop(guard);
        assert!(
            failed.is_err(),
            "the injected recording failure must surface"
        );
        assert_eq!(e.core.positions(), 1, "a failed step must not advance");
        assert_eq!(e.step(19).unwrap(), want);
    }

    fn argmax(v: &[f32]) -> usize {
        (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
    }

    /// A pool of `budget` bytes with the missing experts computed on the host, over 24 teacher-forced tokens against
    /// the CPU engine, within the bounds of S19-R056 for quantised weights.
    fn cpu_misses_match_the_cpu_engine<'a, E: Engine<'a>>(
        set: &'a GgufSet,
        what: &str,
        budget: fn(u64, u64) -> u64,
    ) {
        let tokens: Vec<u32> = (0..27).map(|i| (7 + 13 * i) % 96).collect();
        let want = E::cpu_engine(set, &tokens);
        let open = || {
            let mut e = E::open_full(set);
            let total = e.expert_tier().unwrap().expert_total_bytes();
            let experts = (e.expert_tier().unwrap().n_expert() * e.layer_count()) as u64;
            e.expert_tier_mut()
                .unwrap()
                .resize_expert_cache_bytes(budget(total, experts))
                .unwrap();
            e.prefill(&tokens[..3]).unwrap();
            e
        };
        // the same pool with the mode off, to tell a miss of the bounds that this mode causes from one it does not
        let mut off = open();
        let (mut off_worst, mut off_above) = (0f64, 0);
        for (i, &token) in tokens.iter().enumerate().skip(3) {
            let rel = worst_of_row(&off.step(token).unwrap(), &want[i]);
            off_worst = off_worst.max(rel);
            off_above += usize::from(rel > 2e-2);
        }
        let mut e = open();
        assert!(e.cpu_on(), "{what}");
        e.expert_tier().unwrap().take_expert_stats();
        let residency = e.expert_tier().unwrap().expert_residency().0;
        let layers = e.layer_count();
        let (mut worst, mut above) = (0f64, 0);
        for (i, &token) in tokens.iter().enumerate().skip(3) {
            let (waits, got) = timed(&mut e, token);
            let rel = worst_of_row(&got, &want[i]);
            worst = worst.max(rel);
            above += usize::from(rel > 2e-2);
            let (a, b) = (argmax(&got), argmax(&want[i]));
            let max = want[i].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(
                a == b || f64::from(want[i][b] - want[i][a]) <= 2.0 * rel * f64::from(max),
                "{what}: token {i} picks {a}, the CPU {b}"
            );
            // before the first swap pass nothing is loaded
            if i < 3 + SWAP_EVERY - 1 {
                assert!(
                    waits <= layers + 1,
                    "{what}: at most a wait a layer, not {waits}"
                );
                assert_eq!(
                    e.expert_tier().unwrap().expert_residency().0,
                    residency,
                    "{what}: a decode token loads nothing"
                );
            }
        }
        let figures = format!(
            "{what}: worst {worst:e}, {above} above 2e-2 (mode off: {off_worst:e}, {off_above})"
        );
        eprintln!("S19-R196 {figures}");
        assert!(worst <= 5e-2 && above <= 2, "{figures}");
        let c = e.expert_tier().unwrap().cpu_miss_counts().unwrap();
        let k = e.core().dims.n_expert_used as u64;
        assert_eq!(c.layers, (24 * layers) as u64, "{what}");
        assert_eq!(c.routed, c.layers * k, "{what}");
        assert!(c.taken > 0 && c.taken <= c.routed, "{what}: {c:?}");
        eprintln!("S19-R196 {what}: {c:?}");
    }

    // covers S19-R196
    #[test]
    fn synthetic_cpu_computed_misses_match_the_cpu_engine() {
        let budgets: [fn(u64, u64) -> u64; 2] =
            [|total, _| total / 2, |total, experts| total / experts];
        for budget in budgets {
            for ty in [
                GgmlType::Q8_0,
                GgmlType::Q4K,
                GgmlType::Q5K,
                GgmlType::Iq4Xs,
            ] {
                let bytes = write(&cfg(Family::Qwen3Moe, ty));
                let what = format!("qwen3moe {ty:?}");
                cpu_misses_match_the_cpu_engine::<Qwen3Vk>(&set_of(&bytes), &what, budget);
            }
            let bytes = write(&cfg(Family::Qwen2Moe, GgmlType::Q4K));
            cpu_misses_match_the_cpu_engine::<Qwen2Vk>(&set_of(&bytes), "qwen2moe Q4_K", budget);
            let bytes = write(&cfg(Family::Mixtral, GgmlType::Q5K));
            cpu_misses_match_the_cpu_engine::<MixtralVk>(&set_of(&bytes), "mixtral Q5_K", budget);
        }
    }

    // covers S19-R196
    #[test]
    fn synthetic_cpu_misses_leave_a_full_pool_and_other_types_alone() {
        let bytes = write(&cfg(Family::Qwen3Moe, GgmlType::Q4K));
        let set = set_of(&bytes);
        let mut off = Qwen3Vk::open_full(&set);
        let mut on = Qwen3Vk::open_full(&set);
        assert!(on.cpu_on());
        let (want, got) = (run(&mut off), run(&mut on));
        assert!(got[1..].iter().all(|(w, _)| *w == 1), "routed on the card");
        assert_eq!(logits(&want), logits(&got));
        assert_eq!(on.core.cpu_miss_counts().unwrap().layers, 0);

        let bytes = testkit::tiny_qwen3moe_opts(11, &testkit::MoeOpts::default());
        assert!(!Qwen3Vk::open_full(&set_of(&bytes)).cpu_on(), "F32");
        let bytes = write(&Cfg::mixtral_q2k(3));
        assert!(!MixtralVk::open_full(&set_of(&bytes)).cpu_on(), "Q2_K");
    }

    // covers S19-R196: the event of a submission that waits for the host is set when the host fails too
    #[test]
    fn synthetic_cpu_misses_failed_after_the_submission_keep_the_position() {
        let bytes = write(&cfg(Family::Qwen3Moe, GgmlType::Q4K));
        let set = set_of(&bytes);
        let open = || {
            let mut e = Qwen3Vk::open_full(&set);
            assert!(e.cpu_on());
            let total = e.expert_tier().unwrap().expert_total_bytes();
            let tier = e.expert_tier_mut().unwrap();
            tier.resize_expert_cache_bytes(total / 8).unwrap();
            e
        };
        let mut clean = open();
        clean.step(7).unwrap();
        let want = clean.step(19).unwrap();
        let mut e = open();
        e.step(7).unwrap();
        let guard = faults::lock();
        faults::arm(faults::Fault::Launch, 0, 1);
        let failed = e.step(19);
        faults::disarm();
        drop(guard);
        assert!(failed.is_err(), "the injected failure must surface");
        assert_eq!(e.core.positions(), 1, "a failed step must not advance");
        assert_eq!(e.step(19).unwrap(), want);
    }
}
