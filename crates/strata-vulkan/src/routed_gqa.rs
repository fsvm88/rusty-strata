//! Attention block and chunk scratch shared by the routed-MoE Vulkan engines: `qwen3`/`qwen3moe` (and dense `qwen3`),
//! `qwen2moe` and `mixtral`. The three record the same GQA attention for a chunk of `t` rows: RMS norm, the Q/K/V
//! projections, the step after them, RoPE on q and k, the cache writes, then the prompt attention. What differs between
//! them is data and is carried as data here ([`QkStep`], [`RopeKind`], [`ChunkShape`]); each engine keeps its own layer
//! and its own public type.

use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, d, err, matvec_rows, matvec_rows_shared, need, pc, rmsnorm,
    zero,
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
