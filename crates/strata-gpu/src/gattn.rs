//! The gated full-attention mixer of the qwen4exp and qwen35moe full-attention layers on the device (spec S19-R091, G6d):
//! the device twin of the `Mixer::Attn` branch of `Qwen4Exp::forward` (`strata_engine::model4`).
//!
//! One token is pushed into a [`Graph`] as dispatches, in the order of the CPU branch: the quantised projections q
//! (which holds the query and the output gate, `2 * head_dim` rows per head), k and v; the query/gate split; the per-head
//! RMS norm of q and k; the partial NEOX rope with imrope sections; the append of k and v to the device KV cache; dense
//! single-token GQA attention (`attention_decode.wgsl`, no indexer: exact within the engine's `dense_limit`); the sigmoid
//! output gate; the output projection. The rope angles are a host table written at push time, as S19-R006 does for the
//! dense layers. The KV cache is f32 and stays on the device.
//!
//! Each [`GatedAttention::push`] takes the position of the token it computes: the graph of that push must be executed
//! before the next push, because the position is written to the device when the push is made.
#![allow(
    clippy::expect_used,
    clippy::unreachable,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use strata_engine::rope::{Sections, pair_on_extra_track};

use crate::delta::{MixerMatrix, act_in, quantise};
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Copy, Graph, Step};
use crate::kquant::WeightKind;
use crate::layer::{check_len, check_matrix};
use crate::ops::{AttnBuffers, AttnDims, HadamardSite, Ops, pipeline};
use crate::qsa::{QsaDev, QsaShape, QsaWeights};
use crate::scratch::QuantPair;

/// The QSA indexer of a gated attention layer (spec S19-R110): present when the model's attention layers are sparse
/// (a compress ratio above 0 and the `indexer.*` tensors). The rope, epsilon and cache capacity come from the layer's
/// own [`GattnShape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GattnIndex {
    /// Indexer query heads.
    pub n_head: usize,
    /// Indexer key length (values per key).
    pub dim: usize,
    /// Cell budget in whole blocks (`top_k + ratio - 1` cells are attended).
    pub top_k: usize,
    /// Cells per indexer block.
    pub ratio: usize,
}

/// Shape of the gated attention (the attention keys of the engine's `Hp4`, plus the model width).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GattnShape {
    /// Model width (the input and output of the mixer).
    pub embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads (`n_head` must be a multiple of it).
    pub n_kv_head: usize,
    /// Head dimension (at most 256).
    pub head_dim: usize,
    /// Rotated dimensions per head (even, at most `head_dim`); the rest of each head passes through.
    pub n_rot: usize,
    /// RMS norm epsilon.
    pub eps: f32,
    /// RoPE frequency base.
    pub rope_base: f32,
    /// KV cache capacity in cells.
    pub max_ctx: usize,
    /// The layer's QSA indexer, when it has one (S19-R110).
    pub indexer: Option<GattnIndex>,
}

/// The weights of one gated attention layer. `q` is `[2 * n_head * head_dim, embd]` (query rows, then the gate rows, per
/// head), `k` and `v` are `[n_kv_head * head_dim, embd]`, `o` is `[embd, n_head * head_dim]`. `q_norm` and `k_norm` are
/// the f32 per-head RMS gains `[head_dim]`.
#[derive(Clone, Copy)]
pub struct GattnWeights<'a> {
    /// Query and gate projection.
    pub q: MixerMatrix<'a>,
    /// Key projection.
    pub k: MixerMatrix<'a>,
    /// Value projection.
    pub v: MixerMatrix<'a>,
    /// Output projection.
    pub o: MixerMatrix<'a>,
    /// Query RMS gain `[head_dim]`.
    pub q_norm: &'a [f32],
    /// Key RMS gain `[head_dim]`.
    pub k_norm: &'a [f32],
    /// The QSA indexer's weights, when the layer's shape has an indexer (S19-R110).
    pub indexer: Option<QsaWeights<'a>>,
}

/// The rope angle table of one token: `(cos, sin)` of each of the `n_rot / 2` pairs, interleaved as `cs[2i]`, `cs[2i+1]`.
/// Computed as `rope::rope_text_with` computes its angles (the repeated f32 multiplication of `pair_cos_sin`, then
/// `cos` and `sin` in f32); a pair on the imrope extra track gets `(1, 0)`.
pub(crate) fn rope_pairs(
    n_rot: usize,
    pos: u32,
    freq_base: f32,
    sections: Option<&Sections>,
) -> Vec<f32> {
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut theta = pos as f32;
    let mut out = Vec::with_capacity(n_rot);
    for pair in 0..n_rot / 2 {
        if sections.is_some_and(|s| pair_on_extra_track(pair, s)) {
            out.extend([1.0, 0.0]);
        } else {
            out.extend([theta.cos(), theta.sin()]);
        }
        theta *= theta_scale;
    }
    out
}

/// The compiled pipelines of the three kernels of this layer that the device has no other op for.
struct Kernels {
    split: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    gate: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(gpu: &Gpu) -> Self {
        Self {
            split: pipeline(
                gpu,
                "gattn_split",
                include_str!("shaders/gattn_split.wgsl"),
                "main",
            ),
            rope: pipeline(
                gpu,
                "gattn_rope",
                include_str!("shaders/gattn_rope.wgsl"),
                "main",
            ),
            gate: pipeline(
                gpu,
                "gattn_gate",
                include_str!("shaders/gattn_gate.wgsl"),
                "main",
            ),
        }
    }
}

/// A projection on the device: its weight buffer and kind.
struct Proj {
    w: wgpu::Buffer,
    kind: WeightKind,
}

impl Proj {
    /// Uploads a matrix of file kind `kind` in its device form (a PTQ1_0 matrix is repacked to PQ2_0, see
    /// `kquant::device_form`).
    fn of(gpu: &Gpu, kind: WeightKind, bytes: &[u8], cols: usize) -> Self {
        let (kind, bytes) = crate::kquant::device_form(kind, bytes, cols);
        Self {
            w: gpu.upload(&bytes),
            kind,
        }
    }
}

/// The scratch of a batched attention chunk of up to `t` tokens ([`GatedAttention::push_chunk`]): the rows of every batched projection, the
/// rows of the per-token core's result, and the per-token position data (token uniforms and rope angles), one set per model (the layers
/// share the positions and the rope parameters).
pub struct AttnChunk {
    t: usize,
    e: usize,
    qdim: usize,
    kvdim: usize,
    n_rot: usize,
    xh: wgpu::Buffer,
    xq: QuantPair,
    qfull_rows: wgpu::Buffer,
    k_rows: wgpu::Buffer,
    v_rows: wgpu::Buffer,
    att_rows: wgpu::Buffer,
    ah: wgpu::Buffer,
    aq: QuantPair,
    tok_rows: wgpu::Buffer,
    cs_rows: wgpu::Buffer,
}

impl AttnChunk {
    /// Scratch for chunks of at most `t` tokens (`1..=KQ_MAX_T`) of an attention mixer of `shape`.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a `t` outside the tiled kernels' limits; the errors of the allocations.
    pub fn new(ops: &Ops, shape: &GattnShape, t: usize) -> Result<Self, GpuError> {
        if t == 0 || t > crate::kquant::KQ_MAX_T as usize {
            return Err(GpuError::Shape(format!(
                "an attention chunk of {t} tokens is outside 1..={}",
                crate::kquant::KQ_MAX_T
            )));
        }
        let gpu = ops.gpu();
        let (e, qdim, kvdim) = (
            shape.embd,
            shape.n_head * shape.head_dim,
            shape.n_kv_head * shape.head_dim,
        );
        let b = |n: usize| ops.buf_zero(4 * n as u64);
        Ok(Self {
            t,
            e,
            qdim,
            kvdim,
            n_rot: shape.n_rot,
            xh: b(t * e)?,
            xq: QuantPair::new_mult(gpu, e, t)?.0,
            qfull_rows: b(t * 2 * qdim)?,
            k_rows: b(t * kvdim)?,
            v_rows: b(t * kvdim)?,
            att_rows: b(t * qdim)?,
            ah: b(t * qdim)?,
            aq: QuantPair::new_mult(gpu, qdim, t)?.0,
            tok_rows: b(t * 4)?,
            cs_rows: b(t * shape.n_rot)?,
        })
    }
}

/// The gated full-attention mixer of one layer on the device (spec S19-R091), with its KV cache.
pub struct GatedAttention {
    shape: GattnShape,
    sections: Option<Sections>,
    kernels: Kernels,
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    /// Keys `[max_ctx][n_kv][head_dim]` and values, f32, persistent.
    kc: wgpu::Buffer,
    vc: wgpu::Buffer,
    /// The quantised input of the projections (`embd` values) and of the output projection (`n_head * head_dim`).
    xq: QuantPair,
    aq: QuantPair,
    /// The rope angles of the position (`n_rot` values) and the token uniform `{pos, pos + 1}`.
    cs: wgpu::Buffer,
    tok: wgpu::Buffer,
    qfull: wgpu::Buffer,
    kraw: wgpu::Buffer,
    vraw: wgpu::Buffer,
    qraw: wgpu::Buffer,
    gate: wgpu::Buffer,
    qn: wgpu::Buffer,
    kn: wgpu::Buffer,
    q_rot: wgpu::Buffer,
    /// Score scratch `[n_head][max_ctx]`.
    sc: wgpu::Buffer,
    /// The attention output, gated in place.
    att: wgpu::Buffer,
    /// The QSA indexer, when the layer is sparse (S19-R110); `push` then masks the attention with its selection.
    /// Boxed: a `QsaDev` holds many buffers, and `GatedAttention` sits in an enum beside much smaller mixers.
    qsa: Option<Box<QsaDev>>,
    /// The indexer's cells per block, for [`crate::ops::Ops::attention_qsa`].
    index_ratio: usize,
    /// The Hadamard transforms of a folded file (the normed input of q, k and v; the attention output before the output
    /// projection), when present; see [`GatedAttention::with_hadamard`].
    hd: Option<AttnHd>,
}

/// The Hadamard sites of a gated attention mixer and their scratch.
struct AttnHd {
    norm: HadamardSite,
    att: HadamardSite,
    /// The transformed input (`embd` values) and the transformed attention output (`n_head * head_dim` values).
    xh: wgpu::Buffer,
    ah: wgpu::Buffer,
}

impl GatedAttention {
    /// Checks every shape and weight (before any upload), uploads the weights, and allocates the KV cache (zeroed) and the
    /// scratch of one token.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or weight that does not fit: a zero dimension, `head_dim` over 256, an odd or
    /// oversized `n_rot`, `n_head` not a multiple of `n_kv_head`, non-positive `eps` or `rope_base`, sections with a
    /// zero sum, or a matrix or gain of the wrong size or a kind that cannot hold its columns.
    pub fn new(
        ops: &Ops,
        shape: GattnShape,
        sections: Option<Sections>,
        w: &GattnWeights,
    ) -> Result<Self, GpuError> {
        let gpu = ops.gpu();
        let s = shape;
        let bad = |m: String| Err(GpuError::Shape(m));
        if s.embd == 0 || s.n_head == 0 || s.n_kv_head == 0 || s.head_dim == 0 || s.max_ctx == 0 {
            return bad("every dimension must be positive".into());
        }
        if s.head_dim > 256 {
            return bad(format!("head_dim {} must be at most 256", s.head_dim));
        }
        if s.n_rot < 2 || !s.n_rot.is_multiple_of(2) || s.n_rot > s.head_dim {
            return bad(format!(
                "n_rot {} must be even, at least 2 and at most head_dim {}",
                s.n_rot, s.head_dim
            ));
        }
        if !s.n_head.is_multiple_of(s.n_kv_head) {
            return bad("n_head must be a multiple of n_kv_head".into());
        }
        if !(s.eps > 0.0 && s.rope_base > 0.0 && s.rope_base.is_finite()) {
            return bad("eps and rope_base must be positive".into());
        }
        if sections.is_some_and(|sec| sec.iter().sum::<usize>() == 0) {
            return bad("rope sections must have a positive sum".into());
        }
        let (e, hd, nh, nkv) = (s.embd, s.head_dim, s.n_head, s.n_kv_head);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        check_matrix("q", w.q.bytes, 2 * qdim, e, w.q.kind)?;
        check_matrix("k", w.k.bytes, kvdim, e, w.k.kind)?;
        check_matrix("v", w.v.bytes, kvdim, e, w.v.kind)?;
        check_matrix("o", w.o.bytes, e, qdim, w.o.kind)?;
        check_len("q_norm", w.q_norm.len(), hd)?;
        check_len("k_norm", w.k_norm.len(), hd)?;
        if s.indexer.is_some() != w.indexer.is_some() {
            return bad(format!(
                "the layer's shape {} an indexer but its weights {} one",
                if s.indexer.is_some() { "has" } else { "has no" },
                if w.indexer.is_some() {
                    "have"
                } else {
                    "have no"
                },
            ));
        }
        // the QSA indexer (S19-R110), when the layer has one: its rope, epsilon and capacity follow the attention's
        let qsa = match (s.indexer, w.indexer) {
            (Some(ix), Some(iw)) => Some(Box::new(QsaDev::new(
                ops,
                QsaShape {
                    n_embd: e,
                    n_head: ix.n_head,
                    dim: ix.dim,
                    top_k: ix.top_k,
                    ratio: ix.ratio,
                    n_rot: s.n_rot,
                    eps: s.eps,
                    max_ctx: s.max_ctx,
                    rope_base: s.rope_base,
                },
                sections,
                &iw,
            )?)),
            _ => None,
        };

        let kernels = Kernels::new(gpu);
        let (xq, _) = QuantPair::new(gpu, e)?;
        let (aq, _) = QuantPair::new(gpu, qdim)?;
        let f32s = |n: usize| ops.buf_zero(n as u64 * 4);
        let cache_bytes = (s.max_ctx * kvdim * 4) as u64;
        // a zero-size allocation above returns a 4-byte stand-in with the error recorded: surface it here, not on the
        // first `reset` (a direct user of this type has no engine `take_pending_error` call)
        if let Some(e) = gpu.take_pending_error() {
            return Err(e);
        }
        Ok(Self {
            shape,
            sections,
            kernels,
            q: Proj::of(gpu, w.q.kind, w.q.bytes, e),
            k: Proj::of(gpu, w.k.kind, w.k.bytes, e),
            v: Proj::of(gpu, w.v.kind, w.v.bytes, e),
            o: Proj::of(gpu, w.o.kind, w.o.bytes, qdim),
            q_norm: ops.buf_f32(w.q_norm)?,
            k_norm: ops.buf_f32(w.k_norm)?,
            kc: ops.buf_zero(cache_bytes)?,
            vc: ops.buf_zero(cache_bytes)?,
            xq,
            aq,
            cs: f32s(s.n_rot)?,
            tok: gpu.uniform(&[0, 0, 0, 0]),
            qfull: f32s(2 * qdim)?,
            kraw: f32s(kvdim)?,
            vraw: f32s(kvdim)?,
            qraw: f32s(qdim)?,
            gate: f32s(qdim)?,
            qn: f32s(qdim)?,
            kn: f32s(kvdim)?,
            q_rot: f32s(qdim)?,
            // the score scratch of the one-workgroup kernel (a row of `max_ctx` per head) or the records of the split one
            // (`ceil(max_ctx / 128)` records of `head_dim + 2` per head)
            sc: ops
                .buf_zero((nh * s.max_ctx.max(s.max_ctx.div_ceil(128) * (hd + 2))) as u64 * 4)?,
            att: f32s(qdim)?,
            index_ratio: s.indexer.map_or(0, |ix| ix.ratio),
            qsa,
            hd: None,
        })
    }

    /// This mixer for a Hadamard-folded file (S17-R009): `norm` transforms the normed input that q, k and v read, `att` the
    /// gated attention output that the output projection reads.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a site of the wrong width; the errors of the allocations.
    pub fn with_hadamard(
        mut self,
        ops: &Ops,
        norm: &HadamardSite,
        att: &HadamardSite,
    ) -> Result<Self, GpuError> {
        let (e, qdim) = (self.shape.embd, self.shape.n_head * self.shape.head_dim);
        if norm.width() != e || att.width() != qdim {
            return Err(GpuError::Shape(format!(
                "attention Hadamard sites of widths {}/{}, want {e}/{qdim}",
                norm.width(),
                att.width()
            )));
        }
        self.hd = Some(AttnHd {
            norm: norm.clone(),
            att: att.clone(),
            xh: ops.buf_zero(e as u64 * 4)?,
            ah: ops.buf_zero(qdim as u64 * 4)?,
        });
        Ok(self)
    }

    /// Writes the token position to the device: the token uniform `{pos, pos + 1}` and the rope angles. The steps of
    /// [`GatedAttention::push`] read both from persistent buffers and nothing else depends on the position (a layer without a QSA
    /// indexer), so a graph built once can run for every token after this write.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `pos` is outside the cache (`pos >= max_ctx`); nothing is written then.
    pub fn write_position(&self, ops: &Ops, pos: usize) -> Result<(), GpuError> {
        let s = self.shape;
        if pos >= s.max_ctx {
            return Err(GpuError::Shape(format!(
                "position {pos} is outside the cache of {} cells",
                s.max_ctx
            )));
        }
        let gpu = ops.gpu();
        let p = pos as u32;
        let tok: Vec<u8> = [p, p + 1, 0, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        gpu.write(&self.tok, &tok);
        gpu.write(
            &self.cs,
            &f32_bytes(&rope_pairs(s.n_rot, p, s.rope_base, self.sections.as_ref())),
        );
        Ok(())
    }

    /// Writes the positions `pos0 .. pos0 + t` of a chunk into `sc`: each token's uniform `{pos, pos + 1}` and rope angles. The layers
    /// of a model share them, so one layer writes for all.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the chunk leaves the cache or does not fit the scratch.
    pub fn write_chunk_positions(
        &self,
        ops: &Ops,
        sc: &AttnChunk,
        pos0: usize,
        t: usize,
    ) -> Result<(), GpuError> {
        let s = self.shape;
        if t == 0 || t > sc.t || pos0 + t > s.max_ctx || sc.n_rot != s.n_rot {
            return Err(GpuError::Shape(format!(
                "a chunk of {t} tokens at {pos0} does not fit the cache of {} cells or its scratch",
                s.max_ctx
            )));
        }
        let gpu = ops.gpu();
        let mut tok = Vec::with_capacity(t * 16);
        let mut cs = Vec::with_capacity(t * s.n_rot);
        for i in 0..t {
            let p = (pos0 + i) as u32;
            tok.extend([p, p + 1, 0, 0].iter().flat_map(|w| w.to_le_bytes()));
            cs.extend(rope_pairs(s.n_rot, p, s.rope_base, self.sections.as_ref()));
        }
        gpu.write(&sc.tok_rows, &tok);
        gpu.write(&sc.cs_rows, &f32_bytes(&cs));
        Ok(())
    }

    /// Appends the attention of `t` tokens to `g` (S19-R106): the q, k, v projections and the output projection batched through the
    /// tiled kernels (each weight block read once for the chunk), the per-token core (norms, rope, cache write, attention, gate) run
    /// token by token on the single-token buffers, fed by copies, with the position data of [`GatedAttention::write_chunk_positions`].
    /// `input` is `t` rows of `E` normed values, `output` receives `t` rows of `E`; bit-identical per token to [`GatedAttention::push`].
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a layer with a QSA indexer or a chunk above the scratch's size.
    pub fn push_chunk(
        &self,
        ops: &Ops,
        g: &mut Graph,
        sc: &AttnChunk,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        t: usize,
    ) -> Result<(), GpuError> {
        let s = self.shape;
        let (e, hd, nh, nkv) = (s.embd, s.head_dim, s.n_head, s.n_kv_head);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        if self.qsa.is_some()
            || t == 0
            || t > sc.t
            || sc.e != e
            || sc.qdim != qdim
            || sc.kvdim != kvdim
        {
            return Err(GpuError::Shape(
                "an attention chunk needs a dense layer and scratch of its shape".into(),
            ));
        }
        let gpu = ops.gpu();
        let xin = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.norm, input, &sc.xh, t as u32));
                &sc.xh
            }
            None => input,
        };
        quantise(
            ops,
            g,
            &sc.xq,
            xin,
            &[self.q.kind.act(), self.k.kind.act(), self.v.kind.act()],
            t * e,
        );
        for (proj, y, rows) in [
            (&self.q, &sc.qfull_rows, 2 * qdim),
            (&self.k, &sc.k_rows, kvdim),
            (&self.v, &sc.v_rows, kvdim),
        ] {
            let (qa, da) = act_in(&sc.xq, xin, proj.kind.act());
            g.push(ops.matvec_kind_t(
                proj.kind,
                &proj.w,
                qa,
                da,
                y,
                rows as u32,
                e as u32,
                t as u32,
            )?);
        }
        let f = |n: usize| 4 * n as u64;
        for i in 0..t {
            let i64_ = i as u64;
            for (src, per, dst, bytes) in [
                (&sc.qfull_rows, f(2 * qdim), &self.qfull, f(2 * qdim)),
                (&sc.k_rows, f(kvdim), &self.kraw, f(kvdim)),
                (&sc.v_rows, f(kvdim), &self.vraw, f(kvdim)),
                (&sc.tok_rows, 16, &self.tok, 16),
                (&sc.cs_rows, f(s.n_rot), &self.cs, f(s.n_rot)),
            ] {
                g.push_copy(Copy::new(src, per * i64_, dst, 0, bytes));
            }
            // the per-token core: the query and the gate, the per-head norms, the rope, the cache write, the attention, the output gate
            g.push(Step::new(
                gpu,
                &self.kernels.split,
                &[
                    (0, &self.qfull),
                    (1, &self.qraw),
                    (2, &self.gate),
                    (3, &gpu.uniform(&[nh as u32, hd as u32, 0, 0])),
                ],
                [((qdim as u32).div_ceil(64)).max(1), 1, 1],
            ));
            g.push(ops.rmsnorm(
                &self.qraw,
                &self.q_norm,
                &self.qn,
                hd as u32,
                nh as u32,
                s.eps,
            ));
            g.push(ops.rmsnorm(
                &self.kraw,
                &self.k_norm,
                &self.kn,
                hd as u32,
                nkv as u32,
                s.eps,
            ));
            g.push(self.rope_step(gpu, &self.qn, &self.q_rot, nh, hd, 0));
            g.push(self.rope_step(gpu, &self.kn, &self.kc, nkv, hd, kvdim));
            g.push(ops.copy_pos(&self.vraw, &self.vc, &self.tok, kvdim as u32));
            let dims = AttnDims {
                n_head: nh as u32,
                n_kv: nkv as u32,
                hd: hd as u32,
                max_ctx: s.max_ctx as u32,
            };
            let bufs = AttnBuffers {
                q: &self.q_rot,
                kc: &self.kc,
                vc: &self.vc,
                sc: &self.sc,
                out: &self.att,
            };
            match ops.attention_flash(&bufs, &self.tok, dims) {
                Some(steps) => steps.into_iter().for_each(|st| g.push(st)),
                None => g.push(ops.attention(&bufs, &self.tok, dims)),
            }
            g.push(Step::new(
                gpu,
                &self.kernels.gate,
                &[
                    (0, &self.att),
                    (1, &self.gate),
                    (2, &gpu.uniform(&[qdim as u32, 0, 0, 0])),
                ],
                [((qdim as u32).div_ceil(64)).max(1), 1, 1],
            ));
            g.push_copy(Copy::new(
                &self.att,
                0,
                &sc.att_rows,
                f(qdim) * i64_,
                f(qdim),
            ));
        }
        let ain = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.att, &sc.att_rows, &sc.ah, t as u32));
                &sc.ah
            }
            None => &sc.att_rows,
        };
        quantise(ops, g, &sc.aq, ain, &[self.o.kind.act()], t * qdim);
        let (qa, da) = act_in(&sc.aq, ain, self.o.kind.act());
        g.push(ops.matvec_kind_t(
            self.o.kind,
            &self.o.w,
            qa,
            da,
            output,
            e as u32,
            qdim as u32,
            t as u32,
        )?);
        Ok(())
    }

    /// Whether the steps of [`GatedAttention::push`] are the same for every position (no QSA indexer).
    #[must_use]
    pub fn position_independent(&self) -> bool {
        self.qsa.is_none()
    }

    /// Appends one token's mixer to `g`: `input` (`embd` f32, the normed input of the layer) to `output` (`embd` f32, the
    /// output projection, without a residual). `pos` is the token's position: the rope angles and the token uniform are
    /// written to the device now, so the graph must run before the next push.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `pos` is outside the cache (`pos >= max_ctx`); nothing is written then.
    pub fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        pos: usize,
    ) -> Result<(), GpuError> {
        let s = self.shape;
        if pos >= s.max_ctx {
            return Err(GpuError::Shape(format!(
                "position {pos} is outside the cache of {} cells",
                s.max_ctx
            )));
        }
        let gpu = ops.gpu();
        let (e, hd, nh, nkv) = (s.embd, s.head_dim, s.n_head, s.n_kv_head);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        self.write_position(ops, pos)?;

        // a folded file: q, k and v read the transformed normed input
        let input = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.norm, input, &h.xh, 1));
                &h.xh
            }
            None => input,
        };
        // q (with the gate rows), k, v: one quantisation of the input per activation type
        quantise(
            ops,
            g,
            &self.xq,
            input,
            &[self.q.kind.act(), self.k.kind.act(), self.v.kind.act()],
            e,
        );
        for (proj, y, rows) in [
            (&self.q, &self.qfull, 2 * qdim),
            (&self.k, &self.kraw, kvdim),
            (&self.v, &self.vraw, kvdim),
        ] {
            let (qa, da) = act_in(&self.xq, input, proj.kind.act());
            g.push(ops.matvec_kind(proj.kind, &proj.w, qa, da, y, rows as u32, e as u32));
        }
        // the query and the gate, then the per-head norm of q and k (blocks::QkNormRope)
        g.push(Step::new(
            gpu,
            &self.kernels.split,
            &[
                (0, &self.qfull),
                (1, &self.qraw),
                (2, &self.gate),
                (3, &gpu.uniform(&[nh as u32, hd as u32, 0, 0])),
            ],
            [((qdim as u32).div_ceil(64)).max(1), 1, 1],
        ));
        g.push(ops.rmsnorm(
            &self.qraw,
            &self.q_norm,
            &self.qn,
            hd as u32,
            nh as u32,
            s.eps,
        ));
        g.push(ops.rmsnorm(
            &self.kraw,
            &self.k_norm,
            &self.kn,
            hd as u32,
            nkv as u32,
            s.eps,
        ));
        // partial rope: the query into scratch, the key straight into the cache cell of the token
        g.push(self.rope_step(gpu, &self.qn, &self.q_rot, nh, hd, 0));
        g.push(self.rope_step(gpu, &self.kn, &self.kc, nkv, hd, kvdim));
        g.push(ops.copy_pos(&self.vraw, &self.vc, &self.tok, kvdim as u32));
        // the QSA indexer (S19-R110) appends its key, pools a completed block and, past the budget, selects the cells
        let sel = match &self.qsa {
            Some(q) => q.push(ops, g, input, pos)?,
            None => None,
        };
        let dims = AttnDims {
            n_head: nh as u32,
            n_kv: nkv as u32,
            hd: hd as u32,
            max_ctx: s.max_ctx as u32,
        };
        let bufs = AttnBuffers {
            q: &self.q_rot,
            kc: &self.kc,
            vc: &self.vc,
            // the gated-attention cache is full-resident: every cell takes the window branch
            sc: &self.sc,
            out: &self.att,
        };
        match (sel, &self.qsa) {
            // sparse (S19-R112): the attention masks the cells the indexer selected
            (Some(sel), Some(q)) => g.push(ops.attention_qsa(
                &bufs,
                dims,
                sel,
                self.index_ratio as u32,
                q.rank_buffer(),
            )),
            // inside the budget (or without an indexer): every cell is attended, the dense kernel
            _ => match ops.attention_flash(&bufs, &self.tok, dims) {
                Some(steps) => steps.into_iter().for_each(|st| g.push(st)),
                None => g.push(ops.attention(&bufs, &self.tok, dims)),
            },
        }
        // the output gate, then the output projection (attention.rs: sigmoid(gate) after the weighted sum)
        g.push(Step::new(
            gpu,
            &self.kernels.gate,
            &[
                (0, &self.att),
                (1, &self.gate),
                (2, &gpu.uniform(&[qdim as u32, 0, 0, 0])),
            ],
            [((qdim as u32).div_ceil(64)).max(1), 1, 1],
        ));
        let ain = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.att, &self.att, &h.ah, 1));
                &h.ah
            }
            None => &self.att,
        };
        quantise(ops, g, &self.aq, ain, &[self.o.kind.act()], qdim);
        let (qa, da) = act_in(&self.aq, ain, self.o.kind.act());
        g.push(ops.matvec_kind(
            self.o.kind,
            &self.o.w,
            qa,
            da,
            output,
            e as u32,
            qdim as u32,
        ));
        Ok(())
    }

    /// The partial rope of `rows` rows of `hd` values from `src` into `dst` at the token's cell (`stride` 0 for scratch,
    /// `n_kv * hd` for the cache).
    fn rope_step(
        &self,
        gpu: &Gpu,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        rows: usize,
        hd: usize,
        stride: usize,
    ) -> Step {
        let p = gpu.uniform(&[
            rows as u32,
            hd as u32,
            self.shape.n_rot as u32,
            stride as u32,
        ]);
        Step::new(
            gpu,
            &self.kernels.rope,
            &[(0, src), (1, &self.cs), (2, dst), (3, &p), (4, &self.tok)],
            [((rows * hd) as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// Zeroes the KV cache, for a new sequence. Takes effect at the next graph execution.
    pub fn reset(&self, ops: &Ops) {
        let gpu = ops.gpu();
        let bytes = self.shape.max_ctx * self.shape.n_kv_head * self.shape.head_dim * 4;
        gpu.write(&self.kc, &vec![0u8; bytes]);
        gpu.write(&self.vc, &vec![0u8; bytes]);
        if let Some(q) = &self.qsa {
            q.reset(ops);
        }
    }

    /// The device bytes of this layer's attention KV after `cells` cells (S23-R018 `kv_bytes`): the keys and values of
    /// the written cells (f32), and with an indexer the raw keys of the written cells and the pooled keys of the complete
    /// blocks (f32), by the CPU `IndexCache` rule (`cells / ratio` complete blocks). Arithmetic on the shape only: the
    /// capacity is not counted, and nothing is read back.
    #[must_use]
    pub(crate) fn kv_written(&self, cells: usize) -> u64 {
        let row = (self.shape.n_kv_head * self.shape.head_dim) as u64;
        let mut bytes = 2 * cells as u64 * row * 4;
        if let Some(q) = &self.qsa {
            let s = q.shape();
            let dim = s.dim as u64;
            let blocks = (cells / s.ratio) as u64;
            bytes += 4 * dim * (cells as u64 + blocks);
        }
        bytes
    }

    /// The indexer's state after `cells` cells as the engine's [`IndexCache`] (S19-R112, S19-R104): the raw keys and
    /// the pooled keys of the complete blocks, in the CPU layouts. `None` when the layer has no indexer. Waits for the
    /// device.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn index_host(
        &self,
        ops: &Ops,
        cells: usize,
    ) -> Result<Option<strata_engine::qsa::IndexCache>, GpuError> {
        let Some(q) = &self.qsa else {
            return Ok(None);
        };
        let s = self.shape;
        let ratio = self.index_ratio;
        let (_, dim, _, _) = match s.indexer {
            Some(ix) => (ix.n_head, ix.dim, ix.top_k, ix.ratio),
            None => unreachable!("an indexer device implies a shape indexer"),
        };
        let raw = q.raw_host(ops, cells)?;
        let blocks = cells / ratio;
        let pooled = q.pooled_host(ops, blocks)?;
        Ok(Some(strata_engine::qsa::IndexCache {
            dim,
            ratio,
            raw,
            pooled,
        }))
    }

    /// Uploads a saved indexer state into the device caches (S19-R112, S19-R104). An empty cache zeroes them (a new
    /// sequence or a dense file). Takes effect at the next graph execution.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the cache's dimensions do not match the layer's indexer or its values do not fit the
    /// cache.
    pub fn index_upload(
        &self,
        ops: &Ops,
        cache: Option<&strata_engine::qsa::IndexCache>,
    ) -> Result<(), GpuError> {
        let Some(q) = &self.qsa else {
            return Ok(());
        };
        let s = self.shape;
        let ix = s
            .indexer
            .expect("an indexer device implies a shape indexer");
        let Some(cache) = cache else {
            q.reset(ops);
            return Ok(());
        };
        if cache.raw.is_empty() {
            q.reset(ops);
            return Ok(());
        }
        if cache.dim != ix.dim || cache.ratio != ix.ratio {
            return Err(GpuError::Shape(format!(
                "the saved indexer has dim {} and ratio {}, the layer has dim {} and ratio {}",
                cache.dim, cache.ratio, ix.dim, ix.ratio
            )));
        }
        // a short cell would be rounded down and the last partial cell silently dropped (`cells * dim` passed the bound)
        if !cache.raw.len().is_multiple_of(ix.dim) || !cache.pooled.len().is_multiple_of(ix.dim) {
            return Err(GpuError::Shape(format!(
                "the saved indexer holds {} raw and {} pooled values, not whole rows of {}",
                cache.raw.len(),
                cache.pooled.len(),
                ix.dim
            )));
        }
        let cells = cache.raw.len() / ix.dim;
        if cells * ix.dim > s.max_ctx * ix.dim
            || cache.pooled.len() > (s.max_ctx / ix.ratio) * ix.dim
        {
            return Err(GpuError::Shape(format!(
                "the saved indexer holds {cells} cells, the cache {}",
                s.max_ctx
            )));
        }
        ops.gpu().write(q.raw_buffer(), &f32_bytes(&cache.raw));
        ops.gpu()
            .write(q.pooled_buffer(), &f32_bytes(&cache.pooled));
        Ok(())
    }

    /// The first `cells` cells of the KV cache as the CPU layout `[cell][n_kv][head_dim]`: keys, then values. Waits for
    /// the device.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn kv_host(&self, ops: &Ops, cells: usize) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let gpu = ops.gpu();
        let n = cells * self.shape.n_kv_head * self.shape.head_dim;
        Ok((
            gpu.download_f32(&self.kc, n)?,
            gpu.download_f32(&self.vc, n)?,
        ))
    }

    /// Uploads a saved session's KV cells in the CPU layout `[cell][n_kv][head_dim]`: keys, then values (S19-R104).
    /// The cell count follows from the lengths; overwrites the first cells of the cache. Takes effect at the next
    /// graph execution.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when both vectors are not the same whole number of cells, or hold more cells than the
    /// cache (`max_ctx`); an over-long upload is refused before the device write, not dropped by it.
    pub fn kv_upload(&self, ops: &Ops, k: &[f32], v: &[f32]) -> Result<(), GpuError> {
        let width = self.shape.n_kv_head * self.shape.head_dim;
        if width == 0 || k.len() != v.len() || !k.len().is_multiple_of(width) {
            return Err(GpuError::Shape(format!(
                "kv upload has {}/{} values, want a whole number of cells of {width}",
                k.len(),
                v.len()
            )));
        }
        let cells = k.len() / width;
        if cells > self.shape.max_ctx {
            return Err(GpuError::Shape(format!(
                "kv upload has {cells} cells, more than the cache's {}",
                self.shape.max_ctx
            )));
        }
        if !k.is_empty() {
            let gpu = ops.gpu();
            gpu.write(&self.kc, &f32_bytes(k));
            gpu.write(&self.vc, &f32_bytes(v));
        }
        Ok(())
    }
}
