//! The attention half of a device layer (spec S19-R009, first part): RMS norm, Q, K and V projections, per-head QK norm,
//! NEOX rope, the device KV append, single-token GQA attention, the output projection and the residual. Shared by the
//! dense and MoE layers and by [`crate::Stack`]: it pushes its dispatches into the caller's graph, with the arena's
//! buffers (S19-R039) and the layer's own KV cache.

use crate::gpu::{Gpu, GpuError};
use crate::graph::Graph;
use crate::kquant::AttnKinds;
use crate::layer::LayerShape;
use crate::ops::{AttnBuffers, AttnDims, Ops, RopeStyle};
use crate::scratch::{Input, Scratch};

/// Device-resident attention weights: f32 gains and the projections (raw GGUF bytes, each of its kind).
pub(crate) struct AttnDevice {
    pub attn_norm: wgpu::Buffer,
    pub q_norm: wgpu::Buffer,
    pub k_norm: wgpu::Buffer,
    pub wq: wgpu::Buffer,
    pub wk: wgpu::Buffer,
    pub wv: wgpu::Buffer,
    pub wo: wgpu::Buffer,
    pub kinds: AttnKinds,
    /// Optional projection biases (S19-R052), uploaded when present.
    pub bq: Option<wgpu::Buffer>,
    pub bk: Option<wgpu::Buffer>,
    pub bv: Option<wgpu::Buffer>,
}

/// An optional f32 bias vector on the device: `None` when the slice is empty (absent).
pub(crate) fn bias_buffer(gpu: &Gpu, b: &[f32]) -> Option<wgpu::Buffer> {
    (!b.is_empty()).then(|| gpu.upload(&crate::gpu::f32_bytes(b)))
}

/// The per-layer KV cache: keys and values `[max_ctx][n_kv][head_dim]` (f32, S19-R002). Persistent across tokens.
///
/// With a **residency window** (S07-R005, `slots < max_ctx`) the device-local `kc`/`vc` hold only the newest `slots`
/// cells as a ring (cell `c` lives at slot `c % slots`); the full K/V history is a plain host `Vec<f32>` (system RAM, not
/// VRAM) and the attention streams it through the `slots`-cell staging buffers `sk`/`sv` in blocks (the `Stack`'s
/// windowed path drives those submissions). Every token's new cell is written to the ring, read back into the host
/// history, and re-streamed with the rest; `acc`/`inv` persist one head's value sum and softmax inverse across the value
/// blocks.
pub(crate) struct KvCache {
    pub kc: wgpu::Buffer,
    pub vc: wgpu::Buffer,
    /// The block staging of the streamed K/V (windowed only).
    pub sk: Option<wgpu::Buffer>,
    pub sv: Option<wgpu::Buffer>,
    /// The value accumulator (`n_head * head_dim` f32) and the softmax inverse (`n_head` f32), windowed only.
    pub acc: Option<wgpu::Buffer>,
    pub inv: Option<wgpu::Buffer>,
    /// Cells held on the device (the window size; `max_ctx` without one).
    slots: usize,
    /// The capacity in cells.
    max_ctx: usize,
    /// `n_kv * head_dim`: the f32 values one cell of one side holds.
    row: usize,
    /// The host K/V of the cells fed so far (plain RAM, windowed only), `n * row` values each.
    hk: Vec<f32>,
    hv: Vec<f32>,
    n: usize,
}

impl KvCache {
    /// A zeroed cache for `s`, with a residency window of `window` cells (`None`, or a window at least `max_ctx`, is the
    /// full-resident cache).
    ///
    /// # Errors
    /// The errors of [`Gpu::buffer`] (a size over the device limit, or a validation error).
    pub fn new(gpu: &Gpu, s: &LayerShape, window: Option<usize>) -> Result<Self, GpuError> {
        let row = s.n_kv_head * s.head_dim;
        let slots = window.map_or(s.max_ctx, |n| n.clamp(1, s.max_ctx));
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let windowed = slots < s.max_ctx;
        let ring = (slots * row * 4) as u64;
        let cache = Self {
            kc: gpu.buffer(ring, usage)?,
            vc: gpu.buffer(ring, usage)?,
            sk: windowed.then(|| gpu.buffer(ring, usage)).transpose()?,
            sv: windowed.then(|| gpu.buffer(ring, usage)).transpose()?,
            acc: windowed
                .then(|| gpu.buffer((s.n_head * s.head_dim * 4) as u64, usage))
                .transpose()?,
            inv: windowed
                .then(|| gpu.buffer((s.n_head * 4) as u64, usage))
                .transpose()?,
            slots,
            max_ctx: s.max_ctx,
            row,
            hk: if windowed {
                Vec::with_capacity(s.max_ctx * row)
            } else {
                Vec::new()
            },
            hv: if windowed {
                Vec::with_capacity(s.max_ctx * row)
            } else {
                Vec::new()
            },
            n: 0,
        };
        Ok(cache)
    }

    /// The window size in cells (`max_ctx` without a window).
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Whether the device holds fewer cells than the context (a residency window).
    #[must_use]
    pub fn windowed(&self) -> bool {
        self.slots < self.max_ctx
    }

    /// `n_kv * head_dim`: the values one cell of one side holds.
    #[must_use]
    pub fn row(&self) -> usize {
        self.row
    }

    /// The cells appended to the host history so far.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.n
    }

    /// The host K history of the cells fed so far.
    #[must_use]
    pub fn history_k(&self) -> &[f32] {
        &self.hk
    }

    /// The host V history of the cells fed so far.
    #[must_use]
    pub fn history_v(&self) -> &[f32] {
        &self.hv
    }

    /// Reads the token's new cell back from its ring slot into the host history (S07-R005): the full history lives in
    /// `Vec`s, which is the point of the window. `pos` must be the next cell.
    ///
    /// # Errors
    /// The read-back errors of [`Gpu::download_f32_at`].
    pub fn record_cell(&mut self, gpu: &Gpu, pos: usize) -> Result<(), GpuError> {
        debug_assert!(
            self.windowed() && pos == self.n,
            "cells are appended in order"
        );
        let offset = ((pos % self.slots) * self.row * 4) as u64;
        let bytes = (self.row * 4) as u64;
        let k = gpu.download_f32_at(&self.kc, offset, bytes)?;
        let v = gpu.download_f32_at(&self.vc, offset, bytes)?;
        self.hk.extend_from_slice(&k);
        self.hv.extend_from_slice(&v);
        self.n += 1;
        Ok(())
    }

    /// Drops the host history past `cells` (a rollback; the ring is written per token and never read for old cells).
    pub fn truncate_history(&mut self, cells: usize) {
        if self.windowed() && cells < self.n {
            self.hk.truncate(cells * self.row);
            self.hv.truncate(cells * self.row);
            self.n = cells;
        }
    }

    /// Replaces the host history with `cells` uploaded cells (a slot restore).
    ///
    /// # Panics
    /// If `k`/`v` are not `cells * row` values.
    pub fn set_history(&mut self, k: &[f32], v: &[f32], cells: usize) {
        assert_eq!(k.len(), cells * self.row, "K cells");
        assert_eq!(v.len(), cells * self.row, "V cells");
        if self.windowed() {
            self.hk.clear();
            self.hk.extend_from_slice(k);
            self.hv.clear();
            self.hv.extend_from_slice(v);
            self.n = cells;
        }
    }

    /// Device bytes the KV cache holds: the ring (and, windowed, the block staging and the attention accumulators).
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let ring = (2 * self.slots * self.row * 4) as u64;
        let stream = if self.windowed() {
            (2 * self.slots * self.row * 4) as u64
                + self.acc.as_ref().map_or(0, |b| b.size())
                + self.inv.as_ref().map_or(0, |b| b.size())
        } else {
            0
        };
        ring + stream
    }

    /// Host bytes of the history (`0` without a window).
    #[must_use]
    pub fn history_bytes(&self) -> u64 {
        if self.windowed() {
            ((self.hk.capacity() + self.hv.capacity()) * 4) as u64
        } else {
            0
        }
    }
}

/// Appends the attention dispatches of one layer to `g`: reads `x_in` (`n_embd` values) and the token's rope table and
/// uniform from the arena, writes the K and V of the token into `cache`, and leaves the residual after attention in the
/// arena's `x1` (S19-R009). The dispatches are in execution order.
pub(crate) fn push_attention(
    ops: &Ops,
    g: &mut Graph,
    s: &LayerShape,
    d: &AttnDevice,
    sc: &Scratch,
    x_in: &wgpu::Buffer,
    cache: &KvCache,
) {
    push_attention_proj(ops, g, s, d, sc, x_in, cache, None);
    let dims = AttnDims {
        n_head: s.n_head as u32,
        n_kv: s.n_kv_head as u32,
        hd: s.head_dim as u32,
        max_ctx: s.max_ctx as u32,
    };
    g.push(ops.attention(
        &AttnBuffers {
            q: &sc.q_rot,
            kc: &cache.kc,
            vc: &cache.vc,
            sc: &sc.sc,
            out: &sc.att,
        },
        &sc.tok,
        dims,
    ));
    push_attention_out(ops, g, s, d, sc, x_in);
}

/// The projections of one layer's attention, up to the token's K/V write (S07-R005's `pre` graph): the attention norm,
/// q/k/v, the biases, the QK-norm and the Q rope, then the K rope and the V append into the cache — at cell `pos` in a
/// full cache, at the ring slot `pos % slots` with `window`. It leaves the rotated queries in `sc.q_rot`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_attention_proj(
    ops: &Ops,
    g: &mut Graph,
    s: &LayerShape,
    d: &AttnDevice,
    sc: &Scratch,
    x_in: &wgpu::Buffer,
    cache: &KvCache,
    window: Option<usize>,
) {
    let (e, hd, nh, nkv) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let eps = s.eps;
    g.push(ops.rmsnorm(x_in, &d.attn_norm, &sc.h1, e as u32, 1, eps));
    sc.quantise(
        ops,
        g,
        Input::H1,
        &[d.kinds.q.act(), d.kinds.k.act(), d.kinds.v.act()],
        &sc.h1,
        e,
    );
    let (qa1, da1) = sc.quant(Input::H1, d.kinds.q.act());
    let (ka1, dk1) = sc.quant(Input::H1, d.kinds.k.act());
    let (va1, dv1) = sc.quant(Input::H1, d.kinds.v.act());
    g.push(ops.matvec_kind(d.kinds.q, &d.wq, qa1, da1, &sc.q_raw, qdim as u32, e as u32));
    g.push(ops.matvec_kind(
        d.kinds.k,
        &d.wk,
        ka1,
        dk1,
        &sc.k_raw,
        kvdim as u32,
        e as u32,
    ));
    g.push(ops.matvec_kind(
        d.kinds.v,
        &d.wv,
        va1,
        dv1,
        &sc.v_raw,
        kvdim as u32,
        e as u32,
    ));
    // Biases come right after their matvec (llama.cpp `build_qkv`), before the norm or rope (S19-R052).
    for (b, x, n) in [
        (&d.bq, &sc.q_raw, qdim),
        (&d.bk, &sc.k_raw, kvdim),
        (&d.bv, &sc.v_raw, kvdim),
    ] {
        if let Some(b) = b {
            g.push(ops.bias_add(b, x, n as u32));
        }
    }
    // QK-norm (qwen3moe) normalises each head; without it the raw rows go straight to rope (S19-R052).
    let (q_src, k_src) = if s.arch.qk_norm {
        g.push(ops.rmsnorm(&sc.q_raw, &d.q_norm, &sc.qn, hd as u32, nh as u32, eps));
        g.push(ops.rmsnorm(&sc.k_raw, &d.k_norm, &sc.kn, hd as u32, nkv as u32, eps));
        (&sc.qn, &sc.kn)
    } else {
        (&sc.q_raw, &sc.k_raw)
    };
    let style: RopeStyle = s.arch.rope;
    g.push(ops.rope_style(
        q_src,
        &sc.q_rot,
        &sc.cs,
        &sc.tok,
        [nh as u32, hd as u32, 0],
        style,
    ));
    match window {
        Some(slots) => {
            g.push(ops.rope_style_window(
                k_src,
                &cache.kc,
                &sc.cs,
                &sc.tok,
                [nkv as u32, hd as u32, kvdim as u32],
                style,
                slots as u32,
            ));
            g.push(ops.copy_pos_window(&sc.v_raw, &cache.vc, &sc.tok, kvdim as u32, slots as u32));
        }
        None => {
            g.push(ops.rope_style(
                k_src,
                &cache.kc,
                &sc.cs,
                &sc.tok,
                [nkv as u32, hd as u32, kvdim as u32],
                style,
            ));
            g.push(ops.copy_pos(&sc.v_raw, &cache.vc, &sc.tok, kvdim as u32));
        }
    }
}

/// The output projection and residual of one layer's attention (S07-R005's `post` graph), on the `sc.att` the attention
/// (or the windowed stream) filled.
pub(crate) fn push_attention_out(
    ops: &Ops,
    g: &mut Graph,
    s: &LayerShape,
    d: &AttnDevice,
    sc: &Scratch,
    x_in: &wgpu::Buffer,
) {
    let (e, hd, nh) = (s.n_embd, s.head_dim, s.n_head);
    let qdim = nh * hd;
    sc.quantise(ops, g, Input::Att, &[d.kinds.o.act()], &sc.att, qdim);
    let (qa_att, da_att) = sc.quant(Input::Att, d.kinds.o.act());
    g.push(ops.matvec_kind(
        d.kinds.o,
        &d.wo,
        qa_att,
        da_att,
        &sc.att_o,
        e as u32,
        qdim as u32,
    ));
    g.push(ops.add(x_in, &sc.att_o, &sc.x1, e as u32));
}

/// The attention half of one layer for a chunk of `t` tokens (S19-R108): as [`push_attention`], with the projections
/// run once over the chunk (tiled matvecs, S19-R107) and the position-bound kernels in their chunk form. The chunk
/// arena is `t` tokens wide (`x_in`, `sc.x1`, the projections and the score scratch are `[t][...]`), `run` holds the
/// chunk's first position, and the per-token arithmetic is [`push_attention`]'s, so every token's result is identical
/// to feeding it alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_attention_chunk(
    ops: &Ops,
    g: &mut Graph,
    s: &LayerShape,
    d: &AttnDevice,
    sc: &Scratch,
    x_in: &wgpu::Buffer,
    cache: &KvCache,
    run: &wgpu::Buffer,
    t: usize,
) -> Result<(), GpuError> {
    let (e, hd, nh, nkv) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let eps = s.eps;
    let t32 = t as u32;
    let dims = AttnDims {
        n_head: nh as u32,
        n_kv: nkv as u32,
        hd: hd as u32,
        max_ctx: s.max_ctx as u32,
    };
    g.push(ops.rmsnorm(x_in, &d.attn_norm, &sc.h1, e as u32, t32, eps));
    sc.quantise(
        ops,
        g,
        Input::H1,
        &[d.kinds.q.act(), d.kinds.k.act(), d.kinds.v.act()],
        &sc.h1,
        t * e,
    );
    let (qa1, da1) = sc.quant(Input::H1, d.kinds.q.act());
    let (ka1, dk1) = sc.quant(Input::H1, d.kinds.k.act());
    let (va1, dv1) = sc.quant(Input::H1, d.kinds.v.act());
    g.push(ops.matvec_kind_t(
        d.kinds.q,
        &d.wq,
        qa1,
        da1,
        &sc.q_raw,
        qdim as u32,
        e as u32,
        t32,
    )?);
    g.push(ops.matvec_kind_t(
        d.kinds.k,
        &d.wk,
        ka1,
        dk1,
        &sc.k_raw,
        kvdim as u32,
        e as u32,
        t32,
    )?);
    g.push(ops.matvec_kind_t(
        d.kinds.v,
        &d.wv,
        va1,
        dv1,
        &sc.v_raw,
        kvdim as u32,
        e as u32,
        t32,
    )?);
    // Biases come right after their matvec (llama.cpp `build_qkv`), before the norm or rope (S19-R052).
    for (b, x, n) in [
        (&d.bq, &sc.q_raw, qdim),
        (&d.bk, &sc.k_raw, kvdim),
        (&d.bv, &sc.v_raw, kvdim),
    ] {
        if let Some(b) = b {
            g.push(ops.bias_add_t(b, x, n as u32, t as u32));
        }
    }
    // QK-norm (qwen3moe) normalises each head; without it the raw rows go straight to rope (S19-R052).
    let (q_src, k_src) = if s.arch.qk_norm {
        g.push(ops.rmsnorm(
            &sc.q_raw,
            &d.q_norm,
            &sc.qn,
            hd as u32,
            (t * nh) as u32,
            eps,
        ));
        g.push(ops.rmsnorm(
            &sc.k_raw,
            &d.k_norm,
            &sc.kn,
            hd as u32,
            (t * nkv) as u32,
            eps,
        ));
        (&sc.qn, &sc.kn)
    } else {
        (&sc.q_raw, &sc.k_raw)
    };
    let style: RopeStyle = s.arch.rope;
    g.push(ops.rope_style_t(
        q_src,
        &sc.q_rot,
        &sc.cs,
        [nh as u32, hd as u32, 0],
        style,
        run,
        t32,
    ));
    g.push(ops.rope_style_t(
        k_src,
        &cache.kc,
        &sc.cs,
        [nkv as u32, hd as u32, kvdim as u32],
        style,
        run,
        t32,
    ));
    g.push(ops.copy_pos_t(&sc.v_raw, &cache.vc, kvdim as u32, run, t32));
    g.push(ops.attention_t(
        &AttnBuffers {
            q: &sc.q_rot,
            kc: &cache.kc,
            vc: &cache.vc,
            sc: &sc.sc,
            out: &sc.att,
        },
        dims,
        run,
        t32,
    ));
    sc.quantise(ops, g, Input::Att, &[d.kinds.o.act()], &sc.att, t * qdim);
    let (qa_att, da_att) = sc.quant(Input::Att, d.kinds.o.act());
    g.push(ops.matvec_kind_t(
        d.kinds.o,
        &d.wo,
        qa_att,
        da_att,
        &sc.att_o,
        e as u32,
        qdim as u32,
        t32,
    )?);
    g.push(ops.add(x_in, &sc.att_o, &sc.x1, (t * e) as u32));
    Ok(())
}
