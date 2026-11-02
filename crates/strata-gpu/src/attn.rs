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
/// cells as a ring (cell `c` lives at slot `c % slots`); the older cells live in the host-visible `hk`/`hv` buffers at
/// their absolute index, so they are not in VRAM. Every cell is written once, to its ring slot; the eviction copy moves
/// it to the history just before the slot is reused, so no cell is ever written twice. Attention reads both (the shader
/// documents the split) and the result is the full-resident kernel's bit for bit.
pub(crate) struct KvCache {
    pub kc: wgpu::Buffer,
    pub vc: wgpu::Buffer,
    /// The host-visible K/V history; `None` without a window (the buffers are never read then).
    hk: Option<wgpu::Buffer>,
    hv: Option<wgpu::Buffer>,
    /// Cells held on the device (the window size; `max_ctx` without one).
    slots: usize,
    /// The capacity in cells.
    max_ctx: usize,
    /// `n_kv * head_dim`: the f32 values one cell of one side holds.
    row: usize,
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
        // the history is host-visible: MAP_READ/MAP_WRITE force a mappable, system-RAM allocation on a discrete card,
        // which is the point of the window (the cells are not in VRAM)
        // no MAP usage: `buffer_host_storage` maps the buffer at creation, which forces a host-visible allocation,
        // and the buffer then keeps STORAGE (the shader reads it), COPY_DST (uploads) and COPY_SRC (read-backs)
        let history_usage = usage;
        let dev_bytes = (slots * row * 4) as u64;
        let host_bytes = (s.max_ctx * row * 4) as u64;
        Ok(Self {
            kc: gpu.buffer(dev_bytes, usage)?,
            vc: gpu.buffer(dev_bytes, usage)?,
            hk: windowed
                .then(|| gpu.buffer_host_storage(host_bytes, history_usage))
                .transpose()?,
            hv: windowed
                .then(|| gpu.buffer_host_storage(host_bytes, history_usage))
                .transpose()?,
            slots,
            max_ctx: s.max_ctx,
            row,
        })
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

    /// The buffer attention reads the old K cells from: the history, or the cache itself without a window.
    #[must_use]
    pub fn kc_history(&self) -> &wgpu::Buffer {
        self.hk.as_ref().unwrap_or(&self.kc)
    }

    /// The V counterpart of [`KvCache::kc_history`].
    #[must_use]
    pub fn vc_history(&self) -> &wgpu::Buffer {
        self.hv.as_ref().unwrap_or(&self.vc)
    }

    /// The K history buffer itself, when windowed (the eviction copy writes it).
    #[must_use]
    pub fn history_k(&self) -> Option<&wgpu::Buffer> {
        self.hk.as_ref()
    }

    /// The V history buffer itself, when windowed.
    #[must_use]
    pub fn history_v(&self) -> Option<&wgpu::Buffer> {
        self.hv.as_ref()
    }

    /// Device bytes the KV cache holds (the window; `max_ctx` cells without one).
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        (2 * self.slots * self.row * 4) as u64
    }

    /// Rebuilds the part of the ring that a rollback invalidated (S07-R005): cells `[new_ws, old_ws)` were evicted to the
    /// history while the sequence was longer, and their ring slots now hold later cells. They are copied back from the
    /// history; cells `[old_ws, new_pos)` are still in the ring, and cells below `new_ws` are read from the history.
    ///
    /// # Errors
    /// The submission errors of [`Gpu::submit`] (validation, device loss).
    pub fn rebuild_window(
        &self,
        gpu: &Gpu,
        old_pos: usize,
        new_pos: usize,
    ) -> Result<(), GpuError> {
        if !self.windowed() {
            return Ok(());
        }
        gpu.check()?;
        let slots = self.slots;
        let old_ws = old_pos.saturating_sub(slots);
        let new_ws = new_pos.saturating_sub(slots);
        let end = new_pos.min(old_ws);
        if new_ws >= end {
            return Ok(());
        }
        let bytes = (self.row * 4) as u64;
        let mut enc = gpu.encoder();
        for cell in new_ws..end {
            let src = (cell * self.row * 4) as u64;
            let dst = ((cell % slots) * self.row * 4) as u64;
            enc.copy_buffer_to_buffer(
                self.hk.as_ref().expect("windowed has a K history"),
                src,
                &self.kc,
                dst,
                bytes,
            );
            enc.copy_buffer_to_buffer(
                self.hv.as_ref().expect("windowed has a V history"),
                src,
                &self.vc,
                dst,
                bytes,
            );
        }
        gpu.submit(enc);
        Ok(())
    }

    /// Host bytes of the history (`0` without a window).
    #[must_use]
    pub fn history_bytes(&self) -> u64 {
        if self.windowed() {
            (2 * self.max_ctx * self.row * 4) as u64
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
    let (e, hd, nh, nkv) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let eps = s.eps;
    let dims = AttnDims {
        n_head: nh as u32,
        n_kv: nkv as u32,
        hd: hd as u32,
        max_ctx: s.max_ctx as u32,
    };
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
    // a windowed cache: the cell leaving the window goes to the host history before its ring slot is overwritten, and
    // the K/V of this token go to slot `pos % slots` instead of cell `pos` (S07-R005)
    let window = cache.windowed();
    if let (Some(hk), Some(hv)) = (cache.history_k(), cache.history_v()) {
        g.push(ops.kv_evict(&cache.kc, hk, &sc.tok, kvdim as u32, cache.slots() as u32));
        g.push(ops.kv_evict(&cache.vc, hv, &sc.tok, kvdim as u32, cache.slots() as u32));
    }
    if window {
        g.push(ops.rope_style_window(
            k_src,
            &cache.kc,
            &sc.cs,
            &sc.tok,
            [nkv as u32, hd as u32, kvdim as u32],
            style,
            cache.slots() as u32,
        ));
        g.push(ops.copy_pos_window(
            &sc.v_raw,
            &cache.vc,
            &sc.tok,
            kvdim as u32,
            cache.slots() as u32,
        ));
    } else {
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
    g.push(ops.attention(
        &AttnBuffers {
            q: &sc.q_rot,
            kc: &cache.kc,
            vc: &cache.vc,
            kc_hist: cache.kc_history(),
            vc_hist: cache.vc_history(),
            slots: cache.slots() as u32,
            sc: &sc.sc,
            out: &sc.att,
        },
        &sc.tok,
        dims,
    ));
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
            kc_hist: cache.kc_history(),
            vc_hist: cache.vc_history(),
            slots: cache.slots() as u32,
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
