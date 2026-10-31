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
pub(crate) struct KvCache {
    pub kc: wgpu::Buffer,
    pub vc: wgpu::Buffer,
}

impl KvCache {
    /// A zeroed cache for `s`.
    ///
    /// # Errors
    /// The errors of [`Gpu::buffer`] (a size over the device limit, or a validation error).
    pub fn new(gpu: &Gpu, s: &LayerShape) -> Result<Self, GpuError> {
        let bytes = (s.max_ctx * s.n_kv_head * s.head_dim * 4) as u64;
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        Ok(Self {
            kc: gpu.buffer(bytes, usage)?,
            vc: gpu.buffer(bytes, usage)?,
        })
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
    g.push(ops.rope_style(
        k_src,
        &cache.kc,
        &sc.cs,
        &sc.tok,
        [nkv as u32, hd as u32, kvdim as u32],
        style,
    ));
    g.push(ops.copy_pos(&sc.v_raw, &cache.vc, &sc.tok, kvdim as u32));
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
