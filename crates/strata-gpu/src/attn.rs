//! The attention half of a device layer (spec S19-R009, first part): RMS norm, Q, K and V projections, per-head QK norm,
//! NEOX rope, the device KV append, single-token GQA attention, the output projection and the residual. Shared by the
//! dense and MoE layers and by [`crate::Stack`]: it pushes its dispatches into the caller's graph, with the arena's
//! buffers (S19-R039) and the layer's own KV cache.

use crate::gpu::{Gpu, GpuError};
use crate::graph::Graph;
use crate::kquant::AttnKinds;
use crate::layer::LayerShape;
use crate::ops::{AttnBuffers, AttnDims, Ops};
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
    g.push(ops.rmsnorm(&sc.q_raw, &d.q_norm, &sc.qn, hd as u32, nh as u32, eps));
    g.push(ops.rmsnorm(&sc.k_raw, &d.k_norm, &sc.kn, hd as u32, nkv as u32, eps));
    g.push(ops.rope(
        &sc.qn,
        &sc.q_rot,
        &sc.cs,
        &sc.tok,
        [nh as u32, hd as u32, 0],
    ));
    g.push(ops.rope(
        &sc.kn,
        &cache.kc,
        &sc.cs,
        &sc.tok,
        [nkv as u32, hd as u32, kvdim as u32],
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
