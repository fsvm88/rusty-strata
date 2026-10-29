//! The attention half of a device layer (spec S19-R009, first part): RMS norm, Q, K and V projections, per-head QK norm,
//! NEOX rope, the device KV append, single-token GQA attention, the output projection and the residual. Shared by
//! [`crate::DenseLayer`] and [`crate::MoeLayer`]; it returns its dispatches for the caller's graph.

use crate::act::Acts;
use crate::gpu::Gpu;
use crate::graph::Step;
use crate::kquant::AttnKinds;
use crate::layer::LayerShape;
use crate::ops::{AttnBuffers, AttnDims, Ops};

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

/// The attention dispatches of one layer and the buffers their trace and tests read.
pub(crate) struct Attention {
    /// Dispatches in execution order; the caller appends its FFN dispatches after them.
    pub steps: Vec<Step>,
    /// Layer input `[n_embd]`.
    pub x_in: wgpu::Buffer,
    /// Attention input after RMS norm `[n_embd]`.
    pub h1: wgpu::Buffer,
    /// Raw query projection `[n_head * head_dim]`.
    pub q_raw: wgpu::Buffer,
    /// Raw key projection `[n_kv * head_dim]`.
    pub k_raw: wgpu::Buffer,
    /// Query after per-head norm.
    pub qn: wgpu::Buffer,
    /// Key after per-head norm.
    pub kn: wgpu::Buffer,
    /// Query after rope.
    pub q_rot: wgpu::Buffer,
    /// Attention output `[n_head * head_dim]`.
    pub att: wgpu::Buffer,
    /// Output projection (before the residual) `[n_embd]`.
    pub att_o: wgpu::Buffer,
    /// Residual after attention `[n_embd]`.
    pub x1: wgpu::Buffer,
    /// Device KV cache, keys and values.
    pub kc: wgpu::Buffer,
    /// Device KV cache, values.
    pub vc: wgpu::Buffer,
    /// Per-token rope table.
    pub cs: wgpu::Buffer,
    /// Per-token uniform `{pos, n_cells}`.
    pub tok: wgpu::Buffer,
}

/// Builds the attention dispatches of one layer (buffers are allocated here; weights are already on the device).
pub(crate) fn attention(gpu: &Gpu, ops: &Ops, s: &LayerShape, d: &AttnDevice) -> Attention {
    let (e, hd, nh, nkv, mc) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head, s.max_ctx);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let st = |bytes: usize| {
        gpu.storage_zeroed(
            bytes as u64,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        )
    };
    let x_in = st(e * 4);
    let h1 = st(e * 4);
    let h1_acts = Acts::new(gpu, e, &[d.kinds.q.act(), d.kinds.k.act(), d.kinds.v.act()]);
    let att_acts = Acts::new(gpu, qdim, &[d.kinds.o.act()]);
    let q_raw = st(qdim * 4);
    let k_raw = st(kvdim * 4);
    let v_raw = st(kvdim * 4);
    let qn = st(qdim * 4);
    let kn = st(kvdim * 4);
    let q_rot = st(qdim * 4);
    let kc = st(mc * kvdim * 4);
    let vc = st(mc * kvdim * 4);
    let sc = st(nh * mc * 4);
    let att = st(qdim * 4);
    let att_o = st(e * 4);
    let x1 = st(e * 4);
    let cs = st(hd * 4);
    let tok = gpu.uniform(&[0, 1, 0, 0]);

    let dims = AttnDims {
        n_head: nh as u32,
        n_kv: nkv as u32,
        hd: hd as u32,
        max_ctx: mc as u32,
    };
    let eps = s.eps;
    let mut steps = vec![ops.rmsnorm(&x_in, &d.attn_norm, &h1, e as u32, 1, eps)];
    steps.extend(h1_acts.steps(ops, &h1));
    let (qa1, da1) = h1_acts.get(d.kinds.q.act());
    let (ka1, dk1) = h1_acts.get(d.kinds.k.act());
    let (va1, dv1) = h1_acts.get(d.kinds.v.act());
    steps.extend([
        ops.matvec_kind(d.kinds.q, &d.wq, qa1, da1, &q_raw, qdim as u32, e as u32),
        ops.matvec_kind(d.kinds.k, &d.wk, ka1, dk1, &k_raw, kvdim as u32, e as u32),
        ops.matvec_kind(d.kinds.v, &d.wv, va1, dv1, &v_raw, kvdim as u32, e as u32),
    ]);
    let rest = vec![
        ops.rmsnorm(&q_raw, &d.q_norm, &qn, hd as u32, nh as u32, eps),
        ops.rmsnorm(&k_raw, &d.k_norm, &kn, hd as u32, nkv as u32, eps),
        ops.rope(&qn, &q_rot, &cs, &tok, [nh as u32, hd as u32, 0]),
        ops.rope(&kn, &kc, &cs, &tok, [nkv as u32, hd as u32, kvdim as u32]),
        ops.copy_pos(&v_raw, &vc, &tok, kvdim as u32),
        ops.attention(
            &AttnBuffers {
                q: &q_rot,
                kc: &kc,
                vc: &vc,
                sc: &sc,
                out: &att,
            },
            &tok,
            dims,
        ),
    ];
    steps.extend(rest);
    steps.extend(att_acts.steps(ops, &att));
    let (qa_att, da_att) = att_acts.get(d.kinds.o.act());
    steps.push(ops.matvec_kind(
        d.kinds.o,
        &d.wo,
        qa_att,
        da_att,
        &att_o,
        e as u32,
        qdim as u32,
    ));
    steps.push(ops.add(&x_in, &att_o, &x1, e as u32));
    Attention {
        steps,
        x_in,
        h1,
        q_raw,
        k_raw,
        qn,
        kn,
        q_rot,
        att,
        att_o,
        x1,
        kc,
        vc,
        cs,
        tok,
    }
}
