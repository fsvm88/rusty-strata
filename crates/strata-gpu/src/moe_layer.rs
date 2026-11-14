//! One mixture-of-experts transformer layer on the device (spec S19-R018): the attention half of S19-R009, then the
//! routed feed-forward of S19-R013..R017 (router, softmax and top-k on the device, grouped expert matvecs with indirect
//! expert ids, SwiGLU with activation quantisation, weighted combine, and an optional shared expert). One token is one
//! graph, one submission and one readback. The CPU reference is `strata_engine::moe` (tests/common/moe_ref.rs).
//! With an [`ExpertResidency`] (ADR 0018 slice 2) the stacks hold only the resident experts and the matvecs translate a
//! routed id through the slot map; a non-resident expert's contribution is `+0.0` and its id is reported per token.

use strata_engine::linear::Matrix;

use crate::attn::{
    AttnDevice, KvCache, bias_buffer, push_attention, push_attention_chunk, push_attention_out,
    push_attention_proj,
};
use crate::expert_residency::ExpertResidency;
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Timer};
use crate::kquant::{ActKind, MoeKinds, WeightKind};
use crate::layer::{AttnBias, LayerShape, Readout, check_bias, check_len, run_token};
use crate::ops::{ExpertDims, Ops};
use crate::scratch::{Input, Scratch, ScratchDims};

/// Router type on the device (S19-R013). Other types are not on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterType {
    /// Little-endian f32 rows, summed in the eight-lane order of `dot_f32_scalar`.
    F32,
    /// Q8_0 blocks, the S19-R004 path on the expert input's quantisation.
    Q8_0,
    /// F32 values (dequantised from F16 on the host, exact), with the input rounded to F16 first, as the CPU rounds the
    /// input of an F16 matrix (S19-R048).
    F16,
    /// F32 values (dequantised from BF16 on the host, exact), with the input rounded to BF16 first (S19-R048).
    Bf16,
}

/// Shape of one MoE layer (spec S19-R018). `layer.ffn` is the routed expert width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeShape {
    /// Attention shape and model width (`ffn` is the expert width).
    pub layer: LayerShape,
    /// Experts per layer (the router rows, the stack length).
    pub n_expert: usize,
    /// Experts per token (`k`, at most 16).
    pub n_used: usize,
    /// Renormalise the selected weights (qwen3moe) or use the probabilities as they are (qwen2moe).
    pub norm: bool,
    /// Shared expert width; 0 for none (the qwen2moe form with a sigmoid gate, S19-R017).
    pub shared_ffn: usize,
    /// Router type.
    pub router: RouterType,
}

impl MoeShape {
    /// Checks the shape against the MoE ops (S19-R013..R018).
    ///
    /// # Errors
    /// [`GpuError::Shape`] naming the first violated constraint.
    pub fn validate(&self) -> Result<(), GpuError> {
        self.layer.validate()?;
        let bad = |m: &str| Err(GpuError::Shape(m.to_owned()));
        if self.n_expert == 0 || self.n_used == 0 || self.n_used > self.n_expert {
            return bad("n_expert and n_used must be positive with n_used <= n_expert");
        }
        if self.n_used > 16 {
            return bad(
                "n_used must be at most 16 (the router keeps its selection in one workgroup)",
            );
        }
        if self.layer.ffn > 65535 || self.layer.n_embd > 65535 {
            return bad(
                "expert and model widths must be at most 65535 rows (one workgroup per row)",
            );
        }
        // the expert index is a dispatch dimension in the exact expert kernels (the grid limit is 65535)
        if self.n_expert > 65535 {
            return bad("n_expert must be at most 65535 (a dispatch grid dimension)");
        }
        if self.shared_ffn != 0 && (!self.shared_ffn.is_multiple_of(32) || self.shared_ffn > 65535)
        {
            return bad("shared expert width must be a multiple of 32 and at most 65535");
        }
        Ok(())
    }
}

/// The shared expert (qwen2moe form, S19-R017): the gate logit vector and the dense SwiGLU matrices.
#[derive(Clone, Copy)]
pub struct SharedWeights<'a> {
    /// Gate logit vector `[n_embd]` (f32).
    pub gate_inp: &'a [f32],
    /// Shared gate projection (Q8_0 bytes, `shared_ffn` x `n_embd`).
    pub gate: &'a [u8],
    /// Shared up projection (Q8_0 bytes, `shared_ffn` x `n_embd`).
    pub up: &'a [u8],
    /// Shared down projection (Q8_0 bytes, `n_embd` x `shared_ffn`).
    pub down: &'a [u8],
}

/// The weights of one MoE layer. Norm gains are f32; the router is little-endian f32 bytes (`RouterType::F32`) or
/// Q8_0 bytes; the expert stacks are `n_expert` consecutive Q8_0 matrices in GGUF order (`gate`, `up`: `ffn` x
/// `n_embd`; `down`: `n_embd` x `ffn`).
#[derive(Clone, Copy)]
pub struct MoeLayerWeights<'a> {
    /// The weight kind of each projection and expert stack (S19-R029, S19-R102). The router is typed by
    /// [`RouterType`].
    pub kinds: MoeKinds,
    /// Attention input norm gain `[n_embd]`.
    pub attn_norm: &'a [f32],
    /// Optional QKV biases (empty slices are absent, S19-R052).
    pub bias: AttnBias<'a>,
    /// Per-head query norm gain `[head_dim]` (used only when the layer's `arch.qk_norm` is set).
    pub q_norm: &'a [f32],
    /// Per-head key norm gain `[head_dim]`.
    pub k_norm: &'a [f32],
    /// FFN input norm gain `[n_embd]`.
    pub ffn_norm: &'a [f32],
    /// Attention projections (Q8_0 bytes), as [`crate::LayerWeights`].
    pub q: &'a [u8],
    /// Key projection.
    pub k: &'a [u8],
    /// Value projection.
    pub v: &'a [u8],
    /// Output projection.
    pub o: &'a [u8],
    /// Router `[n_expert][n_embd]`.
    pub router: &'a [u8],
    /// Expert gate stack.
    pub gate: &'a [u8],
    /// Expert up stack.
    pub up: &'a [u8],
    /// Expert down stack.
    pub down: &'a [u8],
    /// Optional shared expert.
    pub shared: Option<SharedWeights<'a>>,
}

/// Bytes of one `rows` x `cols` matrix of `kind`: the stride between the row groups of an expert stack. `cols` must be a
/// whole number of blocks of the kind.
fn group_bytes(rows: usize, cols: usize, kind: WeightKind, name: &str) -> Result<usize, GpuError> {
    kind.check_cols(cols, name)?;
    Ok(rows * (cols / kind.block()) * kind.block_bytes())
}

/// Checks `n` matrices of `rows` x `cols` of `kind` (raw GGUF bytes, consecutive, as an expert stack).
pub(crate) fn check_kind(
    name: &str,
    data: &[u8],
    rows: usize,
    cols: usize,
    n: usize,
    kind: WeightKind,
) -> Result<(), GpuError> {
    let per = group_bytes(rows, cols, kind, name)?;
    if data.len() != per * n {
        return Err(GpuError::Shape(format!(
            "{name}: {} bytes, want {} ({n} matrices of {rows} x {cols} {kind:?})",
            data.len(),
            per * n
        )));
    }
    Matrix::new(&data[..per], kind.ggml(), rows, cols)
        .map(|_| ())
        .map_err(|e| GpuError::Shape(format!("{name}: {e}")))
}

/// The resident experts of one stack, compacted into slot order (ADR 0018 slice 2): slot `s` receives the `per` bytes of
/// the expert whose map entry is `s`. The table's slots must be `0..layer_slots` with no gap, which the two
/// [`ExpertResidency`] constructors guarantee; a gap is reported rather than read as another expert.
fn compact_stack(
    stack: &[u8],
    per: usize,
    residency: &ExpertResidency,
    layer: usize,
    n_expert: usize,
) -> Result<Vec<u8>, GpuError> {
    let slots = residency.layer_slots(layer);
    let mut out = vec![0u8; slots * per];
    let mut filled = vec![false; slots];
    for expert in 0..n_expert {
        let slot = residency.slot(layer, expert);
        if slot < 0 {
            continue;
        }
        let slot = slot as usize;
        out[slot * per..(slot + 1) * per].copy_from_slice(&stack[expert * per..(expert + 1) * per]);
        filled[slot] = true;
    }
    if let Some(missing) = filled.iter().position(|&f| !f) {
        return Err(GpuError::Shape(format!(
            "the residency table leaves slot {missing} of layer {layer} empty (slots must be dense from 0)"
        )));
    }
    Ok(out)
}

/// `values` as the little-endian bytes of an `i32` storage buffer.
fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn check_weights(s: &MoeShape, w: &MoeLayerWeights) -> Result<(), GpuError> {
    let l = &s.layer;
    let (e, hd, nh, nkv, f) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head, l.ffn);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    check_len("attn_norm", w.attn_norm.len(), e)?;
    if l.arch.qk_norm {
        check_len("q_norm", w.q_norm.len(), hd)?;
        check_len("k_norm", w.k_norm.len(), hd)?;
    }
    check_bias(&w.bias, qdim, kvdim)?;
    check_len("ffn_norm", w.ffn_norm.len(), e)?;
    let k = w.kinds;
    check_kind("q", w.q, qdim, e, 1, k.attn.q)?;
    check_kind("k", w.k, kvdim, e, 1, k.attn.k)?;
    check_kind("v", w.v, kvdim, e, 1, k.attn.v)?;
    check_kind("o", w.o, e, qdim, 1, k.attn.o)?;
    match s.router {
        RouterType::F32 | RouterType::F16 | RouterType::Bf16 => {
            check_len("router (f32 bytes)", w.router.len(), s.n_expert * e * 4)?
        }
        RouterType::Q8_0 => check_kind("router", w.router, s.n_expert, e, 1, WeightKind::Q8_0)?,
    }
    check_kind("gate stack", w.gate, f, e, s.n_expert, k.gate)?;
    check_kind("up stack", w.up, f, e, s.n_expert, k.up)?;
    check_kind("down stack", w.down, e, f, s.n_expert, k.down)?;
    if let Some(sh) = w.shared {
        if s.shared_ffn == 0 {
            return Err(GpuError::Shape(
                "shared weights given for a shape with shared_ffn = 0".into(),
            ));
        }
        let m = s.shared_ffn;
        check_len("shared gate_inp", sh.gate_inp.len(), e)?;
        check_kind("shared gate", sh.gate, m, e, 1, k.sh_gate)?;
        check_kind("shared up", sh.up, m, e, 1, k.sh_up)?;
        check_kind("shared down", sh.down, e, m, 1, k.sh_down)?;
    } else if s.shared_ffn != 0 {
        return Err(GpuError::Shape(
            "shape has a shared expert but no shared weights were given".into(),
        ));
    }
    Ok(())
}

/// The intermediates of the last token (names follow S19-R013..R017; `ids` are the device's selected experts in slot
/// order; `act` and `down` are `[slot][ffn]` and `[slot][n_embd]`; `sg` and `sh_out` are empty without a shared
/// expert).
#[derive(Clone, Debug, Default)]
pub struct MoeLayerTrace {
    /// Attention input after RMS norm.
    pub h1: Vec<f32>,
    /// Raw query projection.
    pub q_raw: Vec<f32>,
    /// Raw key projection.
    pub k_raw: Vec<f32>,
    /// Query after per-head norm.
    pub qn: Vec<f32>,
    /// Key after per-head norm.
    pub kn: Vec<f32>,
    /// Query after rope.
    pub q_rot: Vec<f32>,
    /// Attention output.
    pub att: Vec<f32>,
    /// Output projection.
    pub att_o: Vec<f32>,
    /// Residual after attention.
    pub x1: Vec<f32>,
    /// FFN input after RMS norm.
    pub h2: Vec<f32>,
    /// Router logits `[n_expert]`.
    pub logits: Vec<f32>,
    /// Router probabilities `[n_expert]`.
    pub probs: Vec<f32>,
    /// Selected experts, slot order.
    pub ids: Vec<u32>,
    /// Selected weights, slot order.
    pub wts: Vec<f32>,
    /// SwiGLU activations `[slot][expert_ffn]`.
    pub act: Vec<f32>,
    /// Per-slot down outputs `[slot][n_embd]`.
    pub down: Vec<f32>,
    /// Shared gate logit (one value; empty without a shared expert).
    pub sg: Vec<f32>,
    /// Shared expert output `[n_embd]` (empty without a shared expert).
    pub sh_out: Vec<f32>,
    /// The routed expert ids that were not resident on the device, in router slot order (ADR 0018 slice 2; empty
    /// without a residency, and for a token whose routed experts are all resident). This is the per-token skip report.
    pub skipped: Vec<u32>,
}

/// The shared expert's device buffers (S19-R017).
struct SharedDev {
    gate_inp: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    down: wgpu::Buffer,
}

/// The residency state of one MoE layer (ADR 0018 slice 2): the layer's slice of the slot map and the per-token skip
/// report.
struct ResidencyDev {
    /// `n_expert` i32 words: the layer's slice of [`ExpertResidency`], indexed by expert id, `-1` = not on the device.
    map: wgpu::Buffer,
    /// The per-token skip report: `1 + n_used` u32 words, `[count][ids...]` (`moe_skips.wgsl`'s layout).
    skips: wgpu::Buffer,
    /// The experts uploaded to this layer (the row groups of the three stacks).
    slots: usize,
}

/// The device state of one MoE layer: weights, KV cache, the residual input and output, the expert ids and weights of
/// the token (kept per layer for the routing readback), and its dispatches.
pub(crate) struct MoeDev {
    pub shape: MoeShape,
    attn: AttnDevice,
    pub cache: KvCache,
    ffn_norm: wgpu::Buffer,
    router: wgpu::Buffer,
    wgate: wgpu::Buffer,
    wup: wgpu::Buffer,
    wdown: wgpu::Buffer,
    shared: Option<SharedDev>,
    /// The expert residency of this layer (ADR 0018 slice 2); `None` holds every expert, read by expert id.
    residency: Option<ResidencyDev>,
    pub(crate) kinds: MoeKinds,
    /// Selected experts of the token, slot order (`n_used` u32).
    pub ids: wgpu::Buffer,
    /// Selected weights of the token, slot order (`n_used` f32).
    pub wts: wgpu::Buffer,
    /// The residual this layer reads.
    pub x_in: wgpu::Buffer,
    /// The residual this layer writes.
    pub x_out: wgpu::Buffer,
    /// Raw GGUF bytes of the weights, as uploaded.
    pub weight_bytes: u64,
}

impl MoeDev {
    /// Checks the shape and every weight and stack (before any upload), uploads the weights, and allocates the KV
    /// cache, the expert ids and weights and the output.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or weight that does not fit, including an expert stack larger than the device's
    /// storage binding limit; the arena's allocation errors otherwise.
    pub fn new(
        gpu: &Gpu,
        shape: MoeShape,
        w: &MoeLayerWeights,
        x_in: wgpu::Buffer,
        kv_window: Option<usize>,
    ) -> Result<Self, GpuError> {
        Self::build(gpu, shape, w, x_in, None, kv_window)
    }

    /// As [`MoeDev::new`], but the layer holds only the experts resident in `residency` (ADR 0018 slice 2, S08-R012):
    /// the three stacks are compacted into slot order and `residency`'s slice for `layer` is uploaded as the kernels'
    /// slot map. `w` still holds the full `shape.n_expert` stacks. The per-token skip report is allocated too.
    ///
    /// # Errors
    /// [`GpuError::Shape`] as [`MoeDev::new`], for a table whose `n_expert`/layers do not cover this layer, or for a
    /// table with a gap in a layer's slots.
    pub fn new_with_residency(
        gpu: &Gpu,
        shape: MoeShape,
        w: &MoeLayerWeights,
        x_in: wgpu::Buffer,
        residency: &ExpertResidency,
        layer: usize,
        kv_window: Option<usize>,
    ) -> Result<Self, GpuError> {
        Self::build(gpu, shape, w, x_in, Some((residency, layer)), kv_window)
    }

    fn build(
        gpu: &Gpu,
        shape: MoeShape,
        w: &MoeLayerWeights,
        x_in: wgpu::Buffer,
        residency: Option<(&ExpertResidency, usize)>,
        kv_window: Option<usize>,
    ) -> Result<Self, GpuError> {
        shape.validate()?;
        check_weights(&shape, w)?;
        let l = shape.layer;
        let (e, k, ne) = (l.n_embd, shape.n_used, shape.n_expert);
        let kd = w.kinds;
        if let Some((r, layer)) = residency {
            if r.n_expert() != ne {
                return Err(GpuError::Shape(format!(
                    "the residency table spans {} experts per layer, the shape has {ne}",
                    r.n_expert()
                )));
            }
            if layer >= r.n_layers() {
                return Err(GpuError::Shape(format!(
                    "layer {layer} is outside the residency table's {} layers",
                    r.n_layers()
                )));
            }
        }
        // The resident experts, compacted into slot order. Without a table the borrowed full stacks are uploaded as they
        // are, bit for bit (the pre-residency path).
        let (per_gate, per_up, per_down) = (
            group_bytes(l.ffn, e, kd.gate, "gate stack")?,
            group_bytes(l.ffn, e, kd.up, "up stack")?,
            group_bytes(e, l.ffn, kd.down, "down stack")?,
        );
        let gathered = match residency {
            None => None,
            Some((r, layer)) => Some((
                compact_stack(w.gate, per_gate, r, layer, ne)?,
                compact_stack(w.up, per_up, r, layer, ne)?,
                compact_stack(w.down, per_down, r, layer, ne)?,
            )),
        };
        let slots = residency.map_or(ne, |(r, layer)| r.layer_slots(layer));
        let (gate, up, down): (&[u8], &[u8], &[u8]) = match &gathered {
            Some((g, u, d)) => (g, u, d),
            None => (w.gate, w.up, w.down),
        };
        for (name, bytes) in [
            ("gate stack", gate.len()),
            ("up stack", up.len()),
            ("down stack", down.len()),
        ] {
            if bytes as u64 > gpu.max_storage_binding() {
                return Err(GpuError::Shape(format!(
                    "{name} is {bytes} bytes, above the device's storage binding limit {}",
                    gpu.max_storage_binding()
                )));
            }
        }
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let gain = |g: &[f32]| gpu.upload(&f32_bytes(g));
        let attn = AttnDevice {
            bq: bias_buffer(gpu, w.bias.q),
            bk: bias_buffer(gpu, w.bias.k),
            bv: bias_buffer(gpu, w.bias.v),
            attn_norm: gain(w.attn_norm),
            q_norm: gain(w.q_norm),
            k_norm: gain(w.k_norm),
            wq: gpu.upload(w.q),
            wk: gpu.upload(w.k),
            wv: gpu.upload(w.v),
            wo: gpu.upload(w.o),
            kinds: w.kinds.attn,
        };
        let weight_bytes = (w.q.len()
            + w.k.len()
            + w.v.len()
            + w.o.len()
            + w.router.len()
            + gate.len()
            + up.len()
            + down.len()
            + w.shared.map_or(0, |sh| {
                sh.gate.len() + sh.up.len() + sh.down.len() + sh.gate_inp.len() * 4
            })) as u64
            + 4 * (w.attn_norm.len() + w.q_norm.len() + w.k_norm.len() + w.ffn_norm.len()) as u64;
        let shared = w.shared.map(|sh| SharedDev {
            gate_inp: gpu.upload(&f32_bytes(sh.gate_inp)),
            gate: gpu.upload(sh.gate),
            up: gpu.upload(sh.up),
            down: gpu.upload(sh.down),
        });
        let residency = match residency {
            None => None,
            Some((r, layer)) => Some(ResidencyDev {
                map: gpu.upload(&i32_bytes(r.layer_map(layer))),
                skips: gpu.buffer(((1 + k) * 4) as u64, usage)?,
                slots,
            }),
        };
        Ok(Self {
            shape,
            attn,
            cache: KvCache::new(gpu, &l, kv_window)?,
            ffn_norm: gain(w.ffn_norm),
            router: gpu.upload(w.router),
            wgate: gpu.upload(gate),
            wup: gpu.upload(up),
            wdown: gpu.upload(down),
            shared,
            residency,
            kinds: w.kinds,
            ids: gpu.buffer((k * 4) as u64, usage)?,
            wts: gpu.buffer((k * 4) as u64, usage)?,
            x_in,
            x_out: gpu.buffer((e * 4) as u64, usage)?,
            weight_bytes,
        })
    }

    /// Appends this layer's dispatches (attention, router, expert FFN, shared expert, combine) to `g`, with the arena.
    pub fn push(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        push_attention(
            ops,
            g,
            &self.shape.layer,
            &self.attn,
            sc,
            &self.x_in,
            &self.cache,
        );
        self.push_moe(ops, g, sc);
    }

    /// The residency-window `pre` graph (S07-R005): the attention projections and the token's K/V into the ring.
    pub fn push_windowed_pre(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        push_attention_proj(
            ops,
            g,
            &self.shape.layer,
            &self.attn,
            sc,
            &self.x_in,
            &self.cache,
            Some(self.cache.slots()),
        );
    }

    /// The residency-window `post` graph (S07-R005): the output projection and residual on the `sc.att` the stream
    /// filled, then the MoE block.
    pub fn push_windowed_post(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        push_attention_out(ops, g, &self.shape.layer, &self.attn, sc, &self.x_in);
        self.push_moe(ops, g, sc);
    }

    /// The MoE block, on the `sc.x1` the attention left.
    fn push_moe(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        let s = &self.shape;
        let l = &s.layer;
        let (e, f, k, ne) = (l.n_embd, l.ffn, s.n_used, s.n_expert);
        let kd = self.kinds;
        g.push(ops.rmsnorm(&sc.x1, &self.ffn_norm, &sc.h2, e as u32, 1, l.eps));
        let mut h2_types = vec![kd.gate.act(), kd.up.act()];
        if s.router == RouterType::Q8_0 {
            h2_types.push(ActKind::Q8_0);
        }
        if s.shared_ffn != 0 {
            h2_types.push(kd.sh_gate.act());
            h2_types.push(kd.sh_up.act());
        }
        sc.quantise(ops, g, Input::H2, &h2_types, &sc.h2, e);
        match s.router {
            RouterType::F32 => {
                g.push(ops.matvec_f32(&self.router, &sc.h2, &sc.logits, ne as u32, e as u32))
            }
            RouterType::F16 | RouterType::Bf16 => {
                g.push(ops.round_act(&sc.h2, &sc.rh, e as u32, s.router == RouterType::Bf16));
                g.push(ops.matvec_f32(&self.router, &sc.rh, &sc.logits, ne as u32, e as u32))
            }
            RouterType::Q8_0 => {
                let (qa_r, da_r) = sc.quant(Input::H2, ActKind::Q8_0);
                g.push(ops.matvec(&self.router, qa_r, da_r, &sc.logits, ne as u32, e as u32))
            }
        }
        g.push(ops.route(
            &sc.logits, &sc.probs, &self.ids, &self.wts, ne as u32, k as u32, s.norm,
        ));
        if let Some(r) = &self.residency {
            // The per-token report of routed experts that are not on the device (ADR 0018 slice 2; slice 3 reads it
            // and merges the CPU contributions).
            g.push(ops.expert_skips(&self.ids, &r.map, &r.skips, k as u32, ne as u32));
        }
        let dims_gu = ExpertDims {
            rows: f as u32,
            cols: e as u32,
            slots: k as u32,
            per_slot: false,
        };
        let (qa_g, da_g) = sc.quant(Input::H2, kd.gate.act());
        let (qa_u, da_u) = sc.quant(Input::H2, kd.up.act());
        self.push_expert(ops, g, kd.gate, &self.wgate, qa_g, da_g, &sc.gate, dims_gu);
        self.push_expert(ops, g, kd.up, &self.wup, qa_u, da_u, &sc.up, dims_gu);
        // The SwiGLU writes the activation and quantises it in the down kind's activation type (S19-R016, S19-R028).
        let (qa_act, da_act) = sc.quant(Input::Act, kd.down.act());
        match kd.down.act() {
            ActKind::F32 => g.push(ops.silu_mul(&sc.gate, &sc.up, &sc.act, (k * f) as u32)),
            ActKind::Q8_0 => {
                g.push(ops.swiglu_quant(&sc.gate, &sc.up, &sc.act, qa_act, da_act, (k * f) as u32))
            }
            ActKind::Q8K => g.push(ops.swiglu_quant_k(
                &sc.gate,
                &sc.up,
                &sc.act,
                qa_act,
                da_act,
                (k * f) as u32,
            )),
        }
        self.push_expert(
            ops,
            g,
            kd.down,
            &self.wdown,
            qa_act,
            da_act,
            &sc.ffn_o,
            ExpertDims {
                rows: e as u32,
                cols: f as u32,
                slots: k as u32,
                per_slot: true,
            },
        );
        if let Some(sh) = &self.shared {
            let m = s.shared_ffn;
            g.push(ops.matvec_f32(&sh.gate_inp, &sc.h2, &sc.sg, 1, e as u32));
            let (qa_sg, da_sg) = sc.quant(Input::H2, kd.sh_gate.act());
            g.push(ops.matvec_kind(
                kd.sh_gate, &sh.gate, qa_sg, da_sg, &sc.sh_g, m as u32, e as u32,
            ));
            let (qa_su, da_su) = sc.quant(Input::H2, kd.sh_up.act());
            g.push(ops.matvec_kind(kd.sh_up, &sh.up, qa_su, da_su, &sc.sh_u, m as u32, e as u32));
            g.push(ops.silu_mul(&sc.sh_g, &sc.sh_u, &sc.sh_act, m as u32));
            sc.quantise(ops, g, Input::Shared, &[kd.sh_down.act()], &sc.sh_act, m);
            let (qa_sh, da_sh) = sc.quant(Input::Shared, kd.sh_down.act());
            g.push(ops.matvec_kind(
                kd.sh_down, &sh.down, qa_sh, da_sh, &sc.sh_out, e as u32, m as u32,
            ));
        }
        g.push(ops.combine(
            &sc.x1,
            &sc.ffn_o,
            &self.wts,
            &sc.sh_out,
            &sc.sg,
            &self.x_out,
            e as u32,
            k as u32,
            s.shared_ffn != 0,
        ));
    }

    /// Appends one grouped expert matvec: through this layer's residency map when it has one (ADR 0018 slice 2), else
    /// with the routed ids as stack indices, the pre-residency path.
    #[allow(clippy::too_many_arguments)]
    fn push_expert(
        &self,
        ops: &Ops,
        g: &mut Graph,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dims: ExpertDims,
    ) {
        let step = match &self.residency {
            None => ops.expert_matvec_kind(kind, w, qa, da, &self.ids, y, dims),
            Some(r) => ops.expert_matvec_kind_slots(kind, w, qa, da, &self.ids, y, dims, &r.map),
        };
        g.push(step);
    }

    /// Appends this layer's chunk dispatches (S19-R108) for `t` tokens at `run.pos0`: the attention half, then the MoE
    /// block with the router, the expert matvecs (bucketed over the chunk's `t * n_used` assignments, S19-R107), the
    /// SwiGLU, the shared expert and the combine. `x_in` and `x_out` are the chunk's `[t][n_embd]` residuals; the
    /// routing of the chunk goes to buffers created here (kept alive by the bind groups). The per-token arithmetic is
    /// [`MoeDev::push`]'s.
    ///
    /// # Errors
    /// [`GpuError::Shape`] from the tiled matvecs when `t` is outside `1..=KQ_MAX_T`; the allocation errors of the
    /// routing buffers; [`GpuError::Unsupported`] when this layer has a residency (the chunked expert kernels do not read
    /// the slot map yet, ADR 0018 slice 2).
    #[allow(clippy::too_many_arguments)]
    pub fn push_chunk(
        &self,
        ops: &Ops,
        g: &mut Graph,
        sc: &Scratch,
        x_in: &wgpu::Buffer,
        x_out: &wgpu::Buffer,
        run: &wgpu::Buffer,
        t: usize,
    ) -> Result<(), GpuError> {
        if self.residency.is_some() {
            return Err(GpuError::Unsupported(
                "a partially resident MoE layer has no chunked prefill path yet (ADR 0018 slice 2 builds the per-token \
                 path; the tiled expert kernels do not read the slot map)"
                    .into(),
            ));
        }
        let s = &self.shape;
        let l = &s.layer;
        let (e, f, k, ne) = (l.n_embd, l.ffn, s.n_used, s.n_expert);
        let kd = self.kinds;
        let t32 = t as u32;
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let chunk_ids = ops.gpu().buffer((t * k * 4) as u64, usage)?;
        let chunk_wts = ops.gpu().buffer((t * k * 4) as u64, usage)?;
        push_attention_chunk(ops, g, l, &self.attn, sc, x_in, &self.cache, run, t)?;
        g.push(ops.rmsnorm(&sc.x1, &self.ffn_norm, &sc.h2, e as u32, t32, l.eps));
        let mut h2_types = vec![kd.gate.act(), kd.up.act()];
        if s.router == RouterType::Q8_0 {
            h2_types.push(ActKind::Q8_0);
        }
        if s.shared_ffn != 0 {
            h2_types.push(kd.sh_gate.act());
            h2_types.push(kd.sh_up.act());
        }
        sc.quantise(ops, g, Input::H2, &h2_types, &sc.h2, t * e);
        match s.router {
            RouterType::F32 => g.push(ops.matvec_f32_t(
                &self.router,
                &sc.h2,
                &sc.logits,
                ne as u32,
                e as u32,
                t32,
            )?),
            RouterType::F16 | RouterType::Bf16 => {
                g.push(ops.round_act(&sc.h2, &sc.rh, (t * e) as u32, s.router == RouterType::Bf16));
                g.push(ops.matvec_f32_t(
                    &self.router,
                    &sc.rh,
                    &sc.logits,
                    ne as u32,
                    e as u32,
                    t32,
                )?);
            }
            RouterType::Q8_0 => {
                let (qa_r, da_r) = sc.quant(Input::H2, ActKind::Q8_0);
                g.push(ops.matvec_t(
                    &self.router,
                    qa_r,
                    da_r,
                    &sc.logits,
                    ne as u32,
                    e as u32,
                    t32,
                )?);
            }
        }
        g.push(ops.route_t(
            &sc.logits, &sc.probs, &chunk_ids, &chunk_wts, ne as u32, k as u32, s.norm, t32,
        ));
        let dims_gu = ExpertDims {
            rows: f as u32,
            cols: e as u32,
            slots: (t * k) as u32,
            per_slot: false,
        };
        let (qa_g, da_g) = sc.quant(Input::H2, kd.gate.act());
        let (qa_u, da_u) = sc.quant(Input::H2, kd.up.act());
        g.push(ops.expert_matvec_kind_t(
            kd.gate,
            &self.wgate,
            qa_g,
            da_g,
            &chunk_ids,
            &sc.gate,
            dims_gu,
            ne as u32,
            k as u32,
            t32,
        )?);
        g.push(ops.expert_matvec_kind_t(
            kd.up, &self.wup, qa_u, da_u, &chunk_ids, &sc.up, dims_gu, ne as u32, k as u32, t32,
        )?);
        // The SwiGLU writes the activation and quantises it in the down kind's activation type (S19-R016, S19-R028).
        let (qa_act, da_act) = sc.quant(Input::Act, kd.down.act());
        match kd.down.act() {
            ActKind::F32 => g.push(ops.silu_mul(&sc.gate, &sc.up, &sc.act, (t * k * f) as u32)),
            ActKind::Q8_0 => g.push(ops.swiglu_quant(
                &sc.gate,
                &sc.up,
                &sc.act,
                qa_act,
                da_act,
                (t * k * f) as u32,
            )),
            ActKind::Q8K => g.push(ops.swiglu_quant_k(
                &sc.gate,
                &sc.up,
                &sc.act,
                qa_act,
                da_act,
                (t * k * f) as u32,
            )),
        }
        g.push(ops.expert_matvec_kind_t(
            kd.down,
            &self.wdown,
            qa_act,
            da_act,
            &chunk_ids,
            &sc.ffn_o,
            ExpertDims {
                rows: e as u32,
                cols: f as u32,
                slots: (t * k) as u32,
                per_slot: true,
            },
            ne as u32,
            k as u32,
            t32,
        )?);
        if let Some(sh) = &self.shared {
            let m = s.shared_ffn;
            g.push(ops.matvec_f32_t(&sh.gate_inp, &sc.h2, &sc.sg, 1, e as u32, t32)?);
            let (qa_sg, da_sg) = sc.quant(Input::H2, kd.sh_gate.act());
            g.push(ops.matvec_kind_t(
                kd.sh_gate, &sh.gate, qa_sg, da_sg, &sc.sh_g, m as u32, e as u32, t32,
            )?);
            let (qa_su, da_su) = sc.quant(Input::H2, kd.sh_up.act());
            g.push(ops.matvec_kind_t(
                kd.sh_up, &sh.up, qa_su, da_su, &sc.sh_u, m as u32, e as u32, t32,
            )?);
            g.push(ops.silu_mul(&sc.sh_g, &sc.sh_u, &sc.sh_act, (t * m) as u32));
            sc.quantise(
                ops,
                g,
                Input::Shared,
                &[kd.sh_down.act()],
                &sc.sh_act,
                t * m,
            );
            let (qa_sh, da_sh) = sc.quant(Input::Shared, kd.sh_down.act());
            g.push(ops.matvec_kind_t(
                kd.sh_down, &sh.down, qa_sh, da_sh, &sc.sh_out, e as u32, m as u32, t32,
            )?);
        }
        g.push(ops.combine_t(
            &sc.x1,
            &sc.ffn_o,
            &chunk_wts,
            &sc.sh_out,
            &sc.sg,
            x_out,
            e as u32,
            k as u32,
            s.shared_ffn != 0,
            true,
            t32,
        ));
        Ok(())
    }
}

impl MoeShape {
    /// The arena sizes of this layer alone (S19-R039): the FFN buffers hold `n_used` slots.
    #[must_use]
    pub(crate) fn scratch_dims(&self) -> ScratchDims {
        let l = &self.layer;
        ScratchDims {
            e: l.n_embd,
            qdim: l.n_head * l.head_dim,
            kvdim: l.n_kv_head * l.head_dim,
            hd: l.head_dim,
            nh: l.n_head,
            mc: l.max_ctx,
            ffn: self.n_used * l.ffn,
            down: self.n_used * l.n_embd,
            ne: self.n_expert,
            m: self.shared_ffn,
        }
    }
}

/// A device-resident MoE layer, run alone: weights, KV cache, arena, and the token graph.
pub struct MoeLayer {
    dev: MoeDev,
    scratch: Scratch,
    graph: Graph,
    timer: Option<Timer>,
    staging: wgpu::Buffer,
    pos: usize,
    last_timed: Option<f64>,
}

impl MoeDev {
    /// The experts the last token routed to that this layer does not hold, in router slot order (ADR 0018 slice 2), or
    /// empty without a residency. The report is written by the token's own submission, so this is one readback.
    /// Whether this layer carries an expert residency (ADR 0018 slice 2).
    pub(crate) fn has_residency(&self) -> bool {
        self.residency.is_some()
    }

    pub(crate) fn skipped(&self, gpu: &Gpu) -> Result<Vec<u32>, GpuError> {
        let Some(r) = &self.residency else {
            return Ok(Vec::new());
        };
        let k = self.shape.n_used;
        let words: Vec<u32> = gpu
            .download(&r.skips, ((1 + k) * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let count = (words[0] as usize).min(k);
        Ok(words[1..1 + count].to_vec())
    }
}

impl MoeLayer {
    /// Checks the shape and every weight size (before any upload), uploads the weights and builds the token graph.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or weight that does not fit, including an expert stack larger than the device's
    /// storage binding limit; the errors of the allocations and of wgpu's validation (S19-R036).
    pub fn new(ops: &Ops, shape: MoeShape, w: &MoeLayerWeights) -> Result<Self, GpuError> {
        ops.gpu()
            .scoped("MoeLayer::new", || Self::build(ops, shape, w, None, None))
    }

    /// As [`MoeLayer::new`], but holds only the experts of `layer` that `residency` marks resident (ADR 0018 slice 2,
    /// S08-R010/R012): the expert stacks are compacted into slot order, the layer's slice of the slot map is uploaded,
    /// and a routed expert that is not resident contributes nothing to the output and is reported by
    /// [`MoeLayer::skipped_experts`]. `w` still holds the full `shape.n_expert` stacks. This is the per-token path;
    /// the crate-internal chunked-prefill path refuses a residency (slice 4 wires the engine and its chunked prefill).
    ///
    /// # Errors
    /// [`GpuError::Shape`] as [`MoeLayer::new`], and for a table whose `n_expert` or layers do not cover this layer.
    pub fn new_with_residency(
        ops: &Ops,
        shape: MoeShape,
        w: &MoeLayerWeights,
        residency: &ExpertResidency,
        layer: usize,
    ) -> Result<Self, GpuError> {
        ops.gpu().scoped("MoeLayer::new_with_residency", || {
            Self::build(ops, shape, w, Some((residency, layer)), None)
        })
    }

    fn build(
        ops: &Ops,
        shape: MoeShape,
        w: &MoeLayerWeights,
        residency: Option<(&ExpertResidency, usize)>,
        kv_window: Option<usize>,
    ) -> Result<Self, GpuError> {
        let gpu = ops.gpu();
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let x_in = gpu.buffer((shape.layer.n_embd * 4) as u64, usage)?;
        let dev = match residency {
            None => MoeDev::new(gpu, shape, w, x_in, kv_window)?,
            Some((r, layer)) => {
                MoeDev::new_with_residency(gpu, shape, w, x_in, r, layer, kv_window)?
            }
        };
        let scratch = Scratch::new(gpu, shape.scratch_dims())?;
        let mut graph = Graph::new();
        dev.push(ops, &mut graph, &scratch);
        let staging = gpu.staging((shape.layer.n_embd * 4) as u64);
        Ok(Self {
            dev,
            scratch,
            graph,
            timer: Timer::new(gpu)?,
            staging,
            pos: 0,
            last_timed: None,
        })
    }

    /// The shape this layer was built for.
    #[must_use]
    pub fn shape(&self) -> &MoeShape {
        &self.dev.shape
    }

    /// Tokens processed so far (the next token's position).
    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Dispatches in the token graph.
    #[must_use]
    pub fn dispatches(&self) -> usize {
        self.graph.len()
    }

    /// Bytes of device weights this layer holds (raw GGUF bytes and f32 gains as uploaded, padding excluded). With a
    /// residency this counts the uploaded resident expert stacks only (ADR 0018 slice 2).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.dev.weight_bytes as usize
    }

    /// Experts of this layer held on the device: `n_expert` without a residency, the residency table's slot count
    /// otherwise (ADR 0018 slice 2).
    #[must_use]
    pub fn resident_experts(&self) -> usize {
        self.dev
            .residency
            .as_ref()
            .map_or(self.dev.shape.n_expert, |r| r.slots)
    }

    /// The expert ids the last token routed to that are not on this device layer, in router slot order (ADR 0018 slice
    /// 2). Empty without a residency, and for a token whose routed experts are all resident. A non-resident expert the
    /// token routed contributes zero to the output. The report is written by the same submission as
    /// [`MoeLayer::forward`]'s output, so this can be called right after it; the call itself is one extra submission
    /// (the report buffer's readback).
    ///
    /// # Errors
    /// As [`Gpu::download`].
    pub fn skipped_experts(&self, gpu: &Gpu) -> Result<Vec<u32>, GpuError> {
        self.dev.skipped(gpu)
    }

    /// Bytes of device KV cache this layer holds (both sides, f32, full capacity).
    /// Runs the layer and completes the experts the device does not hold on the host (ADR 0018 slice 3, S08-R010).
    ///
    /// The device computes its resident experts; for each expert the skip report lists, `host` — the same layer's routed
    /// expert set on the CPU — computes `w * expert(x)` from the layer's own FFN input (read back from the device's `h2`)
    /// and its router weight (read from the device's `ids`/`wts`), and the sum is added to the device's output in the
    /// router's order. With every expert resident this is [`Self::forward`] plus one readback, and the result is
    /// identical; with a partial residency the result matches the all-resident layer (S08-R010: the same output, up to
    /// the summation order of the two devices).
    ///
    /// # Errors
    /// As [`Self::forward`], plus the readback errors of the skip report, the routes and `h2`.
    pub fn forward_with_host(
        &mut self,
        gpu: &Gpu,
        host: &strata_engine::moe::RoutedMoe<'_>,
        x: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let mut out = self.forward(gpu, x)?;
        let skipped = self.skipped_experts(gpu)?;
        if skipped.is_empty() {
            return Ok(out);
        }
        let (k, e) = (self.dev.shape.n_used, self.dev.shape.layer.n_embd);
        let ids: Vec<u32> = gpu
            .download(&self.dev.ids, (k * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let wts: Vec<f32> = gpu
            .download(&self.dev.wts, (k * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let h2: Vec<f32> = gpu
            .download(&self.scratch.h2, (e * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        // pair each skipped id with its router weight: the report is in slot order and the ids buffer holds the same order
        let mut host_ids = Vec::with_capacity(skipped.len());
        let mut host_wts = Vec::with_capacity(skipped.len());
        for &id in &skipped {
            let slot = ids.iter().position(|&i| i == id).ok_or_else(|| {
                GpuError::Shape(format!("skipped expert {id} is not in the router's ids"))
            })?;
            host_ids.push(id as usize);
            host_wts.push(wts[slot]);
        }
        strata_engine::moe::experts_contribution(
            host,
            &h2,
            &host_ids,
            &host_wts,
            &mut out,
            &mut |_, _| {},
        );
        Ok(out)
    }

    /// Bytes of device KV cache this layer holds (both sides, f32, full capacity).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let l = &self.dev.shape.layer;
        2 * l.max_ctx * l.n_kv_head * l.head_dim * 4
    }

    /// Bytes of this layer's arena (S19-R039).
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch.bytes()
    }

    /// Runs one token through the layer and returns its output. One submission, one readback.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a wrong input length or a full context (never wraps); [`GpuError::Map`],
    /// [`GpuError::DeviceLost`] or a stored validation error from the device.
    pub fn forward(&mut self, gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        let l = &self.dev.shape.layer;
        if x.len() != l.n_embd {
            return Err(GpuError::Shape(format!(
                "input has {} values, want {}",
                x.len(),
                l.n_embd
            )));
        }
        if self.pos >= l.max_ctx {
            return Err(GpuError::ContextFull {
                pos: self.pos,
                max: l.max_ctx,
            });
        }
        let io = Readout {
            x_in: &self.dev.x_in,
            x_out: &self.dev.x_out,
            staging: &self.staging,
        };
        let out = run_token(gpu, &self.graph, &self.scratch, l, &io, self.pos, x)?;
        self.pos += 1;
        Ok(out)
    }

    /// GPU time of the last token's graph in nanoseconds (timestamp queries), measured by re-running that token's graph
    /// with the same inputs (the same KV cell is written with the same values). `None` without timestamp queries or
    /// before the first token.
    ///
    /// # Errors
    /// As [`Graph::execute_timed`].
    pub fn time_last_token(&mut self, gpu: &Gpu) -> Result<Option<f64>, GpuError> {
        let Some(timer) = &self.timer else {
            return Ok(None);
        };
        if self.pos == 0 {
            return Ok(None);
        }
        let ns = self.graph.execute_timed(gpu, timer)?;
        self.last_timed = Some(ns);
        Ok(Some(ns))
    }

    /// The most recent [`MoeLayer::time_last_token`] result.
    #[must_use]
    pub fn last_timed_ns(&self) -> Option<f64> {
        self.last_timed
    }

    /// The intermediates of the last token (test and debug readback: one extra submission per buffer).
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn trace(&self, gpu: &Gpu) -> Result<MoeLayerTrace, GpuError> {
        let s = &self.dev.shape;
        let l = &s.layer;
        let (e, hd, nh, nkv, f) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head, l.ffn);
        let (k, ne) = (s.n_used, s.n_expert);
        let t = &self.scratch;
        let d = |b: &wgpu::Buffer, n: usize| gpu.download_f32(b, n);
        let has_sh = s.shared_ffn != 0;
        let u32s = |b: &wgpu::Buffer, n: usize| -> Result<Vec<u32>, GpuError> {
            Ok(gpu
                .download(b, (n * 4) as u64)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect())
        };
        Ok(MoeLayerTrace {
            h1: d(&t.h1, e)?,
            q_raw: d(&t.q_raw, nh * hd)?,
            k_raw: d(&t.k_raw, nkv * hd)?,
            qn: d(&t.qn, nh * hd)?,
            kn: d(&t.kn, nkv * hd)?,
            q_rot: d(&t.q_rot, nh * hd)?,
            att: d(&t.att, nh * hd)?,
            att_o: d(&t.att_o, e)?,
            x1: d(&t.x1, e)?,
            h2: d(&t.h2, e)?,
            logits: d(&t.logits, ne)?,
            probs: d(&t.probs, ne)?,
            ids: u32s(&self.dev.ids, k)?,
            wts: d(&self.dev.wts, k)?,
            act: d(&t.act, k * f)?,
            down: d(&t.ffn_o, k * e)?,
            sg: if has_sh { d(&t.sg, 1)? } else { Vec::new() },
            sh_out: if has_sh { d(&t.sh_out, e)? } else { Vec::new() },
            skipped: self.skipped_experts(gpu)?,
        })
    }

    /// The first `cells` cells of the device KV cache, keys then values. Test-only readback (an extra submission).
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn kv_host(&self, gpu: &Gpu, cells: usize) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let l = &self.dev.shape.layer;
        let n = cells * l.n_kv_head * l.head_dim;
        Ok((
            gpu.download_f32(&self.dev.cache.kc, n)?,
            gpu.download_f32(&self.dev.cache.vc, n)?,
        ))
    }
}
