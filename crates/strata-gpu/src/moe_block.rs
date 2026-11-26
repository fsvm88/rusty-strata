//! The routed feed-forward of one MoE layer on the device, with the shared expert and no attention, norm or residual
//! (spec S19-R092, G6f-1): the block that qwen4exp and qwen35moe run between the hyper-connection read and write. The
//! CPU reference is `strata_engine::moe::moe_forward_with` (the router, the top-k, the routed SwiGLU sum, and the shared
//! expert scaled by its sigmoid gate, S04-R040).
//!
//! The input is a device buffer of `E` f32 (the hyper-connection read output, used as it is: no RMS norm). The output is
//! a device buffer of `E` f32: the routed sum plus `sigmoid(gate_inp . x) * shared`, with no residual added. The dispatch
//! sequence is the one of `MoeDev::push` (`moe_layer.rs`), with three differences: the input is read from the given
//! buffer instead of the arena's FFN input; the shared expert's gate, up and down matrices have their own kinds (the
//! up projection reads the activations quantised for its own kind, and the shared SwiGLU output is quantised for the
//! down kind); and the combine omits the residual ([`crate::Ops::moe_sum`]).
//!
//! F32 weight kinds are refused: the arena reads an f32 input in place (S19-R049) only for the FFN input it holds itself,
//! and this block reads the caller's buffer. Every kind here is an integer kind with its own activation type.
#![allow(
    clippy::unreachable,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use crate::delta::{act_in, quantise};
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::Graph;
use crate::kquant::device_form;
use crate::kquant::{ActKind, WeightKind};
use crate::layer::check_len;
use crate::moe_layer::check_kind;
use crate::ops::{ExpertDims, HadamardSite, Ops};
use crate::scratch::{Input, QuantPair, Scratch, ScratchDims};

/// Shape of one MoE feed-forward block (spec S19-R092). `ffn` is the routed expert width, `shared_ffn` the shared
/// expert width (0 for none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeBlockShape {
    /// Model width `E` (the input and output length).
    pub n_embd: usize,
    /// Experts (the router rows, the stack length).
    pub n_expert: usize,
    /// Experts per token (`k`, at most 16 and at most `n_expert`).
    pub n_used: usize,
    /// Routed expert width.
    pub ffn: usize,
    /// Shared expert width; 0 for none.
    pub shared_ffn: usize,
    /// Renormalise the selected weights (as `moe_forward_with`'s `norm`).
    pub norm: bool,
}

impl MoeBlockShape {
    /// Checks the shape against the ops' limits (S19-R013..R017).
    ///
    /// # Errors
    /// [`GpuError::Shape`] naming the first violated constraint.
    pub fn validate(&self) -> Result<(), GpuError> {
        let bad = |m: &str| Err(GpuError::Shape(format!("MoE block: {m}")));
        if self.n_embd == 0 || self.ffn == 0 || self.n_expert == 0 {
            return bad("model width, expert width and expert count must be positive");
        }
        if self.n_used == 0 || self.n_used > self.n_expert || self.n_used > 16 {
            return bad("n_used must be positive, at most n_expert, and at most 16");
        }
        if self.n_embd > 65535 || self.ffn > 65535 {
            return bad(
                "model and expert widths must be at most 65535 rows (one workgroup per row)",
            );
        }
        if self.shared_ffn > 65535 {
            return bad("shared expert width must be at most 65535");
        }
        if self.n_expert > 65535 {
            return bad("n_expert must be at most 65535 (a dispatch grid dimension)");
        }
        Ok(())
    }

    /// The arena sizes of this block (S19-R039): the FFN buffers hold `n_used` slots; no attention.
    pub(crate) fn scratch_dims(&self) -> ScratchDims {
        ScratchDims {
            e: self.n_embd,
            qdim: 0,
            kvdim: 0,
            hd: 0,
            nh: 0,
            mc: 0,
            ffn: self.n_used * self.ffn,
            down: self.n_used * self.n_embd,
            ne: self.n_expert,
            m: self.shared_ffn,
        }
    }
}

/// The weight kind of each projection (S19-R029): the routed gate, up and down stacks, and the shared gate, up and down
/// matrices, each with its own kind. The shared kinds are read only when the shape has a shared expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeBlockKinds {
    /// Routed expert gate stack.
    pub gate: WeightKind,
    /// Routed expert up stack.
    pub up: WeightKind,
    /// Routed expert down stack.
    pub down: WeightKind,
    /// Shared expert gate.
    pub sh_gate: WeightKind,
    /// Shared expert up.
    pub sh_up: WeightKind,
    /// Shared expert down.
    pub sh_down: WeightKind,
}

/// The shared expert's weights (raw GGUF bytes, `shared_ffn` x `E` for gate and up, `E` x `shared_ffn` for down).
#[derive(Clone, Copy)]
pub struct BlockShared<'a> {
    /// Gate logit vector `[E]` (f32).
    pub gate_inp: &'a [f32],
    /// Shared gate.
    pub gate: &'a [u8],
    /// Shared up.
    pub up: &'a [u8],
    /// Shared down.
    pub down: &'a [u8],
}

/// The weights of one MoE feed-forward block: the router (little-endian f32 bytes, `n_expert` x `E`), the expert stacks
/// (`n_expert` consecutive matrices in GGUF order: gate and up `ffn` x `E`, down `E` x `ffn`), and the optional shared
/// expert.
#[derive(Clone, Copy)]
pub struct MoeBlockWeights<'a> {
    /// Router `[n_expert][E]` as f32 bytes.
    pub router: &'a [u8],
    /// Routed gate stack.
    pub gate: &'a [u8],
    /// Routed up stack.
    pub up: &'a [u8],
    /// Routed down stack.
    pub down: &'a [u8],
    /// The shared expert, when the shape has one.
    pub shared: Option<BlockShared<'a>>,
}

/// Checks the shape, the kinds and every weight length (before any upload).
fn check_weights(
    s: &MoeBlockShape,
    kinds: &MoeBlockKinds,
    w: &MoeBlockWeights,
) -> Result<(), GpuError> {
    let (e, f, ne) = (s.n_embd, s.ffn, s.n_expert);
    for (name, kind) in [
        ("gate", kinds.gate),
        ("up", kinds.up),
        ("down", kinds.down),
        ("shared gate", kinds.sh_gate),
        ("shared up", kinds.sh_up),
        ("shared down", kinds.sh_down),
    ] {
        if kind == WeightKind::F32 {
            return Err(GpuError::Shape(format!(
                "MoE block: {name} is F32; the block takes the integer kinds only"
            )));
        }
    }
    check_len("router (f32 bytes)", w.router.len(), ne * e * 4)?;
    check_kind("gate stack", w.gate, f, e, ne, kinds.gate)?;
    check_kind("up stack", w.up, f, e, ne, kinds.up)?;
    check_kind("down stack", w.down, e, f, ne, kinds.down)?;
    match (s.shared_ffn, w.shared) {
        (0, None) => {}
        (0, Some(_)) => {
            return Err(GpuError::Shape(
                "shared weights given for a shape with shared_ffn = 0".into(),
            ));
        }
        (_, None) => {
            return Err(GpuError::Shape(
                "shape has a shared expert but no shared weights were given".into(),
            ));
        }
        (m, Some(sh)) => {
            check_len("shared gate_inp", sh.gate_inp.len(), e)?;
            check_kind("shared gate", sh.gate, m, e, 1, kinds.sh_gate)?;
            check_kind("shared up", sh.up, m, e, 1, kinds.sh_up)?;
            check_kind("shared down", sh.down, e, m, 1, kinds.sh_down)?;
        }
    }
    Ok(())
}

/// The arena of one MoE block (S19-R039): the same buffers as the layers' arena, sized for this block. Build it with
/// [`MoeBlockScratch::new`] and reuse it for every token of the block.
pub struct MoeBlockScratch {
    inner: Scratch,
}

impl MoeBlockScratch {
    /// Allocates the arena for `shape`.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape that does not validate; the errors of the arena's allocations otherwise.
    pub fn new(ops: &Ops, shape: &MoeBlockShape) -> Result<Self, GpuError> {
        shape.validate()?;
        Ok(Self {
            inner: Scratch::new(ops.gpu(), shape.scratch_dims())?,
        })
    }

    /// Bytes this arena holds on the device.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.inner.bytes()
    }
}

/// The scratch of a batched dense FFN chunk of up to `t` tokens (S19-R106, [`MoeBlock::push_chunk`]): one per model, shared by its layers.
pub struct FfnChunkScratch {
    t: usize,
    e: usize,
    f: usize,
    /// The normed FFN input rows `[t][E]`.
    pub(crate) cur: wgpu::Buffer,
    /// The FFN output rows `[t][E]`.
    pub(crate) out: wgpu::Buffer,
    xh: wgpu::Buffer,
    xq: QuantPair,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    act: wgpu::Buffer,
    ah: wgpu::Buffer,
    aq: QuantPair,
}

impl FfnChunkScratch {
    /// Scratch for chunks of at most `t` tokens (`1..=KQ_MAX_T`) of a dense FFN of width `f` at model width `e`.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a `t` outside the tiled kernels' limits; the errors of the allocations.
    pub fn new(ops: &Ops, e: usize, f: usize, t: usize) -> Result<Self, GpuError> {
        if t == 0 || t > crate::kquant::KQ_MAX_T as usize {
            return Err(GpuError::Shape(format!(
                "an FFN chunk of {t} tokens is outside 1..={}",
                crate::kquant::KQ_MAX_T
            )));
        }
        let gpu = ops.gpu();
        let b = |n: usize| ops.buf_zero(4 * n as u64);
        Ok(Self {
            t,
            e,
            f,
            cur: b(t * e)?,
            out: b(t * e)?,
            xh: b(t * e)?,
            xq: QuantPair::new_mult(gpu, e, t)?.0,
            gate: b(t * f)?,
            up: b(t * f)?,
            act: b(t * f)?,
            ah: b(t * f)?,
            aq: QuantPair::new_mult(gpu, f, t)?.0,
        })
    }
}

/// One MoE feed-forward block on the device (S19-R092): its weights, its selected experts and weights of the last token
/// (the routing readback), and its dispatches. Stateless across tokens: one graph per token.
pub struct MoeBlock {
    shape: MoeBlockShape,
    kinds: MoeBlockKinds,
    router: wgpu::Buffer,
    wgate: wgpu::Buffer,
    wup: wgpu::Buffer,
    wdown: wgpu::Buffer,
    shared: Option<SharedDev>,
    ids: wgpu::Buffer,
    wts: wgpu::Buffer,
    /// The Hadamard transforms of a folded dense FFN (the normed input of gate and up; the SwiGLU activation before down).
    hd: Option<FfnHd>,
}

/// The Hadamard sites of a dense FFN block and their scratch.
struct FfnHd {
    norm: HadamardSite,
    ffn: HadamardSite,
    /// The transformed input (`embd` values) and the transformed activation (`ffn` values).
    xh: wgpu::Buffer,
    ah: wgpu::Buffer,
}

struct SharedDev {
    gate_inp: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    down: wgpu::Buffer,
}

impl MoeBlock {
    /// Checks the shape, the kinds and the weight sizes (before any upload), uploads the weights, and allocates the
    /// selected experts and weights of the token.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape, kind or weight that does not fit (including an expert stack above the device's
    /// storage binding limit, and any F32 kind); the errors of the allocations otherwise.
    pub fn new(
        ops: &Ops,
        shape: MoeBlockShape,
        kinds: MoeBlockKinds,
        w: &MoeBlockWeights,
    ) -> Result<Self, GpuError> {
        shape.validate()?;
        check_weights(&shape, &kinds, w)?;
        let gpu = ops.gpu();
        // a PTQ1_0 stack runs as PQ2_0 (repacked once here, see `kquant::device_form`)
        let (e_cols, f_cols) = (shape.n_embd, shape.ffn);
        let (kg, bg) = device_form(kinds.gate, w.gate, e_cols);
        let (ku, bu) = device_form(kinds.up, w.up, e_cols);
        let (kd, bd) = device_form(kinds.down, w.down, f_cols);
        let shared_forms = w.shared.as_ref().map(|sh| {
            (
                device_form(kinds.sh_gate, sh.gate, e_cols),
                device_form(kinds.sh_up, sh.up, e_cols),
                device_form(kinds.sh_down, sh.down, shape.shared_ffn),
            )
        });
        let kinds = MoeBlockKinds {
            gate: kg,
            up: ku,
            down: kd,
            sh_gate: shared_forms.as_ref().map_or(kinds.sh_gate, |f| f.0.0),
            sh_up: shared_forms.as_ref().map_or(kinds.sh_up, |f| f.1.0),
            sh_down: shared_forms.as_ref().map_or(kinds.sh_down, |f| f.2.0),
        };
        for (name, bytes) in [
            ("gate stack", &bg[..]),
            ("up stack", &bu[..]),
            ("down stack", &bd[..]),
        ] {
            if bytes.len() as u64 > gpu.max_storage_binding() {
                return Err(GpuError::Shape(format!(
                    "{name} is {} bytes, above the device's storage binding limit {}",
                    bytes.len(),
                    gpu.max_storage_binding()
                )));
            }
        }
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let k = shape.n_used as u64;
        let (ids, wts) = (gpu.buffer(k * 4, usage)?, gpu.buffer(k * 4, usage)?);
        if shape.n_expert == 1 && shape.n_used == 1 && shape.norm {
            // the dense form's routing, fixed: expert 0 with weight 1.0 (`push` does not run the router for it)
            gpu.write(&ids, &0u32.to_le_bytes());
            gpu.write(&wts, &1.0f32.to_le_bytes());
        }
        Ok(Self {
            shape,
            kinds,
            router: gpu.upload(w.router),
            wgate: gpu.upload(&bg),
            wup: gpu.upload(&bu),
            wdown: gpu.upload(&bd),
            shared: w
                .shared
                .as_ref()
                .zip(shared_forms.as_ref())
                .map(|(sh, f)| SharedDev {
                    gate_inp: gpu.upload(&f32_bytes(sh.gate_inp)),
                    gate: gpu.upload(&f.0.1),
                    up: gpu.upload(&f.1.1),
                    down: gpu.upload(&f.2.1),
                }),
            ids,
            wts,
            hd: None,
        })
    }

    /// This block for a Hadamard-folded dense FFN (S17-R009): `norm` transforms the normed input that gate and up read, `ffn` the
    /// SwiGLU activation that down reads. The router (a stub of one expert) keeps the raw input.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a block that is not the dense form (one expert, no shared expert) or a site of the wrong width.
    pub fn with_hadamard(
        mut self,
        ops: &Ops,
        norm: &HadamardSite,
        ffn: &HadamardSite,
    ) -> Result<Self, GpuError> {
        let s = &self.shape;
        if s.n_expert != 1 || s.n_used != 1 || self.shared.is_some() {
            return Err(GpuError::Shape(
                "Hadamard-folded weights are supported on the dense FFN only".into(),
            ));
        }
        if norm.width() != s.n_embd || ffn.width() != s.ffn {
            return Err(GpuError::Shape(format!(
                "FFN Hadamard sites of widths {}/{}, want {}/{}",
                norm.width(),
                ffn.width(),
                s.n_embd,
                s.ffn
            )));
        }
        let (e, f) = (s.n_embd, s.ffn);
        self.hd = Some(FfnHd {
            norm: norm.clone(),
            ffn: ffn.clone(),
            xh: ops.buf_zero(e as u64 * 4)?,
            ah: ops.buf_zero(f as u64 * 4)?,
        });
        Ok(self)
    }

    /// Whether [`MoeBlock::push_chunk`] can run this block: the dense one-expert form with no shared expert.
    #[must_use]
    pub fn supports_chunk(&self) -> bool {
        let s = &self.shape;
        s.n_expert == 1 && s.n_used == 1 && self.shared.is_none()
    }

    /// Appends the dense FFN of `t` tokens to `g` through the tiled matvec kernels, which read each weight block once for the chunk
    /// (S19-R106, S19-R107): `input` is `t` rows of `E` normed values, `output` receives `t` rows of `E`; bit-identical per token to
    /// [`MoeBlock::push`] on that token. `sc` is the model's [`FfnChunkScratch`].
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a block that is not the dense form, a chunk above the scratch's size, or scratch of another shape.
    pub fn push_chunk(
        &self,
        ops: &Ops,
        g: &mut Graph,
        sc: &FfnChunkScratch,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        t: usize,
    ) -> Result<(), GpuError> {
        let s = &self.shape;
        if !self.supports_chunk() || t == 0 || t > sc.t || sc.e != s.n_embd || sc.f != s.ffn {
            return Err(GpuError::Shape(format!(
                "a dense FFN chunk of {t} tokens does not fit this block or its scratch"
            )));
        }
        let (e, f) = (s.n_embd, s.ffn);
        let kd = self.kinds;
        let xin = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.norm, input, &sc.xh, t as u32));
                &sc.xh
            }
            None => input,
        };
        quantise(ops, g, &sc.xq, xin, &[kd.gate.act(), kd.up.act()], t * e);
        for (kind, w, y) in [(kd.gate, &self.wgate, &sc.gate), (kd.up, &self.wup, &sc.up)] {
            let (qa, da) = act_in(&sc.xq, xin, kind.act());
            g.push(ops.matvec_kind_t(kind, w, qa, da, y, f as u32, e as u32, t as u32)?);
        }
        g.push(ops.silu_mul(&sc.gate, &sc.up, &sc.act, (t * f) as u32));
        let ain = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.ffn, &sc.act, &sc.ah, t as u32));
                &sc.ah
            }
            None => &sc.act,
        };
        quantise(ops, g, &sc.aq, ain, &[kd.down.act()], t * f);
        let (qa, da) = act_in(&sc.aq, ain, kd.down.act());
        g.push(ops.matvec_kind_t(
            kd.down,
            &self.wdown,
            qa,
            da,
            output,
            e as u32,
            f as u32,
            t as u32,
        )?);
        Ok(())
    }

    /// The shape this block was built for.
    #[must_use]
    pub fn shape(&self) -> &MoeBlockShape {
        &self.shape
    }

    /// Appends the block to `g`: `output = routed sum + sigmoid(gate_inp . input) * shared` for the `E` f32 values of
    /// `input` (read only, not normed). `input` and `output` must have `STORAGE` usage and `E` f32 values; `output` is
    /// written in full. The arena `scratch` is written; its contents after the call are the block's intermediates.
    pub fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        scratch: &MoeBlockScratch,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) {
        let sc = &scratch.inner;
        let s = &self.shape;
        let (e, f, k, ne, m) = (s.n_embd, s.ffn, s.n_used, s.n_expert, s.shared_ffn);
        let kd = self.kinds;
        // Activation quantisations of the input: one per kind that reads it (each type once).
        let mut h_types = vec![kd.gate.act(), kd.up.act()];
        if self.shared.is_some() {
            h_types.push(kd.sh_gate.act());
            h_types.push(kd.sh_up.act());
        }
        // a folded dense FFN: gate and up read the transformed normed input (the router stub keeps the raw one)
        let xin = match &self.hd {
            Some(h) => {
                g.push(ops.hadamard(&h.norm, input, &h.xh, 1));
                &h.xh
            }
            None => input,
        };
        sc.quantise(ops, g, Input::H2, &h_types, xin, e);
        // the dense form routes one token to its one expert with weight 1 (the softmax over one logit): the router matvec and the
        // route step would write the constants that `new` stored in `ids` and `wts`, and the stub's matvec alone cost 141 us a layer
        // on a single workgroup (9 ms a token on the 27B model)
        if !(ne == 1 && k == 1 && s.norm) {
            g.push(ops.matvec_f32(&self.router, input, &sc.logits, ne as u32, e as u32));
            g.push(ops.route(
                &sc.logits, &sc.probs, &self.ids, &self.wts, ne as u32, k as u32, s.norm,
            ));
        }
        let dims_gu = ExpertDims {
            rows: f as u32,
            cols: e as u32,
            slots: k as u32,
            per_slot: false,
        };
        let (qa_g, da_g) = sc.quant(Input::H2, kd.gate.act());
        let (qa_u, da_u) = sc.quant(Input::H2, kd.up.act());
        g.push(ops.expert_matvec_kind(
            kd.gate,
            &self.wgate,
            qa_g,
            da_g,
            &self.ids,
            &sc.gate,
            dims_gu,
        ));
        g.push(ops.expert_matvec_kind(kd.up, &self.wup, qa_u, da_u, &self.ids, &sc.up, dims_gu));
        // SwiGLU, quantised in the down kind's activation type (S19-R016, S19-R028).
        let (qa_act, da_act) = sc.quant(Input::Act, kd.down.act());
        match kd.down.act() {
            ActKind::F32 => {
                unreachable!("F32 down kinds are refused by MoeBlock::new")
            }
            _ if self.hd.is_some() => {
                // a folded dense FFN: the activation is transformed before it is quantised, so the fused SwiGLU-and-quantise
                // splits into the SwiGLU, the transform and the quantisation
                if let Some(h) = &self.hd {
                    g.push(ops.silu_mul(&sc.gate, &sc.up, &sc.act, (k * f) as u32));
                    g.push(ops.hadamard(&h.ffn, &sc.act, &h.ah, k as u32));
                    sc.quantise(ops, g, Input::Act, &[kd.down.act()], &h.ah, k * f);
                }
            }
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
        g.push(ops.expert_matvec_kind(
            kd.down,
            &self.wdown,
            qa_act,
            da_act,
            &self.ids,
            &sc.ffn_o,
            ExpertDims {
                rows: e as u32,
                cols: f as u32,
                slots: k as u32,
                per_slot: true,
            },
        ));
        if let Some(sh) = &self.shared {
            g.push(ops.matvec_f32(&sh.gate_inp, input, &sc.sg, 1, e as u32));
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
        g.push(ops.moe_sum(
            &sc.ffn_o,
            &self.wts,
            &sc.sh_out,
            &sc.sg,
            output,
            e as u32,
            k as u32,
            m != 0,
        ));
    }

    /// The selected experts (slot order) and their weights of the last token that ran this block. Test readback: one
    /// extra submission per buffer. The graph must have run.
    ///
    /// # Errors
    /// As [`Gpu::download`] and [`Gpu::download_f32`].
    pub fn selection(&self, gpu: &Gpu) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        let k = self.shape.n_used;
        let ids = gpu
            .download(&self.ids, (k * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        Ok((ids, gpu.download_f32(&self.wts, k)?))
    }
}
