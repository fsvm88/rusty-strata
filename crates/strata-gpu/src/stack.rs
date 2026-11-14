//! A device graph of N transformer layers, a final norm, an output head and a greedy argmax, run as one submission per
//! token (spec S19-R041..R043). The layers are dense (S19-R009) or MoE (S19-R018), each with its own KV cache and its own
//! weight kinds, and they share one arena (S19-R039). The host supplies the input embedding of each token (there is no
//! model loader yet, G3b) and reads back one small buffer: the token, its logit, and the routing of every MoE layer.
#![allow(
    clippy::expect_used,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use crate::attn::KvCache;
use crate::expert_residency::ExpertResidency;
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Copy, Graph, Step, Timer};
use crate::kquant::{ActKind, KQ_MAX_T, WeightKind};
use crate::layer::{DenseDev, LayerShape, LayerWeights, check_len, check_matrix, write_token};
use crate::moe_layer::{MoeDev, MoeLayerWeights, MoeShape};
use crate::ops::{EmbedKind, Ops, rope_table};
use crate::scratch::{Input, Scratch, ScratchDims};

/// Largest vocabulary: the head is one dispatch of one workgroup per 8 rows, at most 65535 workgroups (S19-R042).
pub const MAX_VOCAB: usize = 65535 * 8;

/// One layer of a stack.
pub enum StackLayer<'a> {
    /// A dense SwiGLU layer (S19-R009).
    Dense {
        /// The layer shape.
        shape: LayerShape,
        /// Its weights.
        w: LayerWeights<'a>,
    },
    /// An MoE layer (S19-R018).
    Moe {
        /// The layer shape (its `layer` part is the attention shape).
        shape: MoeShape,
        /// Its weights.
        w: MoeLayerWeights<'a>,
        /// Expert residency of this layer (ADR 0018): `None` holds every expert. Only the **last** layer of a prefix
        /// stack can be completed on the host ([`Stack::forward_prefix_with_host`]).
        residency: Option<ExpertResidency>,
    },
}

impl StackLayer<'_> {
    fn layer(&self) -> &LayerShape {
        match self {
            Self::Dense { shape, .. } => shape,
            Self::Moe { shape, .. } => &shape.layer,
        }
    }

    fn scratch_dims(&self) -> ScratchDims {
        match self {
            Self::Dense { shape, .. } => shape.scratch_dims(),
            Self::Moe { shape, .. } => shape.scratch_dims(),
        }
    }
}

/// The head: the final RMS norm gain, the output projection (`vocab` rows of `n_embd`, of `kind`, raw GGUF bytes).
pub struct Head<'a> {
    /// Weight kind of the projection (its activation type quantises the normed hidden state).
    pub kind: WeightKind,
    /// Vocabulary size (rows of the projection).
    pub vocab: usize,
    /// Final norm gain `[n_embd]`.
    pub norm: &'a [f32],
    /// Projection bytes, `vocab x n_embd` of `kind`.
    pub w: &'a [u8],
    /// RMS norm epsilon.
    pub eps: f32,
}

/// The token embedding table of a stack that gathers on the device (S19-R050): its kind, its raw bytes and vocabulary.
/// `tied` says the head reads the same table (S19-R051): the head then uses this buffer, and `Head::w` is ignored.
pub struct Embedding<'a> {
    /// Table type.
    pub kind: EmbedKind,
    /// Raw GGUF bytes, `vocab` rows of `n_embd` values of `kind`.
    pub table: &'a [u8],
    /// Rows.
    pub vocab: usize,
    /// The output head is this table.
    pub tied: bool,
}

/// The device side of [`Embedding`]: the table, the token id buffer the host writes each step, and the vocabulary.
struct EmbedDev {
    table: wgpu::Buffer,
    kind: EmbedKind,
    tok: wgpu::Buffer,
    vocab: usize,
    table_bytes: u64,
}

/// The result of one token: the greedy token, its logit, and the experts each MoE layer selected (slot order, layers
/// in order, dense layers skipped).
#[derive(Clone, Debug, PartialEq)]
pub struct TokenOut {
    /// The argmax token (the lowest index on equal logits).
    pub token: u32,
    /// Its logit.
    pub logit: f32,
    /// Per MoE layer: the selected expert ids.
    pub routes: Vec<Vec<u32>>,
}

/// The result of one token of a prefix stack (S19-R062): the residual of its last layer, and the experts each of its MoE
/// layers selected (slot order, layers in order, dense layers skipped).
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixOut {
    /// The residual after the last device layer `[n_embd]`.
    pub hidden: Vec<f32>,
    /// Per MoE layer: the selected expert ids.
    pub routes: Vec<Vec<u32>>,
    /// The expert-cache use of the last layer for this token; `None` without a residency on that layer or without a
    /// host path (S23-R012).
    pub expert: Option<ExpertUse>,
}

/// The expert-cache use of one MoE layer for one token (ADR 0018, S23-R012): how many routed experts the token selected
/// and how many of them were not resident, so the host completed them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertUse {
    /// Routed experts of the token (the layer's `n_used`).
    pub routed: usize,
    /// Routed experts the device skipped (not resident); each is computed on the host.
    pub missed: usize,
}

/// One traced buffer: a device copy of an arena buffer of one layer, and its byte count.
struct Tap {
    buf: wgpu::Buffer,
    bytes: usize,
}

/// Per-layer intermediates copied out during a traced token (test builds only, S19-R044). The MoE-only taps are `None`
/// for a dense layer.
struct StageBufs {
    h1: Tap,
    att: Tap,
    h2: Tap,
    act: Tap,
    q_raw: Tap,
    q_rot: Tap,
    att_o: Tap,
    x1: Tap,
    logits: Option<Tap>,
    probs: Option<Tap>,
    ffn_o: Option<Tap>,
    shared: Option<SharedTaps>,
    quants: [Option<QuantTap>; 6],
}

/// The device's quantisation of one activation input, read back for the trace (S19-R044): the quant and scale buffers
/// the consumer reads (`scratch.quant`), of `n` values in blocks of the kind's size.
struct QuantTap {
    kind: ActKind,
    q: Tap,
    d: Tap,
}

/// The shared-expert taps of a MoE layer with a shared expert (qwen2moe, S19-R017): the gate logit, the shared gate and
/// up outputs, the SwiGLU activation before its quantisation, and the shared output before the gate.
struct SharedTaps {
    sg: Tap,
    sh_g: Tap,
    sh_u: Tap,
    sh_act: Tap,
    sh_out: Tap,
}

/// One layer's traced values for the last token (see [`Stack::trace`]).
#[derive(Clone, Debug, Default)]
pub struct StackLayerTrace {
    /// Output residual of the layer `[n_embd]`.
    pub x_out: Vec<f32>,
    /// Attention input after RMS norm.
    pub h1: Vec<f32>,
    /// Query after the projection, before the per-head norm `[n_head * head_dim]`.
    pub q_raw: Vec<f32>,
    /// Query after rope `[n_head * head_dim]`.
    pub q_rot: Vec<f32>,
    /// Attention output before the output projection.
    pub att: Vec<f32>,
    /// Output projection `[n_embd]`.
    pub att_o: Vec<f32>,
    /// Residual after attention `[n_embd]`.
    pub x1: Vec<f32>,
    /// FFN input after RMS norm.
    pub h2: Vec<f32>,
    /// SwiGLU activation (`[ffn]` dense, `[slot][ffn]` MoE).
    pub act: Vec<f32>,
    /// Router logits `[n_expert]` (MoE; empty for a dense layer).
    pub logits: Vec<f32>,
    /// Router probabilities `[n_expert]` (MoE; empty for a dense layer).
    pub probs: Vec<f32>,
    /// Per-slot expert outputs before the weighted sum `[slot][n_embd]` (MoE; empty for a dense layer).
    pub ffn_o: Vec<f32>,
    /// Selected experts (MoE; empty for a dense layer).
    pub ids: Vec<u32>,
    /// Selected weights (MoE; empty for a dense layer).
    pub wts: Vec<f32>,
    /// Shared-expert gate logit `dot(gate_inp, h2)` (one value; empty without a shared expert).
    pub sg: Vec<f32>,
    /// Shared gate projection before the SwiGLU `[shared_ffn]` (empty without a shared expert).
    pub sh_g: Vec<f32>,
    /// Shared up projection `[shared_ffn]` (empty without a shared expert).
    pub sh_u: Vec<f32>,
    /// Shared SwiGLU activation before its quantisation `[shared_ffn]` (empty without a shared expert).
    pub sh_act: Vec<f32>,
    /// Shared expert output before the gate `[n_embd]` (empty without a shared expert).
    pub sh_out: Vec<f32>,
    /// The device's quantisation of the six quantised inputs, in the order attention input (`h1`), attention output
    /// (`att`), FFN input for the routed gate and up (`h2`), routed SwiGLU activation (`act`), FFN input for the shared
    /// gate (`h2 sh`; the shared up reads the same one when its activation type matches, S19-R102), shared SwiGLU
    /// activation (`sh act`, quantised for the shared down's kind). `None` for an f32 kind or a dense layer.
    pub quants: [Option<ActQuantTrace>; 6],
}

/// One device activation quantisation: its kind, the quant of every element and the scale of every block.
#[derive(Clone, Debug)]
pub struct ActQuantTrace {
    /// The activation type (`Q8_0` or `Q8K`).
    pub kind: ActKind,
    /// The quants, one per element.
    pub q: Vec<i8>,
    /// The scale of each block (`f16` rounded for `Q8_0`).
    pub d: Vec<f32>,
}

/// The traced values of the last token: per layer, the final normed hidden state, and the head's logits.
#[derive(Clone, Debug, Default)]
pub struct StackTrace {
    /// The embedding (the input of layer 0) `[n_embd]`.
    pub x_in: Vec<f32>,
    /// Per layer, in order.
    pub layers: Vec<StackLayerTrace>,
    /// The head's input (the final RMS norm of the last layer's output) `[n_embd]`.
    pub head_in: Vec<f32>,
    /// The logits `[vocab]`.
    pub logits: Vec<f32>,
}

/// Device bytes of a stack by category (exact, from the buffers each part allocated).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StackMemory {
    /// Raw GGUF bytes of every layer's weights, the head, and the f32 gains.
    pub weights: u64,
    /// Device KV caches of all layers (f32; the residency window when one is set, S07-R005).
    pub kv: u64,
    /// Host-visible KV history of all layers (S07-R005; 0 without a residency window).
    pub kv_host: u64,
    /// The shared arena (S19-R039).
    pub arena: u64,
    /// The per-layer outputs, expert ids and weights, the head's logits and the readback buffers.
    pub per_layer: u64,
}

enum Dev {
    /// Boxed (both variants): the device state is large, and the enum is held in a vector.
    Dense(Box<DenseDev>),
    Moe(Box<MoeDev>),
}

impl Dev {
    fn x_out(&self) -> &wgpu::Buffer {
        match self {
            Self::Dense(d) => &d.x_out,
            Self::Moe(d) => &d.x_out,
        }
    }

    fn cache(&self) -> &KvCache {
        match self {
            Self::Dense(d) => &d.cache,
            Self::Moe(d) => &d.cache,
        }
    }

    fn cache_mut(&mut self) -> &mut KvCache {
        match self {
            Self::Dense(d) => &mut d.cache,
            Self::Moe(d) => &mut d.cache,
        }
    }

    /// The windowed `pre` graph of this layer (S07-R005).
    fn push_windowed_pre(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        match self {
            Self::Dense(d) => d.push_windowed_pre(ops, g, sc),
            Self::Moe(d) => d.push_windowed_pre(ops, g, sc),
        }
    }

    /// The windowed `post` graph of this layer (S07-R005).
    fn push_windowed_post(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        match self {
            Self::Dense(d) => d.push_windowed_post(ops, g, sc),
            Self::Moe(d) => d.push_windowed_post(ops, g, sc),
        }
    }

    fn weight_bytes(&self) -> u64 {
        match self {
            Self::Dense(d) => d.weight_bytes,
            Self::Moe(d) => d.weight_bytes,
        }
    }

    fn push(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        match self {
            Self::Dense(d) => d.push(ops, g, sc),
            Self::Moe(d) => d.push(ops, g, sc),
        }
    }
}

/// The chunk (tiled prefill) graph of a stack (S19-R108): a fixed capacity of `t` tokens, the chunk arena, the
/// per-run buffers (the first position, the rope tables and the token ids) and the graph (the embedding gather and
/// every layer's chunk dispatches).
struct Chunk {
    t: usize,
    /// The chunk arena; the graph's bind groups keep its buffers alive (this handle is for the byte count).
    arena: Scratch,
    graph: Graph,
    run: wgpu::Buffer,
    cs: wgpu::Buffer,
    tok: wgpu::Buffer,
    x_last: wgpu::Buffer,
    /// Device bytes this graph added beyond its arena (the residual chain, the per-run buffers).
    extra: u64,
}

/// A device-resident stack of layers with its head (S19-R041..R043).
pub struct Stack {
    layers: Vec<(Dev, LayerShape, usize)>,
    dims: ScratchDims,
    scratch: Scratch,
    graph: Graph,
    timer: Option<Timer>,
    x_in: wgpu::Buffer,
    /// The head's weight kind and rows; `None` for a prefix stack (S19-R062), which reads back its residual instead.
    head: Option<(WeightKind, usize)>,
    /// The logits, when the stack has a head.
    logits: Option<wgpu::Buffer>,
    /// The embedding width of the layers (the residual of a prefix stack has this many values).
    n_embd: usize,
    out_bytes: u64,
    staging: wgpu::Buffer,
    tail: Vec<Copy>,
    traces: Vec<StageBufs>,
    route_words: Vec<usize>,
    weight_bytes: u64,
    pos: usize,
    max_ctx: usize,
    last_timed: Option<f64>,
    embed: Option<EmbedDev>,
    /// The chunk (tiled prefill) graph of S19-R108, built by [`Stack::build_chunk`].
    chunk: Option<Chunk>,
    /// A pending position rollback (S07-R005): `(old_pos, new_pos)`; a windowed stack truncates its host history.
    rollback: Option<(usize, usize)>,
    /// The residency window's per-layer `(pre, post)` graphs (S07-R005); empty without a window.
    windowed: Vec<(Graph, Graph)>,
    /// The streamed-attention pipelines, cloned for the windowed path.
    stream: Option<crate::ops::StreamPipelines>,
}

impl Stack {
    /// Checks the layers and the head, uploads the weights, and builds the one-token graph. With `trace` set, the graph
    /// also copies each layer's stage activations out for [`Stack::trace`] (test builds; this breaks the timing, so a
    /// traced stack is not timed).
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the layers do not share one attention shape, a layer or the head does not fit, or the
    /// vocabulary is past [`MAX_VOCAB`]; the allocation and validation errors of the constructor's scope (S19-R036).
    pub fn new(
        ops: &Ops,
        layers: &[StackLayer],
        head: &Head,
        trace: bool,
    ) -> Result<Self, GpuError> {
        Self::build(ops, layers, None, Some(head), trace, None)
    }

    /// As [`Stack::new`], with the token embedding gathered on the device (S19-R050, S19-R100): the input of each token
    /// is its id ([`Stack::forward_token`]), not a host vector.
    ///
    /// # Errors
    /// As [`Stack::new`], and [`GpuError::Unsupported`] for a tied F16/BF16 head (no device matvec, S19-R051).
    pub fn new_with_embedding(
        ops: &Ops,
        layers: &[StackLayer],
        embed: &Embedding,
        head: &Head,
        trace: bool,
    ) -> Result<Self, GpuError> {
        Self::build(ops, layers, Some(embed), Some(head), trace, None)
    }

    /// A prefix stack (S19-R062): the first layers of a model with the token embedding gathered on the device, and no
    /// head and no argmax. [`Stack::forward_prefix`] returns the residual of its last layer and its routes, in one
    /// submission. With `trace` set, the stage taps are built as for [`Stack::new`]; [`Stack::trace`] then returns the
    /// layers and the embedding, with empty head fields (test builds, the real-file bisect).
    ///
    /// # Errors
    /// As [`Stack::new`].
    pub fn new_prefix_with_embedding(
        ops: &Ops,
        layers: &[StackLayer],
        embed: &Embedding,
        trace: bool,
    ) -> Result<Self, GpuError> {
        Self::build(ops, layers, Some(embed), None, trace, None)
    }

    /// A residual-input prefix stack with a KV residency window (S07-R005), for the staged expert-cache executor.
    ///
    /// # Errors
    /// As [`Stack::new_host_prefix`].
    pub fn new_host_prefix_window(
        ops: &Ops,
        layers: &[StackLayer],
        trace: bool,
        window: usize,
    ) -> Result<Self, GpuError> {
        Self::build(ops, layers, None, None, trace, Some(window))
    }

    /// A whole-model stack with a KV residency window (S07-R005): the device keeps the newest `window` cells of each
    /// layer and the older cells in host-visible memory, so the device KV is `window` cells per layer instead of
    /// `max_ctx`. Attention reads both; the logits are the full cache's bit for bit.
    ///
    /// # Errors
    /// As [`Stack::new_with_embedding`].
    pub fn new_with_embedding_window(
        ops: &Ops,
        layers: &[StackLayer],
        embed: &Embedding,
        head: &Head,
        trace: bool,
        window: usize,
    ) -> Result<Self, GpuError> {
        Self::build(ops, layers, Some(embed), Some(head), trace, Some(window))
    }

    /// A prefix stack with a KV residency window (S07-R005).
    ///
    /// # Errors
    /// As [`Stack::new_prefix_with_embedding`].
    pub fn new_prefix_with_embedding_window(
        ops: &Ops,
        layers: &[StackLayer],
        embed: &Embedding,
        trace: bool,
        window: usize,
    ) -> Result<Self, GpuError> {
        Self::build(ops, layers, Some(embed), None, trace, Some(window))
    }

    /// A prefix stack over a host residual (ADR 0018 option (1)): no device embedding and no head, fed an activation by
    /// [`Self::forward_residual`]. Staging one of these per device layer lets the host complete a partial layer between
    /// them.
    ///
    /// # Errors
    /// As [`Stack::new`].
    pub fn new_host_prefix(
        ops: &Ops,
        layers: &[StackLayer],
        trace: bool,
    ) -> Result<Self, GpuError> {
        Self::build(ops, layers, None, None, trace, None)
    }

    /// A prefix stack over a host residual: the layers take an activation instead of a token id, and the result is the
    /// residual after their last layer.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for an input of the wrong width; [`GpuError::ContextFull`]; the device errors.
    pub fn forward_residual(&mut self, gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        Ok(self.forward_residual_with_host(gpu, x, None)?.hidden)
    }

    /// As [`Self::forward_residual`], completing this stack's **last** layer's non-resident experts on the host (ADR 0018
    /// slices 3-4): the merge happens before the residual is returned, so the next stack reads the corrected value.
    ///
    /// # Errors
    /// As [`Self::forward_residual`], plus the readback errors of the skip report, the routes and `h2`.
    pub fn forward_residual_with_host(
        &mut self,
        gpu: &Gpu,
        x: &[f32],
        host: Option<&strata_engine::moe::RoutedMoe<'_>>,
    ) -> Result<PrefixOut, GpuError> {
        gpu.check()?;
        if self.embed.is_some() || self.head.is_some() {
            return Err(GpuError::Unsupported(
                "a residual-input stack has neither a device embedding nor a head".into(),
            ));
        }
        let e = self.n_embd;
        if x.len() != e {
            return Err(GpuError::Shape(format!(
                "input has {} values, want {e}",
                x.len()
            )));
        }
        self.check_room()?;
        gpu.write(&self.x_in, &f32_bytes(x));
        let words = self.run_words(gpu)?;
        let mut hidden: Vec<f32> = words[..e].iter().map(|w| f32::from_bits(*w)).collect();
        // the routed experts of this layer, so a caller can count them (S08-R013)
        let mut routes = Vec::new();
        let mut at = e;
        for &k in &self.route_words {
            if k > 0 {
                routes.push(words[at..at + k].to_vec());
            }
            at += k;
        }
        let expert = match host {
            Some(host) => self.merge_last_layer(gpu, host, &mut hidden)?,
            None => None,
        };
        Ok(PrefixOut {
            hidden,
            routes,
            expert,
        })
    }

    /// Merges the last layer's non-resident experts into `hidden` (ADR 0018 slice 3). A no-op without a residency on that
    /// layer or when every routed expert is resident. Returns the layer's expert-cache use when it has a residency.
    fn merge_last_layer(
        &mut self,
        gpu: &Gpu,
        host: &strata_engine::moe::RoutedMoe<'_>,
        hidden: &mut [f32],
    ) -> Result<Option<ExpertUse>, GpuError> {
        let Some((Dev::Moe(dev), _, _)) = self.layers.last() else {
            return Ok(None);
        };
        if !dev.has_residency() {
            return Ok(None);
        }
        let skipped = dev.skipped(gpu)?;
        let usage = ExpertUse {
            routed: dev.shape.n_used,
            missed: skipped.len(),
        };
        if skipped.is_empty() {
            return Ok(Some(usage));
        }
        let (k, e) = (dev.shape.n_used, self.n_embd);
        let ids: Vec<u32> = gpu
            .download(&dev.ids, (k * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let wts: Vec<f32> = gpu
            .download(&dev.wts, (k * 4) as u64)?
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
            hidden,
            &mut |_, _| {},
        );
        Ok(Some(usage))
    }

    fn build(
        ops: &Ops,
        layers: &[StackLayer],
        embed: Option<&Embedding>,
        head: Option<&Head>,
        trace: bool,
        kv_window: Option<usize>,
    ) -> Result<Self, GpuError> {
        let gpu = ops.gpu();
        gpu.scoped("Stack::new", || {
            let first = layers
                .first()
                .ok_or_else(|| GpuError::Shape("a stack needs at least one layer".into()))?
                .layer();
            let mut dims = ScratchDims::default();
            for l in layers {
                let s = l.layer();
                let same = s.n_embd == first.n_embd
                    && s.n_head == first.n_head
                    && s.n_kv_head == first.n_kv_head
                    && s.head_dim == first.head_dim
                    && s.max_ctx == first.max_ctx
                    && s.eps == first.eps
                    && s.rope_base == first.rope_base;
                if !same {
                    return Err(GpuError::Shape(
                        "all layers must share one attention shape (n_embd, heads, head_dim, max_ctx, eps, rope_base)"
                            .into(),
                    ));
                }
                let d = l.scratch_dims();
                dims = ScratchDims {
                    e: d.e,
                    qdim: d.qdim,
                    kvdim: d.kvdim,
                    hd: d.hd,
                    nh: d.nh,
                    mc: d.mc,
                    ffn: dims.ffn.max(d.ffn),
                    down: dims.down.max(d.down),
                    ne: dims.ne.max(d.ne),
                    m: dims.m.max(d.m),
                };
            }
            let e = first.n_embd;
            // A headless stack without an embedding is the residual-input prefix mode of ADR 0018 option (1): it is fed an
            // activation by `forward_residual`, not a token id.
            if let Some(head) = head {
                if head.vocab == 0 || head.vocab > MAX_VOCAB {
                    return Err(GpuError::Shape(format!(
                        "vocabulary of {} rows is outside 1..={MAX_VOCAB}",
                        head.vocab
                    )));
                }
                if head.eps.is_nan() || head.eps <= 0.0 {
                    return Err(GpuError::Shape("head eps must be positive".into()));
                }
                check_len("head norm", head.norm.len(), e)?;
                let head_bytes: &[u8] = match embed {
                    Some(em) if em.tied => em.table,
                    _ => head.w,
                };
                check_matrix("head", head_bytes, head.vocab, e, head.kind)?;
                if let Some(em) = embed
                    && em.vocab != head.vocab
                {
                    return Err(GpuError::Shape(format!(
                        "head has {} rows, the embedding {}",
                        head.vocab, em.vocab
                    )));
                }
            }

            let usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST;
            let x_in = gpu.buffer((e * 4) as u64, usage)?;
            let mut g = Graph::new();
            let tied = embed.is_some_and(|em| em.tied) && head.is_some();
            let embed_dev = match embed {
                None => None,
                Some(em) => {
                    if em.vocab == 0 || em.vocab > MAX_VOCAB {
                        return Err(GpuError::Shape(format!(
                            "embedding vocabulary of {} rows is outside 1..={MAX_VOCAB}",
                            em.vocab
                        )));
                    }
                    let row = em.kind.row_bytes(e);
                    // a width below one quantisation block floors the row to 0, which an empty table would satisfy:
                    // every gather then reads block 0 for every token (a silently zero embedding), so refuse it
                    if row == 0 {
                        return Err(GpuError::Shape(format!(
                            "embedding width {e} is not a whole block of {:?}",
                            em.kind
                        )));
                    }
                    let Some(need) = em.vocab.checked_mul(row) else {
                        return Err(GpuError::Shape(format!(
                            "{} rows of {row} bytes overflow",
                            em.vocab
                        )));
                    };
                    if em.table.len() != need {
                        return Err(GpuError::Shape(format!(
                            "token embedding has {} bytes, want {need} ({} rows of {row})",
                            em.table.len(),
                            em.vocab
                        )));
                    }
                    if let Some(head) = head
                        && tied
                        && em.kind.head_kind() != Some(head.kind)
                    {
                        return Err(GpuError::Unsupported(format!(
                            "a tied head of {:?} weights has no device matvec (S19-R051); use an untied head",
                            em.kind
                        )));
                    }
                    let table = gpu.upload(em.table);
                    let tok = gpu.buffer(4, usage)?;
                    Some(EmbedDev {
                        table,
                        kind: em.kind,
                        tok,
                        vocab: em.vocab,
                        table_bytes: em.table.len() as u64,
                    })
                }
            };
            let mut cur = x_in.clone();
            let mut devs: Vec<(Dev, LayerShape, usize)> = Vec::with_capacity(layers.len());
            for l in layers {
                let (dev, k) = match l {
                    StackLayer::Dense { shape, w } => {
                        shape.validate()?;
                        (Dev::Dense(Box::new(DenseDev::new(gpu, *shape, w, cur.clone(), kv_window)?)), 0)
                    }
                    StackLayer::Moe {
                        shape,
                        w,
                        residency,
                    } => {
                        let dev = match residency {
                            Some(r) => {
                                // This builder puts one layer at a time into the stack; a table for several layers
                                // would have this layer read another layer's slot (or silently skip experts).
                                if r.n_layers() != 1 {
                                    return Err(GpuError::Unsupported(format!(
                                        "an expert residency for one stack layer must name one layer, not {}",
                                        r.n_layers()
                                    )));
                                }
                                Box::new(MoeDev::new_with_residency(
                                    gpu,
                                    *shape,
                                    w,
                                    cur.clone(),
                                    r,
                                    0, // the residency names one layer: this one
                                    kv_window,
                                )?)
                            }
                            None => Box::new(MoeDev::new(gpu, *shape, w, cur.clone(), kv_window)?),
                        };
                        (Dev::Moe(dev), shape.n_used)
                    }
                };
                cur = dev.x_out().clone();
                devs.push((dev, *l.layer(), k));
            }
            let scratch = Scratch::new(gpu, dims)?;
            let head_parts = match head {
                Some(h) => {
                    let head_norm = gpu.upload(&f32_bytes(h.norm));
                    let head_w = match &embed_dev {
                        Some(d) if tied => d.table.clone(),
                        _ => gpu.upload(h.w),
                    };
                    let logits = gpu.buffer((h.vocab * 4) as u64, usage)?;
                    Some((h, head_norm, head_w, logits))
                }
                None => None,
            };
            // `KvCache::new` clamps a window to `1..=max_ctx`, so a window at or above the context length is the
            // full-resident cache: taking the streamed path for it would make `record_cell` refuse every token
            let windowed = kv_window.is_some_and(|w| w < first.max_ctx);
            if windowed && trace {
                return Err(GpuError::Unsupported(
                    "a KV residency window has no per-token trace (S07-R005)".into(),
                ));
            }
            let mut windowed_graphs: Vec<(Graph, Graph)> = Vec::new();
            // the trace taps are copies of the shared scratch arena: each one must be submitted right after its own layer,
            // or every layer's taps would hold the last layer's activations
            let mut traces = Vec::new();
            if windowed {
                for (i, (dev, _, _)) in devs.iter().enumerate() {
                    let mut pre = Graph::new();
                    if i == 0 && let Some(em) = &embed_dev {
                        pre.push(ops.gather(&em.table, em.kind, &em.tok, &x_in, e as u32));
                    }
                    dev.push_windowed_pre(ops, &mut pre, &scratch);
                    let mut post = Graph::new();
                    dev.push_windowed_post(ops, &mut post, &scratch);
                    windowed_graphs.push((pre, post));
                }
            } else {
                if let Some(em) = &embed_dev {
                    g.push(ops.gather(&em.table, em.kind, &em.tok, &x_in, e as u32));
                }
                for (dev, shape, _) in &devs {
                    dev.push(ops, &mut g, &scratch);
                    if trace {
                        let (qdim, f) = (shape.n_head * shape.head_dim, shape.ffn);
                        let k_ffn = match dev {
                            Dev::Dense(_) => f,
                            Dev::Moe(d) => d.shape.n_used * f,
                        };
                        let mut tap = |src: &wgpu::Buffer, bytes: usize| -> Result<Tap, GpuError> {
                            let buf = gpu.buffer(bytes as u64, usage)?;
                            g.push_copy(Copy::new(src, 0, &buf, 0, bytes as u64));
                            Ok(Tap { buf, bytes })
                        };
                        let (ne, kk) = match dev {
                            Dev::Moe(d) => (Some(d.shape.n_expert), d.shape.n_used),
                            Dev::Dense(_) => (None, 0),
                        };
                        // (input, kind, values) of each tap, in the order of `StackLayerTrace::quants`
                        let qspec: [(Input, Option<ActKind>, usize); 6] = match dev {
                            Dev::Moe(d) => {
                                let kd = &d.kinds;
                                let sh = d.shape.shared_ffn;
                                [
                                    (Input::H1, Some(kd.attn.q.act()), e),
                                    (Input::Att, Some(kd.attn.o.act()), qdim),
                                    (Input::H2, Some(kd.gate.act()), e),
                                    (Input::Act, Some(kd.down.act()), k_ffn),
                                    (Input::H2, (sh != 0).then(|| kd.sh_gate.act()), e),
                                    (Input::Shared, (sh != 0).then(|| kd.sh_down.act()), sh),
                                ]
                            }
                            Dev::Dense(_) => [(Input::H1, None, 0); 6],
                        };
                        let mut quants: [Option<QuantTap>; 6] = Default::default();
                        for (slot, (input, kind, n)) in qspec.into_iter().enumerate() {
                            let Some(kind) = kind.filter(|k| *k != ActKind::F32) else {
                                continue;
                            };
                            let (qa, da) = scratch.quant(input, kind);
                            quants[slot] = Some(QuantTap {
                                kind,
                                q: tap(qa, n)?,
                                d: tap(da, n / kind.block() * 4)?,
                            });
                        }
                        let st = StageBufs {
                            quants,
                            h1: tap(&scratch.h1, e * 4)?,
                            att: tap(&scratch.att, qdim * 4)?,
                            h2: tap(&scratch.h2, e * 4)?,
                            act: tap(&scratch.act, k_ffn * 4)?,
                            q_raw: tap(&scratch.q_raw, qdim * 4)?,
                            q_rot: tap(&scratch.q_rot, qdim * 4)?,
                            att_o: tap(&scratch.att_o, e * 4)?,
                            x1: tap(&scratch.x1, e * 4)?,
                            logits: ne.map(|n| tap(&scratch.logits, n * 4)).transpose()?,
                            probs: ne.map(|n| tap(&scratch.probs, n * 4)).transpose()?,
                            ffn_o: ne.map(|_| tap(&scratch.ffn_o, kk * e * 4)).transpose()?,
                            shared: match dev {
                                Dev::Moe(d) if d.shape.shared_ffn != 0 => {
                                    let m = d.shape.shared_ffn;
                                    Some(SharedTaps {
                                        sg: tap(&scratch.sg, 4)?,
                                        sh_g: tap(&scratch.sh_g, m * 4)?,
                                        sh_u: tap(&scratch.sh_u, m * 4)?,
                                        sh_act: tap(&scratch.sh_act, m * 4)?,
                                        sh_out: tap(&scratch.sh_out, e * 4)?,
                                    })
                                }
                                _ => None,
                            },
                        };
                        traces.push(st);
                    }
                }
            }
            let route_words: Vec<usize> = devs.iter().map(|d| d.2).collect();
            // the readback words: the token, its logit and the ids (with a head), or the residual and the ids (S19-R062)
            let head_words = if head.is_some() { 2 } else { e };
            let total_words = head_words + route_words.iter().sum::<usize>();
            let out_bytes = (total_words * 4) as u64;
            let out = gpu.buffer(out_bytes, usage)?;
            let staging = gpu.staging(out_bytes);

            let last = devs.last().map(|d| d.0.x_out().clone()).unwrap_or_else(|| x_in.clone());
            let mut tail = Vec::new();
            if let Some((h, head_norm, head_w, logits)) = &head_parts {
                let hg: &mut Graph = if windowed {
                    &mut windowed_graphs.last_mut().expect("a windowed stack has layers").1
                } else {
                    &mut g
                };
                hg.push(ops.rmsnorm(&last, head_norm, &scratch.h2, e as u32, 1, h.eps));
                scratch.quantise(ops, hg, Input::Head, &[h.kind.act()], &scratch.h2, e);
                let (qa, da) = scratch.quant(Input::Head, h.kind.act());
                hg.push(ops.matvec_kind(
                    h.kind,
                    head_w,
                    qa,
                    da,
                    logits,
                    h.vocab as u32,
                    e as u32,
                ));
                hg.push(ops.argmax(logits, &out, h.vocab as u32));
            } else {
                // a prefix stack: the residual of its last layer is the first words of the readback (S19-R062)
                tail.push(Copy::new(&last, 0, &out, 0, (e * 4) as u64));
            }

            // The readback: each MoE layer's ids into its slot of `out`, then the whole of `out` into the staging buffer.
            let mut word = head_words;
            for (dev, _, k) in &devs {
                if let Dev::Moe(d) = dev {
                    tail.push(Copy::new(&d.ids, 0, &out, (word * 4) as u64, (k * 4) as u64));
                }
                word += k;
            }
            tail.push(Copy::new(&out, 0, &staging, 0, out_bytes));

            let weight_bytes = devs.iter().map(|d| d.0.weight_bytes()).sum::<u64>()
                + embed_dev.as_ref().map_or(0, |d| d.table_bytes)
                + head_parts.as_ref().map_or(0, |(h, _, _, _)| {
                    (if tied { 0 } else { h.w.len() as u64 }) + 4 * (h.norm.len() as u64)
                });
            let timer = Timer::new(gpu)?;
            Ok(Self {
                layers: devs,
                dims,
                scratch,
                graph: g,
                timer,
                x_in,
                head: head.map(|h| (h.kind, h.vocab)),
                logits: head_parts.map(|(_, _, _, logits)| logits),
                n_embd: e,
                out_bytes,
                staging,
                tail,
                traces,
                route_words,
                weight_bytes,
                pos: 0,
                max_ctx: first.max_ctx,
                last_timed: None,
                embed: embed_dev,
                chunk: None,
                rollback: None,
                windowed: windowed_graphs,
                stream: windowed.then(|| ops.stream_pipelines()),
            })
        })
    }

    /// Layers in the stack.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// Tokens processed so far (the next position).
    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Dispatches per token (layers, head and argmax), including the residency-window graphs.
    #[must_use]
    pub fn dispatches(&self) -> usize {
        let windowed: usize = self
            .windowed
            .iter()
            .map(|(pre, post)| pre.len() + post.len())
            .sum();
        windowed + self.graph.len()
    }

    /// Head kind and vocabulary size, for the caller's checks; `None` for a prefix stack (S19-R062).
    #[must_use]
    pub fn head(&self) -> Option<(WeightKind, usize)> {
        self.head
    }

    /// Device bytes by category (S19-R040). Exact: the buffers this stack allocated, and the weights as uploaded.
    #[must_use]
    pub fn memory(&self) -> StackMemory {
        let e = self.layers.first().map_or(0, |l| l.1.n_embd) as u64;
        let per_layer_outputs: u64 = self.layers.iter().map(|_| e * 4).sum();
        let routes: u64 = self
            .layers
            .iter()
            .map(|(_, _, k)| 2 * (*k as u64) * 4)
            .sum();
        let traces: u64 = self
            .traces
            .iter()
            .map(|t| {
                let taps = [
                    Some(&t.h1),
                    Some(&t.att),
                    Some(&t.h2),
                    Some(&t.act),
                    Some(&t.q_raw),
                    Some(&t.q_rot),
                    Some(&t.att_o),
                    Some(&t.x1),
                    t.logits.as_ref(),
                    t.probs.as_ref(),
                    t.ffn_o.as_ref(),
                ];
                let mut all: Vec<&Tap> = taps.iter().flatten().copied().collect();
                if let Some(sh) = &t.shared {
                    all.extend([&sh.sg, &sh.sh_g, &sh.sh_u, &sh.sh_act, &sh.sh_out]);
                }
                for q in t.quants.iter().flatten() {
                    all.extend([&q.q, &q.d]);
                }
                all.iter().map(|x| x.bytes as u64).sum::<u64>()
            })
            .sum();
        StackMemory {
            weights: self.weight_bytes,
            kv: self.kv_bytes(),
            kv_host: self.kv_host_bytes(),
            arena: self.scratch.bytes()
                + self.chunk.as_ref().map_or(0, |c| c.arena.bytes() + c.extra),
            per_layer: per_layer_outputs
                + routes
                + self.head.map_or(0, |(_, v)| (v * 4) as u64)
                + 2 * self.out_bytes
                + e * 4
                + traces,
        }
    }

    fn kv_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|(d, _, _)| d.cache().device_bytes())
            .sum()
    }

    /// The KV bytes the caches hold after `pos` tokens, as `(device, host, windowed)` (S23-R018 `kv_bytes`): the cells
    /// written to the device caches (f32 keys and values; a ring holds the newest `slots`), the host history of the
    /// windowed caches, and whether any cache is windowed. Arithmetic on the cache shapes: no readback, no sync.
    pub(crate) fn kv_written(&self, pos: usize) -> (u64, u64, bool) {
        self.layers
            .iter()
            .fold((0, 0, false), |(dev, host, win), (d, _, _)| {
                let c = d.cache();
                let per_cell = (2 * c.row() * 4) as u64;
                let windowed = c.windowed();
                let on_device = if windowed { pos.min(c.slots()) } else { pos };
                let on_host = if windowed { c.cells() } else { 0 };
                (
                    dev + on_device as u64 * per_cell,
                    host + on_host as u64 * per_cell,
                    win || windowed,
                )
            })
    }

    fn kv_host_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|(d, _, _)| d.cache().history_bytes())
            .sum()
    }

    /// Runs one token: writes the input embedding `x`, submits the graph and the readback copies once, and reads the
    /// token, its logit and the MoE routing back (one readback).
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a wrong input length or a full context (never wraps); [`GpuError::Map`],
    /// [`GpuError::DeviceLost`] or a stored validation error from the device.
    pub fn forward(&mut self, gpu: &Gpu, x: &[f32]) -> Result<TokenOut, GpuError> {
        gpu.check()?;
        if self.embed.is_some() {
            return Err(GpuError::Unsupported(
                "this stack embeds tokens on the device: use forward_token".into(),
            ));
        }
        let (_, s0, _) = self
            .layers
            .first()
            .ok_or_else(|| GpuError::Shape("a stack needs at least one layer".into()))?;
        let e = s0.n_embd;
        if x.len() != e {
            return Err(GpuError::Shape(format!(
                "input has {} values, want {e}",
                x.len()
            )));
        }
        self.check_room()?;
        gpu.write(&self.x_in, &f32_bytes(x));
        self.run(gpu)
    }

    /// Runs one token given its id (S19-R054): the id is written to the device, the gather, the layers, the head and the
    /// argmax run in one submission, and one readback returns the greedy token. Needs a stack built with
    /// [`Stack::new_with_embedding`].
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] without a device embedding; [`GpuError::Shape`] for a token id outside the vocabulary;
    /// [`GpuError::ContextFull`] when the cache is full (nothing is written); the device errors of [`Stack::forward`].
    pub fn forward_token(&mut self, gpu: &Gpu, token: u32) -> Result<TokenOut, GpuError> {
        gpu.check()?;
        if self.head.is_none() {
            return Err(GpuError::Unsupported(
                "a prefix stack has no head: use forward_prefix (S19-R062)".into(),
            ));
        }
        let Some(em) = &self.embed else {
            return Err(GpuError::Unsupported(
                "this stack takes host vectors: use forward, or build it with new_with_embedding"
                    .into(),
            ));
        };
        if token as usize >= em.vocab {
            return Err(GpuError::Shape(format!(
                "token {token} is outside the vocabulary of {} rows",
                em.vocab
            )));
        }
        self.check_room()?;
        gpu.write(&em.tok, &token.to_le_bytes());
        self.run(gpu)
    }

    /// Runs one token of a prefix stack (S19-R062) given its id: the gather, the layers, and one readback of the
    /// As [`Self::forward_prefix`], completing the **last** layer's non-resident experts on the host (ADR 0018 slice 3,
    /// option 2): the device prefix runs as usual, then the experts the last layer reports as missing are computed from
    /// its own `h2` (still in the shared arena) and its router weights, and added to the returned residual in router
    /// order. `host` is the last layer's routed set on the CPU.
    ///
    /// This is the engine-level merge: it costs four readbacks per token when something is missing, which is why only the
    /// last device layer can be split. Without a residency on that layer, or when every routed expert is resident, it is
    /// [`Self::forward_prefix`] plus one readback of an empty report.
    ///
    /// # Errors
    /// As [`Self::forward_prefix`], plus the readback errors.
    pub fn forward_prefix_with_host(
        &mut self,
        gpu: &Gpu,
        token: u32,
        host: Option<&strata_engine::moe::RoutedMoe<'_>>,
    ) -> Result<PrefixOut, GpuError> {
        let mut out = self.forward_prefix(gpu, token)?;
        let Some(host) = host else { return Ok(out) };
        let Some((Dev::Moe(dev), _, _)) = self.layers.last() else {
            return Ok(out);
        };
        if !dev.has_residency() {
            return Ok(out);
        }
        let skipped = dev.skipped(gpu)?;
        out.expert = Some(ExpertUse {
            routed: dev.shape.n_used,
            missed: skipped.len(),
        });
        if skipped.is_empty() {
            return Ok(out);
        }
        let (k, e) = (dev.shape.n_used, self.n_embd);
        let ids: Vec<u32> = gpu
            .download(&dev.ids, (k * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let wts: Vec<f32> = gpu
            .download(&dev.wts, (k * 4) as u64)?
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
            &mut out.hidden,
            &mut |_, _| {},
        );
        Ok(out)
    }

    /// residual of the last layer and of the routes. Needs a stack built with
    /// [`Stack::new_prefix_with_embedding`].
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] on a stack with a head; [`GpuError::Shape`] for a token id outside the vocabulary;
    /// [`GpuError::ContextFull`] when the cache is full (nothing is written); the device errors of [`Stack::forward`].
    pub fn forward_prefix(&mut self, gpu: &Gpu, token: u32) -> Result<PrefixOut, GpuError> {
        gpu.check()?;
        if self.head.is_some() {
            return Err(GpuError::Unsupported(
                "this stack has a head: use forward_token".into(),
            ));
        }
        let Some(em) = &self.embed else {
            return Err(GpuError::Unsupported(
                "a prefix stack takes token ids: build it with new_prefix_with_embedding".into(),
            ));
        };
        if token as usize >= em.vocab {
            return Err(GpuError::Shape(format!(
                "token {token} is outside the vocabulary of {} rows",
                em.vocab
            )));
        }
        self.check_room()?;
        gpu.write(&em.tok, &token.to_le_bytes());
        let words = self.run_words(gpu)?;
        let e = self.n_embd;
        let hidden: Vec<f32> = words[..e].iter().map(|w| f32::from_bits(*w)).collect();
        let mut routes = Vec::new();
        let mut at = e;
        for &k in &self.route_words {
            if k > 0 {
                routes.push(words[at..at + k].to_vec());
            }
            at += k;
        }
        Ok(PrefixOut {
            hidden,
            routes,
            expert: None,
        })
    }

    /// Feeds a chunk of tokens (S19-R106, and S19-R108 when the chunk graph is built): with the chunk graph, full
    /// `t`-token sub-chunks run through the tiled kernels (the weight bytes read once per chunk) and the remainder (when
    /// shorter than `t`) through the S19-R106 staged path; without it, the whole request is staged token by token.
    /// Nothing is read back either way: a caller that needs the last token's logits or residual calls
    /// `forward_token`/`forward_prefix` for it.
    ///
    /// Every token is checked before anything is written. A traced stack refuses (its taps are one token's).
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] without a device embedding or on a traced stack; [`GpuError::Shape`] for an empty
    /// chunk or an id outside the vocabulary; [`GpuError::ContextFull`] when the chunk does not fit (nothing is
    /// written); the device errors of the submission.
    pub fn prefill_tokens(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<(), GpuError> {
        self.prefill_checked(gpu, tokens, None)
    }

    /// As [`Stack::prefill_tokens`], for a prefix stack: returns the residual of every token's last layer
    /// (`tokens.len() * n_embd` values, in feeding order), copied out during the chunk's submissions and read once
    /// after them. The caller runs the rest of the model on the host, as the hybrid engine does (S19-R060).
    ///
    /// # Errors
    /// As [`Stack::prefill_tokens`], plus [`GpuError::Unsupported`] on a stack with a head, and the readback errors.
    pub fn prefill_prefix_host(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<Vec<f32>, GpuError> {
        if self.head.is_some() {
            return Err(GpuError::Unsupported(
                "a stack with a head has no host residual: use prefill_tokens".into(),
            ));
        }
        let e = self.n_embd;
        let staging = gpu.staging(4 * (e * tokens.len().max(1)) as u64);
        self.prefill_checked(gpu, tokens, Some(&staging))?;
        gpu.map_read_f32(&staging, e * tokens.len())
    }

    /// Builds the chunk (tiled prefill) graph (S19-R108) with a capacity of `t` tokens (`1` to `KQ_MAX_T`): a chunk
    /// arena, a chunk residual chain, the per-run buffers (the position, the rope tables and the token ids) and every
    /// layer's chunk dispatches. [`Stack::prefill_tokens`] and [`Stack::prefill_prefix_host`] then run their requests in
    /// sub-chunks of `t` through it (the tiled kernels read every weight block once per sub-chunk); a remainder shorter
    /// than `t` keeps the S19-R106 staged path. A traced stack or one without a device embedding refuses.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a capacity outside `1..=KQ_MAX_T`; [`GpuError::Unsupported`] for a traced stack or one
    /// without a device embedding; the allocation and validation errors of the graph's scope.
    pub fn build_chunk(&mut self, ops: &Ops, t: usize) -> Result<(), GpuError> {
        let gpu = ops.gpu();
        gpu.scoped("Stack::build_chunk", || {
            if t == 0 || t as u32 > KQ_MAX_T {
                return Err(GpuError::Shape(format!(
                    "a chunk capacity of {t} tokens is outside 1..={KQ_MAX_T}"
                )));
            }
            if !self.traces.is_empty() {
                return Err(GpuError::Unsupported(
                    "a traced stack has no chunk graph (its taps are one token's)".into(),
                ));
            }
            if self.layers.iter().any(|(d, _, _)| d.cache().windowed()) {
                return Err(GpuError::Unsupported(
                    "a KV residency window has no chunked prefill path (S07-R005): the window's ring slots are written \
                     per token, so the staged one-token path is used"
                        .into(),
                ));
            }
            let Some(em) = &self.embed else {
                return Err(GpuError::Unsupported(
                    "the chunk path gathers on the device: build the stack with new_with_embedding"
                        .into(),
                ));
            };
            let e = self.n_embd;
            let usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST;
            let scratch = Scratch::new_mult(gpu, self.dims, t)?;
            let run = gpu.uniform(&[0, 0, 0, 0]);
            // the rope tables live in the chunk arena (`Scratch::cs`, sized `t * head_dim` by the multiplier); this
            // handle is the per-run write target
            let cs = scratch.cs.clone();
            let tok = gpu.buffer((t * 4) as u64, usage)?;
            let from_embed = gpu.buffer((t * e * 4) as u64, usage)?;
            let extra = (t * e * 4) as u64 * (self.layers.len() as u64 + 1) + (t * 4) as u64 + 16;
            let mut graph = Graph::new();
            graph.push(ops.gather_t(&em.table, em.kind, &tok, &from_embed, e as u32, t as u32));
            let mut x_in = from_embed.clone();
            let mut x_last = from_embed.clone();
            for (dev, _, _) in &self.layers {
                let x_out = gpu.buffer((t * e * 4) as u64, usage)?;
                match dev {
                    Dev::Dense(d) => {
                        d.push_chunk(ops, &mut graph, &scratch, &x_in, &x_out, &run, t)?
                    }
                    Dev::Moe(d) => {
                        d.push_chunk(ops, &mut graph, &scratch, &x_in, &x_out, &run, t)?
                    }
                }
                x_in = x_out.clone();
                x_last = x_out;
            }
            self.chunk = Some(Chunk {
                t,
                arena: scratch,
                graph,
                run,
                cs,
                tok,
                x_last,
                extra,
            });
            Ok(())
        })
    }

    /// The chunk capacity, when the chunk graph is built (S19-R108).
    #[must_use]
    pub fn chunk_capacity(&self) -> Option<usize> {
        if self.layers.iter().any(|(d, _, _)| d.cache().windowed()) {
            return None;
        }
        self.chunk.as_ref().map(|c| c.t)
    }

    /// The shared body of the two chunked prefill entries: the checks, then [`Stack::prefill_run`].
    fn prefill_checked(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        out: Option<&wgpu::Buffer>,
    ) -> Result<(), GpuError> {
        gpu.check()?;
        if !self.traces.is_empty() {
            return Err(GpuError::Unsupported(
                "a traced stack has no chunked prefill (its taps are one token's)".into(),
            ));
        }
        let Some(em) = &self.embed else {
            return Err(GpuError::Unsupported(
                "this stack takes host vectors: use forward, or build it with new_with_embedding"
                    .into(),
            ));
        };
        if tokens.is_empty() {
            return Err(GpuError::Shape("cannot prefill an empty chunk".into()));
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(GpuError::ContextFull {
                pos: self.pos,
                max: self.max_ctx,
            });
        }
        for &t in tokens {
            if t as usize >= em.vocab {
                return Err(GpuError::Shape(format!(
                    "token {t} is outside the vocabulary of {} rows",
                    em.vocab
                )));
            }
        }
        // a rollback recorded since the last token rebuilds the residency window's ring before the prompt is read
        self.apply_rollback(gpu)?;
        self.prefill_run(gpu, tokens, out)
    }

    /// The body of the chunked prefill: full `t`-token sub-chunks through the chunk graph (S19-R108) when it is built,
    /// the rest with the staged S19-R106 path; one submission per sub-chunk. The caller has validated the tokens.
    fn prefill_run(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        out: Option<&wgpu::Buffer>,
    ) -> Result<(), GpuError> {
        if !self.windowed.is_empty() {
            // the windowed path is per token (the block stream): run each token's graphs and, for a prefix stack, copy
            // its residual into the caller's staging buffer (chunk-relative offsets)
            let e = self.n_embd;
            for (i, &t) in tokens.iter().enumerate() {
                if let Some(em) = &self.embed {
                    gpu.write(&em.tok, &t.to_le_bytes());
                }
                let words = self.run_words(gpu)?;
                if let Some(staging) = out {
                    let mut bytes = Vec::with_capacity(e * 4);
                    for w in &words[..e] {
                        bytes.extend_from_slice(&w.to_le_bytes());
                    }
                    gpu.write_at(staging, (i * e * 4) as u64, &bytes);
                }
            }
            return Ok(());
        }
        let e = self.n_embd;
        let mut done = 0usize;
        while done < tokens.len() {
            if let Some(ch) = self.chunk.as_ref()
                && tokens.len() - done >= ch.t
            {
                let pos0 = (self.pos + done) as u32;
                let (_, s0, _) = self
                    .layers
                    .first()
                    .ok_or_else(|| GpuError::Shape("a stack needs at least one layer".into()))?;
                let (hd, rope) = (s0.head_dim, s0.rope_base);
                let tok_bytes: Vec<u8> = tokens[done..done + ch.t]
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect();
                let mut cs_bytes = Vec::with_capacity(4 * hd * ch.t);
                for i in 0..ch.t {
                    cs_bytes.extend(f32_bytes(&rope_table(hd, pos0 + i as u32, rope)));
                }
                gpu.write(&ch.tok, &tok_bytes);
                gpu.write(&ch.cs, &cs_bytes);
                gpu.write(&ch.run, &pos0.to_le_bytes());
                let tail: Vec<Copy> = out
                    .map(|s| {
                        Copy::new(
                            &ch.x_last,
                            0,
                            s,
                            (done * e * 4) as u64,
                            (ch.t * e * 4) as u64,
                        )
                    })
                    .into_iter()
                    .collect();
                ch.graph.execute_copies(gpu, &tail)?;
                done += ch.t;
                continue;
            }
            self.prefill_staged(gpu, &tokens[done..], done, out)?;
            done = tokens.len();
        }
        self.pos += tokens.len();
        Ok(())
    }

    /// The S19-R106 staged path: one encoder with the one-token graph run once per token, the token's uniforms (its
    /// id, its position and its rope table) copied from staging buffers inside the submission, and (when `out` is
    /// given) the token's residual copied into it at `out_base + i * n_embd` f32. `done` is the token index of
    /// `tokens[0]` within the caller's request (its position is `self.pos + done + i`).
    fn prefill_staged(
        &self,
        gpu: &Gpu,
        tokens: &[u32],
        done: usize,
        out: Option<&wgpu::Buffer>,
    ) -> Result<(), GpuError> {
        let Some(em) = &self.embed else {
            return Err(GpuError::Unsupported(
                "this stack takes host vectors: use forward, or build it with new_with_embedding"
                    .into(),
            ));
        };
        let (_, s0, _) = self
            .layers
            .first()
            .ok_or_else(|| GpuError::Shape("a stack needs at least one layer".into()))?;
        let (hd, rope) = (s0.head_dim, s0.rope_base);
        let slots = self.layers.first().map_or(1, |(d, _, _)| d.cache().slots());
        let e = self.n_embd;
        let n = tokens.len();
        // the per-token uniforms, staged: the id (4 bytes), the token uniform (16) and the rope table (`hd` f32)
        let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let ids = gpu.buffer(4 * n as u64, usage)?;
        let toks = gpu.buffer(16 * n as u64, usage)?;
        let cs = gpu.buffer(4 * (hd * n) as u64, usage)?;
        let mut id_bytes = Vec::with_capacity(4 * n);
        let mut tok_bytes = Vec::with_capacity(16 * n);
        let mut cs_bytes = Vec::with_capacity(4 * hd * n);
        for (i, &t) in tokens.iter().enumerate() {
            let pos = (self.pos + done + i) as u32;
            id_bytes.extend(t.to_le_bytes());
            tok_bytes.extend(
                [pos, pos + 1, pos % slots as u32, 0]
                    .iter()
                    .flat_map(|w| w.to_le_bytes()),
            );
            cs_bytes.extend(f32_bytes(&rope_table(hd, pos, rope)));
        }
        gpu.write(&ids, &id_bytes);
        gpu.write(&toks, &tok_bytes);
        gpu.write(&cs, &cs_bytes);
        let (id_len, tok_len, cs_len) = (4u64, 16u64, 4 * hd as u64);
        let stream = self
            .layers
            .last()
            .map(|(d, _, _)| d.x_out().clone())
            .expect("layers is non-empty");
        let mut enc = gpu.encoder();
        for i in 0..n as u64 {
            enc.copy_buffer_to_buffer(&ids, i * id_len, &em.tok, 0, id_len);
            enc.copy_buffer_to_buffer(&toks, i * tok_len, &self.scratch.tok, 0, tok_len);
            enc.copy_buffer_to_buffer(&cs, i * cs_len, &self.scratch.cs, 0, cs_len);
            self.graph.record(&mut enc, None);
            if let Some(staging) = out {
                enc.copy_buffer_to_buffer(
                    &stream,
                    0,
                    staging,
                    (done * e * 4) as u64 + i * 4 * e as u64,
                    4 * e as u64,
                );
            }
        }
        gpu.submit(enc);
        Ok(())
    }

    /// Applies a recorded position rollback before the next token (S07-R005): a windowed cache drops its host history
    /// past the new position; the ring slots are never read for old cells (the host history is the source).
    fn apply_rollback(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let _ = gpu;
        if let Some((_old, new)) = self.rollback.take() {
            for (d, _, _) in &mut self.layers {
                d.cache_mut().truncate_history(new);
            }
        }
        Ok(())
    }

    /// Fails with [`GpuError::ContextFull`] when the next token has no cache cell (S19-R055).
    fn check_room(&self) -> Result<(), GpuError> {
        if self.pos >= self.max_ctx {
            return Err(GpuError::ContextFull {
                pos: self.pos,
                max: self.max_ctx,
            });
        }
        Ok(())
    }

    /// Starts a new sequence: the position goes back to 0. Cells beyond it are never read (attention reads cells
    /// `0..n_cells`, S19-R007), so the caches need no clearing.
    pub fn reset(&mut self) {
        self.pos = 0;
        // a windowed cache's host history must start over too (the ring is written per token and never read for old
        // cells, S07-R005)
        for (d, _, _) in &mut self.layers {
            d.cache_mut().truncate_history(0);
        }
        self.rollback = None;
    }

    /// Rolls the sequence back to `n` tokens (S19-R101): the position returns to `n`, so attention reads cells
    /// `0..n` again and the next tokens overwrite the cells from `n` on (each token writes its own cell). This is
    /// [`Stack::reset`] at `n = 0`; like a reset, the cells past the position are dead and need no clearing
    /// (S19-R007).
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `n` is past the current position (nothing is changed).
    pub fn truncate_to(&mut self, n: usize) -> Result<(), GpuError> {
        if n > self.pos {
            return Err(GpuError::Shape(format!(
                "truncate_to({n}) is past the current position of {}",
                self.pos
            )));
        }
        let old = self.pos;
        self.pos = n;
        self.rollback = Some((old, n));
        Ok(())
    }

    /// Sets the position to `n` after the caller has written the cells `0..n` (S19-R103, the slot restore): the host KV
    /// goes in through [`Stack::kv_upload`] first. The cells past `n` stay dead (S19-R007).
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `n` is past the cache capacity (nothing is changed).
    pub fn set_position(&mut self, n: usize) -> Result<(), GpuError> {
        let max = self.layers.first().map_or(0, |(_, s, _)| s.max_ctx);
        if n > max {
            return Err(GpuError::Shape(format!(
                "set_position({n}) is past the cache capacity of {max}"
            )));
        }
        // a windowed cache keeps the cells in a host history: a position past it would slice short on the next token
        for (dev, _, _) in &self.layers {
            let cache = dev.cache();
            if cache.windowed() && n > cache.cells() {
                return Err(GpuError::Shape(format!(
                    "set_position({n}) is past the {} uploaded cells",
                    cache.cells()
                )));
            }
        }
        let old = self.pos;
        self.pos = n;
        self.rollback = Some((old, n));
        Ok(())
    }

    /// Writes the first `cells` cells of layer `layer`'s KV cache from host values (S19-R103): `k` and `v` are
    /// `cells * n_kv_head * head_dim` f32 values, in the order [`Stack::kv_host`] returns them.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a layer index out of range, or a length that does not fit the layer.
    pub fn kv_upload(
        &mut self,
        gpu: &Gpu,
        layer: usize,
        cells: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), GpuError> {
        let len = self.layers.len();
        let (dev, s, _) = self
            .layers
            .get_mut(layer)
            .ok_or_else(|| GpuError::Shape(format!("layer {layer} of {len}")))?;
        let row = s.n_kv_head * s.head_dim;
        if cells > s.max_ctx {
            return Err(GpuError::Shape(format!(
                "kv_upload has {cells} cells, the cache holds {}",
                s.max_ctx
            )));
        }
        let n = cells * row;
        if k.len() != n || v.len() != n {
            return Err(GpuError::Shape(format!(
                "kv_upload has {}/{} values, want {n}",
                k.len(),
                v.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let c = dev.cache_mut();
        if !c.windowed() {
            gpu.write(&c.kc, &f32_bytes(k));
            gpu.write(&c.vc, &f32_bytes(v));
            return Ok(());
        }
        // the full history is the host Vec; the ring is only where the next token's own K/V is computed (and read back)
        c.set_history(k, v, cells);
        Ok(())
    }

    /// The device logits of the last token `[vocab]` (test readback: one extra submission, S19-R054).
    ///
    /// # Errors
    /// The readback errors of [`Gpu::download_f32`].
    pub fn logits_host(&self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        let (Some(logits), Some((_, vocab))) = (&self.logits, self.head) else {
            return Err(GpuError::Unsupported(
                "a prefix stack has no logits (S19-R062)".into(),
            ));
        };
        gpu.download_f32(logits, vocab)
    }

    /// One submission of the token at `self.pos` (the rope table and the token uniform are written first), then the
    /// readback words of the stack. Advances the position.
    fn run_words(&mut self, gpu: &Gpu) -> Result<Vec<u32>, GpuError> {
        self.apply_rollback(gpu)?;
        let (_, s0, _) = self
            .layers
            .first()
            .ok_or_else(|| GpuError::Shape("a stack needs at least one layer".into()))?;
        let (hd, rope) = (s0.head_dim, s0.rope_base);
        write_token(
            gpu,
            &self.scratch,
            self.pos,
            hd,
            rope,
            self.layers.first().map_or(1, |(d, _, _)| d.cache().slots()),
        );
        if self.windowed.is_empty() {
            self.graph.execute_copies(gpu, &self.tail)?;
        } else {
            // the residency window (S07-R005): one pre graph per layer, the streamed attention, one post graph per
            // layer; the layer graphs are taken out so the caches can be mutated in between, and put back at the end
            let graphs = std::mem::take(&mut self.windowed);
            let stream = self.stream.clone().ok_or_else(|| {
                GpuError::Unsupported("windowed stack without stream pipelines".into())
            })?;
            let res = (|| -> Result<(), GpuError> {
                for (i, (pre, post)) in graphs.iter().enumerate() {
                    pre.execute(gpu, None)?;
                    self.stream_layer(gpu, i, &stream)?;
                    post.execute(gpu, None)?;
                }
                Ok(())
            })();
            self.windowed = graphs;
            res?;
            // the readback copies (argmax/logits/residual, the MoE ids) run after the last layer
            self.graph.execute_copies(gpu, &self.tail)?;
        }
        let raw = gpu.map_read(&self.staging, self.out_bytes)?;
        let words: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        self.pos += 1;
        Ok(words)
    }

    /// The residency window's streamed attention for layer `i` (S07-R005): the token's new K/V cell is read back into
    /// the host history, then the history is uploaded in `slots`-cell blocks and scored; the softmax over all cells; then
    /// the value blocks (in increasing cell order) into the persistent accumulator; then the scale into `sc.att`.
    fn stream_layer(
        &mut self,
        gpu: &Gpu,
        i: usize,
        stream: &crate::ops::StreamPipelines,
    ) -> Result<(), GpuError> {
        let n = self.pos + 1;
        let Some((dev, shape, _)) = self.layers.get_mut(i) else {
            return Err(GpuError::Shape(format!(
                "layer {i} of {}",
                self.layers.len()
            )));
        };
        let (nh, nkv, hd, mc) = (shape.n_head, shape.n_kv_head, shape.head_dim, shape.max_ctx);
        let scale = 1.0 / (hd as f32).sqrt();
        let cache = dev.cache_mut();
        cache.record_cell(gpu, self.pos)?;
        let row = cache.row();
        let slots = cache.slots();
        let (Some(sk), Some(sv), Some(acc), Some(inv)) =
            (&cache.sk, &cache.sv, &cache.acc, &cache.inv)
        else {
            return Err(GpuError::Unsupported(
                "the streamed attention needs a windowed cache (S07-R005)".into(),
            ));
        };
        let hist_k = cache.history_k();
        let hist_v = cache.history_v();
        // scores, one block per submission (the upload must precede its kernel)
        let mut j0 = 0usize;
        while j0 < n {
            let block = (n - j0).min(slots);
            gpu.write(sk, &f32_bytes(&hist_k[j0 * row..(j0 + block) * row]));
            let p = gpu.uniform(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                mc as u32,
                scale.to_bits(),
                j0 as u32,
                block as u32,
                0,
            ]);
            let step = Step::new(
                gpu,
                &stream.score,
                &[
                    (0, &self.scratch.q_rot),
                    (1, sk),
                    (2, &self.scratch.sc),
                    (3, &p),
                ],
                [nh as u32, 1, 1],
            );
            let mut g = Graph::new();
            g.push(step);
            g.execute(gpu, None)?;
            j0 += block;
        }
        // the softmax over every cell
        let p = gpu.uniform(&[nh as u32, mc as u32, n as u32, 0]);
        let step = Step::new(
            gpu,
            &stream.softmax,
            &[(0, &self.scratch.sc), (1, inv), (2, &p)],
            [nh as u32, 1, 1],
        );
        let mut g = Graph::new();
        g.push(step);
        g.execute(gpu, None)?;
        // the value sum, block by block in increasing cell order (the first block starts the accumulator)
        let mut j0 = 0usize;
        while j0 < n {
            let block = (n - j0).min(slots);
            gpu.write(sv, &f32_bytes(&hist_v[j0 * row..(j0 + block) * row]));
            let p = gpu.uniform(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                mc as u32,
                j0 as u32,
                block as u32,
                0,
                0,
            ]);
            let step = Step::new(
                gpu,
                &stream.value,
                &[(0, &self.scratch.sc), (1, sv), (2, acc), (3, &p)],
                [nh as u32, 1, 1],
            );
            let mut g = Graph::new();
            g.push(step);
            g.execute(gpu, None)?;
            j0 += block;
        }
        // out = acc * inv (a fresh graph: the softmax's graph must not run again)
        let p = gpu.uniform(&[nh as u32, hd as u32, 0, 0]);
        let step = Step::new(
            gpu,
            &stream.scale,
            &[(0, acc), (1, inv), (2, &self.scratch.att), (3, &p)],
            [nh as u32, 1, 1],
        );
        let mut g = Graph::new();
        g.push(step);
        g.execute(gpu, None)?;
        Ok(())
    }

    fn run(&mut self, gpu: &Gpu) -> Result<TokenOut, GpuError> {
        let words = self.run_words(gpu)?;
        let mut routes = Vec::new();
        let mut at = 2usize;
        for &k in &self.route_words {
            if k > 0 {
                routes.push(words[at..at + k].to_vec());
            }
            at += k;
        }
        let logit = f32::from_bits(words[1]);
        // the argmax kernel cannot be trusted on a NaN row (WGSL comparisons are unspecified): a poisoned model is a
        // typed error, as on the CPU engine, not token 0
        if !logit.is_finite() {
            return Err(GpuError::NonFinite(format!("the max logit is {logit}")));
        }
        Ok(TokenOut {
            token: words[0],
            logit,
            routes,
        })
    }

    /// GPU time of the last token's graph (dispatches only) in nanoseconds, by re-running it with the same inputs (the
    /// same KV cells are written with the same values). `None` without timestamp queries, before the first token, on a
    /// traced stack, or on a windowed stack (its work lives in the per-layer graphs, which mutate the caches).
    ///
    /// # Errors
    /// As [`Graph::execute_timed`].
    pub fn time_last_token(&mut self, gpu: &Gpu) -> Result<Option<f64>, GpuError> {
        if !self.traces.is_empty() {
            return Ok(None);
        }
        // a windowed stack runs its real work in the per-layer pre/post graphs (the single graph holds only the
        // readback copies), and those mutate the KV caches: re-running it would not time the token, so refuse
        if !self.windowed.is_empty() {
            return Ok(None);
        }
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

    /// The most recent [`Stack::time_last_token`] result.
    #[must_use]
    pub fn last_timed_ns(&self) -> Option<f64> {
        self.last_timed
    }

    /// The traced values of the last token (test readback: one extra submission per buffer). Needs a stack built with
    /// `trace` set.
    ///
    /// # Errors
    /// The logits after every token of `tokens` on a **whole-model** stack (`K = N`, a head and a device embedding), one
    /// row per token (S19-R114's whole-model window): the device runs each token through its normal per-token path and
    /// the head's logits are read back per row. This is what lets a lookup draft be verified without a CPU tail; it
    /// costs one readback per token, which is why it is the window's fallback and not the prefill path.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] without a head or a device embedding; [`GpuError::TokenOutOfRange`] for an id outside the
    /// vocabulary; [`GpuError::ContextFull`] when the window does not fit; the device errors.
    pub fn window_tokens(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<Vec<f32>, GpuError> {
        let Some((_, vocab)) = self.head else {
            return Err(GpuError::Unsupported(
                "a whole-model window needs a head and a device embedding".into(),
            ));
        };
        let Some(em_vocab) = self.embed.as_ref().map(|e| e.vocab) else {
            return Err(GpuError::Unsupported(
                "a whole-model window needs a head and a device embedding".into(),
            ));
        };
        if tokens.is_empty() {
            return Err(GpuError::Shape("a window needs at least one token".into()));
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(GpuError::ContextFull {
                pos: self.pos,
                max: self.max_ctx,
            });
        }
        let mut rows = Vec::with_capacity(tokens.len() * vocab);
        for &t in tokens {
            if t as usize >= em_vocab {
                return Err(GpuError::Shape(format!(
                    "token {t} is outside the vocabulary of {em_vocab} rows"
                )));
            }
            let _ = self.forward_token(gpu, t)?;
            rows.extend(self.logits_host(gpu)?);
        }
        Ok(rows)
    }

    /// [`GpuError::Unsupported`] on an untraced stack; the readback errors otherwise.
    pub fn trace(&self, gpu: &Gpu) -> Result<StackTrace, GpuError> {
        if self.traces.is_empty() {
            return Err(GpuError::Unsupported(
                "the stack was built without trace".into(),
            ));
        }
        let mut layers: Vec<StackLayerTrace> = Vec::with_capacity(self.layers.len());
        for ((dev, s, k), st) in self.layers.iter().zip(&self.traces) {
            let e = s.n_embd;
            let (ids, wts) = match dev {
                Dev::Moe(d) => (
                    gpu.download(&d.ids, (k * 4) as u64)?
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c))
                        .collect(),
                    gpu.download_f32(&d.wts, *k)?,
                ),
                Dev::Dense(_) => (Vec::new(), Vec::new()),
            };
            let tap = |t: &Tap| gpu.download_f32(&t.buf, t.bytes / 4);
            let opt = |t: &Option<Tap>| t.as_ref().map_or(Ok(Vec::new()), tap);
            let mut quants: [Option<ActQuantTrace>; 6] = Default::default();
            for (slot, qt) in st.quants.iter().enumerate() {
                if let Some(qt) = qt {
                    quants[slot] = Some(ActQuantTrace {
                        kind: qt.kind,
                        q: gpu
                            .download(&qt.q.buf, qt.q.bytes as u64)?
                            .into_iter()
                            .map(|b| b as i8)
                            .collect(),
                        d: gpu.download_f32(&qt.d.buf, qt.d.bytes / 4)?,
                    });
                }
            }
            let (sg, sh_g, sh_u, sh_act, sh_out) = match &st.shared {
                Some(s) => (
                    tap(&s.sg)?,
                    tap(&s.sh_g)?,
                    tap(&s.sh_u)?,
                    tap(&s.sh_act)?,
                    tap(&s.sh_out)?,
                ),
                None => Default::default(),
            };
            layers.push(StackLayerTrace {
                sg,
                sh_g,
                sh_u,
                sh_act,
                sh_out,
                quants,
                x_out: gpu.download_f32(dev.x_out(), e)?,
                h1: tap(&st.h1)?,
                q_raw: tap(&st.q_raw)?,
                q_rot: tap(&st.q_rot)?,
                att: tap(&st.att)?,
                att_o: tap(&st.att_o)?,
                x1: tap(&st.x1)?,
                h2: tap(&st.h2)?,
                act: tap(&st.act)?,
                logits: opt(&st.logits)?,
                probs: opt(&st.probs)?,
                ffn_o: opt(&st.ffn_o)?,
                ids,
                wts,
            });
        }
        let e = self.layers.first().map_or(0, |l| l.1.n_embd);
        let (head_in, logits) = match (&self.logits, self.head) {
            (Some(logits), Some((_, vocab))) => (
                gpu.download_f32(&self.scratch.h2, e)?,
                gpu.download_f32(logits, vocab)?,
            ),
            _ => (Vec::new(), Vec::new()),
        };
        Ok(StackTrace {
            x_in: gpu.download_f32(&self.x_in, e)?,
            layers,
            head_in,
            logits,
        })
    }

    /// The first `cells` cells of layer `layer`'s KV cache, keys then values. Used by the tests and by the slot save
    /// of the dense engines (S19-R103).
    ///
    /// # Errors
    /// As [`Gpu::download_f32`]; `Shape` for a layer index out of range.
    pub fn kv_host(
        &self,
        gpu: &Gpu,
        layer: usize,
        cells: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let (dev, s, _) = self
            .layers
            .get(layer)
            .ok_or_else(|| GpuError::Shape(format!("layer {layer} of {}", self.layers.len())))?;
        let row = s.n_kv_head * s.head_dim;
        let c = dev.cache();
        if !c.windowed() {
            let n = cells * row;
            return Ok((gpu.download_f32(&c.kc, n)?, gpu.download_f32(&c.vc, n)?));
        }
        // the host Vec is the authoritative history
        let n = cells * row;
        if n > c.history_k().len() {
            return Err(GpuError::Shape(format!(
                "layer {layer} has {} cells, not {cells}",
                c.cells()
            )));
        }
        Ok((c.history_k()[..n].to_vec(), c.history_v()[..n].to_vec()))
    }
}
