//! `Hybrid4Engine`: a qwen4exp model split between the device and the CPU (spec S19-R094, G6f-3). The first `K` layers run
//! on the device ([`Layer4`], one graph submission per token); layers `K..N` and the output head run on the CPU through
//! the engine's split API (`embed`, `forward_layers`, `head`, `advance`, S19-R087), which is bit-identical to `forward`.
//!
//! Per token: the host `embed` (the token embedding, and layer 0's per-layer-embedding block) gives the `H * E` stream,
//! the stream is uploaded, and, when a device layer `1 <= p < K` holds the model's PLE block, the host's n-gram
//! embedding of the token is uploaded to it (S19-R097). The device layers `0..K` run in one submission and the stream
//! is read back, the CPU runs `K..N`, then the head, then `advance`. `K = 0` never touches the device. The head and the
//! embedding stay on the CPU for every `K`: the device has no head for qwen4exp, so `K` is at most `N` and `K = N` still
//! ends in the CPU head.
//!
//! The device layers own their state (conv history, recurrent state, KV cache); the CPU tail holds the sequence state of
//! its own layers only (the entries of layers `0..K` are empty placeholders). A device loss (`GpuError::DeviceLost`) is
//! replayed into a fresh CPU state of all `N` layers and the sequence goes on with `K = 0` (S19-R065, D9, D10).
//!
//! Test-only, like [`HybridEngine`](crate::HybridEngine): nothing is wired into the server or the CLI (S19-R058).
#![allow(
    clippy::expect_used,
    clippy::unreachable,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use strata_engine::attention::{KvCache, KvFormat, KvStore, KvUsage};
use strata_engine::deltanet::LinearState;
use strata_engine::model::{LayerState, ModelError};
use strata_engine::model4::{Hp4, Qwen4Exp, SeqState4};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::engine::{
    DEFAULT_VRAM_RESERVE, DeviceLoss, DevicePlacement, EngineError, EngineOptions, Placement,
    Split, place, slot_error,
};
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::Graph;
use crate::layer4::{Layer4, Layer4Error, MixerState, load_layer4, moe_shape, ple_on_device};
use crate::model::LoadError;
use crate::moe_block::MoeBlockScratch;
use crate::ops::Ops;
use crate::scratch::Scratch;

/// Device bytes of a qwen4exp device prefix (S19-R094): the sibling of [`crate::MemoryPlan`], with the delta-net and
/// attention state of the layers split out. The device has no embedding and no head in this plan (both stay on the CPU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan4 {
    /// Weight payloads of the device layers as uploaded (quantised bytes, and 4 bytes per value of the 16-bit tensors
    /// that are held as f32), with the upload padding.
    pub weights: u64,
    /// Attention KV caches of the device layers (f32, at the planned capacity).
    pub kv: u64,
    /// Delta-net state of the device layers: the conv history and the recurrent state.
    pub state: u64,
    /// The shared MoE arena (one per prefix, S19-R039).
    pub arena: u64,
    /// Per-layer intermediates, the stream and its readback buffers, and the routing buffers.
    pub per_layer: u64,
}

impl Plan4 {
    /// The total the device prefix will hold.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.kv + self.state + self.arena + self.per_layer
    }
}

/// Upload padding of a weight tensor (`Gpu::upload`: up to 3 bytes of rounding and 8 trailing bytes).
pub(crate) const UPLOAD_PAD: u64 = 12;
/// Parameter buffers created with a layer (the uniforms of the hyper-connection and attention blocks, 16 bytes each,
/// allowed at a generous 1 KiB per layer).
pub(crate) const UNIFORM_ALLOWANCE: u64 = 1024;
/// Parameter buffers of the PLE block (three norm uniforms, the gate and the conv, 16 bytes each).
const PLE_UNIFORM_ALLOWANCE: u64 = 256;

/// Bytes of the activation pair of one `n`-value input (`QuantPair::new`): Q8_0 and Q8_K values and their scales.
pub(crate) fn pair_bytes(n: u64) -> u64 {
    let n = n.max(4);
    2 * n + 4 * n.div_ceil(32) + 4 * n.div_ceil(256)
}

/// Whether `load_layer4` refuses layer `il` at `kv` cells: a sparse layer whose dense range is smaller than `kv` and
/// that carries no indexer tensors (S19-R110: with them the device selects the cells itself, so no capacity is
/// refused). Mirrors the refusals of `load_layer4` (S19-R093). A PLE block is no refusal: the device runs it on layers
/// `1..` (S19-R097), and the host runs layer 0's in `embed`.
fn refuses(set: &GgufSet, hp: &Hp4, il: usize, kv: usize) -> bool {
    let ratio = hp.ratios.get(il).copied().unwrap_or(0);
    match hp.index {
        Some((_, _, top_k)) if ratio > 0 => {
            kv > top_k + ratio - 1
                && set
                    .tensor_info(&format!("blk.{il}.indexer.q_proj.weight"))
                    .is_none()
        }
        _ => false,
    }
}

/// The leading layers the device can take at `kv` cells: the first refused layer ends the prefix (S19-R094).
fn device_limit(set: &GgufSet, hp: &Hp4, kv: usize) -> usize {
    (0..hp.n_layer)
        .find(|&il| refuses(set, hp, il, kv))
        .unwrap_or(hp.n_layer)
}

/// The device plan of the first `k` layers at `kv` cells (S19-R094). `k = 0` holds nothing. The weights are the tensor
/// payloads of each layer's `blk.<il>.` tensors, the PLE tensors of a layer that runs the block included (S19-R097; a
/// PLE tensor of layer 0 is read by the host and not counted). Every term is host arithmetic; the buffers of
/// [`build_device`] are the ones counted here.
fn plan_of(set: &GgufSet, hp: &Hp4, kv: usize, k: usize) -> Plan4 {
    let mut p = Plan4::default();
    if k == 0 {
        return p;
    }
    let (e, hc, r) = (hp.n_embd as u64, hp.hc as u64, hp.hc_rank as u64);
    let he = hc * e;
    let kused = hp.n_expert_used as u64;
    for il in 0..k {
        let prefix = format!("blk.{il}.");
        // the per-layer-embedding tensors (`blk.<il>.ple_*`) are uploaded only where the device runs the block
        let ple = ple_on_device(hp, il);
        for name in set
            .tensor_names()
            .filter(|n| n.starts_with(&prefix) && (ple || !n.starts_with(&format!("{prefix}ple_"))))
        {
            if let (Some(info), Ok(data)) = (set.tensor_info(name), set.tensor_data(name)) {
                // the hyper-connection matrices are held as f32 whatever the file stores (a Q8_0 or Q6_K `hc_*_down_inject` / `hc_*_up`
                // of the Qwen4-35B-A3B packing is dequantised at load, S04-R073): counting its file bytes undercounted the plan by
                // ~29 MiB per layer on that pack (measured: plan 11,705 MiB, card +12,370 MiB)
                let held_f32 = name.rsplit_once('.').is_some_and(|_| {
                    name.contains(".hc_")
                        && [
                            "_down.weight",
                            "_up.weight",
                            "_inject.weight",
                            "_down_inject.weight",
                        ]
                        .iter()
                        .any(|suf| name.ends_with(suf))
                });
                let bytes = match info.ty {
                    GgmlType::Bf16 | GgmlType::F16 => 4 * info.n_elements(),
                    _ if held_f32 => 4 * info.n_elements(),
                    _ => data.len() as u64,
                };
                p.weights += bytes + UPLOAD_PAD;
            }
        }
        // two hyper-connection reads (xn and gate: he each; xr: max(he, r); lo: r), the four stream buffers, the
        // inject buffers, the MoE ids and weights, and the uniforms
        p.per_layer += 2 * 4 * (2 * he + he.max(r) + r)
            + 4 * 4 * e
            + 2 * 4 * hc
            + 2 * 4 * kused
            + UNIFORM_ALLOWANCE;
        if ple {
            // the block's history (`(kern-1) * dil` columns of `H*E`) is state; its input, the stream-sized products and
            // the norm and gate scratch are per-layer intermediates (f32 each)
            let ph = hp.ple.as_ref().expect("ple_on_device implies a PLE block");
            let (kern, dil) = (ph.conv_kernel as u64, ph.ngram as u64);
            let dh = he;
            p.state += 4 * (kern - 1) * dil * dh;
            // emb, xr and value (E each), key, key_n, query_n, gated, gated_n, conv_out (H*E each), gates (H)
            p.per_layer += 4 * (3 * e + 6 * dh + hc) + PLE_UNIFORM_ALLOWANCE;
        }
        if hp.recurrent[il] {
            let sh = hp.linear;
            let (cd, vd, nv) = (
                sh.conv_dim() as u64,
                sh.value_dim() as u64,
                sh.n_v_heads as u64,
            );
            let hd = sh.head_dim as u64;
            let kern = sh.conv_kernel as u64;
            p.state += 4 * ((kern - 1) * cd + nv * hd * hd);
            p.per_layer += pair_bytes(e) + pair_bytes(vd) + 4 * (e + 2 * cd + 3 * vd + 4 * nv);
        } else {
            let (nh, nkv, hd) = (hp.n_head as u64, hp.n_head_kv as u64, hp.head_dim as u64);
            let (qdim, kvdim, kv) = (nh * hd, nkv * hd, kv as u64);
            // KV cache: keys and values, f32, at the planned capacity
            p.kv += 2 * 4 * kv * kvdim;
            // per-token vectors: rope table, query (2 * qdim with the gate), key, value, and the normed and rotated
            // query, key and gate; the score scratch of `nh` heads by `kv` cells
            p.per_layer += pair_bytes(e)
                + pair_bytes(qdim)
                + 4 * (hp.n_rot as u64 + 7 * qdim + 3 * kvdim + nh * kv);
            // a sparse layer that carries its indexer tensors builds a `QsaDev` too (S19-R110): its own activation
            // pair, the per-cell key cache, the pooled blocks and the per-token scratch. Not counting them let a
            // `Refuse`/`Layers(k)` plan pass `resolve` and then fail the build with `OutOfMemory`.
            let ratio = hp.ratios.get(il).copied().unwrap_or(0);
            if ratio > 0
                && let Some((ixh, ixd, _)) = hp.index
                && set
                    .tensor_info(&format!("{prefix}indexer.q_proj.weight"))
                    .is_some()
            {
                let (ixh, ixd, ratio) = (ixh as u64, ixd as u64, ratio as u64);
                let blocks = (kv / ratio).max(1);
                p.per_layer += pair_bytes(e)
                    + 4 * (e
                        + kv * ixd
                        + blocks * ixd
                        + 2 * blocks
                        + ixd
                        + 3 * ixh * ixd
                        + 2 * hp.n_rot as u64)
                    + 16; // the indexer's token uniform
            }
        }
    }
    p.arena = Scratch::planned_bytes(moe_shape(hp).scratch_dims());
    p.per_layer += 2 * 4 * he; // the stream and its staging buffer
    p
}

/// Maps a layer build error: device errors keep their type (so an out-of-memory build is retried under `Auto`, D12);
/// the refusals name the tensor or the layer.
pub(crate) fn map_layer(e: Layer4Error) -> EngineError {
    match e {
        Layer4Error::Gpu(g) => EngineError::from(g),
        Layer4Error::Unsupported(m) => EngineError::Load(LoadError::Unsupported(m)),
        Layer4Error::Tensor(m) | Layer4Error::Format(m) => EngineError::Load(LoadError::Gguf(m)),
    }
}

/// The device side of an engine with `K > 0`: the operations (pipelines, one per engine), the layers, the shared MoE
/// arena, the stream buffer the layers update in place, and its readback buffer.
struct Device4<'a> {
    ops: Ops<'a>,
    layers: Vec<Layer4>,
    scratch: MoeBlockScratch,
    stream: wgpu::Buffer,
    staging: wgpu::Buffer,
}

/// Builds the device layers `0..k` at `kv` cells, then the stream buffers (S19-R094).
fn build_device<'a>(
    gpu: &'a Gpu,
    set: &GgufSet,
    model: &Qwen4Exp<'_>,
    kv: usize,
    k: usize,
) -> Result<Device4<'a>, EngineError> {
    let ops = Ops::new(gpu);
    let mut layers = Vec::with_capacity(k);
    for il in 0..k {
        layers.push(load_layer4(&ops, set, model, il, kv).map_err(map_layer)?);
    }
    let scratch = Layer4::scratch(&ops, &model.hp).map_err(map_layer)?;
    let bytes = 4 * (model.hp.hc * model.hp.n_embd) as u64;
    let stream = ops.buf_zero(bytes)?;
    let staging = gpu.staging(bytes);
    // a buffer the device could not hold became a 4-byte stand-in (`storage_zeroed`); fail the load, not a later call
    if let Some(e) = gpu.take_pending_error() {
        return Err(EngineError::from(e));
    }
    Ok(Device4 {
        ops,
        layers,
        scratch,
        stream,
        staging,
    })
}

/// The CPU sequence state for layers `K..N`: a fresh state of all `N` layers, with the entries of layers `0..K` replaced
/// by empty placeholders (no KV rows, no conv or recurrent state; the device holds those). PLE history and position are
/// kept (the embedding and layer 0's block run on the CPU).
fn fresh_tail(model: &Qwen4Exp<'_>, k: usize) -> SeqState4 {
    let mut st = model.new_state();
    for l in st.layers.iter_mut().take(k) {
        *l = LayerState::Attn(KvCache::new(KvFormat::F32));
    }
    st
}

/// What a load chose and what it holds (S19-R094): the engine's [`Placement`] and the plan of the chosen `K`.
/// A qwen4exp model split between the device (layers `0..K`) and the CPU (layers `K..N` and the head), with greedy
/// decoding. Test-only (S19-R058).
pub struct Hybrid4Engine<'a> {
    /// The weights (shared through an `Arc` so the MTP drafter can borrow them while the engine is stepped, S19-R116).
    model: std::sync::Arc<Qwen4Exp<'a>>,
    /// The GGUF set, for its model id (slot files, S19-R104).
    set: &'a GgufSet,
    tail: SeqState4,
    device: Option<Device4<'a>>,
    n: usize,
    k: usize,
    vocab: usize,
    kv_capacity: usize,
    n_stream: usize,
    pos: usize,
    plan: Plan4,
    failed: bool,
    /// The tokens of this sequence, in order, after each successful step (its length is `pos`).
    history: Vec<u32>,
    placement: Placement,
    device_lost: Option<DeviceLoss>,
    /// Nanoseconds the per-token path spent in `[embed, device layers, CPU layers, head]` since the last
    /// [`Hybrid4Engine::take_phase_secs`] (S23-R010); read-only profiling, no numeric effect.
    phase_ns: [u64; 4],
}

impl<'a> Hybrid4Engine<'a> {
    /// The device plan of the first `k` layers of `set` at `kv` cells, without loading anything onto the device
    /// (S19-R094). `k` must be at most the layer count.
    ///
    /// # Errors
    /// [`EngineError::Load`] when the engine cannot read the file.
    pub fn plan_prefix(set: &GgufSet, kv: usize, k: usize) -> Result<Plan4, EngineError> {
        let model = Qwen4Exp::load(set).map_err(|e| EngineError::Load(LoadError::Model(e)))?;
        Ok(plan_of(set, &model.hp, kv, k))
    }

    /// Loads `set` with `split` device layers (S19-R094). The free memory is read from the device with the default
    /// reserve (D11); see [`Hybrid4Engine::load_with`].
    ///
    /// # Errors
    /// [`EngineError::Load`], [`EngineError::WouldExceedBudget`], [`EngineError::SplitOutOfRange`], or a device error.
    pub fn load(
        gpu: &'a Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
    ) -> Result<Self, EngineError> {
        Self::load_with(gpu, set, opts, split, gpu, DEFAULT_VRAM_RESERVE)
    }

    /// As [`Hybrid4Engine::load`], with the device placement given (S19-R063, D12): `probe` supplies the free memory and
    /// the test seam, and `reserve` is kept free from the `Auto` limit. Under [`Split::Auto`] the limit is
    /// `min(budget, free - reserve)`, and a device build that fails with `OutOfMemory` is retried with `K - 1` down to 0.
    ///
    /// # Errors
    /// [`EngineError::Load`] (a refused context, a layer the device cannot take, a model the loader refuses),
    /// [`EngineError::WouldExceedBudget`], [`EngineError::SplitOutOfRange`], or a device error. The refusals come before
    /// any device buffer exists.
    pub fn load_with(
        gpu: &'a Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        probe: &dyn DevicePlacement,
        reserve: u64,
    ) -> Result<Self, EngineError> {
        let model = Qwen4Exp::load(set).map_err(|e| EngineError::Load(LoadError::Model(e)))?;
        let hp = &model.hp;
        let (n, kv) = (hp.n_layer, opts.kv_capacity);
        if kv == 0 || kv > hp.dense_limit {
            return Err(EngineError::Load(LoadError::Model(
                ModelError::Unsupported(format!(
                    "a KV capacity of {kv} cells is outside the dense range 1..={} of the model (S19-R094)",
                    hp.dense_limit
                )),
            )));
        }
        let k_max = device_limit(set, hp, kv);
        let placed = place(
            n,
            k_max,
            kv,
            opts.budget,
            split,
            probe,
            reserve,
            |k| plan_of(set, hp, kv, k).total(),
            |k| build_device(gpu, set, &model, kv, k),
        )?;
        let (k, device, placement) = (placed.k, placed.device, placed.placement);
        let plan = plan_of(set, hp, kv, k);
        let tail = fresh_tail(&model, k);
        Ok(Self {
            tail,
            set,
            device,
            n,
            k,
            vocab: hp.n_vocab,
            kv_capacity: kv,
            n_stream: hp.hc * hp.n_embd,
            pos: 0,
            plan,
            failed: false,
            history: Vec::with_capacity(kv),
            placement,
            device_lost: None,
            phase_ns: [0; 4],
            model: std::sync::Arc::new(model),
        })
    }

    /// Vocabulary size.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// A handle on the weights, for a draft head that borrows them while the engine is stepped (S19-R116).
    #[must_use]
    pub fn model_arc(&self) -> std::sync::Arc<Qwen4Exp<'a>> {
        std::sync::Arc::clone(&self.model)
    }

    /// Layers of the model (`N`).
    #[must_use]
    pub fn layers(&self) -> usize {
        self.n
    }

    /// Layers on the device (`K`); `0` after a device loss (D10).
    #[must_use]
    pub fn split_k(&self) -> usize {
        self.k
    }

    /// What the load chose: `K`, the free memory read, the limit, the reserve and the retries (S19-R063).
    #[must_use]
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// The device loss this engine handled (S19-R065), or `None`. Kept across [`Hybrid4Engine::reset`].
    #[must_use]
    pub fn device_lost(&self) -> Option<&DeviceLoss> {
        self.device_lost.as_ref()
    }

    /// The device plan of this split (S19-R094); zero when `K = 0`.
    #[must_use]
    pub fn device_plan(&self) -> Plan4 {
        self.plan
    }

    /// Heap bytes of the CPU sequence state (the layers `K..N` and the PLE history). Layers `0..K` hold no rows.
    #[must_use]
    pub fn tail_bytes(&self) -> usize {
        self.tail.bytes()
    }

    /// Tokens processed since the last [`Hybrid4Engine::reset`] (the next position).
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`). The device half is the attention caches of
    /// the device layers (the written cells, f32, the indexer keys included; a delta-net layer holds none), `None` when
    /// there is no device (`K = 0`, or after a device loss). The host half is the CPU layers' attention KV, present when a
    /// CPU layer exists (`K < N`) or the device is gone; it is 0 when those layers are all delta-net. Arithmetic on the
    /// position and the shapes: no readback, no sync.
    #[must_use]
    pub fn kv_usage(&self) -> KvUsage {
        let device = self
            .device
            .as_ref()
            .map(|d| d.layers.iter().map(|l| l.kv_written(self.pos)).sum::<u64>());
        let host = (self.device.is_none() || self.k < self.n).then(|| self.tail.kv_bytes() as u64);
        KvUsage { device, host }
    }

    /// The tokens of this sequence, in order.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Whether an earlier error left the sequence failed (D7): only [`Hybrid4Engine::reset`] or a restored slot
    /// clears it, and a call that needs the state must not use it (S19-R105).
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Starts a new sequence (S19-R094): both sides go back to position 0. The device layers zero their conv history,
    /// recurrent state and KV rows ([`Layer4::reset`]), and the CPU state is fresh.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.failed = false;
        self.history.clear();
        if let Some(d) = &self.device {
            for l in &d.layers {
                l.reset(&d.ops);
            }
        }
        self.tail = fresh_tail(&self.model, self.k);
    }

    /// The session as a `qwen4exp` slot file (S19-R104): the ids, the logits the caller passes, and the state at the
    /// current position. The device layers' mixer state is read back and encoded with the CPU engine's own kind
    /// ([`Slot::encode_qwen4`]), so a CPU engine can restore it and vice versa. The PLE history comes from the device
    /// layer that runs the block, when one does; the tail's own copy is used otherwise.
    ///
    /// # Errors
    /// [`EngineError::Gpu`] on a readback or a device error.
    pub fn slot_bytes(&self, logits: &[f32]) -> Result<Vec<u8>, EngineError> {
        let state = self.slot_state()?;
        let id = self.set.model_id().to_string();
        Ok(Slot::encode_qwen4(&id, &self.history, &state, logits))
    }

    /// Replaces the sequence with a saved session (S19-R104): the device layers' state is uploaded, the CPU tail takes
    /// the layers `K..N` (all of them when `K = 0`), and the position, the PLE history and the n-gram ring become the
    /// slot's. Returns the session's token ids and the logits stored with it (so a resave round-trips). The cells past
    /// the slot's position stay dead.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] for a foreign or damaged file (the message names why); [`EngineError::ContextFull`]
    /// when the slot is longer than this engine's context; the device errors of the uploads.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), EngineError> {
        let id = self.set.model_id().to_string();
        let slot = Slot::decode(bytes, &id).map_err(slot_error)?;
        let ids = slot.ids.clone();
        let logits = slot.logits.clone();
        let state = slot.into_qwen4(&self.model).map_err(slot_error)?;
        if state.pos as usize > self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: state.pos as usize,
                max: self.kv_capacity,
            });
        }
        self.install_slot_state(state, ids.clone())?;
        Ok((ids, logits))
    }

    /// One host state over all `N` layers for [`Hybrid4Engine::slot_bytes`]: layers `0..K` read back from the device,
    /// every other layer taken from the tail (with `K = 0` or after a device loss there are no device layers to read).
    fn slot_state(&self) -> Result<SeqState4, EngineError> {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let mut layers = Vec::with_capacity(self.n);
        let mut ple_hist = self.tail.ple_hist.clone();
        for l in 0..self.n {
            if l < self.k
                && let Some(d) = &self.device
            {
                let state = d.layers[l]
                    .read_state(&d.ops, self.pos)
                    .map_err(EngineError::from)?;
                layers.push(layer_state_of(state, width)?);
                if let Some(hist) = d.layers[l].ple_hist(&d.ops).map_err(EngineError::from)? {
                    ple_hist = hist;
                }
                continue;
            }
            layers.push(self.tail.layers[l].clone());
        }
        Ok(SeqState4 {
            pos: self.pos as u32,
            layers,
            ple_hist,
            prev: self.tail.prev.clone(),
        })
    }

    /// Installs a state from [`Hybrid4Engine::load_slot`]: uploads the device layers' state (mixer and PLE history),
    /// rebuilds the tail's state, and sets the position, the PLE history, the n-gram ring and the history.
    fn install_slot_state(&mut self, state: SeqState4, ids: Vec<u32>) -> Result<(), EngineError> {
        if state.layers.len() != self.n {
            return Err(EngineError::Gpu(GpuError::Unsupported(format!(
                "the slot has {} layers, the model {}",
                state.layers.len(),
                self.n
            ))));
        }
        if let Some(d) = &self.device {
            for (l, layer) in state.layers.iter().enumerate().take(self.k) {
                let mixer = mixer_state_of(layer);
                d.layers[l]
                    .write_state(&d.ops, &mixer)
                    .map_err(EngineError::from)?;
                if d.layers[l].runs_ple() {
                    d.layers[l]
                        .set_ple_hist(&d.ops, &state.ple_hist)
                        .map_err(EngineError::from)?;
                }
            }
        }
        self.tail = fresh_tail(&self.model, self.k);
        for (l, layer) in state.layers.iter().enumerate() {
            // the device layers stay empty in the tail; after a loss (K = 0) it holds every layer
            if self.k == 0 || l >= self.k {
                self.tail.layers[l] = layer.clone();
            }
        }
        self.tail.pos = state.pos;
        self.tail.ple_hist = state.ple_hist;
        self.tail.prev = state.prev;
        self.pos = state.pos as usize;
        self.history = ids;
        self.failed = false;
        Ok(())
    }

    /// Runs one token and returns the greedy next token and its logits (S19-R094). The refusals (token, context) come
    /// before any state changes. A device loss is not an error for the caller: the tokens so far are replayed on the
    /// CPU into all `N` layers, the device is dropped, and this token runs on the CPU (S19-R065, D9, D10).
    ///
    /// # Errors
    /// [`EngineError::TokenOutOfRange`] and [`EngineError::ContextFull`] (nothing is written); the device and CPU errors.
    /// An error inside the run (other than a loss) leaves the sequence failed: [`EngineError::SequenceFailed`] until a
    /// reset (D7).
    pub fn step_logits(&mut self, token: u32) -> Result<(u32, Vec<f32>), EngineError> {
        self.step_logits_residual(token)
            .map(|(next, logits, _)| (next, logits))
    }

    /// As [`Self::step_logits`], also returning the token's residual stream (`HC * E` values): the MTP draft head's
    /// input, which the server's `feed_traced` passes to the drafter (S06-R015, S19-R116).
    ///
    /// # Errors
    /// As [`Self::step_logits`].
    pub fn step_logits_residual(
        &mut self,
        token: u32,
    ) -> Result<(u32, Vec<f32>, Vec<f32>), EngineError> {
        if self.failed {
            return Err(EngineError::SequenceFailed);
        }
        if token as usize >= self.vocab {
            return Err(EngineError::TokenOutOfRange {
                token,
                vocab: self.vocab,
            });
        }
        if self.pos >= self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: self.pos,
                max: self.kv_capacity,
            });
        }
        let r = match self.run_traced(token) {
            Err(EngineError::Gpu(GpuError::DeviceLost { reason })) if self.device.is_some() => {
                // the device work of this token did not reach the CPU, so the CPU side is still at `pos`
                match self.fall_back(reason) {
                    Ok(()) => self.run_traced(token),
                    Err(e) => Err(e),
                }
            }
            other => other,
        };
        match r {
            Ok((next, logits, residual)) => {
                self.history.push(token);
                Ok((next, logits, residual))
            }
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    /// Replays the history into a fresh CPU state of all `N` layers (`embed`, `forward_layers(0..N)`, `advance` per
    /// stored token, as `forward` does, S19-R087), drops the device, and sets `K = 0` (D9, D10).
    fn fall_back(&mut self, reason: String) -> Result<(), EngineError> {
        self.device = None;
        let mut st = self.model.new_state();
        for &t in &self.history {
            let mut x = self
                .model
                .embed(&mut st, t, None)
                .map_err(EngineError::Cpu)?;
            self.model
                .forward_layers(&mut st, &mut x, 0..self.n, t, None)
                .map_err(EngineError::Cpu)?;
            self.model.advance(&mut st, t);
        }
        tracing::debug!(target: "strata::device", reason = %reason, at_position = self.pos,
            replayed = self.history.len(), "device lost: history replayed on the CPU");
        self.device_lost = Some(DeviceLoss::new(reason, self.pos, self.history.len()));
        self.tail = st;
        self.k = 0;
        Ok(())
    }

    /// One token: the host embedding, the device layers `0..K` (one submission, one readback), the CPU layers `K..N`,
    /// the head, and `advance`; also returns the token's residual stream (`HC * E` values, the stream the head mixes),
    /// the MTP draft head's input (S06-R015, S19-R116).
    fn run_traced(&mut self, token: u32) -> Result<(u32, Vec<f32>, Vec<f32>), EngineError> {
        let t0 = std::time::Instant::now();
        let mut x = self
            .model
            .embed(&mut self.tail, token, None)
            .map_err(EngineError::Cpu)?;
        let on_device = self.device.is_some();
        let t_dev = std::time::Instant::now();
        if let Some(d) = &self.device {
            // the device's PLE input is the n-gram embedding after the tokens so far (before `advance`, S19-R097)
            let emb = if d.layers.iter().any(Layer4::runs_ple) {
                self.model.ple_embedding_for(&self.tail, token)
            } else {
                None
            };
            x = device_token(d, &x, self.tail.pos as usize, self.n_stream, emb.as_deref())?;
        }
        let t_cpu = std::time::Instant::now();
        self.model
            .forward_layers(&mut self.tail, &mut x, self.k..self.n, token, None)
            .map_err(EngineError::Cpu)?;
        let t_head = std::time::Instant::now();
        let logits = self.model.head(&x, None).map_err(EngineError::Cpu)?;
        self.model.advance(&mut self.tail, token);
        self.pos += 1;
        // the phases (S23-R010): the embed phase is the host embedding and the PLE input; the device phase is the
        // submission and its readback (the device work is complete when the stream is read back)
        self.phase_ns[0] += (t_dev - t0).as_nanos() as u64;
        if on_device {
            self.phase_ns[1] += (t_cpu - t_dev).as_nanos() as u64;
        }
        self.phase_ns[2] += (t_head - t_cpu).as_nanos() as u64;
        self.phase_ns[3] += t_head.elapsed().as_nanos() as u64;
        crate::gpu::finite_logits(&logits)?;
        Ok((greedy(&logits), logits, x))
    }

    /// The seconds the per-token path spent in `[embed, layers_device, layers_cpu, head]` since the last call, then zero
    /// (S23-R010). Every token of this engine runs this path (the verify windows included), so the server's timer sees
    /// the split of each decode step; the prompt read runs before the server's decode timer, which discards it.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }
}

/// The device layers `0..K` on the stream `x` at position `pos`: the stream is written, the token's PLE input is uploaded
/// to the device layer that runs the block (`emb`, when given), every layer is pushed into one graph, the graph runs
/// once, and the stream is read back (S19-R094, S19-R097). The positions are written at push time, so the graph runs
/// before the next push.
fn device_token(
    d: &Device4<'_>,
    x: &[f32],
    pos: usize,
    n_stream: usize,
    emb: Option<&[f32]>,
) -> Result<Vec<f32>, EngineError> {
    let gpu = d.ops.gpu();
    gpu.check().map_err(EngineError::from)?;
    gpu.write(&d.stream, &f32_bytes(x));
    if let Some(emb) = emb {
        for l in &d.layers {
            if let Some(p) = l.ple() {
                p.set_emb(gpu, emb).map_err(EngineError::from)?;
            }
        }
    }
    let mut g = Graph::new();
    for l in &d.layers {
        l.push(&d.ops, &mut g, &d.scratch, &d.stream, pos)
            .map_err(EngineError::from)?;
    }
    g.execute(gpu, Some((&d.stream, &d.staging, 4 * n_stream as u64)))
        .map_err(EngineError::from)?;
    gpu.map_read_f32(&d.staging, n_stream)
        .map_err(EngineError::from)
}

/// The host `LayerState` of a device mixer's saved state (S19-R104): the device caches are f32, the CPU kind stores
/// them as they are.
pub(crate) fn layer_state_of(state: MixerState, width: usize) -> Result<LayerState, EngineError> {
    match state {
        MixerState::Delta { conv, s } => Ok(LayerState::Linear(LinearState { conv, s })),
        MixerState::Attn { k, v, index } => {
            if width == 0 || !k.len().is_multiple_of(width) {
                return Err(EngineError::Gpu(GpuError::Shape(format!(
                    "the device KV has {} values, not whole cells of {width}",
                    k.len()
                ))));
            }
            Ok(LayerState::Attn(KvCache {
                format: KvFormat::F32,
                k: KvStore::from_f32(KvFormat::F32, &k, width),
                v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                index: index.unwrap_or_default(),
            }))
        }
    }
}

/// The device state of a host `LayerState`: the inverse of [`layer_state_of`], decoding a KV store of any CPU kind to
/// f32 for the upload.
pub(crate) fn mixer_state_of(state: &LayerState) -> MixerState {
    match state {
        LayerState::Linear(st) => MixerState::Delta {
            conv: st.conv.clone(),
            s: st.s.clone(),
        },
        LayerState::Attn(c) => MixerState::Attn {
            k: c.k.to_f32(),
            v: c.v.to_f32(),
            index: Some(c.index.clone()),
        },
        LayerState::Dsv4(_) | LayerState::Dsv41(_) => {
            unreachable!("deepseek4 and deepseek41 have no device path (S17h, S17i)")
        }
    }
}

/// The greedy token: the lowest index among the largest logits (as `strata_engine::sampler`).
pub(crate) fn greedy(x: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}
