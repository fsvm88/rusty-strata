//! `Hybrid35Engine`: a qwen35moe model split between the device and the CPU (spec S19-R099, G7b). The first `K` layers run
//! on the device ([`Layer35`], one graph submission per token); layers `K..N` run on the CPU through the engine's split
//! API (`embed`, `forward_layers`, `head`, `advance`, S19-R087), which is bit-identical to `forward`. The sibling of
//! [`Hybrid4Engine`](crate::Hybrid4Engine) (S19-R094) for the qwen35moe layer, which has one `n_embd` residual vector,
//! no hyper-connections and no per-layer-embedding block (S19-R098).
//!
//! Per token: the host `embed` gives the `E` residual vector, the vector is uploaded, the device layers `0..K` run in one
//! submission and the vector is read back, the CPU runs `K..N`, then the head, then `advance`. `K = 0` never touches the
//! device and creates no pipelines. The head and the embedding stay on the CPU for every `K`: there is no device head.
//!
//! The device layers own their state (conv history, recurrent state, KV cache); the CPU tail holds the sequence state of
//! its own layers only (the entries of layers `0..K` are empty placeholders). Attention is dense with f32 KV, so the
//! context limit is the KV capacity (`kv_capacity`) for every `K`: a token past it is [`EngineError::ContextFull`] and
//! nothing is written. A device loss (`GpuError::DeviceLost`) is replayed into a fresh CPU state of all `N` layers and
//! the sequence goes on with `K = 0` (S19-R065, D9, D10).
//!
//! Test-only, like the other hybrids: nothing is wired into the server or the CLI except through `GpuBackedEngine`
//! (S19-R099, S19-R095).

use strata_engine::attention::{KvCache, KvFormat, KvUsage};
use strata_engine::model::{LayerState, ModelError, Qwen35Moe, SeqState};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::engine::{
    DEFAULT_VRAM_RESERVE, DeviceLoss, DevicePlacement, EngineError, EngineOptions, Placement,
    Split, place, slot_error,
};
use crate::engine4::{
    UNIFORM_ALLOWANCE, UPLOAD_PAD, greedy, layer_state_of, map_layer, mixer_state_of, pair_bytes,
};
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::Graph;
use crate::hdplan::HdPlan;
use crate::head35::DeviceHead;
use crate::layer35::{Layer35, LayerChunk, load_layer35_with, moe_shape};
use crate::model::LoadError;
use crate::moe_block::MoeBlockScratch;
use crate::ops::Ops;
use crate::scratch::Scratch;

/// Device bytes of a qwen35moe device prefix (S19-R099): the sibling of [`crate::Plan4`]. The device has no embedding and
/// no head in this plan (both stay on the CPU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan35 {
    /// Weight payloads of the device layers as uploaded (quantised bytes, and 4 bytes per value of the 16-bit tensors
    /// that are held as f32), with the upload padding.
    pub weights: u64,
    /// Attention KV caches of the device layers (f32, at the planned capacity).
    pub kv: u64,
    /// Delta-net state of the device layers: the conv history and the recurrent state.
    pub state: u64,
    /// The shared MoE arena (one per prefix, S19-R039).
    pub arena: u64,
    /// Per-layer intermediates, the residual stream and its readback buffers, and the routing buffers.
    pub per_layer: u64,
}

impl Plan35 {
    /// The total the device prefix will hold.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.kv + self.state + self.arena + self.per_layer
    }
}

/// The device plan of the first `k` layers at `kv` cells (S19-R099). `k = 0` holds nothing. The weights are the tensor
/// payloads of each layer's `blk.<il>.` tensors. Every term is host arithmetic, mirroring the buffers of
/// [`Layer35::push`]: the five residual-sized f32 buffers of a layer (`cur`, `mixed`, `h`, `cur2`, `ffn`), the mixer's
/// per-token vectors (the same terms as the qwen4exp planner, `engine4`), and the MoE allowance.
fn plan_of(set: &GgufSet, model: &Qwen35Moe<'_>, kv: usize, k: usize) -> Plan35 {
    let mut p = Plan35::default();
    if k == 0 {
        return p;
    }
    let hp = &model.hp;
    let e = hp.n_embd as u64;
    for il in 0..k {
        let prefix = format!("blk.{il}.");
        for name in set.tensor_names().filter(|n| n.starts_with(&prefix)) {
            if let (Some(info), Ok(data)) = (set.tensor_info(name), set.tensor_data(name)) {
                let bytes = match info.ty {
                    GgmlType::Bf16 | GgmlType::F16 => 4 * info.n_elements(),
                    _ => data.len() as u64,
                };
                p.weights += bytes + UPLOAD_PAD;
            }
        }
        // the residual-sized buffers of `Layer35` (f32 each) and the parameter uniforms
        p.per_layer += 5 * 4 * e + UNIFORM_ALLOWANCE;
        if model.is_attention_layer(il) {
            let (nh, nkv, hd) = (hp.n_head as u64, hp.n_head_kv as u64, hp.head_dim as u64);
            let (qdim, kvdim, kv) = (nh * hd, nkv * hd, kv as u64);
            // KV cache: keys and values, f32, at the planned capacity
            p.kv += 2 * 4 * kv * kvdim;
            // per-token vectors: rope table, query (2 * qdim with the gate), key, value, and the normed and rotated
            // query, key and gate; the score scratch of `nh` heads by `kv` cells
            p.per_layer += pair_bytes(e)
                + pair_bytes(qdim)
                + 4 * (hp.n_rot as u64
                    + 7 * qdim
                    + 3 * kvdim
                    + nh * kv.max(kv.div_ceil(128) * (hd + 2)));
        } else {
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
        }
    }
    p.arena = Scratch::planned_bytes(moe_shape(hp).scratch_dims());
    p.per_layer += 2 * 4 * e; // the residual stream and its staging buffer
    if k == hp.n_layer {
        // the head on the device (an upper bound: a PTQ1_0 matrix grows by a sixth when it is repacked to 2 bits), its logits
        // and their readback
        let name = DeviceHead::tensor_name(set);
        if let Ok(data) = set.tensor_data(name) {
            p.weights += data.len() as u64 + data.len() as u64 / 5 + UPLOAD_PAD;
        }
        p.per_layer += 2 * 4 * hp.n_vocab as u64 + pair_bytes(e) + 4 * 2 * e;
        // the chunked prefill's rows and batched FFN scratch (dense, 16 tokens)
        p.per_layer += 8 << 20;
    }
    p
}

/// The device side of an engine with `K > 0`: the operations (pipelines, one per engine), the layers, the shared MoE
/// arena, the residual buffer the layers update in place, and its readback buffer.
struct Device35<'a> {
    ops: Ops<'a>,
    layers: Vec<Layer35>,
    scratch: MoeBlockScratch,
    stream: wgpu::Buffer,
    staging: wgpu::Buffer,
    /// The head on the device when all `N` layers are (and the output matrix has a device kernel): the logits are read back
    /// instead of the residual stream.
    head: Option<DeviceHead>,
    /// The chunked prefill's buffers (all `N` layers on the device, the dense FFN form; S19-R106).
    chunk: Option<ChunkBufs>,
    /// The graph of one decode token (all layers, and the head when it is on the device), built on the first token and run for every
    /// token after the position data is written: a layer's steps do not depend on the position (S19-R043), and pushing 1,700 steps
    /// again each token cost about 15 ms of host time on the 27B model.
    graph: std::sync::OnceLock<Graph>,
}

/// The buffers of a chunked prefill of up to [`crate::KQ_MAX_T`] tokens: the residual rows, the scratch of the layers' blocks, and the
/// graph of each layer for a full chunk (built on the first one: a layer's steps for a chunk depend on the tokens only through buffers).
struct ChunkBufs {
    rb: wgpu::Buffer,
    lc: LayerChunk,
    graphs: Vec<std::sync::OnceLock<Graph>>,
}

/// Builds the device layers `0..k` at `kv` cells, then the residual buffers (S19-R099).
fn build_device<'a>(
    gpu: &'a Gpu,
    set: &GgufSet,
    model: &Qwen35Moe<'_>,
    kv: usize,
    k: usize,
) -> Result<Device35<'a>, EngineError> {
    let ops = Ops::new(gpu);
    // a Hadamard-folded dense file (Ternary Bonsai): the transform sites every layer shares (S17-R009)
    let hd = HdPlan::load(&ops, set, model).map_err(map_layer)?;
    let mut layers = Vec::with_capacity(k);
    for il in 0..k {
        layers.push(load_layer35_with(&ops, set, model, il, kv, hd.as_ref()).map_err(map_layer)?);
    }
    let scratch = Layer35::scratch(&ops, &model.hp).map_err(map_layer)?;
    let head = if k == model.hp.n_layer {
        DeviceHead::load(gpu, &ops, set, model, hd.as_ref())?
    } else {
        None
    };
    let chunk = if k == model.hp.n_layer
        && model.hp.n_expert == 0
        && layers.iter().all(Layer35::supports_chunk)
    {
        let (e, t) = (model.hp.n_embd, crate::KQ_MAX_T as usize);
        Some(ChunkBufs {
            rb: ops.buf_zero(4 * (t * e) as u64)?,
            lc: LayerChunk::new(&ops, &model.hp, kv, t)?,
            graphs: (0..k).map(|_| std::sync::OnceLock::new()).collect(),
        })
    } else {
        None
    };
    let bytes = 4 * model.hp.n_embd as u64;
    let stream = ops.buf_zero(bytes)?;
    let staging = gpu.staging(bytes);
    // a buffer the device could not hold became a 4-byte stand-in (`storage_zeroed`); fail the load, not a later call
    if let Some(e) = gpu.take_pending_error() {
        return Err(EngineError::from(e));
    }
    Ok(Device35 {
        ops,
        layers,
        scratch,
        stream,
        staging,
        head,
        chunk,
        graph: std::sync::OnceLock::new(),
    })
}

/// The CPU sequence state for layers `K..N`: a fresh state of all `N` layers, with the entries of layers `0..K` replaced
/// by empty placeholders (no KV rows, no conv or recurrent state; the device holds those). `forward_layers(K..N)` never
/// reads a placeholder.
fn fresh_tail(model: &Qwen35Moe<'_>, k: usize) -> SeqState {
    let mut st = model.new_state();
    for l in st.layers.iter_mut().take(k) {
        *l = LayerState::Attn(KvCache::new(KvFormat::F32));
    }
    st
}

/// What a load chose and what it holds (S19-R099): the engine's [`Placement`] and the plan of the chosen `K`. A qwen35moe
/// model split between the device (layers `0..K`) and the CPU (layers `K..N` and the head), with greedy decoding.
pub struct Hybrid35Engine<'a> {
    model: Qwen35Moe<'a>,
    /// The GGUF set, for its model id (slot files, S19-R104).
    set: &'a GgufSet,
    tail: SeqState,
    device: Option<Device35<'a>>,
    n: usize,
    k: usize,
    vocab: usize,
    kv_capacity: usize,
    n_embd: usize,
    pos: usize,
    plan: Plan35,
    failed: bool,
    /// The tokens of this sequence, in order, after each successful step (its length is `pos`).
    history: Vec<u32>,
    placement: Placement,
    device_lost: Option<DeviceLoss>,
    /// Nanoseconds the per-token path spent in `[embed, device layers, CPU layers, head]` since the last
    /// [`Hybrid35Engine::take_phase_secs`] (S23-R010); read-only profiling, no numeric effect.
    phase_ns: [u64; 4],
}

impl<'a> Hybrid35Engine<'a> {
    /// The device plan of the first `k` layers of `set` at `kv` cells, without loading anything onto the device
    /// (S19-R099). `k` must be at most the layer count.
    ///
    /// # Errors
    /// [`EngineError::Load`] when the engine cannot read the file.
    pub fn plan_prefix(set: &GgufSet, kv: usize, k: usize) -> Result<Plan35, EngineError> {
        let model = Qwen35Moe::load(set).map_err(|e| EngineError::Load(LoadError::Model(e)))?;
        Ok(plan_of(set, &model, kv, k))
    }

    /// Loads `set` with `split` device layers (S19-R099). The free memory is read from the device with the default
    /// reserve (D11); see [`Hybrid35Engine::load_with`].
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

    /// As [`Hybrid35Engine::load`], with the device placement given (S19-R063, D12): `probe` supplies the free memory and
    /// the test seam, and `reserve` is kept free from the `Auto` limit. Under [`Split::Auto`] the limit is
    /// `min(budget, free - reserve)`, and a device build that fails with `OutOfMemory` is retried with `K - 1` down to 0.
    ///
    /// # Errors
    /// [`EngineError::Load`] (a KV capacity of 0, or a model or layer the loader refuses), [`EngineError::WouldExceedBudget`],
    /// [`EngineError::SplitOutOfRange`], or a device error. The refusals come before any device buffer exists.
    pub fn load_with(
        gpu: &'a Gpu,
        set: &'a GgufSet,
        opts: EngineOptions,
        split: Split,
        probe: &dyn DevicePlacement,
        reserve: u64,
    ) -> Result<Self, EngineError> {
        let model = Qwen35Moe::load(set).map_err(|e| EngineError::Load(LoadError::Model(e)))?;
        let (n, kv) = (model.hp.n_layer, opts.kv_capacity);
        if kv == 0 {
            return Err(EngineError::Load(LoadError::Model(
                ModelError::Unsupported("a KV capacity of 0 cells (S19-R099)".to_owned()),
            )));
        }
        let (vocab, n_embd) = (model.hp.n_vocab, model.hp.n_embd);
        // no layer is refused by position: the attention is dense, so every layer can take any `kv` (S19-R098)
        let placed = place(
            n,
            n,
            kv,
            opts.budget,
            split,
            probe,
            reserve,
            |k| plan_of(set, &model, kv, k).total(),
            |k| build_device(gpu, set, &model, kv, k),
        )?;
        let k = placed.k;
        let plan = plan_of(set, &model, kv, k);
        let tail = fresh_tail(&model, k);
        Ok(Self {
            tail,
            set,
            device: placed.device,
            n,
            k,
            vocab,
            kv_capacity: kv,
            n_embd,
            pos: 0,
            plan,
            failed: false,
            history: Vec::with_capacity(kv),
            placement: placed.placement,
            device_lost: None,
            phase_ns: [0; 4],
            model,
        })
    }

    /// Vocabulary size.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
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

    /// The KV capacity in cells: the context limit of this engine for every `K`.
    #[must_use]
    pub fn kv_capacity(&self) -> usize {
        self.kv_capacity
    }

    /// What the load chose: `K`, the free memory read, the limit, the reserve and the retries (S19-R063).
    #[must_use]
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// The device loss this engine handled (S19-R065), or `None`. Kept across [`Hybrid35Engine::reset`].
    #[must_use]
    pub fn device_lost(&self) -> Option<&DeviceLoss> {
        self.device_lost.as_ref()
    }

    /// The device plan of this split (S19-R099); zero when `K = 0`.
    #[must_use]
    pub fn device_plan(&self) -> Plan35 {
        self.plan
    }

    /// Heap bytes of the CPU sequence state (the layers `K..N`). Layers `0..K` hold no rows.
    #[must_use]
    pub fn tail_bytes(&self) -> usize {
        self.tail.bytes()
    }

    /// Tokens processed since the last [`Hybrid35Engine::reset`] (the next position).
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`). The device half is the attention caches of
    /// the device layers (the written cells, f32; a delta-net layer holds none), `None` when there is no device (`K = 0`,
    /// or after a device loss). The host half is the CPU layers' attention KV, present when a CPU layer exists (`K < N`)
    /// or the device is gone; it is 0 when those layers are all delta-net. Arithmetic on the position and the shapes: no
    /// readback, no sync.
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

    /// Whether an earlier error left the sequence failed (D7): only [`Hybrid35Engine::reset`] or a restored slot
    /// clears it, and a call that needs the state must not use it (S19-R105).
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Starts a new sequence (S19-R099): both sides go back to position 0. The device layers zero their conv history,
    /// recurrent state and KV rows ([`Layer35::reset`]), and the CPU state is fresh.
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

    /// The session as a `qwen35moe` slot file (S19-R104): the ids, the logits the caller passes, and the state at the
    /// current position. The device layers' mixer state is read back and encoded with the CPU engine's own kind
    /// ([`Slot::encode_qwen35`]), so a CPU engine can restore it and vice versa.
    ///
    /// # Errors
    /// [`EngineError::Gpu`] on a readback or a device error.
    pub fn slot_bytes(&self, logits: &[f32]) -> Result<Vec<u8>, EngineError> {
        let state = self.slot_state()?;
        let id = self.set.model_id().to_string();
        Ok(Slot::encode_qwen35(&id, &self.history, &state, logits))
    }

    /// Replaces the sequence with a saved session (S19-R104): the device layers' state is uploaded, the CPU tail takes
    /// the layers `K..N` (all of them when `K = 0`), and the position and history become the slot's. Returns the
    /// session's token ids and the logits stored with it (so a resave round-trips). The cells past the slot's position
    /// stay dead.
    ///
    /// # Errors
    /// [`GpuError::Unsupported`] for a foreign or damaged file (the message names why); [`EngineError::ContextFull`]
    /// when the slot is longer than this engine's context; the device errors of the uploads.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), EngineError> {
        let id = self.set.model_id().to_string();
        let slot = Slot::decode(bytes, &id).map_err(slot_error)?;
        let ids = slot.ids.clone();
        let logits = slot.logits.clone();
        let state = slot.into_qwen35(&self.model).map_err(slot_error)?;
        if state.pos as usize > self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: state.pos as usize,
                max: self.kv_capacity,
            });
        }
        self.install_slot_state(state, ids.clone())?;
        Ok((ids, logits))
    }

    /// One host state over all `N` layers for [`Hybrid35Engine::slot_bytes`]: layers `0..K` read back from the device,
    /// every other layer taken from the tail (with `K = 0` or after a device loss there are no device layers to read).
    fn slot_state(&self) -> Result<SeqState, EngineError> {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        let mut layers = Vec::with_capacity(self.n);
        for l in 0..self.n {
            if l < self.k
                && let Some(d) = &self.device
            {
                let state = d.layers[l]
                    .read_state(&d.ops, self.pos)
                    .map_err(EngineError::from)?;
                layers.push(layer_state_of(state, width)?);
                continue;
            }
            layers.push(self.tail.layers[l].clone());
        }
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// Installs a state from [`Hybrid35Engine::load_slot`]: uploads the device layers' state, rebuilds the tail's
    /// state, and sets the position and history.
    fn install_slot_state(&mut self, state: SeqState, ids: Vec<u32>) -> Result<(), EngineError> {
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
        self.pos = state.pos as usize;
        self.history = ids;
        self.failed = false;
        Ok(())
    }

    /// Runs one token and returns the greedy next token and its logits (S19-R099). The refusals (token, context) come
    /// before any state changes. A device loss is not an error for the caller: the tokens so far are replayed on the
    /// CPU into all `N` layers, the device is dropped, and this token runs on the CPU (S19-R065, D9, D10).
    ///
    /// # Errors
    /// [`EngineError::TokenOutOfRange`] and [`EngineError::ContextFull`] (nothing is written); the device and CPU errors.
    /// An error inside the run (other than a loss) leaves the sequence failed: [`EngineError::SequenceFailed`] until a
    /// reset (D7).
    pub fn step_logits(&mut self, token: u32) -> Result<(u32, Vec<f32>), EngineError> {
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
        let r = match self.run(token) {
            Err(EngineError::Gpu(GpuError::DeviceLost { reason })) if self.device.is_some() => {
                // the device work of this token did not reach the CPU, so the CPU side is still at `pos`
                match self.fall_back(reason) {
                    Ok(()) => self.run(token),
                    Err(e) => Err(e),
                }
            }
            other => other,
        };
        match r {
            Ok((next, logits)) => {
                self.history.push(token);
                Ok((next, logits))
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
            let mut x = self.model.embed(t, None).map_err(EngineError::Cpu)?;
            self.model
                .forward_layers(&mut st, &mut x, 0..self.n, None)
                .map_err(EngineError::Cpu)?;
            self.model.advance(&mut st);
        }
        tracing::debug!(target: "strata::device", reason = %reason, at_position = self.pos,
            replayed = self.history.len(), "device lost: history replayed on the CPU");
        self.device_lost = Some(DeviceLoss::new(reason, self.pos, self.history.len()));
        self.tail = st;
        self.k = 0;
        Ok(())
    }

    /// One token: the host embedding, the device layers `0..K` (one submission, one readback), the CPU layers `K..N`,
    /// the head, and `advance`.
    fn run(&mut self, token: u32) -> Result<(u32, Vec<f32>), EngineError> {
        let t0 = std::time::Instant::now();
        let mut x = self.model.embed(token, None).map_err(EngineError::Cpu)?;
        let on_device = self.device.is_some();
        let t_dev = std::time::Instant::now();
        let mut logits = None;
        if let Some(d) = &self.device {
            if d.head.is_some() {
                // all layers and the head on the device: one submission, the logits read back
                logits = Some(device_token_logits(d, &x, self.pos, self.n_embd)?);
            } else {
                x = device_token(d, &x, self.pos, self.n_embd)?;
            }
        }
        let t_cpu = std::time::Instant::now();
        let logits = match logits {
            Some(l) => l,
            None => {
                self.model
                    .forward_layers(&mut self.tail, &mut x, self.k..self.n, None)
                    .map_err(EngineError::Cpu)?;
                let t_head = std::time::Instant::now();
                let l = self.model.head(&x, None).map_err(EngineError::Cpu)?;
                self.phase_ns[2] += (t_head - t_cpu).as_nanos() as u64;
                self.phase_ns[3] += t_head.elapsed().as_nanos() as u64;
                l
            }
        };
        self.model.advance(&mut self.tail);
        self.pos += 1;
        // the phases (S23-R010), as on the qwen4exp engine: the device phase is the submission and its readback (with the head
        // when it is on the device)
        self.phase_ns[0] += (t_dev - t0).as_nanos() as u64;
        if on_device {
            self.phase_ns[1] += (t_cpu - t_dev).as_nanos() as u64;
        }
        crate::gpu::finite_logits(&logits)?;
        Ok((greedy(&logits), logits))
    }

    /// Reads `tokens` without producing logits (the server's `prefill`, S19-R106). With all `N` layers on the device and the dense FFN
    /// form the tokens go in chunks of up to [`crate::KQ_MAX_T`]: layer by layer, each token's mixer in its own submission (its
    /// position is written at push time) and the feed-forward block once per chunk through the tiled kernels, which read each weight
    /// block once for the chunk (bit-identical per token to [`Hybrid35Engine::step_logits`]); otherwise one token at a time.
    ///
    /// # Errors
    /// As [`Hybrid35Engine::step_logits`] (the refusals come before any state changes).
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        if self.failed {
            return Err(EngineError::SequenceFailed);
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(EngineError::TokenOutOfRange {
                token,
                vocab: self.vocab,
            });
        }
        if self.pos + tokens.len() > self.kv_capacity {
            return Err(EngineError::ContextFull {
                pos: self.pos,
                max: self.kv_capacity,
            });
        }
        let chunked = self.k == self.n && self.device.as_ref().is_some_and(|d| d.chunk.is_some());
        let mut at = 0;
        while at < tokens.len() {
            if chunked && self.device.is_some() {
                let t = (tokens.len() - at).min(crate::KQ_MAX_T as usize);
                match self.prefill_chunk(&tokens[at..at + t]) {
                    Ok(()) => {
                        at += t;
                        continue;
                    }
                    Err(EngineError::Gpu(GpuError::DeviceLost { reason }))
                        if self.device.is_some() =>
                    {
                        // the chunk did not reach the history: replay what is stored on the CPU and run the rest there
                        self.fall_back(reason)?;
                    }
                    Err(e) => {
                        self.failed = true;
                        return Err(e);
                    }
                }
            }
            self.step_logits(tokens[at])?;
            at += 1;
        }
        Ok(())
    }

    /// One chunk of [`Hybrid35Engine::prefill_tokens`]: `tokens` is at most [`crate::KQ_MAX_T`] tokens.
    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        let t = tokens.len();
        let e = self.n_embd;
        let Some(d) = &self.device else {
            return Ok(());
        };
        let Some(c) = &d.chunk else {
            return Ok(());
        };
        let gpu = d.ops.gpu();
        gpu.check().map_err(EngineError::from)?;
        let mut rows = Vec::with_capacity(t * e);
        for &tok in tokens {
            rows.extend(self.model.embed(tok, None).map_err(EngineError::Cpu)?);
        }
        gpu.write(&c.rb, &f32_bytes(&rows));
        if let Some(l) = d.layers.iter().find(|l| l.is_attention()) {
            l.write_chunk_positions(&d.ops, &c.lc, self.pos, t)
                .map_err(EngineError::from)?;
        }
        let full = t == crate::KQ_MAX_T as usize;
        for (layer, cache) in d.layers.iter().zip(&c.graphs) {
            // a full chunk's layer graph is built once and run for every chunk; a partial one is built for its token count
            let fresh;
            let graph = if full {
                if let Some(g) = cache.get() {
                    g
                } else {
                    let mut g = Graph::new();
                    layer
                        .push_chunk(&d.ops, &mut g, &c.lc, &c.rb, t)
                        .map_err(EngineError::from)?;
                    cache.get_or_init(|| g)
                }
            } else {
                let mut g = Graph::new();
                layer
                    .push_chunk(&d.ops, &mut g, &c.lc, &c.rb, t)
                    .map_err(EngineError::from)?;
                fresh = g;
                &fresh
            };
            graph.execute(gpu, None).map_err(EngineError::from)?;
        }
        gpu.check().map_err(EngineError::from)?;
        for &tok in tokens {
            self.model.advance(&mut self.tail);
            self.history.push(tok);
        }
        self.pos += t;
        Ok(())
    }

    /// The seconds the per-token path spent in `[embed, layers_device, layers_cpu, head]` since the last call, then zero
    /// (S23-R010). Every token of this engine runs this path, so the server's decode timer sees each step's split; the
    /// prompt read runs before that timer, which discards it.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }
}

/// The device layers `0..K` on the residual `x` at position `pos`: the vector is written, every layer is pushed into one
/// graph, the graph runs once, and the vector is read back (S19-R099). The positions are written at push time, so the
/// graph runs before the next push.
fn device_token(
    d: &Device35<'_>,
    x: &[f32],
    pos: usize,
    n_embd: usize,
) -> Result<Vec<f32>, EngineError> {
    let gpu = d.ops.gpu();
    gpu.check().map_err(EngineError::from)?;
    gpu.write(&d.stream, &f32_bytes(x));
    let graph = token_graph(d, pos)?;
    graph
        .execute(gpu, Some((&d.stream, &d.staging, 4 * n_embd as u64)))
        .map_err(EngineError::from)?;
    gpu.map_read_f32(&d.staging, n_embd)
        .map_err(EngineError::from)
}

/// The graph of one decode token, with the position `pos` written to the device: cached after the first token when every layer's steps
/// are position-independent (they are for a layer without a QSA indexer), pushed again each token otherwise (the cache is then not used).
fn token_graph<'a>(d: &'a Device35<'_>, pos: usize) -> Result<&'a Graph, EngineError> {
    let cacheable = d.layers.iter().all(Layer35::position_independent);
    if !cacheable {
        return Err(EngineError::Gpu(GpuError::Unsupported(
            "a layer whose steps depend on the position".into(),
        )));
    }
    for l in &d.layers {
        l.write_position(&d.ops, pos).map_err(EngineError::from)?;
    }
    if let Some(g) = d.graph.get() {
        return Ok(g);
    }
    let mut g = Graph::new();
    for l in &d.layers {
        l.push(&d.ops, &mut g, &d.scratch, &d.stream, pos)
            .map_err(EngineError::from)?;
    }
    if let Some(head) = &d.head {
        head.push(&d.ops, &mut g, &d.stream);
    }
    Ok(d.graph.get_or_init(|| g))
}

/// As [`device_token`] with the head on the device: the layers, the final norm and the output projection in one graph, and the
/// logits read back (S19-R099).
fn device_token_logits(
    d: &Device35<'_>,
    x: &[f32],
    pos: usize,
    _n_embd: usize,
) -> Result<Vec<f32>, EngineError> {
    let gpu = d.ops.gpu();
    let Some(head) = &d.head else {
        return Err(EngineError::Gpu(GpuError::Shape(
            "internal: no device head".into(),
        )));
    };
    gpu.check().map_err(EngineError::from)?;
    gpu.write(&d.stream, &f32_bytes(x));
    let graph = token_graph(d, pos)?;
    let (logits, staging, bytes) = head.readback();
    graph
        .execute(gpu, Some((logits, staging, bytes)))
        .map_err(EngineError::from)?;
    gpu.map_read_f32(staging, head.vocab())
        .map_err(EngineError::from)
}
