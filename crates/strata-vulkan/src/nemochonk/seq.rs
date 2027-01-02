//! The whole `nemochonk` model on the device as one sequence (spec S27-R040..R044, R046): [`NemoVk`], a [`VkEngine`] over
//! [`BlockGraph`]. State is the CPU engine's [`SeqState`] in both directions; the server picks it only under
//! `STRATA_NEMOCHONK_GRAPH` (S27-R045).

use std::cell::RefCell;

use strata_engine::attention::KvUsage;
use strata_engine::expert_plan::ExpertStats;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemo_graph::{Sequence, attn_layer, attn_rows, check_state, graph_bytes};
use strata_engine::nemochonk::{NemoChonk, expert_kinds, expert_total};
use strata_engine::offload::{BATCH_MAX, OffloadStats};
use strata_engine::slotfile::{Slot, SlotEncoder};
use strata_gguf::GgufSet;

use super::{BlockGraph, HeadRows};
use crate::experts::EXPERT_KINDS;
use crate::vk_engine::{ExpertTier, Rollback, VkEngine};
use crate::{VkError, Vulkan, vram_gate};

/// What the expert store leaves free above what every sizing keeps (chosen as the server's `STORE_MARGIN`, not measured).
const STORE_MARGIN: u64 = 512 << 20;
/// Tokens of one prompt call, so the server looks at the card's memory often enough (S27-R025).
const PREFILL_PIECE: usize = 64;

/// What the caller asks of the card.
#[derive(Clone, Copy, Debug, Default)]
pub struct NemoOptions {
    /// The most bytes of the expert store (`None`: what is left; 0: no store).
    pub expert_cache: Option<u64>,
    /// The configured free memory to keep (`device.vram_reserve_mib`).
    pub reserve: u64,
    /// The most bytes of the graph and the store together (`device.vram_budget_mib`).
    pub budget: Option<u64>,
}

/// A whole `nemochonk` model on the device with one sequence.
pub struct NemoVk {
    graph: BlockGraph,
    model: NemoChonk<'static>,
    seq: RefCell<Sequence>,
    /// The slot files' model id, the CPU engine's.
    id: String,
    /// All the file's experts as the store holds them, in bytes.
    experts_total: u64,
    /// The most bytes of the store.
    store_cap: u64,
    /// GDP states and caches, for the usage report.
    weights_plan: u64,
    /// For tests: the routed block whose host half fails.
    fail_at: Option<usize>,
}

// SAFETY: every clone of the graph's `Arc<Vulkan>` is inside this struct (the graph and its expert store), so a move takes
// all of them to the new thread together, and none is handed out. The server reaches the engine through a `Mutex`.
#[allow(unsafe_code)]
unsafe impl Send for NemoVk {}

fn fail(e: String) -> VkError {
    VkError::new(e)
}

impl NemoVk {
    /// Loads `set` on the first device with a context of `context` cells.
    ///
    /// # Errors
    /// [`VkError`] for another model, a plan that does not fit (S27-R040, nothing is allocated), what the graph refuses
    /// (S27-R034) or a device failure.
    pub fn open(
        set: &'static GgufSet,
        context: usize,
        options: NemoOptions,
    ) -> Result<Self, VkError> {
        let vk = Vulkan::new()?;
        Self::on(vk, set, context, options)
    }

    /// [`Self::open`] on `vk`.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn on(
        vk: Vulkan,
        set: &'static GgufSet,
        context: usize,
        options: NemoOptions,
    ) -> Result<Self, VkError> {
        let model = NemoChonk::load(set).map_err(|e| fail(e.to_string()))?;
        let plan = graph_bytes(&model, context).map_err(fail)?;
        let room = vk.room_bytes_now();
        let mib = |v: u64| v >> 20;
        if room.is_some_and(|r| plan.total() > r) {
            return Err(fail(format!(
                "the graph needs {} MiB of video memory ({} weights, {} state, {} cache of {context} cells, {} scratch) and {} \
                 MiB are free above the floor",
                mib(plan.total()),
                mib(plan.weights),
                mib(plan.state),
                mib(plan.cache),
                mib(plan.scratch),
                room.map_or(0, mib)
            )));
        }
        if let Some(b) = options.budget
            && plan.total() > b
        {
            return Err(fail(format!(
                "the graph needs {} MiB of video memory and device.vram_budget_mib is {}",
                mib(plan.total()),
                mib(b)
            )));
        }
        let floor = vk.floor_bytes();
        let blocks: Vec<usize> = (0..model.hp.n_layer).collect();
        let mut graph = BlockGraph::new_with_cells(vk, &model, &blocks, true, context)?;
        graph.enable_rewind()?;
        let store_cap = options
            .expert_cache
            .unwrap_or(u64::MAX)
            .min(options.budget.map_or(u64::MAX, |b| b - plan.total()));
        let kinds = expert_kinds(set);
        let takes = matches!(kinds[..], [(up, down)] if EXPERT_KINDS.contains(&up) && EXPERT_KINDS.contains(&down));
        if takes && store_cap > 0 {
            let leave = vram_gate::kept_free(options.reserve, floor).saturating_add(STORE_MARGIN);
            graph.add_expert_store(store_cap, leave, u64::MAX)?;
            if options.expert_cache.is_none() {
                graph.set_expert_store_auto();
            }
        }
        Ok(Self {
            // the packed form of a block is 20 bytes for the file's 17
            experts_total: expert_total(set).1 / 17 * 20,
            seq: RefCell::new(Sequence::new(context)),
            id: set.model_id().to_string(),
            weights_plan: plan.total(),
            fail_at: None,
            store_cap,
            graph,
            model,
        })
    }

    /// Gives the graph a store of at most `most` experts, for tests; [`Self::open`] made one unless asked not to.
    ///
    /// # Errors
    /// [`VkError`] when there is one already.
    pub fn add_test_store(&mut self, most: u64) -> Result<(), VkError> {
        self.store_cap = 64 << 20;
        self.graph.add_expert_store(self.store_cap, 0, most)
    }

    /// For tests: the following calls fail at routed block `il`, after the blocks before it ran, as a host error would make
    /// them (S27-R044).
    #[doc(hidden)]
    pub fn fail_at(&mut self, il: Option<usize>) {
        self.fail_at = il;
    }

    /// What the expert store counted; `None` without one.
    #[must_use]
    pub fn expert_stats(&self) -> Option<OffloadStats> {
        self.graph.expert_stats()
    }

    /// The planned bytes of the graph, without the store.
    #[must_use]
    pub fn planned_bytes(&self) -> u64 {
        self.weights_plan
    }

    /// The expert store's bytes on the card now (0 until the first routed block).
    #[must_use]
    pub fn store_bytes(&self) -> u64 {
        self.graph.store_bytes().0
    }

    /// Tokens held.
    #[must_use]
    pub fn pos(&self) -> usize {
        self.seq.borrow().pos()
    }

    /// Whether an earlier call left the state unknown.
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.seq.borrow().is_failed()
    }

    /// Runs `tokens` in chunks of up to [`BATCH_MAX`] and returns the logits `rows` asks for: of every token, of the last
    /// one, or none.
    ///
    /// # Errors
    /// [`VkError`]. A bad token, an empty call or a full context change nothing; anything later leaves the sequence failed.
    pub fn run(&mut self, tokens: &[u32], rows: HeadRows) -> Result<Vec<f32>, VkError> {
        if let Some(&t) = tokens
            .iter()
            .find(|&&t| t as usize >= self.model.hp.n_vocab)
        {
            return Err(fail(format!(
                "token {t} outside the vocabulary of {}",
                self.model.hp.n_vocab
            )));
        }
        self.seq.get_mut().begin(tokens.len()).map_err(fail)?;
        match self.run_chunks(tokens, rows) {
            Ok(out) => {
                self.seq.get_mut().commit(tokens.len());
                Ok(out)
            }
            Err(e) => {
                // nothing submitted may still run when the buffers are used again
                let _ = self.graph.vulkan().settle();
                Err(e)
            }
        }
    }

    fn run_chunks(&mut self, tokens: &[u32], rows: HeadRows) -> Result<Vec<f32>, VkError> {
        let mut out = Vec::new();
        let chunks = tokens.len().div_ceil(BATCH_MAX);
        for (i, part) in tokens.chunks(BATCH_MAX).enumerate() {
            let head = match rows {
                HeadRows::Last if i + 1 < chunks => HeadRows::None,
                other => other,
            };
            let mut streams =
                Vec::with_capacity(part.len() * self.model.hp.n_stream * self.model.hp.n_embd);
            for &t in part {
                let x = self.model.embed(t).map_err(|e| fail(e.to_string()))?;
                for _ in 0..self.model.hp.n_stream {
                    streams.extend_from_slice(&x);
                }
            }
            self.graph.set_head_rows(head);
            self.graph.set_streams(&streams)?;
            if let Some(at) = self.fail_at {
                let model = &self.model;
                self.graph.run_with(&mut |il, logits, latent| {
                    (il != at)
                        .then(|| model.moe_host_reference(il, logits, latent))
                        .flatten()
                })?;
            } else if self.graph.expert_stats().is_some() {
                self.graph.run_stored(&self.model)?;
            } else {
                let model = &self.model;
                self.graph.run_with(&mut |il, logits, latent| {
                    model.moe_host_reference(il, logits, latent)
                })?;
            }
            if head != HeadRows::None {
                let logits = self.graph.logits()?;
                if logits.iter().any(|v| !v.is_finite()) {
                    return Err(fail("non-finite logits".into()));
                }
                out.extend(logits);
            }
        }
        Ok(out)
    }

    /// The sequence's state as the CPU engine holds it (S27-R042).
    ///
    /// # Errors
    /// [`VkError`] for a failed sequence or a device failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let seq = self.seq.borrow();
        seq.usable().map_err(fail)?;
        let mut layers = Vec::with_capacity(self.model.hp.n_layer);
        for il in 0..self.model.hp.n_layer {
            layers.push(if self.model.is_attention(il) {
                let a = self.graph.attn_state(il)?;
                attn_layer(a.keys, a.values, a.index, self.model.hp.idx_dim)
            } else {
                LayerState::Linear(self.graph.state(il)?)
            });
        }
        Ok(SeqState {
            pos: u32::try_from(seq.pos()).map_err(|e| fail(e.to_string()))?,
            layers,
        })
    }

    /// Puts a CPU engine's state on the card, replacing the sequence's.
    ///
    /// # Errors
    /// [`VkError`]: a state that does not fit changes nothing; a device failure leaves the sequence failed.
    pub fn set_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        check_state(&self.model, st, self.seq.borrow().cells()).map_err(fail)?;
        self.seq.get_mut().fail();
        for (il, layer) in st.layers.iter().enumerate() {
            match layer {
                LayerState::Linear(s) => self.graph.set_state(il, s)?,
                other => {
                    let r = attn_rows(other).map_err(fail)?;
                    self.graph.set_attn_state(il, (r.keys, r.values, r.index))?;
                }
            }
        }
        self.seq.get_mut().restart(st.pos as usize);
        Ok(())
    }

    fn gdp_and_kv_bytes(&self) -> (u64, u64) {
        let hp = &self.model.hp;
        let attn = (0..hp.n_layer)
            .filter(|&il| self.model.is_attention(il))
            .count();
        let history = hp.conv_kernel.saturating_sub(1) * hp.conv_dim();
        let gdp = (hp.n_layer - attn) * (hp.gdp_state_len() + history) * 4;
        let kv = attn * self.pos() * (2 * hp.head_dim + hp.idx_dim) * 4;
        (gdp as u64, kv as u64)
    }
}

impl VkEngine for NemoVk {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.run(&[token], HeadRows::Last)
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError> {
        self.run(tokens, HeadRows::None).map(|_| ())
    }

    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.run(tokens, HeadRows::All)
    }

    fn prefill_piece(&self) -> usize {
        PREFILL_PIECE
    }

    fn reset(&mut self) -> Result<(), VkError> {
        self.seq.get_mut().fail();
        self.graph.vulkan().settle()?;
        self.graph.reset()?;
        self.seq.get_mut().restart(0);
        Ok(())
    }

    fn vocab(&self) -> usize {
        self.model.hp.n_vocab
    }

    fn layer_count(&self) -> usize {
        self.model.hp.n_layer
    }

    fn kv_usage(&self) -> KvUsage {
        KvUsage {
            device: Some(self.gdp_and_kv_bytes().1),
            host: None,
        }
    }

    fn recurrent_usage(&self) -> KvUsage {
        KvUsage {
            device: Some(self.gdp_and_kv_bytes().0),
            host: None,
        }
    }

    fn slot_estimate(&self) -> usize {
        let (gdp, kv) = self.gdp_and_kv_bytes();
        usize::try_from(gdp + kv + 1024).unwrap_or(usize::MAX)
    }

    fn slot_snapshot(&self, ids: &[u32], logits: &[f32]) -> Result<SlotEncoder, VkError> {
        let state = self.state()?;
        let (id, ids, logits) = (self.id.clone(), ids.to_vec(), logits.to_vec());
        Ok(Box::new(move || {
            Slot::encode_nemochonk(&id, &ids, &state, &logits)
        }))
    }

    fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        Ok(self.slot_snapshot(ids, logits)?())
    }

    fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| fail(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_nemochonk(&self.model)
            .map_err(|e| fail(e.to_string()))?;
        self.set_state(&st)?;
        Ok((ids, logits))
    }

    fn expert_tier(&self) -> Option<&dyn ExpertTier> {
        Some(self)
    }

    fn expert_tier_mut(&mut self) -> Option<&mut dyn ExpertTier> {
        Some(self)
    }

    fn rollback_point(&self) -> Option<&dyn Rollback> {
        Some(self)
    }

    fn rollback_point_mut(&mut self) -> Option<&mut dyn Rollback> {
        Some(self)
    }
}

impl Rollback for NemoVk {
    fn mark(&self) -> Result<(), VkError> {
        let mut seq = self.seq.borrow_mut();
        seq.usable().map_err(fail)?;
        seq.forget_mark();
        self.graph.mark()?;
        seq.mark().map_err(fail)
    }

    fn rollback(&mut self) -> Result<(), VkError> {
        let cells = self.seq.get_mut().rollback_point().map_err(fail)?;
        self.seq.get_mut().fail();
        self.graph.rollback(cells)?;
        let seq = self.seq.get_mut();
        seq.resume();
        seq.rolled_back();
        Ok(())
    }
}

/// The store is one allocation, so a smaller budget drops all of it (S27-R046).
impl ExpertTier for NemoVk {
    fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }
    fn expert_slots(&self) -> usize {
        0
    }
    fn expert_resident_slots(&self) -> usize {
        self.expert_stats()
            .map_or(0, |s| usize::try_from(s.experts_resident).unwrap_or(0))
    }
    fn expert_residency(&self) -> (Vec<bool>, Vec<bool>) {
        (Vec::new(), Vec::new())
    }
    fn preload_hottest(&self, _scores: &[u64], _max_experts: usize) -> Result<usize, VkError> {
        Ok(0)
    }
    fn expert_cache_capacity_bytes(&self) -> u64 {
        self.graph.store_bytes().0
    }
    fn expert_total_bytes(&self) -> u64 {
        if self.expert_stats().is_some() {
            self.experts_total
        } else {
            0
        }
    }
    fn expert_held_bytes(&self) -> u64 {
        self.graph.store_bytes().1
    }
    fn resize_expert_cache_bytes(&mut self, budget: u64) -> Result<(u64, u64), VkError> {
        if budget < self.graph.store_bytes().0 {
            return Ok((self.graph.drop_store(), 0));
        }
        // a store that may come back is sized by the free memory then, not by the governor's step
        if budget > 0 {
            self.graph.allow_store(self.store_cap);
        }
        Ok((0, 0))
    }
    fn device_memory_bytes(&self) -> Option<(u64, u64)> {
        self.graph.vulkan().memory_budget_now()
    }
    fn device_free_bytes(&self) -> Option<u64> {
        self.graph.vulkan().free_bytes_now()
    }
    fn take_expert_stats(&self) -> ExpertStats {
        ExpertStats::default()
    }
    fn take_route_counts(&self) -> Vec<u64> {
        Vec::new()
    }
    fn route_counts_snapshot(&self) -> Vec<u64> {
        Vec::new()
    }
    fn adapt_from_counts(&mut self, _counts: &[u64], _max_swaps: usize) -> Result<usize, VkError> {
        Ok(0)
    }
}
