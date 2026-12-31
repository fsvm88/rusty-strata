//! `gpt-oss`'s MXFP4 experts in a resizable pool (ADR 0063 part 2). The kernels find an expert's weights at
//! `id * slot` in one stacked buffer per projection, so the pool is a stack of fewer slots and the caller passes slot
//! numbers where the kernels take ids. With a slot for every expert, slot and id are the same number, which the
//! shader-routed paths need. The bookkeeping is one [`ExpertPool`] per layer, pooling slot numbers.

use std::cell::{Ref, RefCell};

use strata_engine::expert_plan::ExpertStats;
use strata_gguf::{GgmlType, GgufSet};

use crate::expert_pool::ExpertPool;
use crate::pooled::{Routed, TierPool};
use crate::{VkError, Vulkan};

/// One projection of a layer's experts: `rows` rows of `nb` 20-byte blocks per slot.
pub(crate) struct MxMat {
    pub(crate) buf: crate::Buffer,
    pub(crate) rows: usize,
    pub(crate) nb: usize,
    pub(crate) slot_words: usize,
}

/// A layer's three projections.
pub(crate) struct MxStack {
    pub(crate) gate: MxMat,
    pub(crate) up: MxMat,
    pub(crate) down: MxMat,
}

struct MxLayer {
    stack: MxStack,
    pool: ExpertPool<usize>,
    /// Slots handed out so far.
    next: usize,
}

/// The MXFP4 experts of every layer.
pub(crate) struct MxPool {
    n_expert: usize,
    /// `(tensor, cols, rows)` of gate, up and down, per layer.
    tensors: Vec<[(String, usize, usize); 3]>,
    /// Slots per layer.
    slots: std::cell::Cell<usize>,
    layers: RefCell<Vec<MxLayer>>,
}

/// Expert `id`'s blocks of an MXFP4 tensor, repacked from 17 bytes to the kernel's 20 (the scale as f32 bits).
fn pack(
    set: &GgufSet,
    (name, cols, rows): &(String, usize, usize),
    n_expert: usize,
    id: usize,
) -> Result<Vec<u8>, VkError> {
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let per_expert = rows * (cols / 32) * 17;
    let slice = data
        .get(id * per_expert..(id + 1) * per_expert)
        .ok_or_else(|| {
            VkError::new(format!(
                "{name}: {} bytes, want at least {}",
                data.len(),
                per_expert * n_expert
            ))
        })?;
    let mut packed = Vec::with_capacity(rows * (cols / 32) * 20);
    for block in slice.as_chunks::<17>().0 {
        let scale = strata_gguf::vecdot::e8m0_to_f32_half(block[0]);
        packed.extend_from_slice(&scale.to_bits().to_le_bytes());
        packed.extend_from_slice(&block[1..]);
    }
    Ok(packed)
}

/// Device bytes of one expert of a layer.
fn expert_bytes(t: &[(String, usize, usize); 3]) -> u64 {
    t.iter()
        .map(|(_, cols, rows)| (rows * (cols / 32) * 20) as u64)
        .sum()
}

fn mx_mat(vk: &Vulkan, cols: usize, rows: usize, slots: usize) -> Result<MxMat, VkError> {
    let nb = cols / 32;
    Ok(MxMat {
        buf: vk.buffer((slots * rows * nb * 20) as u64)?,
        rows,
        nb,
        slot_words: rows * nb * 5,
    })
}

impl MxPool {
    /// Stacks sized for `budget` bytes, empty. `ff` rows of `e` columns for gate and up, `e` rows of `ff` for down.
    pub(crate) fn new(
        vk: &Vulkan,
        set: &GgufSet,
        (n_layer, e, ff, n_expert): (usize, usize, usize, usize),
        budget: u64,
    ) -> Result<Self, VkError> {
        let mut tensors = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let of = |n: &str, cols: usize, rows: usize| {
                let name = format!("blk.{il}.ffn_{n}_exps.weight");
                let info = set
                    .tensor_info(&name)
                    .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
                if info.ty != GgmlType::Mxfp4 {
                    return Err(VkError::new(format!(
                        "{name}: {:?} is not MXFP4 on the MXFP4 expert path",
                        info.ty
                    )));
                }
                if info.dims != [cols as u64, rows as u64, n_expert as u64] {
                    return Err(VkError::new(format!(
                        "{name}: dims {:?}, want [{cols}, {rows}, {n_expert}]",
                        info.dims
                    )));
                }
                if !cols.is_multiple_of(32) {
                    return Err(VkError::new(format!(
                        "{name}: {cols} columns is not whole 32-value blocks"
                    )));
                }
                Ok((name, cols, rows))
            };
            tensors.push([of("gate", e, ff)?, of("up", e, ff)?, of("down", ff, e)?]);
        }
        let this = Self {
            n_expert,
            tensors,
            slots: std::cell::Cell::new(0),
            layers: RefCell::new(Vec::new()),
        };
        let slots = this.slots_for(budget);
        this.allocate(vk, slots)?;
        Ok(this)
    }

    fn layer_bytes(&self) -> u64 {
        self.tensors.iter().map(expert_bytes).sum()
    }

    /// Slots per layer under `budget`: every layer the same, one at least.
    fn slots_for(&self, budget: u64) -> usize {
        let per = self.layer_bytes().max(1);
        usize::try_from(budget / per)
            .unwrap_or(usize::MAX)
            .clamp(1, self.n_expert.max(1))
    }

    /// Replaces the stacks with empty ones of `slots` slots, the old ones freed first.
    fn allocate(&self, vk: &Vulkan, slots: usize) -> Result<(), VkError> {
        let mut layers = self.layers.borrow_mut();
        layers.clear();
        self.slots.set(0);
        for t in &self.tensors {
            let stack = MxStack {
                gate: mx_mat(vk, t[0].1, t[0].2, slots)?,
                up: mx_mat(vk, t[1].1, t[1].2, slots)?,
                down: mx_mat(vk, t[2].1, t[2].2, slots)?,
            };
            let bytes = expert_bytes(t);
            layers.push(MxLayer {
                stack,
                pool: ExpertPool::new(self.n_expert, vec![bytes], slots as u64 * bytes),
                next: 0,
            });
        }
        self.slots.set(slots);
        Ok(())
    }

    /// Writes expert `id` into the slot it gets: the evicted one, its own when there is one per expert, else the next.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, file, the layer's tensors and stack, the slot rule and the expert are all in scope"
    )]
    fn write(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        il: usize,
        stack: &MxStack,
        next: &mut usize,
        id: usize,
        recycle: Option<usize>,
    ) -> Result<usize, VkError> {
        let slots = self.slots.get();
        let slot = recycle.unwrap_or_else(|| {
            if slots == self.n_expert {
                id
            } else {
                *next += 1;
                *next - 1
            }
        });
        if slot >= slots {
            return Err(VkError::new(format!("no slot {slot} of {slots}")));
        }
        let t = &self.tensors[il];
        let parts = [
            pack(set, &t[0], self.n_expert, id)?,
            pack(set, &t[1], self.n_expert, id)?,
            pack(set, &t[2], self.n_expert, id)?,
        ];
        let mats = [&stack.gate, &stack.up, &stack.down];
        let writes: Vec<_> = mats
            .iter()
            .zip(&parts)
            .map(|(m, p)| (&m.buf, (slot * m.slot_words * 4) as u64, p.as_slice()))
            .collect();
        vk.upload_many(&writes)?;
        Ok(slot)
    }

    /// Whether every expert is resident, each in the slot of its number: what the shader-routed paths need.
    pub(crate) fn is_full(&self) -> bool {
        self.slots.get() == self.n_expert && self.layers.borrow().iter().all(|l| l.pool.is_full())
    }

    /// The stacks of layer `il`.
    pub(crate) fn stack(&self, il: usize) -> Ref<'_, MxStack> {
        Ref::map(self.layers.borrow(), |l| &l[il].stack)
    }

    /// As [`crate::pooled::Experts::run_batches`], giving each expert's slot.
    pub(crate) fn run_batches(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        il: usize,
        routed: &Routed,
        mut run: impl FnMut(&MxStack, &[(usize, usize)], bool) -> Result<(), VkError>,
    ) -> Result<(), VkError> {
        let ids = routed.ids();
        {
            let mut layers = self.layers.borrow_mut();
            for &id in &ids {
                for _ in 0..routed.span(id).1 {
                    layers[il].pool.count_routes(0, &[id]);
                }
            }
        }
        let batches = self.layers.borrow()[il].pool.batches(0, &ids);
        for (n, batch) in batches.iter().enumerate() {
            {
                let mut layers = self.layers.borrow_mut();
                let MxLayer { stack, pool, next } = &mut layers[il];
                pool.ensure(0, batch, |_, id, old| {
                    self.write(vk, set, il, stack, next, id, old)
                })?;
            }
            let layers = self.layers.borrow();
            let held: Vec<(usize, usize)> = batch
                .iter()
                .filter_map(|&id| Some((id, *layers[il].pool.get(0, id)?)))
                .collect();
            if held.len() != batch.len() {
                return Err(VkError::new(
                    "an expert of the batch is not resident".into(),
                ));
            }
            run(&layers[il].stack, &held, n + 1 == batches.len())?;
        }
        Ok(())
    }

    fn flat(&self, per_layer: impl Fn(&ExpertPool<usize>) -> Vec<bool>) -> Vec<bool> {
        self.layers
            .borrow()
            .iter()
            .flat_map(|l| per_layer(&l.pool))
            .collect()
    }
}

impl TierPool for MxPool {
    fn n_expert(&self) -> usize {
        self.n_expert
    }
    fn slots(&self) -> usize {
        self.slots.get() * self.tensors.len()
    }
    fn resident(&self) -> usize {
        self.layers.borrow().iter().map(|l| l.pool.resident()).sum()
    }
    fn residency(&self) -> Vec<bool> {
        self.flat(ExpertPool::residency)
    }
    fn capacity_bytes(&self) -> u64 {
        self.slots.get() as u64 * self.layer_bytes()
    }
    fn total_bytes(&self) -> u64 {
        self.n_expert as u64 * self.layer_bytes()
    }
    /// New stacks of the new size, empty: the experts load again on demand or through a fill.
    fn resize(&self, vk: &Vulkan, budget: u64) -> Result<(u64, u64), VkError> {
        let slots = self.slots_for(budget);
        let before = self.capacity_bytes();
        if slots == self.slots.get() {
            return Ok((0, 0));
        }
        self.allocate(vk, slots)?;
        let after = self.capacity_bytes();
        Ok((before.saturating_sub(after), after.saturating_sub(before)))
    }
    fn fill(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        order: &[usize],
        max: usize,
    ) -> Result<usize, VkError> {
        let mut loaded = 0;
        let mut layers = self.layers.borrow_mut();
        for &flat in order {
            if loaded == max {
                break;
            }
            let (il, id) = (flat / self.n_expert, flat % self.n_expert);
            let Some(MxLayer { stack, pool, next }) = layers.get_mut(il) else {
                continue;
            };
            loaded += pool.fill([id], 1, |_, id, old| {
                self.write(vk, set, il, stack, next, id, old)
            })?;
        }
        Ok(loaded)
    }
    fn adapt(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<usize, VkError> {
        let mut swaps = 0;
        let mut layers = self.layers.borrow_mut();
        for (il, (l, c)) in layers
            .iter_mut()
            .zip(counts.chunks(self.n_expert))
            .enumerate()
        {
            let MxLayer { stack, pool, next } = l;
            swaps += pool.adapt(c, max_swaps - swaps, |_, id, old| {
                self.write(vk, set, il, stack, next, id, old)
            })?;
        }
        Ok(swaps)
    }
    fn take_stats(&self) -> ExpertStats {
        let mut total = ExpertStats::default();
        for l in self.layers.borrow_mut().iter_mut() {
            let s = l.pool.take_stats();
            total.hits += s.hits;
            total.misses += s.misses;
            total.read_bytes += s.read_bytes;
        }
        total
    }
    fn take_route_counts(&self) -> Vec<u64> {
        self.layers
            .borrow_mut()
            .iter_mut()
            .flat_map(|l| l.pool.take_route_counts())
            .collect()
    }
    fn route_counts(&self) -> Vec<u64> {
        self.layers
            .borrow()
            .iter()
            .flat_map(|l| l.pool.route_counts())
            .collect()
    }
}
