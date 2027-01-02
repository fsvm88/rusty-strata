//! `gpt-oss`'s MXFP4 experts in a resizable pool (ADR 0063 part 2). The kernels find an expert's weights at
//! `id * slot` in one stacked buffer per projection, so the pool is a stack of fewer slots and the caller passes slot
//! numbers where the kernels take ids. With a slot for every expert, slot and id are the same number, which the
//! shader-routed paths need. The bookkeeping is one [`ExpertPool`] per layer, pooling slot numbers.

use std::cell::{Ref, RefCell};

use strata_engine::expert_plan::ExpertStats;
use strata_gguf::{GgmlType, GgufSet};

use crate::expert_pool::ExpertPool;
use crate::pooled::{Routed, TierPool};
use crate::{Bind, VkError, Vulkan};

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
    /// `None` only after the card refused every size: made again at the next use.
    stack: Option<MxStack>,
    pool: ExpertPool<usize>,
    /// Slots in the stacks. A resize that failed part way leaves layers of different sizes.
    slots: usize,
    /// Slots nobody holds, the lowest last.
    free: Vec<usize>,
}

/// The MXFP4 experts of every layer.
pub(crate) struct MxPool {
    n_expert: usize,
    /// `(tensor, cols, rows)` of gate, up and down, per layer.
    tensors: Vec<[(String, usize, usize); 3]>,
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
    #[cfg(test)]
    crate::fault(strata_testkit::faults::Fault::ExpertNoMemory)?;
    Ok(MxMat {
        buf: vk.buffer((slots * rows * nb * 20) as u64)?,
        rows,
        nb,
        slot_words: rows * nb * 5,
    })
}

fn mx_stack(
    vk: &Vulkan,
    t: &[(String, usize, usize); 3],
    slots: usize,
) -> Result<MxStack, VkError> {
    Ok(MxStack {
        gate: mx_mat(vk, t[0].1, t[0].2, slots)?,
        up: mx_mat(vk, t[1].1, t[1].2, slots)?,
        down: mx_mat(vk, t[2].1, t[2].2, slots)?,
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
            layers: RefCell::new(Vec::new()),
        };
        crate::make_room::fit(
            vk,
            budget,
            this.total_bytes(),
            this.layer_bytes(),
            VkError::short_bytes,
            |budget| this.allocate(vk, this.slots_for(budget)),
        )?;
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

    /// Gives every layer empty stacks of `slots` slots.
    fn allocate(&self, vk: &Vulkan, slots: usize) -> Result<(), VkError> {
        let mut layers = self.layers.borrow_mut();
        layers.clear();
        for t in &self.tensors {
            let stack = mx_stack(vk, t, slots);
            // a size that does not fit leaves no layers: the next, smaller one starts over
            let stack = stack.inspect_err(|_| layers.clear())?;
            let bytes = expert_bytes(t);
            layers.push(MxLayer {
                stack: Some(stack),
                pool: ExpertPool::new(self.n_expert, vec![bytes], slots as u64 * bytes),
                slots,
                free: (0..slots).rev().collect(),
            });
        }
        Ok(())
    }

    /// Writes expert `id` into the slot it gets: its own number when there is a slot per expert, else the evicted
    /// one or a free one. A failed write leaves the slot free.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, file, the layer's tensors, stacks and slots, and the expert are all in scope"
    )]
    fn write(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        il: usize,
        stack: &MxStack,
        slots: usize,
        free: &mut Vec<usize>,
        id: usize,
        recycle: Option<usize>,
    ) -> Result<usize, VkError> {
        let slot = if slots == self.n_expert {
            free.retain(|&s| s != id);
            id
        } else {
            recycle
                .or_else(|| free.pop())
                .ok_or_else(|| VkError::new("no free expert slot".into()))?
        };
        let done = (|| {
            let t = &self.tensors[il];
            let parts = [
                pack(set, &t[0], self.n_expert, id)?,
                pack(set, &t[1], self.n_expert, id)?,
                pack(set, &t[2], self.n_expert, id)?,
            ];
            let writes: Vec<_> = [&stack.gate, &stack.up, &stack.down]
                .iter()
                .zip(&parts)
                .map(|(m, p)| (&m.buf, (slot * m.slot_words * 4) as u64, p.as_slice()))
                .collect();
            vk.upload_many(&writes)
        })();
        match done {
            Ok(()) => Ok(slot),
            Err(e) => {
                free.push(slot);
                Err(e)
            }
        }
    }

    /// Stacks for a layer that has none, of its size or as much of it as the card admits.
    fn remake(
        &self,
        vk: &Vulkan,
        layer: &mut MxLayer,
        t: &[(String, usize, usize); 3],
        slots: usize,
    ) -> Result<(), VkError> {
        let bytes = expert_bytes(t);
        let of = |budget: u64| {
            usize::try_from(budget / bytes.max(1))
                .unwrap_or(usize::MAX)
                .clamp(1, slots)
        };
        let (stack, budget) = crate::make_room::fit(
            vk,
            slots as u64 * bytes,
            slots as u64 * bytes,
            bytes,
            VkError::short_bytes,
            |budget| mx_stack(vk, t, of(budget)),
        )?;
        let slots = of(budget);
        layer.pool.set_budget(slots as u64 * bytes);
        layer.stack = Some(stack);
        layer.slots = slots;
        layer.free = (0..slots).rev().collect();
        Ok(())
    }

    /// Stacks of `slots` slots per layer, one layer at a time: the least recently used experts that no longer fit are
    /// dropped and the others copied over on the card. A resize that cannot hold both stacks frees the old stacks of
    /// this layer and of every layer still to be resized (one layer's may not cover what the card lacks), then gives
    /// each what is admitted; their experts load again on demand (S19-R184).
    fn restack(&self, vk: &Vulkan, slots: usize) -> Result<(), VkError> {
        let mut layers = self.layers.borrow_mut();
        for il in 0..layers.len() {
            let (done, t) = (&mut layers[il], &self.tensors[il]);
            if done.slots == slots && done.stack.is_some() {
                continue;
            }
            if done.stack.is_none() {
                self.remake(vk, done, t, slots)?;
                continue;
            }
            let bytes = expert_bytes(t);
            // both stacks are held for the copy
            let copied = mx_stack(vk, t, slots).and_then(|new| {
                done.pool.set_budget(slots as u64 * bytes);
                self.copy_experts(vk, done, &new, slots).map(|to| (new, to))
            });
            match copied {
                Ok((new, to)) => {
                    let mut free: Vec<usize> = (0..slots).rev().collect();
                    free.retain(|s| !to.contains(s));
                    for ((_, slot), to) in done.pool.weights_mut().zip(to) {
                        *slot = to;
                    }
                    done.stack = Some(new);
                    done.slots = slots;
                    done.free = free;
                }
                Err(e) if e.out_of_memory() => {
                    let before = vk.free_bytes_now();
                    let mut given = 0;
                    for (layer, t) in layers.iter_mut().zip(&self.tensors).skip(il) {
                        if layer.slots != slots && layer.stack.take().is_some() {
                            given += layer.slots as u64 * expert_bytes(t);
                            layer.pool.set_budget(0);
                        }
                    }
                    crate::pooled::wait_freed(vk, before, given);
                    self.remake(vk, &mut layers[il], t, slots)?;
                }
                Err(e) => {
                    done.pool.set_budget(done.slots as u64 * bytes);
                    let held: Vec<usize> = done.pool.weights_mut().map(|(_, s)| *s).collect();
                    done.free = (0..done.slots)
                        .rev()
                        .filter(|s| !held.contains(s))
                        .collect();
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Copies the resident experts of `layer` into `new`, of `slots` slots. Returns the slot each got, in the pool's
    /// order: the one of its number when there is a slot per expert.
    fn copy_experts(
        &self,
        vk: &Vulkan,
        layer: &mut MxLayer,
        new: &MxStack,
        slots: usize,
    ) -> Result<Vec<usize>, VkError> {
        let held: Vec<(usize, usize)> = layer
            .pool
            .weights_mut()
            .map(|(id, slot)| (id, *slot))
            .collect();
        let to: Vec<usize> = if slots == self.n_expert {
            held.iter().map(|&(id, _)| id).collect()
        } else {
            (0..slots).take(held.len()).collect()
        };
        if to.len() != held.len() {
            return Err(VkError::new("more experts than slots".into()));
        }
        if held.is_empty() {
            return Ok(to);
        }
        let Some(stack) = layer.stack.as_ref() else {
            return Err(VkError::new("a layer without stacks holds experts".into()));
        };
        let mut rec = vk.record()?;
        for (&(_, from), &to) in held.iter().zip(&to) {
            for (old, new) in [
                (&stack.gate, &new.gate),
                (&stack.up, &new.up),
                (&stack.down, &new.down),
            ] {
                let len = (old.slot_words * 4) as u64;
                vk.copy_range(
                    &mut rec,
                    Bind::range(&old.buf, from as u64 * len, len),
                    Bind::range(&new.buf, to as u64 * len, len),
                    len,
                );
            }
        }
        vk.barrier(&mut rec);
        let done = vk.finish(&rec).and_then(|()| vk.submit(&rec));
        vk.free_recorder(rec);
        done.map(|()| to)
    }

    /// Whether every expert is resident, each in the slot of its number: what the shader-routed paths need.
    pub(crate) fn is_full(&self) -> bool {
        self.layers
            .borrow()
            .iter()
            .all(|l| l.slots == self.n_expert && l.pool.is_full())
    }

    /// The stacks of layer `il`.
    pub(crate) fn stack(&self, il: usize) -> Result<Ref<'_, MxStack>, VkError> {
        Ref::filter_map(self.layers.borrow(), |l| l.get(il)?.stack.as_ref())
            .map_err(|_| VkError::new(format!("layer {il} has no expert stacks")))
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
        {
            let mut layers = self.layers.borrow_mut();
            let layer = &mut layers[il];
            if layer.stack.is_none() {
                self.remake(vk, layer, &self.tensors[il], layer.slots)?;
            }
        }
        let batches = self.layers.borrow()[il].pool.batches(0, &ids);
        for (n, batch) in batches.iter().enumerate() {
            {
                let mut layers = self.layers.borrow_mut();
                let MxLayer {
                    stack,
                    pool,
                    slots,
                    free,
                } = &mut layers[il];
                let Some(stack) = stack.as_ref() else {
                    return Err(VkError::new(format!("layer {il} has no expert stacks")));
                };
                pool.ensure(0, batch, |_, id, old| {
                    self.write(vk, set, il, stack, *slots, free, id, old)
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
            let Some(stack) = layers[il].stack.as_ref() else {
                return Err(VkError::new(format!("layer {il} has no expert stacks")));
            };
            run(stack, &held, n + 1 == batches.len())?;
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
        self.layers.borrow().iter().map(|l| l.slots).sum()
    }
    fn resident(&self) -> usize {
        self.layers.borrow().iter().map(|l| l.pool.resident()).sum()
    }
    fn residency(&self) -> Vec<bool> {
        self.flat(ExpertPool::residency)
    }
    fn capacity_bytes(&self) -> u64 {
        self.layers
            .borrow()
            .iter()
            .zip(&self.tensors)
            .filter(|(l, _)| l.stack.is_some())
            .map(|(l, t)| l.slots as u64 * expert_bytes(t))
            .sum()
    }
    // the stacks are allocated whole, filled or not
    fn held_bytes(&self) -> u64 {
        self.capacity_bytes()
    }
    fn total_bytes(&self) -> u64 {
        self.n_expert as u64 * self.layer_bytes()
    }
    /// Stacks of the new size that keep what fits; a grow's new slots load on demand or through a fill.
    fn resize(&self, vk: &Vulkan, budget: u64) -> Result<(u64, u64), VkError> {
        let slots = self.slots_for(budget);
        let before = self.capacity_bytes();
        if self
            .layers
            .borrow()
            .iter()
            .all(|l| l.slots == slots && l.stack.is_some())
        {
            return Ok((0, 0));
        }
        let free = vk.free_bytes_now();
        self.restack(vk, slots)?;
        let after = self.capacity_bytes();
        let freed = before.saturating_sub(after);
        crate::pooled::wait_freed(vk, free, freed);
        Ok((freed, after.saturating_sub(before)))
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
            let Some(MxLayer {
                stack,
                pool,
                slots,
                free,
            }) = layers.get_mut(il)
            else {
                continue;
            };
            let Some(stack) = stack.as_ref() else {
                continue;
            };
            loaded += pool.fill([id], 1, |_, id, old| {
                self.write(vk, set, il, stack, *slots, free, id, old)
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
            let MxLayer {
                stack,
                pool,
                slots,
                free,
            } = l;
            let Some(stack) = stack.as_ref() else {
                continue;
            };
            swaps += pool.adapt(c, max_swaps - swaps, |_, id, old| {
                self.write(vk, set, il, stack, *slots, free, id, old)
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

#[cfg(test)]
mod tests {
    use strata_gguf::GgufSet;
    use strata_testkit::faults::{self, Fault};
    use strata_testkit::{self as testkit, require};

    use crate::{GptOssVk, VkEngine, Vulkan};

    const PROMPT: [u32; 12] = [7, 19, 3, 42, 11, 5, 23, 31, 2, 17, 13, 29];

    fn rows(e: &mut dyn VkEngine) -> Vec<Vec<f32>> {
        e.reset().unwrap();
        e.prefill(&PROMPT).unwrap();
        vec![e.step(42).unwrap(), e.step(7).unwrap()]
    }

    /// The full pool routes in the shader and a smaller one on the host, which differ in the last bits.
    fn same(e: &mut dyn VkEngine, want: &[Vec<f32>], what: &str) {
        for (g, w) in rows(e).iter().zip(want) {
            assert_eq!(g.len(), w.len(), "{what}");
            for (x, y) in g.iter().zip(w) {
                let err = (x - y).abs() / y.abs().max(1.0);
                assert!(err < 2e-5, "{what}: {err:e}");
            }
        }
    }

    fn resize(e: &mut dyn VkEngine, budget: u64) -> Result<(u64, u64), crate::VkError> {
        e.expert_tier_mut()
            .unwrap()
            .resize_expert_cache_bytes(budget)
    }

    /// A resize that fails at the second layer, having resized the first, leaves a pool that still computes the same
    /// and takes the next resize. `skip` lets the first layer's calls of `kind` through.
    fn survives(kind: Fault, skip: usize, recovers: bool) {
        if Vulkan::new().is_err() {
            require::missing("vulkan", "no Vulkan device");
            return;
        }
        let _one = faults::lock();
        let opts = testkit::GptOssOpts {
            mxfp4: true,
            ..testkit::GptOssOpts::default()
        };
        let set = GgufSet::from_bytes(testkit::tiny_gptoss_opts(11, &opts)).unwrap();
        let mut e = GptOssVk::open_pooled(&set, 32, u64::MAX).unwrap();
        let want = rows(&mut e);
        let total = e.expert_tier().unwrap().expert_total_bytes();
        let all = e.expert_tier().unwrap().expert_resident_slots();

        for (from, to) in [(total, total / 3), (total / 3, total)] {
            resize(&mut e, from).unwrap();
            e.expert_tier_mut()
                .unwrap()
                .preload_hottest(&[], usize::MAX)
                .unwrap();
            faults::arm(kind, skip, 1);
            let failed = resize(&mut e, to);
            assert_eq!(faults::disarm(), 1, "the fault was not reached");
            assert_eq!(failed.is_ok(), recovers, "{failed:?}");
            same(&mut e, &want, "after a failed resize");

            resize(&mut e, total).unwrap();
            let tier = e.expert_tier_mut().unwrap();
            tier.preload_hottest(&[], usize::MAX).unwrap();
            assert_eq!(tier.expert_resident_slots(), all);
            assert_eq!(tier.expert_cache_capacity_bytes(), total);
            same(&mut e, &want, "after the next resize");
        }
    }

    // covers S19-R184: a grow that cannot hold both stacks of a layer frees the old one and still gets there
    #[test]
    fn a_grow_refused_beside_the_old_stack_frees_it_first() {
        if Vulkan::new().is_err() {
            require::missing("vulkan", "no Vulkan device");
            return;
        }
        let _one = faults::lock();
        let opts = testkit::GptOssOpts {
            mxfp4: true,
            ..testkit::GptOssOpts::default()
        };
        let set = GgufSet::from_bytes(testkit::tiny_gptoss_opts(11, &opts)).unwrap();
        let mut e = GptOssVk::open_pooled(&set, 32, u64::MAX).unwrap();
        let want = rows(&mut e);
        let total = e.expert_tier().unwrap().expert_total_bytes();
        resize(&mut e, total / 3).unwrap();
        faults::arm(Fault::ExpertNoMemory, 0, 1);
        resize(&mut e, total).unwrap();
        assert_eq!(faults::disarm(), 1, "the fault was not reached");
        assert_eq!(
            e.expert_tier().unwrap().expert_cache_capacity_bytes(),
            total
        );
        same(&mut e, &want, "after the grow");
    }

    // covers S19-R184: nothing admitted for a while; the next resize to the same size gives every layer its stack back
    #[test]
    fn a_layer_left_without_a_stack_is_remade_by_the_next_resize() {
        if Vulkan::new().is_err() {
            require::missing("vulkan", "no Vulkan device");
            return;
        }
        let _one = faults::lock();
        let opts = testkit::GptOssOpts {
            mxfp4: true,
            ..testkit::GptOssOpts::default()
        };
        let set = GgufSet::from_bytes(testkit::tiny_gptoss_opts(11, &opts)).unwrap();
        let mut e = GptOssVk::open_pooled(&set, 32, u64::MAX).unwrap();
        let want = rows(&mut e);
        let total = e.expert_tier().unwrap().expert_total_bytes();
        faults::arm(Fault::ExpertNoMemory, 0, 1000);
        assert!(resize(&mut e, total / 3).is_err());
        assert!(faults::disarm() > 1);
        // the memory of every layer still to be shrunk was given back, not only the first one's
        assert_eq!(e.expert_tier().unwrap().expert_cache_capacity_bytes(), 0);
        resize(&mut e, total / 3).unwrap();
        same(&mut e, &want, "after the refusals stop");
    }

    // covers S19-R172, S19-R184
    #[test]
    fn a_resize_that_cannot_allocate_leaves_a_working_pool() {
        survives(Fault::ExpertNoMemory, 3, true);
    }

    // covers S19-R172
    #[test]
    fn a_resize_whose_copy_fails_leaves_a_working_pool() {
        survives(Fault::Record, 1, false);
    }
}
