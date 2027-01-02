//! The bookkeeping of a resizable routed-expert pool (ADR 0063 part 2, S19-R172): which experts are resident under a
//! byte budget, what to evict, how to batch a step that needs more than fit, and the counters. No device code: `W` is
//! whatever holds one expert's weights, and the caller's loader fills it.

use strata_engine::expert_plan::ExpertStats;

use crate::make_room::ATTEMPTS;

struct Held<W> {
    weights: W,
    used: u64,
}

/// Puts the halves of a `batch` the card had no room for at the front of `queue` (S19-R185); `false` when it is a single
/// expert, which cannot be split.
pub(crate) fn halve(queue: &mut std::collections::VecDeque<Vec<usize>>, batch: &[usize]) -> bool {
    if batch.len() < 2 {
        return false;
    }
    let (first, second) = batch.split_at(batch.len().div_ceil(2));
    queue.push_front(second.to_vec());
    queue.push_front(first.to_vec());
    true
}

/// Experts are addressed `(layer, id)`; flat indices are `layer * n_expert + id`.
pub(crate) struct ExpertPool<W> {
    n_expert: usize,
    /// Device bytes of one expert, per layer (0: the layer has none).
    bytes: Vec<u64>,
    held: Vec<Option<Held<W>>>,
    budget: u64,
    used: u64,
    tick: u64,
    stats: ExpertStats,
    routes: Vec<u64>,
    generation: u64,
}

impl<W> ExpertPool<W> {
    /// An empty pool for `n_expert` experts in each layer of `bytes` (one expert's device bytes, 0 for a layer without
    /// experts).
    pub(crate) fn new(n_expert: usize, bytes: Vec<u64>, budget: u64) -> Self {
        let total = n_expert * bytes.len();
        Self {
            n_expert,
            bytes,
            held: (0..total).map(|_| None).collect(),
            budget,
            used: 0,
            tick: 0,
            stats: ExpertStats::default(),
            routes: vec![0; total],
            generation: 0,
        }
    }

    /// Changes with every load and eviction: whoever keeps the experts' addresses rebuilds them.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether every expert of every layer that has experts is resident.
    pub(crate) fn is_full(&self) -> bool {
        self.held
            .iter()
            .enumerate()
            .all(|(flat, h)| h.is_some() || self.bytes[flat / self.n_expert] == 0)
    }

    pub(crate) fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// Device bytes of every expert.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.bytes.iter().map(|b| b * self.n_expert as u64).sum()
    }

    /// Device bytes the resident experts hold.
    pub(crate) fn used_bytes(&self) -> u64 {
        self.used
    }

    /// The budget, or every expert's bytes when that is smaller.
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.budget.min(self.total_bytes())
    }

    pub(crate) fn resident(&self) -> usize {
        self.held.iter().filter(|h| h.is_some()).count()
    }

    /// How many experts the budget holds, by the mean expert size.
    pub(crate) fn slots(&self) -> usize {
        let total = self.total_bytes();
        if total == 0 {
            return 0;
        }
        // layers without experts have no slots
        let experts = self.bytes.iter().filter(|&&b| b > 0).count() * self.n_expert;
        let n = (u128::from(self.capacity_bytes()) * experts as u128 / u128::from(total)) as usize;
        n.max(self.resident())
    }

    #[cfg(test)]
    pub(crate) fn is_resident(&self, il: usize, id: usize) -> bool {
        self.get(il, id).is_some()
    }

    pub(crate) fn get(&self, il: usize, id: usize) -> Option<&W> {
        self.held
            .get(il * self.n_expert + id)?
            .as_ref()
            .map(|h| &h.weights)
    }

    /// Splits the distinct experts `ids` of layer `il` into groups that each fit the budget (one expert at least),
    /// keeping their order.
    pub(crate) fn batches(&self, il: usize, ids: &[usize]) -> Vec<Vec<usize>> {
        let per = self.bytes.get(il).copied().unwrap_or(0).max(1);
        let fit = usize::try_from(self.budget / per)
            .unwrap_or(usize::MAX)
            .max(1);
        let mut unique = Vec::with_capacity(ids.len());
        for &id in ids {
            if !unique.contains(&id) {
                unique.push(id);
            }
        }
        unique.chunks(fit).map(<[usize]>::to_vec).collect()
    }

    /// The least recently used resident expert outside `keep`, one of `size` bytes before any other.
    fn victim(&self, keep: &[usize], size: u64) -> Option<usize> {
        let per = |flat: usize| self.bytes[flat / self.n_expert];
        self.held
            .iter()
            .enumerate()
            .filter_map(|(flat, h)| Some((flat, h.as_ref()?.used)))
            .filter(|(flat, _)| !keep.contains(flat))
            .min_by_key(|&(flat, used)| (per(flat) != size, used, flat))
            .map(|(flat, _)| flat)
    }

    fn evict(&mut self, flat: usize) -> Option<W> {
        let held = self.held[flat].take()?;
        self.used -= self.bytes[flat / self.n_expert];
        self.generation += 1;
        Some(held.weights)
    }

    /// The group outside `keep` whose most recently used expert is oldest, as its experts' flat indices. A group with an
    /// expert of `keep` in it cannot go.
    fn coldest_group(&self, keep: &[usize], group: &impl Fn(&W) -> u64) -> Option<Vec<usize>> {
        let mut groups: std::collections::BTreeMap<u64, (u64, Vec<usize>, bool)> =
            std::collections::BTreeMap::new();
        for (flat, h) in self.held.iter().enumerate() {
            let Some(h) = h else { continue };
            let g = groups.entry(group(&h.weights)).or_default();
            g.0 = g.0.max(h.used);
            g.1.push(flat);
            g.2 |= keep.contains(&flat);
        }
        groups
            .into_iter()
            .filter(|(_, g)| !g.2)
            .min_by_key(|&(id, (used, _, _))| (used, id))
            .map(|(_, g)| g.1)
    }

    /// Makes the experts `ids` of layer `il` resident, evicting others as the budget requires. `load` gets the weights of
    /// an evicted expert of the same size to overwrite, when there is one. `ids` is one of [`Self::batches`].
    ///
    /// # Errors
    /// An id outside the layer (as `E` from `bad`), or what `load` returns; the pool stays consistent.
    pub(crate) fn ensure<E>(
        &mut self,
        il: usize,
        ids: &[usize],
        load: impl FnMut(usize, usize, Option<W>) -> Result<W, E>,
    ) -> Result<(), E> {
        self.ensure_making_room(il, ids, load, |_| false, |_| 0, |_| {})
    }

    /// [`Self::ensure`] that takes a load refused for lack of memory (`no_room`) as the pool being full (S19-R185): the
    /// next try gets an expert of the same size to overwrite, or the coldest `group` that `ids` do not read is dropped
    /// and `freed` is told its bytes, to wait for them. [`ATTEMPTS`] tries an expert.
    ///
    /// # Errors
    /// As [`Self::ensure`]; the refusal when nothing is left to give.
    pub(crate) fn ensure_making_room<E>(
        &mut self,
        il: usize,
        ids: &[usize],
        mut load: impl FnMut(usize, usize, Option<W>) -> Result<W, E>,
        no_room: impl Fn(&E) -> bool,
        group: impl Fn(&W) -> u64,
        mut freed: impl FnMut(u64),
    ) -> Result<(), E> {
        let size = self.bytes[il];
        let keep: Vec<usize> = ids.iter().map(|&id| il * self.n_expert + id).collect();
        self.tick += 1;
        for &id in ids {
            let flat = il * self.n_expert + id;
            if let Some(h) = &mut self.held[flat] {
                h.used = self.tick;
                self.stats.hits += 1;
                continue;
            }
            let mut recycle = None;
            while self.used + size > self.budget {
                let Some(victim) = self.victim(&keep, size) else {
                    break;
                };
                let same = self.bytes[victim / self.n_expert] == size;
                let weights = self.evict(victim);
                if same {
                    // one buffer set is enough; any other is freed here
                    recycle = weights;
                }
            }
            let mut tries = 1;
            let weights = loop {
                let refused = match load(il, id, recycle.take()) {
                    Ok(w) => break w,
                    Err(e) => e,
                };
                if !no_room(&refused) || tries == ATTEMPTS {
                    return Err(refused);
                }
                tries += 1;
                let held_before = self.used;
                let same = self
                    .victim(&keep, size)
                    .filter(|&v| self.bytes[v / self.n_expert] == size);
                if let Some(victim) = same {
                    recycle = self.evict(victim);
                } else {
                    let Some(cold) = self.coldest_group(&keep, &group) else {
                        return Err(refused);
                    };
                    let before = self.used;
                    for flat in cold {
                        drop(self.evict(flat));
                    }
                    freed(before - self.used);
                }
                // the pool is as large as what the card let it hold, not the smaller after this eviction
                self.budget = self.budget.min(held_before.max(self.used + size));
            };
            self.held[flat] = Some(Held {
                weights,
                used: self.tick,
            });
            self.generation += 1;
            self.used += size;
            self.stats.misses += 1;
            self.stats.read_bytes += size;
        }
        Ok(())
    }

    /// A step that computes its `missed` experts of layer `il` elsewhere and loads nothing (S19-R196): the `resident`
    /// ones are used now, and the others are misses.
    pub(crate) fn use_without_loading(&mut self, il: usize, resident: &[usize], missed: usize) {
        self.tick += 1;
        for &id in resident {
            if let Some(h) = &mut self.held[il * self.n_expert + id] {
                h.used = self.tick;
                self.stats.hits += 1;
            }
        }
        self.stats.misses += missed as u64;
        self.stats.read_bytes += missed as u64 * self.bytes[il];
    }

    /// Changes the budget, dropping the least recently used experts that no longer fit. Returns the bytes freed.
    pub(crate) fn set_budget(&mut self, budget: u64) -> u64 {
        self.budget = budget;
        let before = self.used;
        while self.used > self.budget {
            let Some(victim) = self.victim(&[], 0) else {
                break;
            };
            drop(self.evict(victim));
        }
        before - self.used
    }

    /// As [`Self::set_budget`] for weights that share allocations: `group` says which, and a group goes as a whole, the
    /// one whose most recently used expert is oldest first, since only then does its memory come back.
    pub(crate) fn set_budget_by_group(&mut self, budget: u64, group: impl Fn(&W) -> u64) {
        self.budget = budget;
        while self.used > self.budget {
            let Some(cold) = self.coldest_group(&[], &group) else {
                break;
            };
            for flat in cold {
                drop(self.evict(flat));
            }
        }
    }

    /// Every resident expert's flat index and weights, to move the weights elsewhere.
    pub(crate) fn weights_mut(&mut self) -> impl Iterator<Item = (usize, &mut W)> {
        self.generation += 1;
        self.held
            .iter_mut()
            .enumerate()
            .filter_map(|(flat, h)| Some((flat, &mut h.as_mut()?.weights)))
    }

    /// Loads the non-resident experts of `order` (flat indices, hottest first) while they fit. Returns how many.
    ///
    /// # Errors
    /// What `load` returns.
    pub(crate) fn fill<E>(
        &mut self,
        order: impl IntoIterator<Item = usize>,
        max: usize,
        mut load: impl FnMut(usize, usize, Option<W>) -> Result<W, E>,
    ) -> Result<usize, E> {
        let mut loaded = 0;
        for flat in order {
            if loaded == max {
                break;
            }
            if flat >= self.held.len() || self.held[flat].is_some() {
                continue;
            }
            let (il, id) = (flat / self.n_expert, flat % self.n_expert);
            let size = self.bytes[il];
            if size == 0 || self.used + size > self.budget {
                continue;
            }
            let weights = load(il, id, None)?;
            self.held[flat] = Some(Held { weights, used: 0 });
            self.generation += 1;
            self.used += size;
            loaded += 1;
        }
        Ok(loaded)
    }

    /// Records the experts a token of layer `il` was routed to.
    pub(crate) fn count_routes(&mut self, il: usize, ids: &[usize]) {
        for &id in ids {
            if let Some(c) = self.routes.get_mut(il * self.n_expert + id) {
                *c += 1;
            }
        }
    }

    pub(crate) fn route_counts(&self) -> Vec<u64> {
        self.routes.clone()
    }

    pub(crate) fn take_route_counts(&mut self) -> Vec<u64> {
        std::mem::replace(&mut self.routes, vec![0; self.held.len()])
    }

    pub(crate) fn take_stats(&mut self) -> ExpertStats {
        std::mem::take(&mut self.stats)
    }

    /// Swaps in non-resident experts that `counts` ranks above a resident one of the same size, at most `max` of them.
    ///
    /// # Errors
    /// What `load` returns.
    pub(crate) fn adapt<E>(
        &mut self,
        counts: &[u64],
        max: usize,
        mut load: impl FnMut(usize, usize, Option<W>) -> Result<W, E>,
    ) -> Result<usize, E> {
        let count = |flat: usize| counts.get(flat).copied().unwrap_or(0);
        let mut wanted: Vec<usize> = (0..self.held.len())
            .filter(|&f| self.held[f].is_none() && count(f) > 0)
            .collect();
        wanted.sort_by_key(|&f| (u64::MAX - count(f), f));
        let mut swaps = 0;
        // sizes whose coldest resident expert is as hot as a wanted one: the wanted ones after it are no hotter
        let mut settled = Vec::new();
        for flat in wanted {
            if swaps == max {
                break;
            }
            let (il, id) = (flat / self.n_expert, flat % self.n_expert);
            let size = self.bytes[il];
            if settled.contains(&size) {
                continue;
            }
            let coldest = (0..self.held.len())
                .filter(|&f| self.held[f].is_some() && self.bytes[f / self.n_expert] == size)
                .min_by_key(|&f| (count(f), f));
            let Some(coldest) = coldest.filter(|&c| count(c) < count(flat)) else {
                settled.push(size);
                continue;
            };
            let recycle = self.evict(coldest);
            let weights = load(il, id, recycle)?;
            self.held[flat] = Some(Held {
                weights,
                used: self.tick,
            });
            self.used += size;
            swaps += 1;
        }
        Ok(swaps)
    }

    /// Which experts are resident, flat.
    pub(crate) fn residency(&self) -> Vec<bool> {
        self.held.iter().map(Option::is_some).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::ExpertPool;
    use std::convert::Infallible;

    /// The "weights" say which expert they were loaded for and whether a buffer was reused.
    type W = (usize, usize, bool);

    fn load(il: usize, id: usize, old: Option<W>) -> Result<W, Infallible> {
        Ok((il, id, old.is_some()))
    }

    /// Two layers of four experts; layer 1's are twice the size.
    fn pool(budget: u64) -> ExpertPool<W> {
        ExpertPool::new(4, vec![10, 20], budget)
    }

    #[test]
    fn a_step_that_needs_more_than_fits_runs_in_batches() {
        let p = pool(25);
        assert_eq!(p.batches(0, &[3, 1, 3, 0]), [vec![3, 1], vec![0]]);
        assert_eq!(p.batches(1, &[2, 0]), [vec![2], vec![0]]);
        // a budget below one expert still takes one at a time
        assert_eq!(pool(0).batches(0, &[1, 2]), [vec![1], vec![2]]);
        assert_eq!(pool(1000).batches(0, &[1, 2]), [vec![1, 2]]);
    }

    #[test]
    fn the_least_recently_used_expert_makes_room_and_its_buffers_are_reused() {
        let mut p = pool(20);
        p.ensure(0, &[0, 1], load).unwrap();
        p.ensure(0, &[0], load).unwrap();
        p.ensure(0, &[2], load).unwrap();
        assert!(p.is_resident(0, 0) && !p.is_resident(0, 1));
        assert_eq!(p.get(0, 2), Some(&(0, 2, true)));
        assert_eq!(p.used_bytes(), 20);
        let s = p.take_stats();
        assert_eq!((s.hits, s.misses, s.read_bytes), (1, 3, 30));
    }

    #[test]
    fn the_experts_of_the_running_batch_are_never_evicted() {
        let mut p = pool(10);
        p.ensure(0, &[1, 2], load).unwrap();
        assert!(
            p.is_resident(0, 1) && p.is_resident(0, 2),
            "kept over budget"
        );
    }

    #[test]
    fn a_shrink_drops_the_oldest_and_a_fill_stops_at_the_budget() {
        let mut p = pool(40);
        p.ensure(0, &[0], load).unwrap();
        p.ensure(0, &[1], load).unwrap();
        p.ensure(1, &[0], load).unwrap();
        assert_eq!(p.set_budget(30), 10);
        assert!(!p.is_resident(0, 0));
        assert_eq!(p.set_budget(70), 0);
        // experts 0..4 are layer 0, 4..8 layer 1
        assert_eq!(p.fill(0..8, usize::MAX, load).unwrap(), 3);
        assert_eq!((p.used_bytes(), p.resident()), (60, 5));
        assert!(p.is_resident(0, 3) && !p.is_resident(1, 1));
        assert_eq!(pool(1000).total_bytes(), 120);
        assert_eq!(pool(60).slots(), 4);
    }

    #[test]
    fn every_load_and_eviction_changes_the_generation_and_full_skips_empty_layers() {
        let mut p: ExpertPool<W> = ExpertPool::new(2, vec![10, 0], 20);
        assert!(!p.is_full());
        p.fill(0..4, usize::MAX, load).unwrap();
        assert!(p.is_full());
        let g = p.generation();
        p.ensure(0, &[0, 1], load).unwrap();
        assert_eq!(p.generation(), g, "hits move nothing");
        p.set_budget(10);
        assert!(p.generation() > g && !p.is_full());
    }

    #[test]
    fn a_layer_without_experts_has_no_slots() {
        let mut p: ExpertPool<W> = ExpertPool::new(4, vec![10, 0, 10], 1000);
        assert_eq!(p.fill(0..12, usize::MAX, load).unwrap(), 8);
        assert_eq!((p.slots(), p.resident()), (8, 8));
    }

    #[test]
    fn adapt_swaps_in_hotter_experts_of_the_same_size_only() {
        let mut p = pool(20);
        p.ensure(0, &[0, 1], load).unwrap();
        p.count_routes(0, &[0]);
        for _ in 0..3 {
            p.count_routes(0, &[2]);
            p.count_routes(1, &[1]);
        }
        let counts = p.take_route_counts();
        assert_eq!(p.adapt(&counts, 8, load).unwrap(), 1);
        assert!(p.is_resident(0, 2) && p.is_resident(0, 0) && !p.is_resident(0, 1));
        assert_eq!(p.route_counts(), vec![0; 8]);
    }

    #[test]
    fn a_failed_load_leaves_the_pool_consistent() {
        let mut p = pool(10);
        p.ensure(0, &[0], load).unwrap();
        let r = p.ensure(0, &[1], |_, _, _| Err::<W, _>("disk"));
        assert_eq!(r, Err("disk"));
        assert_eq!((p.used_bytes(), p.resident()), (0, 0));
        p.ensure(0, &[1], load).unwrap();
        assert!(p.is_resident(0, 1));
    }

    /// Loads while `room` buffers are left; a recycled one needs none. The weight is the slab: two experts each.
    fn bounded(
        room: &std::cell::Cell<usize>,
        il: usize,
        id: usize,
        old: Option<u64>,
    ) -> Result<u64, ()> {
        if old.is_none() {
            room.set(room.get().checked_sub(1).ok_or(())?);
        }
        Ok(old.unwrap_or(((il * 4 + id) / 2) as u64))
    }

    // covers S19-R196
    #[test]
    fn a_step_computed_elsewhere_loads_nothing_and_keeps_its_experts_warm() {
        let mut p = pool(20);
        p.ensure(0, &[0, 1], load).unwrap();
        p.take_stats();
        let g = p.generation();
        p.use_without_loading(0, &[0], 1);
        assert_eq!((p.resident(), p.generation()), (2, g));
        let s = p.take_stats();
        assert_eq!((s.hits, s.misses, s.read_bytes), (1, 1, 10));
        // expert 1 is now the older one
        p.ensure(0, &[2], load).unwrap();
        assert!(p.is_resident(0, 0) && !p.is_resident(0, 1));
    }

    // covers S19-R185
    #[test]
    fn a_refused_miss_overwrites_an_expert_of_its_size() {
        let room = std::cell::Cell::new(2);
        let load = |il, id, old| bounded(&room, il, id, old);
        let mut p: ExpertPool<u64> = ExpertPool::new(4, vec![1], 4);
        p.ensure(0, &[0, 1], load).unwrap();
        p.ensure_making_room(0, &[2], load, |()| true, |&g| g, |_| {})
            .unwrap();
        assert!(p.is_resident(0, 2));
        // the pool is as large as what the card gave it
        assert_eq!(
            (p.resident(), p.used_bytes(), p.capacity_bytes()),
            (2, 2, 2)
        );
    }

    // covers S19-R185
    #[test]
    fn a_refused_miss_of_another_size_drops_a_group_the_step_does_not_read() {
        let room = std::cell::Cell::new(2);
        let load = |il, id, old| bounded(&room, il, id, old);
        let mut p: ExpertPool<u64> = ExpertPool::new(2, vec![1, 2], 100);
        p.ensure(0, &[0, 1], load).unwrap();
        let mut freed = Vec::new();
        // layer 1 is another size: nothing to overwrite, so the group goes and its room comes back
        p.ensure_making_room(
            1,
            &[0],
            load,
            |()| true,
            |&g| g,
            |bytes| {
                freed.push(bytes);
                room.set(room.get() + 1);
            },
        )
        .unwrap();
        assert_eq!((freed, p.resident()), (vec![2], 1));
    }

    // covers S19-R185
    #[test]
    fn a_refusal_with_nothing_to_give_is_returned() {
        let room = std::cell::Cell::new(1);
        let load = |il, id, old| bounded(&room, il, id, old);
        let mut p: ExpertPool<u64> = ExpertPool::new(4, vec![1], 4);
        // the only resident expert is one the step reads
        let got = p.ensure_making_room(0, &[0, 1], load, |()| true, |&g| g, |_| {});
        assert_eq!((got, p.resident()), (Err(()), 1));
        // and another error is not retried
        let got = p.ensure_making_room(0, &[2], load, |()| false, |&g| g, |_| {});
        assert_eq!((got, p.resident()), (Err(()), 1));
    }

    /// Card memory that its drop gives back.
    struct Held<'a> {
        free: &'a std::cell::Cell<u64>,
        bytes: u64,
        slab: u64,
    }

    impl Drop for Held<'_> {
        fn drop(&mut self) {
            self.free.set(self.free.get() + self.bytes);
        }
    }

    // covers S19-R185
    #[test]
    fn alternating_shapes_do_not_shrink_the_pool_away() {
        let free = std::cell::Cell::new(6u64);
        let mut p: ExpertPool<Held<'_>> = ExpertPool::new(4, vec![1, 2], 100);
        for round in 0..20 {
            let il = round % 2;
            let ids = [round % 4, (round + 1) % 4];
            p.ensure_making_room(
                il,
                &ids,
                |il, id, old| {
                    if let Some(old) = old {
                        return Ok(old);
                    }
                    let bytes = il as u64 + 1;
                    free.set(free.get().checked_sub(bytes).ok_or(())?);
                    Ok(Held {
                        free: &free,
                        bytes,
                        slab: (il * 4 + id) as u64,
                    })
                },
                |()| true,
                |w| w.slab,
                |_| {},
            )
            .unwrap();
            assert!(round < 4 || p.capacity_bytes() >= 5, "round {round}");
        }
    }

    // covers S19-R185
    #[test]
    fn a_batch_the_card_has_no_room_for_is_halved() {
        let mut queue = std::collections::VecDeque::from([vec![9]]);
        assert!(super::halve(&mut queue, &[1, 2, 3]));
        assert_eq!(queue, [vec![1, 2], vec![3], vec![9]]);
        assert!(!super::halve(&mut queue, &[4]));
    }

    // covers S19-R179
    #[test]
    fn a_shrink_of_shared_allocations_drops_whole_groups_coldest_first() {
        // two layers of four experts of one byte; the weight is the slab it sits in
        let mut p: ExpertPool<u64> = ExpertPool::new(4, vec![1, 1], 8);
        p.fill(0..8, 8, |il, id, _| Ok::<_, ()>(((il * 4 + id) / 4) as u64))
            .unwrap();
        // the first slab was used last, so the second goes, whole, though one expert would have done
        p.ensure(0, &[0], |_, _, _| Ok::<_, ()>(0)).unwrap();
        p.set_budget_by_group(7, |&slab| slab);
        assert_eq!(p.resident(), 4);
        assert!((0..4).all(|id| p.is_resident(0, id)));
    }
}
