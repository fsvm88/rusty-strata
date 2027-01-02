//! The routed experts of an engine that keeps them in a resizable [`ExpertPool`] (ADR 0063 part 2): where their
//! tensors are, how a slot is filled, and the batched run of a routed step.

use std::cell::RefCell;

use strata_engine::expert_plan::ExpertStats;
use strata_gguf::{GgmlType, GgufSet};

use crate::expert_pool::ExpertPool;
use crate::qwen35::Mat;
use crate::weights::{PreparedMat, prep_rows};
use crate::{Buffer, SlabHeap, VkError, Vulkan};

/// This crate has no logger; the refusal goes to standard error so that a short pool is not silent.
fn report_refusal(e: &VkError) {
    eprintln!("strata: the expert pool stops here: {e}");
}

/// The largest expert (all its matrices) loaded with one submission: the staging buffer kept for it is this large at
/// most (rounded up to a power of two).
const BATCHED_LOAD_MAX: usize = 16 << 20;

/// One expert's matrices on the device, in the order of its layer's [`ExpertTensor`]s.
pub(crate) struct ExpertW {
    pub(crate) mats: Vec<Mat>,
}

/// One of an expert's matrices in the file: `rows` rows from `base_row` of each expert's slice.
pub(crate) struct ExpertTensor {
    pub(crate) name: String,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) base_row: usize,
}

/// A layer's expert matrices; none for a layer without experts.
pub(crate) struct LayerExperts(pub(crate) Vec<ExpertTensor>);

impl LayerExperts {
    /// The usual gate, up and down of width `ff` over `e`, in that order.
    pub(crate) fn gate_up_down(il: usize, e: usize, ff: usize) -> Self {
        let tensor = |n: &str, cols, rows| ExpertTensor {
            name: format!("blk.{il}.ffn_{n}_exps.weight"),
            cols,
            rows,
            base_row: 0,
        };
        Self(vec![
            tensor("gate", e, ff),
            tensor("up", e, ff),
            tensor("down", ff, e),
        ])
    }
}

/// An engine's preparation of one expert's matrix: `(set, matrix, (expert, experts))`.
pub(crate) type Prepare =
    fn(&GgufSet, &ExpertTensor, (usize, usize)) -> Result<PreparedMat, VkError>;

/// The preparation of the engines that take the common weight kinds: `allowed` types only.
pub(crate) fn prepare_checked(
    set: &GgufSet,
    t: &ExpertTensor,
    expert: (usize, usize),
    arch: &str,
    allowed: impl Fn(GgmlType) -> bool,
) -> Result<PreparedMat, VkError> {
    let name = &t.name;
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    if !allowed(info.ty) {
        return Err(VkError::new(format!(
            "{name}: {:?} is not supported as a matrix weight for {arch} on Vulkan",
            info.ty
        )));
    }
    prep_rows(set, name, t.cols, t.rows, t.base_row, Some(expert))
}

/// The stacked names of every layer's gate, up and down, their widths `(e, ff)` and the experts a layer.
pub(crate) type GateUpDownNames = (Vec<[String; 3]>, (usize, usize), usize);

/// The routed experts of one engine.
pub(crate) struct Experts {
    prepare: Prepare,
    n_expert: usize,
    layers: Vec<LayerExperts>,
    /// The slabs the resident experts live in (ADR 0066).
    slabs: SlabHeap,
    pool: RefCell<ExpertPool<ExpertW>>,
}

/// The token rows of one chunk grouped by the expert they were routed to, in expert order.
pub(crate) struct Routed {
    /// `(expert, [(token row, choice)])`.
    groups: Vec<(usize, Vec<(usize, usize)>)>,
    uses: usize,
}

impl Routed {
    /// Groups the route ids of each token row (`k` experts each, all below `n_expert`).
    pub(crate) fn new(ids_rows: &[Vec<usize>], k: usize, n_expert: usize) -> Result<Self, VkError> {
        let mut groups: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (ti, ids) in ids_rows.iter().enumerate() {
            if ids.len() != k {
                return Err(VkError::new(format!(
                    "route returned {} experts for token {ti}, expected {k}",
                    ids.len()
                )));
            }
            for (choice, &id) in ids.iter().enumerate() {
                if id >= n_expert {
                    return Err(VkError::new(format!(
                        "expert {id} outside {n_expert} experts"
                    )));
                }
                if let Some(g) = groups.iter_mut().find(|(gid, _)| *gid == id) {
                    g.1.push((ti, choice));
                } else {
                    groups.push((id, vec![(ti, choice)]));
                }
            }
        }
        groups.sort_by_key(|(id, _)| *id);
        Ok(Self {
            groups,
            uses: ids_rows.len() * k,
        })
    }

    /// Rows the whole chunk sends to experts.
    pub(crate) fn uses(&self) -> usize {
        self.uses
    }

    pub(crate) fn ids(&self) -> Vec<usize> {
        self.groups.iter().map(|(id, _)| *id).collect()
    }

    /// The gather and scatter indices of every group, in order: all token rows, then all `row * k + choice`.
    pub(crate) fn index_bytes(&self, k: usize) -> Vec<u8> {
        let rows = self.groups.iter().flat_map(|(_, uses)| uses.iter());
        let mut out = Vec::with_capacity(8 * self.uses);
        for &(ti, _) in rows.clone() {
            out.extend_from_slice(&(ti as u32).to_le_bytes());
        }
        for &(ti, choice) in rows {
            out.extend_from_slice(&((ti * k + choice) as u32).to_le_bytes());
        }
        out
    }

    /// The choice (rank among the token's experts) expert `id` has in a one-token chunk.
    pub(crate) fn choice_of(&self, id: usize) -> Option<usize> {
        match self.groups.iter().find(|(gid, _)| *gid == id)?.1.as_slice() {
            &[(0, choice)] => Some(choice),
            _ => None,
        }
    }

    /// `(first index, rows)` of expert `id` within [`Self::index_bytes`]'s halves.
    pub(crate) fn span(&self, id: usize) -> (usize, usize) {
        let mut at = 0;
        for (gid, uses) in &self.groups {
            if *gid == id {
                return (at, uses.len());
            }
            at += uses.len();
        }
        (at, 0)
    }
}

impl Experts {
    /// An empty pool of at most `budget` bytes over `layers`. One expert of each layer is prepared to learn its size,
    /// which also refuses an unsupported type.
    pub(crate) fn new(
        set: &GgufSet,
        prepare: Prepare,
        n_expert: usize,
        layers: Vec<LayerExperts>,
        budget: u64,
    ) -> Result<Self, VkError> {
        let mut this = Self {
            prepare,
            n_expert,
            layers,
            slabs: SlabHeap::default(),
            pool: RefCell::new(ExpertPool::new(n_expert, Vec::new(), budget)),
        };
        let mut bytes = Vec::with_capacity(this.layers.len());
        for il in 0..this.layers.len() {
            let mut size = 0u64;
            for t in &this.layers[il].0 {
                size += (this.prepare)(set, t, (0, this.n_expert))?.bytes.len() as u64;
            }
            bytes.push(size);
        }
        this.pool = RefCell::new(ExpertPool::new(n_expert, bytes, budget));
        this.slabs.set_budget(budget);
        Ok(this)
    }

    /// Fills a slot with expert `id` of layer `il`, overwriting `old`'s buffers where the shapes match.
    fn load(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        il: usize,
        id: usize,
        old: Option<ExpertW>,
    ) -> Result<ExpertW, VkError> {
        let mut prepared = Vec::with_capacity(self.layers[il].0.len());
        for t in &self.layers[il].0 {
            let p = (self.prepare)(set, t, (id, self.n_expert))?;
            if p.bytes.is_empty() {
                return Err(VkError::new(format!("{}: prepared no bytes", t.name)));
            }
            prepared.push(p);
        }
        // an evicted expert of the same shape is overwritten in place; any other gives its slot back before a new one
        // is taken (ADR 0066)
        let old = old.map(|w| w.mats).unwrap_or_default();
        let same = old.len() == prepared.len()
            && old
                .iter()
                .zip(&prepared)
                .zip(&self.layers[il].0)
                .all(|((o, p), t)| {
                    o.rows == t.rows && o.cols == t.cols && o.buf.size == p.bytes.len() as u64
                });
        let buffers: Vec<Buffer> = if same {
            old.into_iter().map(|o| o.buf).collect()
        } else {
            drop(old);
            let sizes: Vec<u64> = prepared.iter().map(|p| p.bytes.len() as u64).collect();
            vk.slot_buffers(&self.slabs, &sizes)?
        };
        let mut mats = Vec::with_capacity(prepared.len());
        let mut bytes = Vec::with_capacity(prepared.len());
        for ((p, t), buf) in prepared.into_iter().zip(&self.layers[il].0).zip(buffers) {
            let kind = crate::seq::device_kind(&t.name, t.rows, t.cols, &p)?;
            mats.push(Mat {
                buf,
                rows: t.rows,
                cols: t.cols,
                kind,
                round: p.round,
            });
            bytes.push(p.bytes);
        }
        // one submission for the expert's matrices. The staging buffer it goes through is kept, and on the card, so only
        // a small expert takes this path; a large one, or an odd size (copy regions need whole words), goes matrix by matrix
        if bytes.iter().map(Vec::len).sum::<usize>() <= BATCHED_LOAD_MAX
            && bytes.iter().all(|b| b.len().is_multiple_of(4))
        {
            let parts: Vec<(&Buffer, u64, &[u8])> = mats
                .iter()
                .zip(&bytes)
                .map(|(m, b)| (&m.buf, 0, b.as_slice()))
                .collect();
            vk.upload_many_separate(&parts)?;
        } else {
            for (m, b) in mats.iter().zip(&bytes) {
                vk.upload(&m.buf, b)?;
            }
        }
        Ok(ExpertW { mats })
    }

    /// Makes every expert resident that the budget holds, in file order.
    pub(crate) fn fill_all(&self, vk: &Vulkan, set: &GgufSet) -> Result<usize, VkError> {
        let total = self.layers.len() * self.n_expert;
        self.fill(vk, set, 0..total, usize::MAX)
    }

    /// Loads non-resident experts of `order` while they fit, at most `max`.
    pub(crate) fn fill(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        order: impl IntoIterator<Item = usize>,
        max: usize,
    ) -> Result<usize, VkError> {
        let mut pool = self.pool.borrow_mut();
        let before = pool.resident();
        match pool.fill(order, max, |il, id, old| self.load(vk, set, il, id, old)) {
            // the card takes no more (S19-R178): the pool is full at what it holds, and evicts from here on
            Err(e) if e.out_of_memory() => {
                let held = pool.used_bytes();
                pool.set_budget(held);
                self.slabs.set_budget(held);
                report_refusal(&e);
                Ok(pool.resident().saturating_sub(before))
            }
            other => other,
        }
    }

    /// One adaptive pass over the pool.
    pub(crate) fn adapt(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<usize, VkError> {
        self.pool
            .borrow_mut()
            .adapt(counts, max_swaps, |il, id, old| {
                self.load(vk, set, il, id, old)
            })
    }

    /// [`GateUpDownNames`]; `None` unless every layer has exactly gate, up and down, of one width.
    pub(crate) fn gate_up_down_names(&self) -> Option<GateUpDownNames> {
        let mut dims = None;
        let mut names = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let [gate, up, down] = layer.0.as_slice() else {
                return None;
            };
            let d = (gate.cols, gate.rows);
            if *dims.get_or_insert(d) != d
                || (up.cols, up.rows) != d
                || (down.rows, down.cols) != d
                || [gate, up, down].iter().any(|t| t.base_row != 0)
            {
                return None;
            }
            names.push([gate.name.clone(), up.name.clone(), down.name.clone()]);
        }
        Some((names, dims?, self.n_expert))
    }

    pub(crate) fn pool(&self) -> std::cell::Ref<'_, ExpertPool<ExpertW>> {
        self.pool.borrow()
    }

    pub(crate) fn pool_mut(&self) -> std::cell::RefMut<'_, ExpertPool<ExpertW>> {
        self.pool.borrow_mut()
    }

    /// Runs the experts of a routed chunk in as many batches as the pool needs: `run` gets each batch's resident
    /// experts and whether it is the last, and has to submit its work before it returns, since the next batch may
    /// overwrite these slots.
    pub(crate) fn run_batches(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        il: usize,
        routed: &Routed,
        mut run: impl FnMut(&[(usize, &ExpertW)], bool) -> Result<(), VkError>,
    ) -> Result<(), VkError> {
        for (id, uses) in &routed.groups {
            let mut pool = self.pool.borrow_mut();
            for _ in uses {
                pool.count_routes(il, &[*id]);
            }
        }
        let mut queue: std::collections::VecDeque<_> =
            self.pool.borrow().batches(il, &routed.ids()).into();
        // the free figure when the last load was refused: what the eviction after it frees is waited for from there
        let refused_at = std::cell::Cell::new(None);
        while let Some(batch) = queue.pop_front() {
            let made = self.pool.borrow_mut().ensure_making_room(
                il,
                &batch,
                |il, id, old| {
                    self.load(vk, set, il, id, old)
                        .inspect_err(|_| refused_at.set(vk.free_bytes_now()))
                },
                VkError::out_of_memory,
                slab_of,
                |freed| {
                    // the next slab is as small as a slab can be
                    self.slabs.set_budget(0);
                    wait_freed(vk, refused_at.get(), freed);
                },
            );
            // later slabs are full ones again
            self.slabs.set_budget(self.pool.borrow().capacity_bytes());
            match made {
                Ok(()) => {}
                // the batch does not fit beside itself: run it in pieces
                Err(e) if e.out_of_memory() && crate::expert_pool::halve(&mut queue, &batch) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
            let pool = self.pool.borrow();
            let held: Vec<(usize, &ExpertW)> = batch
                .iter()
                .filter_map(|&id| Some((id, pool.get(il, id)?)))
                .collect();
            if held.len() != batch.len() {
                return Err(VkError::new(
                    "an expert of the batch is not resident".into(),
                ));
            }
            run(&held, queue.is_empty())?;
        }
        Ok(())
    }
}

/// Waits for the driver to report `freed` bytes back, from `before` free. It reports them some time after the buffers
/// are destroyed, and a resize decided on the old figure would give the same memory back twice (as `qwen4exp`'s cache
/// does; 2 s at most, since another program may be taking memory meanwhile).
pub(crate) fn wait_freed(vk: &Vulkan, before: Option<u64>, freed: u64) {
    let Some(before) = before.filter(|_| freed > 0) else {
        return;
    };
    crate::make_room::settle(vk, before.saturating_add(freed));
}

/// What [`crate::ExpertTier`] needs from an engine's pool, whatever its layout on the card.
pub(crate) trait TierPool {
    fn n_expert(&self) -> usize;
    fn slots(&self) -> usize;
    fn resident(&self) -> usize;
    /// Flat, `layer * n_expert + expert`.
    fn residency(&self) -> Vec<bool>;
    fn capacity_bytes(&self) -> u64;
    /// The card memory held now.
    fn held_bytes(&self) -> u64;
    fn total_bytes(&self) -> u64;
    /// `(freed, added)`: bytes given back, and room a grow opened that is not loaded yet.
    fn resize(&self, vk: &Vulkan, budget: u64) -> Result<(u64, u64), VkError>;
    /// Loads non-resident experts of `order` while they fit, at most `max`.
    fn fill(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        order: &[usize],
        max: usize,
    ) -> Result<usize, VkError>;
    fn adapt(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<usize, VkError>;
    fn take_stats(&self) -> ExpertStats;
    fn take_route_counts(&self) -> Vec<u64>;
    fn route_counts(&self) -> Vec<u64>;
}

/// The slab an expert lives in.
fn slab_of(w: &ExpertW) -> u64 {
    w.mats.first().map_or(0, |m| m.buf.slab())
}

impl TierPool for Experts {
    fn n_expert(&self) -> usize {
        self.pool().n_expert()
    }
    fn slots(&self) -> usize {
        self.pool().slots()
    }
    fn resident(&self) -> usize {
        self.pool().resident()
    }
    fn residency(&self) -> Vec<bool> {
        self.pool().residency()
    }
    fn capacity_bytes(&self) -> u64 {
        self.pool().capacity_bytes()
    }
    fn held_bytes(&self) -> u64 {
        self.pool().used_bytes()
    }
    fn total_bytes(&self) -> u64 {
        self.pool().total_bytes()
    }
    fn resize(&self, vk: &Vulkan, budget: u64) -> Result<(u64, u64), VkError> {
        let free = vk.free_bytes_now();
        let mut pool = self.pool_mut();
        let before = pool.capacity_bytes();
        let held = crate::device_bytes().0;
        self.slabs.set_budget(budget);
        // memory comes back slab by slab, so that is how experts go, and what was freed is what the slabs gave up
        pool.set_budget_by_group(budget, slab_of);
        let freed = held.saturating_sub(crate::device_bytes().0);
        wait_freed(vk, free, freed);
        Ok((freed, pool.capacity_bytes().saturating_sub(before)))
    }
    fn fill(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        order: &[usize],
        max: usize,
    ) -> Result<usize, VkError> {
        Experts::fill(self, vk, set, order.iter().copied(), max)
    }
    fn adapt(
        &self,
        vk: &Vulkan,
        set: &GgufSet,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<usize, VkError> {
        Experts::adapt(self, vk, set, counts, max_swaps)
    }
    fn take_stats(&self) -> ExpertStats {
        self.pool_mut().take_stats()
    }
    fn take_route_counts(&self) -> Vec<u64> {
        self.pool_mut().take_route_counts()
    }
    fn route_counts(&self) -> Vec<u64> {
        self.pool().route_counts()
    }
}
