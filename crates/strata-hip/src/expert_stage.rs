//! Prompt-chunk expert staging (S19-R121, ADR 0051): while one layer of a prompt chunk runs, the host-cached experts of the
//! next layer are copied from pinned host memory into a device scratch on a second stream, so the grouped expert launches
//! read device memory instead of pulling those experts across PCIe themselves (zero-copy). The bytes are the same, so the
//! results are bit-identical; what changes is that the transfer overlaps the previous layer's kernels.
//!
//! Two slots alternate between consecutive layers. Ordering:
//! - the side stream waits (on the device) for the slot's `free` event, recorded after the main stream's last launch that
//!   read the slot, before it overwrites it;
//! - the host waits for the slot's `done` event before the layer's host cache is touched (`ensure_host` may evict a slot
//!   or drop a pinned chunk the copy still reads) and before the layer's launches are queued;
//! - the layer's pointer tables are pinned host buffers written after the slot's previous readers have finished (no copy
//!   on the main stream, which could queue behind the staging copies).
//!
//! A failed wait or copy leaves queued side-stream copies possibly reading pinned host-cache source chunks: the stager
//! preserves its destination slots, the side stream and every referenced source chunk, poisons itself and those host
//! caches (refusing further copies or cache mutations), and requires the model to be reloaded (ADR 0060 D6).

use crate::expert_place::SLOT_ALIGN;
use crate::mat::Mat;
use crate::{Buffer, Hip, HipError, HipEvent, SideStream};

/// Counters of the staging (for tests and the research note).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageCounts {
    /// Layers whose experts were queued for staging.
    pub layers: u64,
    /// Expert matrices staged (one expert's gate, up and down count three).
    pub experts: u64,
    /// Bytes queued.
    pub bytes: u64,
    /// Copies queued (a run of neighbouring pinned slots is one copy).
    pub copies: u64,
    /// Layers whose grouped launches read a staged slot.
    pub used: u64,
}

/// One slot: the device scratch of one layer's staged experts, the pinned pointer tables of its three matrices, and the
/// events that order it.
struct Slot {
    scratch: Buffer,
    tabs: [Buffer; 3],
    /// Completes when the slot's copies have.
    done: HipEvent,
    /// Completes when the main stream's launches that read the slot have.
    free: HipEvent,
    /// The layer staged into the slot, until that layer takes it.
    layer: Option<usize>,
    /// Per matrix, the staged experts as (expert, device address).
    staged: [Vec<(usize, usize)>; 3],
    /// Pinned source chunks the slot's pending side copies read, as (host-cache mutex address, chunk index), unique.
    sources: Vec<(usize, usize)>,
}

/// The staging state of one model: the side stream and two slots.
pub(crate) struct ExpertStager {
    slots: [Slot; 2],
    next: usize,
    counts: StageCounts,
    /// The copy stream. The slots' buffers drop before it (declaration order), so `Drop` syncs it first.
    side: SideStream,
    /// Test switch (ADR 0060 D6): the next side-stream wait fails on purpose, to cover failed-quiesce preservation.
    debug_fail_sync: bool,
    /// Set after a failed wait (ADR 0060 D6): every operation refuses and the referenced host caches are poisoned;
    /// the model must be reloaded. A poisoned stager reports [`Self::pending`] so a new step also refuses.
    poisoned: bool,
}

/// The host-cached experts of one matrix ([`Mat::host_resident`]).
struct Homes {
    /// (expert, pinned address, pinned chunk), in address order.
    list: Vec<(usize, usize, usize)>,
    /// From one slot of a chunk to the next.
    stride: usize,
    /// Bytes of one expert.
    per: usize,
}

/// One copy into a slot's scratch: neighbouring slots of one pinned chunk, with the padding between them.
#[derive(Debug, PartialEq, Eq)]
struct Run {
    /// The matrix (gate, up, down).
    mat: usize,
    /// The copied entries of its list; never empty.
    experts: std::ops::Range<usize>,
    /// Where the copy starts in the scratch.
    at: usize,
    len: usize,
}

/// The copies that bring the experts of `mats` into a scratch of `cap` bytes, in order, until one does not fit.
fn plan(mats: &[Homes; 3], cap: usize) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut end = 0usize;
    for (mat, Homes { list, stride, per }) in mats.iter().enumerate() {
        if *per == 0 || stride < per {
            continue;
        }
        let mut first = 0;
        for run in list.chunk_by(|a, b| a.2 == b.2 && b.1 == a.1 + stride) {
            let at = end.next_multiple_of(SLOT_ALIGN);
            let room = cap.saturating_sub(at);
            let fit = match room.checked_sub(*per) {
                Some(more) => (more / stride + 1).min(run.len()),
                None => return runs,
            };
            let len = (fit - 1) * stride + per;
            runs.push(Run {
                mat,
                experts: first..first + fit,
                at,
                len,
            });
            if fit < run.len() {
                return runs;
            }
            end = at + len;
            first += fit;
        }
    }
    runs
}

/// Preserves one slot's scratch and pointer tables after a failed wait: a queued copy or main-stream launch may still
/// write the scratch or read the tables, so they must not be freed. Intentional error-path leak (ADR 0060 D6).
fn preserve_slot(slot: &mut Slot) {
    slot.scratch.preserve_on_error();
    for tab in &mut slot.tabs {
        tab.preserve_on_error();
    }
}

impl Drop for ExpertStager {
    fn drop(&mut self) {
        if self.poisoned {
            // the failed wait already preserved destinations, source chunks and the side stream; do not touch them
            return;
        }
        // the copies read pinned host slots and write the scratch: let them finish before either is freed
        if let Err(e) = self.sync_side() {
            let _ = self.fail_and_preserve("expert staging side-stream sync failed", e);
        }
    }
}

impl ExpertStager {
    /// Refuses every operation after a failed wait: the model must be reloaded (ADR 0060 D6).
    pub(crate) fn check_usable(&self) -> Result<(), HipError> {
        if self.poisoned {
            return Err(HipError::Invalid(
                "expert staging is poisoned after a failed wait; reload the model (ADR 0060 D6)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Whether a failed wait poisoned the stager (ADR 0060 D6).
    pub(crate) fn poisoned(&self) -> bool {
        self.poisoned
    }

    /// The number of distinct pinned source chunks the pending copies reference (test support).
    #[doc(hidden)]
    pub(crate) fn source_chunks(&self) -> usize {
        let mut all: Vec<(usize, usize)> = Vec::new();
        for slot in &self.slots {
            for &s in &slot.sources {
                if !all.contains(&s) {
                    all.push(s);
                }
            }
        }
        all.len()
    }

    /// Waits for every copy on the side stream. A failed wait takes the preservation path at the caller (ADR 0060 D6).
    fn sync_side(&mut self) -> Result<(), HipError> {
        if self.debug_fail_sync {
            self.debug_fail_sync = false;
            return Err(HipError::Invalid(
                "injected expert staging sync failure (test)".into(),
            ));
        }
        self.side.sync()
    }

    /// Preserves every slot's scratch/tables and the side stream, and every pinned SOURCE chunk referenced by pending
    /// copies (poisoning its host cache so it cannot free, evict, shrink or reuse the chunk) after a failed wait
    /// (ADR 0060 D6). Intentional error-path leak; the model must be reloaded.
    fn preserve_after_failed_wait(&mut self, why: &'static str) {
        for slot in &mut self.slots {
            preserve_slot(slot);
        }
        self.side.preserve_on_error();
        let mut caches: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for slot in &self.slots {
            for &(cache, chunk) in &slot.sources {
                let list = caches.entry(cache).or_default();
                if !list.contains(&chunk) {
                    list.push(chunk);
                }
            }
        }
        for (addr, chunks) in caches {
            // SAFETY: `addr` is a live `Mutex<HostExpertCache>` inside a `Mat` owned by the model's layers. `HipQwen4`
            // declares `stager` before `layers`, so every stager call and its drop happen while those caches are
            // alive; no cache lock is held at a failed wait (all lookup locks were released before the error).
            let cache =
                unsafe { &*(addr as *const std::sync::Mutex<crate::host_cache::HostExpertCache>) };
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .preserve_after_failed_stage(&chunks, why);
        }
        self.poisoned = true;
    }

    /// Logs a failed staging operation whose queued copies or main-stream readers are now uncertain and preserves every
    /// slot's scratch/tables, the side stream and all pending source chunks before returning the error (ADR 0060 D6).
    fn fail_and_preserve(&mut self, what: &'static str, e: HipError) -> HipError {
        tracing::warn!(
            target: "strata::device",
            error = %e,
            "{what}; preserving its buffers and source chunks"
        );
        self.preserve_after_failed_wait(what);
        e
    }

    /// Test switch (ADR 0060 D6): fails the next side-stream wait once.
    #[doc(hidden)]
    pub(crate) fn debug_fail_next_sync(&mut self) {
        self.debug_fail_sync = true;
    }

    /// Two slots of `slot_bytes` of device scratch each, with pinned tables of `table_len` bytes.
    ///
    /// # Errors
    /// [`HipError::Hip`] when an allocation, the stream or an event cannot be made.
    pub(crate) fn new(hip: &Hip, slot_bytes: usize, table_len: usize) -> Result<Self, HipError> {
        let slot = || -> Result<Slot, HipError> {
            Ok(Slot {
                scratch: hip.alloc(slot_bytes)?,
                tabs: [
                    hip.buffer_host_uninit(table_len)?,
                    hip.buffer_host_uninit(table_len)?,
                    hip.buffer_host_uninit(table_len)?,
                ],
                done: hip.event()?,
                free: hip.event()?,
                layer: None,
                staged: [Vec::new(), Vec::new(), Vec::new()],
                sources: Vec::new(),
            })
        };
        Ok(Self {
            slots: [slot()?, slot()?],
            next: 0,
            counts: StageCounts::default(),
            side: hip.side_stream()?,
            debug_fail_sync: false,
            poisoned: false,
        })
    }

    /// The counters so far.
    pub(crate) fn counts(&self) -> StageCounts {
        self.counts
    }

    /// Whether a staged layer has not taken its slot yet (copies may still be in flight), or a failed wait poisoned the
    /// stager and it must be reloaded.
    pub(crate) fn pending(&self) -> bool {
        self.poisoned || self.slots.iter().any(|s| s.layer.is_some())
    }

    /// Queues the copies of layer `il`'s host-cached experts (`mats`: gate, up, down) into the next slot, on the side
    /// stream: neighbouring slots of one pinned chunk as one copy, in address order, until the slot is full.
    ///
    /// # Errors
    /// [`HipError::Hip`] when a copy or an event cannot be queued.
    pub(crate) fn stage(&mut self, hip: &Hip, il: usize, mats: [&Mat; 3]) -> Result<(), HipError> {
        self.check_usable()?;
        let k = self.next;
        self.next ^= 1;
        let slot = &mut self.slots[k];
        if slot.layer.is_some() {
            // a staged layer that never took its slot (an earlier error): its copies must end before the slot is rewritten
            if let Err(e) = hip.event_sync(&slot.done) {
                return Err(self.fail_and_preserve("expert staging previous-layer wait failed", e));
            }
            slot.layer = None;
            slot.sources.clear();
        }
        // the main stream's last launches that read this slot come first
        if let Err(e) = hip.side_wait(&self.side, &slot.free) {
            return Err(self.fail_and_preserve("expert staging side wait failed", e));
        }
        let base_addr = slot.scratch.ptr as usize;
        let cap = slot.scratch.bytes;
        let mut cache_ids = [None; 3];
        let homes = std::array::from_fn(|m| {
            let mat = mats[m];
            cache_ids[m] = mat.host_cache_addr();
            let (list, stride) = mat.host_resident();
            let per = mat.expert_bytes();
            Homes { list, stride, per }
        });
        for staged in &mut slot.staged {
            staged.clear();
        }
        slot.sources.clear();
        for run in plan(&homes, cap) {
            let Homes { list, stride, .. } = &homes[run.mat];
            let experts = &list[run.experts];
            if let Some(cache) = cache_ids[run.mat] {
                for home in experts {
                    let key = (cache, home.2);
                    if !slot.sources.contains(&key) {
                        slot.sources.push(key);
                    }
                }
            }
            // SAFETY: the run starts at the pinned slot of a host-cached expert and its slots are neighbours in one pinned chunk;
            // the host waits for `done` before this layer's cache can evict or free them (`wait`).
            let copied = unsafe {
                hip.side_copy_from_host(&self.side, &slot.scratch, run.at, experts[0].1, run.len)
            };
            if let Err(e) = copied {
                return Err(self.fail_and_preserve("expert staging copy failed", e));
            }
            let staged = experts.iter().enumerate();
            slot.staged[run.mat]
                .extend(staged.map(|(q, home)| (home.0, base_addr + run.at + q * stride)));
            self.counts.copies += 1;
            self.counts.experts += experts.len() as u64;
            self.counts.bytes += run.len as u64;
        }
        if let Err(e) = hip.record(&slot.done, Some(&self.side)) {
            return Err(self.fail_and_preserve("expert staging event record failed", e));
        }
        slot.layer = Some(il);
        self.counts.layers += 1;
        Ok(())
    }

    /// Takes the slot staged for layer `il`, if any: waits on the host for its copies (call it before the layer's host
    /// cache is touched). Returns the slot.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the wait fails.
    pub(crate) fn take(&mut self, hip: &Hip, il: usize) -> Result<Option<usize>, HipError> {
        self.check_usable()?;
        for k in 0..self.slots.len() {
            let slot = &mut self.slots[k];
            if slot.layer == Some(il) {
                if let Err(e) = hip.event_sync(&slot.done) {
                    return Err(self.fail_and_preserve("expert staging take wait failed", e));
                }
                slot.layer = None;
                slot.sources.clear();
                return Ok(Some(k));
            }
        }
        Ok(None)
    }

    /// Writes slot `k`'s pointer tables for the current maps of `mats` (after `ensure_host`) and returns them; `None` for a
    /// matrix with nothing staged (it keeps its own table).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a staged matrix has no table or its table does not fit; [`HipError::Hip`] when the wait
    /// for the slot's previous readers fails.
    pub(crate) fn tables(
        &mut self,
        hip: &Hip,
        k: usize,
        mats: [&Mat; 3],
    ) -> Result<[Option<&Buffer>; 3], HipError> {
        self.check_usable()?;
        // the launches that read these tables last (two layers ago) have finished before they are rewritten
        if let Err(e) = hip.event_sync(&self.slots[k].free) {
            return Err(self.fail_and_preserve("expert staging table free wait failed", e));
        }
        for (m, mat) in mats.iter().enumerate() {
            if self.slots[k].staged[m].is_empty() {
                continue;
            }
            // The side copies were proven done at `take` and the slot's previous main-stream readers at the `free` wait
            // above; nothing is queued for this layer yet. These two are deterministic host-only errors, so they return
            // without preserving/poisoning anything.
            let bytes = mat
                .staged_table_bytes(&self.slots[k].staged[m])
                .ok_or_else(|| HipError::Invalid("a staged matrix has no expert table".into()))?;
            self.slots[k].tabs[m].write_host(&bytes)?;
        }
        self.counts.used += 1;
        let slot = &self.slots[k];
        Ok(std::array::from_fn(|m| {
            (!slot.staged[m].is_empty()).then_some(&slot.tabs[m])
        }))
    }

    /// Marks slot `k` free once the main stream's launches queued so far (the layer's last read of it) have run.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the event cannot be recorded.
    pub(crate) fn release(&mut self, hip: &Hip, k: usize) -> Result<(), HipError> {
        self.check_usable()?;
        if let Err(e) = hip.record(&self.slots[k].free, None) {
            return Err(self.fail_and_preserve("expert staging release event record failed", e));
        }
        Ok(())
    }

    /// Waits for every queued copy and forgets the staged layers: for a path that touches the host caches without taking
    /// a slot (an earlier error left one staged).
    ///
    /// # Errors
    /// [`HipError::Hip`] when the wait fails.
    pub(crate) fn quiesce(&mut self) -> Result<(), HipError> {
        self.check_usable()?;
        if let Err(e) = self.sync_side() {
            return Err(self.fail_and_preserve("expert staging quiesce failed", e));
        }
        for s in &mut self.slots {
            s.layer = None;
            s.sources.clear();
        }
        Ok(())
    }
}

#[cfg(test)]
mod plan_tests {
    use super::{Homes, Run, plan};

    fn homes(list: &[(usize, usize, usize)]) -> Homes {
        Homes {
            list: list.to_vec(),
            stride: 512,
            per: 300,
        }
    }

    fn run(mat: usize, experts: std::ops::Range<usize>, at: usize, len: usize) -> Run {
        Run {
            mat,
            experts,
            at,
            len,
        }
    }

    #[test]
    fn neighbours_in_one_chunk_are_one_copy() {
        let mats = [
            // two neighbours, a gap, and a neighbour by address that is in another chunk
            homes(&[(7, 0, 0), (2, 512, 0), (9, 2048, 0), (4, 2560, 1)]),
            homes(&[]),
            homes(&[(7, 9000, 0)]),
        ];
        let want = [
            run(0, 0..2, 0, 812),
            run(0, 2..3, 1024, 300),
            run(0, 3..4, 1536, 300),
            run(2, 0..1, 2048, 300),
        ];
        assert_eq!(plan(&mats, 1 << 20), want);
    }

    #[test]
    fn the_first_expert_without_room_ends_the_plan() {
        let three = [(0, 0, 0), (1, 512, 0), (2, 1024, 0)];
        let mats = || [homes(&three), homes(&[(5, 0, 0)]), homes(&[(6, 0, 0)])];
        // room for two of three neighbours: nothing after them, though a later matrix would not have fit either way
        assert_eq!(plan(&mats(), 812), [run(0, 0..2, 0, 812)]);
        assert_eq!(plan(&mats(), 1323), [run(0, 0..2, 0, 812)]);
        assert_eq!(plan(&mats(), 1324), [run(0, 0..3, 0, 1324)]);
        // the next copy starts at 1536 and needs 300 bytes
        assert_eq!(plan(&mats(), 1835).len(), 1);
        assert_eq!(plan(&mats(), 1836).len(), 2);
        assert_eq!(plan(&mats(), 300), [run(0, 0..1, 0, 300)]);
        assert!(plan(&mats(), 299).is_empty() && plan(&mats(), 0).is_empty());
    }

    #[test]
    fn a_matrix_without_a_host_cache_is_passed_over() {
        let none = Homes {
            list: Vec::new(),
            stride: 0,
            per: 300,
        };
        let mats = [none, homes(&[(5, 64, 0)]), homes(&[])];
        assert_eq!(plan(&mats, 4096), [run(1, 0..1, 0, 300)]);
    }
}
