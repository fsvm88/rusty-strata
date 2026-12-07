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
}

/// The staging state of one model: the side stream and two slots.
pub(crate) struct ExpertStager {
    slots: [Slot; 2],
    next: usize,
    counts: StageCounts,
    /// The copy stream. The slots' buffers drop before it (declaration order), so `Drop` syncs it first.
    side: SideStream,
}

impl Drop for ExpertStager {
    fn drop(&mut self) {
        // the copies read pinned host slots and write the scratch: let them finish before either is freed
        let _ = self.side.sync();
    }
}

impl ExpertStager {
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
            })
        };
        Ok(Self {
            slots: [slot()?, slot()?],
            next: 0,
            counts: StageCounts::default(),
            side: hip.side_stream()?,
        })
    }

    /// The counters so far.
    pub(crate) fn counts(&self) -> StageCounts {
        self.counts
    }

    /// Whether a staged layer has not taken its slot yet (copies may still be in flight).
    pub(crate) fn pending(&self) -> bool {
        self.slots.iter().any(|s| s.layer.is_some())
    }

    /// Queues the copies of layer `il`'s host-cached experts (`mats`: gate, up, down) into the next slot, on the side
    /// stream: neighbouring slots of one pinned chunk as one copy, in address order, until the slot is full.
    ///
    /// # Errors
    /// [`HipError::Hip`] when a copy or an event cannot be queued.
    pub(crate) fn stage(&mut self, hip: &Hip, il: usize, mats: [&Mat; 3]) -> Result<(), HipError> {
        let k = self.next;
        self.next ^= 1;
        let slot = &mut self.slots[k];
        if slot.layer.is_some() {
            // a staged layer that never took its slot (an earlier error): its copies must end before the slot is rewritten
            hip.event_sync(&slot.done)?;
            slot.layer = None;
        }
        // the main stream's last launches that read this slot come first
        hip.side_wait(&self.side, &slot.free)?;
        let base_addr = slot.scratch.ptr as usize;
        let cap = slot.scratch.bytes;
        let mut off = 0usize;
        let mut full = false;
        for (m, mat) in mats.iter().enumerate() {
            slot.staged[m].clear();
            if full {
                continue;
            }
            let (list, stride) = mat.host_resident();
            let per = mat.expert_bytes();
            if list.is_empty() || stride < per || per == 0 {
                continue;
            }
            let mut i = 0;
            while i < list.len() {
                let mut j = i + 1;
                while j < list.len()
                    && list[j].2 == list[i].2
                    && list[j].1 == list[j - 1].1 + stride
                {
                    j += 1;
                }
                let at = off.next_multiple_of(SLOT_ALIGN);
                let room = cap.saturating_sub(at);
                let fit = if room < per {
                    0
                } else {
                    ((room - per) / stride + 1).min(j - i)
                };
                if fit == 0 {
                    full = true;
                    break;
                }
                let len = (fit - 1) * stride + per;
                // SAFETY: `list[i].1` is the pinned slot of a host-cached expert, the run's `fit` slots are neighbours in one
                // pinned chunk; the host waits for `done` before this layer's cache can evict or free them (`wait`).
                unsafe { hip.side_copy_from_host(&self.side, &slot.scratch, at, list[i].1, len)? };
                for q in 0..fit {
                    slot.staged[m].push((list[i + q].0, base_addr + at + q * stride));
                }
                self.counts.copies += 1;
                self.counts.experts += fit as u64;
                self.counts.bytes += len as u64;
                off = at + len;
                if fit < j - i {
                    full = true;
                    break;
                }
                i = j;
            }
        }
        hip.record(&slot.done, Some(&self.side))?;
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
        for (k, slot) in self.slots.iter_mut().enumerate() {
            if slot.layer == Some(il) {
                hip.event_sync(&slot.done)?;
                slot.layer = None;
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
        let slot = &self.slots[k];
        // the launches that read these tables last (two layers ago) have finished before they are rewritten
        hip.event_sync(&slot.free)?;
        for (m, mat) in mats.iter().enumerate() {
            if slot.staged[m].is_empty() {
                continue;
            }
            let bytes = mat
                .staged_table_bytes(&slot.staged[m])
                .ok_or_else(|| HipError::Invalid("a staged matrix has no expert table".into()))?;
            slot.tabs[m].write_host(&bytes)?;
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
        hip.record(&self.slots[k].free, None)
    }

    /// Waits for every queued copy and forgets the staged layers: for a path that touches the host caches without taking
    /// a slot (an earlier error left one staged).
    ///
    /// # Errors
    /// [`HipError::Hip`] when the wait fails.
    pub(crate) fn quiesce(&mut self) -> Result<(), HipError> {
        self.side.sync()?;
        for s in &mut self.slots {
            s.layer = None;
        }
        Ok(())
    }
}
