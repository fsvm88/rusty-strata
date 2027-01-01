//! Which slot of which slab an expert lives in (ADR 0066). Device-free: the slabs are numbers here. Each slab holds
//! slots of one layout (the byte sizes of an expert's matrices), so a freed slot always fits the next expert of that
//! shape and nothing inside a slab fragments. The idea is upstream Strata's banked expert slabs (MIT).

use std::collections::BTreeMap;

/// The size a slab aims for: also the step in which memory goes back to the card.
pub const SLAB_BYTES: u64 = 128 << 20;

/// Where in a slot each matrix of `layout` starts, and the slot's size, with every start a multiple of `align`.
#[must_use]
pub fn offsets(layout: &[u64], align: u64) -> (Vec<u64>, u64) {
    let align = align.max(1);
    let mut at = 0u64;
    let starts = layout
        .iter()
        .map(|&size| {
            let start = at;
            at = at.saturating_add(size).next_multiple_of(align);
            start
        })
        .collect();
    (starts, at)
}

/// The slots of a new slab: as many as fit [`SLAB_BYTES`], no more than `wanted`, and at least one.
#[must_use]
pub fn slots_of(slot_bytes: u64, wanted: usize) -> usize {
    let fit = usize::try_from(SLAB_BYTES / slot_bytes.max(1)).unwrap_or(usize::MAX);
    fit.min(wanted).max(1)
}

struct Slab {
    layout: Vec<u64>,
    free: Vec<usize>,
    slots: usize,
}

/// The occupancy of the slabs.
#[derive(Default)]
pub struct SlabPlan {
    slabs: BTreeMap<u64, Slab>,
    next: u64,
}

impl SlabPlan {
    /// A free slot for `layout`, as `(slab, slot)`, from a slab that already exists.
    pub fn take(&mut self, layout: &[u64]) -> Option<(u64, usize)> {
        self.slabs
            .iter_mut()
            .filter(|(_, s)| s.layout == layout)
            .find_map(|(&id, s)| s.free.pop().map(|slot| (id, slot)))
    }

    /// Records a new slab of `slots` slots for `layout` and takes its first slot.
    pub fn add(&mut self, layout: &[u64], slots: usize) -> (u64, usize) {
        let id = self.next;
        self.next += 1;
        let slots = slots.max(1);
        self.slabs.insert(
            id,
            Slab {
                layout: layout.to_vec(),
                // popped from the back: slot 1 next
                free: (1..slots).rev().collect(),
                slots,
            },
        );
        (id, 0)
    }

    /// Returns a slot. `true` when that left the slab empty and it was forgotten.
    pub fn give(&mut self, slab: u64, slot: usize) -> bool {
        let Some(s) = self.slabs.get_mut(&slab) else {
            return false;
        };
        s.free.push(slot);
        if s.free.len() < s.slots {
            return false;
        }
        self.slabs.remove(&slab);
        true
    }

    /// Slabs held.
    #[must_use]
    pub fn slabs(&self) -> usize {
        self.slabs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // covers S19-R179
    #[test]
    fn matrices_start_aligned_inside_a_slot() {
        assert_eq!(offsets(&[100, 256, 1], 256), (vec![0, 256, 512], 768));
        assert_eq!(offsets(&[], 256), (vec![], 0));
    }

    // covers S19-R179
    #[test]
    fn a_slab_holds_what_fits_what_is_wanted_and_never_nothing() {
        assert_eq!(slots_of(SLAB_BYTES / 4, 100), 4);
        assert_eq!(slots_of(SLAB_BYTES / 4, 3), 3);
        assert_eq!(slots_of(SLAB_BYTES * 2, 3), 1);
        assert_eq!(slots_of(1024, 0), 1);
    }

    // covers S19-R179
    #[test]
    fn a_slot_is_reused_by_its_own_layout_and_an_empty_slab_goes() {
        let mut p = SlabPlan::default();
        let (a, first) = p.add(&[8, 8], 2);
        assert_eq!(p.take(&[8, 8]), Some((a, 1)));
        // full, and another layout never gets into it
        assert_eq!(p.take(&[8, 8]), None);
        assert!(!p.give(a, first));
        assert_eq!(p.take(&[16]), None);
        assert_eq!(p.take(&[8, 8]), Some((a, first)));
        assert!(!p.give(a, 0));
        assert!(p.give(a, 1), "the last slot frees the slab");
        assert_eq!(p.slabs(), 0);
        assert_eq!(p.take(&[8, 8]), None);
    }
}
