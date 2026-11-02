//! The expert residency table on the device side (ADR 0018, spec S08-R011/R012): the planner's [`Placement`] as the
//! `(layer, expert) -> slot` table the expert kernels will read.
//!
//! `strata_engine::expert_plan::plan` decides *which* experts are resident (the prefix of the profile's ranking that
//! fits); this module only converts that decision into the dense form a storage buffer holds, and checks the one thing
//! the kernels rely on: every resident expert has a distinct slot, and everything else is `-1` (read from host memory,
//! slice 3 of ADR 0018).
//!
//! Slice 1 of ADR 0018 was data with no consumer; since slice 2 the per-token device MoE layer consumes it:
//! [`crate::MoeLayer::new_with_residency`] uploads a layer's slice of the table (binding 8 of the expert matvecs) and
//! the kernels translate a routed expert id through it. The engine does not wire a plan in yet (slice 4), so the
//! all-resident table is still what every engine path builds today.

use strata_engine::expert_plan::Placement;

/// A layer's expert slot: the index of an expert in the device's per-layer expert stack, or [`NOT_RESIDENT`].
pub const NOT_RESIDENT: i32 = -1;

/// The device-side view of one [`Placement`] (S08-R012): `(layer, expert) -> slot`, dense over `n_layers * n_expert`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertResidency {
    n_layers: usize,
    n_expert: usize,
    /// `slots[layer * n_expert + expert]`: the expert's slot on the device, or [`NOT_RESIDENT`].
    slots: Vec<i32>,
    /// How many experts are resident (the slots are `0..resident` per layer, in the planner's order).
    resident: usize,
}

impl ExpertResidency {
    /// Every expert of every layer resident, in model order (the default: the current engine keeps whole layers, so a
    /// device layer already holds all of its experts).
    #[must_use]
    pub fn all(n_layers: usize, n_expert: usize) -> Self {
        let mut slots = Vec::with_capacity(n_layers * n_expert);
        for _ in 0..n_layers {
            for e in 0..n_expert {
                slots.push(e as i32);
            }
        }
        Self {
            n_layers,
            n_expert,
            slots,
            resident: n_layers * n_expert,
        }
    }

    /// Converts the planner's prefix into the table. Slots are assigned per layer in the order the planner lists the
    /// experts (so a layer's stack is uploaded in that order), and an expert outside the prefix is [`NOT_RESIDENT`].
    ///
    /// # Panics
    /// If `placement` names a layer or expert outside `n_layers`/`n_expert`, or lists an expert twice: the planner
    /// never does either, and a table that violated it would make a kernel read the wrong weights.
    #[must_use]
    pub fn from_placement(placement: &Placement, n_layers: usize, n_expert: usize) -> Self {
        let mut slots = vec![NOT_RESIDENT; n_layers * n_expert];
        let mut next = vec![0i32; n_layers];
        for &(layer, expert) in &placement.resident {
            let (l, e) = (layer as usize, expert as usize);
            assert!(
                l < n_layers && e < n_expert,
                "the placement names expert {e} of layer {l}, outside {n_layers}x{n_expert}"
            );
            let slot = &mut slots[l * n_expert + e];
            assert!(
                *slot == NOT_RESIDENT,
                "the placement lists expert {e} of layer {l} twice"
            );
            *slot = next[l];
            next[l] += 1;
        }
        Self {
            n_layers,
            n_expert,
            slots,
            resident: placement.resident.len(),
        }
    }

    /// The table, dense over `n_layers * n_expert`, as the kernels will read it.
    #[must_use]
    pub fn slots(&self) -> &[i32] {
        &self.slots
    }

    /// One layer's slice of the table (`n_expert` entries in expert id order), the form a device layer uploads
    /// (ADR 0018 slice 2).
    ///
    /// # Panics
    /// If `layer` is outside the table.
    #[must_use]
    pub fn layer_map(&self, layer: usize) -> &[i32] {
        &self.slots[layer * self.n_expert..(layer + 1) * self.n_expert]
    }

    /// The layers the table spans.
    #[must_use]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// The experts per layer the table spans.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// The table as the bytes of an `i32` storage buffer (little endian), ready to upload.
    #[must_use]
    pub fn slot_map_bytes(&self) -> Vec<u8> {
        self.slots.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    /// How many experts are resident.
    #[must_use]
    pub fn resident(&self) -> usize {
        self.resident
    }

    /// How many experts the table spans (`n_layers * n_expert`).
    #[must_use]
    pub fn total(&self) -> usize {
        self.slots.len()
    }

    /// The slot of one expert, or [`NOT_RESIDENT`].
    #[must_use]
    pub fn slot(&self, layer: usize, expert: usize) -> i32 {
        self.slots[layer * self.n_expert + expert]
    }

    /// Whether every expert is resident (the only state the engine serves today: ADR 0018 slice 2/3).
    #[must_use]
    pub fn is_all_resident(&self) -> bool {
        self.slots.iter().all(|&s| s != NOT_RESIDENT)
    }

    /// The number of slots a layer must have room for: the largest slot plus one (0 when the layer has none).
    #[must_use]
    pub fn layer_slots(&self, layer: usize) -> usize {
        self.slots[layer * self.n_expert..(layer + 1) * self.n_expert]
            .iter()
            .filter(|&&s| s != NOT_RESIDENT)
            .map(|&s| s as usize + 1)
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::{ExpertResidency, NOT_RESIDENT};
    use strata_engine::expert_plan::{Placement, Profile, plan};

    fn placement(resident: &[(u16, u16)]) -> Placement {
        Placement {
            resident: resident.to_vec(),
            resident_bytes: resident.len() as u64 * 100,
            host_bytes: 8 * 8 * 100,
            expected_hit_rate: None,
            fits_host: true,
        }
    }

    #[test]
    fn all_resident_is_model_order() {
        let r = ExpertResidency::all(2, 3);
        assert!(r.is_all_resident());
        assert_eq!(r.slots(), &[0, 1, 2, 0, 1, 2]);
        assert_eq!(r.resident(), 6);
        assert_eq!(r.slot(1, 2), 2);
        assert_eq!(r.layer_slots(0), 3);
    }

    #[test]
    fn the_planners_prefix_becomes_per_layer_slots() {
        // layer 0 experts 2 and 0 are resident (the planner's order), layer 1 expert 1 is not.
        let p = placement(&[(0, 2), (1, 1), (0, 0)]);
        let r = ExpertResidency::from_placement(&p, 2, 3);
        assert_eq!(r.slot(0, 2), 0);
        assert_eq!(r.slot(0, 0), 1);
        assert_eq!(r.slot(0, 1), NOT_RESIDENT);
        assert_eq!(r.slot(1, 1), 0);
        assert_eq!(r.slot(1, 0), NOT_RESIDENT);
        assert!(!r.is_all_resident());
        assert_eq!(r.resident(), 3);
        assert_eq!(r.total(), 6);
        assert_eq!(r.layer_slots(0), 2);
        assert_eq!(r.layer_slots(1), 1);
        // the bytes are the table, little endian
        assert_eq!(r.slot_map_bytes().len(), 6 * 4);
        // layer 0 dense order is [expert 0, 1, 2] = [slot 1, host, slot 0]
        assert_eq!(&r.slot_map_bytes()[..4], &1i32.to_le_bytes());
        assert_eq!(&r.slot_map_bytes()[4..8], &NOT_RESIDENT.to_le_bytes());
        assert_eq!(&r.slot_map_bytes()[8..12], &0i32.to_le_bytes());
    }

    #[test]
    fn an_empty_placement_is_all_host() {
        let r = ExpertResidency::from_placement(&placement(&[]), 3, 4);
        assert_eq!(r.resident(), 0);
        assert!(r.slots().iter().all(|&s| s == NOT_RESIDENT));
        assert!(!r.is_all_resident());
        assert_eq!(r.layer_slots(2), 0);
    }

    #[test]
    fn it_agrees_with_the_planner_and_never_exceeds_the_budget() {
        // Three layers, four experts each, 100 bytes per expert: budgets of 0, 350, 700 and 5000 bytes.
        let profile = Profile::from_counts(3, 4, 12, &[9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 1]);
        let bytes = |_l: u16| 100u64;
        for budget in [0u64, 350, 700, 5000] {
            let p = plan(budget, 1 << 30, &profile, &bytes, None);
            let r = ExpertResidency::from_placement(&p, 3, 4);
            assert_eq!(r.resident(), p.resident.len(), "budget {budget}");
            assert!(
                p.resident_bytes <= budget,
                "budget {budget}: the planner exceeded it"
            );
            // every resident expert of the plan has a slot, and every slot is inside the layer's slot count
            for &(l, e) in &p.resident {
                assert_ne!(r.slot(l as usize, e as usize), NOT_RESIDENT);
                assert!((r.slot(l as usize, e as usize) as usize) < r.layer_slots(l as usize));
            }
            // the total across layers is the budget's expert count
            let slots: usize = (0..3).map(|l| r.layer_slots(l)).sum();
            assert_eq!(slots, p.resident.len(), "budget {budget}");
        }
    }

    #[test]
    fn a_bigger_budget_is_a_superset_of_the_slots() {
        let profile = Profile::from_counts(2, 3, 6, &[6, 5, 4, 3, 2, 1]);
        let bytes = |_l: u16| 100u64;
        let small =
            ExpertResidency::from_placement(&plan(200, 1 << 30, &profile, &bytes, None), 2, 3);
        let big =
            ExpertResidency::from_placement(&plan(500, 1 << 30, &profile, &bytes, None), 2, 3);
        for l in 0..2 {
            for e in 0..3 {
                if small.slot(l, e) != NOT_RESIDENT {
                    assert_ne!(big.slot(l, e), NOT_RESIDENT, "layer {l} expert {e}");
                }
            }
        }
        assert!(big.resident() >= small.resident());
    }
}
