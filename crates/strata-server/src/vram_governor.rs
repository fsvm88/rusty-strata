//! The VRAM governor's arithmetic (ADR 0056, S19-R149/R150): the device expert cache is sized and resized around a reserve
//! of free card memory kept for other programs, instead of a fixed size. Pure functions, so the policy is tested without a
//! device; the HIP engine (`hip.rs`) measures the card and applies the decisions with the in-place resize (ADR 0021 D10).

/// The smallest grow worth a resize pass after a load (S19-R150): below it the settle holds.
pub const MIN_GROW_BYTES: u64 = 64 << 20;

/// The load's expert budget (S19-R149): the card's free memory minus the reserve and the estimate of the non-expert
/// device bytes (`fixed`), capped by the ceiling (`device.expert_cache_mib`, when set) and by the routed experts' bytes.
/// Zero when the reserve and the fixed bytes already take all of `free`.
#[must_use]
pub fn initial_expert_budget(
    free: u64,
    reserve: u64,
    fixed: u64,
    ceiling: Option<u64>,
    experts_total: u64,
) -> u64 {
    free.saturating_sub(reserve)
        .saturating_sub(fixed)
        .min(ceiling.unwrap_or(u64::MAX))
        .min(experts_total)
}

/// What the settle after a load does (S19-R150).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Settle {
    /// Free this many bytes of the coldest resident experts: the card is below the reserve by that much.
    Shrink(u64),
    /// Add up to this many bytes of the hottest missing experts.
    Grow(u64),
    /// Leave the cache as it is.
    Hold,
}

/// The settle decision from the card's measured `free` memory, the `reserve`, the bytes the resident experts hold, the
/// ceiling and the routed experts' total bytes: a shrink by the shortfall below the reserve; else a grow by the room above
/// it, capped so the resident bytes stay within the ceiling and the experts' total, when that is at least `min_grow`
/// ([`MIN_GROW_BYTES`] for the automatic settles; an operator's `POST /v1/vram` takes any room, S19-R156); else hold.
#[must_use]
pub fn settle(
    free: u64,
    reserve: u64,
    resident: u64,
    ceiling: Option<u64>,
    experts_total: u64,
    min_grow: u64,
) -> Settle {
    if free < reserve {
        return Settle::Shrink(reserve - free);
    }
    let cap = ceiling
        .unwrap_or(u64::MAX)
        .min(experts_total)
        .saturating_sub(resident);
    let grow = (free - reserve).min(cap);
    if grow > 0 && grow >= min_grow {
        Settle::Grow(grow)
    } else {
        Settle::Hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    // covers S19-R149
    #[test]
    fn the_budget_is_free_minus_reserve_minus_fixed() {
        assert_eq!(
            initial_expert_budget(14_000 * MIB, 1_024 * MIB, 5_000 * MIB, None, 20_000 * MIB),
            7_976 * MIB
        );
    }

    // covers S19-R149
    #[test]
    fn the_ceiling_and_the_experts_total_cap_the_budget() {
        let b = |ceiling, total| {
            initial_expert_budget(14_000 * MIB, 1_024 * MIB, 5_000 * MIB, ceiling, total)
        };
        assert_eq!(b(Some(7_168 * MIB), 20_000 * MIB), 7_168 * MIB);
        assert_eq!(b(None, 3_000 * MIB), 3_000 * MIB);
        assert_eq!(b(Some(9_000 * MIB), 20_000 * MIB), 7_976 * MIB);
    }

    // covers S19-R149
    #[test]
    fn the_budget_saturates_at_zero() {
        assert_eq!(
            initial_expert_budget(900 * MIB, 1_024 * MIB, 0, None, u64::MAX),
            0
        );
        assert_eq!(
            initial_expert_budget(5_000 * MIB, 1_024 * MIB, 4_000 * MIB, None, u64::MAX),
            0
        );
    }

    // covers S19-R150
    #[test]
    fn below_the_reserve_the_settle_shrinks_by_the_shortfall() {
        assert_eq!(
            settle(
                600 * MIB,
                1_024 * MIB,
                7_000 * MIB,
                None,
                u64::MAX,
                MIN_GROW_BYTES
            ),
            Settle::Shrink(424 * MIB)
        );
    }

    // covers S19-R150
    #[test]
    fn above_the_reserve_the_settle_grows_within_the_ceiling() {
        let total = 20_000 * MIB;
        assert_eq!(
            settle(
                3_024 * MIB,
                1_024 * MIB,
                5_000 * MIB,
                None,
                total,
                MIN_GROW_BYTES
            ),
            Settle::Grow(2_000 * MIB)
        );
        // the ceiling leaves 500 MiB of room
        assert_eq!(
            settle(
                3_024 * MIB,
                1_024 * MIB,
                6_668 * MIB,
                Some(7_168 * MIB),
                total,
                MIN_GROW_BYTES
            ),
            Settle::Grow(500 * MIB)
        );
        // every expert is already resident
        assert_eq!(
            settle(3_024 * MIB, 1_024 * MIB, total, None, total, MIN_GROW_BYTES),
            Settle::Hold
        );
    }

    // covers S19-R156
    #[test]
    fn an_operator_settle_takes_any_room_within_the_ceiling() {
        assert_eq!(
            settle(9_000 * MIB, 1_024 * MIB, 0, Some(2 * MIB), u64::MAX, 0),
            Settle::Grow(2 * MIB)
        );
        assert_eq!(
            settle(
                9_000 * MIB,
                1_024 * MIB,
                2 * MIB,
                Some(2 * MIB),
                u64::MAX,
                0
            ),
            Settle::Hold
        );
    }

    // covers S19-R150
    #[test]
    fn a_grow_below_the_minimum_holds() {
        assert_eq!(
            settle(1_087 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Settle::Hold
        );
        assert_eq!(
            settle(1_088 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Settle::Grow(MIN_GROW_BYTES)
        );
        assert_eq!(
            settle(1_024 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Settle::Hold
        );
        // at the ceiling: no room, whatever the card has free
        assert_eq!(
            settle(
                9_000 * MIB,
                1_024 * MIB,
                7_168 * MIB,
                Some(7_168 * MIB),
                u64::MAX,
                MIN_GROW_BYTES
            ),
            Settle::Hold
        );
    }
}
