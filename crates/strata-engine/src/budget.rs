//! The memory budget rules (ADR 0063): pure arithmetic on a free figure and the reserve that stays free for others. The
//! same for card memory and host RAM; the callers measure and act.

/// What to do with what this process holds, to keep a reserve free for others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Give back this many bytes.
    Shrink(u64),
    /// Take up to this many bytes more.
    Grow(u64),
    /// Leave it as it is.
    Hold,
}

/// The settle decision from the card's measured `free` memory, the `reserve`, the bytes the resident experts hold, the
/// ceiling and the routed experts' total bytes: a shrink by the shortfall below the reserve; else a grow by the room above
/// it, capped so the resident bytes stay within the ceiling and the experts' total, when that is at least `min_grow`
/// (the governor's `MIN_GROW_BYTES` for the automatic settles; an operator's `POST /v1/vram` takes any room, S19-R156); else hold.
#[must_use]
pub fn settle(
    free: u64,
    reserve: u64,
    resident: u64,
    ceiling: Option<u64>,
    experts_total: u64,
    min_grow: u64,
) -> Verdict {
    if free < reserve {
        return Verdict::Shrink(reserve - free);
    }
    let cap = ceiling
        .unwrap_or(u64::MAX)
        .min(experts_total)
        .saturating_sub(resident);
    let grow = (free - reserve).min(cap);
    if grow > 0 && grow >= min_grow {
        Verdict::Grow(grow)
    } else {
        Verdict::Hold
    }
}

/// Brings the card to the `reserve` exactly, whichever side of it `free` is on (a resize an operator asks for, S08-R016).
#[must_use]
pub fn to_reserve(free: u64, reserve: u64) -> Verdict {
    match free.checked_sub(reserve) {
        Some(room) => Verdict::Grow(room),
        None => Verdict::Shrink(reserve - free),
    }
}

/// Only frees what is missing from the `reserve`: after a grow that overshot, and for the governor's shrink, whose measurement is a
/// moment old.
#[must_use]
pub fn up_to_reserve(free: u64, reserve: u64) -> Verdict {
    match reserve.checked_sub(free) {
        Some(short) if short > 0 => Verdict::Shrink(short),
        _ => Verdict::Hold,
    }
}

/// Adds the `wanted` bytes that the governor decided on, as far as the card still has them above the `reserve`.
#[must_use]
pub fn grow_above_reserve(wanted: u64, free: u64, reserve: u64) -> Verdict {
    match wanted.min(free.saturating_sub(reserve)) {
        0 => Verdict::Hold,
        bytes => Verdict::Grow(bytes),
    }
}

/// What the other programs hold of the card's `total` bytes when this process holds `ours`.
#[must_use]
pub fn held_by_others(total: u64, free: u64, ours: u64) -> u64 {
    total.saturating_sub(free).saturating_sub(ours)
}

#[cfg(test)]
mod tests {
    use super::{Verdict, settle, to_reserve, up_to_reserve};

    #[test]
    fn a_shortfall_shrinks_and_room_grows_up_to_the_ceiling() {
        assert_eq!(settle(10, 30, 0, None, 100, 1), Verdict::Shrink(20));
        assert_eq!(settle(90, 30, 5, Some(25), 100, 1), Verdict::Grow(20));
        assert_eq!(settle(31, 30, 0, None, 100, 2), Verdict::Hold);
        assert_eq!(to_reserve(50, 30), Verdict::Grow(20));
        assert_eq!(to_reserve(10, 30), Verdict::Shrink(20));
    }

    #[test]
    fn up_to_the_reserve_only_ever_gives_back() {
        assert_eq!(up_to_reserve(10, 30), Verdict::Shrink(20));
        assert_eq!(up_to_reserve(30, 30), Verdict::Hold);
        assert_eq!(up_to_reserve(u64::MAX, 30), Verdict::Hold);
    }
}
