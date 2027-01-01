//! Whether a device-local allocation may be made (ADR 0066, S19-R178). Device-free: the caller reads the card.

/// The free memory every allocation has to leave, when nothing says otherwise.
pub const DEFAULT_FLOOR: u64 = 1024 << 20;

/// The lowest floor that can be asked for.
pub const MIN_FLOOR: u64 = 256 << 20;

/// The floor for a `STRATA_VRAM_FLOOR_MIB` of `mib`.
#[must_use]
pub fn floor_of(mib: Option<u64>) -> u64 {
    mib.map_or(DEFAULT_FLOOR, |m| m.saturating_mul(1 << 20).max(MIN_FLOOR))
}

/// How far below the floor an allocation may land before it is taken back: what the driver adds to a request.
const OVERHEAD: u64 = 64 << 20;

/// Whether the card, read after an allocation, has less than the floor: another program took memory in between, so the
/// allocation is given back (S19-R188). An unread card keeps it: it was admitted on a figure.
#[must_use]
pub fn overdrawn(free_after: Option<u64>, floor: u64) -> bool {
    free_after.is_some_and(|free| free < floor.saturating_sub(OVERHEAD))
}

/// What whoever sizes against free memory keeps for `configured`: at least the floor and [`SLACK`], so that what is
/// allocated afterwards is still admitted (S19-R186).
#[must_use]
pub fn kept_free(configured: u64, floor: u64) -> u64 {
    configured.max(floor.saturating_add(SLACK))
}

/// The room above the floor that sizing leaves for what comes after it (a pass's own scratch; not measured).
pub const SLACK: u64 = 256 << 20;

/// The free memory to decide with: the smaller of the driver's and the kernel's figures, either alone when the other is
/// missing, `None` when both are.
#[must_use]
pub fn free_of(driver: Option<u64>, kernel: Option<u64>) -> Option<u64> {
    match (driver, kernel) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Why an allocation is not made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// The bytes that would have had to be free beyond what was; all of it when the free figure is unknown.
    pub short: u64,
    /// The reason, with the figures.
    pub what: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.what)
    }
}

/// Admits an allocation of `size` bytes that leaves at least `floor` of `free` free.
///
/// # Errors
/// A [`Refusal`], also when `free` is unknown.
pub fn admit(size: u64, free: Option<u64>, floor: u64) -> Result<(), Refusal> {
    let Some(free) = free else {
        return Err(Refusal {
            short: size,
            what: "the card's free memory cannot be read, so no video memory is allocated"
                .to_owned(),
        });
    };
    if size <= free.saturating_sub(floor) {
        return Ok(());
    }
    Err(Refusal {
        short: size.saturating_add(floor).saturating_sub(free),
        what: format!(
            "refusing {} MiB of video memory: {} MiB are free and {} MiB have to stay free",
            size.div_ceil(1 << 20),
            free >> 20,
            floor >> 20
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    // covers S19-R178, S19-R180
    #[test]
    fn an_allocation_must_leave_the_floor_free() {
        let floor = 1024 * MIB;
        assert!(admit(976 * MIB, Some(2000 * MIB), floor).is_ok());
        assert!(admit(976 * MIB + 1, Some(2000 * MIB), floor).is_err());
        // below the floor nothing is admitted, however small
        assert!(admit(4, Some(1000 * MIB), floor).is_err());
        // S19-R180: what is missing
        assert_eq!(
            admit(MIB, Some(1000 * MIB), floor).unwrap_err().short,
            25 * MIB
        );
        assert!(admit(0, Some(1024 * MIB), floor).is_ok());
    }

    // covers S19-R188
    #[test]
    fn an_allocation_that_landed_below_the_floor_is_taken_back() {
        let floor = 1024 * MIB;
        assert!(!overdrawn(Some(floor), floor));
        assert!(!overdrawn(Some(floor - OVERHEAD), floor));
        assert!(overdrawn(Some(floor - OVERHEAD - 1), floor));
        assert!(!overdrawn(None, floor));
    }

    // covers S19-R186
    #[test]
    fn sizing_never_keeps_less_than_the_floor_and_the_slack() {
        let floor = 1024 * MIB;
        assert_eq!(kept_free(500 * MIB, floor), 1280 * MIB);
        assert_eq!(kept_free(4000 * MIB, floor), 4000 * MIB);
    }

    // covers S19-R178
    #[test]
    fn an_unreadable_card_is_refused() {
        let e = admit(4, None, DEFAULT_FLOOR).unwrap_err();
        assert!(e.what.contains("cannot be read"), "{e}");
    }

    // covers S19-R178
    #[test]
    fn the_smaller_figure_counts_and_the_floor_cannot_be_switched_off() {
        assert_eq!(free_of(Some(5), Some(3)), Some(3));
        assert_eq!(free_of(Some(5), None), Some(5));
        assert_eq!(free_of(None, Some(3)), Some(3));
        assert_eq!(free_of(None, None), None);
        assert_eq!(floor_of(None), DEFAULT_FLOOR);
        assert_eq!(floor_of(Some(0)), MIN_FLOOR);
        assert_eq!(floor_of(Some(2000)), 2000 * MIB);
    }
}
