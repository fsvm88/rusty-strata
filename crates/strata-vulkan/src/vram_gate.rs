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

/// The free memory to decide with: the smaller of the driver's and the kernel's figures, either alone when the other is
/// missing, `None` when both are.
#[must_use]
pub fn free_of(driver: Option<u64>, kernel: Option<u64>) -> Option<u64> {
    match (driver, kernel) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Admits an allocation of `size` bytes that leaves at least `floor` of `free` free.
///
/// # Errors
/// The reason, with the figures; also when `free` is unknown.
pub fn admit(size: u64, free: Option<u64>, floor: u64) -> Result<(), String> {
    let Some(free) = free else {
        return Err(
            "the card's free memory cannot be read, so no video memory is allocated".to_owned(),
        );
    };
    if size <= free.saturating_sub(floor) {
        return Ok(());
    }
    Err(format!(
        "refusing {} MiB of video memory: {} MiB are free and {} MiB have to stay free",
        size.div_ceil(1 << 20),
        free >> 20,
        floor >> 20
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    // covers S19-R178
    #[test]
    fn an_allocation_must_leave_the_floor_free() {
        let floor = 1024 * MIB;
        assert!(admit(976 * MIB, Some(2000 * MIB), floor).is_ok());
        assert!(admit(976 * MIB + 1, Some(2000 * MIB), floor).is_err());
        // below the floor nothing is admitted, however small
        assert!(admit(4, Some(1000 * MIB), floor).is_err());
        assert!(admit(0, Some(1024 * MIB), floor).is_ok());
    }

    // covers S19-R178
    #[test]
    fn an_unreadable_card_is_refused() {
        let e = admit(4, None, DEFAULT_FLOOR).unwrap_err();
        assert!(e.contains("cannot be read"), "{e}");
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
