//! Waiting for freed memory, and asking for less when refused (ADR 0067). Device-free: the caller supplies the card's
//! free figure, the way to wait and the request.

use std::time::Duration;

/// How often one refused load is tried (`ExpertPool::ensure_making_room`).
pub(crate) const ATTEMPTS: usize = 4;
/// The longest wait for freed memory to show, and the step it is looked for in.
pub(crate) const SETTLE_LIMIT: Duration = Duration::from_secs(2);
const SETTLE_STEP: Duration = Duration::from_millis(5);

/// The card as the loop sees it.
pub(crate) trait Card {
    /// The free memory now, `None` when it cannot be read.
    fn free(&self) -> Option<u64>;
    fn sleep(&self, d: Duration);
}

/// Waits until `want` bytes are free: freed memory shows up late. Gives up after [`SETTLE_LIMIT`].
pub(crate) fn settle(card: &impl Card, want: u64) {
    let mut waited = Duration::ZERO;
    while waited < SETTLE_LIMIT && card.free().is_some_and(|free| free < want) {
        card.sleep(SETTLE_STEP);
        waited += SETTLE_STEP;
    }
}

/// Builds within `budget` (no more than `most`, what there is to hold: a budget may be `u64::MAX`), and for less each time that is refused: lower by what was missing, `step` at least. Returns
/// what was built and the budget it was built for. A build that fails has to free what it made.
///
/// # Errors
/// The refusal at a budget of nothing (the build's own minimum), or any other error.
pub(crate) fn fit<T, E>(
    card: &impl Card,
    budget: u64,
    most: u64,
    step: u64,
    short: impl Fn(&E) -> Option<u64>,
    mut build: impl FnMut(u64) -> Result<T, E>,
) -> Result<(T, u64), E> {
    let mut budget = budget.min(most);
    loop {
        let before = card.free();
        let refused = match build(budget) {
            Ok(t) => return Ok((t, budget)),
            Err(e) => e,
        };
        let Some(missing) = short(&refused).filter(|_| budget > 0) else {
            return Err(refused);
        };
        budget = budget.saturating_sub(missing.max(step).max(1));
        // what the failed build made has to be free again before the next
        if let Some(before) = before {
            settle(card, before);
        }
    }
}

/// How many of the allocations `sizes` (in slots, the last dropped first) stay for a pool of `target` slots: as few as
/// hold no more than `target`, and never fewer than hold `min` (S19-R183).
pub(crate) fn segments_kept(sizes: &[usize], target: usize, min: usize) -> usize {
    let mut kept = sizes.len();
    let mut capacity: usize = sizes.iter().sum();
    while kept > 0 && capacity > target && capacity - sizes[kept - 1] >= min {
        capacity -= sizes[kept - 1];
        kept -= 1;
    }
    kept
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// Free memory that shows what was given back only after `late` sleeps.
    #[derive(Default)]
    struct Scripted {
        free: Cell<u64>,
        pending: Cell<u64>,
        late: Cell<u32>,
        slept: Cell<u32>,
    }

    impl Card for Scripted {
        fn free(&self) -> Option<u64> {
            Some(self.free.get())
        }

        fn sleep(&self, _: Duration) {
            self.slept.set(self.slept.get() + 1);
            if self.slept.get() >= self.late.get() {
                self.free.set(self.free.get() + self.pending.take());
            }
        }
    }

    /// Asks for `size` bytes of `card`.
    fn take(card: &Scripted, size: u64) -> Result<(), u64> {
        match size.checked_sub(card.free.get()) {
            Some(short) if short > 0 => Err(short),
            _ => Ok(()),
        }
    }

    // covers S19-R181
    #[test]
    fn freed_memory_is_waited_for_and_the_wait_is_bounded() {
        let card = Scripted::default();
        card.late.set(3);
        card.pending.set(100);
        settle(&card, 100);
        assert_eq!((card.free.get(), card.slept.get()), (100, 3));
        // what never shows: someone else has it
        card.slept.set(0);
        settle(&card, 200);
        let steps = (SETTLE_LIMIT.as_millis() / SETTLE_STEP.as_millis()) as u32;
        assert_eq!(card.slept.get(), steps);
    }

    // covers S19-R183, S19-R184
    #[test]
    fn a_refused_size_is_built_smaller_until_it_fits() {
        let card = Scripted::default();
        card.free.set(70);
        let mut tried = Vec::new();
        let got = fit(
            &card,
            100,
            1000,
            20,
            |&short: &u64| Some(short),
            |budget| {
                tried.push(budget);
                take(&card, budget)
            },
        );
        // 30 were missing; one step of 20 at least would have been taken for less
        assert_eq!((got, tried), (Ok(((), 70)), vec![100, 70]));

        card.free.set(0);
        let got = fit(
            &card,
            50,
            1000,
            20,
            |&short: &u64| Some(short),
            |b| take(&card, b),
        );
        assert_eq!(got, Ok(((), 0)));
        let got: Result<((), u64), u64> =
            fit(&card, 50, 1000, 20, |&short: &u64| Some(short), |_| Err(1));
        assert_eq!(got, Err(1));
    }

    // covers S19-R183, S19-R184
    #[test]
    fn an_unlimited_budget_starts_from_what_there_is_to_hold() {
        let card = Scripted::default();
        card.free.set(60);
        let mut tries = 0;
        let got = fit(
            &card,
            u64::MAX,
            100,
            20,
            |&short: &u64| Some(short),
            |budget| {
                tries += 1;
                assert!(tries < 5, "still asking for {budget}");
                take(&card, budget)
            },
        );
        assert_eq!(got, Ok(((), 60)));
    }

    // covers S19-R183
    #[test]
    fn a_shrink_drops_a_whole_segment_more_rather_than_one_less() {
        // 4 segments of 8 slots, one slot to free: a whole segment goes
        assert_eq!(segments_kept(&[8, 8, 8, 8], 31, 1), 3);
        assert_eq!(segments_kept(&[8, 8, 8, 8], 32, 1), 4);
        assert_eq!(segments_kept(&[8, 8, 8, 8], 16, 1), 2);
        // never below the slots a layer needs
        assert_eq!(segments_kept(&[8, 8, 8, 8], 0, 10), 2);
        assert_eq!(segments_kept(&[8, 8, 3], 0, 1), 1);
    }
}
