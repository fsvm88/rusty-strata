//! Give memory back and ask again (ADR 0067, S19-R181). Device-free: the caller supplies the card's free figure, the
//! way to wait, the request and what can be freed.

use std::time::Duration;

/// How often one request is asked again.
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

/// `ask`s; when refused (`short` gives the missing bytes), `give_back` frees at least that much and returns what it
/// freed, the card is waited for, and `ask` runs again. The refusal is returned when it is no refusal for lack of memory,
/// when nothing more can be freed, or after [`ATTEMPTS`] tries.
///
/// # Errors
/// The last error of `ask`, or one of `give_back`.
pub(crate) fn retry<T, E>(
    card: &impl Card,
    short: impl Fn(&E) -> Option<u64>,
    mut ask: impl FnMut() -> Result<T, E>,
    mut give_back: impl FnMut(u64) -> Result<u64, E>,
) -> Result<T, E> {
    let mut tries = 1;
    loop {
        let refused = match ask() {
            Ok(t) => return Ok(t),
            Err(e) => e,
        };
        let Some(missing) = short(&refused).filter(|_| tries < ATTEMPTS) else {
            return Err(refused);
        };
        let before = card.free();
        let freed = give_back(missing)?;
        if freed == 0 {
            return Err(refused);
        }
        if let Some(before) = before {
            settle(card, before.saturating_add(freed));
        }
        tries += 1;
    }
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
    fn freed_memory_is_waited_for_before_asking_again() {
        let card = Scripted::default();
        card.late.set(3);
        let mut asked = 0;
        let got = retry(
            &card,
            |&short: &u64| Some(short),
            || {
                asked += 1;
                take(&card, 100)
            },
            |short| {
                card.pending.set(short);
                Ok(short)
            },
        );
        assert_eq!((got, asked, card.slept.get()), (Ok(()), 2, 3));
    }

    // covers S19-R181
    #[test]
    fn it_gives_up_when_nothing_is_left_to_free() {
        let card = Scripted::default();
        let mut asked = 0;
        let got = retry(
            &card,
            |&short: &u64| Some(short),
            || {
                asked += 1;
                take(&card, 100)
            },
            |_| Ok(0),
        );
        assert_eq!((got, asked), (Err(100), 1));
    }

    // covers S19-R181
    #[test]
    fn another_program_taking_the_room_ends_after_the_attempts() {
        let card = Scripted::default();
        let mut asked = 0;
        // what is freed never shows: someone else has it
        let got = retry(
            &card,
            |&short: &u64| Some(short),
            || {
                asked += 1;
                take(&card, 100)
            },
            Ok,
        );
        assert_eq!((got, asked), (Err(100), ATTEMPTS));
        // each wait is bounded
        let steps = (SETTLE_LIMIT.as_millis() / SETTLE_STEP.as_millis()) as u32;
        assert_eq!(card.slept.get(), steps * (ATTEMPTS as u32 - 1));
    }

    // covers S19-R181
    #[test]
    fn another_error_is_not_retried() {
        let card = Scripted::default();
        let mut freed = false;
        let got: Result<(), u64> = retry(
            &card,
            |_| None,
            || Err(7),
            |_| {
                freed = true;
                Ok(1)
            },
        );
        assert_eq!((got, freed), (Err(7), false));
    }
}
