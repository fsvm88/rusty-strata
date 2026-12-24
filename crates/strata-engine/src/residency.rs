//! Which routed experts stay on a device (S27-R018, S27-R019): the bookkeeping, with no device in it.
//!
//! The policy is least-recently-used with a frequency gate: once full, an expert takes the oldest slot only when it has been
//! chosen clearly more often than the one there (otherwise that one goes to the back of the queue). Plain LRU hits more often
//! on the real model's routing but replaces 75-99 experts a token; this replaces about 5.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::offload::Experts;

/// A layer's expert: the address of its stack and its index.
pub type Key = (usize, usize);

/// How much more often than the oldest resident a newcomer must have been chosen.
const MARGIN: u32 = 2;
/// The counts are halved every this many tokens, so the store follows the text.
const AGE_TOKENS: u64 = 64;

/// The replacement policy.
pub struct Residency {
    slots: usize,
    /// Resident experts: their slot and last use.
    held: HashMap<Key, (usize, u64)>,
    /// Residents by last use, oldest first.
    order: BTreeMap<u64, Key>,
    chosen: HashMap<Key, u32>,
    clock: u64,
    /// The clock when the current token's choices began: a resident used since is not evicted.
    floor: u64,
    calls: u64,
}

impl Residency {
    /// An empty store of `slots` slots.
    #[must_use]
    pub fn new(slots: usize) -> Self {
        Self {
            slots,
            held: HashMap::new(),
            order: BTreeMap::new(),
            chosen: HashMap::new(),
            clock: 0,
            floor: 0,
            calls: 0,
        }
    }

    /// Experts resident.
    #[must_use]
    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// Whether nothing is resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// One layer of `tokens` tokens was routed; `layers` is how many layers have been seen.
    pub fn tick(&mut self, layers: usize, tokens: usize) {
        let period = AGE_TOKENS * layers.max(1) as u64;
        let before = self.calls / period;
        self.calls += tokens as u64;
        if self.calls / period != before {
            self.chosen.retain(|_, c| {
                *c /= 2;
                *c > 0
            });
        }
    }

    /// Starts one token's choices.
    pub fn begin(&mut self) {
        self.floor = self.clock;
    }

    /// Records that `key` was chosen. `Some((slot, fresh))` when it is resident now; `fresh` means its bytes are not there yet.
    pub fn choose(&mut self, key: Key) -> Option<(usize, bool)> {
        let count = {
            let c = self.chosen.entry(key).or_insert(0);
            *c = c.saturating_add(1);
            *c
        };
        self.clock += 1;
        if let Some((slot, last)) = self.held.get_mut(&key) {
            self.order.remove(last);
            *last = self.clock;
            self.order.insert(self.clock, key);
            return Some((*slot, false));
        }
        let slot = if self.held.len() < self.slots {
            self.held.len()
        } else {
            let (&at, &old) = self.order.iter().next()?;
            if at > self.floor {
                return None;
            }
            self.order.remove(&at);
            if count <= self.chosen.get(&old).copied().unwrap_or(0) + MARGIN {
                if let Some((_, last)) = self.held.get_mut(&old) {
                    *last = self.clock;
                    self.order.insert(self.clock, old);
                }
                return None;
            }
            self.held.remove(&old)?.0
        };
        self.held.insert(key, (slot, self.clock));
        self.order.insert(self.clock, key);
        Some((slot, true))
    }

    /// Forgets a resident whose bytes never arrived; its slot is not reused until the next reset.
    pub fn clear(&mut self) {
        self.held.clear();
        self.order.clear();
    }
}

/// What [`ExpertStore::admit`] decided for one job.
pub struct Admitted {
    /// The slot of each held item, in item order.
    pub slots: Vec<usize>,
    /// Which items are held.
    pub held: Vec<bool>,
}

/// [`Residency`] over the layers of one model.
pub struct ExpertStore {
    residency: Residency,
    stacks: HashSet<usize>,
}

impl ExpertStore {
    /// An empty store of `slots` slots.
    #[must_use]
    pub fn new(slots: usize) -> Self {
        Self {
            residency: Residency::new(slots),
            stacks: HashSet::new(),
        }
    }

    /// Experts resident.
    #[must_use]
    pub fn len(&self) -> usize {
        self.residency.len()
    }

    /// Whether nothing is resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forgets every resident (their slots no longer hold them).
    pub fn clear(&mut self) {
        self.residency.clear();
    }

    /// Chooses the residents among the items of one launch; `upload(slot, expert)` puts a newcomer's bytes in its slot.
    ///
    /// # Errors
    /// The first error of `upload`; the store is then emptied, since that slot may hold half an expert.
    pub fn admit<E>(
        &mut self,
        job: &Experts<'_>,
        mut upload: impl FnMut(usize, usize) -> Result<(), E>,
    ) -> Result<Admitted, E> {
        let stack = job.up.data.as_ptr() as usize;
        self.stacks.insert(stack);
        self.residency
            .tick(self.stacks.len(), job.x.len() / job.up.cols.max(1));
        self.residency.begin();
        let mut slots = Vec::with_capacity(job.ids.len());
        let mut held = Vec::with_capacity(job.ids.len());
        for &expert in job.ids {
            let at = self.residency.choose((stack, expert));
            held.push(at.is_some());
            let Some((slot, fresh)) = at else { continue };
            if fresh && let Err(e) = upload(slot, expert) {
                self.residency.clear();
                return Err(e);
            }
            slots.push(slot);
        }
        Ok(Admitted { slots, held })
    }
}

#[cfg(test)]
mod tests {
    use super::{MARGIN, Residency};

    // covers S27-R018
    #[test]
    fn slots_are_distinct_and_a_newcomer_must_be_chosen_more_often() {
        let mut r = Residency::new(2);
        r.begin();
        assert_eq!(r.choose((1, 0)), Some((0, true)));
        assert_eq!(r.choose((1, 1)), Some((1, true)));
        assert_eq!(r.choose((1, 0)), Some((0, false)));
        // full: a first-time expert stays out, and keeps staying out until it has been chosen more often than a resident
        let mut took = None;
        for i in 1..=10u32 {
            r.begin();
            took = r.choose((1, 2));
            if took.is_some() {
                assert!(i > 1 + MARGIN, "admitted after {i} choices");
                break;
            }
        }
        let (slot, fresh) = took.unwrap();
        assert!(fresh && slot < 2);
        assert_eq!(r.len(), 2);
    }

    // one launch reads every slot its token was given: none of them may be handed on within that token
    #[test]
    fn a_token_never_evicts_its_own_experts() {
        let mut r = Residency::new(1);
        r.begin();
        assert!(r.choose((1, 0)).is_some());
        for _ in 0..10 {
            r.begin();
            let a = r.choose((1, 0));
            for _ in 0..20 {
                assert!(a.is_none() || r.choose((1, 1)).is_none());
            }
        }
    }

    #[test]
    fn no_slots_holds_nothing() {
        let mut r = Residency::new(0);
        assert_eq!(r.choose((1, 0)), None);
    }
}
