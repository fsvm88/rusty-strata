//! Which routed experts stay on a device (S27-R018, S27-R019): the bookkeeping, with no device in it.
//!
//! The policy is least-recently-used with a frequency gate: once full, an expert takes the oldest slot only when it has been
//! chosen clearly more often than the one there (otherwise that one goes to the back of the queue). Plain LRU hits more often
//! on the real model's routing but replaces 75-99 experts a token; this replaces about 5.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::expert_plan::Profile;
use crate::offload::{Experts, NoStore, NoStoreCause, Stack};

/// What a device's expert store took when it was allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreSize {
    /// Experts it can hold.
    pub slots: u64,
    /// Device bytes of one expert.
    pub per_expert: u64,
    /// Device bytes of the buffers beside the slots.
    pub scratch: u64,
    /// The free device memory seen just before; `None` when the driver does not say.
    pub free: Option<u64>,
}

impl StoreSize {
    /// The size [`store_slots`] gives.
    ///
    /// # Errors
    /// The figures, when not one expert fits, and whether one would with more free memory.
    pub fn fit(
        budget: u64,
        free: Option<u64>,
        reserve: u64,
        scratch: u64,
        per_expert: u64,
        max_slots: u64,
    ) -> Result<Self, NoStore> {
        let slots = store_slots(budget, free, reserve, scratch, per_expert, max_slots);
        if slots == 0 {
            let ever = store_slots(budget, None, 0, scratch, per_expert, max_slots) > 0;
            let free = free.map_or("unknown".into(), |f| format!("{f} bytes"));
            return Err(NoStore {
                cause: if ever {
                    NoStoreCause::NoRoom
                } else {
                    NoStoreCause::TooSmall
                },
                why: format!(
                    "no room for one expert of {per_expert} bytes beside {scratch} of scratch: budget {budget} bytes, free \
                     memory {free}, reserve {reserve} bytes"
                ),
            });
        }
        Ok(Self {
            slots,
            per_expert,
            scratch,
            free,
        })
    }

    /// Device bytes of the whole store.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.slots
            .saturating_mul(self.per_expert)
            .saturating_add(self.scratch)
    }
}

impl std::fmt::Display for StoreSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "room for {} routed experts on the card: {} MiB, {} of them scratch; ",
            self.slots,
            self.bytes() >> 20,
            self.scratch >> 20
        )?;
        match self.free {
            Some(free) => write!(f, "{} MiB were free before", free >> 20),
            None => write!(f, "free memory unknown"),
        }
    }
}

/// How many experts of `per_expert` bytes a store may hold, at most `max_slots`: slots and `scratch` together stay within
/// `budget` and leave `reserve` of the `free` device memory (`None`: unknown, only the budget bounds the store).
#[must_use]
pub fn store_slots(
    budget: u64,
    free: Option<u64>,
    reserve: u64,
    scratch: u64,
    per_expert: u64,
    max_slots: u64,
) -> u64 {
    let room = free.map_or(u64::MAX, |f| f.saturating_sub(reserve));
    budget
        .min(room)
        .saturating_sub(scratch)
        .checked_div(per_expert)
        .unwrap_or(0)
        .min(max_slots)
}

/// A layer's expert: the address of its stack and its index.
pub type Key = (usize, usize);

/// Stable model blocks and their live counts, before translation to address-based residency keys.
#[derive(Clone, Debug, Default)]
pub struct ProfileLog {
    stacks: HashMap<usize, usize>,
    counts: Option<(u32, u32, Vec<u64>)>,
}

impl ProfileLog {
    /// Maps GGUF block indices to their `up` stack addresses and optionally attaches a `STRC` live-count sidecar.
    ///
    /// # Errors
    /// A block or stack address listed twice.
    pub fn new(
        stacks: &[(usize, usize)],
        counts: Option<(u32, u32, Vec<u64>)>,
    ) -> Result<Self, String> {
        let mut by_block = HashMap::new();
        let mut addresses = HashSet::new();
        for &(block, stack) in stacks {
            if by_block.insert(block, stack).is_some() {
                return Err(format!("profile block {block} is listed twice"));
            }
            if !addresses.insert(stack) {
                return Err(format!("profile stack address {stack} is listed twice"));
            }
        }
        Ok(Self {
            stacks: by_block,
            counts,
        })
    }
}

/// Translates a validated `STRP` ranking into address-based keys and their optional live counts, in ranking order.
///
/// # Errors
/// A sidecar whose dimensions or length disagree with the profile, an entry outside the profile, or a block with no stack.
pub fn plan_profile(log: &ProfileLog, profile: &Profile) -> Result<Vec<(Key, u32)>, String> {
    if let Some((n_layers, n_expert, counts)) = &log.counts
        && (n_layers != &profile.n_layers
            || n_expert != &profile.n_expert
            || counts.len() as u64 != u64::from(profile.n_layers) * u64::from(profile.n_expert))
    {
        return Err(format!(
            "profile counts are {} x {} with {} entries, but the ranking is {} x {}",
            n_layers,
            n_expert,
            counts.len(),
            profile.n_layers,
            profile.n_expert
        ));
    }
    profile
        .ranked
        .iter()
        .map(|&(block, expert)| {
            if u32::from(block) >= profile.n_layers || u32::from(expert) >= profile.n_expert {
                return Err(format!(
                    "profile entry ({block}, {expert}) is outside the model"
                ));
            }
            let stack = log
                .stacks
                .get(&(usize::from(block)))
                .ok_or_else(|| format!("profile block {block} has no expert stack"))?;
            let count = log.counts.as_ref().map_or(0, |(_, n_expert, counts)| {
                let at = u64::from(block) * u64::from(*n_expert) + u64::from(expert);
                usize::try_from(at)
                    .ok()
                    .and_then(|at| counts.get(at))
                    .copied()
                    .unwrap_or(0)
            });
            Ok((
                (*stack, usize::from(expert)),
                u32::try_from(count).unwrap_or(u32::MAX),
            ))
        })
        .collect()
}

/// One expert to upload for a warm profile: its residency key and count, and the validated stacks to copy from.
#[derive(Clone, Copy)]
pub struct ProfileUpload<'a> {
    /// Address-based residency key.
    pub key: Key,
    /// Live count of the profile, for [`Residency::preload`].
    pub count: u32,
    /// The expert's `up` matrix.
    pub up: Stack<'a>,
    /// The expert's `down` matrix.
    pub down: Stack<'a>,
}

/// The byte length of a whole stack, or a named geometry error.
fn stack_bytes(stack: Stack<'_>) -> Result<usize, String> {
    let elems = stack.ty.block_elems();
    if stack.n == 0
        || stack.rows == 0
        || stack.cols == 0
        || elems == 0
        || stack.ty.block_bytes() == 0
    {
        return Err("an expert stack has zero dimensions".into());
    }
    if !stack.cols.is_multiple_of(elems) {
        return Err(format!(
            "an expert stack's {} columns are not a whole {} block",
            stack.cols,
            stack.ty.name()
        ));
    }
    let per = stack
        .rows
        .checked_mul(stack.cols / elems)
        .and_then(|n| n.checked_mul(stack.ty.block_bytes()))
        .ok_or_else(|| "an expert stack's byte size overflows".to_owned())?;
    let total = per
        .checked_mul(stack.n)
        .ok_or_else(|| "an expert stack's byte size overflows".to_owned())?;
    if total != stack.data.len() {
        return Err(format!(
            "an expert stack has {} bytes, its geometry requires {total}",
            stack.data.len()
        ));
    }
    Ok(total)
}

/// Checks that `up` and `down` are the two matrices of the same experts and that `expert` is one of them.
fn check_pair(up: Stack<'_>, down: Stack<'_>, expert: usize) -> Result<(), String> {
    if up.rows != down.cols || up.cols != down.rows || up.n != down.n {
        return Err("has mismatched up/down shapes".into());
    }
    if expert >= up.n {
        return Err(format!(
            "expert {expert} is outside the stack's {} experts",
            up.n
        ));
    }
    Ok(())
}

/// Checks the geometry and key of every upload before a backend slices or allocates from it.
///
/// # Errors
/// A zero or inconsistent shape, a byte-length mismatch, a different shape between blocks, or an expert/key outside its stack.
pub fn validate_profile_uploads(uploads: &[ProfileUpload<'_>]) -> Result<(), String> {
    let mut shape = None;
    for (at, upload) in uploads.iter().enumerate() {
        let (up, down) = (upload.up, upload.down);
        stack_bytes(up).map_err(|e| format!("profile upload {at} up: {e}"))?;
        stack_bytes(down).map_err(|e| format!("profile upload {at} down: {e}"))?;
        check_pair(up, down, upload.key.1).map_err(|e| format!("profile upload {at} {e}"))?;
        if upload.key.0 != up.data.as_ptr() as usize {
            return Err(format!("profile upload {at} has a foreign stack key"));
        }
        let current = (
            up.ty,
            down.ty,
            up.rows,
            up.cols,
            up.n,
            down.rows,
            down.cols,
            down.n,
            up.data.len(),
            down.data.len(),
        );
        if let Some(expected) = shape
            && current != expected
        {
            return Err(format!("profile upload {at} has a different stack shape"));
        }
        shape = Some(current);
    }
    Ok(())
}

/// Builds the upload list for a profile, preserving ranking order and attaching the actual stack bytes.
///
/// # Errors
/// The profile planning errors, a missing stack, or mismatched `up`/`down` geometry.
pub fn profile_uploads<'a>(
    log: &ProfileLog,
    profile: &Profile,
    stacks: &[(usize, Stack<'a>, Stack<'a>)],
) -> Result<Vec<ProfileUpload<'a>>, String> {
    let mut shape = None;
    for (block, up, down) in stacks {
        let current = (
            up.ty, down.ty, up.rows, up.cols, up.n, down.rows, down.cols, down.n,
        );
        if let Some(expected) = shape
            && current != expected
        {
            return Err(format!("profile block {block} has a different stack shape"));
        }
        shape = Some(current);
    }
    let uploads = plan_profile(log, profile)?
        .into_iter()
        .map(|(key, count)| {
            let Some((block, up, down)) = stacks
                .iter()
                .find(|(_, up, _)| up.data.as_ptr() as usize == key.0)
            else {
                return Err(format!("profile stack {0} has no upload bytes", key.0));
            };
            check_pair(*up, *down, key.1).map_err(|e| format!("profile block {block} {e}"))?;
            Ok(ProfileUpload {
                key,
                count,
                up: *up,
                down: *down,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    validate_profile_uploads(&uploads)?;
    Ok(uploads)
}

/// How much more often than the oldest resident a newcomer must have been chosen.
const MARGIN: u32 = 2;
/// The counts are halved every this many tokens, so the store follows the text.
const AGE_TOKENS: u64 = 64;
/// The most a preloaded expert counts for. The counts of a long training would keep the experts of another kind of text out until
/// the halving has worn them down (S27-R027).
const PRELOAD_COUNT: u32 = 1;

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

    /// Warms one key without routing it. An existing key keeps its slot and recency; a new key takes the next free slot.
    /// A full store returns `None` without evicting anything. The supplied count, taken as one choice at most, raises,
    /// but never lowers, the learned count.
    #[must_use]
    pub fn preload(&mut self, key: Key, count: u32) -> Option<(usize, bool)> {
        let count = count.min(PRELOAD_COUNT);
        self.chosen
            .entry(key)
            .and_modify(|c| *c = (*c).max(count))
            .or_insert(count);
        if let Some(&(slot, _)) = self.held.get(&key) {
            return Some((slot, false));
        }
        if self.held.len() >= self.slots {
            return None;
        }
        let slot = self.held.len();
        self.clock += 1;
        self.held.insert(key, (slot, self.clock));
        self.order.insert(self.clock, key);
        Some((slot, true))
    }

    /// Forgets every resident; the slots are filled again from the first one.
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
    /// The newcomers, whose bytes are not in their slots yet: `(slot, expert)`, each slot once.
    pub fresh: Vec<(usize, usize)>,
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

    /// Warms one address-based key and records its stack. The return value has the same meaning as [`Residency::preload`].
    #[must_use]
    pub fn preload(&mut self, key: Key, count: u32) -> Option<(usize, bool)> {
        self.stacks.insert(key.0);
        self.residency.preload(key, count)
    }

    /// Chooses the residents among the items of one launch. The caller puts the bytes of [`Admitted::fresh`] in their slots
    /// before anything reads those, and calls [`Self::clear`] when it cannot.
    #[must_use]
    pub fn admit(&mut self, job: &Experts<'_>) -> Admitted {
        let stack = job.up.data.as_ptr() as usize;
        self.stacks.insert(stack);
        self.residency
            .tick(self.stacks.len(), job.x.len() / job.up.cols.max(1));
        self.residency.begin();
        let mut slots = Vec::with_capacity(job.ids.len());
        let mut held = Vec::with_capacity(job.ids.len());
        let mut fresh = Vec::new();
        for &expert in job.ids {
            let at = self.residency.choose((stack, expert));
            held.push(at.is_some());
            let Some((slot, new)) = at else { continue };
            if new {
                fresh.push((slot, expert));
            }
            slots.push(slot);
        }
        Admitted { slots, held, fresh }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ExpertStore, MARGIN, ProfileLog, Residency, check_pair, plan_profile, profile_uploads,
        store_slots,
    };
    use crate::expert_plan::Profile;
    use crate::offload::{Experts, Stack};
    use strata_gguf::GgmlType;

    const MIB: u64 = 1 << 20;

    // covers S27-R018, S27-R019
    #[test]
    fn a_store_leaves_the_reserve_free() {
        // 1,000 MiB free, 600 reserved: 400 for slots of 3 MiB and 10 MiB of scratch
        let n = store_slots(
            6000 * MIB,
            Some(1000 * MIB),
            600 * MIB,
            10 * MIB,
            3 * MIB,
            u64::MAX,
        );
        assert_eq!(n, 130);
        // the budget when it is the smaller one, scratch inside it too
        let n = store_slots(
            100 * MIB,
            Some(1000 * MIB),
            600 * MIB,
            10 * MIB,
            3 * MIB,
            u64::MAX,
        );
        assert_eq!(n, 30);
        // free memory unknown: the budget alone
        let n = store_slots(100 * MIB, None, 600 * MIB, 10 * MIB, 3 * MIB, u64::MAX);
        assert_eq!(n, 30);
        let n = store_slots(100 * MIB, None, 600 * MIB, 10 * MIB, 3 * MIB, 7);
        assert_eq!(n, 7);
    }

    #[test]
    fn a_pair_is_two_shapes_of_the_same_experts() {
        let stack = |rows, cols, n| Stack {
            data: &[],
            ty: strata_gguf::GgmlType::F32,
            rows,
            cols,
            n,
        };
        let up = stack(8, 2, 3);
        assert!(check_pair(up, stack(2, 8, 3), 2).is_ok());
        let outside = check_pair(up, stack(2, 8, 3), 3).unwrap_err();
        assert_eq!(outside, "expert 3 is outside the stack's 3 experts");
        for down in [stack(2, 9, 3), stack(1, 8, 3), stack(2, 8, 4)] {
            assert!(check_pair(up, down, 0).unwrap_err().contains("mismatched"));
        }
    }

    // covers S27-R018, S27-R019
    #[test]
    fn a_store_without_room_for_one_expert_has_no_slots() {
        // reserve larger than the free memory, equal to it, and no budget
        assert_eq!(store_slots(1000, Some(500), 501, 0, 1, u64::MAX), 0);
        assert_eq!(store_slots(1000, Some(500), 500, 0, 1, u64::MAX), 0);
        assert_eq!(store_slots(0, Some(500), 0, 0, 1, u64::MAX), 0);
        assert_eq!(store_slots(0, None, 0, 0, 1, u64::MAX), 0);
        // one byte short of one expert beside the scratch, by the free memory and by the budget; then exactly one
        assert_eq!(store_slots(u64::MAX, Some(1149), 1000, 50, 100, 9), 0);
        assert_eq!(store_slots(u64::MAX, Some(1150), 1000, 50, 100, 9), 1);
        assert_eq!(store_slots(149, Some(u64::MAX), 1000, 50, 100, 9), 0);
        assert_eq!(store_slots(150, Some(u64::MAX), 1000, 50, 100, 9), 1);
        // the scratch alone does not fit
        assert_eq!(store_slots(49, None, 0, 50, 1, u64::MAX), 0);
        assert_eq!(store_slots(u64::MAX, None, 0, 0, 1, 0), 0);
    }

    // covers S27-R018, S27-R019
    #[test]
    fn the_store_size_is_the_largest_that_fits_for_any_values() {
        let v = [
            0,
            1,
            2,
            50,
            99,
            100,
            1 << 32,
            u64::MAX / 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        for budget in v {
            for free in v.into_iter().map(Some).chain([None]) {
                for reserve in v {
                    for scratch in v {
                        for per in v {
                            for cap in [0, 1, 1 << 20, u64::MAX] {
                                let n = store_slots(budget, free, reserve, scratch, per, cap);
                                let limit = budget
                                    .min(free.map_or(u64::MAX, |f| f.saturating_sub(reserve)));
                                let need =
                                    |n: u64| u128::from(n) * u128::from(per) + u128::from(scratch);
                                let at = format!(
                                    "budget {budget} free {free:?} reserve {reserve} scratch {scratch} per {per} cap {cap}: {n}"
                                );
                                assert!(n <= cap, "{at}");
                                assert!(n == 0 || need(n) <= u128::from(limit), "{at}");
                                // an expert of no bytes is no expert: any answer within the cap will do
                                if n < cap && per > 0 {
                                    assert!(
                                        need(n) + u128::from(per) > u128::from(limit),
                                        "{at}: one more fits"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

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

    // covers S27-R027
    #[test]
    fn a_preload_is_idempotent_and_never_evicts_a_full_store() {
        let data = [0u8; 8];
        let key = |expert| (data.as_ptr() as usize, expert);
        let mut store = ExpertStore::new(2);
        assert_eq!(store.preload(key(0), 5), Some((0, true)));
        assert_eq!(store.preload(key(0), 3), Some((0, false)));
        assert_eq!(store.preload(key(1), 1), Some((1, true)));
        assert_eq!(store.preload(key(2), 9), None);
        assert_eq!(store.len(), 2);

        let ids = [0, 1];
        let token = [0, 0];
        let x = [0.0];
        let stack = Stack {
            data: &data,
            ty: GgmlType::F32,
            rows: 1,
            cols: 1,
            n: 2,
        };
        let job = Experts {
            up: stack,
            down: stack,
            ids: &ids,
            token: &token,
            x: &x,
            inv: 1.0,
            clamp: 1.0,
        };
        let admitted = store.admit(&job);
        assert_eq!(admitted.held, [true, true]);
        assert_eq!(admitted.slots, [0, 1]);
        assert!(
            admitted.fresh.is_empty(),
            "preloaded bytes are not uploaded again"
        );
    }

    /// Tokens of a new text after which an expert it chooses in every token has a slot of a full profile: as many as against
    /// residents that the text itself has chosen once.
    const TOKENS_TO_GET_IN: usize = MARGIN as usize + 2;

    /// A store of `slots` filled from a profile, the most popular first, with the counts of a long training.
    fn trained(slots: usize) -> Residency {
        let mut r = Residency::new(slots);
        for e in 0..slots {
            let count = 640 - (e * 590 / slots) as u32;
            assert_eq!(r.preload((1, e), count), Some((e, true)));
        }
        r
    }

    // covers S27-R027
    #[test]
    fn a_new_texts_experts_get_in_within_a_few_tokens_of_a_profile() {
        let mut r = trained(64);
        for token in 1..=TOKENS_TO_GET_IN {
            r.tick(1, 1);
            r.begin();
            let held = (100..110).filter(|&e| r.choose((1, e)).is_some()).count();
            assert!(token > 1 || held == 0, "{held} let in at the first token");
            assert!(
                token < TOKENS_TO_GET_IN || held == 10,
                "token {token}: {held} of 10 are held"
            );
        }
        assert_eq!(r.len(), 64);
    }

    // covers S27-R027
    #[test]
    fn a_profile_keeps_what_the_text_uses_and_gives_up_the_rest() {
        let mut r = trained(64);
        // the least and the most popular of the profile beside five it did not have
        let text: Vec<usize> = [0, 1, 31, 62, 63].into_iter().chain(100..105).collect();
        for token in 1..=40 {
            r.tick(1, 1);
            r.begin();
            for &e in &text {
                let at = r.choose((1, e));
                if e < 64 {
                    assert_eq!(at, Some((e, false)), "token {token}: {e} was given up");
                } else if token > TOKENS_TO_GET_IN {
                    assert!(matches!(at, Some((_, false))), "token {token}: {e}: {at:?}");
                }
            }
        }
    }

    // covers S27-R027
    #[test]
    fn a_zero_slot_store_preloads_nothing() {
        let mut store = ExpertStore::new(0);
        assert_eq!(store.preload((1, 0), 1), None);
        assert!(store.is_empty());
    }

    fn stack(data: &[u8]) -> Stack<'_> {
        Stack {
            data,
            ty: GgmlType::F32,
            rows: 1,
            cols: 1,
            n: 2,
        }
    }

    // covers S27-R027
    #[test]
    fn an_upload_plan_attaches_the_ranked_stack_bytes() {
        let (up1, down1, up2, down2) = ([0u8; 8], [0u8; 8], [0u8; 8], [0u8; 8]);
        let stacks = vec![
            (1, stack(&up1), stack(&down1)),
            (3, stack(&up2), stack(&down2)),
        ];
        let (address1, address2) = (up1.as_ptr() as usize, up2.as_ptr() as usize);
        let log = ProfileLog::new(&[(1, address1), (3, address2)], None).unwrap();
        let uploads = profile_uploads(&log, &ranked(), &stacks).unwrap();
        assert_eq!(uploads.len(), 3);
        assert_eq!(uploads[0].key, (address2, 1));
        assert_eq!(uploads[0].up.data.as_ptr(), up2.as_ptr());
        assert_eq!(uploads[0].down.data.as_ptr(), down2.as_ptr());
        assert_eq!(uploads[1].key, (address1, 0));
        assert_eq!(uploads[1].up.data.as_ptr(), up1.as_ptr());
        assert_eq!(uploads[2].key, (address2, 0));
    }

    // covers S27-R027
    #[test]
    fn an_upload_plan_refuses_mismatched_stack_geometry() {
        let (up, down) = ([0u8; 8], [0u8; 16]);
        let mut mismatched = stack(&down);
        mismatched.rows = 2;
        let stacks = vec![(1, stack(&up), mismatched)];
        let address = up.as_ptr() as usize;
        let log = ProfileLog::new(&[(1, address)], None).unwrap();
        let profile = Profile {
            ranked: vec![(1, 0)],
            ..ranked()
        };
        assert!(
            profile_uploads(&log, &profile, &stacks)
                .map(|_| ())
                .expect_err("mismatched stacks must be refused")
                .contains("block 1")
        );
    }

    // covers S27-R027
    #[test]
    fn an_upload_plan_refuses_different_shapes_across_blocks() {
        let (up1, down1, up2, down2) = ([0u8; 8], [0u8; 8], [0u8; 16], [0u8; 16]);
        let mut other = stack(&up2);
        other.rows = 2;
        let stacks = vec![(1, stack(&up1), stack(&down1)), (3, other, stack(&down2))];
        let log = ProfileLog::new(
            &[(1, up1.as_ptr() as usize), (3, up2.as_ptr() as usize)],
            None,
        )
        .unwrap();
        assert!(
            profile_uploads(&log, &ranked(), &stacks)
                .map(|_| ())
                .expect_err("different block shapes must be refused")
                .contains("block 3")
        );
    }

    // covers S27-R027
    #[test]
    fn an_upload_plan_refuses_an_expert_outside_the_actual_stack() {
        let (up, down) = ([0u8; 8], [0u8; 8]);
        let stacks = vec![(1, stack(&up), stack(&down))];
        let log = ProfileLog::new(&[(1, up.as_ptr() as usize)], None).unwrap();
        let profile = Profile {
            n_expert: 3,
            ranked: vec![(1, 2)],
            ..ranked()
        };
        assert!(
            profile_uploads(&log, &profile, &stacks)
                .map(|_| ())
                .expect_err("a foreign expert must be refused")
                .contains("outside")
        );
    }

    // covers S27-R027
    #[test]
    fn an_upload_plan_refuses_a_stack_with_the_wrong_byte_length() {
        let (up, down) = ([0u8; 7], [0u8; 8]);
        let stacks = vec![(1, stack(&up), stack(&down))];
        let log = ProfileLog::new(&[(1, up.as_ptr() as usize)], None).unwrap();
        let profile = Profile {
            ranked: vec![(1, 0)],
            ..ranked()
        };
        assert!(
            profile_uploads(&log, &profile, &stacks)
                .map(|_| ())
                .expect_err("a short stack must be refused")
                .contains("bytes")
        );
    }

    fn ranked() -> Profile {
        Profile {
            n_layers: 4,
            n_expert: 2,
            slots: 2,
            ranked: vec![(3, 1), (1, 0), (3, 0)],
        }
    }

    // covers S27-R027
    #[test]
    fn a_profile_plan_maps_stable_blocks_and_counts_in_ranking_order() {
        let counts = vec![0, 1, 2, 3, 4, 5, 6, u64::MAX];
        let log = ProfileLog::new(&[(1, 101), (3, 303)], Some((4, 2, counts))).unwrap();
        assert_eq!(
            plan_profile(&log, &ranked()).unwrap(),
            [((303, 1), u32::MAX), ((101, 0), 2), ((303, 0), 6)]
        );
        let without_counts = ProfileLog::new(&[(1, 101), (3, 303)], None).unwrap();
        assert_eq!(
            plan_profile(&without_counts, &ranked()).unwrap(),
            [((303, 1), 0), ((101, 0), 0), ((303, 0), 0)]
        );
    }

    // covers S27-R027
    #[test]
    fn a_profile_plan_refuses_foreign_or_incomplete_inputs_by_name() {
        let log = ProfileLog::new(&[(1, 101)], None).unwrap();
        assert!(
            plan_profile(&log, &ranked())
                .unwrap_err()
                .contains("block 3")
        );
        let wrong_counts =
            ProfileLog::new(&[(1, 101), (3, 303)], Some((3, 2, vec![0; 6]))).unwrap();
        assert!(
            plan_profile(&wrong_counts, &ranked())
                .unwrap_err()
                .contains("counts")
        );
        let outside = Profile {
            ranked: vec![(4, 0)],
            ..ranked()
        };
        let log = ProfileLog::new(&[(1, 101), (3, 303)], None).unwrap();
        assert!(
            plan_profile(&log, &outside)
                .unwrap_err()
                .contains("outside the model")
        );
    }

    // covers S27-R027
    #[test]
    fn a_profile_log_refuses_duplicate_blocks_and_addresses() {
        assert!(
            ProfileLog::new(&[(1, 101), (1, 102)], None)
                .unwrap_err()
                .contains("block 1")
        );
        assert!(
            ProfileLog::new(&[(1, 101), (2, 101)], None)
                .unwrap_err()
                .contains("address 101")
        );
    }
}
