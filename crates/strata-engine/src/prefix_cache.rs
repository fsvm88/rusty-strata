//! Prompt prefix cache (spec S10): snapshots of sequence state keyed by the token ids they were built from.
//!
//! A snapshot is reusable iff its ids are a prefix of the new prompt. Recurrent state cannot be rolled back, so only
//! whole snapshots are reused (never truncated). The byte budget and the entry cap bound the memory (S10-R005) and the
//! retention rule between them is the upstream conversation cache's policy (`include/strata/program/conv_cache.hpp`,
//! S10-R010): the chain's shared root is pinned, the `--prompt-cache-tail` checkpoint leaves first, and `pin=N`
//! prefixes are the last to go.

/// The part a snapshot plays in the conversation cache (spec S10-R010). The flags may combine: the retention policy
/// checks the root, then the pins, and treats a tail checkpoint as the first to leave.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Role {
    /// The shared prefix every conversation mounts through (the end of the system prompt, upstream
    /// `--prompt-cache-root`): never the victim while the cache can hold a second snapshot.
    pub root: bool,
    /// The one extra checkpoint near the prompt's end (upstream `--prompt-cache-tail`): evicted before plain ones.
    pub tail: bool,
    /// A prefix a request pinned (upstream `pin=N`): evicted only once every unpinned snapshot is gone.
    pub pinned: bool,
}

impl Role {
    /// A plain checkpoint: no rule of its own.
    pub const PLAIN: Self = Self {
        root: false,
        tail: false,
        pinned: false,
    };
    /// The chain's shared root.
    pub const ROOT: Self = Self {
        root: true,
        tail: false,
        pinned: false,
    };
    /// The near-tail checkpoint.
    pub const TAIL: Self = Self {
        root: false,
        tail: true,
        pinned: false,
    };
    /// A pinned prefix.
    pub const PINNED: Self = Self {
        root: false,
        tail: false,
        pinned: true,
    };
}

/// The index in `stamps` of the checkpoint to drop once the chain holds more than `cap` items. A verbatim port of
/// `strata::program::conv_cache::eviction_victim` (`include/strata/program/conv_cache.hpp`), pure and deterministic so
/// [`tests`](crate) walk the upstream scenarios by hand.
///
/// `stamps` are the items' last-use stamps in chain order: index 0 is the chain's shared root. `tail` marks the
/// `--prompt-cache-tail` checkpoint, `pinned` the shared prefixes a request pinned. The rules, in order:
///
/// * a budget below two slots has no room for root and leaf: the pin is off and index 0 (the oldest) leaves;
/// * a stale tail checkpoint leaves before the oldest leaf, but the newest item is never the victim;
/// * the least recently used item that is neither the root nor pinned;
/// * when every other item is pinned, the oldest pinned one (never the root).
#[allow(clippy::needless_range_loop)] // the port walks parallel arrays by chain index, as the upstream function does
pub fn eviction_victim(
    stamps: &[u64],
    cap: usize,
    tail: Option<&[bool]>,
    pinned: Option<&[bool]>,
) -> usize {
    let n = stamps.len();
    if n == 0 {
        return 0;
    }
    if cap < 2 || n < 2 {
        return 0; // no room for root and leaf: the pin is off, the oldest leaves
    }
    let newest = (1..n).fold(0, |m, i| if stamps[i] > stamps[m] { i } else { m });
    let marked =
        |xs: Option<&[bool]>, i: usize| xs.is_some_and(|xs| xs.get(i).copied().unwrap_or(false));
    if let Some(pinned) = pinned {
        if tail.is_some() {
            for i in 1..n {
                if marked(tail, i) && !marked(Some(pinned), i) && i != newest {
                    return i;
                }
            }
        }
        let mut v = n;
        for i in 1..n {
            if !marked(Some(pinned), i) && (v == n || stamps[i] < stamps[v]) {
                v = i;
            }
        }
        if v != n {
            return v;
        }
        let mut v = 1; // every other item is pinned: the oldest of them
        for i in 2..n {
            if stamps[i] < stamps[v] {
                v = i;
            }
        }
        return v;
    }
    if tail.is_some() {
        for i in 1..n {
            if marked(tail, i) && i != newest {
                return i;
            }
        }
    }
    let mut v = 1;
    for i in 2..n {
        if stamps[i] < stamps[v] {
            v = i;
        }
    }
    v
}

/// One snapshot.
struct Entry<S> {
    ids: Vec<u32>,
    state: S,
    logits: Option<Vec<f32>>,
    bytes: usize,
    /// Last-use stamp: advanced on creation, on a replacement and on a mount (S10-R010).
    tick: u64,
    /// The retention rules that apply to this snapshot (S10-R010).
    role: Role,
    /// A checkpoint of the prompt-cache schedule (S10-R011) rather than the prompt's own end (S23-R014).
    checkpoint: bool,
}

/// What a lookup returns: a copy of the snapshot to continue from.
#[derive(Debug)]
pub struct Hit<S> {
    /// Number of prompt tokens the snapshot covers.
    pub len: usize,
    /// The state after those tokens.
    pub state: S,
    /// Logits after the last of them, when they are the whole prompt (a longer one computes its own).
    pub logits: Option<Vec<f32>>,
    /// The snapshot is a schedule checkpoint (stored with [`PrefixCache::insert_checkpoint`]), not the end of a prompt
    /// (S23-R014).
    pub checkpoint: bool,
}

/// LRU prefix cache with the upstream conversation-cache retention policy (S10-R010).
pub struct PrefixCache<S: Clone> {
    entries: Vec<Entry<S>>,
    budget: usize,
    max_entries: usize,
    bytes: usize,
    clock: u64,
}

impl<S: Clone> PrefixCache<S> {
    /// An empty cache holding at most `budget` bytes and `max_entries` snapshots.
    #[must_use]
    pub fn new(budget: usize, max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            budget,
            max_entries,
            bytes: 0,
            clock: 0,
        }
    }

    /// Number of snapshots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The most recently used full-prompt snapshot (one that kept its logits): `(ids, state, logits)`.
    #[must_use]
    pub fn latest(&self) -> Option<(Vec<u32>, S, Vec<f32>)> {
        self.entries
            .iter()
            .filter(|e| e.logits.is_some())
            .max_by_key(|e| e.tick)
            .map(|e| {
                (
                    e.ids.clone(),
                    e.state.clone(),
                    e.logits.clone().unwrap_or_default(),
                )
            })
    }

    /// Drops everything (model reload, config change).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    /// The longest snapshot whose ids are a prefix of `ids`. A snapshot as long as `ids` counts only if it kept its
    /// logits (otherwise there is nothing to sample from). A hit advances the snapshot's stamp (upstream: "when a
    /// request mounts through it"), so the retention rule then takes a different leaf.
    pub fn lookup(&mut self, ids: &[u32]) -> Option<Hit<S>> {
        self.clock += 1;
        let clock = self.clock;
        let best = self
            .entries
            .iter_mut()
            .filter(|e| {
                !e.ids.is_empty()
                    && ids.starts_with(&e.ids)
                    && (e.ids.len() < ids.len() || e.logits.is_some())
            })
            .max_by_key(|e| e.ids.len())?;
        best.tick = clock;
        Some(Hit {
            len: best.ids.len(),
            state: best.state.clone(),
            logits: (best.ids.len() == ids.len())
                .then(|| best.logits.clone())
                .flatten(),
            checkpoint: best.checkpoint,
        })
    }

    /// Stores a plain snapshot (replacing one with the same ids), evicting per the retention policy to fit. A snapshot
    /// larger than the whole budget is not stored.
    pub fn insert(&mut self, ids: Vec<u32>, state: S, logits: Option<Vec<f32>>, bytes: usize) {
        self.insert_with(&ids, &state, logits.as_deref(), bytes, Role::PLAIN);
    }

    /// Stores a snapshot with a [`Role`] (S10-R010): the root and the pins are exclusive ("at most one pinned prefix
    /// at a time", upstream `pin=N`; one chain has one root), the tail checkpoint is the newest one to carry the flag.
    ///
    /// A snapshot larger than the whole budget is not stored, and not copied.
    pub fn insert_with(
        &mut self,
        ids: &[u32],
        state: &S,
        logits: Option<&[f32]>,
        bytes: usize,
        role: Role,
    ) {
        self.store(ids, state, logits, bytes, role, false);
    }

    /// Stores a checkpoint of the prompt-cache schedule with its [`Role`] (S10-R011): the same retention as
    /// [`PrefixCache::insert_with`], and a lookup that mounts it reports [`Hit::checkpoint`] (S23-R014).
    pub fn insert_checkpoint(
        &mut self,
        ids: &[u32],
        state: &S,
        logits: Option<&[f32]>,
        bytes: usize,
        role: Role,
    ) {
        self.store(ids, state, logits, bytes, role, true);
    }

    fn store(
        &mut self,
        ids: &[u32],
        state: &S,
        logits: Option<&[f32]>,
        bytes: usize,
        mut role: Role,
        checkpoint: bool,
    ) {
        if bytes > self.budget || self.max_entries == 0 || ids.is_empty() {
            return;
        }
        if role.root {
            for e in &mut self.entries {
                e.role.root = false;
            }
        }
        if role.tail {
            for e in &mut self.entries {
                e.role.tail = false;
            }
        }
        if role.pinned {
            for e in &mut self.entries {
                e.role.pinned = false;
            }
        }
        if let Some(i) = self.entries.iter().position(|e| e.ids == ids) {
            // a checkpoint landed on a length that already has one (upstream: the stamp advances): the state is
            // replaced and the roles are kept unless the new one supersedes them
            let old = self.entries.remove(i);
            self.bytes -= old.bytes;
            role = Role {
                root: role.root || old.role.root,
                tail: role.tail || old.role.tail,
                pinned: role.pinned || old.role.pinned,
            };
        }
        self.clock += 1;
        self.entries.push(Entry {
            ids: ids.to_vec(),
            state: state.clone(),
            logits: logits.map(<[f32]>::to_vec),
            bytes,
            tick: self.clock,
            role,
            checkpoint,
        });
        self.bytes += bytes;
        while self.bytes > self.budget || self.entries.len() > self.max_entries {
            let victim = self.victim();
            self.bytes -= self.entries.remove(victim).bytes;
        }
    }

    /// Pins the snapshot covering `tokens` prompt tokens (`Some`) or clears the pin (`None`) and reports whether a
    /// snapshot was found at that length (S10-R010, upstream `pin=N`). One pinned prefix at a time: when two snapshots
    /// have the same length (two conversations sharing a system prompt and a first-turn length), only the one the
    /// request would mount through -- the most recently used -- is pinned.
    pub fn set_pin(&mut self, tokens: Option<usize>) -> bool {
        let chosen = tokens.and_then(|n| {
            self.entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.ids.len() == n)
                .max_by_key(|(_, e)| e.tick)
                .map(|(i, _)| i)
        });
        for (i, e) in self.entries.iter_mut().enumerate() {
            e.role.pinned = Some(i) == chosen;
        }
        chosen.is_some()
    }

    /// The entry the retention policy drops (S10-R010): `eviction_victim` over the stamps and flags, with the root
    /// moved to chain position 0 (the deepest shared prefix) and the rest ordered by ascending length.
    fn victim(&self) -> usize {
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by_key(|&i| (self.entries[i].ids.len(), i));
        if let Some(r) = order.iter().position(|&i| self.entries[i].role.root) {
            order.swap(0, r);
        }
        let stamps: Vec<u64> = order.iter().map(|&i| self.entries[i].tick).collect();
        let tail: Vec<bool> = order.iter().map(|&i| self.entries[i].role.tail).collect();
        let pinned: Vec<bool> = order.iter().map(|&i| self.entries[i].role.pinned).collect();
        order[eviction_victim(&stamps, self.max_entries, Some(&tail), Some(&pinned))]
    }
}
