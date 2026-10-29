//! Prompt prefix cache (spec S10): snapshots of sequence state keyed by the token ids they were built from.
//!
//! A snapshot is reusable iff its ids are a prefix of the new prompt. Recurrent state cannot be rolled back, so only
//! whole snapshots are reused (never truncated). Eviction is least-recently-used under a byte budget and an entry cap.

/// One snapshot.
struct Entry<S> {
    ids: Vec<u32>,
    state: S,
    logits: Option<Vec<f32>>,
    bytes: usize,
    tick: u64,
}

/// What a lookup returns: a copy of the snapshot to continue from.
#[derive(Debug)]
pub struct Hit<S> {
    /// Number of prompt tokens the snapshot covers.
    pub len: usize,
    /// The state after those tokens.
    pub state: S,
    /// Logits after the last of them, if they were stored (needed only when the whole prompt matched).
    pub logits: Option<Vec<f32>>,
}

/// LRU prefix cache.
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
    /// logits (otherwise there is nothing to sample from).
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
            logits: best.logits.clone(),
        })
    }

    /// Stores a snapshot (replacing one with the same ids), evicting least-recently-used entries to fit. A snapshot
    /// larger than the whole budget is not stored.
    pub fn insert(&mut self, ids: Vec<u32>, state: S, logits: Option<Vec<f32>>, bytes: usize) {
        if bytes > self.budget || ids.is_empty() {
            return;
        }
        if let Some(i) = self.entries.iter().position(|e| e.ids == ids) {
            self.bytes -= self.entries.remove(i).bytes;
        }
        self.clock += 1;
        self.entries.push(Entry {
            ids,
            state,
            logits,
            bytes,
            tick: self.clock,
        });
        self.bytes += bytes;
        while self.bytes > self.budget || self.entries.len() > self.max_entries {
            let oldest = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.tick)
                .map(|(i, _)| i)
                .expect("non-empty");
            self.bytes -= self.entries.remove(oldest).bytes;
        }
    }
}
