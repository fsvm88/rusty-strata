//! Pieces of the speculative decode loop shared by the device engines (wgpu and HIP).

use strata_engine::speculate::{Drafter, LookupDrafter};

/// The longest draft of a Ternary Bonsai file's own MTP head (ADR 0045), 0 for no head: what `STRATA_QWEN35_MTP` asks for, up to the 7
/// that a verify window holds beside the sampled token, else 3 where the engine has `room` for the head without being asked.
pub fn mtp_depth(asked: Option<usize>, room: bool) -> usize {
    asked.unwrap_or(if room { 3 } else { 0 }).min(7)
}

/// The prompt-lookup drafter with counters (S19-R115): how many tokens it proposed and how many the loop kept. The
/// reply's `draft_proposed`/`draft_accepted` are these numbers (the CPU engine's own counters are MTP-only, S06-R016).
pub struct CountedDrafter {
    inner: LookupDrafter,
    /// Draft tokens proposed so far.
    pub proposed: usize,
    /// Draft tokens the decode loop kept (verified equal to the sampled token, S06-R001).
    pub accepted: usize,
}

impl CountedDrafter {
    /// A drafter proposing at most `max_draft` tokens a step.
    #[must_use]
    pub fn new(max_draft: usize) -> Self {
        Self {
            inner: LookupDrafter::new(max_draft),
            proposed: 0,
            accepted: 0,
        }
    }
}

impl Drafter for CountedDrafter {
    fn observe(&mut self, token: u32) {
        self.inner.observe(token);
    }
    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        let drafts = self.inner.propose(max_draft);
        self.proposed += drafts.len();
        drafts
    }
    fn on_round(&mut self, accepted: usize, _committed: &[u32]) {
        self.accepted += accepted;
    }
}

/// One saved session of a device engine (S19-R105): the token ids it covers and the engine's own slot bytes (state plus
/// the logits after the last fed token), ready for a restore.
pub struct Snapshot {
    /// Token ids covered.
    pub ids: Vec<u32>,
    /// The slot file bytes.
    pub bytes: Vec<u8>,
    /// A schedule checkpoint (a `strata_prefix` pin, S10-R011) rather than a prompt-end or reply-end session (S23-R014).
    pub checkpoint: bool,
}

/// Bounded saved sessions, newest last: evicts oldest-first past `entries` or `budget` bytes.
pub struct SnapshotCache {
    items: Vec<Snapshot>,
    entries: usize,
    budget: usize,
}

impl SnapshotCache {
    /// An empty cache of at most `entries` sessions and `budget` bytes.
    #[must_use]
    pub const fn new(entries: usize, budget: usize) -> Self {
        Self {
            items: Vec::new(),
            entries,
            budget,
        }
    }

    /// The byte budget the cache was built with.
    #[must_use]
    pub const fn budget(&self) -> usize {
        self.budget
    }

    /// Keeps `bytes` as the saved session of `ids`. A session bigger than the whole budget is not kept.
    pub fn push(&mut self, ids: Vec<u32>, bytes: Vec<u8>, checkpoint: bool) {
        if ids.is_empty() || bytes.len() > self.budget {
            return;
        }
        self.items.retain(|s| s.ids != ids);
        self.items.push(Snapshot {
            ids,
            bytes,
            checkpoint,
        });
        while self.items.len() > self.entries
            || self.items.iter().map(|s| s.bytes.len()).sum::<usize>() > self.budget
        {
            self.items.remove(0);
        }
    }

    /// The longest saved session whose ids are a prefix of `ids`: its length, whether it is a checkpoint, and its bytes.
    #[must_use]
    pub fn best(&self, ids: &[u32]) -> Option<(usize, bool, Vec<u8>)> {
        self.items
            .iter()
            .filter(|s| !s.ids.is_empty() && s.ids.len() <= ids.len() && ids.starts_with(&s.ids))
            .max_by_key(|s| s.ids.len())
            .map(|s| (s.ids.len(), s.checkpoint, s.bytes.clone()))
    }

    /// Drops every session.
    pub fn clear(&mut self) {
        self.items.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::mtp_depth;

    // ADR 0045
    #[test]
    fn the_draft_length_is_the_one_asked_for_or_three_where_there_is_room() {
        assert_eq!((mtp_depth(None, true), mtp_depth(None, false)), (3, 0));
        for room in [true, false] {
            let asked = [0, 1, 7, 8, usize::MAX].map(|k| mtp_depth(Some(k), room));
            assert_eq!(asked, [0, 1, 7, 7, 7]);
        }
    }
}
