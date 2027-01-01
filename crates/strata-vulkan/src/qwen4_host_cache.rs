//! The Qwen4 Vulkan host expert cache policy and LRU (port of the HIP `host_cache.rs` policy, ADR 0056 / S19-R142).
//!
//! The policy is process-wide and reads the same switches as HIP: `STRATA_HOST_EXPERT_CACHE` (on by default), a soft
//! ceiling of `STRATA_HOST_EXPERT_CACHE_SOFT_PCT` percent of total RAM (default 65), a hard ceiling of
//! `STRATA_HOST_EXPERT_CACHE_HARD_PCT` percent (default 85) used only while the host hit rate is below
//! `STRATA_HOST_EXPERT_CACHE_HIT_PCT` (default 80) after the warm-up lookups, and `STRATA_HOST_EXPERT_CACHE_RESERVE_MIB`
//! (default 2048) kept free from `MemAvailable`; a forced grant may pass the ceilings but never the reserve.
//!
//! Vulkan stores each cached expert as owned raw GGUF bytes (or prepared device bytes for non-quant kinds) so the
//! CPU-miss decode job can hold an `Arc` across its spin-pool threads and device staging can copy out of the same
//! bytes. Unlike HIP's pinned per-matrix chunks this has no chunk slots; the LRU replaces entries one at a time and
//! returns their bytes to the policy, and a shrink drops the coldest entries down to a floor of one chunk (8 experts).
//! The policy is the same; allocation granularity and the consumer (CPU `Matrix` views or upload-buffer staging rather
//! than a GPU-visible pinned table) differ.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// Experts always kept live by a memory-pressure shrink (one upstream chunk).
const MIN_LIVE_EXPERTS: usize = 8;

/// Layer calls between `MemAvailable` pressure checks, as in HIP (`CHECK_EVERY`).
const CHECK_EVERY: u32 = 64;

/// Lookups before the hard ceiling may be used: the first requests fill toward the soft ceiling only.
const WARMUP_LOOKUPS: u64 = 4096;

/// The bytes of an expert prepared for the cache: raw GGUF blocks for k-quant layers, prepared device bytes for the
/// other kinds (see `HostExpert::raw`).
pub(crate) struct HostExpert {
    pub mats: [Vec<u8>; 3],
    /// Sum of the three matrices' bytes.
    pub bytes: u64,
    /// True when `mats` hold raw GGUF stored bytes (the CPU `Matrix` kernels read them directly and device staging
    /// pads them to the slot layout); false when they already hold prepared device bytes.
    pub raw: bool,
}

struct Entry {
    host: Arc<HostExpert>,
    used: u64,
}

/// The process-wide host-cache policy and counters (ported from `strata-hip/src/host_cache.rs`).
#[derive(Debug, Clone)]
pub(crate) struct HostExpertPolicy {
    enabled: bool,
    soft: u64,
    hard: u64,
    reserve: u64,
    hit_pct: u64,
    granted: u64,
    hits: u64,
    misses: u64,
}

impl HostExpertPolicy {
    pub(crate) fn off() -> Self {
        Self {
            enabled: false,
            soft: 0,
            hard: 0,
            reserve: 0,
            hit_pct: 80,
            granted: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Reads the environment and `/proc/meminfo`. Anything malformed disables the cache rather than guessing.
    pub(crate) fn from_env() -> Self {
        let enabled = strata_gguf::switch::default_on("STRATA_HOST_EXPERT_CACHE");
        if !enabled {
            return Self::off();
        }
        let Some(total) = mem_total() else {
            return Self::off();
        };
        let num = |name: &str, default: u64, lo: u64, hi: u64| {
            strata_gguf::switch::number(name)
                .unwrap_or(default)
                .clamp(lo, hi)
        };
        let soft_pct = num("STRATA_HOST_EXPERT_CACHE_SOFT_PCT", 65, 1, 100);
        let hard_pct = num("STRATA_HOST_EXPERT_CACHE_HARD_PCT", 85, 1, 100);
        let reserve_mib = num("STRATA_HOST_EXPERT_CACHE_RESERVE_MIB", 2048, 0, 1 << 20);
        let hit_pct = num("STRATA_HOST_EXPERT_CACHE_HIT_PCT", 80, 1, 100);
        let mut soft = total.saturating_mul(soft_pct) / 100;
        let mut hard = total.saturating_mul(hard_pct) / 100;
        if hard < soft {
            std::mem::swap(&mut soft, &mut hard);
        }
        Self {
            enabled: true,
            soft,
            hard,
            reserve: reserve_mib.saturating_mul(1 << 20),
            hit_pct,
            granted: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn reserve(&self) -> u64 {
        self.reserve
    }

    /// Bytes to free so `available` sits back above the reserve: zero when memory is not tight.
    pub(crate) fn relief(&self, available: u64) -> u64 {
        if !self.enabled {
            return 0;
        }
        match strata_engine::budget::up_to_reserve(available, self.reserve()) {
            strata_engine::budget::Verdict::Shrink(short) => short,
            _ => 0,
        }
    }

    /// Bytes the cache could hold right now: its soft ceiling, or the `MemAvailable - reserve` headroom when that is
    /// smaller. Zero when the cache is off.
    pub(crate) fn capacity(&self, available: u64) -> u64 {
        if !self.enabled {
            return 0;
        }
        self.soft.min(available.saturating_sub(self.reserve))
    }

    /// Grants `bytes` past the ceilings, never past `MemAvailable - reserve`.
    pub(crate) fn force(&mut self, bytes: u64, available: u64) -> u64 {
        if !self.enabled {
            return 0;
        }
        let grant = bytes.min(available.saturating_sub(self.reserve));
        self.granted = self.granted.saturating_add(grant);
        grant
    }

    /// Returns `bytes` to the budget after the cache drops or evicts an entry.
    pub(crate) fn release(&mut self, bytes: u64) {
        self.granted = self.granted.saturating_sub(bytes);
    }

    /// Bytes the cache may still add: soft ceiling, else toward the hard ceiling only while the hit rate is under the
    /// threshold, and never more than `MemAvailable - reserve` at once.
    pub(crate) fn grant(&mut self, want: u64, available: u64) -> u64 {
        if !self.enabled || want == 0 {
            return 0;
        }
        let lookups = self.hits.saturating_add(self.misses);
        let rate = self
            .hits
            .saturating_mul(100)
            .checked_div(lookups)
            .unwrap_or(100);
        let limit = if self.granted < self.soft || lookups < WARMUP_LOOKUPS || rate >= self.hit_pct
        {
            self.soft
        } else {
            self.hard
        };
        let headroom = available.saturating_sub(self.reserve);
        let grant = want.min(limit.saturating_sub(self.granted)).min(headroom);
        self.granted = self.granted.saturating_add(grant);
        grant
    }

    pub(crate) fn note(&mut self, hit: bool) {
        if hit {
            self.hits = self.hits.saturating_add(1);
        } else {
            self.misses = self.misses.saturating_add(1);
        }
    }

    pub(crate) fn stats(&self) -> (u64, u64, u64, u64) {
        (self.hits, self.misses, self.granted, self.soft)
    }

    #[cfg(test)]
    fn test(soft: u64, hard: u64, reserve: u64, hit_pct: u64) -> Self {
        Self {
            enabled: true,
            soft,
            hard,
            reserve,
            hit_pct,
            granted: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[cfg(test)]
    fn set_counts(&mut self, hits: u64, misses: u64) {
        self.hits = hits;
        self.misses = misses;
    }
}

/// The host LRU: cached experts keyed by `layer * n_expert + expert`, with the HIP policy's ceilings and shrink.
pub(crate) struct HostCache {
    policy: HostExpertPolicy,
    entries: HashMap<u32, Entry>,
    /// `(key, use tick)` pairs, oldest first; entries whose tick no longer matches are stale duplicates.
    lru: VecDeque<(u32, u64)>,
    bytes: u64,
    tick: u64,
    since_check: u32,
    copy_ns: u64,
    copy_bytes: u64,
    /// Test hook: `MemAvailable` in place of `/proc/meminfo`.
    available_override: Option<u64>,
}

fn mem_total() -> Option<u64> {
    strata_engine::meminfo::read("MemTotal")
}

fn mem_available() -> Option<u64> {
    strata_engine::meminfo::read("MemAvailable")
}

impl HostCache {
    pub(crate) fn new() -> Self {
        Self {
            policy: HostExpertPolicy::from_env(),
            entries: HashMap::new(),
            lru: VecDeque::new(),
            bytes: 0,
            tick: 0,
            since_check: 0,
            copy_ns: 0,
            copy_bytes: 0,
            available_override: None,
        }
    }

    #[cfg(test)]
    fn with_policy(policy: HostExpertPolicy, available: u64) -> Self {
        Self {
            policy,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            bytes: 0,
            tick: 0,
            since_check: 0,
            copy_ns: 0,
            copy_bytes: 0,
            available_override: Some(available),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.policy.enabled()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Bytes the policy could hold right now (soft ceiling, or `MemAvailable - reserve` when that is smaller).
    pub(crate) fn capacity(&self) -> u64 {
        self.policy.capacity(self.available().unwrap_or(u64::MAX))
    }

    fn available(&self) -> Option<u64> {
        self.available_override.or_else(mem_available)
    }

    /// Looks up one expert, counting the hit or miss for the policy's hit-rate ceiling.
    pub(crate) fn lookup(&mut self, flat: u32) -> Option<Arc<HostExpert>> {
        if !self.policy.enabled() {
            return None;
        }
        if let Some(entry) = self.entries.get_mut(&flat) {
            self.tick = self.tick.saturating_add(1);
            entry.used = self.tick;
            let host = Arc::clone(&entry.host);
            self.lru.push_back((flat, self.tick));
            self.rebuild_lru_if_needed();
            self.policy.note(true);
            return Some(host);
        }
        self.policy.note(false);
        None
    }

    pub(crate) fn contains(&self, flat: u32) -> bool {
        self.entries.contains_key(&flat)
    }

    /// The cached entry for `flat`, without touching the LRU or the hit counters (test accessor).
    pub(crate) fn peek(&self, flat: u32) -> Option<Arc<HostExpert>> {
        self.entries.get(&flat).map(|e| Arc::clone(&e.host))
    }

    /// Drops coldest entries back to the soft ceiling at the `MemAvailable` reserve, keeping `keep` and at least one
    /// chunk of entries. Throttled to one memory check per [`CHECK_EVERY`] calls.
    pub(crate) fn relieve(&mut self, keep: &[u32]) {
        if !self.policy.enabled() {
            return;
        }
        self.since_check = self.since_check.saturating_add(1);
        if self.since_check < CHECK_EVERY {
            return;
        }
        self.since_check = 0;
        let Some(available) = self.available() else {
            return;
        };
        let need = self.policy.relief(available);
        if need > 0 {
            self.shrink(keep, need);
        }
    }

    /// Drops the coldest entries not in `keep`, until `need` bytes are freed or the live floor is reached.
    fn shrink(&mut self, keep: &[u32], need: u64) -> u64 {
        let floor = MIN_LIVE_EXPERTS.max(keep.len());
        let mut freed = 0u64;
        while freed < need && self.entries.len() > floor {
            let Some(flat) = self.pop_victim(keep) else {
                break;
            };
            if let Some(entry) = self.entries.remove(&flat) {
                let bytes = entry.host.bytes;
                self.policy.release(bytes);
                self.bytes = self.bytes.saturating_sub(bytes);
                self.adjust_available(bytes);
                freed = freed.saturating_add(bytes);
            }
        }
        freed
    }

    /// Pops the least recently used entry whose key is not in `keep`.
    fn pop_victim(&mut self, keep: &[u32]) -> Option<u32> {
        let mut held = Vec::new();
        let mut victim = None;
        while let Some((flat, tick)) = self.lru.pop_front() {
            let Some(entry) = self.entries.get(&flat) else {
                continue;
            };
            if entry.used != tick {
                continue;
            }
            if keep.contains(&flat) {
                held.push((flat, tick));
                continue;
            }
            victim = Some(flat);
            break;
        }
        for pair in held.into_iter().rev() {
            self.lru.push_front(pair);
        }
        if victim.is_none() {
            victim = self
                .entries
                .iter()
                .filter(|&(&flat, _)| !keep.contains(&flat))
                .min_by_key(|(_, e)| e.used)
                .map(|(&flat, _)| flat);
        }
        victim
    }

    /// Rebuilds the queue without stale duplicates once it grows past twice the live entries.
    fn rebuild_lru_if_needed(&mut self) {
        if self.lru.len() <= self.entries.len().saturating_mul(2).saturating_add(16) {
            return;
        }
        let mut live: Vec<(u32, u64)> = self
            .entries
            .iter()
            .map(|(&flat, e)| (flat, e.used))
            .collect();
        live.sort_unstable_by_key(|&(_, used)| used);
        self.lru = live.into();
    }

    fn adjust_available(&mut self, freed: u64) {
        if let Some(avail) = self.available_override.as_mut() {
            *avail = avail.saturating_add(freed);
        }
    }

    /// Admits `expert`: grows under the policy's ceilings or evicts LRU entries not in `keep` until the policy grants
    /// its bytes. Returns false when the policy cannot fit it (the caller still uses the returned `Arc`).
    pub(crate) fn admit(&mut self, flat: u32, host: Arc<HostExpert>, keep: &[u32]) -> bool {
        if !self.policy.enabled() || self.entries.contains_key(&flat) {
            return false;
        }
        let size = host.bytes;
        if size == 0 {
            return false;
        }
        let mut available = self.available().unwrap_or(u64::MAX);
        let need = self.policy.relief(available);
        if need > 0 {
            let before = self.entries.len();
            self.shrink(keep, need);
            let dropped = self.entries.len().saturating_sub(before);
            if dropped == 0 && need > size {
                // nothing evictable and the reserve is under water: do not add an entry
                return false;
            }
        }
        for _ in 0..=self.entries.len() {
            let grant = self.policy.grant(size, available);
            if grant == size {
                return self.insert_entry(flat, host, size);
            }
            if grant > 0 {
                self.policy.release(grant);
            }
            let Some(victim) = self.pop_victim(keep) else {
                // S19-R171: every live entry is kept; force past the ceilings while the reserve leaves headroom
                let forced = self.policy.force(size, available);
                if forced == size {
                    return self.insert_entry(flat, host, size);
                }
                if forced > 0 {
                    self.policy.release(forced);
                }
                return false;
            };
            if let Some(old) = self.entries.remove(&victim) {
                let freed = old.host.bytes;
                self.policy.release(freed);
                self.bytes = self.bytes.saturating_sub(freed);
                self.adjust_available(freed);
                available = available.saturating_add(freed);
            }
        }
        false
    }

    fn insert_entry(&mut self, flat: u32, host: Arc<HostExpert>, size: u64) -> bool {
        self.tick = self.tick.saturating_add(1);
        let used = self.tick;
        self.entries.insert(flat, Entry { host, used });
        self.lru.push_back((flat, used));
        self.rebuild_lru_if_needed();
        self.bytes = self.bytes.saturating_add(size);
        if let Some(avail) = self.available_override.as_mut() {
            *avail = avail.saturating_sub(size);
        }
        true
    }

    pub(crate) fn stats(&self) -> (u64, u64, u64, u64) {
        let (hits, misses, _, soft) = self.policy.stats();
        (hits, misses, self.bytes, soft)
    }

    pub(crate) fn note_copy(&mut self, ns: u64, bytes: u64) {
        self.copy_ns = self.copy_ns.saturating_add(ns);
        self.copy_bytes = self.copy_bytes.saturating_add(bytes);
    }

    /// `(copy nanoseconds, copied bytes, chunk-allocation nanoseconds)` since the last call, then reset.
    pub(crate) fn take_copy(&mut self) -> (u64, u64, u64) {
        let out = (self.copy_ns, self.copy_bytes, 0);
        self.copy_ns = 0;
        self.copy_bytes = 0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CHECK_EVERY, HostCache, HostExpert, HostExpertPolicy, MIN_LIVE_EXPERTS, mem_available,
        mem_total,
    };
    use std::sync::Arc;

    fn expert(bytes: usize) -> Arc<HostExpert> {
        Arc::new(HostExpert {
            mats: [vec![0u8; bytes], Vec::new(), Vec::new()],
            bytes: bytes as u64,
            raw: true,
        })
    }

    #[test]
    fn meminfo_parsing_reads_the_fields_or_none() {
        assert!(mem_total().is_some(), "Linux /proc/meminfo has MemTotal");
        assert!(
            mem_available().is_some(),
            "Linux /proc/meminfo has MemAvailable"
        );
    }

    #[test]
    fn the_soft_ceiling_is_the_default_and_the_hard_one_needs_a_low_hit_rate() {
        let mut p = HostExpertPolicy::test(40, 75, 10, 80);
        assert_eq!(p.grant(30, 100), 30);
        assert_eq!(p.grant(20, 100), 10, "stops at the soft ceiling");
        assert_eq!(p.grant(20, 100), 0);
        p.set_counts(100, 0);
        assert_eq!(
            p.grant(20, 100),
            0,
            "a high hit rate keeps the soft ceiling"
        );
        p.set_counts(10, 5000);
        assert_eq!(
            p.grant(20, 100),
            20,
            "a low rate after the warmup uses the hard ceiling"
        );
        assert_eq!(p.grant(100, 100), 15, "and stops at the hard ceiling");
    }

    #[test]
    fn a_forced_grant_passes_the_ceilings_but_never_the_reserve() {
        let mut p = HostExpertPolicy::test(40, 75, 30, 80);
        assert_eq!(p.grant(40, 1000), 40);
        assert_eq!(p.grant(10, 1000), 0, "at the soft ceiling");
        assert_eq!(p.force(50, 1000), 50, "past both ceilings with headroom");
        assert_eq!(p.force(50, 60), 30, "60 available - 30 reserve");
        assert_eq!(p.force(50, 30), 0, "no headroom: nothing");
        let mut off = HostExpertPolicy::off();
        assert_eq!(off.force(50, 1000), 0, "a cache that is off grants nothing");
    }

    #[test]
    fn the_memavailable_reserve_bounds_each_grant() {
        let mut p = HostExpertPolicy::test(40, 75, 30, 80);
        assert_eq!(p.grant(100, 40), 10, "40 available - 30 reserve");
        assert_eq!(
            p.grant(100, 100),
            30,
            "granted is already 10; the soft ceiling is 40"
        );
    }

    #[test]
    fn the_soft_ceiling_binds_before_the_reserve_when_memory_is_free() {
        let mut p = HostExpertPolicy::test(400, 800, 10, 80);
        let mut granted = 0;
        for _ in 0..100 {
            granted += p.grant(10, 1000);
        }
        assert_eq!(
            granted, 400,
            "ceiling is the limit, not available - reserve"
        );
    }

    #[test]
    fn an_off_policy_caches_nothing() {
        assert!(!HostExpertPolicy::off().enabled());
        let mut c = HostCache::with_policy(HostExpertPolicy::off(), 1 << 30);
        assert!(!c.enabled());
        assert!(!c.admit(0, expert(10), &[]));
        assert!(c.lookup(0).is_none());
        assert_eq!(c.bytes(), 0);
    }

    // covers S19-R171
    #[test]
    fn the_lru_evicts_the_coldest_entry_and_keeps_kept_ones() {
        let policy = HostExpertPolicy::test(20, 40, 0, 80);
        let mut c = HostCache::with_policy(policy, 1000);
        assert!(c.admit(1, expert(10), &[]));
        assert!(c.admit(2, expert(10), &[]));
        assert_eq!(c.bytes(), 20);
        // touch 1, so 2 is now the coldest; admitting 3 at the soft ceiling replaces 2
        assert!(c.lookup(1).is_some());
        assert!(c.admit(3, expert(10), &[]));
        assert_eq!(c.bytes(), 20);
        assert!(c.contains(1));
        assert!(!c.contains(2), "coldest entry should be evicted");
        assert!(c.contains(3));
        // kept entries are not evicted: with 1 and 3 kept, admitting 4 forces past the soft ceiling (headroom exists)
        assert!(c.admit(4, expert(10), &[1, 3]));
        assert!(c.contains(1) && c.contains(3) && c.contains(4));
        assert_eq!(c.bytes(), 30);
        let (hits, misses, bytes, soft) = c.stats();
        assert_eq!((hits, misses, bytes, soft), (1, 0, 30, 20));
    }

    #[test]
    fn the_ceiling_follows_the_hit_rate_after_the_warmup() {
        let policy = HostExpertPolicy::test(20, 40, 0, 80);
        let mut c = HostCache::with_policy(policy, 1 << 20);
        // 20 committed: 2 entries of 10 (soft ceiling)
        assert!(c.admit(1, expert(10), &[]));
        assert!(c.admit(2, expert(10), &[]));
        // fill lookups with misses so the rate is below the threshold; the hard ceiling then applies
        c.policy.set_counts(0, 5000);
        assert!(c.admit(3, expert(10), &[]), "low hit rate may grow to hard");
        assert!(c.admit(4, expert(10), &[]));
        assert_eq!(c.bytes(), 40);
        // at the hard ceiling a new entry replaces the coldest old one instead of growing past it
        assert!(c.admit(5, expert(10), &[]));
        assert_eq!(c.bytes(), 40);
        assert!(!c.contains(1), "coldest entry evicted at the hard ceiling");
        // if every live entry is kept, the forced grant passes the ceiling while headroom exists (S19-R171)
        assert!(c.admit(6, expert(10), &[2, 3, 4, 5]));
        assert!(c.contains(6));
        assert_eq!(c.bytes(), 50);
        // with the reserve reached there is no forced grant
        c.available_override = Some(0);
        assert!(!c.admit(7, expert(10), &[2, 3, 4, 5, 6]));
    }

    // covers S19-R171
    #[test]
    fn admission_succeeds_after_a_shrink_that_freed_room() {
        let mut c = HostCache::with_policy(HostExpertPolicy::test(1000, 2000, 100, 80), 10_000);
        for id in 0..20u32 {
            assert!(c.admit(id, expert(30), &[]));
        }
        // 50 short of the reserve, more than one expert: the shrink frees two, and the new one then fits
        c.available_override = Some(50);
        assert!(c.admit(100, expert(30), &[]));
        assert!(c.contains(100));
    }

    #[test]
    fn a_tight_memavailable_replaces_and_shrink_relieves_it() {
        // reserve 100; available 150 gives only 50 headroom; each entry 30
        let policy = HostExpertPolicy::test(1000, 2000, 100, 80);
        let mut c = HostCache::with_policy(policy, 150);
        assert!(c.admit(1, expert(30), &[]));
        assert_eq!(c.bytes(), 30);
        // no headroom for a second entry, so it replaces the first (LRU reuse), keeping the cache at one entry
        assert!(c.admit(2, expert(30), &[]));
        assert_eq!(c.bytes(), 30);
        assert!(c.contains(2) && !c.contains(1));
        // fill past the floor with enough headroom, then let MemAvailable sink under the reserve
        c.available_override = Some(10_000);
        for id in 3..20u32 {
            assert!(c.admit(id, expert(30), &[]));
        }
        let before = c.bytes();
        assert!(before > MIN_LIVE_EXPERTS as u64 * 30);
        c.available_override = Some(50);
        for _ in 0..CHECK_EVERY {
            c.relieve(&[]);
        }
        assert!(
            c.entries.len() >= MIN_LIVE_EXPERTS,
            "shrink keeps one chunk"
        );
        assert!(c.bytes() < before, "shrink freed entries above the floor");
        // disabled cache is untouched by relief
        let mut off = HostCache::with_policy(HostExpertPolicy::off(), 0);
        off.relieve(&[]);
        assert_eq!(off.bytes(), 0);
    }
}
