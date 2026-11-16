//! Host LRU expert cache (Q5): cold experts stay in the GGUF on SSD; a bounded, on-demand pinned host cache
//! stages the ones a token routes to, and the expert pointer table is updated to point at the staged copy.
//!
//! The policy is process-wide: `STRATA_HOST_EXPERT_CACHE` (on by default), a soft ceiling of
//! `STRATA_HOST_EXPERT_CACHE_SOFT_PCT` percent of total RAM (default 40), a hard ceiling of
//! `STRATA_HOST_EXPERT_CACHE_HARD_PCT` percent (default 75) used only when the host hit rate is below
//! `STRATA_HOST_EXPERT_CACHE_HIT_PCT` (default 80), and `STRATA_HOST_EXPERT_CACHE_RESERVE_MIB` (default 2048)
//! kept free from `MemAvailable`. The cache starts empty and grows in chunks on demand; eviction is LRU.

use std::collections::VecDeque;
use strata_gguf::GgufSet;

use crate::expert_place::{mem_total_of, padded_stride};
use crate::{Buffer, Hip, HipError};

/// Slots added per growth step for one matrix. The first request fills only what it needs.
const CHUNK_SLOTS: usize = 8;

/// Host lookups before the hard ceiling may be used: the first request fills toward the soft ceiling only.
const WARMUP_LOOKUPS: u64 = 4096;

/// The process-wide host-cache policy and counters.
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
    /// The cache off, as a `Hip` starts before the server opts in.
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
        let enabled = std::env::var_os("STRATA_HOST_EXPERT_CACHE")
            .is_none_or(|v| v != std::ffi::OsStr::new("0"));
        if !enabled {
            return Self::off();
        }
        let Some(meminfo) = std::fs::read_to_string("/proc/meminfo").ok() else {
            return Self::off();
        };
        let Some(total) = mem_total_of(&meminfo) else {
            return Self::off();
        };
        let num = |name: &str, default: u64, lo: u64, hi: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(default)
                .clamp(lo, hi)
        };
        let soft_pct = num("STRATA_HOST_EXPERT_CACHE_SOFT_PCT", 40, 1, 100);
        let hard_pct = num("STRATA_HOST_EXPERT_CACHE_HARD_PCT", 75, 1, 100);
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

    /// Bytes the cache may still add: below the soft ceiling, else toward the hard ceiling only while the host hit
    /// rate is under the threshold, and never past `MemAvailable - reserve`.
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
        let allowed = limit.min(available.saturating_sub(self.reserve));
        let grant = want.min(allowed.saturating_sub(self.granted));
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
}

/// One matrix's host cache: pinned slots holding expert bytes, an LRU over the slots, and the expert->slot map.
pub(crate) struct HostExpertCache {
    /// `*const GgufSet`, valid while the model that owns this cache lives; the mapping owns the tensor bytes.
    set: usize,
    name: String,
    per_expert: usize,
    /// Slot stride (`per_expert` rounded to `SLOT_ALIGN`), so every table entry is aligned like a device slot.
    stride: usize,
    /// The one-expert zero buffer every uncached expert points at until its first miss.
    dummy: usize,
    chunks: Vec<Buffer>,
    slot_addr: Vec<usize>,
    slot_expert: Vec<Option<usize>>,
    slot_of: Vec<Option<usize>>,
    free: Vec<usize>,
    lru: VecDeque<usize>,
    last: Vec<u64>,
    clock: u64,
    dirty: bool,
}

impl HostExpertCache {
    pub(crate) fn new(
        set: &GgufSet,
        name: &str,
        per_expert: usize,
        dummy: usize,
        experts: usize,
    ) -> Self {
        Self {
            set: std::ptr::from_ref(set) as usize,
            name: name.to_owned(),
            per_expert,
            stride: padded_stride(per_expert),
            dummy,
            chunks: Vec::new(),
            slot_addr: Vec::new(),
            slot_expert: Vec::new(),
            slot_of: vec![None; experts],
            free: Vec::new(),
            lru: VecDeque::new(),
            last: Vec::new(),
            clock: 0,
            dirty: false,
        }
    }

    /// Makes every selected host expert resident and publishes the table if anything changed. Device-resident
    /// experts (`on_host == false`) are left alone.
    pub(crate) fn ensure(
        &mut self,
        hip: &Hip,
        host: &mut [(usize, bool)],
        dev: &Buffer,
        ids: &[usize],
    ) -> Result<(), HipError> {
        for &id in ids {
            let Some(&(_, on_host)) = host.get(id) else {
                return Err(HipError::Invalid(format!("expert {id} outside its table")));
            };
            if !on_host {
                continue;
            }
            if let Some(slot) = self.slot_of[id] {
                self.touch(slot);
                hip.note_host_expert(true);
                continue;
            }
            hip.note_host_expert(false);
            let slot = self.take_slot(hip, host)?;
            self.copy(id, slot)?;
            self.slot_of[id] = Some(slot);
            self.slot_expert[slot] = Some(id);
            host[id] = (self.slot_addr[slot], true);
            self.dirty = true;
        }
        if self.dirty {
            let bytes: Vec<u8> = host
                .iter()
                .flat_map(|&(addr, _)| (addr as u64).to_le_bytes())
                .collect();
            hip.upload(dev, &bytes)?;
            self.dirty = false;
        }
        Ok(())
    }

    fn touch(&mut self, slot: usize) {
        self.clock = self.clock.saturating_add(1);
        self.last[slot] = self.clock;
        self.lru.push_back(slot);
        if self.lru.len() > self.slot_addr.len().saturating_mul(2) {
            self.rebuild_lru();
        }
    }

    fn rebuild_lru(&mut self) {
        self.lru.clear();
        let mut live: Vec<usize> = (0..self.slot_addr.len())
            .filter(|&s| self.slot_expert[s].is_some())
            .collect();
        live.sort_unstable_by_key(|&s| self.last[s]);
        self.lru.extend(live);
    }

    fn take_slot(&mut self, hip: &Hip, host: &mut [(usize, bool)]) -> Result<usize, HipError> {
        if let Some(slot) = self.free.pop() {
            return Ok(slot);
        }
        if self.grow(hip)?
            && let Some(slot) = self.free.pop()
        {
            return Ok(slot);
        }
        while let Some(slot) = self.lru.pop_front() {
            if let Some(old) = self.slot_expert[slot].take()
                && self.slot_of[old] == Some(slot)
            {
                self.slot_of[old] = None;
                host[old] = (self.dummy, true);
                return Ok(slot);
            }
        }
        // The queue can be shorter than the live slots after a rebuild; fall back to a scan.
        if let Some(slot) = self.slot_expert.iter().position(Option::is_some) {
            if let Some(old) = self.slot_expert[slot].take() {
                self.slot_of[old] = None;
                host[old] = (self.dummy, true);
            }
            return Ok(slot);
        }
        Err(HipError::Unsupported(
            "host expert cache: no slot and the cache cannot grow".into(),
        ))
    }

    fn grow(&mut self, hip: &Hip) -> Result<bool, HipError> {
        let want = (CHUNK_SLOTS * self.stride) as u64;
        let granted = hip.host_expert_cache_grant(want);
        if granted < self.stride as u64 {
            return Ok(false);
        }
        let slots = ((granted as usize) / self.stride).clamp(1, CHUNK_SLOTS);
        // SAFETY: a fresh zeroed chunk of `slots * stride` bytes; the slots are written by `copy` before the table
        // publishes them.
        let buf = hip.buffer_host(&vec![0u8; slots * self.stride])?;
        let base = buf.address();
        for j in 0..slots {
            let slot = self.slot_addr.len();
            self.slot_addr.push(base + j * self.stride);
            self.slot_expert.push(None);
            self.last.push(0);
            self.free.push(slot);
        }
        self.chunks.push(buf);
        Ok(true)
    }

    fn copy(&self, id: usize, slot: usize) -> Result<(), HipError> {
        // SAFETY: `self.set` is the `GgufSet` the model was loaded from; `Loaded` owns the mapping and drops the
        // model (`seq`) before the set, so the pointer is live for every call on this cache.
        let set = unsafe { &*(self.set as *const GgufSet) };
        let per = self.per_expert;
        let offset = id
            .checked_mul(per)
            .ok_or_else(|| HipError::Invalid("expert offset overflows".into()))?;
        let src = {
            let data = set
                .tensor_data(&self.name)
                .map_err(|e| HipError::Invalid(format!("{}: {e}", self.name)))?;
            let end = offset
                .checked_add(per)
                .ok_or_else(|| HipError::Invalid("expert range overflows".into()))?;
            if end > data.len() {
                return Err(HipError::Invalid(format!(
                    "{}: expert {id} outside {} bytes",
                    self.name,
                    data.len()
                )));
            }
            // SAFETY: `end <= data.len()` is checked above, so the offset is inside the mapping.
            unsafe { data.as_ptr().add(offset) }
        };
        // SAFETY: the source range is checked against the tensor and the destination is one reserved slot.
        unsafe {
            std::ptr::copy_nonoverlapping(src, self.slot_addr[slot] as *mut u8, per);
        }
        // The cold store is the file itself. Drop the just-read pages so the page cache does not become the
        // unbounded host cache this tier replaces.
        let _ = set.drop_tensor_range(&self.name, offset as u64, per as u64);
        Ok(())
    }
}

#[cfg(test)]
impl HostExpertPolicy {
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

    fn set_counts(&mut self, hits: u64, misses: u64) {
        self.hits = hits;
        self.misses = misses;
    }
}

#[cfg(test)]
mod tests {
    use super::HostExpertPolicy;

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
    fn the_memavailable_reserve_wins_over_both_ceilings() {
        let mut p = HostExpertPolicy::test(40, 75, 30, 80);
        assert_eq!(p.grant(100, 40), 10, "40 available - 30 reserve");
        assert_eq!(
            p.grant(100, 100),
            30,
            "granted is already 10; the soft ceiling is 40"
        );
    }

    #[test]
    fn the_warmup_stays_at_the_soft_ceiling() {
        let mut p = HostExpertPolicy::test(10, 75, 0, 80);
        p.set_counts(0, 100);
        assert_eq!(p.grant(10, 100), 10);
        assert_eq!(p.grant(10, 100), 0, "under the warmup even with a low rate");
    }
}
