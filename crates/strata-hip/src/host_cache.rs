//! Host LRU expert cache (Q5): cold experts stay in the GGUF on SSD; a bounded, on-demand pinned host cache
//! stages the ones a token routes to, and the expert pointer table is updated to point at the staged copy.
//!
//! The policy is process-wide: `STRATA_HOST_EXPERT_CACHE` (on by default), a soft ceiling of
//! `STRATA_HOST_EXPERT_CACHE_SOFT_PCT` percent of total RAM (default 65, so a 39.8 GiB cold set fits on a 62 GiB
//! machine), a hard ceiling of `STRATA_HOST_EXPERT_CACHE_HARD_PCT` percent (default 85) used only when the host hit
//! rate is below
//! `STRATA_HOST_EXPERT_CACHE_HIT_PCT` (default 80), and `STRATA_HOST_EXPERT_CACHE_RESERVE_MIB` (default 2048)
//! kept free from `MemAvailable`. The cache starts empty and grows in chunks on demand; eviction is LRU. When
//! `MemAvailable` later falls under the reserve, whole chunks are dropped until it is back above it, so the cache
//! gives memory back instead of only taking it, down to a floor of one live chunk.

use std::collections::VecDeque;
use strata_gguf::GgufSet;

use crate::expert_place::{mem_total_of, padded_stride};
use crate::{Buffer, Hip, HipError};

/// Slots added per growth step for one matrix. The first request fills only what it needs.
pub(crate) const CHUNK_SLOTS: usize = 8;

/// Host lookups before the hard ceiling may be used: the first request fills toward the soft ceiling only.
const WARMUP_LOOKUPS: u64 = 4096;

/// Lookups between `/proc/meminfo` reads: the shrink check is cheap but not free, and 64 lookups keep a request's
/// total read cost in the low milliseconds.
const CHECK_EVERY: u32 = 64;

/// Live slots a shrink always leaves behind: at least one chunk, so the cache can still evict a slot and serve a miss
/// (a shrunk cache cannot grow while `MemAvailable` is under the reserve).
const MIN_LIVE_SLOTS: usize = CHUNK_SLOTS;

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
        let enabled = strata_gguf::switch::default_on("STRATA_HOST_EXPERT_CACHE");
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

    /// The `MemAvailable` floor the cache keeps free.
    pub(crate) fn reserve(&self) -> u64 {
        self.reserve
    }

    /// Bytes to free so `available` sits back above the reserve: zero when memory is not tight.
    pub(crate) fn relief(&self, available: u64) -> u64 {
        if !self.enabled {
            return 0;
        }
        self.reserve().saturating_sub(available)
    }

    /// Bytes the cache could hold right now: its soft ceiling, or the `MemAvailable - reserve` headroom when that is
    /// smaller. Zero when the cache is off. (What a load can count on; the cache still grows and shrinks on demand.)
    pub(crate) fn capacity(&self, available: u64) -> u64 {
        if !self.enabled {
            return 0;
        }
        self.soft.min(available.saturating_sub(self.reserve))
    }

    /// Grants `bytes` past the soft and hard ceilings, never past the `MemAvailable - reserve` headroom (S19-R171): a
    /// miss whose layer already holds every live slot must still be staged, or the device reads the dummy slot's zeros.
    /// Pinned memory cannot be swapped, so with no headroom this grants nothing and the miss fails the request instead
    /// of pushing the host towards the OOM killer.
    pub(crate) fn force(&mut self, bytes: u64, available: u64) -> u64 {
        if !self.enabled {
            return 0;
        }
        let grant = bytes.min(available.saturating_sub(self.reserve));
        self.granted = self.granted.saturating_add(grant);
        grant
    }

    /// Returns `bytes` to the budget after the cache drops chunks, so growth can use the space again.
    pub(crate) fn release(&mut self, bytes: u64) {
        self.granted = self.granted.saturating_sub(bytes);
    }

    /// Bytes the cache may still add: up to the soft ceiling, else toward the hard ceiling only while the host hit
    /// rate is under the threshold, and never more than the `MemAvailable - reserve` headroom at once.
    ///
    /// The reserve is a floor on what stays free, not a cap on the cache: `available` already excludes the bytes the
    /// cache holds, so requiring `granted <= available - reserve` would converge to about half of RAM (the old rule
    /// stopped a 39.8 GiB cold set at 28.7 GB on this 62 GiB machine, Q7/Q8).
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
}

/// One pinned chunk: its buffer, the index of its first slot, and how many slots it holds. Chunks are appended in
/// order; a dropped chunk leaves its slots as permanent holes (`slot_addr == 0`) so the index space stays stable.
struct Chunk {
    buf: Buffer,
    first: usize,
    slots: usize,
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
    chunks: Vec<Chunk>,
    slot_addr: Vec<usize>,
    slot_expert: Vec<Option<usize>>,
    slot_of: Vec<Option<usize>>,
    free: Vec<usize>,
    lru: VecDeque<usize>,
    last: Vec<u64>,
    clock: u64,
    dirty: bool,
    /// Lookups since the last memory check, for the shrink throttle.
    since_check: u32,
    /// Set after a failed staging wait (ADR 0060 D6): a queued side-stream copy may still read this cache's pinned
    /// chunks, so every mutation (eviction, shrink, reuse, slot release) is refused until the model is reloaded.
    poisoned: bool,
}

/// The typed error of a host cache poisoned by a failed staging wait (ADR 0060 D6).
pub(crate) fn poisoned_error() -> HipError {
    HipError::Invalid(
        "host expert cache is poisoned after a failed staging wait; reload the model (ADR 0060 D6)"
            .into(),
    )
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
            since_check: 0,
            poisoned: false,
        }
    }

    /// Whether a failed staging wait poisoned this cache (ADR 0060 D6).
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Preserves the listed pinned source chunks and poisons the cache after a failed staging wait (ADR 0060 D6):
    /// queued side-stream copies may still read those chunks, so they must not be freed, evicted, shrunk or reused.
    /// This is an intentional error-path leak; the model must be reloaded before the cache is used again.
    pub(crate) fn preserve_after_failed_stage(&mut self, chunks: &[usize], why: &'static str) {
        for &ci in chunks {
            if let Some(chunk) = self.chunks.get_mut(ci) {
                chunk.buf.preserve_on_error();
            } else {
                tracing::error!(
                    target: "strata::device",
                    chunk = ci,
                    "{why}: source chunk index outside the host cache"
                );
            }
        }
        self.poisoned = true;
        tracing::error!(
            target: "strata::device",
            chunks = chunks.len(),
            name = %self.name,
            "{why}: poisoned the host expert cache and preserved its source chunks; reload the model (ADR 0060 D6)"
        );
    }

    /// Makes every selected host expert resident and publishes the table if anything changed. Device-resident
    /// experts (`on_host == false`) are left alone. `keep` is the set the running layer still needs: the shrink
    /// path never evicts those, and the prefetch path passes the current layer's ids so staging the next layer
    /// cannot evict what is in flight.
    pub(crate) fn ensure(
        &mut self,
        hip: &Hip,
        host: &mut [(usize, bool)],
        dev: &Buffer,
        ids: &[usize],
        keep: &[usize],
    ) -> Result<(), HipError> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        self.relieve(hip, host, keep)?;
        // a miss below evicts neither the running layer's experts nor one this call stages (S19-R171)
        let guard: Vec<usize> = keep.iter().chain(ids).copied().collect();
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
            let slot = self.take_slot(hip, host, &guard)?;
            let t0 = std::time::Instant::now();
            if let Err(e) = self.copy(id, slot) {
                self.free.push(slot);
                return Err(e);
            }
            hip.note_host_copy(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                self.per_expert as u64,
            );
            self.slot_of[id] = Some(slot);
            self.slot_expert[slot] = Some(id);
            // the newest entry of the LRU: a slot staged now is the most recently used, not its last occupant's age
            self.touch(slot);
            host[id] = (self.slot_addr[slot], true);
            self.dirty = true;
        }
        if self.dirty {
            let bytes = crate::mat::table_bytes(host);
            hip.upload(dev, &bytes)?;
            self.dirty = false;
        }
        Ok(())
    }

    /// The experts whose bytes are in a pinned slot now and whose table entry points there, as (expert, slot address,
    /// pinned chunk), in address order (S19-R121 stages them as runs: neighbouring slots of one chunk are one copy).
    /// `host` is the matrix's table map, locked by the caller.
    pub(crate) fn resident(&self, host: &[(usize, bool)]) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for (ci, ch) in self.chunks.iter().enumerate() {
            for slot in ch.first..ch.first + ch.slots {
                let (Some(&addr), Some(&Some(e))) =
                    (self.slot_addr.get(slot), self.slot_expert.get(slot))
                else {
                    continue;
                };
                if addr != 0 && host.get(e) == Some(&(addr, true)) {
                    out.push((e, addr, ci));
                }
            }
        }
        out.sort_unstable_by_key(|&(_, addr, _)| addr);
        out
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

    fn take_slot(
        &mut self,
        hip: &Hip,
        host: &mut [(usize, bool)],
        keep: &[usize],
    ) -> Result<usize, HipError> {
        while let Some(slot) = self.free.pop() {
            if self.slot_addr[slot] != 0 {
                return Ok(slot);
            }
        }
        if self.grow(hip)?
            && let Some(slot) = self.free.pop()
        {
            return Ok(slot);
        }
        // S19-R171: never an expert of `keep` (the running layer's set): evicting one pointed its table entry at the dummy
        // slot, so a device kernel read zeros for it and the CPU pool failed the request ("expert is not staged")
        let mut kept = vec![false; self.slot_of.len()];
        for &e in keep {
            if let Some(k) = kept.get_mut(e) {
                *k = true;
            }
        }
        if let Some(slot) = pick_victim(
            &mut self.lru,
            &self.slot_addr,
            &self.slot_expert,
            &self.last,
            &kept,
        ) && let Some(old) = self.slot_expert[slot].take()
        {
            self.slot_of[old] = None;
            host[old] = (self.dummy, true);
            return Ok(slot);
        }
        // every live slot holds an expert the layer reads: grow past the policy rather than serve zeros
        if !keep.is_empty()
            && self.grow_with(hip, keep.len().min(CHUNK_SLOTS), true)?
            && let Some(slot) = self.free.pop()
        {
            return Ok(slot);
        }
        Err(HipError::Unsupported(
            "host expert cache: no slot and the cache cannot grow".into(),
        ))
    }

    /// Stages expert `id` from its device slot `dev_addr` instead of the file (S19-R162): takes a slot (never the slot
    /// `avoid` holds, the swap's hot expert, whose upload reads it), enqueues a device-to-host copy into it on the stream,
    /// and points the table entry at it. A swap pass calls it before the hot expert's upload overwrites `dev_addr`; the
    /// one stream orders the two copies. The slot may be released and reused before the pass's `hip.sync()` only by
    /// another device copy on the same stream (including `take_slot` choosing a released or evicted slot as the victim
    /// for a later `stage_from_device`); no host CPU read/write, chunk drop/free or host staging (`ensure`/`copy`) may
    /// touch the slot before the pass syncs (`swap_pass`/`grow_pass` sync before `ensure_host`, host copy, chunk drop or
    /// the next request, and poison/reload on an error before sync). `false` (nothing changed) when no slot can be had
    /// without evicting `avoid`: the expert is then staged from the file as before.
    ///
    /// # Errors
    /// [`HipError`] when the slot allocation or the copy fails.
    pub(crate) fn stage_from_device(
        &mut self,
        hip: &Hip,
        host: &mut [(usize, bool)],
        id: usize,
        dev_addr: usize,
        avoid: Option<usize>,
    ) -> Result<bool, HipError> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        if id >= self.slot_of.len() || self.slot_of[id].is_some() {
            return Ok(false);
        }
        // hide `avoid` from the eviction scan for this one take; its LRU entry, if popped meanwhile, is re-added
        let hidden = avoid.and_then(|a| self.slot_expert.get_mut(a).and_then(Option::take));
        let taken = self.take_slot(hip, host, &[]);
        if let (Some(a), Some(e)) = (avoid, hidden) {
            self.slot_expert[a] = Some(e);
            self.touch(a);
        }
        let slot = match taken {
            Ok(slot) => slot,
            Err(HipError::Unsupported(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        // SAFETY: `stage_from_device`'s caller passes the device address of a live placed-matrix slot (`Mat` validates
        // it against the matrix table and the slot is in a live segment for the whole swap), and `self.slot_addr[slot]`
        // is this cache's live pinned slot of at least `per_expert` bytes. Before the pass's `hip.sync()` the slot may
        // be reused only by later device copies on this same stream (including as an LRU victim); no host CPU
        // read/write, chunk drop/free or host staging touches it until sync.
        let copied =
            unsafe { hip.download_to_pinned(dev_addr, self.slot_addr[slot], self.per_expert) };
        if let Err(e) = copied {
            self.free.push(slot);
            return Err(e);
        }
        self.slot_of[id] = Some(slot);
        self.slot_expert[slot] = Some(id);
        self.touch(slot);
        host[id] = (self.slot_addr[slot], true);
        self.dirty = true;
        Ok(true)
    }

    fn grow(&mut self, hip: &Hip) -> Result<bool, HipError> {
        self.grow_by(hip, CHUNK_SLOTS)
    }

    /// Grows the cache, as far as the policy grants, until at least `slots` live slots are free, and returns the slots
    /// added (S19-R142). Called at load, after the preload: a miss in the first request then takes a free slot instead of
    /// allocating a pinned chunk while the device works (the first 8k request on the real pack grew the cache by 772 MiB).
    pub(crate) fn reserve_free(&mut self, hip: &Hip, slots: usize) -> Result<usize, HipError> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        let before = self.slot_addr.len();
        let mut free_now = self
            .free
            .iter()
            .filter(|&&s| self.slot_addr[s] != 0)
            .count();
        while free_now < slots {
            let b = self.slot_addr.len();
            if !self.grow_by(hip, (slots - free_now).min(CHUNK_SLOTS))? {
                break;
            }
            free_now += self.slot_addr.len() - b;
        }
        Ok(self.slot_addr.len() - before)
    }

    /// The pinned bytes of one slot (the padded expert size).
    pub(crate) fn slot_bytes(&self) -> usize {
        self.stride
    }

    /// Stages `ids` (hottest first) at load, upstream's resident budget (`--resident-budget-gib`): pinned chunks of
    /// `CHUNK_SLOTS` slots for all of them as far as the policy grants, then the copies, and one table upload. The coldest is staged
    /// first, so the hottest is the most recently used and the last the LRU evicts. Device-resident and already
    /// cached experts are skipped. Returns the experts staged.
    pub(crate) fn preload(
        &mut self,
        hip: &Hip,
        host: &mut [(usize, bool)],
        dev: &Buffer,
        ids: &[usize],
    ) -> Result<usize, HipError> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        let todo: Vec<usize> = ids
            .iter()
            .copied()
            .filter(|&id| missing(host, &self.slot_of, id))
            .collect();
        if todo.is_empty() {
            return Ok(0);
        }
        self.hint(host, &todo);
        let free_now = self
            .free
            .iter()
            .filter(|&&s| self.slot_addr[s] != 0)
            .count();
        // in `CHUNK_SLOTS` chunks, not one: a shrink under memory pressure drops whole chunks and skips any that holds an
        // expert of the running layer, and the preloaded experts are the hot ones, so one big chunk is never droppable
        let mut missing = todo.len().saturating_sub(free_now);
        while missing > 0 {
            let before = self.slot_addr.len();
            if !self.grow_by(hip, missing.min(CHUNK_SLOTS))? {
                break;
            }
            missing = missing.saturating_sub(self.slot_addr.len() - before);
        }
        let mut staged = 0;
        let mut failed = None;
        for &id in todo.iter().rev() {
            let Some(slot) = self.free.pop() else {
                break;
            };
            if self.slot_addr[slot] == 0 {
                continue;
            }
            if let Err(e) = self.copy(id, slot) {
                self.free.push(slot);
                failed = Some(e);
                break;
            }
            self.slot_of[id] = Some(slot);
            self.slot_expert[slot] = Some(id);
            host[id] = (self.slot_addr[slot], true);
            self.touch(slot);
            staged += 1;
        }
        // published even when a copy failed: the experts staged so far are in `slot_of`, so `ensure` counts them as
        // hits and never re-publishes; a table left pointing at the dummy would give wrong logits
        if staged > 0 {
            let bytes = crate::mat::table_bytes(host);
            if let Err(e) = hip.upload(dev, &bytes) {
                self.dirty = true;
                return Err(e);
            }
        }
        failed.map_or(Ok(staged), Err)
    }

    /// Adds one pinned chunk of up to `max_slots` slots, as far as the policy grants. `false` when it grants less than
    /// one slot.
    fn grow_by(&mut self, hip: &Hip, max_slots: usize) -> Result<bool, HipError> {
        self.grow_with(hip, max_slots, false)
    }

    /// [`Self::grow_by`], or with `force` the whole chunk granted past the policy's ceilings (S19-R171).
    fn grow_with(&mut self, hip: &Hip, max_slots: usize, force: bool) -> Result<bool, HipError> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        let want = (max_slots.max(1) * self.stride) as u64;
        let granted = if force {
            hip.host_expert_cache_force(want)
        } else {
            hip.host_expert_cache_grant(want)
        };
        // What makes no whole slot goes straight back, all of it when that is no slot at all: the chunk below is exactly
        // `slots * stride` bytes, and `shrink` releases that same figure, so the policy's `granted` stays exact.
        let (slots, rest) = whole_slots(granted, self.stride, max_slots.max(1));
        hip.host_expert_cache_release(rest);
        if slots == 0 {
            return Ok(false);
        }
        // The slots are written by `copy` before the table publishes them, so the chunk needs no zero fill.
        let t0 = std::time::Instant::now();
        let buf = hip
            .buffer_host_uninit(slots * self.stride)
            .inspect_err(|_| hip.host_expert_cache_release((slots * self.stride) as u64))?;
        hip.note_host_grow(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let base = buf.address();
        let first = self.slot_addr.len();
        for j in 0..slots {
            let slot = first + j;
            self.slot_addr.push(base + j * self.stride);
            self.slot_expert.push(None);
            self.last.push(0);
            self.free.push(slot);
        }
        self.chunks.push(Chunk { buf, first, slots });
        Ok(true)
    }

    /// Frees pinned memory when `MemAvailable` has fallen under the reserve: reads `/proc/meminfo` at most once
    /// every [`CHECK_EVERY`] lookups and drops whole chunks until the reserve is covered again.
    fn relieve(
        &mut self,
        hip: &Hip,
        host: &mut [(usize, bool)],
        keep: &[usize],
    ) -> Result<(), HipError> {
        self.since_check = self.since_check.saturating_add(1);
        if self.since_check < CHECK_EVERY {
            return Ok(());
        }
        self.since_check = 0;
        let need = hip.host_expert_cache_relief();
        if need > 0 {
            self.shrink(hip, host, keep, need)?;
        }
        Ok(())
    }

    /// Drops whole chunks, newest first, until at least `need` bytes are freed. A chunk holding an expert in `keep`
    /// is skipped: the running layer's table still points at it. Evicted experts point back at the dummy, and the
    /// released bytes return to the policy's budget. Returns the bytes freed.
    fn shrink(
        &mut self,
        hip: &Hip,
        host: &mut [(usize, bool)],
        keep: &[usize],
        need: u64,
    ) -> Result<u64, HipError> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        let plan: Vec<(usize, usize, u64)> = self
            .chunks
            .iter()
            .map(|c| (c.first, c.slots, c.buf.bytes() as u64))
            .collect();
        let drop = drop_plan(&plan, &self.slot_expert, keep, need);
        let mut freed = 0u64;
        for c in drop.into_iter().rev() {
            let (first, slots, bytes) = plan[c];
            for s in first..first + slots {
                if let Some(id) = self.slot_expert[s].take() {
                    self.slot_of[id] = None;
                    host[id] = (self.dummy, true);
                }
                self.slot_addr[s] = 0;
                self.last[s] = 0;
            }
            self.chunks.remove(c);
            hip.host_expert_cache_release(bytes);
            freed = freed.saturating_add(bytes);
            self.dirty = true;
        }
        // The dropped slots are dead: keep them out of the free list and the LRU.
        self.free.retain(|&s| self.slot_addr[s] != 0);
        self.lru.retain(|&s| self.slot_addr[s] != 0);
        Ok(freed)
    }

    /// The index of expert `id`'s slot, or `None` when it is not cached.
    pub(crate) fn slot_index_of(&self, id: usize) -> Option<usize> {
        self.slot_of.get(id).copied().flatten()
    }

    /// The pinned slot address that holds expert `id` now, if it is staged.
    pub(crate) fn slot_addr_of(&self, id: usize) -> Option<usize> {
        self.slot_of
            .get(id)
            .copied()
            .flatten()
            .map(|slot| self.slot_addr[slot])
    }

    /// The staged bytes of expert `id` in its pinned slot (`per_expert` bytes, the GGUF's layout), or `None` when it is
    /// not cached. For the CPU expert pool: the borrow ties the slice to this cache, so nothing can evict or shrink the
    /// slot while it is read (every eviction and shrink needs `&mut self`).
    pub(crate) fn staged_bytes(&self, id: usize) -> Option<&[u8]> {
        let addr = self.slot_addr_of(id)?;
        // SAFETY: `addr` is the start of a live slot of `stride >= per_expert` bytes inside a chunk this cache owns
        // (`grow_by` allocated it, `copy` wrote all `per_expert` bytes before `slot_of` named it), and the returned
        // borrow of `self` keeps the chunk alive and the slot unchanged: freeing or reusing a slot takes `&mut self`.
        Some(unsafe { std::slice::from_raw_parts(addr as *const u8, self.per_expert) })
    }

    /// The experts of the matrix (the table's length).
    pub(crate) fn experts(&self) -> usize {
        self.slot_of.len()
    }

    /// The bytes of expert `id` as the GGUF stores them.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range is outside the tensor.
    pub(crate) fn file_bytes(&self, id: usize) -> Result<&[u8], HipError> {
        // SAFETY: as in `copy`: the set outlives the cache.
        let set = unsafe { &*(self.set as *const GgufSet) };
        let data = set
            .tensor_data(&self.name)
            .map_err(|e| HipError::Invalid(format!("{}: {e}", self.name)))?;
        expert_range(id, self.per_expert, data.len())
            .map(|r| &data[r])
            .ok_or_else(|| self.outside(id, data.len()))
    }

    fn outside(&self, id: usize, len: usize) -> HipError {
        HipError::Invalid(format!("{}: expert {id} outside {len} bytes", self.name))
    }

    /// Unmaps expert `id`'s file pages from this process after a caller copied them off the mapping
    /// ([`Self::file_bytes`]): the page cache keeps them (S19-R172). Advisory: an out-of-range id or a refused advice
    /// leaves the pages mapped.
    pub(crate) fn release_file_bytes(&self, id: usize) {
        // SAFETY: as in `copy`: the set outlives the cache.
        let set = unsafe { &*(self.set as *const GgufSet) };
        if let Some(offset) = id.checked_mul(self.per_expert) {
            let _ = set.drop_tensor_range(&self.name, offset as u64, self.per_expert as u64);
        }
    }

    /// Gives expert `id`'s slot back (the expert moved to a device segment): the slot is free for the next miss and
    /// the expert is no longer staged. A no-op for an expert that holds no slot. The caller publishes the table.
    /// The slot may be reused before the caller's `hip.sync()` only by a later device copy on the same stream; no host
    /// CPU write, chunk drop/free or host staging (`ensure`/`copy`) may use it before that sync.
    pub(crate) fn release_expert(&mut self, id: usize) -> Result<(), HipError> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        if let Some(slot) = self.slot_of.get_mut(id).and_then(Option::take) {
            self.slot_expert[slot] = None;
            self.free.push(slot);
        }
        Ok(())
    }

    /// Queues the file reads of every expert in `ids` that the cache would have to stage (on the host tier and not in a
    /// slot), without waiting: the later `ensure` copies then overlap the reads instead of taking one page fault stream
    /// per expert in turn. Best effort: a refused hint changes nothing.
    pub(crate) fn hint(&self, host: &[(usize, bool)], ids: &[usize]) {
        // SAFETY: as in `copy`: the set outlives the cache.
        let set = unsafe { &*(self.set as *const GgufSet) };
        for &id in ids {
            if missing(host, &self.slot_of, id)
                && let Some(offset) = id.checked_mul(self.per_expert)
            {
                let _ =
                    set.will_need_tensor_range(&self.name, offset as u64, self.per_expert as u64);
            }
        }
    }

    fn copy(&self, id: usize, slot: usize) -> Result<(), HipError> {
        // SAFETY: `self.set` is the `GgufSet` the model was loaded from; `Loaded` owns the mapping and drops the
        // model (`seq`) before the set, so the pointer is live for every call on this cache.
        let set = unsafe { &*(self.set as *const GgufSet) };
        let per = self.per_expert;
        let len = set
            .tensor_data(&self.name)
            .map_err(|e| HipError::Invalid(format!("{}: {e}", self.name)))?
            .len();
        let range = expert_range(id, per, len).ok_or_else(|| self.outside(id, len))?;
        let offset = range.start;
        // SAFETY: `slot` is one reserved slot of `per` bytes of pinned host memory this cache owns; nothing else writes it
        // during the copy (the same contract as the mapped copy below).
        let dst = unsafe { std::slice::from_raw_parts_mut(self.slot_addr[slot] as *mut u8, per) };
        // A positioned read of the cold store (the GGUF file): the pages never enter this process's page tables, so there
        // is nothing to unmap afterwards. Against a copy through the mapping plus `MADV_DONTNEED` (a fault per page and a
        // TLB shootdown) it measured ~105 against ~215 us for a 2.3 MB expert already in the page cache.
        if set
            .read_tensor_range(&self.name, offset as u64, dst)
            .is_ok()
        {
            return Ok(());
        }
        // the read failed: the bytes come through the mapping, whose pages are then unmapped from this process
        // (`MADV_DONTNEED` on a file mapping: they leave the resident set, the kernel's page cache keeps them)
        let data = set
            .tensor_data(&self.name)
            .map_err(|e| HipError::Invalid(format!("{}: {e}", self.name)))?;
        dst.copy_from_slice(&data[range]);
        let _ = set.drop_tensor_range(&self.name, offset as u64, per as u64);
        Ok(())
    }
}

/// The slot a miss evicts (S19-R171): the least recently used live slot whose expert is not kept (`keep[expert]`). `lru` is the queue of
/// touched slots, oldest first; it can hold stale entries (a slot touched again, freed or refilled since), which are popped
/// and dropped, and entries of kept experts, which are put back at the front in order so they keep their place. When the
/// queue runs out, a scan picks the live slot with the oldest touch outside `keep`. `None`: every live slot is kept.
fn pick_victim(
    lru: &mut VecDeque<usize>,
    slot_addr: &[usize],
    slot_expert: &[Option<usize>],
    last: &[u64],
    keep: &[bool],
) -> Option<usize> {
    let kept = |slot: usize| slot_expert[slot].is_some_and(|e| keep.get(e) == Some(&true));
    let mut held = Vec::new();
    let mut found = None;
    while let Some(slot) = lru.pop_front() {
        if slot_addr.get(slot).is_none_or(|&a| a == 0) || slot_expert[slot].is_none() {
            continue;
        }
        if kept(slot) {
            held.push(slot);
            continue;
        }
        found = Some(slot);
        break;
    }
    for &slot in held.iter().rev() {
        lru.push_front(slot);
    }
    found.or_else(|| {
        (0..slot_expert.len())
            .filter(|&s| slot_addr[s] != 0 && slot_expert[s].is_some() && !kept(s))
            .min_by_key(|&s| last[s])
    })
}

/// Picks the chunks to drop so `need` bytes are freed: newest first, skipping any chunk that still holds an expert in
/// `keep`. Returns the chosen chunk indices in ascending order, so the caller can remove them back to front.
///
/// The plan never drops the cache below [`MIN_LIVE_SLOTS`] (nor below `keep.len()` when that is larger) live slots:
/// once `MemAvailable` is under the reserve the cache cannot grow again (`grant` returns 0), and a cache with no live
/// slot left could not reuse one either, so the request would fail instead of slowing down to SSD reads.
fn drop_plan(
    plan: &[(usize, usize, u64)],
    slot_expert: &[Option<usize>],
    keep: &[usize],
    need: u64,
) -> Vec<usize> {
    let mut live = slot_expert.iter().filter(|e| e.is_some()).count();
    let floor = MIN_LIVE_SLOTS.max(keep.len());
    let mut chosen = Vec::new();
    let mut freed = 0u64;
    for c in (0..plan.len()).rev() {
        if freed >= need {
            break;
        }
        let (first, slots, bytes) = plan[c];
        let mut chunk_live = 0usize;
        let mut pinned = false;
        for s in first..first + slots {
            if let Some(id) = slot_expert.get(s).and_then(|e| *e) {
                chunk_live += 1;
                pinned |= keep.contains(&id);
            }
        }
        if pinned || live.saturating_sub(chunk_live) < floor {
            continue;
        }
        live -= chunk_live;
        chosen.push(c);
        freed = freed.saturating_add(bytes);
    }
    chosen.reverse();
    chosen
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

/// The bytes of expert `id` in a tensor of `len` bytes, `per` to an expert; `None` when they are not all inside it.
fn expert_range(id: usize, per: usize, len: usize) -> Option<std::ops::Range<usize>> {
    let start = id.checked_mul(per)?;
    let end = start.checked_add(per)?;
    (end <= len).then_some(start..end)
}

/// Whether expert `id` has to be staged before the device may read it: its table entry is on the host and it holds no slot.
fn missing(host: &[(usize, bool)], slot_of: &[Option<usize>], id: usize) -> bool {
    host.get(id).is_some_and(|&(_, on_host)| on_host)
        && slot_of.get(id).is_some_and(Option::is_none)
}

/// The whole slots of `stride` bytes in a grant, at most `max`, and the bytes of the grant they do not use.
fn whole_slots(granted: u64, stride: usize, max: usize) -> (usize, u64) {
    let slots = usize::try_from(granted / stride.max(1) as u64)
        .unwrap_or(usize::MAX)
        .min(max);
    (slots, granted - (slots * stride) as u64)
}

#[cfg(test)]
mod tests {
    use super::{HostExpertPolicy, drop_plan, expert_range, missing, poisoned_error, whole_slots};

    #[test]
    fn the_poisoned_cache_error_names_the_reload_requirement() {
        let message = poisoned_error().to_string();
        assert!(message.contains("poisoned"), "{message}");
        assert!(message.contains("reload the model"), "{message}");
    }

    #[test]
    fn an_experts_bytes_are_inside_its_tensor_or_there_are_none() {
        assert_eq!(expert_range(0, 10, 30), Some(0..10));
        assert_eq!(expert_range(2, 10, 30), Some(20..30));
        for id in [3, usize::MAX / 10, usize::MAX] {
            assert_eq!(expert_range(id, 10, 30), None, "{id}");
        }
        assert_eq!(expert_range(2, 10, 29), None);
        // `offset` fits and `offset + per` does not
        assert_eq!(expert_range(1, usize::MAX, usize::MAX), None);
    }

    #[test]
    fn only_a_host_expert_without_a_slot_is_missing() {
        let host = [(0, true), (0, true), (0, false)];
        let slots = [None, Some(4), None];
        assert_eq!(
            [0, 1, 2, 3].map(|e| missing(&host, &slots, e)),
            [true, false, false, false]
        );
    }

    #[test]
    fn a_grant_is_cut_to_whole_slots_and_the_rest_goes_back() {
        for (granted, max, slots, rest) in [
            (0, 4, 0, 0),
            (99, 4, 0, 99),
            (100, 4, 1, 0),
            (307, 4, 3, 7),
            (900, 4, 4, 500),
        ] {
            assert_eq!(whole_slots(granted, 100, max), (slots, rest), "{granted}");
        }
        // misses that find less than a slot of free memory must not use up the budget
        let mut p = HostExpertPolicy::test(400, 750, 0, 80);
        for _ in 0..50 {
            let granted = p.grant(400, 60);
            let (slots, rest) = whole_slots(granted, 100, 4);
            assert_eq!(slots, 0);
            p.release(rest);
        }
        assert_eq!(p.grant(400, 10_000), 400, "memory is free again");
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

    // covers S19-R171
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
        // The reserve is a floor on free memory, not a cap on the cache: with plenty of headroom the ceiling must be
        // what stops growth, not `MemAvailable - reserve` (the old rule stopped IQ3_S at ~28.7 GB, Q7/Q8).
        let mut p = HostExpertPolicy::test(400, 800, 10, 80);
        let mut granted = 0;
        for _ in 0..100 {
            granted += p.grant(10, 1000);
        }
        assert_eq!(
            granted, 400,
            "stops at the soft ceiling, not at half of RAM"
        );
        assert_eq!(p.grant(10, 1000), 0, "and never past it");
    }

    #[test]
    fn growth_stops_when_the_reserve_is_all_that_is_left() {
        // available falls as the cache grows: growth must stop with the reserve still free (10 here), never below it.
        let mut p = HostExpertPolicy::test(2000, 3000, 10, 80);
        let mut granted = 0;
        loop {
            let step = p.grant(10, 1000 - granted);
            if step == 0 {
                break;
            }
            granted += step;
        }
        assert_eq!(granted, 990, "grew until only the 10-byte reserve was left");
    }

    #[test]
    fn the_warmup_stays_at_the_soft_ceiling() {
        let mut p = HostExpertPolicy::test(10, 75, 0, 80);
        p.set_counts(0, 100);
        assert_eq!(p.grant(10, 100), 10);
        assert_eq!(p.grant(10, 100), 0, "under the warmup even with a low rate");
    }

    #[test]
    fn a_released_chunk_returns_to_the_budget() {
        let mut p = HostExpertPolicy::test(40, 75, 0, 80);
        assert_eq!(p.grant(30, 100), 30);
        assert_eq!(p.grant(30, 100), 10, "granted reaches the soft ceiling");
        p.release(20);
        assert_eq!(p.grant(30, 100), 20, "the released bytes are usable again");
    }

    #[test]
    fn release_never_underflows() {
        let mut p = HostExpertPolicy::test(40, 75, 0, 80);
        p.release(1_000);
        assert_eq!(p.grant(30, 100), 30, "granted stays at zero, not wrapped");
    }

    #[test]
    fn the_relief_is_the_shortfall_below_the_reserve() {
        let p = HostExpertPolicy::test(40, 75, 30, 80);
        assert_eq!(p.relief(40), 0, "above the reserve: nothing to free");
        assert_eq!(p.relief(30), 0, "exactly at the reserve");
        assert_eq!(p.relief(10), 20, "10 available against a 30 reserve");
        assert_eq!(p.relief(0), 30);
    }

    #[test]
    fn the_off_policy_never_frees() {
        let p = HostExpertPolicy::off();
        assert_eq!(p.relief(0), 0);
    }

    /// One chunk's `(first slot, slots, bytes)` in the shrink plan.
    type PlanChunk = (usize, usize, u64);

    /// Six chunks of two slots (twelve live slots, so the eight-slot floor leaves two chunks of headroom).
    fn plan_six() -> ([PlanChunk; 6], [Option<usize>; 12]) {
        let plan = [
            (0, 2, 100),
            (2, 2, 100),
            (4, 2, 100),
            (6, 2, 100),
            (8, 2, 100),
            (10, 2, 100),
        ];
        let slots = std::array::from_fn(Some);
        (plan, slots)
    }

    // covers S19-R171
    #[test]
    fn a_miss_never_evicts_an_expert_the_layer_keeps() {
        use std::collections::VecDeque;
        // slots 0..4 hold experts 10..14; slot 4 is not allocated
        let addr = [1usize, 1, 1, 1, 0];
        let expert = [Some(10usize), Some(11), Some(12), Some(13), None];
        let last = [5u64, 1, 9, 3, 0];
        // the queue has a stale duplicate of slot 0 at the front (touched twice), the dead slot 4, then the rest
        let mut lru: VecDeque<usize> = [0, 4, 1, 0, 3, 2].into_iter().collect();
        // experts 10 and 11 are the running layer's: slot 0 and 1 must survive
        let mask = |ids: &[usize]| {
            let mut m = vec![false; 16];
            for &i in ids {
                m[i] = true;
            }
            m
        };
        let v = super::pick_victim(&mut lru, &addr, &expert, &last, &mask(&[10, 11]));
        assert_eq!(v, Some(3), "the least recent slot outside the keep set");
        // the kept entries are back at the front, in order, so they keep their place
        assert_eq!(lru.iter().copied().collect::<Vec<_>>(), [0, 1, 0, 2]);
        // an empty queue falls back to a scan for the least recent slot outside the keep set
        let mut empty = VecDeque::new();
        assert_eq!(
            super::pick_victim(&mut empty, &addr, &expert, &last, &mask(&[13])),
            Some(1)
        );
        // nothing outside the keep set: no victim
        let mut q: VecDeque<usize> = [0, 1].into_iter().collect();
        assert_eq!(
            super::pick_victim(&mut q, &addr, &expert, &last, &mask(&[10, 11, 12, 13])),
            None
        );
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn the_drop_plan_frees_newest_chunks_until_the_need_is_met() {
        let (plan, slots) = plan_six();
        assert!(drop_plan(&plan, &slots, &[], 0).is_empty());
        assert_eq!(drop_plan(&plan, &slots, &[], 100), vec![5]);
        assert_eq!(
            drop_plan(&plan, &slots, &[], 150),
            vec![4, 5],
            "two newest, ascending so the caller can remove back to front"
        );
        assert_eq!(
            drop_plan(&plan, &slots, &[], 1_000),
            vec![4, 5],
            "never below the floor of a live chunk"
        );
    }

    #[test]
    fn the_drop_plan_never_evicts_a_kept_expert() {
        let (plan, slots) = plan_six();
        assert_eq!(
            drop_plan(&plan, &slots, &[10], 150),
            vec![3, 4],
            "the newest chunk holds a kept expert; the two below it cover the need"
        );
        assert!(
            drop_plan(&plan, &slots, &(0..12).collect::<Vec<_>>(), 1_000).is_empty(),
            "a fully kept cache frees nothing"
        );
    }

    #[test]
    fn the_drop_plan_keeps_a_floor_of_live_slots() {
        let (plan, slots) = plan_six();
        // A keep set larger than one chunk raises the floor to its own size: three kept experts, three live slots
        // minimum, so both chunks that hold none of them can still go.
        assert_eq!(drop_plan(&plan, &slots, &[0, 2, 4], 1_000), vec![4, 5]);
        // A cache already at the floor frees nothing, so the request degrades to SSD reads instead of failing.
        let one = [(0, 2, 100)];
        let two = [Some(0), Some(1)];
        assert!(drop_plan(&one, &two, &[], 1_000).is_empty());
    }

    #[test]
    fn the_drop_plan_ignores_dead_slots() {
        let (plan, _) = plan_six();
        // Slots 0-3 are dead (their chunk was dropped earlier), so the cache holds eight live slots: at the floor.
        let slots: [Option<usize>; 12] = std::array::from_fn(|s| (s >= 4).then_some(s));
        assert_eq!(
            drop_plan(&plan, &slots, &[4], 100),
            vec![1],
            "two dead chunks go even though the live slots are at the floor"
        );
    }
}
