//! Expert profile files, placement planning and residency tables (spec S08-R001, S08-R011, S08-R012, S08-R015).
//!
//! [`ResidencyTable`] holds `(layer, expert) -> slot` snapshots (R012, table semantics only: no slot memory).
//! [`replan_after_alloc_failure`] is the pure part of R015 (the GPU allocation itself is not modelled).
//!
//! Where an expert lives never changes what is computed, so planning is a pure function of a budget, a ranking and
//! the sizes of the experts: testable without a GPU.

use std::sync::{Arc, PoisonError, RwLock};

/// `STRP` profile: experts ranked hottest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile {
    /// Layers of the model.
    pub n_layers: u32,
    /// Experts per layer.
    pub n_expert: u32,
    /// Slots the profile was built for (informative; the plan uses the budget instead).
    pub slots: u32,
    /// `(layer, expert)` by descending frequency.
    pub ranked: Vec<(u16, u16)>,
}

/// Why a profile cannot be used.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ProfileError {
    /// Not an `STRP` file.
    #[error("not an expert profile (bad magic)")]
    Magic,
    /// A version this reader does not know.
    #[error("expert profile version {0} is not supported (expected 1)")]
    Version(u32),
    /// The size does not match the header.
    #[error("expert profile has {found} bytes but its header says {expected}")]
    Length {
        /// Bytes the header implies.
        expected: u64,
        /// Bytes present.
        found: usize,
    },
    /// The dimensions cannot describe a model.
    #[error("expert profile dimensions are invalid: {0}")]
    Dims(String),
    /// An entry names an expert outside the model, or names one twice.
    #[error("expert profile entry {index} is invalid: {why}")]
    Entry {
        /// Position in the ranking.
        index: usize,
        /// What is wrong.
        why: &'static str,
    },
    /// The rank table disagrees with the ranking.
    #[error(
        "expert profile rank table disagrees with the ranking at layer {layer}, expert {expert}"
    )]
    Table {
        /// Layer.
        layer: usize,
        /// Expert.
        expert: usize,
    },
}

const MAGIC: &[u8; 4] = b"STRP";

/// The little-endian `u32` at `at`, or 0 past the end (every caller has checked the length it reads within).
fn u32_at(b: &[u8], at: usize) -> u32 {
    b.get(at..)
        .and_then(|s| s.first_chunk::<4>())
        .map_or(0, |a| u32::from_le_bytes(*a))
}

impl Profile {
    /// Parses and validates a profile file.
    ///
    /// # Errors
    /// [`ProfileError`] for anything wrong; nothing is guessed.
    pub fn from_bytes(b: &[u8]) -> Result<Self, ProfileError> {
        if b.len() < 24 || b.get(..4) != Some(MAGIC.as_slice()) {
            return Err(ProfileError::Magic);
        }
        let version = u32_at(b, 4);
        if version != 1 {
            return Err(ProfileError::Version(version));
        }
        let (n_layers, n_expert, slots, n_ranked) =
            (u32_at(b, 8), u32_at(b, 12), u32_at(b, 16), u32_at(b, 20));
        if n_layers == 0 || n_expert == 0 || n_layers > 65_535 || n_expert > 65_535 {
            return Err(ProfileError::Dims(format!(
                "{n_layers} layers x {n_expert} experts"
            )));
        }
        let pairs = u64::from(n_layers) * u64::from(n_expert);
        if u64::from(n_ranked) > pairs {
            return Err(ProfileError::Dims(format!(
                "{n_ranked} ranked of only {pairs} experts"
            )));
        }
        let expected = 24 + u64::from(n_ranked) * 4 + pairs * 4;
        if b.len() as u64 != expected {
            return Err(ProfileError::Length {
                expected,
                found: b.len(),
            });
        }
        let ranked_end = 24 + n_ranked as usize * 4;
        let mut ranked = Vec::with_capacity(n_ranked as usize);
        let mut seen = vec![false; pairs as usize];
        for (i, c) in b[24..ranked_end].as_chunks::<4>().0.iter().enumerate() {
            let (l, e) = (
                u16::from_le_bytes([c[0], c[1]]),
                u16::from_le_bytes([c[2], c[3]]),
            );
            if u32::from(l) >= n_layers || u32::from(e) >= n_expert {
                return Err(ProfileError::Entry {
                    index: i,
                    why: "outside the model",
                });
            }
            let at = l as usize * n_expert as usize + e as usize;
            if std::mem::replace(&mut seen[at], true) {
                return Err(ProfileError::Entry {
                    index: i,
                    why: "listed twice",
                });
            }
            ranked.push((l, e));
        }
        let mut rank = vec![-1i32; pairs as usize];
        for (r, &(l, e)) in ranked.iter().enumerate() {
            rank[l as usize * n_expert as usize + e as usize] = r as i32;
        }
        for (at, c) in b[ranked_end..].as_chunks::<4>().0.iter().enumerate() {
            if i32::from_le_bytes(*c) != rank[at] {
                return Err(ProfileError::Table {
                    layer: at / n_expert as usize,
                    expert: at % n_expert as usize,
                });
            }
        }
        let profile = Self {
            n_layers,
            n_expert,
            slots,
            ranked,
        };
        Ok(profile)
    }

    /// The file bytes (ranking, then the rank table, `-1` for experts never ranked).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for v in [
            1,
            self.n_layers,
            self.n_expert,
            self.slots,
            self.ranked.len() as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &(l, e) in &self.ranked {
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&e.to_le_bytes());
        }
        let mut table = vec![-1i32; self.n_layers as usize * self.n_expert as usize];
        for (r, &(l, e)) in self.ranked.iter().enumerate() {
            table[l as usize * self.n_expert as usize + e as usize] = r as i32;
        }
        for t in table {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    /// Ranks every expert by how often it was routed (`counts[layer * n_expert + expert]`); ties go to the lower
    /// layer, then the lower expert, so the result is deterministic. Experts never routed are left out.
    ///
    /// # Panics
    /// If `counts` does not have `n_layers * n_expert` entries.
    #[must_use]
    pub fn from_counts(n_layers: u32, n_expert: u32, slots: u32, counts: &[u64]) -> Self {
        assert_eq!(
            counts.len(),
            n_layers as usize * n_expert as usize,
            "one count per expert"
        );
        let mut idx: Vec<usize> = (0..counts.len()).filter(|&i| counts[i] > 0).collect();
        idx.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
        let ranked = idx
            .into_iter()
            .map(|i| {
                (
                    (i / n_expert as usize) as u16,
                    (i % n_expert as usize) as u16,
                )
            })
            .collect();
        Self {
            n_layers,
            n_expert,
            slots,
            ranked,
        }
    }

    /// The placement ranking of learned traffic over a base profile (upstream's `--expert-profile-save`, which keeps
    /// what the adaptive tier learned across restarts): each expert scores its share of the learned `counts` plus
    /// `weight` times a prior from the base ranking, the share the learned data gives to the same rank (so both terms
    /// are on one scale and `weight` 1 trusts the base as much as the counts). Every expert of `self` or `counts` is
    /// ranked; ties keep the base order, then go to the lower layer and expert. Without any count it is `self`'s ranking.
    ///
    /// Measured offline on four days of real routing (`research/upstream-speed-gap.md`): `weight` 0.5
    /// ranked the experts of a later session better than the pack profile on 3 of 4 sessions and no worse than 5
    /// points on the fourth.
    ///
    /// # Panics
    /// If `counts` does not have `n_layers * n_expert` entries.
    #[must_use]
    pub fn blend(&self, counts: &[u64], weight: f64) -> Self {
        let pairs = self.n_layers as usize * self.n_expert as usize;
        assert_eq!(counts.len(), pairs, "one count per expert");
        let total: u64 = counts.iter().sum();
        if total == 0 {
            return self.clone();
        }
        let share: Vec<f64> = counts.iter().map(|&c| c as f64 / total as f64).collect();
        let mut shape = share.clone();
        shape.sort_by(|a, b| b.total_cmp(a));
        let mut score = share;
        let mut base_rank = vec![usize::MAX; pairs];
        let n = self.n_expert as usize;
        for (r, &(l, e)) in self.ranked.iter().enumerate() {
            let i = l as usize * n + e as usize;
            score[i] += weight * shape[r];
            base_rank[i] = r;
        }
        // ranked: every counted or base-ranked expert; equal scores (the uncounted tail) keep the base order
        let mut idx: Vec<usize> = (0..pairs)
            .filter(|&i| score[i] > 0.0 || base_rank[i] != usize::MAX)
            .collect();
        idx.sort_by(|&a, &b| {
            score[b]
                .total_cmp(&score[a])
                .then(base_rank[a].cmp(&base_rank[b]))
                .then(a.cmp(&b))
        });
        Self {
            n_layers: self.n_layers,
            n_expert: self.n_expert,
            slots: self.slots,
            ranked: idx
                .into_iter()
                .map(|i| ((i / n) as u16, (i % n) as u16))
                .collect(),
        }
    }
}

/// Magic of a learned route-counts file (`<device.expert_profile_save>.counts`).
const COUNTS_MAGIC: &[u8; 4] = b"STRC";

/// A learned route-counts file: `STRC`, `u32` version 1, `u32 n_layers`, `u32 n_expert`, then one `u64` count per
/// `(layer, expert)`, layer-major, all little endian. The profile file keeps only ranks; this keeps the counts, so a
/// restart can go on adding to them.
#[must_use]
pub fn counts_to_bytes(n_layers: u32, n_expert: u32, counts: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + counts.len() * 8);
    out.extend_from_slice(COUNTS_MAGIC);
    for v in [1u32, n_layers, n_expert] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for c in counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

/// Reads a learned route-counts file (see [`counts_to_bytes`]): `(n_layers, n_expert, counts)`.
///
/// # Errors
/// [`ProfileError`] for a bad magic, version, dimensions or length.
pub fn counts_from_bytes(b: &[u8]) -> Result<(u32, u32, Vec<u64>), ProfileError> {
    if b.len() < 16 || b.get(..4) != Some(COUNTS_MAGIC.as_slice()) {
        return Err(ProfileError::Magic);
    }
    let version = u32_at(b, 4);
    if version != 1 {
        return Err(ProfileError::Version(version));
    }
    let (n_layers, n_expert) = (u32_at(b, 8), u32_at(b, 12));
    if n_layers == 0 || n_expert == 0 || n_layers > 65_535 || n_expert > 65_535 {
        return Err(ProfileError::Dims(format!(
            "{n_layers} layers x {n_expert} experts"
        )));
    }
    let expected = 16 + u64::from(n_layers) * u64::from(n_expert) * 8;
    if b.len() as u64 != expected {
        return Err(ProfileError::Length {
            expected,
            found: b.len(),
        });
    }
    let counts = b[16..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    Ok((n_layers, n_expert, counts))
}

/// Writes `bytes` to `path` atomically (S08-R013): a temporary file in the same directory is created exclusively,
/// written and fsynced, then renamed over `path`. A failure or a kill before the rename leaves the old file as it was
/// (at most a stray `.tmp` beside it); the rename replaces an existing file.
///
/// # Errors
/// I/O errors. The temporary file is removed when it was created and the write failed.
pub fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => std::path::Path::new("."),
    };
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let tmp = dir.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    // `create_new`: an existing entry at the temporary name is an error, never written through
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let res = f
        .write_all(bytes)
        .and_then(|()| f.sync_all())
        .and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// The result of [`plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// Experts to keep in fast memory, hottest first.
    pub resident: Vec<(u16, u16)>,
    /// Bytes they occupy.
    pub resident_bytes: u64,
    /// Bytes of every expert of the model (what host memory must hold, or page in).
    pub host_bytes: u64,
    /// Share of routed experts the resident set serves, when routing counts were given.
    pub expected_hit_rate: Option<f64>,
    /// Host memory is enough for all experts.
    pub fits_host: bool,
}

/// Chooses which experts to keep in fast memory (spec S08-R011): the longest prefix of the profile's ranking whose
/// experts fit in `free_bytes`. Deterministic, monotone in the budget (a bigger budget keeps a superset), and never
/// over budget. `expert_bytes(layer)` is the size of one expert of that layer; `counts` (same layout as
/// [`Profile::from_counts`]) enables the hit-rate estimate.
#[must_use]
pub fn plan(
    free_bytes: u64,
    host_ram_bytes: u64,
    profile: &Profile,
    expert_bytes: &dyn Fn(u16) -> u64,
    counts: Option<&[u64]>,
) -> Placement {
    let mut resident = Vec::new();
    let mut used = 0u64;
    for &(l, e) in &profile.ranked {
        let need = expert_bytes(l);
        if used.saturating_add(need) > free_bytes {
            break;
        }
        used += need;
        resident.push((l, e));
    }
    placement_of(
        resident,
        used,
        host_ram_bytes,
        profile,
        expert_bytes,
        counts,
    )
}

/// Builds the [`Placement`] summary for a chosen resident set (shared by [`plan`] and
/// [`replan_after_alloc_failure`], so both report bytes and hit rates the same way).
fn placement_of(
    resident: Vec<(u16, u16)>,
    used: u64,
    host_ram_bytes: u64,
    profile: &Profile,
    expert_bytes: &dyn Fn(u16) -> u64,
    counts: Option<&[u64]>,
) -> Placement {
    let host_bytes = (0..profile.n_layers)
        .map(|l| expert_bytes(l as u16).saturating_mul(u64::from(profile.n_expert)))
        .sum();
    let expected_hit_rate = counts.and_then(|c| {
        // a caller-built table must cover one count per (layer, expert) cell; indexing a shorter one panicked
        if c.len() < profile.n_layers as usize * profile.n_expert as usize {
            return None;
        }
        let total: u64 = c.iter().sum();
        (total > 0).then(|| {
            let hit: u64 = resident
                .iter()
                .map(|&(l, e)| c[l as usize * profile.n_expert as usize + e as usize])
                .sum();
            hit as f64 / total as f64
        })
    });
    Placement {
        resident,
        resident_bytes: used,
        host_bytes,
        expected_hit_rate,
        fits_host: host_bytes <= host_ram_bytes,
    }
}

/// Replans after a fast-memory allocation failure (spec S08-R015, the pure part): the request for `failed_slots`
/// experts is halved (rounding down), so the new resident set is the ranking's prefix of `failed_slots / 2` experts,
/// capped at the ranking's length. Never panics; `failed_slots <= 1` yields all-host (no resident experts). Bytes and
/// hit rate are recomputed from `expert_bytes` and `counts`, as [`plan`] does. The caller logs the failure.
#[must_use]
pub fn replan_after_alloc_failure(
    profile: &Profile,
    failed_slots: usize,
    host_ram_bytes: u64,
    expert_bytes: &dyn Fn(u16) -> u64,
    counts: Option<&[u64]>,
) -> Placement {
    let keep = (failed_slots / 2).min(profile.ranked.len());
    let resident = profile.ranked[..keep].to_vec();
    let used = resident
        .iter()
        .fold(0u64, |acc, &(l, _)| acc.saturating_add(expert_bytes(l)));
    placement_of(
        resident,
        used,
        host_ram_bytes,
        profile,
        expert_bytes,
        counts,
    )
}

/// The swaps of one pass (ADR 0021 D6): per layer, at most `max_swaps` times, the hottest non-resident expert trades
/// places with the coldest resident one, and only when the hot count is strictly greater. Returns `(layer, hot, cold)`
/// in the order they are made; a later swap of the same pass sees the earlier ones.
///
/// `counts` and `resident` are layer-major, `n_expert` per layer (the layout of [`Profile::from_counts`] and of the HIP
/// placement's route counts). Ties go to the lowest expert id on both sides. This differs from the wgpu rule
/// (`strata-gpu`'s `adapt_expert_tier`, which picks with `max_by_key`/`min_by_key` over its own resident list); the
/// strict comparison is the same, so a tie never swaps there either. A layer with no residents or no non-residents
/// gives no swap, so layers off the device are harmless.
///
/// Churn is bounded by the strict rule: an expert that leaves in a pass cannot re-enter it (the coldest resident only
/// rises as swaps are made), so no expert enters twice or leaves twice in one call.
///
/// # Panics
/// If `n_expert` is zero, or the slices do not have the same length, a whole number of layers.
#[must_use]
pub fn plan_swaps(
    counts: &[u64],
    resident: &[bool],
    n_expert: usize,
    max_swaps: usize,
) -> Vec<(usize, usize, usize)> {
    assert!(
        n_expert > 0 && counts.len() == resident.len() && counts.len().is_multiple_of(n_expert),
        "one count and one residency flag per expert of whole layers"
    );
    let mut swaps = Vec::new();
    for (layer, (c, r)) in counts
        .chunks(n_expert)
        .zip(resident.chunks(n_expert))
        .enumerate()
    {
        let mut res = r.to_vec();
        for _ in 0..max_swaps {
            let hot = pick(n_expert, |e| !res[e], |e| c[e], true);
            let cold = pick(n_expert, |e| res[e], |e| c[e], false);
            let (Some(hot), Some(cold)) = (hot, cold) else {
                break;
            };
            if c[hot] <= c[cold] {
                // the hottest outside is no hotter than the coldest inside, and that does not change within a layer
                break;
            }
            res[hot] = true;
            res[cold] = false;
            swaps.push((layer, hot, cold));
        }
    }
    swaps
}

/// The expert of `pool` with the highest (`hottest`) or lowest count; the lowest id on a tie.
fn pick(
    n_expert: usize,
    pool: impl Fn(usize) -> bool,
    count: impl Fn(usize) -> u64,
    hottest: bool,
) -> Option<usize> {
    let mut best: Option<(usize, u64)> = None;
    for e in (0..n_expert).filter(|&e| pool(e)) {
        let v = count(e);
        best = match best {
            Some((_, bv)) if (hottest && v <= bv) || (!hottest && v >= bv) => best,
            _ => Some((e, v)),
        };
    }
    best.map(|(e, _)| e)
}

/// Sentinel for "not resident" in a residency table, as in upstream's `kNotResident` (spec S08-R012).
pub const NOT_RESIDENT: i32 = -1;

/// Immutable `(layer, expert) -> slot | NOT_RESIDENT` map (spec S08-R012). Built whole, then published through a
/// [`ResidencyTable`]; it never changes after construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyMap {
    n_layers: u32,
    n_expert: u32,
    slots: Vec<i32>,
}

impl ResidencyMap {
    /// A map in which no expert is resident.
    #[must_use]
    pub fn new(n_layers: u32, n_expert: u32) -> Self {
        Self {
            n_layers,
            n_expert,
            slots: vec![NOT_RESIDENT; n_layers as usize * n_expert as usize],
        }
    }

    /// A map in which `resident[i]` lives in slot `i` (the plan's order: hottest first).
    ///
    /// # Errors
    /// [`ProfileError::Entry`] when an expert lies outside the model or is listed twice.
    pub fn from_resident(
        n_layers: u32,
        n_expert: u32,
        resident: &[(u16, u16)],
    ) -> Result<Self, ProfileError> {
        let mut map = Self::new(n_layers, n_expert);
        for (index, &(l, e)) in resident.iter().enumerate() {
            if u32::from(l) >= n_layers || u32::from(e) >= n_expert {
                return Err(ProfileError::Entry {
                    index,
                    why: "outside the model",
                });
            }
            let at = l as usize * n_expert as usize + e as usize;
            if map.slots[at] != NOT_RESIDENT {
                return Err(ProfileError::Entry {
                    index,
                    why: "listed twice",
                });
            }
            map.slots[at] = index as i32;
        }
        Ok(map)
    }

    /// Slot of an expert, or [`NOT_RESIDENT`]. Out-of-range experts are not resident.
    #[must_use]
    pub fn slot(&self, layer: u16, expert: u16) -> i32 {
        if u32::from(layer) >= self.n_layers || u32::from(expert) >= self.n_expert {
            return NOT_RESIDENT;
        }
        self.slots[layer as usize * self.n_expert as usize + expert as usize]
    }
}

/// Shared residency table whose readers see one whole [`ResidencyMap`] at a time (spec S08-R012).
///
/// A reader calls [`snapshot`](Self::snapshot) once per compute pass and uses that `Arc` for the whole pass; a writer
/// calls [`publish`](Self::publish) with a complete new map. Because a published map is never edited, no reader can
/// observe a mix of old and new entries. Std only: an `RwLock` guards the `Arc` pointer, not the map. A poisoned lock
/// is recovered, since the stored pointer is always a complete map.
#[derive(Debug)]
pub struct ResidencyTable {
    current: RwLock<Arc<ResidencyMap>>,
}

impl ResidencyTable {
    /// A table starting with `initial`.
    #[must_use]
    pub fn new(initial: ResidencyMap) -> Self {
        Self {
            current: RwLock::new(Arc::new(initial)),
        }
    }

    /// The map current at the time of the call. It stays unchanged however often the table is published afterwards.
    #[must_use]
    pub fn snapshot(&self) -> Arc<ResidencyMap> {
        let guard = self.current.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(&guard)
    }

    /// Replaces the whole map. Snapshots taken earlier keep the old map; the previous map is returned so the caller
    /// can drop it when the last reader is done.
    pub fn publish(&self, map: ResidencyMap) -> Arc<ResidencyMap> {
        let mut guard = self.current.write().unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *guard, Arc::new(map))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn a_blend_without_counts_is_the_base_and_counts_lead_otherwise() {
        // 1 layer x 4 experts; the base ranks 3, 2, 1 (expert 0 unranked)
        let base = Profile::from_counts(1, 4, 0, &[0, 1, 2, 3]);
        assert_eq!(base.blend(&[0; 4], 0.5), base, "no counts: the base");
        // all the traffic on expert 0: with a small weight it leads, and the base order follows
        let b = base.blend(&[100, 0, 0, 0], 0.5);
        assert_eq!(b.ranked, vec![(0, 0), (0, 3), (0, 2), (0, 1)]);
        // with a large weight the base's top expert keeps the lead (score 0 + 10 * 1.0 against 1.0)
        let b = base.blend(&[100, 0, 0, 0], 10.0);
        assert_eq!(b.ranked[0], (0, 3));
        // an expert neither counted nor in the base stays unranked
        let base = Profile::from_counts(1, 4, 0, &[0, 0, 2, 3]);
        let b = base.blend(&[0, 5, 0, 0], 0.5);
        assert_eq!(b.ranked.len(), 3);
        assert!(!b.ranked.contains(&(0, 0)));
    }

    #[test]
    fn route_counts_round_trip_and_bad_files_are_refused() {
        let counts = vec![0, 7, u64::MAX, 3, 1, 2];
        let b = counts_to_bytes(2, 3, &counts);
        assert_eq!(counts_from_bytes(&b).expect("round trip"), (2, 3, counts));
        assert!(matches!(
            counts_from_bytes(b"STRP\x01\0\0\0"),
            Err(ProfileError::Magic)
        ));
        let mut v2 = b.clone();
        v2[4] = 2;
        assert!(matches!(
            counts_from_bytes(&v2),
            Err(ProfileError::Version(2))
        ));
        assert!(matches!(
            counts_from_bytes(&b[..b.len() - 1]),
            Err(ProfileError::Length { .. })
        ));
        let zero = counts_to_bytes(0, 3, &[]);
        assert!(matches!(
            counts_from_bytes(&zero),
            Err(ProfileError::Dims(_))
        ));
    }

    /// A fresh directory under the system temp dir, removed on drop (the engine crate has no `tempfile`).
    struct Scratch(std::path::PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!(
                "strata-expert-plan-{tag}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            // a read-only test directory is made writable again before it is removed
            let _ = std::fs::set_permissions(&self.0, {
                use std::os::unix::fs::PermissionsExt;
                std::fs::Permissions::from_mode(0o755)
            });
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn only_entries(dir: &std::path::Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    // covers S08-R013
    /// An existing profile is replaced by the complete new bytes, and no temporary file is left beside it.
    #[test]
    fn write_atomic_replaces_an_existing_profile_and_leaves_no_temp_file() {
        let scratch = Scratch::new("replace");
        let dir = scratch.0.as_path();
        let path = dir.join("learned.bin");
        std::fs::write(&path, b"old profile").unwrap();
        write_atomic(&path, b"new profile bytes").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new profile bytes");
        assert_eq!(only_entries(dir), vec!["learned.bin".to_owned()]);
    }

    // covers S08-R013
    /// A write that cannot create its temporary file fails and leaves the old profile byte-for-byte. Files in a
    /// read-only directory stay writable, so a direct write to the target would replace it: this test then fails.
    /// Root ignores the permission, so the test is skipped there.
    #[cfg(unix)]
    #[test]
    fn a_failed_write_leaves_the_old_profile_intact() {
        use std::os::unix::fs::PermissionsExt;
        let scratch = Scratch::new("readonly");
        let dir = scratch.0.as_path();
        let path = dir.join("learned.bin");
        std::fs::write(&path, b"old profile").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::File::create(dir.join("probe")).is_ok() {
            eprintln!(
                "SKIP a_failed_write_leaves_the_old_profile_intact: the directory is writable (root?)"
            );
            return;
        }
        assert!(write_atomic(&path, b"new profile bytes").is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"old profile");
    }

    // covers S08-R013 (ADR 0021 D6)
    /// Literal expected swaps, worked by hand: layer 0 swaps once and then stops (the hottest outside, 4, is no hotter
    /// than the coldest inside, 4); layer 1 is flat (no swap); layer 2 makes two swaps, the second evicting the expert
    /// the first one brought in.
    #[test]
    fn plan_swaps_worked_example() {
        let counts = [
            1, 9, 4, 4, // layer 0: resident 0 and 2
            0, 0, 0, 0, // layer 1: flat
            5, 2, 7, 1, // layer 2: resident 1 and 3
        ];
        let resident = [
            true, false, true, false, //
            true, true, false, false, //
            false, true, false, true,
        ];
        assert_eq!(
            plan_swaps(&counts, &resident, 4, 8),
            vec![(0, 1, 0), (2, 2, 3), (2, 0, 1)]
        );
        assert_eq!(
            plan_swaps(&counts, &resident, 4, 1),
            vec![(0, 1, 0), (2, 2, 3)],
            "a bound of one per layer"
        );
        assert_eq!(plan_swaps(&counts, &resident, 4, 0), Vec::new());
    }

    /// A tie never swaps (the rule is strict), whatever the bound: flat counts, and a hot expert no hotter than the cold.
    #[test]
    fn plan_swaps_never_swaps_on_a_tie() {
        let flat = [3u64; 8];
        let resident = [true, false, true, false, true, false, true, false];
        assert_eq!(plan_swaps(&flat, &resident, 8, 4), Vec::new());
        // the one resident (expert 0, count 5) and the hottest outside (expert 1, count 5): a tie, no swap
        assert_eq!(
            plan_swaps(&[5, 5, 1, 0], &[true, false, false, false], 4, 4),
            Vec::new()
        );
        // one more and it swaps: the same resident at 4 against the outside 5
        assert_eq!(
            plan_swaps(&[4, 5, 1, 0], &[true, false, false, false], 4, 4),
            vec![(0, 1, 0)]
        );
    }

    /// No more than `max_swaps` swaps per layer, however many experts are hotter; a layer with no residents or no
    /// outside experts is skipped without touching the others.
    #[test]
    fn plan_swaps_is_bounded_per_layer() {
        // layer 0: residents 0..4 (count 1), outside 4..8 (count 9): four swaps possible
        // layer 1: no residents at all; layer 2: all resident
        let mut counts = vec![1u64; 4];
        counts.extend([9u64; 4]);
        counts.extend([7u64; 8]);
        counts.extend([3u64; 8]);
        let mut resident = vec![true; 4];
        resident.extend([false; 4]);
        resident.extend([false; 8]);
        resident.extend([true; 8]);
        let at = |bound: usize| plan_swaps(&counts, &resident, 8, bound);
        assert_eq!(at(1).len(), 1);
        assert_eq!(at(2).len(), 2);
        assert_eq!(at(3).len(), 3);
        assert_eq!(at(8).len(), 4, "only four outside experts exist in layer 0");
        assert!(
            at(8).iter().all(|&(l, _, _)| l == 0),
            "layers 1 and 2 never swap"
        );
        assert_eq!(at(8), vec![(0, 4, 0), (0, 5, 1), (0, 6, 2), (0, 7, 3)]);
    }

    /// With no residents or no outside experts, nothing is swapped.
    #[test]
    fn plan_swaps_none_or_all_resident_gives_nothing() {
        let counts = [1u64, 9, 4, 4];
        assert_eq!(plan_swaps(&counts, &[false; 4], 4, 4), Vec::new());
        assert_eq!(plan_swaps(&counts, &[true; 4], 4, 4), Vec::new());
    }

    /// The properties of the rule over seeded random cases: the resident mass rises strictly with each swap; no expert
    /// enters twice or leaves twice in one call; each layer's swaps are hot-over-cold; the bound holds; the call is
    /// deterministic; and a call on its own unbounded output finds nothing more (a fixed point).
    #[test]
    fn plan_swaps_properties_hold_over_seeded_cases() {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % n
        };
        for case in 0..400u64 {
            let n_layer = 1 + next(3) as usize;
            let n_expert = 2 + next(8) as usize;
            let max = next(5) as usize;
            // small counts, so ties are common
            let counts: Vec<u64> = (0..n_layer * n_expert).map(|_| next(6)).collect();
            let resident: Vec<bool> = (0..n_layer * n_expert).map(|_| next(2) == 0).collect();
            let swaps = plan_swaps(&counts, &resident, n_expert, max);
            assert_eq!(
                swaps,
                plan_swaps(&counts, &resident, n_expert, max),
                "case {case}: deterministic"
            );
            // apply them, checking the mass and the per-layer invariants on the way
            let mut after = resident.clone();
            for layer in 0..n_layer {
                let mine: Vec<&(usize, usize, usize)> =
                    swaps.iter().filter(|s| s.0 == layer).collect();
                assert!(mine.len() <= max, "case {case}: bound");
                let mut hots = HashSet::new();
                let mut colds = HashSet::new();
                for &&(_, hot, cold) in &mine {
                    let i = layer * n_expert;
                    assert!(counts[i + hot] > counts[i + cold], "case {case}: strict");
                    assert!(
                        hots.insert(hot) && colds.insert(cold),
                        "case {case}: no expert enters or leaves twice"
                    );
                }
            }
            let mass = |r: &[bool]| -> u64 {
                r.iter()
                    .zip(&counts)
                    .filter(|(x, _)| **x)
                    .map(|(_, c)| *c)
                    .sum()
            };
            let before = mass(&resident);
            for &(layer, hot, cold) in &swaps {
                let i = layer * n_expert;
                assert!(
                    !after[i + hot] && after[i + cold],
                    "case {case}: hot is outside, cold is inside"
                );
                after[i + hot] = true;
                after[i + cold] = false;
            }
            let rises = mass(&after);
            assert!(
                rises >= before,
                "case {case}: the resident mass never falls"
            );
            if !swaps.is_empty() {
                assert!(rises > before, "case {case}: a swap raises the mass");
            }
            // the fixed point: applying an unbounded pass leaves nothing for another unbounded pass to do
            let full = plan_swaps(&counts, &resident, n_expert, n_expert + 1);
            let mut converged = resident.clone();
            for &(layer, hot, cold) in &full {
                let i = layer * n_expert;
                converged[i + hot] = true;
                converged[i + cold] = false;
            }
            let again = plan_swaps(&counts, &converged, n_expert, n_expert + 1);
            assert_eq!(
                again,
                Vec::new(),
                "case {case}: the result is a fixed point"
            );
        }
    }
}

/// Routed-expert use counters of a device backend (S23-R012, S23-R018, ADR 0018, ADR 0026 stage 2): the one type both
/// `strata-gpu` and `strata-hip` report.
///
/// A routed use is a **hit** when the experts' matrices it needs are all resident in video memory and a **miss** when
/// not (computed on the host on wgpu; read from pinned host memory over the bus on HIP, where the placement unit is the
/// layer's fused expert tensor, so any of the gate, up and down matrices on the host makes it a miss). `read_bytes` is
/// the stored bytes of the missed uses' host matrices; on HIP the bucketed prefill reads a shared block once per chunk,
/// so the real bus traffic is at most this.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertStats {
    /// Routed uses served from video memory.
    pub hits: u64,
    /// Routed uses with a matrix not resident.
    pub misses: u64,
    /// Stored bytes of the missed uses' matrices, read from host memory.
    pub read_bytes: u64,
}
