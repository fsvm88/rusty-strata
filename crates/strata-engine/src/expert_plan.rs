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

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

impl Profile {
    /// Parses and validates a profile file.
    ///
    /// # Errors
    /// [`ProfileError`] for anything wrong; nothing is guessed.
    pub fn from_bytes(b: &[u8]) -> Result<Self, ProfileError> {
        if b.len() < 24 || &b[..4] != MAGIC {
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

    /// Rank of an expert (0 = hottest), or `None` when it was never ranked.
    #[must_use]
    pub fn rank_of(&self, layer: u16, expert: u16) -> Option<usize> {
        // linear scan is fine for the rare callers; the plan walks the ranking once instead
        self.ranked.iter().position(|&p| p == (layer, expert))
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
