//! Per-expert placement on the HIP backend (ADR 0021 stage 2, spec S08-R011/R016): the experts of each device layer are
//! placed one by one, from a learned profile, instead of whole fused tensors in load order.
//!
//! The pieces, all decided at load:
//! - the planner ([`strata_engine::expert_plan::plan`]) keeps the longest prefix of the profile's ranking (restricted to
//!   the device layers) whose padded slot bytes fit the expert budget (D5, D7);
//! - each device layer's resident experts are packed, in rank order, into device **segments** of `K_l` slots, one
//!   allocation per matrix (gate, up, down), so the allocated bytes equal the planner's bytes (D5);
//! - every expert of a device layer keeps a pinned **home** row (the whole fused tensor, read-only, D4);
//! - the routed kernels read each expert's address from a device table (ADR 0021 stage 1): a slot, or the home row.
//!
//! Numerics do not depend on placement (D8): the kernels read the same bytes from another address. The routed-use
//! counts are the device's, read per request, and the hit and miss counts are derived from them and the placement
//! (D9, [`Account`]).
//!
//! Synthetic evidence only so far (see ADR 0021, "Stage 2 built"). The padding, the segment arithmetic and the planner
//! wiring below are pure functions, unit-tested without a device.
#![allow(
    clippy::expect_used,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use std::borrow::Cow;
use std::sync::Mutex;

use strata_engine::expert_plan::{self, Profile};
use strata_gguf::{Dims, GgufError, GgufSet};

use crate::mat::Mat;
use crate::{Buffer, ExpertStats, Hip, HipError, RouteCounts};

/// The segment size of the per-expert placement by default (S08-R016, ADR 0021 Q9).
pub const DEFAULT_SEGMENT_BYTES: u64 = 512 << 20;

/// The smallest segment the spec allows (S08-R016). Only the synthetic tests go below it (`Hip::set_expert_segment_bytes`).
pub const MIN_SEGMENT_BYTES: u64 = 64 << 20;

/// Slot bases are aligned to this (ADR 0021 D5): a slot's stride is its per-expert bytes rounded up to it.
pub const SLOT_ALIGN: usize = 256;

/// The stride of one expert's matrix in a device slot: its bytes rounded up to [`SLOT_ALIGN`].
#[must_use]
pub fn padded_stride(per_expert: usize) -> usize {
    per_expert.next_multiple_of(SLOT_ALIGN)
}

/// Slots per segment of a layer (D5): `max(1, floor(segment_bytes / slot_bytes))`.
#[must_use]
pub fn slots_per_segment(segment_bytes: u64, slot_bytes: u64) -> usize {
    (segment_bytes / slot_bytes.max(1)).max(1) as usize
}

/// The slot count of each segment for `slots` slots packed `per_segment` to a segment: all full except possibly the last
/// (D5), so the counts sum to `slots` exactly.
#[must_use]
pub fn segment_slots(slots: usize, per_segment: usize) -> Vec<usize> {
    let k = per_segment.max(1);
    (0..slots.div_ceil(k))
        .map(|s| (slots - s * k).min(k))
        .collect()
}

/// The byte geometry of one routed matrix of a layer: the stored bytes of one expert, and the padded slot stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatGeom {
    /// Stored bytes of one expert's copy (`rows * row_bytes`).
    pub per_expert: usize,
    /// The slot stride: `per_expert` rounded up to [`SLOT_ALIGN`].
    pub stride: usize,
}

impl MatGeom {
    /// The geometry of an expert of `per_expert` stored bytes.
    #[must_use]
    pub fn new(per_expert: usize) -> Self {
        Self {
            per_expert,
            stride: padded_stride(per_expert),
        }
    }
}

/// One device layer's placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    /// The gate, up and down geometry.
    pub geom: [MatGeom; 3],
    /// Per expert: its slot in this layer, or `None` (the home row serves it).
    pub slot_of: Vec<Option<usize>>,
    /// The layer's resident experts, in slot order (the plan's rank order).
    pub resident: Vec<usize>,
    /// Slots per device segment (D5).
    pub per_segment: usize,
}

impl LayerPlan {
    /// The padded bytes of one slot (the three matrices' strides): what the planner charges per resident expert.
    #[must_use]
    pub fn slot_bytes(&self) -> u64 {
        self.geom.iter().map(|g| g.stride as u64).sum()
    }
}

/// The whole model's per-expert placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Experts per layer.
    pub n_expert: usize,
    /// Indexed by global layer; `None` for a layer not on the device.
    pub layers: Vec<Option<LayerPlan>>,
    /// The resident experts, in the planner's order (hottest first), as `(layer, expert)`.
    pub resident: Vec<(u16, u16)>,
    /// The padded bytes the resident experts occupy (the planner's `resident_bytes`).
    pub resident_bytes: u64,
    /// Stored bytes of the non-resident experts (read over the bus): the bucket gate and `offloaded_expert_bytes`.
    pub offloaded: u64,
}

/// Builds the placement of `device`'s layers from `profile` within `budget` bytes of padded slots.
///
/// `geom(layer)` gives the three matrices' geometry of a device layer. `host_avail` is what the pinned homes must fit in.
///
/// # Errors
/// [`HipError::Invalid`] when the profile's dimensions differ from the model's, or the homes do not fit `host_avail`.
pub fn build(
    budget: u64,
    host_avail: u64,
    profile: &Profile,
    device: &[bool],
    n_expert: usize,
    segment_bytes: u64,
    geom: &dyn Fn(usize) -> [MatGeom; 3],
) -> Result<Plan, HipError> {
    let n_layer = device.len();
    if profile.n_layers as usize != n_layer || profile.n_expert as usize != n_expert {
        return Err(HipError::Invalid(format!(
            "expert profile is for {} layers x {} experts, the model has {n_layer} x {n_expert}",
            profile.n_layers, profile.n_expert
        )));
    }
    if profile
        .ranked
        .iter()
        .any(|&(l, e)| l as usize >= n_layer || e as usize >= n_expert)
    {
        return Err(HipError::Invalid(
            "expert profile names a layer or expert outside the model".into(),
        ));
    }
    let slot_bytes: Vec<u64> = (0..n_layer)
        .map(|l| {
            if device[l] {
                geom(l).iter().map(|g| g.stride as u64).sum()
            } else {
                0
            }
        })
        .collect();
    // only the device layers' ranking can be planned: a layer not on the device is never loaded
    let ranked: Vec<(u16, u16)> = profile
        .ranked
        .iter()
        .copied()
        .filter(|&(l, _)| device[l as usize])
        .collect();
    let filtered = Profile {
        n_layers: profile.n_layers,
        n_expert: profile.n_expert,
        slots: profile.slots,
        ranked,
    };
    let expert_bytes = |l: u16| slot_bytes[l as usize];
    let placement = expert_plan::plan(budget, host_avail, &filtered, &expert_bytes, None);
    if !placement.fits_host {
        return Err(HipError::Invalid(format!(
            "per-expert placement: the pinned homes of the device layers ({} MiB) do not fit the available host memory ({} MiB, MemAvailable); \
             ADR 0021 D4",
            placement.host_bytes >> 20,
            host_avail >> 20
        )));
    }
    let mut layers: Vec<Option<LayerPlan>> = (0..n_layer)
        .map(|l| {
            device[l].then(|| {
                let g = geom(l);
                LayerPlan {
                    geom: g,
                    slot_of: vec![None; n_expert],
                    resident: Vec::new(),
                    per_segment: slots_per_segment(segment_bytes, slot_bytes[l]),
                }
            })
        })
        .collect();
    // a layer's slots follow the plan's order (hottest first), so they are the same in all three matrices
    for &(l, e) in &placement.resident {
        let lp = layers[l as usize].as_mut().ok_or_else(|| {
            HipError::Invalid(format!("layer {l} is resident but not on the device"))
        })?;
        lp.slot_of[e as usize] = Some(lp.resident.len());
        lp.resident.push(e as usize);
    }
    let mut offloaded = 0u64;
    for lp in layers.iter().flatten() {
        let stored: u64 = lp.geom.iter().map(|g| g.per_expert as u64).sum();
        let missing = lp.slot_of.iter().filter(|s| s.is_none()).count() as u64;
        offloaded += missing * stored;
    }
    Ok(Plan {
        n_expert,
        layers,
        resident: placement.resident,
        resident_bytes: placement.resident_bytes,
        offloaded,
    })
}

/// The per-expert placement of a model's routed matrices, as the loaders published it (test support, ADR 0021 stage 2):
/// the planner's resident set and bytes, and each matrix's home, table and segments.
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlacementReport {
    /// The resident experts in the planner's order.
    pub resident: Vec<(u16, u16)>,
    /// The padded bytes the planner charged for them.
    pub resident_bytes: u64,
    /// The stored bytes of the non-resident experts.
    pub offloaded_bytes: u64,
    /// The expert budget the published plan was made at (below the configured one after a replan, S08-R015).
    pub budget: u64,
    /// How many times the load was replanned after a failed segment allocation (S08-R015).
    pub replans: u32,
    /// Every routed matrix published, in load order.
    pub mats: Vec<MatPlacement>,
}

/// One routed matrix's published placement (test support).
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatPlacement {
    /// The global layer.
    pub layer: usize,
    /// 0 gate, 1 up, 2 down.
    pub matrix: usize,
    /// The stored bytes of one expert.
    pub per_expert: usize,
    /// The slot stride.
    pub stride: usize,
    /// The address of the pinned home (the whole tensor).
    pub home: usize,
    /// The address the table publishes for each expert (a slot, or its home row).
    pub table: Vec<usize>,
    /// Whether each table entry is pinned host memory (a home row) rather than a device slot.
    pub table_on_host: Vec<bool>,
    /// The address of the device table the kernels read (8 bytes per expert), for the readback tests (ADR 0021 stage 3).
    pub table_dev: usize,
    /// The slots of each device segment, in order.
    pub segments: Vec<usize>,
    /// The bytes allocated for each device segment.
    pub segment_bytes: Vec<usize>,
}

/// The host memory the pinned homes must fit in: `MemAvailable` from `/proc/meminfo`, else `None` (ADR 0021 D4).
///
/// `MemAvailable`, not `MemTotal`: the homes are allocated at load, and what the kernel can give now is the bound that
/// matters (`MemTotal` would accept a host that other processes already fill).
#[must_use]
pub fn host_mem_available() -> Option<u64> {
    mem_available_of(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// The value of the `key` line of a `/proc/meminfo` text, in bytes: `None` when the line is absent or its value is not
/// a number. The key includes its colon, so a longer name does not match.
fn meminfo_kib(meminfo: &str, key: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with(key))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

/// The `MemAvailable` value of a `/proc/meminfo` text, in bytes: `None` when the line is absent or its value is not a
/// number (pure, so it is tested on sample texts).
#[must_use]
pub fn mem_available_of(meminfo: &str) -> Option<u64> {
    meminfo_kib(meminfo, "MemAvailable:")
}

/// The `MemTotal` value of a `/proc/meminfo` text, in bytes: `None` when the line is absent or its value is not a
/// number. The host expert cache uses it for its 40%/75% ceilings.
#[must_use]
pub fn mem_total_of(meminfo: &str) -> Option<u64> {
    meminfo_kib(meminfo, "MemTotal:")
}

/// Runs a model load with the per-expert placement of its device layers (ADR 0021 stage 2, S08-R011, S08-R015). Returns
/// the value `load` made and the plan it was made against. With no profile, `load(None)` runs once with the per-tensor
/// placement, as before, and the plan is `None`.
///
/// `load` loads the whole model against the plan it is given, and allocates only through `hip`. A failed segment
/// allocation (S08-R015) is not an error here: `load` returns, its partial allocations are freed as its values drop, and
/// the planner runs again with a budget below the failed plan's resident bytes by the failed segment's bytes times
/// `2^n` for the `n`th earlier replan (1, 2, 4, ... times, so a large shortfall is absorbed in a few attempts).
/// Each replan drops at least one resident expert, so the loop ends. With no resident expert left, no segment is
/// allocated and every expert is read from its pinned home, which is valid: the output does not depend on the placement
/// (D8). An out-of-memory allocation of anything else while experts are still resident (the KV cache, scratch) replans the
/// same way, by the failed allocation's bytes (the real IQ3_S 64k start). Any other error from `load` passes
/// through unchanged. The reduction rule is not S08-R015's halving of slots
/// (`expert_plan::replan_after_alloc_failure`), because the budget here is in bytes and that rule keeps a fixed
/// fraction of the ranking whatever the failed size was; the wgpu engine's retry drops a layer instead (ADR 0021).
///
/// # Errors
/// [`HipError::Invalid`] when the test switch of stage 1 is also set, when no expert budget is set, when the profile
/// does not match the model, when the homes do not fit the available host memory, or when a routed tensor has an unexpected shape;
/// [`HipError::Unsupported`] for a kind without an exact kernel; and whatever `load` returns that is not an
/// out-of-memory allocation failure (or any of them once no expert is resident).
pub fn load_placed<T>(
    hip: &Hip,
    set: &GgufSet,
    device: &[bool],
    n_expert: usize,
    mut load: impl FnMut(Option<&Plan>) -> Result<T, HipError>,
) -> Result<(T, Option<Plan>), HipError> {
    let Some(profile) = hip.expert_profile() else {
        return Ok((load(None)?, None));
    };
    if hip.expert_table_layout().is_some() {
        return Err(HipError::Invalid(
            "a per-expert placement and the expert-table test switch are exclusive".into(),
        ));
    }
    let budget0 = hip.expert_budget_now();
    if budget0 == u64::MAX {
        return Err(HipError::Invalid(
            "a per-expert placement needs the expert budget (device.expert_cache_mib): without one every expert of \
             the device layers is already on the card"
                .into(),
        ));
    }
    let host_avail = match hip.host_mem_available_bytes() {
        Some(bytes) => bytes,
        None => {
            return Err(HipError::Invalid(
                "a per-expert placement needs the host memory size (/proc/meminfo MemAvailable)"
                    .into(),
            ));
        }
    };
    // the device layers' geometry, checked before the planner runs: a bad shape is a typed error, not a zero-sized slot
    let mut geoms: Vec<Option<[MatGeom; 3]>> = vec![None; device.len()];
    for (l, &on) in device.iter().enumerate() {
        if on {
            let mut g = [MatGeom::new(0); 3];
            for (k, t) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
                .iter()
                .enumerate()
            {
                g[k] = routed_geometry(set, &format!("blk.{l}.{t}.weight"), n_expert)?;
            }
            geoms[l] = Some(g);
        }
    }
    let geom = |l: usize| geoms[l].expect("only device layers are planned");
    let segment = hip.expert_segment_bytes();
    let mut budget = budget0;
    let mut replans = 0u32;
    // With the host LRU cache on, no home is pinned up front (a one-expert dummy per matrix; the cache starts empty,
    // grows on demand under its ceilings and `MemAvailable`, and shrinks when memory runs low), so the all-pinned
    // refusal does not apply: the load takes what the machine can give and says so (the VM start: 38.9 GB
    // available against 47.9 GB of homes refused a load the cache could have served).
    let cache_mode = hip.host_expert_cache_enabled();
    let mut checked = false;
    loop {
        let plan = build(
            budget,
            if cache_mode { u64::MAX } else { host_avail },
            &profile,
            device,
            n_expert,
            segment,
            &geom,
        )?;
        if cache_mode && !checked {
            checked = true;
            check_host_cache_room(&plan, hip.host_expert_cache_capacity(), host_avail)?;
        }
        hip.begin_placement_attempt();
        match load(Some(&plan)) {
            Ok(value) => {
                hip.expert_placement_published(&plan, budget, replans);
                return Ok((value, Some(plan)));
            }
            Err(e) => {
                // a failed expert segment, or else an out-of-memory allocation of anything else beside the experts
                // (the KV cache, scratch, a dense matrix): shrinking the expert budget frees room for either; with
                // no resident expert left there is nothing to give back and the error is the caller's
                let other = hip.take_alloc_failure();
                // the first replan drops the failed segment's bytes (S08-R015); every later one drops twice the
                // previous multiple of it, so a card that is short by hundreds of MiB converges in a handful of
                // attempts instead of one segment (about 50-70 MiB) per attempt
                let Some((failed, next)) = next_budget(
                    plan.resident_bytes,
                    budget,
                    hip.take_segment_failure(),
                    other,
                    replans,
                ) else {
                    return Err(e);
                };
                replans += 1;
                tracing::warn!(
                    target: "strata::device",
                    failed,
                    replans,
                    next,
                    budget,
                    "an expert segment did not allocate: replanning with a smaller expert budget"
                );
                budget = next;
            }
        }
    }
}

/// Pinned bytes the host cache needs at the very least: two growth chunks per matrix of every device layer (a layer
/// has to keep a token's routed experts resident while it runs; below this a request fails with "no slot and the cache
/// cannot grow").
fn host_cache_floor(plan: &Plan) -> u64 {
    let slots = (2 * crate::host_cache::CHUNK_SLOTS).min(plan.n_expert) as u64;
    plan.layers
        .iter()
        .flatten()
        .map(|lp| lp.geom.iter().map(|g| g.stride as u64).sum::<u64>() * slots)
        .sum()
}

/// The host-cache load check: refuse when the cache could not even hold its floor, warn when it cannot hold the whole
/// cold set (the rest is read from the GGUF on every miss, so decode is slower), and say nothing when it can.
fn check_host_cache_room(plan: &Plan, capacity: u64, available: u64) -> Result<(), HipError> {
    let floor = host_cache_floor(plan);
    if capacity < floor {
        return Err(HipError::Invalid(format!(
            "the host expert cache could hold {} MiB ({} MiB MemAvailable) and needs at least {} MiB; free memory (a VM, \
             a browser) or lower STRATA_HOST_EXPERT_CACHE_RESERVE_MIB",
            capacity >> 20,
            available >> 20,
            floor >> 20
        )));
    }
    if capacity < plan.offloaded {
        tracing::warn!(
            target: "strata::device",
            capacity_mib = capacity >> 20,
            cold_set_mib = plan.offloaded >> 20,
            available_mib = available >> 20,
            "host expert cache smaller than the cold expert set: loading anyway, misses read from the GGUF (slower \
             decode until memory frees up; the cache grows by itself when it does)"
        );
    }
    Ok(())
}

/// Bytes the budget drops by on the replan that follows `earlier` replans of one load, after a segment of `failed` bytes
/// did not allocate: the failed segment's bytes, doubled for each earlier replan (capped at 2^16 times, saturating).
fn replan_shrink(failed: u64, earlier: u32) -> u64 {
    failed.saturating_mul(1u64 << earlier.min(16))
}

/// `(failed, next)` for a load replan, or `None` when nothing can be given back; a segment failure wins.
fn next_budget(
    resident_bytes: u64,
    budget: u64,
    segment_failure: Option<u64>,
    other_failure: Option<u64>,
    replans: u32,
) -> Option<(u64, u64)> {
    let failed = segment_failure.or(other_failure.filter(|_| resident_bytes > 0))?;
    let next = resident_bytes
        .min(budget)
        .saturating_sub(replan_shrink(failed, replans));
    Some((failed, next))
}

/// The geometry of one routed tensor `name` of `n_expert` experts: dims `[cols, rows, experts]`, an exact kernel.
fn routed_geometry(set: &GgufSet, name: &str, n_expert: usize) -> Result<MatGeom, HipError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| GgufError::NoSuchTensor(name.to_owned()))?;
    let [cols, rows, _] = info.dims[..] else {
        return Err(HipError::Invalid(format!(
            "{name}: dims {:?}, expected [cols, rows, {n_expert}]",
            info.dims
        )));
    };
    let (cols, rows) = (cols as usize, rows as usize);
    // not `weights`: this only plans, and the load that follows scans the values
    let t = set.view(name, &[cols, rows, n_expert], Dims::Exact)?;
    if !crate::mat::exact_kind(t.ty) {
        return Err(HipError::Unsupported(format!(
            "{name}: weight kind {} has no HIP kernel",
            t.ty.name()
        )));
    }
    Ok(MatGeom::new(t.row_bytes * rows))
}

/// The routed-use accounting of a per-expert placement (ADR 0021 D9).
///
/// The device counts each routed (layer, expert) use per request (`RouteCounts`). Both readers drain the same counters
/// into two host accumulators: one for the route counts (the profile's input, which keeps its meaning across requests)
/// and one for the stats (cleared when read). So the order of the two readers does not matter, and neither loses a count.
#[derive(Debug)]
pub struct Account {
    n_expert: usize,
    /// `resident[layer * n_expert + expert]`, device layers only.
    resident: Vec<bool>,
    /// Stored bytes of one expert's three matrices, per layer (0 off the device).
    host_bytes: Vec<u64>,
    slots: u64,
    pending: Mutex<Pending>,
}

#[derive(Debug, Default)]
struct Pending {
    /// The counts not yet handed to the profile fold (`take_route_counts`).
    counts: Vec<u64>,
    /// The counts since the last stats read (`take_stats`), classified by the placement at the next read.
    since_stats: Vec<u64>,
    /// The stats of the uses banked at a placement change ([`Account::settle`]), classified by the old placement.
    carried: ExpertStats,
}

impl Account {
    /// The accounting of `plan`.
    #[must_use]
    pub fn new(plan: &Plan) -> Self {
        let n_layer = plan.layers.len();
        let n = plan.n_expert;
        let mut resident = vec![false; n_layer * n];
        let mut host_bytes = vec![0u64; n_layer];
        for (l, lp) in plan.layers.iter().enumerate() {
            if let Some(lp) = lp {
                for (e, s) in lp.slot_of.iter().enumerate() {
                    resident[l * n + e] = s.is_some();
                }
                host_bytes[l] = lp.geom.iter().map(|g| g.per_expert as u64).sum();
            }
        }
        Self {
            n_expert: n,
            resident,
            host_bytes,
            slots: plan.resident.len() as u64,
            pending: Mutex::new(Pending {
                counts: vec![0; n_layer * n],
                since_stats: vec![0; n_layer * n],
                carried: ExpertStats::default(),
            }),
        }
    }

    /// The experts placed in video memory (the profile's slots).
    #[must_use]
    pub fn slots(&self) -> u64 {
        self.slots
    }

    /// Drains the device counters into both accumulators. `Ok(false)` when there are no counters (counting is off).
    fn drain(&self, hip: &Hip, routes: Option<&RouteCounts>) -> Result<bool, HipError> {
        let Some(routes) = routes else {
            return Ok(false);
        };
        let raw = routes.take(hip)?;
        let mut p = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if raw.len() != p.counts.len() {
            return Err(HipError::Invalid(format!(
                "route counts have {} cells, the placement {}",
                raw.len(),
                p.counts.len()
            )));
        }
        for (i, c) in raw.iter().enumerate() {
            p.counts[i] += c;
            p.since_stats[i] += c;
        }
        Ok(true)
    }

    /// The hits and misses of the routed uses since the last call (D9): a use of a resident expert is a hit, a use of
    /// any other expert is a miss that reads its stored bytes over the bus. `None` when the counters are off. A use
    /// banked at a placement change keeps the placement it was made under ([`Self::settle`]).
    ///
    /// # Errors
    /// [`HipError`] when the counter readback fails.
    pub fn take_stats(
        &self,
        hip: &Hip,
        routes: Option<&RouteCounts>,
    ) -> Result<Option<ExpertStats>, HipError> {
        if !self.drain(hip, routes)? {
            return Ok(None);
        }
        let mut p = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.bank(&mut p);
        Ok(Some(std::mem::take(&mut p.carried)))
    }

    /// Banks the uses counted so far under the current placement (ADR 0021 D9), before a swap changes it. Without this,
    /// the next [`Self::take_stats`] would classify them under the new resident set. Nothing changes without counters.
    ///
    /// # Errors
    /// [`HipError`] when the counter readback fails.
    pub(crate) fn settle(&self, hip: &Hip, routes: Option<&RouteCounts>) -> Result<(), HipError> {
        if self.drain(hip, routes)? {
            let mut p = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.bank(&mut p);
        }
        Ok(())
    }

    /// Moves the counts since the last read into `carried`, classified by the current resident set, and zeroes them.
    fn bank(&self, p: &mut Pending) {
        let len = p.since_stats.len();
        let since = std::mem::replace(&mut p.since_stats, vec![0; len]);
        let s = self.stats_of(&since);
        p.carried.hits += s.hits;
        p.carried.misses += s.misses;
        p.carried.read_bytes += s.read_bytes;
    }

    /// The hits, misses and stored bytes read for `counts` (layer-major) under the current resident set.
    fn stats_of(&self, counts: &[u64]) -> ExpertStats {
        let n = self.n_expert;
        let mut stats = ExpertStats::default();
        for (i, &c) in counts.iter().enumerate() {
            if c == 0 {
                continue;
            }
            if self.resident[i] {
                stats.hits += c;
            } else {
                stats.misses += c;
                stats.read_bytes += c * self.host_bytes[i / n];
            }
        }
        stats
    }

    /// The residency of every (layer, expert), layer-major: `true` for a device slot. Non-device layers are all `false`.
    pub(crate) fn resident_mask(&self) -> &[bool] {
        &self.resident
    }

    /// Experts per layer.
    pub(crate) fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// Stored bytes of the non-resident experts of the device layers: the bucket gate and the offload's byte count (D8).
    /// Recomputed from the residency, so it is the value a fresh load of the same placement would report.
    pub(crate) fn offloaded_bytes(&self) -> u64 {
        let n = self.n_expert;
        self.resident
            .iter()
            .enumerate()
            .filter(|&(_, &r)| !r)
            .map(|(i, _)| self.host_bytes[i / n])
            .sum()
    }

    /// Records one swap of a pass (ADR 0021 D6): `hot` is resident in `layer` from now on, `cold` is not.
    pub(crate) fn swap(&mut self, layer: usize, hot: usize, cold: usize) {
        let n = self.n_expert;
        self.resident[layer * n + cold] = false;
        self.resident[layer * n + hot] = true;
    }

    /// Records a resize (ADR 0021 stage 5): `(layer, expert)` is resident from now on (`on`) or not. Keeps the slot count.
    pub(crate) fn set_resident(&mut self, layer: usize, expert: usize, on: bool) {
        let i = layer * self.n_expert + expert;
        if self.resident[i] != on {
            self.resident[i] = on;
            if on {
                self.slots += 1;
            } else {
                self.slots -= 1;
            }
        }
    }

    /// The route counts (layer-major, `layers * n_expert`) not yet handed out, then zeroed; `None` when counting is off.
    ///
    /// # Errors
    /// [`HipError`] when the counter readback fails.
    pub fn take_counts(
        &self,
        hip: &Hip,
        routes: Option<&RouteCounts>,
    ) -> Result<Option<Vec<u64>>, HipError> {
        if !self.drain(hip, routes)? {
            return Ok(None);
        }
        let mut p = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = p.counts.len();
        Ok(Some(std::mem::replace(&mut p.counts, vec![0; n])))
    }
}

/// The hottest non-resident experts of `ranked` that fit `budget` bytes, per layer in rank order; a missing layer
/// or an expert whose bytes would overflow or cross the budget stops/skips as the original preload did.
fn choose_preload<T>(
    ranked: &[(u16, u16)],
    resident: &[bool],
    n_expert: usize,
    by_layer: &[Option<(T, u64)>],
    budget: u64,
) -> Vec<Vec<usize>> {
    let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); by_layer.len()];
    let mut bytes = 0u64;
    for &(l, e) in ranked {
        let (l, e) = (usize::from(l), usize::from(e));
        let Some(Some((_, per))) = by_layer.get(l) else {
            continue;
        };
        if resident.get(l * n_expert + e).copied().unwrap_or(true) {
            continue;
        }
        let Some(next) = bytes.checked_add(*per) else {
            break;
        };
        if next > budget {
            break;
        }
        bytes = next;
        chosen[l].push(e);
    }
    chosen
}

/// What [`preload_host`] staged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PreloadReport {
    /// `(layer, expert)` pairs staged (all three matrices each).
    pub experts: usize,
    /// Pinned bytes those experts took.
    pub bytes: u64,
}

/// Stages the profile's hottest non-resident experts of the device layers into the host LRU cache at load, up to
/// `budget` bytes: upstream's resident budget (`--resident-budget-gib`), which copies the experts the GPU tier does not
/// hold into RAM at start, so the first requests do not stage them one miss at a time. The cache policy's ceilings and
/// `MemAvailable` reserve still bound every allocation, so the budget is an upper limit. Output never changes: a staged
/// expert is the same bytes a miss would stage.
///
/// # Errors
/// [`HipError`] on an allocation, copy or upload failure.
pub(crate) fn preload_host(
    hip: &Hip,
    placed: &Account,
    mats: &[(usize, [&Mat; 3])],
    budget: u64,
) -> Result<PreloadReport, HipError> {
    let Some(profile) = hip.expert_profile() else {
        return Ok(PreloadReport::default());
    };
    let n = placed.n_expert();
    let mask = placed.resident_mask();
    let mut by_layer: Vec<Option<(&[&Mat; 3], u64)>> = vec![None; mask.len() / n.max(1)];
    for (layer, ms) in mats {
        let per: Option<usize> = ms.iter().map(|m| m.host_slot_bytes()).sum();
        if let (Some(slot), Some(per)) = (by_layer.get_mut(*layer), per) {
            *slot = Some((ms, per as u64));
        }
    }
    let chosen = choose_preload(&profile.ranked, mask, n, &by_layer, budget);
    let mut report = PreloadReport::default();
    for (l, ids) in chosen.iter().enumerate() {
        if ids.is_empty() {
            continue;
        }
        if let Some((ms, per)) = by_layer[l] {
            // a matrix the policy stopped granting stages fewer: count the experts all three hold
            let mut least = usize::MAX;
            for m in ms {
                least = least.min(m.preload_host(hip, ids)?);
            }
            report.experts += least;
            report.bytes += least as u64 * per;
        }
    }
    hip.sync()?;
    Ok(report)
}

/// The result of one swap pass (ADR 0021 stage 3).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SwapReport {
    /// The swaps made, `(layer, hot, cold)`, in order (see [`strata_engine::expert_plan::plan_swaps`]).
    pub swaps: Vec<(usize, usize, usize)>,
    /// Stored bytes of the non-resident experts after the pass. A one-for-one swap within a layer keeps this constant,
    /// so it equals the value before the pass; it is recomputed anyway.
    pub offloaded: u64,
}

/// One matrix's table after a swap pass, for the placement report.
pub(crate) struct MatTable {
    pub(crate) layer: usize,
    pub(crate) matrix: usize,
    pub(crate) table: Vec<usize>,
    pub(crate) on_host: Vec<bool>,
}

/// Refuses an expert operation while a request is open unless `allowed`; `adrs` names the cited rules.
fn require_request_closed(
    hip: &Hip,
    what: &str,
    allowed: bool,
    adrs: &str,
) -> Result<(), HipError> {
    if hip.in_request() && !allowed {
        return Err(HipError::RequestOpen(format!(
            "an expert {what} runs between requests ({adrs})"
        )));
    }
    Ok(())
}

/// Checked `pairs`-cell route counts: non-empty ones are borrowed, an empty resize list becomes zeros, others refused.
fn checked_counts<'a>(
    n_expert: usize,
    pairs: usize,
    counts: &'a [u64],
    empty_is_zero: bool,
) -> Result<Cow<'a, [u64]>, HipError> {
    let wrong_len = counts.len() != pairs && !(empty_is_zero && counts.is_empty());
    if n_expert == 0 || wrong_len {
        return Err(HipError::Invalid(format!(
            "{} route counts for {pairs} (layer, expert) pairs",
            counts.len()
        )));
    }
    Ok(if counts.is_empty() && empty_is_zero {
        Cow::Owned(vec![0; pairs])
    } else {
        Cow::Borrowed(counts)
    })
}

/// The matrices of a pass indexed by global layer (`None` off the device or not given).
fn mats_by_layer<T>(layers: usize, mats: Vec<(usize, T)>) -> Vec<Option<T>> {
    let mut by_layer: Vec<Option<T>> = (0..layers).map(|_| None).collect();
    for (layer, ms) in mats {
        if let Some(slot) = by_layer.get_mut(layer) {
            *slot = Some(ms);
        }
    }
    by_layer
}

/// One swap pass between requests (ADR 0021 D6, D7; stage 3).
///
/// The planner's swaps for `counts` are applied in order. Each swap copies the hot expert's bytes from its pinned home
/// into the cold expert's slot, for each of the layer's gate, up and down matrices (host-to-device, on the engine's one
/// stream), and updates the host map: hot now points at the slot, cold at its home. A later swap of the same pass can
/// evict an expert that an earlier one brought in; the in-order host map handles that. Then every touched table is
/// uploaded, the stream is synchronised, and the residency, the bytes and the report are updated. The sequence state
/// is untouched (D7), and the output does not depend on the placement (D8).
///
/// `mats` gives each device layer's `[gate, up, down]` by global layer. `counts` is layer-major route counts
/// (`layers * n_expert`). Counts made before the pass are banked under the old placement first (D9).
///
/// A failed copy after the first one leaves the slots and the tables out of step: the model must then be reloaded. That
/// is not handled here (stage 3 has no recovery for it); the poisoned model must not run host-side cache staging,
/// chunk drop or host copies on a slot released before the failed pass's sync (the model is discarded/reloaded instead,
/// or at least never touched from the host without a successful sync first).
///
/// Host-cache lifetime proof: `swap_into_slot` releases staged host slots and `stage_from_device` enqueues D2H copies
/// into pinned slots before the sync below. No host CPU read/write, chunk drop/free or host staging (`ensure`/`copy`)
/// of those slots occurs in the pass: immediate pre-sync reuse (including `take_slot` choosing a released or evicted
/// slot as victim for a later same-stream copy) is only another device copy on this same engine stream, ordered after
/// the copies that read the slots. Only after `hip.sync()` below does the pass call `ensure_host` (host copies/eviction
/// or chunk drop) or return the model for the next request.
///
/// # Errors
/// [`HipError::RequestOpen`] while a request is open; [`HipError::Invalid`] for a model not placed per expert, counts of
/// the wrong length, a planned layer without matrices, or a matrix without a table. These are checked before any copy.
pub(crate) fn swap_pass(
    hip: &Hip,
    placed: Option<&mut Account>,
    routes: Option<&RouteCounts>,
    mats: Vec<(usize, [&mut Mat; 3])>,
    counts: &[u64],
    max_swaps: usize,
) -> Result<SwapReport, HipError> {
    require_request_closed(hip, "swap pass", false, "ADR 0021 D7")?;
    let Some(placed) = placed else {
        return Err(HipError::Invalid(
            "the model is not placed per expert (device.expert_profile): there is nothing to swap"
                .into(),
        ));
    };
    let n = placed.n_expert();
    let pairs = placed.resident_mask().len();
    let counts = checked_counts(n, pairs, counts, false)?;
    let mut by_layer = mats_by_layer(pairs / n, mats);
    let swaps = expert_plan::plan_swaps(&counts, placed.resident_mask(), n, max_swaps);
    if swaps.is_empty() {
        return Ok(SwapReport {
            swaps,
            offloaded: placed.offloaded_bytes(),
        });
    }
    // every check before the first copy: a refusal here changes nothing
    for &(layer, _, _) in &swaps {
        let ms = by_layer
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                HipError::Invalid(format!("layer {layer} has no matrices in the pass"))
            })?;
        for m in ms {
            if m.table_entries().is_none() {
                return Err(HipError::Invalid(format!(
                    "layer {layer} has a matrix without an expert table"
                )));
            }
        }
    }
    // D9: the uses counted so far keep the placement they were made under
    let t0 = std::time::Instant::now();
    placed.settle(hip, routes)?;
    let t_settle = t0.elapsed();
    let mut touched: Vec<(usize, usize)> = Vec::new();
    for &(layer, hot, cold) in &swaps {
        let ms = by_layer[layer].as_mut().expect("checked above");
        for (matrix, m) in ms.iter_mut().enumerate() {
            m.swap_into_slot(hip, hot, cold)?;
            if !touched.contains(&(layer, matrix)) {
                touched.push((layer, matrix));
            }
        }
    }
    for &(layer, matrix) in &touched {
        by_layer[layer].as_ref().expect("touched")[matrix].upload_table(hip)?;
    }
    let t_copies = t0.elapsed();
    hip.sync()?;
    let t_sync = t0.elapsed();
    // The demoted experts leave video memory: stage them in the host cache now, between requests, as `ensure` would on
    // first use. Left cold, the next request reads each from the file inside its decode (measured: 3 GB staged in-request
    // after a large pass, decode 35 -> 27 tok/s even at a higher tier hit rate). A matrix without a host cache is a no-op.
    let mut demoted: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for &(layer, _, cold) in &swaps {
        demoted.entry(layer).or_default().push(cold);
    }
    for (layer, colds) in &demoted {
        if let Some(ms) = by_layer.get(*layer).and_then(Option::as_ref) {
            for m in ms {
                m.ensure_host(hip, colds, colds)?;
            }
        }
    }
    hip.sync()?;
    let t_demoted = t0.elapsed();
    tracing::debug!(target: "strata::device", swaps = swaps.len(), settle_ms = t_settle.as_millis() as u64,
        copies_ms = (t_copies - t_settle).as_millis() as u64, copy_sync_ms = (t_sync - t_copies).as_millis() as u64,
        demoted_ms = (t_demoted - t_sync).as_millis() as u64, "expert swap pass stages");
    for &(layer, hot, cold) in &swaps {
        placed.swap(layer, hot, cold);
    }
    let offloaded = placed.offloaded_bytes();
    let tables = touched
        .iter()
        .map(|&(layer, matrix)| {
            let (table, on_host) = by_layer[layer].as_ref().expect("touched")[matrix]
                .table_entries()
                .expect("checked above");
            MatTable {
                layer,
                matrix,
                table,
                on_host,
            }
        })
        .collect();
    hip.expert_placement_swapped(&swaps, offloaded, tables);
    Ok(SwapReport { swaps, offloaded })
}

/// One device segment as the resize rules see it (ADR 0021 stage 5). The gate, up and down matrices of a layer have the same
/// segments, so one record stands for the three: `bytes` is the three allocations together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegInfo {
    /// The global layer.
    pub layer: usize,
    /// The segment's index in the layer's list.
    pub index: usize,
    /// The bytes the segment holds on the device, over the three matrices.
    pub bytes: u64,
    /// The experts that live in it.
    pub experts: Vec<usize>,
}

/// The device segments of one matrix, (bytes, the experts that live in it) each; `None` for a matrix that is not placed per expert.
type Segments = Option<Vec<(usize, Vec<usize>)>>;

/// The records of a layer from the segments of its gate, up and down matrices.
///
/// # Errors
/// [`HipError::Invalid`] when a matrix has none, or the three do not hold the same experts segment by segment.
fn seg_infos(layer: usize, matrices: [Segments; 3]) -> Result<Vec<SegInfo>, HipError> {
    let invalid = |why: &str| HipError::Invalid(format!("layer {layer} {why}"));
    let [Some(gate), Some(up), Some(down)] = matrices else {
        return Err(invalid("has a matrix without a per-expert placement"));
    };
    if up.len() != gate.len() || down.len() != gate.len() {
        return Err(invalid("has matrices of unequal numbers of segments"));
    }
    let rows = gate.into_iter().zip(up).zip(down).enumerate();
    rows.map(|(index, ((g, u), d))| {
        if u.1 != g.1 || d.1 != g.1 {
            return Err(invalid(&format!(
                "has matrices that disagree on segment {index}"
            )));
        }
        Ok(SegInfo {
            layer,
            index,
            bytes: (g.0 + u.0 + d.0) as u64,
            experts: g.1,
        })
    })
    .collect()
}

/// `(layer, index)` of the segments to detach, in an order that keeps the indexes still to come right: within a layer the highest first.
fn detach_order(mut victims: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    victims.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    victims
}

/// The segments a shrink frees to release at least `need` bytes (ADR 0021 D10), as `(layer, index)` in choice order.
///
/// The coldest segment goes first: the lowest route count per resident expert (compared exactly, with no division); a tie
/// goes to the higher layer, then the higher index. A segment with no resident expert counts as the coldest (it frees
/// bytes and costs nothing). When all the segments together hold fewer than `need` bytes, all are returned.
#[must_use]
pub fn plan_shrink(
    counts: &[u64],
    n_expert: usize,
    segs: &[SegInfo],
    need: u64,
) -> Vec<(usize, usize)> {
    if need == 0 {
        return Vec::new();
    }
    let heat = |s: &SegInfo| -> u128 {
        s.experts
            .iter()
            .map(|&e| u128::from(counts.get(s.layer * n_expert + e).copied().unwrap_or(0)))
            .sum()
    };
    let mut order: Vec<&SegInfo> = segs.iter().collect();
    order.sort_by(|a, b| {
        // heat(a) / len(a) < heat(b) / len(b), an empty segment first
        let (la, lb) = (a.experts.len() as u128, b.experts.len() as u128);
        match (la, lb) {
            (0, 0) => std::cmp::Ordering::Equal,
            (0, _) => std::cmp::Ordering::Less,
            (_, 0) => std::cmp::Ordering::Greater,
            _ => (heat(a) * lb).cmp(&(heat(b) * la)),
        }
        .then(b.layer.cmp(&a.layer))
        .then(b.index.cmp(&a.index))
    });
    let mut freed = 0u64;
    let mut out = Vec::new();
    for s in order {
        if freed >= need {
            break;
        }
        freed += s.bytes;
        out.push((s.layer, s.index));
    }
    out
}

/// One device layer as the grow rule sees it (ADR 0021 stage 5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrowLayer {
    /// The global layer.
    pub layer: usize,
    /// The padded bytes of one slot (the three matrices' strides).
    pub slot_bytes: u64,
    /// The most slots one segment holds ([`slots_per_segment`]).
    pub per_segment: usize,
    /// The experts of the layer that are not resident.
    pub non_resident: Vec<usize>,
}

/// The next segment a grow adds within `max_bytes` (ADR 0021 D10, S19-R151): the layer and the experts, or `None` when no
/// layer can take one more slot.
///
/// The grow follows the planner's global order: the non-resident experts of every layer, hottest first (count descending,
/// then the lower layer, then the lower id), are taken while their slots fit `max_bytes` (one that does not fit is skipped).
/// The layer of the hottest expert in that prefix adds the segment, with its experts of the prefix, hottest first, at most
/// one segment's worth. A layer's colder experts outside the prefix are never added ahead of hotter ones elsewhere (the
/// earlier rule, the layer whose full offer had the highest total, took whole cold tails: on the real Qwen4 pack a
/// shrink-then-grow placement served ~21% more expert uses from host memory than the planner's of the same size). With no
/// counts at all the order is the lowest layer and id.
#[must_use]
pub fn plan_grow(
    counts: &[u64],
    n_expert: usize,
    layers: &[GrowLayer],
    max_bytes: u64,
) -> Option<(usize, Vec<usize>)> {
    let count = |layer: usize, e: usize| counts.get(layer * n_expert + e).copied().unwrap_or(0);
    // (count, layer index in `layers`, expert), the hottest first
    let mut order: Vec<(u64, usize, usize)> = layers
        .iter()
        .enumerate()
        .filter(|(_, l)| l.slot_bytes > 0 && l.per_segment > 0)
        .flat_map(|(i, l)| l.non_resident.iter().map(move |&e| (i, e)))
        .map(|(i, e)| (count(layers[i].layer, e), i, e))
        .collect();
    order.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(layers[a.1].layer.cmp(&layers[b.1].layer))
            .then(a.2.cmp(&b.2))
    });
    let mut left = max_bytes;
    let mut chosen: Option<(usize, Vec<usize>)> = None;
    for (_, i, e) in order {
        let l = &layers[i];
        if l.slot_bytes > left {
            continue;
        }
        // a member of the prefix: it takes its bytes whether this segment adds it or a later one does
        left -= l.slot_bytes;
        match &mut chosen {
            None => chosen = Some((i, vec![e])),
            Some((ci, experts)) if *ci == i && experts.len() < l.per_segment => experts.push(e),
            Some(_) => {}
        }
    }
    chosen.map(|(i, experts)| (layers[i].layer, experts))
}

/// The result of a shrink or a grow (ADR 0021 stage 5).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResizeReport {
    /// Device bytes released (the segments' allocations, over the three matrices).
    pub freed_bytes: u64,
    /// Device bytes allocated.
    pub added_bytes: u64,
    /// The experts that left video memory, `(layer, expert)`.
    pub demoted: Vec<(usize, usize)>,
    /// The experts that entered it.
    pub promoted: Vec<(usize, usize)>,
    /// Device segments freed (counted per layer, not per matrix).
    pub segments_freed: usize,
    /// Device segments added (counted per layer, not per matrix).
    pub segments_added: usize,
    /// The device bytes the experts hold after the resize (the segments' allocations, over the three matrices).
    pub resident_bytes: u64,
    /// Stored bytes of the non-resident experts after the resize.
    pub offloaded: u64,
    /// Why a grow stopped before it used all of `max_bytes`, when it did (a segment did not allocate).
    pub stopped: Option<String>,
}

/// The matrices of a resize indexed by global layer (`None` off the device).
type LayerMats<'a> = Vec<Option<[&'a mut Mat; 3]>>;

/// The matrices of a resize, by global layer, with the checks every resize shares: no request is open, the model is placed
/// per expert, the counts fit (empty counts are all zero).
fn resize_setup<'a, 'c>(
    hip: &Hip,
    placed: Option<&Account>,
    counts: &'c [u64],
    mats: Vec<(usize, [&'a mut Mat; 3])>,
    what: &str,
) -> Result<(usize, Cow<'c, [u64]>, LayerMats<'a>), HipError> {
    // ADR 0056 G4 (S19-R159): the in-request guard's shrink is the one exception, at a pass boundary
    require_request_closed(
        hip,
        what,
        what == "shrink" && hip.resize_in_request_allowed(),
        "ADR 0021 D7, D10",
    )?;
    let Some(placed) = placed else {
        return Err(HipError::Invalid(format!(
            "the model is not placed per expert (device.expert_profile): there is nothing to {what}"
        )));
    };
    let n = placed.n_expert();
    let pairs = placed.resident_mask().len();
    let counts = checked_counts(n, pairs, counts, true)?;
    let by_layer = mats_by_layer(pairs / n, mats);
    Ok((n, counts, by_layer))
}

/// The device bytes held by the segments of every placed matrix (padded allocations).
fn resident_device_bytes(by_layer: &[Option<[&mut Mat; 3]>]) -> u64 {
    by_layer
        .iter()
        .flatten()
        .flat_map(|ms| ms.iter())
        .filter_map(|m| m.segment_residents())
        .flatten()
        .map(|(bytes, _)| bytes as u64)
        .sum()
}

/// The device table of a matrix as the placement report publishes it after a resize.
fn mat_resized(layer: usize, matrix: usize, m: &Mat) -> MatResized {
    let (table, on_host) = m.table_entries().expect("a placed matrix");
    let segs = m.segment_residents().expect("a placed matrix");
    MatResized {
        layer,
        matrix,
        table,
        on_host,
        segments: m.segment_slots(),
        segment_bytes: segs.iter().map(|(b, _)| *b).collect(),
    }
}

/// Frees the segments of the coldest residents, at least `need` device bytes (ADR 0021 stage 5, D10 shrink), between
/// requests. The shrink allocates nothing, so it needs no free video memory. The experts of a freed segment are read from
/// their pinned homes from then on; the output does not change (D8) and the sequence state is untouched (D7).
///
/// Order: the counters are settled (D9), every victim is detached (the host maps change), the tables are uploaded, the
/// stream is synchronised, and only then are the segments freed, so no kernel reads a freed slot. `counts` is layer-major
/// (`layers * n_expert`, empty for all zero); `need` of 0 frees nothing.
///
/// A failed table upload after the first detach leaves the host maps and the device tables out of step. The detached
/// segments are then leaked on purpose (a table may still point into them) and the model must be reloaded, as after a failed
/// swap pass.
///
/// # Errors
/// [`HipError::RequestOpen`] while a request is open; [`HipError::Invalid`] for a model not placed per expert, counts of the
/// wrong length, a layer without matrices or without a per-expert table (checked before any change).
pub(crate) fn shrink_pass(
    hip: &Hip,
    placed: Option<&mut Account>,
    routes: Option<&RouteCounts>,
    mats: Vec<(usize, [&mut Mat; 3])>,
    counts: &[u64],
    need: u64,
) -> Result<ResizeReport, HipError> {
    let (n, counts, mut by_layer) = resize_setup(hip, placed.as_deref(), counts, mats, "shrink")?;
    let placed = placed.expect("checked by resize_setup");
    let mut infos = Vec::new();
    for (layer, ms) in by_layer.iter().enumerate() {
        let Some(ms) = ms else { continue };
        let segments = ms.each_ref().map(|m| m.segment_residents());
        infos.extend(seg_infos(layer, segments)?);
    }
    let victims = plan_shrink(&counts, n, &infos, need);
    if victims.is_empty() {
        return Ok(ResizeReport {
            resident_bytes: resident_device_bytes(&by_layer),
            offloaded: placed.offloaded_bytes(),
            ..ResizeReport::default()
        });
    }
    placed.settle(hip, routes)?;
    let mut report = ResizeReport::default();
    let mut detached: Vec<Buffer> = Vec::new();
    let mut touched: Vec<usize> = Vec::new();
    for (layer, index) in detach_order(victims) {
        let ms = by_layer[layer].as_mut().expect("a victim has matrices");
        for (matrix, m) in ms.iter_mut().enumerate() {
            let (buf, demoted) = m.detach_segment(index)?;
            report.freed_bytes += buf.bytes() as u64;
            detached.push(buf);
            if matrix == 0 {
                report
                    .demoted
                    .extend(demoted.into_iter().map(|e| (layer, e)));
                report.segments_freed += 1;
            }
        }
        if !touched.contains(&layer) {
            touched.push(layer);
        }
    }
    let published = touched.iter().try_for_each(|&layer| {
        by_layer[layer]
            .as_ref()
            .expect("touched")
            .iter()
            .try_for_each(|m| m.upload_table(hip))
    });
    if let Err(e) = published.and_then(|()| hip.sync()) {
        std::mem::forget(detached);
        return Err(e);
    }
    drop(detached);
    for &(layer, e) in &report.demoted {
        placed.set_resident(layer, e, false);
    }
    report.offloaded = placed.offloaded_bytes();
    report.resident_bytes = resident_device_bytes(&by_layer);
    let tables = touched
        .iter()
        .flat_map(|&layer| {
            let ms = by_layer[layer].as_ref().expect("touched");
            (0..3).map(move |k| mat_resized(layer, k, &*ms[k]))
        })
        .collect();
    hip.expert_placement_resized(&report.demoted, &[], report.offloaded, tables);
    Ok(report)
}

/// Adds segments of the hottest non-resident experts, using at most `max_bytes` of video memory (ADR 0021 stage 5, D10
/// grow), between requests. Each segment is allocated, filled from the pinned homes and published before its experts are
/// used; one that does not allocate stops the grow. The output does not change (D8).
///
/// The first segment failing is an error and the placement is as it was (S08-R015); a later failure stops the grow and is
/// recorded in [`ResizeReport::stopped`], keeping the segments already added. `counts` is layer-major (empty for all
/// zero, which offers the lowest expert ids).
///
/// Host-cache lifetime proof: on each published segment `prepare_segment` enqueues H2D copies from pinned
/// homes/staged host slots, `publish_segment` releases the staged slots, and this loop uploads the tables and calls
/// `hip.sync()` before the next iteration, any host-side cache write/chunk drop/staging, or returning to the caller.
/// Before that sync, reuse of a released slot can only be another device copy on the same stream (ordered after its
/// readers). A failed `prepare_segment` before publish queued no release, and a failed table upload/sync after publish
/// leaves the model poisoned (no recovery path here), as noted below.
///
/// # Errors
/// [`HipError::RequestOpen`] while a request is open; [`HipError::Invalid`] for a model not placed per expert, counts of
/// the wrong length, or a layer without a per-expert table (checked before any change); [`HipError::Hip`] when the first
/// segment does not allocate or copy. If a table upload or sync fails after a segment was published, that segment stays
/// published, the placement/model must be treated as poisoned and reloaded (no recovery path here), and no host-side
/// cache staging, chunk drop or host copy may reuse its released host slots before a successful sync.
pub(crate) fn grow_pass(
    hip: &Hip,
    placed: Option<&mut Account>,
    routes: Option<&RouteCounts>,
    mats: Vec<(usize, [&mut Mat; 3])>,
    counts: &[u64],
    max_bytes: u64,
) -> Result<ResizeReport, HipError> {
    let (n, counts, mut by_layer) = resize_setup(hip, placed.as_deref(), counts, mats, "grow")?;
    let placed = placed.expect("checked by resize_setup");
    for (layer, ms) in by_layer.iter().enumerate() {
        if let Some(ms) = ms {
            for m in ms.iter() {
                if m.segment_residents().is_none() {
                    return Err(HipError::Invalid(format!(
                        "layer {layer} has a matrix without a per-expert placement"
                    )));
                }
            }
        }
    }
    placed.settle(hip, routes)?;
    let seg_bytes = hip.expert_segment_bytes();
    let mut report = ResizeReport::default();
    let mut touched: Vec<usize> = Vec::new();
    let mut left = max_bytes;
    loop {
        let layers: Vec<GrowLayer> = by_layer
            .iter()
            .enumerate()
            .filter_map(|(layer, ms)| {
                let ms = ms.as_ref()?;
                let slot_bytes: u64 = ms.iter().map(|m| m.slot_stride() as u64).sum();
                let (_, on_host) = ms[0].table_entries()?;
                Some(GrowLayer {
                    layer,
                    slot_bytes,
                    per_segment: slots_per_segment(seg_bytes, slot_bytes),
                    non_resident: (0..n).filter(|&e| on_host[e]).collect(),
                })
            })
            .collect();
        let Some((layer, experts)) = plan_grow(&counts, n, &layers, left) else {
            break;
        };
        let ms = by_layer[layer]
            .as_mut()
            .expect("planned on a layer with matrices");
        let prepared: Result<Vec<Buffer>, HipError> = ms
            .iter()
            .map(|m| m.prepare_segment(hip, &experts))
            .collect();
        let prepared = match prepared {
            Ok(p) => p,
            Err(e) if report.segments_added == 0 => return Err(e),
            Err(e) => {
                report.stopped = Some(e.to_string());
                break;
            }
        };
        let bytes: u64 = prepared.iter().map(|b| b.bytes() as u64).sum();
        for (m, seg) in ms.iter_mut().zip(prepared) {
            m.publish_segment(seg, &experts);
        }
        // the copies and the table uploads are stream-ordered; the sync makes the experts usable before the next request
        let uploaded = ms
            .iter()
            .try_for_each(|m| m.upload_table(hip))
            .and_then(|()| hip.sync());
        uploaded?;
        for &e in &experts {
            placed.set_resident(layer, e, true);
            report.promoted.push((layer, e));
        }
        report.added_bytes += bytes;
        report.segments_added += 1;
        left = left.saturating_sub(bytes);
        if !touched.contains(&layer) {
            touched.push(layer);
        }
    }
    report.offloaded = placed.offloaded_bytes();
    report.resident_bytes = resident_device_bytes(&by_layer);
    if !touched.is_empty() {
        let tables = touched
            .iter()
            .flat_map(|&layer| {
                let ms = by_layer[layer].as_ref().expect("touched");
                (0..3).map(move |k| mat_resized(layer, k, &*ms[k]))
            })
            .collect();
        hip.expert_placement_resized(&[], &report.promoted, report.offloaded, tables);
    }
    Ok(report)
}

/// One matrix's table and segments after a resize, for the placement report.
pub(crate) struct MatResized {
    pub(crate) layer: usize,
    pub(crate) matrix: usize,
    pub(crate) table: Vec<usize>,
    pub(crate) on_host: Vec<bool>,
    pub(crate) segments: Vec<usize>,
    pub(crate) segment_bytes: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_segment_is_the_three_matrices_together() {
        let list = |bytes: usize, experts: &[&[usize]]| {
            Some(experts.iter().map(|e| (bytes, e.to_vec())).collect())
        };
        let two: &[&[usize]] = &[&[4, 1], &[7]];
        let infos = seg_infos(3, [list(10, two), list(20, two), list(30, two)]).unwrap();
        let want = |index, experts: &[usize]| SegInfo {
            layer: 3,
            index,
            bytes: 60,
            experts: experts.to_vec(),
        };
        assert_eq!(infos, [want(0, &[4, 1]), want(1, &[7])]);
        let none = seg_infos(3, [list(1, &[]), list(1, &[]), list(1, &[])]);
        assert_eq!(none.unwrap(), []);
        for (down, says) in [
            (None, "without a per-expert placement"),
            (list(30, &two[..1]), "unequal"),
            (list(30, &[&[4, 1], &[7], &[8]]), "unequal"),
            (list(30, &[&[4, 1], &[8]]), "disagree on segment 1"),
        ] {
            let e = seg_infos(3, [list(10, two), list(20, two), down]).unwrap_err();
            let e = e.to_string();
            assert!(e.contains("layer 3") && e.contains(says), "{e}");
        }
    }

    #[test]
    fn segments_leave_a_layer_from_the_last_one() {
        let order = detach_order(vec![(1, 0), (0, 2), (1, 3), (0, 5)]);
        assert_eq!(order, [(0, 5), (0, 2), (1, 3), (1, 0)]);
        // removing them one by one from lists that shift finds each of them
        let mut lists = [vec![10, 11, 12, 13, 14, 15], vec![20, 21, 22, 23]];
        let gone: Vec<i32> = order.iter().map(|&(l, i)| lists[l].remove(i)).collect();
        assert_eq!(gone, [15, 12, 23, 20]);
    }

    // covers S08-R015: the first replan drops the failed segment, later ones double, and a large shortfall converges
    #[test]
    fn the_replan_shrink_doubles_per_earlier_replan() {
        let seg = 64 << 20;
        let steps: Vec<u64> = (0..5).map(|n| replan_shrink(seg, n)).collect();
        assert_eq!(steps, [seg, 2 * seg, 4 * seg, 8 * seg, 16 * seg]);
        assert_eq!(
            steps.iter().sum::<u64>(),
            31 * seg,
            "five replans drop 31 segments"
        );
        assert_eq!(
            replan_shrink(seg, 1_000),
            seg << 16,
            "the doubling is capped"
        );
        assert_eq!(
            replan_shrink(u64::MAX, 3),
            u64::MAX,
            "saturates instead of wrapping"
        );
        assert_eq!(
            replan_shrink(0, 3),
            0,
            "a zero-byte failure drops nothing, as before"
        );
    }

    fn profile(n_layers: u32, n_expert: u32, ranked: &[(u16, u16)]) -> Profile {
        Profile {
            n_layers,
            n_expert,
            slots: 0,
            ranked: ranked.to_vec(),
        }
    }

    /// Three matrices of `per` stored bytes each: the geometry every test layer has.
    fn geom_of(per: usize) -> impl Fn(usize) -> [MatGeom; 3] {
        move |_| [MatGeom::new(per); 3]
    }

    #[test]
    fn the_stride_is_padded_to_the_slot_alignment() {
        assert_eq!(padded_stride(256), 256);
        assert_eq!(padded_stride(1), 256);
        assert_eq!(padded_stride(257), 512);
        assert_eq!(padded_stride(884_736), 884_736, "a multiple stays put");
        for n in [1usize, 34, 288, 1000, 4096] {
            assert_eq!(padded_stride(n) % SLOT_ALIGN, 0);
            assert!(padded_stride(n) >= n && padded_stride(n) < n + SLOT_ALIGN);
        }
    }

    #[test]
    fn segments_hold_k_slots_and_the_last_may_be_shorter() {
        assert_eq!(segment_slots(10, 4), vec![4, 4, 2]);
        assert_eq!(segment_slots(8, 4), vec![4, 4]);
        assert_eq!(segment_slots(0, 4), Vec::<usize>::new());
        assert_eq!(
            segment_slots(3, 0),
            vec![1, 1, 1],
            "a zero size is one slot"
        );
        for slots in 0..40 {
            for k in 1..9 {
                assert_eq!(segment_slots(slots, k).iter().sum::<usize>(), slots);
            }
        }
    }

    #[test]
    fn slots_per_segment_is_the_floor_and_at_least_one() {
        assert_eq!(slots_per_segment(512 << 20, 3 << 20), 170);
        assert_eq!(
            slots_per_segment(64 << 20, 1 << 30),
            1,
            "an expert larger than a segment still gets one slot"
        );
        assert_eq!(
            slots_per_segment(64 << 20, 0),
            64 << 20,
            "a zero slot size is guarded"
        );
    }

    #[test]
    fn the_plan_takes_the_ranking_prefix_that_fits_and_pads_the_slots() {
        // 2 layers x 4 experts, every expert 100 stored bytes per matrix: a padded slot is 3 x 256
        let p = profile(2, 4, &[(1, 2), (0, 0), (1, 0), (0, 3), (0, 1)]);
        let plan = build(
            3 * 256 * 3,
            u64::MAX,
            &p,
            &[true, true],
            4,
            64 << 20,
            &geom_of(100),
        )
        .expect("builds");
        assert_eq!(
            plan.resident,
            vec![(1, 2), (0, 0), (1, 0)],
            "the prefix of three slots"
        );
        assert_eq!(plan.resident_bytes, 3 * 3 * 256);
        // layer 1 has experts 2 and 0 resident: slots 0 and 2 in rank order
        let l1 = plan.layers[1].as_ref().expect("device layer");
        assert_eq!(l1.resident, vec![2, 0]);
        assert_eq!(l1.slot_of, vec![Some(1), None, Some(0), None]);
        // stored bytes of the 5 non-resident experts (3 matrices x 100 each)
        assert_eq!(plan.offloaded, 5 * 300);
    }

    #[test]
    fn a_layer_off_the_device_is_never_planned_or_charged() {
        let p = profile(2, 2, &[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let plan = build(
            u64::MAX,
            u64::MAX,
            &p,
            &[true, false],
            2,
            64 << 20,
            &geom_of(64),
        )
        .expect("builds");
        assert_eq!(plan.resident, vec![(0, 0), (0, 1)]);
        assert!(plan.layers[1].is_none());
        assert_eq!(plan.offloaded, 0);
    }

    #[test]
    fn the_plan_is_deterministic_and_monotone_in_the_budget() {
        let p = profile(
            3,
            5,
            &[
                (2, 4),
                (0, 1),
                (1, 3),
                (2, 0),
                (0, 0),
                (1, 1),
                (2, 2),
                (0, 4),
            ],
        );
        let device = [true, true, true];
        let at = |budget: u64| {
            build(budget, u64::MAX, &p, &device, 5, 64 << 20, &geom_of(300)).expect("builds")
        };
        let mut prev: Vec<(u16, u16)> = Vec::new();
        for budget in (0..=15).map(|i| i * 1000) {
            let a = at(budget);
            assert_eq!(a, at(budget), "same inputs, same plan");
            assert!(a.resident_bytes <= budget, "never over budget");
            assert!(
                a.resident.starts_with(&prev),
                "a bigger budget keeps the smaller set as a prefix"
            );
            prev = a.resident;
        }
        assert_eq!(
            prev.len(),
            8,
            "a budget of 15000 bytes fits all eight ranked experts (8 x 1536)"
        );
    }

    #[test]
    fn a_profile_of_the_wrong_dimensions_is_refused() {
        let p = profile(2, 4, &[(0, 0)]);
        let e = build(
            u64::MAX,
            u64::MAX,
            &p,
            &[true, true, true],
            4,
            64 << 20,
            &geom_of(8),
        )
        .expect_err("three layers, two in the profile");
        assert!(e.to_string().contains("2 layers x 4 experts"), "{e}");
        let e = build(
            u64::MAX,
            u64::MAX,
            &p,
            &[true, true],
            8,
            64 << 20,
            &geom_of(8),
        )
        .expect_err("eight experts, four in the profile");
        assert!(e.to_string().contains("x 8"), "{e}");
    }

    // the host-cache load check: a floor below which the load is refused, a warning (not an error) below the cold set
    #[test]
    fn the_host_cache_needs_its_floor_but_not_the_whole_cold_set() {
        let p = profile(1, 4, &[(0, 0)]);
        let plan =
            build(u64::MAX, u64::MAX, &p, &[true], 4, 64 << 20, &geom_of(300)).expect("plan");
        // 4 experts, so the floor is min(16, 4) = 4 slots x 3 matrices x 512 bytes
        assert_eq!(host_cache_floor(&plan), 6144);
        let e = check_host_cache_room(&plan, 6143, 1 << 30).expect_err("one byte under the floor");
        assert!(
            e.to_string().contains("host expert cache could hold"),
            "{e}"
        );
        check_host_cache_room(&plan, 6144, 1 << 30)
            .expect("exactly the floor loads (with a warning)");
        check_host_cache_room(&plan, u64::MAX, 1 << 30).expect("room for everything");
    }

    #[test]
    fn homes_that_do_not_fit_host_memory_are_refused() {
        let p = profile(1, 4, &[(0, 0)]);
        // 4 experts x 3 matrices x 300 stored bytes -> the padded slots make it 4 x 3 x 512 = 6144 bytes of homes
        let e = build(u64::MAX, 6000, &p, &[true], 4, 64 << 20, &geom_of(300))
            .expect_err("a 6000-byte host cannot hold 6144 bytes of homes");
        assert!(
            e.to_string()
                .contains("do not fit the available host memory"),
            "{e}"
        );
        build(u64::MAX, 6144, &p, &[true], 4, 64 << 20, &geom_of(300)).expect("exactly enough");
    }

    // covers S08-R011 (the host memory the homes must fit in is MemAvailable, ADR 0021 D4)
    #[test]
    fn the_host_memory_is_mem_available_not_mem_total() {
        let sample = "MemTotal:       65848100 kB\nMemFree:         1200000 kB\nMemAvailable:   40000000 kB\n";
        assert_eq!(
            mem_available_of(sample),
            Some(40_000_000 << 10),
            "the MemAvailable value, in bytes"
        );
        assert_ne!(
            mem_available_of(sample),
            Some(65_848_100 << 10),
            "not the MemTotal value"
        );
        // MemAvailable is the second column of its own line, whatever the spacing
        assert_eq!(
            mem_available_of("MemAvailable:\t 2048 kB\n"),
            Some(2048 << 10)
        );
        // no MemAvailable line (a kernel before 3.14): None, so the load refuses with the typed error
        assert_eq!(
            mem_available_of("MemTotal: 2048 kB\nMemFree: 1024 kB\n"),
            None
        );
        // a line that is not a number is None too; a longer key name is not the key
        assert_eq!(mem_available_of("MemAvailable: lots kB\n"), None);
        assert_eq!(mem_available_of("MemAvailableX: 9 kB\n"), None);
        assert_eq!(mem_available_of(""), None);
        assert_eq!(mem_total_of(sample), Some(65_848_100 << 10));
        assert_eq!(mem_total_of("MemAvailable: 2048 kB\n"), None);
        assert_eq!(meminfo_kib(sample, "MemTotal:"), Some(65_848_100 << 10));
        assert_eq!(meminfo_kib(sample, "MemAvailable:"), Some(40_000_000 << 10));
        assert_eq!(meminfo_kib("MemTotalX: 9 kB\n", "MemTotal:"), None);
    }

    fn seg(layer: usize, index: usize, bytes: u64, experts: &[usize]) -> SegInfo {
        SegInfo {
            layer,
            index,
            bytes,
            experts: experts.to_vec(),
        }
    }

    #[test]
    fn a_shrink_frees_the_coldest_segments_first_until_enough_bytes_are_freed() {
        // 2 layers x 4 experts; counts layer-major
        let counts = [9, 9, 0, 0, 1, 1, 5, 5];
        let segs = [
            seg(0, 0, 100, &[0, 1]), // 18 over 2 = 9 per expert
            seg(1, 0, 100, &[0, 1]), // 2 over 2 = 1 per expert
            seg(1, 1, 100, &[2, 3]), // 10 over 2 = 5 per expert
        ];
        assert_eq!(plan_shrink(&counts, 4, &segs, 1), vec![(1, 0)]);
        assert_eq!(plan_shrink(&counts, 4, &segs, 100), vec![(1, 0)]);
        assert_eq!(
            plan_shrink(&counts, 4, &segs, 101),
            vec![(1, 0), (1, 1)],
            "more bytes than one segment holds takes the next coldest"
        );
        assert_eq!(
            plan_shrink(&counts, 4, &segs, 10_000),
            vec![(1, 0), (1, 1), (0, 0)],
            "all of them when the segments hold less than asked"
        );
        assert!(plan_shrink(&counts, 4, &segs, 0).is_empty());
    }

    #[test]
    fn a_shrink_compares_heat_per_expert_not_the_total() {
        // segment A: two experts, 10 uses in all (5 each); segment B: one expert, 7 uses. B is hotter per expert
        let counts = [5, 5, 7, 0];
        let segs = [seg(0, 0, 10, &[0, 1]), seg(0, 1, 10, &[2])];
        assert_eq!(plan_shrink(&counts, 4, &segs, 1), vec![(0, 0)]);
    }

    #[test]
    fn a_shrink_breaks_ties_toward_the_later_layer_and_segment_and_frees_an_empty_segment_first() {
        let counts = [0u64; 8];
        let segs = [
            seg(0, 0, 10, &[0]),
            seg(1, 0, 10, &[0]),
            seg(1, 1, 10, &[1]),
        ];
        assert_eq!(plan_shrink(&counts, 4, &segs, 1), vec![(1, 1)]);
        let segs = [seg(0, 0, 10, &[0]), seg(1, 0, 10, &[])];
        let counts = [1, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(plan_shrink(&counts, 4, &segs, 1), vec![(1, 0)]);
    }

    fn room(
        layer: usize,
        slot_bytes: u64,
        per_segment: usize,
        non_resident: &[usize],
    ) -> GrowLayer {
        GrowLayer {
            layer,
            slot_bytes,
            per_segment,
            non_resident: non_resident.to_vec(),
        }
    }

    #[test]
    fn a_grow_offers_the_hottest_non_resident_experts_of_the_layer_with_the_most_uses() {
        // layer 0: experts 2, 3 are out with 4 and 1 uses; layer 1: experts 0, 1 are out with 6 and 6
        let counts = [9, 9, 4, 1, 6, 6, 9, 9];
        let layers = [room(0, 10, 2, &[2, 3]), room(1, 10, 2, &[0, 1])];
        assert_eq!(plan_grow(&counts, 4, &layers, 1000), Some((1, vec![0, 1])));
        // a one-slot segment offers only the hottest
        let layers = [room(0, 10, 1, &[2, 3]), room(1, 10, 1, &[0, 1])];
        assert_eq!(plan_grow(&counts, 4, &layers, 1000), Some((1, vec![0])));
    }

    // covers S19-R151
    #[test]
    fn a_grow_adds_the_global_prefix_not_a_layers_cold_tail() {
        // layer 0 is out 0..4 with 10, 1, 1, 1 uses; layer 1 is out 0, 1 with 5 and 5; room for four slots. The global
        // prefix is 10, 5, 5, 1: layer 0 offers only its 10 (the old rule took all four of layer 0 for a total of 13)
        let counts = [10, 1, 1, 1, 5, 5, 0, 0];
        let layers = [room(0, 10, 4, &[0, 1, 2, 3]), room(1, 10, 4, &[0, 1])];
        assert_eq!(plan_grow(&counts, 4, &layers, 40), Some((0, vec![0, 1])));
        // with room for three slots the prefix is 10, 5, 5
        assert_eq!(plan_grow(&counts, 4, &layers, 30), Some((0, vec![0])));
        // after that segment, layer 1's two
        let layers = [room(0, 10, 4, &[1, 2, 3]), room(1, 10, 4, &[0, 1])];
        assert_eq!(plan_grow(&counts, 4, &layers, 20), Some((1, vec![0, 1])));
    }

    #[test]
    fn a_grow_is_bounded_by_the_bytes_it_may_use_and_by_what_is_left_to_place() {
        let counts = [3, 2, 1, 0];
        let layers = [room(0, 10, 4, &[0, 1, 2, 3])];
        assert_eq!(plan_grow(&counts, 4, &layers, 25), Some((0, vec![0, 1])));
        assert_eq!(plan_grow(&counts, 4, &layers, 9), None, "not one slot fits");
        assert_eq!(plan_grow(&counts, 4, &[room(0, 10, 4, &[])], 1000), None);
        assert_eq!(plan_grow(&counts, 4, &[], 1000), None);
    }

    #[test]
    fn a_grow_with_no_counts_offers_the_lowest_ids_and_a_tie_goes_to_the_lower_layer() {
        let layers = [room(0, 10, 2, &[3, 1, 2]), room(1, 10, 2, &[0, 1])];
        assert_eq!(plan_grow(&[], 4, &layers, 1000), Some((0, vec![1, 2])));
    }

    #[test]
    fn preload_counts_and_replan_stay_within_their_budgets() {
        let by = [Some(((), 5u64)), Some(((), 10)), None];
        let ranked = [(0, 1), (1, 0), (2, 0), (0, 0)];
        let preload = |budget| choose_preload(&ranked, &[false; 6], 2, &by, budget);
        assert_eq!(preload(20), vec![vec![1, 0], vec![0], vec![]]);
        assert_eq!(preload(19), vec![vec![1], vec![0], vec![]]);
        let max = [Some(((), u64::MAX)); 2];
        let over = choose_preload(&[(0, 0), (1, 0)], &[false; 2], 1, &max, u64::MAX);
        assert_eq!(over, vec![vec![0], vec![]]);
        let counts = checked_counts(2, 2, &[1, 2], true).unwrap();
        assert!(matches!(counts, Cow::Borrowed(_)));
        assert_eq!(checked_counts(2, 2, &[], true).unwrap().as_ref(), [0, 0]);
        let replan = next_budget(1000, 800, Some(64), Some(32), 1);
        assert_eq!(replan, Some((64, 672)));
        assert_eq!(next_budget(0, 800, None, Some(64), 0), None);
    }
}
