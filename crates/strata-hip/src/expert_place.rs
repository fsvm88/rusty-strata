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

use std::sync::Mutex;

use strata_engine::expert_plan::{self, Profile};
use strata_gguf::GgufSet;

use crate::qwen3moe::Mat;
use crate::{ExpertStats, Hip, HipError, RouteCounts};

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

/// The `MemAvailable` value of a `/proc/meminfo` text, in bytes: `None` when the line is absent or its value is not a
/// number (pure, so it is tested on sample texts).
#[must_use]
pub fn mem_available_of(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

/// Runs a model load with the per-expert placement of its device layers (ADR 0021 stage 2, S08-R011, S08-R015). Returns
/// the value `load` made and the plan it was made against. With no profile, `load(None)` runs once with the per-tensor
/// placement, as before, and the plan is `None`.
///
/// `load` loads the whole model against the plan it is given, and allocates only through `hip`. A failed segment
/// allocation (S08-R015) is not an error here: `load` returns, its partial allocations are freed as its values drop, and
/// the planner runs again with a budget below the failed plan's resident bytes by at least the failed segment's bytes.
/// Each replan drops at least one resident expert, so the loop ends. With no resident expert left, no segment is
/// allocated and every expert is read from its pinned home, which is valid: the output does not depend on the placement
/// (D8). Any other error from `load` passes through unchanged. The reduction rule is not S08-R015's halving of slots
/// (`expert_plan::replan_after_alloc_failure`), because the budget here is in bytes and that rule keeps a fixed
/// fraction of the ranking whatever the failed size was; the wgpu engine's retry drops a layer instead (ADR 0021).
///
/// # Errors
/// [`HipError::Invalid`] when the test switch of stage 1 is also set, when no expert budget is set, when the profile
/// does not match the model, when the homes do not fit the available host memory, or when a routed tensor has an unexpected shape;
/// [`HipError::Unsupported`] for a kind without an exact kernel; and whatever `load` returns that is not a segment
/// allocation failure.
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
    loop {
        let plan = build(
            budget, host_avail, &profile, device, n_expert, segment, &geom,
        )?;
        hip.begin_placement_attempt();
        match load(Some(&plan)) {
            Ok(value) => {
                hip.expert_placement_published(&plan, budget, replans);
                return Ok((value, Some(plan)));
            }
            Err(e) => {
                let Some(failed) = hip.take_segment_failure() else {
                    return Err(e);
                };
                let next = plan.resident_bytes.min(budget).saturating_sub(failed);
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

/// The geometry of one routed tensor `name` of `n_expert` experts: dims `[cols, rows, experts]`, an exact kernel.
fn routed_geometry(set: &GgufSet, name: &str, n_expert: usize) -> Result<MatGeom, HipError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| HipError::Invalid(format!("missing tensor {name}")))?;
    if info.dims.len() != 3 || info.dims[2] as usize != n_expert {
        return Err(HipError::Invalid(format!(
            "{name}: dims {:?}, expected [cols, rows, {n_expert}]",
            info.dims
        )));
    }
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    let kind = info.ty;
    if !crate::qwen3moe::exact_kind(kind) {
        return Err(HipError::Unsupported(format!(
            "{name}: weight kind {} has no HIP kernel",
            kind.name()
        )));
    }
    if !cols.is_multiple_of(kind.block_elems()) {
        return Err(HipError::Invalid(format!(
            "{name}: {cols} inputs is not a whole number of {}-value blocks",
            kind.block_elems()
        )));
    }
    let per_expert = rows * (cols / kind.block_elems()) * kind.block_bytes();
    let data = set
        .tensor_data(name)
        .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
    if data.len() != per_expert * n_expert {
        return Err(HipError::Invalid(format!(
            "{name}: {} bytes, expected {per_expert} x {n_expert}",
            data.len()
        )));
    }
    Ok(MatGeom::new(per_expert))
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
/// is not handled here (stage 3 has no recovery for it).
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
    if hip.in_request() {
        return Err(HipError::RequestOpen(
            "an expert swap pass runs between requests (ADR 0021 D7)".into(),
        ));
    }
    let Some(placed) = placed else {
        return Err(HipError::Invalid(
            "the model is not placed per expert (device.expert_profile): there is nothing to swap"
                .into(),
        ));
    };
    let n = placed.n_expert();
    let pairs = placed.resident_mask().len();
    if n == 0 || counts.len() != pairs {
        return Err(HipError::Invalid(format!(
            "{} route counts for {pairs} (layer, expert) pairs",
            counts.len()
        )));
    }
    let mut by_layer: Vec<Option<[&mut Mat; 3]>> = (0..pairs / n).map(|_| None).collect();
    for (layer, ms) in mats {
        if let Some(slot) = by_layer.get_mut(layer) {
            *slot = Some(ms);
        }
    }
    let swaps = expert_plan::plan_swaps(counts, placed.resident_mask(), n, max_swaps);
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
    placed.settle(hip, routes)?;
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
    hip.sync()?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
