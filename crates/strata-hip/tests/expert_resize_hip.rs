//! The in-place expert resize on the HIP backend (ADR 0021 stage 5, D10): a shrink frees whole device segments and a grow
//! adds them, between requests, with no unload and no reload. Synthetic fixtures; skips without a HIP device. Run with
//! `--test-threads=1`: each test opens the device.
//!
//! What is checked, on all five architectures unless a test says otherwise (the plain and the mixed-kind fixtures):
//! - a shrink by one segment's bytes frees exactly the segment the pure rule (`plan_shrink`) picks for the request's own
//!   route counts; the demoted experts are the segment's, the resident set is the old one minus them, the bytes and the
//!   offloaded bytes are the ones the device and the host hold, and the device allocations drop by three per segment (one
//!   per matrix), never rising;
//! - a grow from a quarter placement adds the segments the pure rule (`plan_grow`) offers, step by step, within its byte
//!   bound; the promoted experts are the new residents, the old residents are unchanged, the allocations rise by three per
//!   segment;
//! - a shrink then a grow within the freed bytes restores the device bytes and the residency size;
//! - after each resize the device tables read back equal the host maps, every entry's bytes equal the file's, and the
//!   placement is a fresh load's with the same residents (D8 makes the output placement-invariant, so the logits of the
//!   next request must be bit-equal to a run without any resize);
//! - a resize while a request is open is refused with `HipError::RequestOpen` and changes nothing; a grow whose first
//!   segment cannot be allocated is refused with an error and changes nothing (the placement and the device allocations
//!   are equal before and after); a resize on a model not placed per expert is refused with `HipError::Invalid`; a shrink
//!   of more than everything frees every segment and the model still runs.
//!
//! The segments are rebuilt by the test from the start placement: a layer's residents in ascending expert id, chunked by
//! the slots per segment. That is the planner's order for the balanced ranking (expert-major); the demoted set is checked
//! against the pure rule on that membership, so a different membership would fail the test rather than pass it.

#![allow(missing_docs)]

/// xorshift64*: the GPU fixture suite's generator (the fixture reads it as `super::Rng`).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    /// A uniform value in -1..1 (the fixtures' generator).
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;
#[path = "../../strata-gpu/tests/common/qwen35.rs"]
mod qwen35;
#[path = "../../strata-gpu/tests/common/qwen4.rs"]
mod qwen4;

use fixture::{Cfg, Family};
use qwen4::{Cfg4, Kinds4};
use strata_gpu::WeightKind;

/// The block bytes of K-quant and IQ rows (read by the fixtures as `super::kquant_rows`; the generator of
/// `expert_swap_hip.rs`).
fn kquant_rows(rng: &mut Rng, kind: WeightKind, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let bb = kind.block_bytes();
    let scale_at: &[usize] = match kind {
        WeightKind::F32 => &[],
        WeightKind::Q8_0
        | WeightKind::Q2_0
        | WeightKind::Iq4Nl
        | WeightKind::Iq2S
        | WeightKind::Iq2Xxs
        | WeightKind::Iq3Xxs
        | WeightKind::Iq3S
        | WeightKind::Iq4Xs => &[0],
        WeightKind::Iq1M => &[],
        WeightKind::Q4K | WeightKind::Q5K => &[0, 2],
        WeightKind::Q6K => &[208],
        WeightKind::Q2K => &[80, 82],
        WeightKind::Q3K => &[108],
    };
    let blocks = rows * cols / kind.block();
    let mut out = Vec::with_capacity(blocks * bb);
    for _ in 0..blocks {
        let start = out.len();
        out.resize(start + bb, 0);
        for b in &mut out[start..] {
            *b = rng.byte();
        }
        for &at in scale_at {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            out[start + at..start + at + 2]
                .copy_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
        }
        if kind == WeightKind::Iq1M {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            let bits = u32::from(strata_gguf::f32_to_f16(d));
            for k in 0..4 {
                let at = start + 49 + 2 * k;
                let nib = ((bits >> (4 * k)) & 0xF) as u8;
                out[at] = (out[at] & 0x0F) | (nib << 4);
            }
        }
    }
    out
}
use qwen35::Cfg35;
use strata_engine::expert_plan::Profile;
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::expert_place::{
    GrowLayer, PlacementReport, ResizeReport, SegInfo, plan_grow, plan_shrink, slots_per_segment,
};
use strata_hip::model4::HipQwen4;
use strata_hip::model35::HipQwen35;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::qwen3moe::HipQwen3Moe;
use strata_hip::{Hip, HipError};

const MATS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
/// The token script: each request consumes the next tokens (prefill, then single-token forwards).
const TOKENS: [u32; 32] = [
    5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58, 2, 77, 19, 44, 9, 88, 51, 26, 73, 14, 60, 33,
    66, 4, 85, 29, 11, 70, 48,
];
const CTX: usize = 64;

fn hip_or_skip(test: &str) -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return false;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return false;
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arch {
    Qwen3,
    Qwen2,
    Mixtral,
    Qwen35,
    Qwen4,
}

const ARCHS: [Arch; 5] = [
    Arch::Qwen3,
    Arch::Qwen2,
    Arch::Mixtral,
    Arch::Qwen35,
    Arch::Qwen4,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quant {
    Plain,
    Mixed,
}

fn fixture_set(arch: Arch, quant: Quant) -> (GgufSet, usize) {
    let seed = 11;
    match arch {
        Arch::Qwen3 | Arch::Qwen2 | Arch::Mixtral => {
            let family = match arch {
                Arch::Qwen3 => Family::Qwen3Moe,
                Arch::Qwen2 => Family::Qwen2Moe,
                _ => Family::Mixtral,
            };
            let weight = match quant {
                Quant::Plain => GgmlType::F32,
                Quant::Mixed => GgmlType::Q4K,
            };
            let cfg = Cfg {
                weight,
                ..Cfg::base(family, seed)
            };
            (
                GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf"),
                cfg.n_layer,
            )
        }
        Arch::Qwen35 => {
            let kinds = match quant {
                Quant::Plain => Kinds4::a(),
                Quant::Mixed => Kinds4::b(),
            };
            let cfg = Cfg35::base(seed, kinds, GgmlType::Bf16);
            (
                GgufSet::from_bytes(qwen35::write(&cfg)).expect("fixture gguf"),
                cfg.n_layer,
            )
        }
        Arch::Qwen4 => {
            let kinds = match quant {
                Quant::Plain => Kinds4::a(),
                Quant::Mixed => Kinds4::b(),
            };
            let cfg = Cfg4::base(seed, kinds, GgmlType::Bf16);
            (
                GgufSet::from_bytes(qwen4::write(&cfg)).expect("fixture gguf"),
                cfg.n_layer,
            )
        }
    }
}

/// Experts per layer of the fixture (the routed tensors' third dimension).
fn n_experts(set: &GgufSet) -> usize {
    set.tensor_info("blk.0.ffn_gate_exps.weight")
        .expect("routed tensor")
        .dims[2] as usize
}

/// The stored bytes of one expert of `layer`'s matrix `m` (its tensor's per-expert slice), and the padded slot stride.
fn geometry(set: &GgufSet, layer: usize, m: usize) -> (usize, usize) {
    let info = set
        .tensor_info(&format!("blk.{layer}.{}.weight", MATS[m]))
        .expect("routed tensor");
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    let per = rows * (cols / info.ty.block_elems()) * info.ty.block_bytes();
    (per, per.next_multiple_of(256))
}

/// The padded slot bytes of one expert of `layer` (what the planner charges): the three padded strides.
fn slot_bytes(set: &GgufSet, layer: usize) -> u64 {
    (0..3).map(|m| geometry(set, layer, m).1 as u64).sum()
}

/// The stored bytes of one expert of `layer` (all three matrices): what a miss reads over the bus.
fn host_bytes(set: &GgufSet, layer: usize) -> u64 {
    (0..3).map(|m| geometry(set, layer, m).0 as u64).sum()
}

/// The premise of the byte arithmetic below: every layer has the same slot bytes, so one segment's bytes are the same
/// for every layer.
fn assert_uniform_slots(set: &GgufSet, n_layer: usize, what: &str) {
    let first = slot_bytes(set, 0);
    for l in 0..n_layer {
        assert_eq!(
            slot_bytes(set, l),
            first,
            "{what}: premise: the slot bytes are uniform over layers"
        );
    }
}

/// A profile that ranks `pairs` in order, and the budget that holds exactly them.
fn profile_of(
    set: &GgufSet,
    n_layer: usize,
    n_expert: usize,
    pairs: &[(u16, u16)],
) -> (Profile, u64) {
    let budget = pairs
        .iter()
        .map(|&(l, _)| slot_bytes(set, l as usize))
        .sum();
    let profile = Profile {
        n_layers: n_layer as u32,
        n_expert: n_expert as u32,
        slots: 0,
        ranked: pairs.to_vec(),
    };
    (profile, budget)
}

/// The per-expert start placement: the first `1 / div` of the experts of every layer (expert-major ranking, so each
/// layer holds the same ids), with the segments of two slots. `div` 2 is the balanced half, 4 a quarter.
fn placed_spec(set: &GgufSet, n_layer: usize, n_expert: usize, div: usize) -> Spec {
    let mut ranked = Vec::new();
    for e in 0..n_expert {
        for l in 0..n_layer {
            ranked.push((l as u16, e as u16));
        }
    }
    ranked.truncate(n_layer * n_expert / div);
    let (profile, budget) = profile_of(set, n_layer, n_expert, &ranked);
    Spec::Placed {
        budget,
        profile,
        segment: 2 * slot_bytes(set, 0),
    }
}

/// The spec of a given residency: the residents `mask` gives, held exactly by the budget.
fn spec_for(set: &GgufSet, n_layer: usize, n_expert: usize, mask: &[bool]) -> Spec {
    let (profile, budget) = profile_of(set, n_layer, n_expert, &pairs_of(mask, n_expert));
    Spec::Placed {
        budget,
        profile,
        segment: 2 * slot_bytes(set, 0),
    }
}

/// The residency of every (layer, expert), layer-major, from a list of resident pairs.
fn mask_of(resident: &[(u16, u16)], n_layer: usize, n_expert: usize) -> Vec<bool> {
    let mut mask = vec![false; n_layer * n_expert];
    for &(l, e) in resident {
        mask[l as usize * n_expert + e as usize] = true;
    }
    mask
}

/// The resident pairs of a mask, in layer-major order (a set, for comparisons).
fn pairs_of(mask: &[bool], n_expert: usize) -> Vec<(u16, u16)> {
    mask.iter()
        .enumerate()
        .filter(|&(_, &r)| r)
        .map(|(i, _)| ((i / n_expert) as u16, (i % n_expert) as u16))
        .collect()
}

/// The residents of a report as a sorted set of pairs.
fn resident_set(report: &PlacementReport) -> Vec<(u16, u16)> {
    let mut v = report.resident.clone();
    v.sort_unstable();
    v
}

/// The stored bytes of every non-resident expert of a mask, over all layers.
fn offloaded_of(set: &GgufSet, n_layer: usize, n_expert: usize, mask: &[bool]) -> u64 {
    (0..n_layer)
        .map(|l| {
            (0..n_expert).filter(|&e| !mask[l * n_expert + e]).count() as u64 * host_bytes(set, l)
        })
        .sum()
}

/// The device bytes a report holds, over every placed matrix's segments.
fn device_bytes(report: &PlacementReport) -> u64 {
    report
        .mats
        .iter()
        .map(|m| m.segment_bytes.iter().map(|&b| b as u64).sum::<u64>())
        .sum()
}

/// The number of device segments a report holds (counted per layer: the gate matrix's list).
fn segment_count(report: &PlacementReport) -> usize {
    report
        .mats
        .iter()
        .filter(|m| m.matrix == 0)
        .map(|m| m.segment_bytes.len())
        .sum()
}

/// The segments of a placement as the planner laid them out: each layer's residents in ascending id, chunked by `per`
/// slots (the balanced ranking's order), with the bytes the device allocates for each chunk.
fn segments_of(
    set: &GgufSet,
    mask: &[bool],
    n_layer: usize,
    n_expert: usize,
    per: usize,
) -> Vec<SegInfo> {
    let mut out = Vec::new();
    for l in 0..n_layer {
        let residents: Vec<usize> = (0..n_expert).filter(|&e| mask[l * n_expert + e]).collect();
        for (index, chunk) in residents.chunks(per).enumerate() {
            out.push(SegInfo {
                layer: l,
                index,
                bytes: chunk.len() as u64 * slot_bytes(set, l),
                experts: chunk.to_vec(),
            });
        }
    }
    out
}

/// The grow layers of a placement, as the grow rule sees them (the segment holds `seg_bytes` of slots).
fn grow_layers(
    set: &GgufSet,
    mask: &[bool],
    n_layer: usize,
    n_expert: usize,
    seg_bytes: u64,
) -> Vec<GrowLayer> {
    (0..n_layer)
        .map(|l| {
            let sb = slot_bytes(set, l);
            GrowLayer {
                layer: l,
                slot_bytes: sb,
                per_segment: slots_per_segment(seg_bytes, sb),
                non_resident: (0..n_expert).filter(|&e| !mask[l * n_expert + e]).collect(),
            }
        })
        .collect()
}

/// The promotions a sequence of grow steps makes under the pure rule, within `max` bytes: each step is `plan_grow` on the
/// layers as the previous steps left them (the promoted experts leave the non-resident lists).
fn simulate_grow(
    counts: &[u64],
    n_expert: usize,
    mut layers: Vec<GrowLayer>,
    max: u64,
) -> Vec<(usize, usize)> {
    let mut left = max;
    let mut out = Vec::new();
    while let Some((layer, experts)) = plan_grow(counts, n_expert, &layers, left) {
        let g = layers
            .iter_mut()
            .find(|g| g.layer == layer)
            .expect("planned on a layer of the list");
        left -= experts.len() as u64 * g.slot_bytes;
        g.non_resident.retain(|e| !experts.contains(e));
        out.extend(experts.iter().map(|&e| (layer, e)));
    }
    out
}

/// One placement the run asks for.
#[derive(Clone)]
enum Spec {
    /// No profile, no budget: the per-tensor placement.
    Default,
    /// The per-expert placement: the expert budget, the profile and the segment size.
    Placed {
        budget: u64,
        profile: Profile,
        segment: u64,
    },
}

fn load_hip(spec: &Spec) -> Hip {
    let hip = Hip::open().expect("HIP opens");
    if let Spec::Placed {
        budget,
        profile,
        segment,
    } = spec
    {
        hip.set_expert_vram_budget(*budget);
        hip.set_expert_profile(Some(profile.clone()));
        hip.set_expert_segment_bytes(*segment);
    }
    hip
}

/// Which resize an event runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Shrink,
    Grow,
}

/// One event of a run.
#[derive(Clone)]
enum Ev {
    /// A request: `prefill` tokens as one prefill, then `fwd` single-token forwards (the logits are kept).
    Req { prefill: usize, fwd: usize },
    /// A resize between requests. `amount` is the bytes to free (a shrink) or the most to add (a grow). `hold`: the
    /// attempt is made while a request is open. `fail`: the first segment allocation after this point fails.
    Resize {
        op: Op,
        counts: Vec<u64>,
        amount: u64,
        hold: bool,
        fail: bool,
    },
}

fn req1() -> Ev {
    Ev::Req { prefill: 8, fwd: 4 }
}

fn req2() -> Ev {
    Ev::Req { prefill: 4, fwd: 8 }
}

/// What one matrix looks like at the end of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MatCheck {
    layer: usize,
    matrix: usize,
    on_host: Vec<bool>,
    /// The device table read back equals the host map.
    dev_ok: bool,
    /// Every entry's bytes, read back, equal the file's bytes of that expert.
    bytes_ok: bool,
    /// Every host entry is `home + e * per_expert`.
    home_ok: bool,
}

/// One resize event's record: its result, the placement and the device buffers before and after it.
struct Resized {
    result: Result<ResizeReport, HipError>,
    before: PlacementReport,
    after: PlacementReport,
    /// `live_device_buffers()` right before and right after the call.
    live: (i64, i64),
    /// `device_buffers_made()` right before and right after the call: the gross count of allocations.
    made: (u64, u64),
    /// The uploads, syncs and frees the call made, in order (`record_device_events`).
    events: Vec<&'static str>,
    /// The Hip-level offloaded bytes right after the call.
    offloaded: u64,
}

/// What a run produced.
struct Trace {
    /// The logits of every forward, in order.
    logits: Vec<Vec<f32>>,
    /// The route counts of each request (layer-major), taken after it.
    routes: Vec<Vec<u64>>,
    /// The record of each resize event, in order.
    resizes: Vec<Resized>,
    /// The placement report at the end.
    report: PlacementReport,
    /// The matrices at the end (device readback).
    mats: Vec<MatCheck>,
    /// The residency from the gate tables (`!on_host`), and from the planner's list in the report: they must agree.
    mask_table: Vec<bool>,
    mask_report: Vec<bool>,
}

/// The model of one architecture, for the driver.
#[allow(clippy::large_enum_variant)] // a test-only handle, one per run
enum Model<'a> {
    Qwen3(HipQwen3Moe<'a>),
    Moe(HipMoe<'a>),
    Qwen35(HipQwen35<'a>),
    Qwen4(HipQwen4<'a>),
}

impl Model<'_> {
    fn hip(&self) -> &Hip {
        match self {
            Self::Qwen3(m) => m.hip(),
            Self::Moe(m) => m.hip(),
            Self::Qwen35(m) => m.hip(),
            Self::Qwen4(m) => m.hip(),
        }
    }

    fn prefill(&mut self, t: &[u32]) {
        let r = match self {
            Self::Qwen3(m) => m.prefill(t),
            Self::Moe(m) => m.prefill(t),
            Self::Qwen35(m) => m.prefill(t),
            Self::Qwen4(m) => m.prefill(t),
        };
        r.expect("prefill");
    }

    fn forward(&mut self, t: u32) -> Vec<f32> {
        let r = match self {
            Self::Qwen3(m) => m.forward(t),
            Self::Moe(m) => m.forward(t),
            Self::Qwen35(m) => m.forward(t),
            Self::Qwen4(m) => m.forward(t),
        };
        r.expect("forward")
    }

    /// The route counts since the last call (the counters are on for a placed model).
    fn routes(&self) -> Vec<u64> {
        let r = match self {
            Self::Qwen3(m) => m.take_route_counts(),
            Self::Moe(m) => m.take_route_counts(),
            Self::Qwen35(m) => m.take_route_counts(),
            Self::Qwen4(m) => m.take_route_counts(),
        };
        r.expect("route counts")
            .expect("counting is on for a placed model")
    }

    /// The shrink of stage 5 (`expert_shrink_pass`): frees the coldest segments until `need` bytes are freed.
    fn shrink(&mut self, counts: &[u64], need: u64) -> Result<ResizeReport, HipError> {
        match self {
            Self::Qwen3(m) => m.expert_shrink_pass(counts, need),
            Self::Moe(m) => m.expert_shrink_pass(counts, need),
            Self::Qwen35(m) => m.expert_shrink_pass(counts, need),
            Self::Qwen4(m) => m.expert_shrink_pass(counts, need),
        }
    }

    /// The grow of stage 5 (`expert_grow_pass`): adds segments of the hottest non-resident experts within `max` bytes.
    fn grow(&mut self, counts: &[u64], max: u64) -> Result<ResizeReport, HipError> {
        match self {
            Self::Qwen3(m) => m.expert_grow_pass(counts, max),
            Self::Moe(m) => m.expert_grow_pass(counts, max),
            Self::Qwen35(m) => m.expert_grow_pass(counts, max),
            Self::Qwen4(m) => m.expert_grow_pass(counts, max),
        }
    }
}

fn load<'a>(arch: Arch, hip: Hip, set: &'a GgufSet, n_layer: usize) -> Model<'a> {
    match arch {
        Arch::Qwen3 => Model::Qwen3(HipQwen3Moe::load_split(hip, set, CTX, n_layer).expect("load")),
        Arch::Qwen2 => {
            Model::Moe(HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Qwen2).expect("load"))
        }
        Arch::Mixtral => Model::Moe(
            HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Mixtral).expect("load"),
        ),
        Arch::Qwen35 => Model::Qwen35(HipQwen35::load_split(hip, set, CTX, n_layer).expect("load")),
        Arch::Qwen4 => {
            let mask = vec![true; n_layer];
            Model::Qwen4(HipQwen4::load_split(hip, set, CTX, &mask).expect("load"))
        }
    }
}

/// Reads one matrix's table back from the device and from its host map, and checks it against the file.
fn mat_checks(hip: &Hip, set: &GgufSet, report: &PlacementReport) -> Vec<MatCheck> {
    report
        .mats
        .iter()
        .map(|mp| {
            let n = mp.table.len();
            let raw = hip
                .read_address(mp.table_dev, 8 * n)
                .expect("table readback");
            let dev: Vec<usize> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c) as usize)
                .collect();
            let name = format!("blk.{}.{}.weight", mp.layer, MATS[mp.matrix]);
            let data = set.tensor_data(&name).expect("routed tensor data");
            let per = mp.per_expert;
            let mut bytes_ok = true;
            let mut home_ok = true;
            for e in 0..n {
                let got = hip.read_address(mp.table[e], per).expect("expert readback");
                bytes_ok &= got == data[e * per..(e + 1) * per];
                if mp.table_on_host[e] {
                    home_ok &= mp.table[e] == mp.home + e * per;
                }
            }
            MatCheck {
                layer: mp.layer,
                matrix: mp.matrix,
                on_host: mp.table_on_host.clone(),
                dev_ok: dev == mp.table,
                bytes_ok,
                home_ok,
            }
        })
        .collect()
}

/// The residency of the gate tables (`!on_host`) of a report, layer-major.
fn mask_from_tables(report: &PlacementReport, n_layer: usize, n_expert: usize) -> Vec<bool> {
    let mut mask = vec![false; n_layer * n_expert];
    for mp in report.mats.iter().filter(|m| m.matrix == 0) {
        for (e, &on_host) in mp.table_on_host.iter().enumerate() {
            mask[mp.layer * n_expert + e] = !on_host;
        }
    }
    mask
}

/// Runs the events on a fresh device with `spec`, and reports.
fn drive(
    arch: Arch,
    set: &GgufSet,
    n_layer: usize,
    n_expert: usize,
    spec: &Spec,
    events: &[Ev],
) -> Trace {
    let hip = load_hip(spec);
    let mut m = load(arch, hip, set, n_layer);
    let mut t = Trace {
        logits: Vec::new(),
        routes: Vec::new(),
        resizes: Vec::new(),
        report: PlacementReport::default(),
        mats: Vec::new(),
        mask_table: Vec::new(),
        mask_report: Vec::new(),
    };
    let mut pos = 0usize;
    for ev in events {
        match ev {
            Ev::Req { prefill, fwd } => {
                if *prefill > 0 {
                    m.prefill(&TOKENS[pos..pos + prefill]);
                    pos += prefill;
                }
                for _ in 0..*fwd {
                    t.logits.push(m.forward(TOKENS[pos]));
                    pos += 1;
                }
                t.routes.push(m.routes());
            }
            Ev::Resize {
                op,
                counts,
                amount,
                hold,
                fail,
            } => {
                let before = m.hip().expert_placement_report();
                if *fail {
                    m.hip().fail_segment_alloc_after(1);
                }
                let live0 = strata_hip::live_device_buffers();
                let made0 = strata_hip::device_buffers_made();
                strata_hip::record_device_events(true);
                let scope = if *hold {
                    Some(m.hip().begin_request())
                } else {
                    None
                };
                let result = match op {
                    Op::Shrink => m.shrink(counts, *amount),
                    Op::Grow => m.grow(counts, *amount),
                };
                drop(scope);
                let live1 = strata_hip::live_device_buffers();
                let made1 = strata_hip::device_buffers_made();
                let events = strata_hip::take_device_events();
                strata_hip::record_device_events(false);
                let after = m.hip().expert_placement_report();
                t.resizes.push(Resized {
                    result,
                    before,
                    after,
                    live: (live0, live1),
                    made: (made0, made1),
                    events,
                    offloaded: m.hip().offloaded_expert_bytes(),
                });
            }
        }
    }
    let report = m.hip().expert_placement_report();
    t.mats = mat_checks(m.hip(), set, &report);
    t.mask_table = mask_from_tables(&report, n_layer, n_expert);
    t.mask_report = mask_of(&report.resident, n_layer, n_expert);
    t.report = report;
    t
}

/// Asserts two runs are bit-identical: every logit of every forward.
fn same_logits(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: forward count");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.len(), y.len(), "{what}: step {i} length");
        let bad = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(bad, 0, "{what}: step {i} has {bad} logits that differ");
    }
}

/// The checks every placement after a resize must pass: the tables are a fresh load's, and the bytes are right.
fn assert_fresh_placement(after: &Trace, fresh: &Trace, mask: &[bool], what: &str) {
    assert_eq!(
        after.mask_table, mask,
        "{what}: the tables hold the expected residents"
    );
    assert_eq!(
        after.mask_report, mask,
        "{what}: the report's resident list agrees with the tables"
    );
    assert_eq!(
        fresh.mask_table, mask,
        "{what}: the fresh load holds the same residents"
    );
    assert_eq!(after.mats.len(), fresh.mats.len(), "{what}: matrix count");
    for (a, f) in after.mats.iter().zip(&fresh.mats) {
        assert_eq!(
            (a.layer, a.matrix),
            (f.layer, f.matrix),
            "{what}: matrix order"
        );
        assert_eq!(
            a.on_host, f.on_host,
            "{what}: layer {} {}: the host/device split",
            a.layer, a.matrix
        );
    }
    for m in after.mats.iter().chain(&fresh.mats) {
        assert!(
            m.dev_ok,
            "{what}: layer {} matrix {}: the device table is not the host map",
            m.layer, m.matrix
        );
        assert!(
            m.bytes_ok,
            "{what}: layer {} matrix {}: an entry's bytes differ from the file",
            m.layer, m.matrix
        );
        assert!(
            m.home_ok,
            "{what}: layer {} matrix {}: a home entry is not home + e * per_expert",
            m.layer, m.matrix
        );
    }
}

/// The residents `after` holds that `before` did not, and the reverse.
type Pairs = Vec<(u16, u16)>;

fn diff_sets(before: &[(u16, u16)], after: &[(u16, u16)]) -> (Pairs, Pairs) {
    let added = after
        .iter()
        .copied()
        .filter(|p| !before.contains(p))
        .collect();
    let removed = before
        .iter()
        .copied()
        .filter(|p| !after.contains(p))
        .collect();
    (added, removed)
}

/// (1) A shrink by one segment's bytes frees the segment the pure rule picks, and nothing else.
fn shrink_frees_one_segment(arch: Arch, quant: Quant) {
    let (set, n_layer) = fixture_set(arch, quant);
    let n_expert = n_experts(&set);
    let what = format!("{arch:?} {quant:?}");
    assert_uniform_slots(&set, n_layer, &what);
    let spec = placed_spec(&set, n_layer, n_expert, 2);
    let seg_bytes = 2 * slot_bytes(&set, 0);

    let reference = drive(arch, &set, n_layer, n_expert, &spec, &[req1(), req2()]);
    let mask0 = mask_of(&reference.report.resident, n_layer, n_expert);
    assert_eq!(
        mask0.iter().filter(|&&r| r).count(),
        n_layer * n_expert / 2,
        "{what}: premise: the start placement holds half the experts"
    );
    // the counts of the first request, which the resize is given (the run is deterministic, so they are the same)
    let counts = reference.routes[0].clone();
    let segs = segments_of(&set, &mask0, n_layer, n_expert, 2);
    let victims = plan_shrink(&counts, n_expert, &segs, seg_bytes);
    assert_eq!(
        victims.len(),
        1,
        "{what}: premise: one segment's bytes is one segment"
    );
    let mut want: Vec<(usize, usize)> = segs
        .iter()
        .filter(|s| victims.contains(&(s.layer, s.index)))
        .flat_map(|s| s.experts.iter().map(move |&e| (s.layer, e)))
        .collect();
    want.sort_unstable();
    assert_eq!(
        want.len(),
        2,
        "{what}: premise: a segment holds two experts"
    );

    let a = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec,
        &[
            req1(),
            Ev::Resize {
                op: Op::Shrink,
                counts: counts.clone(),
                amount: seg_bytes,
                hold: false,
                fail: false,
            },
            req2(),
        ],
    );
    let r = &a.resizes[0];
    let rep = r.result.as_ref().expect("the shrink");
    assert_eq!(rep.segments_freed, 1, "{what}: one segment freed");
    assert_eq!(
        rep.freed_bytes, seg_bytes,
        "{what}: the freed bytes are one segment's"
    );
    let mut got = rep.demoted.clone();
    got.sort_unstable();
    assert_eq!(
        got, want,
        "{what}: the demoted experts are the pure rule's victim segment"
    );
    assert_eq!(
        rep.demoted.len(),
        2,
        "{what}: the demoted experts are the segment's"
    );

    // the residency: the old set minus exactly the demoted experts, and no other expert changed
    let before_set = resident_set(&r.before);
    let after_set = resident_set(&r.after);
    let (added, removed) = diff_sets(&before_set, &after_set);
    assert!(
        added.is_empty(),
        "{what}: a shrink adds no resident: {added:?}"
    );
    let mut removed_sorted = removed.clone();
    removed_sorted.sort_unstable();
    assert_eq!(
        removed_sorted,
        want.iter()
            .map(|&(l, e)| (l as u16, e as u16))
            .collect::<Vec<_>>(),
        "{what}: the resident set lost exactly the demoted experts"
    );
    let mask1 = mask_of(&after_set, n_layer, n_expert);
    assert_eq!(
        a.mask_table, mask1,
        "{what}: the tables agree with the report"
    );
    assert_eq!(
        a.mask_report, mask1,
        "{what}: the report agrees with itself"
    );

    // the order of a shrink (ADR 0021 D7): every table upload, then a stream sync, and only then the first free, so no kernel
    // can read a freed slot. A shrink that frees before the upload or before the sync fails here.
    let last_upload = r.events.iter().rposition(|&e| e == "upload");
    let first_free = r.events.iter().position(|&e| e == "free");
    let (Some(last_upload), Some(first_free)) = (last_upload, first_free) else {
        panic!(
            "{what}: a shrink with a victim records an upload and a free: {:?}",
            r.events
        );
    };
    assert!(
        first_free > last_upload,
        "{what}: a segment was freed before the last table upload: {:?}",
        r.events
    );
    assert!(
        r.events[last_upload..first_free].contains(&"sync"),
        "{what}: no stream sync between the last upload and the first free: {:?}",
        r.events
    );
    assert_eq!(
        r.events.iter().filter(|&&e| e == "free").count(),
        3 * rep.segments_freed,
        "{what}: three frees per freed segment: {:?}",
        r.events
    );
    // a shrink allocates nothing at any moment: the gross count of buffers made does not move (the net count alone would not
    // see an allocation that is freed again inside the call)
    assert_eq!(
        r.made.0, r.made.1,
        "{what}: a shrink allocated a device buffer"
    );
    // the device allocations: three matrices per segment, freed (never allocated), and never a rise
    assert!(
        r.live.1 <= r.live.0,
        "{what}: the device buffers rose during a shrink ({} -> {})",
        r.live.0,
        r.live.1
    );
    assert_eq!(
        r.live.0 - r.live.1,
        3 * rep.segments_freed as i64,
        "{what}: three device buffers per freed segment (one per matrix)"
    );

    // the bytes: the report's totals are the placement's, and the offloaded bytes are the non-resident experts'
    let dev_after = device_bytes(&r.after);
    assert_eq!(
        rep.resident_bytes, dev_after,
        "{what}: the resident bytes are the segments' allocations"
    );
    assert_eq!(
        rep.resident_bytes,
        device_bytes(&r.before) - seg_bytes,
        "{what}: the resident bytes fell by the freed segment"
    );
    assert_eq!(
        rep.offloaded,
        offloaded_of(&set, n_layer, n_expert, &mask1),
        "{what}: the offloaded bytes are the non-resident experts' stored bytes"
    );
    assert_eq!(
        r.offloaded, rep.offloaded,
        "{what}: the Hip-level offloaded bytes follow the report"
    );

    // the bytes behind every table entry, the device tables, and a fresh load of the same residents
    for m in &a.mats {
        assert!(
            m.dev_ok && m.bytes_ok && m.home_ok,
            "{what}: layer {} matrix {} after the shrink: table or bytes wrong",
            m.layer,
            m.matrix
        );
    }
    let fresh = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec_for(&set, n_layer, n_expert, &mask1),
        &[req1(), req2()],
    );
    assert_fresh_placement(&a, &fresh, &mask1, &format!("{what} after the shrink"));

    // the output: request 2 after the shrink equals the run with no resize
    same_logits(
        &a.logits,
        &reference.logits,
        &format!("{what}: the shrink against no resize"),
    );
}

/// (2) A grow from a quarter placement adds the segments the pure rule offers, step by step, within its byte bound.
fn grow_adds_two_segments(arch: Arch, quant: Quant) {
    let (set, n_layer) = fixture_set(arch, quant);
    let n_expert = n_experts(&set);
    let what = format!("{arch:?} {quant:?}");
    assert_uniform_slots(&set, n_layer, &what);
    let spec = placed_spec(&set, n_layer, n_expert, 4);
    let seg_bytes = 2 * slot_bytes(&set, 0);

    let reference = drive(arch, &set, n_layer, n_expert, &spec, &[req1(), req2()]);
    let mask0 = mask_of(&reference.report.resident, n_layer, n_expert);
    assert_eq!(
        mask0.iter().filter(|&&r| r).count(),
        n_layer * n_expert / 4,
        "{what}: premise: the start placement holds a quarter of the experts"
    );
    let counts = reference.routes[0].clone();
    let max = 2 * seg_bytes;
    let expected = simulate_grow(
        &counts,
        n_expert,
        grow_layers(&set, &mask0, n_layer, n_expert, seg_bytes),
        max,
    );
    assert_eq!(
        expected.len(),
        4,
        "{what}: premise: two segments of two experts each"
    );

    let a = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec,
        &[
            req1(),
            Ev::Resize {
                op: Op::Grow,
                counts: counts.clone(),
                amount: max,
                hold: false,
                fail: false,
            },
            req2(),
        ],
    );
    let r = &a.resizes[0];
    let rep = r.result.as_ref().expect("the grow");
    assert_eq!(rep.segments_added, 2, "{what}: two segments added");
    assert_eq!(
        rep.promoted, expected,
        "{what}: the promoted experts are the pure rule's, in its order"
    );
    assert_eq!(
        rep.added_bytes,
        2 * seg_bytes,
        "{what}: the added bytes are two segments'"
    );
    assert!(
        rep.added_bytes <= max,
        "{what}: the grow stays within its bound"
    );
    assert_eq!(
        rep.stopped, None,
        "{what}: no segment stopped the grow early"
    );

    // the device allocations: three per segment added, never a fall
    assert!(
        r.live.1 >= r.live.0,
        "{what}: the device buffers fell during a grow"
    );
    assert_eq!(
        r.live.1 - r.live.0,
        3 * rep.segments_added as i64,
        "{what}: three device buffers per added segment (one per matrix)"
    );

    // the residency: every promoted expert is resident now and was not before; nothing else changed
    let before_set = resident_set(&r.before);
    let after_set = resident_set(&r.after);
    let (added, removed) = diff_sets(&before_set, &after_set);
    let mut want_added: Vec<(u16, u16)> = expected
        .iter()
        .map(|&(l, e)| (l as u16, e as u16))
        .collect();
    want_added.sort_unstable();
    let mut added_sorted = added.clone();
    added_sorted.sort_unstable();
    assert_eq!(
        added_sorted, want_added,
        "{what}: the new residents are the promoted experts"
    );
    assert!(
        removed.is_empty(),
        "{what}: a grow removes no resident: {removed:?}"
    );
    let mask1 = mask_of(&after_set, n_layer, n_expert);
    for &(l, e) in &expected {
        assert!(
            !mask0[l * n_expert + e],
            "{what}: promoted ({l},{e}) was resident before"
        );
        assert!(
            mask1[l * n_expert + e],
            "{what}: promoted ({l},{e}) is not resident after"
        );
    }
    assert_eq!(
        a.mask_table, mask1,
        "{what}: the tables agree with the report"
    );
    assert_eq!(
        a.mask_report, mask1,
        "{what}: the report agrees with itself"
    );

    // the bytes and the offloaded count
    assert_eq!(
        rep.resident_bytes,
        device_bytes(&r.after),
        "{what}: the resident bytes are the segments' allocations"
    );
    assert_eq!(
        rep.resident_bytes,
        device_bytes(&r.before) + rep.added_bytes,
        "{what}: the resident bytes rose by the added segments"
    );
    assert_eq!(
        rep.offloaded,
        offloaded_of(&set, n_layer, n_expert, &mask1),
        "{what}: the offloaded bytes are the non-resident experts' stored bytes"
    );

    let fresh = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec_for(&set, n_layer, n_expert, &mask1),
        &[req1(), req2()],
    );
    assert_fresh_placement(&a, &fresh, &mask1, &format!("{what} after the grow"));
    same_logits(
        &a.logits,
        &reference.logits,
        &format!("{what}: the grow against no resize"),
    );
}

/// (3) A shrink by one segment, then a grow within the freed bytes: the device bytes and the residency size come back.
fn shrink_then_grow_restores_the_bytes(arch: Arch, quant: Quant) {
    let (set, n_layer) = fixture_set(arch, quant);
    let n_expert = n_experts(&set);
    let what = format!("{arch:?} {quant:?}");
    assert_uniform_slots(&set, n_layer, &what);
    let spec = placed_spec(&set, n_layer, n_expert, 2);
    let seg_bytes = 2 * slot_bytes(&set, 0);

    let reference = drive(arch, &set, n_layer, n_expert, &spec, &[req1(), req2()]);
    let counts = reference.routes[0].clone();
    let a = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec,
        &[
            req1(),
            Ev::Resize {
                op: Op::Shrink,
                counts: counts.clone(),
                amount: seg_bytes,
                hold: false,
                fail: false,
            },
            Ev::Resize {
                op: Op::Grow,
                counts: counts.clone(),
                amount: seg_bytes,
                hold: false,
                fail: false,
            },
            req2(),
        ],
    );
    let shrink = &a.resizes[0];
    let grow = &a.resizes[1];
    let s = shrink.result.as_ref().expect("the shrink");
    let g = grow.result.as_ref().expect("the grow");
    assert_eq!(s.segments_freed, 1, "{what}: the shrink frees one segment");
    assert_eq!(g.segments_added, 1, "{what}: the grow adds one segment");
    assert_eq!(
        g.added_bytes, s.freed_bytes,
        "{what}: the grow re-allocates exactly what the shrink freed"
    );
    assert_eq!(
        device_bytes(&grow.after),
        device_bytes(&reference.report),
        "{what}: the device bytes are back to the start placement's"
    );
    assert_eq!(
        resident_set(&grow.after).len(),
        resident_set(&reference.report).len(),
        "{what}: the residency size is back to the start placement's"
    );
    assert_eq!(
        shrink.live.0 - shrink.live.1,
        3,
        "{what}: the shrink frees three buffers"
    );
    assert_eq!(
        grow.live.1 - grow.live.0,
        3,
        "{what}: the grow allocates three buffers"
    );

    let mask2 = mask_of(&resident_set(&grow.after), n_layer, n_expert);
    assert_eq!(
        a.mask_table, mask2,
        "{what}: the tables agree with the report"
    );
    let fresh = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec_for(&set, n_layer, n_expert, &mask2),
        &[req1(), req2()],
    );
    assert_fresh_placement(&a, &fresh, &mask2, &format!("{what} after shrink and grow"));
    same_logits(
        &a.logits,
        &reference.logits,
        &format!("{what}: shrink then grow against no resize"),
    );
}

#[test]
// covers S08-R016
fn a_shrink_frees_whole_segments_and_the_output_does_not_change() {
    if !hip_or_skip("a_shrink_frees_whole_segments_and_the_output_does_not_change") {
        return;
    }
    for arch in ARCHS {
        for quant in [Quant::Plain, Quant::Mixed] {
            shrink_frees_one_segment(arch, quant);
        }
    }
}

#[test]
// covers S08-R016
fn a_grow_adds_one_segment_per_step_and_the_output_does_not_change() {
    if !hip_or_skip("a_grow_adds_one_segment_per_step_and_the_output_does_not_change") {
        return;
    }
    for arch in ARCHS {
        for quant in [Quant::Plain, Quant::Mixed] {
            grow_adds_two_segments(arch, quant);
        }
    }
}

#[test]
// covers S08-R016
fn a_shrink_then_a_grow_restores_the_placement_bytes_and_the_logits() {
    if !hip_or_skip("a_shrink_then_a_grow_restores_the_placement_bytes_and_the_logits") {
        return;
    }
    for arch in ARCHS {
        shrink_then_grow_restores_the_bytes(arch, Quant::Plain);
    }
}

/// (4) A resize while a request is open is refused with `RequestOpen`, and the placement and the buffers do not change.
#[test]
// covers S08-R016
fn a_resize_while_a_request_is_open_is_refused_and_changes_nothing() {
    if !hip_or_skip("a_resize_while_a_request_is_open_is_refused_and_changes_nothing") {
        return;
    }
    let arch = Arch::Qwen3;
    let (set, n_layer) = fixture_set(arch, Quant::Plain);
    let n_expert = n_experts(&set);
    let spec = placed_spec(&set, n_layer, n_expert, 2);
    let seg_bytes = 2 * slot_bytes(&set, 0);
    let reference = drive(arch, &set, n_layer, n_expert, &spec, &[req1(), req2()]);
    let counts = reference.routes[0].clone();
    let a = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec,
        &[
            req1(),
            Ev::Resize {
                op: Op::Shrink,
                counts: counts.clone(),
                amount: seg_bytes,
                hold: true,
                fail: false,
            },
            Ev::Resize {
                op: Op::Grow,
                counts: counts.clone(),
                amount: seg_bytes,
                hold: true,
                fail: false,
            },
            req2(),
        ],
    );
    for (i, r) in a.resizes.iter().enumerate() {
        assert!(
            matches!(&r.result, Err(HipError::RequestOpen(_))),
            "resize {i} while a request is open: {:?}",
            r.result
        );
        assert_eq!(
            r.before, r.after,
            "resize {i}: the placement report did not change"
        );
        assert_eq!(
            r.live.0, r.live.1,
            "resize {i}: the device buffers did not change"
        );
    }
    // addresses differ between two runs (separate allocations), so compare the placement's content, not its pointers
    assert_eq!(
        resident_set(&a.report),
        resident_set(&reference.report),
        "the residents at the end are the start placement's"
    );
    assert_eq!(
        device_bytes(&a.report),
        device_bytes(&reference.report),
        "the device bytes at the end are the start placement's"
    );
    assert_eq!(
        a.report.offloaded_bytes, reference.report.offloaded_bytes,
        "the offloaded bytes at the end are the start placement's"
    );
    assert_eq!(
        a.mats.iter().map(|m| m.on_host.clone()).collect::<Vec<_>>(),
        reference
            .mats
            .iter()
            .map(|m| m.on_host.clone())
            .collect::<Vec<_>>(),
        "the host/device split at the end is the start placement's"
    );
    assert!(
        a.mats.iter().all(|m| m.dev_ok && m.bytes_ok && m.home_ok),
        "the tables and bytes at the end are right"
    );
    same_logits(
        &a.logits,
        &reference.logits,
        "the refused resizes against no resize",
    );
}

/// (5) A grow whose first segment cannot be allocated is refused with an error, and changes nothing.
#[test]
// covers S08-R016
fn a_grow_that_cannot_allocate_its_first_segment_is_refused_and_changes_nothing() {
    if !hip_or_skip("a_grow_that_cannot_allocate_its_first_segment_is_refused_and_changes_nothing")
    {
        return;
    }
    let arch = Arch::Qwen3;
    let (set, n_layer) = fixture_set(arch, Quant::Plain);
    let n_expert = n_experts(&set);
    let spec = placed_spec(&set, n_layer, n_expert, 4);
    let seg_bytes = 2 * slot_bytes(&set, 0);
    let reference = drive(arch, &set, n_layer, n_expert, &spec, &[req1(), req2()]);
    let counts = reference.routes[0].clone();
    let a = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec,
        &[
            req1(),
            Ev::Resize {
                op: Op::Grow,
                counts: counts.clone(),
                amount: 2 * seg_bytes,
                hold: false,
                fail: true,
            },
            req2(),
        ],
    );
    let r = &a.resizes[0];
    let e = match &r.result {
        Ok(rep) => panic!("the grow must fail, it made {rep:?}"),
        Err(e) => e,
    };
    assert!(
        !matches!(e, HipError::RequestOpen(_) | HipError::Invalid(_)),
        "the failed allocation is a device error, not a refusal of the state: {e:?}"
    );
    assert_eq!(r.before, r.after, "the placement report did not change");
    assert_eq!(r.live.0, r.live.1, "the device buffers did not change");
    same_logits(
        &a.logits,
        &reference.logits,
        "the refused grow against no resize",
    );
}

/// (6) A resize on a model that is not placed per expert is refused with `Invalid`.
#[test]
// covers S08-R016
fn a_resize_on_a_model_that_is_not_placed_per_expert_is_refused() {
    if !hip_or_skip("a_resize_on_a_model_that_is_not_placed_per_expert_is_refused") {
        return;
    }
    let arch = Arch::Qwen3;
    let (set, n_layer) = fixture_set(arch, Quant::Plain);
    let n_expert = n_experts(&set);
    let hip = load_hip(&Spec::Default);
    let mut m = load(arch, hip, &set, n_layer);
    let counts = vec![1u64; n_layer * n_expert];
    let before = m.hip().expert_placement_report();
    let e = m
        .shrink(&counts, 1)
        .expect_err("no placement, nothing to shrink");
    assert!(matches!(e, HipError::Invalid(_)), "shrink: {e:?}");
    let e = m
        .grow(&counts, 1)
        .expect_err("no placement, nothing to grow");
    assert!(matches!(e, HipError::Invalid(_)), "grow: {e:?}");
    assert_eq!(
        m.hip().expert_placement_report(),
        before,
        "the refused resizes changed nothing"
    );
}

/// (7) A shrink of more than everything frees every segment, and the model still runs with every expert on its home.
#[test]
// covers S08-R016
fn a_shrink_of_more_than_everything_frees_every_segment_and_the_model_still_runs() {
    if !hip_or_skip("a_shrink_of_more_than_everything_frees_every_segment_and_the_model_still_runs")
    {
        return;
    }
    let arch = Arch::Qwen3;
    let (set, n_layer) = fixture_set(arch, Quant::Plain);
    let n_expert = n_experts(&set);
    let spec = placed_spec(&set, n_layer, n_expert, 2);
    let reference = drive(arch, &set, n_layer, n_expert, &spec, &[req1(), req2()]);
    let counts = reference.routes[0].clone();
    let a = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec,
        &[
            req1(),
            Ev::Resize {
                op: Op::Shrink,
                counts: counts.clone(),
                amount: u64::MAX,
                hold: false,
                fail: false,
            },
            req2(),
        ],
    );
    let r = &a.resizes[0];
    let rep = r.result.as_ref().expect("the shrink");
    let segs = segment_count(&r.before);
    assert!(segs > 0, "premise: the start placement holds segments");
    assert_eq!(rep.segments_freed, segs, "every segment is freed");
    assert_eq!(
        rep.demoted.len(),
        n_layer * n_expert / 2,
        "every resident is demoted"
    );
    assert_eq!(rep.resident_bytes, 0, "no device bytes are left");
    assert_eq!(
        device_bytes(&r.after),
        0,
        "the report holds no device segment"
    );
    assert!(resident_set(&r.after).is_empty(), "no resident is left");
    assert_eq!(
        rep.offloaded,
        offloaded_of(&set, n_layer, n_expert, &vec![false; n_layer * n_expert]),
        "every expert is offloaded"
    );
    assert_eq!(
        r.live.0 - r.live.1,
        3 * segs as i64,
        "three device buffers per freed segment"
    );
    assert!(
        a.mats.iter().all(|m| m.on_host.iter().all(|&h| h)),
        "every table entry points at its home"
    );
    assert!(
        a.mats.iter().all(|m| m.dev_ok && m.bytes_ok && m.home_ok),
        "the device tables and the homes are right after the shrink"
    );
    same_logits(
        &a.logits,
        &reference.logits,
        "the model with every expert at its home against no resize",
    );
}
