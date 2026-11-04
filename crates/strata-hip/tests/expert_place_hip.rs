//! The per-expert placement on the HIP backend (ADR 0021 stage 2): each device layer's experts placed one by one from a
//! profile, with segments, pinned homes and the pointer table. Synthetic fixtures; skips without a HIP device.
//!
//! What is checked:
//! - (a) placement invariance: for seeded random profiles and budgets (all resident, none resident, random masks, a
//!   skewed profile), the logits of every step are bit-equal to the default per-tensor placement, on all five
//!   architectures, with partial residency actually reached;
//! - (c) the published table equals the plan the test computes from its own inputs: the resident set, the home address
//!   of every non-resident expert, and the slot layout inside each segment;
//! - (d) the bytes of the device segments equal the planner's padded `resident_bytes`, exactly;
//! - (e) refusals: a profile of the wrong dimensions, no expert budget, homes that do not fit host memory, and the
//!   stage 1 test switch together with a profile;
//! - (f) the hit, miss and read counts (D9) on a mixed layer equal the route counts times the placement, and the two
//!   readers do not lose counts from each other;
//! - the default path (no profile) builds no placement.
//!
//! Placement invariance is checked against the device's own default path (bit-exact), not against the CPU engine: the
//! output does not depend on where an expert lives, so any difference is a placement bug.

#![allow(missing_docs)]

/// xorshift64*: the GPU fixture suite's generator (the fixture reads it as `super::Rng`).
pub struct Rng(u64);

impl Rng {
    /// A uniform value in -1..1 (the fixtures' generator).
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

impl Rng {
    /// A value in `0..n` (`n` at least 1).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
}

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;
#[path = "../../strata-gpu/tests/common/qwen35.rs"]
mod qwen35;
#[path = "../../strata-gpu/tests/common/qwen4.rs"]
mod qwen4;

use std::collections::HashSet;

use fixture::{Cfg, Family};
use qwen4::{Cfg4, Kinds4};
use qwen35::Cfg35;
use strata_engine::expert_plan::{self, Profile};
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::WeightKind;
use strata_hip::expert_place::{self, PlacementReport};
use strata_hip::model4::HipQwen4;
use strata_hip::model35::HipQwen35;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::qwen3moe::HipQwen3Moe;
use strata_hip::{ExpertStats, ExpertTableLayout, Hip, HipError};

/// The block bytes of K-quant and IQ rows (the generator of `exact_kernels_hip.rs`, with finite scales).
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

const TOKENS: [u32; 13] = [5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58];
/// The prompt fed as one prefill (the chunked paths); the rest is fed one token at a time.
const PREFILL: usize = 8;
const CTX: usize = 64;
const MATS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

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

/// The weight kinds of the fixture: the exact F32 projections and experts, or the K-quant and IQ mixes.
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

/// A qwen3moe file whose routed matrices are not a multiple of 256 bytes per expert (width 96, Q8_0, 34-byte blocks):
/// the per-expert stride is padded, and the unpadded stride would misalign the slots (the alignment check).
fn unaligned_set() -> (GgufSet, usize) {
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        e: 96,
        nff: 96,
        ..Cfg::base(Family::Qwen3Moe, 17)
    };
    (
        GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf"),
        cfg.n_layer,
    )
}

/// The stored bytes of one expert of a routed tensor, and its padded slot stride.
fn geometry(set: &GgufSet, name: &str) -> (usize, usize) {
    let info = set.tensor_info(name).expect("routed tensor");
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    let per = rows * (cols / info.ty.block_elems()) * info.ty.block_bytes();
    (per, per.next_multiple_of(256))
}

/// The stored bytes of one expert of all three matrices of `layer` (the host bytes a miss reads).
fn host_bytes(set: &GgufSet, layer: usize) -> u64 {
    MATS.iter()
        .map(|m| geometry(set, &format!("blk.{layer}.{m}.weight")).0 as u64)
        .sum()
}

/// The padded slot bytes of one expert of `layer` (what the planner charges): the three padded strides.
fn slot_bytes(set: &GgufSet, layer: usize) -> u64 {
    MATS.iter()
        .map(|m| geometry(set, &format!("blk.{layer}.{m}.weight")).1 as u64)
        .sum()
}

/// The residents the planner keeps for `budget`, computed here from the test's own inputs (not the loader's).
fn expected_resident(set: &GgufSet, profile: &Profile, budget: u64) -> Vec<(u16, u16)> {
    let bytes = |l: u16| slot_bytes(set, l as usize);
    expert_plan::plan(budget, u64::MAX, profile, &bytes, None).resident
}

/// A profile that ranks every expert of every layer, by seeded counts (all counts positive, so all are ranked).
fn random_profile(n_layer: usize, n_expert: usize, seed: u64) -> Profile {
    let mut rng = Rng::new(seed);
    let counts: Vec<u64> = (0..n_layer * n_expert)
        .map(|_| rng.below(1000) + 1)
        .collect();
    Profile::from_counts(n_layer as u32, n_expert as u32, 0, &counts)
}

/// A profile whose first two experts of each layer are much hotter than the rest.
fn skewed_profile(n_layer: usize, n_expert: usize, seed: u64) -> Profile {
    let mut rng = Rng::new(seed);
    let counts: Vec<u64> = (0..n_layer * n_expert)
        .map(|i| {
            if i % n_expert < 2 {
                100_000 + rng.below(1000)
            } else {
                rng.below(50) + 1
            }
        })
        .collect();
    Profile::from_counts(n_layer as u32, n_expert as u32, 0, &counts)
}

/// The total padded bytes of every expert of every layer.
fn all_slot_bytes(set: &GgufSet, n_layer: usize, n_expert: usize) -> u64 {
    (0..n_layer).map(|l| slot_bytes(set, l)).sum::<u64>() * n_expert as u64
}

/// A segment of `slots` slots of the first layer (all layers of a fixture share their shape).
fn segment_for(set: &GgufSet, slots: u64) -> u64 {
    slots * slot_bytes(set, 0)
}

/// One placement the run asks for.
#[derive(Clone)]
enum Spec {
    /// No profile, no budget: the per-tensor placement (the default path).
    Default,
    /// Per-expert placement: the budget, the profile and the segment size.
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

/// One run: the logits of each fed token after the prefill, and what the loader published.
struct Run {
    steps: Vec<Vec<f32>>,
    report: PlacementReport,
    placed: bool,
    tables: u64,
    /// qwen3moe only: whether its expert-bucketed prefill is eligible, and the offloaded bytes (its gate is
    /// `offloaded > 0 && eligible`, ADR 0021 D8).
    bucket: Option<(bool, u64)>,
}

/// Loads `set` on a fresh device with `spec`, feeds the tokens, and reports.
fn run(arch: Arch, set: &GgufSet, n_layer: usize, spec: &Spec) -> Run {
    run_on(arch, set, n_layer, load_hip(spec))
}

/// As [`run`], on a handle the caller has prepared (the fault switches of S08-R015 are armed on it before the load).
fn run_on(arch: Arch, set: &GgufSet, n_layer: usize, hip: Hip) -> Run {
    let mut steps = Vec::new();
    match arch {
        Arch::Qwen3 => {
            let mut m = HipQwen3Moe::load_split(hip, set, CTX, n_layer).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            Run {
                steps,
                report: m.hip().expert_placement_report(),
                placed: m.hip().expert_placed(),
                tables: m.hip().expert_tables_built(),
                bucket: Some((m.expert_bucketed(), m.offloaded_bytes())),
            }
        }
        Arch::Qwen2 | Arch::Mixtral => {
            let fam = if arch == Arch::Qwen2 {
                MoeFamily::Qwen2
            } else {
                MoeFamily::Mixtral
            };
            let mut m = HipMoe::load_split(hip, set, CTX, n_layer, fam).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            Run {
                steps,
                report: m.hip().expert_placement_report(),
                placed: m.hip().expert_placed(),
                tables: m.hip().expert_tables_built(),
                bucket: None,
            }
        }
        Arch::Qwen35 => {
            let mut m = HipQwen35::load_split(hip, set, CTX, n_layer).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            Run {
                steps,
                report: m.hip().expert_placement_report(),
                placed: m.hip().expert_placed(),
                tables: m.hip().expert_tables_built(),
                bucket: None,
            }
        }
        Arch::Qwen4 => {
            let mask = vec![true; n_layer];
            let mut m = HipQwen4::load_split(hip, set, CTX, &mask).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            Run {
                steps,
                report: m.hip().expert_placement_report(),
                placed: m.hip().expert_placed(),
                tables: m.hip().expert_tables_built(),
                bucket: None,
            }
        }
    }
}

/// Loads only, and reports the load's error (the refusals).
fn load_error(arch: Arch, hip: Hip, set: &GgufSet, n_layer: usize) -> Option<HipError> {
    let r = match arch {
        Arch::Qwen3 => HipQwen3Moe::load_split(hip, set, CTX, n_layer).map(|_| ()),
        Arch::Qwen2 => HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Qwen2).map(|_| ()),
        Arch::Mixtral => HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Mixtral).map(|_| ()),
        Arch::Qwen35 => HipQwen35::load_split(hip, set, CTX, n_layer).map(|_| ()),
        Arch::Qwen4 => {
            let mask = vec![true; n_layer];
            HipQwen4::load_split(hip, set, CTX, &mask).map(|_| ())
        }
    };
    r.err()
}

/// Asserts two runs are bit-identical: every logit of every step.
fn same(a: &Run, b: &Run, what: &str) {
    assert_eq!(a.steps.len(), b.steps.len(), "{what}: step count");
    for (i, (x, y)) in a.steps.iter().zip(&b.steps).enumerate() {
        assert_eq!(x.len(), y.len(), "{what}: step {i} length");
        let bad = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(bad, 0, "{what}: step {i} has {bad} logits that differ");
    }
}

/// The placements a fixture is run under: all resident, none resident, random masks and a skewed profile. The budgets
/// and profiles are seeded, so a failure reproduces.
fn specs_for(set: &GgufSet, n_layer: usize, n_expert: usize) -> Vec<(String, Spec)> {
    let total = all_slot_bytes(set, n_layer, n_expert);
    let segment = segment_for(set, 3);
    let mut out = vec![(
        "all resident".to_string(),
        Spec::Placed {
            budget: total * 2,
            profile: random_profile(n_layer, n_expert, 1),
            segment,
        },
    )];
    out.push((
        "none resident".to_string(),
        Spec::Placed {
            budget: 0,
            profile: random_profile(n_layer, n_expert, 2),
            segment,
        },
    ));
    for seed in [3u64, 4, 5] {
        let mut rng = Rng::new(seed);
        let budget = rng.below(total);
        out.push((
            format!("random profile {seed}, budget {budget}"),
            Spec::Placed {
                budget,
                profile: random_profile(n_layer, n_expert, seed),
                segment,
            },
        ));
    }
    out.push((
        "skewed profile, a third of the experts".to_string(),
        Spec::Placed {
            budget: total / 3,
            profile: skewed_profile(n_layer, n_expert, 6),
            segment,
        },
    ));
    out
}

/// (c, d): the published placement equals the test's own plan, and its bytes are the planner's.
fn check_placement(
    set: &GgufSet,
    n_layer: usize,
    n_expert: usize,
    spec: &Spec,
    report: &PlacementReport,
) {
    let Spec::Placed {
        budget,
        profile,
        segment,
    } = spec
    else {
        panic!("a placed run is expected");
    };
    let expected = expected_resident(set, profile, *budget);
    assert_eq!(
        report.resident, expected,
        "the resident set published by the loader is the plan's prefix"
    );
    let mut alloc_total = 0u64;
    for m in &report.mats {
        let l = m.layer;
        let mat_name = format!("blk.{l}.{}.weight", MATS[m.matrix]);
        let (per, stride) = geometry(set, &mat_name);
        assert_eq!(m.per_expert, per, "{mat_name}: stored bytes per expert");
        assert_eq!(m.stride, stride, "{mat_name}: padded stride");
        assert_eq!(m.table.len(), n_expert, "{mat_name}: one entry per expert");
        // the slot of each resident expert of this layer, in the plan's order
        let layer_slots: Vec<(usize, usize)> = expected
            .iter()
            .filter(|&&(el, _)| el as usize == l)
            .enumerate()
            .map(|(i, &(_, e))| (i, e as usize))
            .collect();
        let resident: HashSet<usize> = layer_slots.iter().map(|&(_, e)| e).collect();
        let k = expert_place::slots_per_segment(*segment, slot_bytes(set, l));
        for e in 0..n_expert {
            if resident.contains(&e) {
                assert!(
                    !m.table_on_host[e],
                    "{mat_name}: expert {e} is resident, its entry is a device slot"
                );
                assert_eq!(
                    m.table[e] % 256,
                    0,
                    "{mat_name}: expert {e} slot is 256-byte aligned"
                );
            } else {
                assert!(
                    m.table_on_host[e],
                    "{mat_name}: expert {e} is not resident, its entry is its home"
                );
                assert_eq!(
                    m.table[e],
                    m.home + e * per,
                    "{mat_name}: expert {e} points at its home row"
                );
            }
        }
        // the slots of a segment are consecutive strides: the layout inside each segment is the plan's
        for &(i, e) in &layer_slots {
            for &(i2, e2) in &layer_slots {
                if i / k == i2 / k {
                    assert_eq!(
                        m.table[e2] as i64 - m.table[e] as i64,
                        (i2 as i64 - i as i64) * stride as i64,
                        "{mat_name}: slots {i} and {i2} share a segment and are a stride apart"
                    );
                }
            }
        }
        let slots = layer_slots.len();
        assert_eq!(
            m.segments.iter().sum::<usize>(),
            slots,
            "{mat_name}: the segments hold the layer's residents"
        );
        assert_eq!(
            m.segments.len(),
            slots.div_ceil(k),
            "{mat_name}: ceil(slots / K) segments"
        );
        for (&n, &bytes) in m.segments.iter().zip(&m.segment_bytes) {
            assert_eq!(
                bytes,
                n * stride,
                "{mat_name}: a segment holds its slots exactly"
            );
        }
        alloc_total += m.segment_bytes.iter().map(|&b| b as u64).sum::<u64>();
    }
    assert_eq!(
        alloc_total, report.resident_bytes,
        "the device segments allocate exactly the planner's padded resident bytes"
    );
    assert_eq!(
        report.mats.len(),
        3 * n_layer,
        "every device layer's gate, up and down are published"
    );
}

#[test]
fn the_default_path_builds_no_placement() {
    let name = "the_default_path_builds_no_placement";
    if !hip_or_skip(name) {
        return;
    }
    for arch in ARCHS {
        let (set, n) = fixture_set(arch, Quant::Mixed);
        let r = run(arch, &set, n, &Spec::Default);
        assert!(!r.placed, "{arch:?}: no profile, no placement");
        assert!(r.report.mats.is_empty(), "{arch:?}: nothing published");
        assert!(
            r.report.resident.is_empty(),
            "{arch:?}: nothing resident by plan"
        );
        assert_eq!(r.tables, 0, "{arch:?}: no expert table uploaded");
    }
}

// covers ADR 0021 D1, D4, D5, D8
#[test]
fn placement_does_not_change_the_logits_on_any_architecture() {
    let name = "placement_does_not_change_the_logits_on_any_architecture";
    if !hip_or_skip(name) {
        return;
    }
    for arch in ARCHS {
        for quant in [Quant::Plain, Quant::Mixed] {
            let (set, n) = fixture_set(arch, quant);
            let ne = 8;
            let reference = run(arch, &set, n, &Spec::Default);
            let mut partial = false;
            // qwen3moe Q4_K: the bucket gate is `offloaded > 0 && eligible` (D8); both of its sides must be reached
            let (mut gate_on, mut gate_off) = (false, false);
            for (what, spec) in specs_for(&set, n, ne) {
                let r = run(arch, &set, n, &spec);
                let label = format!("{arch:?} {quant:?} {what}");
                assert!(r.placed, "{label}: the placement was planned");
                check_placement(&set, n, ne, &spec, &r.report);
                same(&reference, &r, &label);
                // the Q4_K experts (Mixed) are the bucket-eligible ones; the F32 fixture has no bucketed path
                if let Some((eligible, offloaded)) = r.bucket.filter(|_| quant == Quant::Mixed) {
                    assert!(eligible, "{label}: the Q4_K experts are bucket-eligible");
                    if r.report.resident.len() == n * ne {
                        assert_eq!(offloaded, 0, "{label}: all resident, the gate is off");
                        gate_off = true;
                    }
                    if r.report.resident.is_empty() {
                        assert!(offloaded > 0, "{label}: none resident, the gate is on");
                        gate_on = true;
                    }
                }
                if !r.report.resident.is_empty() && r.report.resident.len() < n * ne {
                    partial = true;
                }
            }
            assert!(
                partial,
                "{arch:?} {quant:?}: a partial residency was exercised"
            );
            if arch == Arch::Qwen3 && quant == Quant::Mixed {
                assert!(
                    gate_on && gate_off,
                    "the bucket gate was seen both on and off"
                );
            }
        }
    }
}

// covers ADR 0021 D5 (the padding), D1
#[test]
fn the_unaligned_experts_are_padded_in_their_slots() {
    let name = "the_unaligned_experts_are_padded_in_their_slots";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = unaligned_set();
    let (per, _) = geometry(&set, "blk.0.ffn_gate_exps.weight");
    assert_ne!(
        per % 256,
        0,
        "the premise: the stored bytes per expert are not 256-aligned"
    );
    let reference = run(Arch::Qwen3, &set, n, &Spec::Default);
    for (what, spec) in specs_for(&set, n, 8) {
        let r = run(Arch::Qwen3, &set, n, &spec);
        check_placement(&set, n, 8, &spec, &r.report);
        same(&reference, &r, &format!("unaligned {what}"));
    }
}

// covers ADR 0021 (partial split): the device layers are planned and the CPU tail is untouched, bit for bit
#[test]
fn a_partial_split_places_only_the_device_layers() {
    let name = "a_partial_split_places_only_the_device_layers";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let split = n - 1;
    let feed = |hip: Hip| -> (Vec<Vec<f32>>, PlacementReport) {
        let mut m = HipQwen3Moe::load_split(hip, &set, CTX, split).expect("load");
        m.prefill(&TOKENS[..PREFILL]).expect("prefill");
        let steps: Vec<Vec<f32>> = TOKENS[PREFILL..]
            .iter()
            .map(|&t| m.forward(t).expect("forward"))
            .collect();
        (steps, m.hip().expert_placement_report())
    };
    let (want, _) = feed(Hip::open().expect("HIP opens"));
    let total = all_slot_bytes(&set, split, 8);
    let spec = Spec::Placed {
        budget: total / 2,
        profile: random_profile(n, 8, 31),
        segment: segment_for(&set, 3),
    };
    let (got, report) = feed(load_hip(&spec));
    for (i, (x, y)) in got.iter().zip(&want).enumerate() {
        let bad = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(bad, 0, "partial split, step {i}: {bad} logits differ");
    }
    assert_eq!(
        report.mats.len(),
        3 * split,
        "only the device layers are published"
    );
    assert!(
        report.resident.iter().all(|&(l, _)| (l as usize) < split),
        "the resident experts are on the device layers"
    );
    assert!(
        !report.resident.is_empty(),
        "some device-layer expert is resident"
    );
}

// covers ADR 0021 D8: the placed logits are the CPU engine's, bit for bit, on the Q8_0 file (exact kernels)
#[test]
fn the_placed_logits_equal_the_cpu_engine_on_the_q8_0_file() {
    let name = "the_placed_logits_equal_the_cpu_engine_on_the_q8_0_file";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = unaligned_set();
    let cpu = strata_engine::qwen3moe::Qwen3Moe::load(&set).expect("cpu model");
    let mut st = cpu.new_state();
    let want: Vec<Vec<f32>> = TOKENS
        .iter()
        .map(|&t| cpu.forward(&mut st, t).expect("cpu forward"))
        .collect();
    let total = all_slot_bytes(&set, n, 8);
    let specs = [
        Spec::Default,
        Spec::Placed {
            budget: total / 3,
            profile: skewed_profile(n, 8, 7),
            segment: segment_for(&set, 3),
        },
        Spec::Placed {
            budget: 0,
            profile: random_profile(n, 8, 8),
            segment: segment_for(&set, 3),
        },
    ];
    for spec in specs {
        let r = run(Arch::Qwen3, &set, n, &spec);
        assert_eq!(r.steps.len(), TOKENS.len() - PREFILL);
        for (i, step) in r.steps.iter().enumerate() {
            let w = &want[PREFILL + i];
            let bad = step
                .iter()
                .zip(w)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(bad, 0, "step {i}: {bad} logits differ from the CPU engine");
        }
    }
}

// covers ADR 0021 D9 (the derived counters) and D8
#[test]
fn the_hits_and_misses_follow_the_placement_on_a_mixed_layer() {
    let name = "the_hits_and_misses_follow_the_placement_on_a_mixed_layer";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let ne = 8;
    let total = all_slot_bytes(&set, n, ne);
    let spec = Spec::Placed {
        budget: total / 3,
        profile: skewed_profile(n, ne, 21),
        segment: segment_for(&set, 3),
    };
    let steps = 6u64;
    let k = 2u64;
    // one run reads the stats first, the other the counts first: both must see every count
    let mut stats_by_order = Vec::new();
    for stats_first in [true, false] {
        let hip = load_hip(&spec);
        let mut m = HipQwen3Moe::load_split(hip, &set, CTX, n).expect("load");
        for &t in &TOKENS[..steps as usize] {
            m.forward(t).expect("forward");
        }
        let report = m.hip().expert_placement_report();
        let mixed = (0..n).any(|l| {
            let r = report.resident.iter().filter(|x| x.0 as usize == l).count();
            r > 0 && r < ne
        });
        assert!(mixed, "the premise: one layer is resident in part");
        let (stats, counts) = if stats_first {
            let s = m.take_expert_stats().expect("counted");
            let c = m.take_route_counts().expect("read").expect("counted");
            (s, c)
        } else {
            let c = m.take_route_counts().expect("read").expect("counted");
            let s = m.take_expert_stats().expect("counted");
            (s, c)
        };
        let resident: HashSet<(u16, u16)> = report.resident.iter().copied().collect();
        let (mut hits, mut misses, mut read) = (0u64, 0u64, 0u64);
        for l in 0..n {
            for e in 0..ne {
                let c = counts[l * ne + e];
                if resident.contains(&(l as u16, e as u16)) {
                    hits += c;
                } else {
                    misses += c;
                    read += c * host_bytes(&set, l);
                }
            }
        }
        assert_eq!(
            stats,
            ExpertStats {
                hits,
                misses,
                read_bytes: read
            },
            "stats (stats_first {stats_first}) equal the counts times the placement"
        );
        let uses: u64 = counts.iter().sum();
        assert_eq!(
            uses,
            steps * k * n as u64,
            "every routed use is counted once"
        );
        assert_eq!(hits + misses, uses);
        // both readers are drained: nothing is left for the next request
        assert_eq!(m.take_expert_stats(), Some(ExpertStats::default()));
        assert_eq!(
            m.take_route_counts()
                .expect("read")
                .expect("counted")
                .iter()
                .sum::<u64>(),
            0
        );
        assert_eq!(
            m.expert_slots(),
            report.resident.len() as u64,
            "slots = resident experts"
        );
        stats_by_order.push(stats);
    }
    assert_eq!(
        stats_by_order[0], stats_by_order[1],
        "the order of the two readers does not change the stats"
    );
}

// covers ADR 0021 (e), S08-R011
#[test]
fn a_profile_of_the_wrong_dimensions_is_refused_at_load() {
    let name = "a_profile_of_the_wrong_dimensions_is_refused_at_load";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(u64::MAX / 4);
    hip.set_expert_profile(Some(random_profile(n + 1, 8, 1)));
    let e = load_error(Arch::Qwen3, hip, &set, n).expect("refused");
    assert!(
        e.to_string().contains("layers") && matches!(e, HipError::Invalid(_)),
        "a typed invalid error naming the dimensions: {e}"
    );
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(u64::MAX / 4);
    hip.set_expert_profile(Some(random_profile(n, 4, 1)));
    let e = load_error(Arch::Qwen3, hip, &set, n).expect("refused");
    assert!(
        matches!(e, HipError::Invalid(_)) && e.to_string().contains("experts"),
        "a typed invalid error naming the experts: {e}"
    );
}

// covers ADR 0021 (e), D4 (the homes must fit host memory), and the budget rule
#[test]
fn a_per_expert_placement_is_refused_without_a_budget_or_when_the_homes_do_not_fit() {
    let name = "a_per_expert_placement_is_refused_without_a_budget_or_when_the_homes_do_not_fit";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    // no expert budget: refused, the message names the key
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_profile(Some(random_profile(n, 8, 1)));
    let e = load_error(Arch::Qwen3, hip, &set, n).expect("refused");
    assert!(
        matches!(e, HipError::Invalid(_)) && e.to_string().contains("expert_cache_mib"),
        "without a budget: {e}"
    );
    // the homes do not fit the host memory: refused before any device buffer of the experts exists
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(u64::MAX / 4);
    hip.set_expert_profile(Some(random_profile(n, 8, 1)));
    // a faked small MemAvailable (1 MiB; the real machine is not read): the refusal names MemAvailable
    hip.set_host_mem_available_bytes(Some(1 << 20));
    let e = load_error(Arch::Qwen3, hip, &set, n).expect("refused");
    assert!(
        matches!(e, HipError::Invalid(_))
            && e.to_string()
                .contains("do not fit the available host memory")
            && e.to_string().contains("MemAvailable"),
        "homes that do not fit a faked MemAvailable are refused, and the message names it: {e}"
    );
    // the same profile with a faked MemAvailable just above the homes is not refused for memory
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(u64::MAX / 4);
    hip.set_expert_profile(Some(random_profile(n, 8, 1)));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    let r = load_error(Arch::Qwen3, hip, &set, n);
    assert!(
        r.as_ref()
            .is_none_or(|e| !e.to_string().contains("available host memory")),
        "a large faked MemAvailable does not refuse the homes: {r:?}"
    );
    // the stage 1 test switch and a profile are exclusive
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(u64::MAX / 4);
    hip.set_expert_profile(Some(random_profile(n, 8, 1)));
    hip.set_expert_table_layout(Some(ExpertTableLayout::Identity));
    let e = load_error(Arch::Qwen3, hip, &set, n).expect("refused");
    assert!(
        matches!(e, HipError::Invalid(_)) && e.to_string().contains("exclusive"),
        "the test switch and a profile: {e}"
    );
}

/// The free-memory delta of the device segments (ADR 0021 (d)), hand-run: two loads that differ only in the resident
/// set. The difference of the free memory must equal the planner's padded bytes of the extra residents, within a stated
/// tolerance (the allocator's granularity, a few pages per segment). Other processes on the card can move the free
/// memory between the two reads, so the test is ignored by default and was run once by hand.
#[test]
#[ignore = "hand-run: the free-memory delta is noisy while other processes use the card"]
fn the_segments_take_the_planned_bytes_of_free_memory() {
    let name = "the_segments_take_the_planned_bytes_of_free_memory";
    if !hip_or_skip(name) {
        return;
    }
    // F32 experts: 768 KiB per slot, so the resident half is several MiB (small slots sit below the free-memory
    // granularity the driver reports, and the first attempt with Q4_K read a delta of 0 for 0.84 MiB planned)
    let cfg = Cfg {
        weight: GgmlType::F32,
        n_layer: 2,
        ..Cfg::base(Family::Qwen3Moe, 11)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let n = cfg.n_layer;
    let ne = cfg.ne;
    let profile = random_profile(n, ne, 33);
    let full = all_slot_bytes(&set, n, ne);
    let budget = full / 2;
    let planned = expected_resident(&set, &profile, budget);
    let planned_bytes: u64 = planned
        .iter()
        .map(|&(l, _)| slot_bytes(&set, l as usize))
        .sum();
    let free_with = |budget: u64| -> usize {
        let spec = Spec::Placed {
            budget,
            profile: profile.clone(),
            segment: segment_for(&set, 3),
        };
        let hip = load_hip(&spec);
        let m = HipQwen3Moe::load_split(hip, &set, CTX, n).expect("load");
        let f = m.hip().free_bytes_now().expect("free memory");
        drop(m);
        f
    };
    let empty = free_with(0);
    let some = free_with(budget);
    let delta = empty.saturating_sub(some) as u64;
    // the allocator rounds each segment to pages; the device table and the other buffers are the same in both loads
    let tolerance = 1u64 << 20;
    eprintln!(
        "free without residents {empty}, with {some}: delta {delta}, planned {planned_bytes}"
    );
    assert!(
        delta.abs_diff(planned_bytes) <= tolerance,
        "the free memory fell by {delta}, the planner charged {planned_bytes} (tolerance {tolerance})"
    );
}

/// With no expert resident, every table entry is its home row and no segment is allocated (the host copy serves all).
#[test]
fn with_no_resident_expert_every_entry_is_a_home() {
    let name = "with_no_resident_expert_every_entry_is_a_home";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let spec = Spec::Placed {
        budget: 0,
        profile: random_profile(n, 8, 9),
        segment: segment_for(&set, 3),
    };
    let r = run(Arch::Qwen3, &set, n, &spec);
    assert!(
        r.report
            .mats
            .iter()
            .all(|m| m.table_on_host.iter().all(|&h| h)),
        "no expert resident: every entry is a home"
    );
    assert!(
        r.report.mats.iter().all(|m| m.segments.is_empty()),
        "no segment allocated"
    );
    assert_eq!(r.report.resident_bytes, 0);
    assert!(
        r.report.offloaded_bytes > 0,
        "the non-resident bytes are offloaded"
    );
}

/// The device segment allocations of a run, in load order: the k-th one is `sizes[k - 1]` bytes (S08-R015).
fn segment_sizes(r: &Run) -> Vec<u64> {
    r.report
        .mats
        .iter()
        .flat_map(|m| m.segment_bytes.iter().map(|&b| b as u64))
        .collect()
}

// covers S08-R015: a failed segment allocation frees the attempt's partials, replans with a smaller budget and loads.
// Every segment allocation of the clean run is failed once, in turn (first, middle, last and all between): the logits are
// bit-equal to the default path, the published plan is the planner's at the reduced budget (the budget is computed here
// from the clean run's resident bytes and the failed segment's bytes), and no device or pinned buffer outlives the load.
#[test]
fn a_failed_segment_allocation_replans_to_a_plan_that_fits() {
    let name = "a_failed_segment_allocation_replans_to_a_plan_that_fits";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let ne = 8;
    let budget = all_slot_bytes(&set, n, ne) / 3;
    let profile = random_profile(n, ne, 41);
    // one slot per segment: a matrix with two residents has a second segment whose failure leaves a partial behind
    let segment = segment_for(&set, 1);
    let spec = Spec::Placed {
        budget,
        profile: profile.clone(),
        segment,
    };
    let reference = run(Arch::Qwen3, &set, n, &Spec::Default);
    let before = strata_hip::live_device_buffers();
    let clean = run(Arch::Qwen3, &set, n, &spec);
    assert_eq!(clean.report.replans, 0, "premise: no failure, no replan");
    assert_eq!(
        strata_hip::live_device_buffers(),
        before,
        "the clean run frees everything it allocated"
    );
    assert!(
        clean.report.mats.iter().any(|m| m.segments.len() >= 2),
        "premise: a matrix has a second segment, so a failure can strand a partial one"
    );
    let sizes = segment_sizes(&clean);
    assert!(
        sizes.len() >= 3,
        "premise: at least three segment allocations, so first, middle and last differ ({})",
        sizes.len()
    );
    for k in 1..=sizes.len() {
        let label = format!("one-shot failure of segment {k} of {}", sizes.len());
        let hip = load_hip(&spec);
        hip.fail_segment_alloc_after(k as u64);
        let r = run_on(Arch::Qwen3, &set, n, hip);
        same(&reference, &r, &label);
        // the budget: the clean plan's resident bytes, less the failed segment, at least (S08-R015)
        let reduced = clean
            .report
            .resident_bytes
            .min(budget)
            .saturating_sub(sizes[k - 1]);
        assert_eq!(r.report.replans, 1, "{label}: one replan");
        assert_eq!(r.report.budget, reduced, "{label}: the reduced budget");
        assert!(
            r.report.resident.len() < clean.report.resident.len(),
            "{label}: a smaller budget keeps fewer experts"
        );
        // the published placement is the planner's at the reduced budget, and its bytes are the planner's
        let reduced_spec = Spec::Placed {
            budget: reduced,
            profile: profile.clone(),
            segment,
        };
        check_placement(&set, n, ne, &reduced_spec, &r.report);
        assert_eq!(
            strata_hip::live_device_buffers(),
            before,
            "{label}: no buffer of the failed attempt or of the load outlives it"
        );
    }
}

// covers S08-R015: every segment allocation from some point on fails, so the replans run down to zero resident experts,
// and the load then succeeds with every expert read from its pinned home (valid: the output is placement-invariant).
#[test]
fn a_placement_that_cannot_allocate_loads_every_expert_on_its_home() {
    let name = "a_placement_that_cannot_allocate_loads_every_expert_on_its_home";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let ne = 8;
    let budget = all_slot_bytes(&set, n, ne) / 3;
    let profile = random_profile(n, ne, 43);
    let segment = segment_for(&set, 1);
    let spec = Spec::Placed {
        budget,
        profile,
        segment,
    };
    let reference = run(Arch::Qwen3, &set, n, &Spec::Default);
    let total = segment_sizes(&run(Arch::Qwen3, &set, n, &spec)).len();
    for k in 1..=total {
        let label = format!("every segment allocation from {k} on fails");
        let before = strata_hip::live_device_buffers();
        let hip = load_hip(&spec);
        hip.fail_segment_allocs_from(k as u64);
        let r = run_on(Arch::Qwen3, &set, n, hip);
        same(&reference, &r, &label);
        assert!(r.report.replans >= 1, "{label}: replanned");
        assert!(
            r.report.budget <= budget,
            "{label}: the budget only shrinks"
        );
        if k == 1 {
            assert!(
                r.report.resident.is_empty(),
                "{label}: no segment, so no resident expert"
            );
            assert!(
                r.report.mats.iter().all(|m| m.segments.is_empty()),
                "{label}: no segment allocated"
            );
            assert!(
                r.report
                    .mats
                    .iter()
                    .all(|m| m.table_on_host.iter().all(|&h| h)),
                "{label}: every table entry is a pinned home"
            );
        }
        assert_eq!(
            r.report.resident,
            expected_resident(&set, &random_profile(n, ne, 43), r.report.budget),
            "{label}: the resident set is the planner's at the final budget"
        );
        assert_eq!(
            strata_hip::live_device_buffers(),
            before,
            "{label}: no buffer outlives the load"
        );
    }
}

// covers S08-R016 (device.expert_segment_mib on the public path): below 64 MiB is refused by the setter, 64 and a larger
// size are accepted, and the size reaches the placement: a 9 MiB slot (3 MiB per matrix) puts 7 experts in a 64 MiB
// segment and 56 in a 512 MiB one, so an eight-expert layer is segmented [7, 1] and [8]
#[test]
fn the_segment_size_public_path_refuses_below_the_minimum_and_reaches_the_placement() {
    let name = "the_segment_size_public_path_refuses_below_the_minimum_and_reaches_the_placement";
    if !hip_or_skip(name) {
        return;
    }
    let hip = Hip::open().expect("HIP opens");
    for mib in [0u64, 1, 63] {
        let e = hip
            .set_expert_segment_mib(mib)
            .expect_err("below the minimum");
        assert!(
            matches!(e, HipError::Invalid(_))
                && e.to_string().contains("below the minimum of 64 MiB"),
            "{mib} MiB: a typed refusal naming the minimum: {e}"
        );
    }
    hip.set_expert_segment_mib(64)
        .expect("the minimum is accepted");
    hip.set_expert_segment_mib(512)
        .expect("a larger size is accepted");
    // F32 experts of 3 MiB per matrix: e 512, nff 1536, eight experts, two layers, all resident (the budget is large)
    let cfg = Cfg {
        weight: GgmlType::F32,
        n_layer: 2,
        e: 512,
        nff: 1536,
        ..Cfg::base(Family::Qwen3Moe, 11)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let ne = cfg.ne;
    assert_eq!(slot_bytes(&set, 0), 9 << 20, "the premise: a 9 MiB slot");
    for (mib, want) in [(64u64, vec![7usize, 1]), (512, vec![8])] {
        let hip = Hip::open().expect("HIP opens");
        hip.set_expert_vram_budget(u64::MAX / 4);
        hip.set_expert_profile(Some(random_profile(cfg.n_layer, ne, 51)));
        hip.set_expert_segment_mib(mib).expect("accepted");
        let m = HipQwen3Moe::load_split(hip, &set, CTX, cfg.n_layer).expect("load");
        let report = m.hip().expert_placement_report();
        assert_eq!(
            report.resident.len(),
            cfg.n_layer * ne,
            "{mib} MiB: every expert is resident"
        );
        assert_eq!(report.mats.len(), 3 * cfg.n_layer);
        for mat in &report.mats {
            assert_eq!(
                mat.segments, want,
                "{mib} MiB: layer {} matrix {} segments",
                mat.layer, mat.matrix
            );
        }
        drop(m);
    }
}
