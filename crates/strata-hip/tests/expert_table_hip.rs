//! The HIP expert-table indirection (ADR 0021, stage 1): the per-(layer, matrix) device pointer table that the routed
//! kernels read in place of `base + eid * per_expert`. Synthetic fixtures; skips without a HIP device.
//!
//! What is checked, against the same model with no table (the stride path, which is the production default):
//! - the identity table is bit-identical (logits, slot file) on all five architectures, with and without expert offload;
//! - a permuted layout (every expert stored in another slot, the table mapping it back) is bit-identical, so the kernels
//!   really go through the table;
//! - a mixed table (some entries into device copies, the rest into the tensor's own pinned host rows) is bit-identical to
//!   the whole-tensor offload, and a mixed resident/pinned layer as well;
//! - the expert-bucketed prefill (qwen3moe, offloaded Q4_K experts, chunks of two or more rows) and the per-token paths
//!   (the token-batched `RowSel` decode, and the partial split whose device layers take the host-id path) all read it;
//! - no table is built, uploaded or allocated unless the test switch asks for one.
//!
//! The timing test at the end measures the default decode path (hand-run, ignored; ADR 0021 cost).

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
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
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

use std::time::Instant;

use fixture::{Cfg, Family};
use qwen4::{Cfg4, Kinds4};
use qwen35::Cfg35;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::WeightKind;
use strata_hip::model4::HipQwen4;
use strata_hip::model35::HipQwen35;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::qwen3moe::HipQwen3Moe;
use strata_hip::{ExpertTableLayout, Hip, RowSel, RowsAct};

const TOKENS: [u32; 13] = [5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58];
/// The prompt fed as one prefill (the chunked paths); the rest is fed one token at a time.
const PREFILL: usize = 8;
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

/// The weight kinds of the fixture: the exact F32 projections and experts, or the K-quant and IQ mixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quant {
    Plain,
    Mixed,
}

/// Where the layers run: every layer on the device (the token-batched path where the model takes it), or the last layer
/// on the CPU, which sends the device layers down the per-token path with host-side expert ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Full,
    Partial,
}

/// The expert offload: none; every routed expert in pinned host memory; or the first layer's gate and up in video memory
/// and the rest pinned (a layer that is resident in part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Offload {
    Off,
    AllHost,
    FirstResident,
}

/// One run: the logits of each fed token, the slot file after the last one, and what the model reports.
struct Run {
    steps: Vec<Vec<f32>>,
    slot: Vec<u8>,
    /// Expert tables uploaded by the model's loads (`Hip::expert_tables_built`).
    tables: u64,
    /// qwen3moe only: whether its expert-bucketed prefill is enabled, and the offloaded bytes.
    bucketed: Option<bool>,
    offloaded: Option<u64>,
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

/// The stored bytes of layer 0's three routed tensors: the budget that keeps its gate and up in video memory.
fn layer0_bytes(set: &GgufSet) -> u64 {
    ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
        .iter()
        .map(|t| {
            set.tensor_data(&format!("blk.0.{t}.weight"))
                .expect("expert tensor")
                .len() as u64
        })
        .sum()
}

/// Loads `set` on a fresh device with `layout` (the test switch) and the offload, feeds the tokens, and reports.
fn run(
    arch: Arch,
    set: &GgufSet,
    n_layer: usize,
    place: Place,
    offload: Offload,
    layout: Option<ExpertTableLayout>,
) -> Run {
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_table_layout(layout);
    match offload {
        Offload::Off => {}
        Offload::AllHost => hip.set_expert_vram_budget(0),
        Offload::FirstResident => hip.set_expert_vram_budget(layer0_bytes(set)),
    }
    let split = match place {
        Place::Full => n_layer,
        Place::Partial => n_layer - 1,
    };
    let mask: Vec<bool> = (0..n_layer).map(|il| il < split).collect();
    let id = set.model_id().to_string();
    let mut steps = Vec::new();
    match arch {
        Arch::Qwen3 => {
            let mut m = HipQwen3Moe::load_split(hip, set, CTX, split).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            let st = m.slot_state().expect("slot state");
            let slot = Slot::encode_qwen3(&id, &TOKENS, &st, steps.last().expect("a step"));
            Run {
                steps,
                slot,
                tables: m.hip().expert_tables_built(),
                bucketed: Some(m.expert_bucketed()),
                offloaded: Some(m.offloaded_bytes()),
            }
        }
        Arch::Qwen2 | Arch::Mixtral => {
            let fam = if arch == Arch::Qwen2 {
                MoeFamily::Qwen2
            } else {
                MoeFamily::Mixtral
            };
            let mut m = HipMoe::load_split(hip, set, CTX, split, fam).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            let st = m.slot_state().expect("slot state");
            let last = steps.last().expect("a step");
            let slot = if arch == Arch::Qwen2 {
                Slot::encode_qwen2(&id, &TOKENS, &st, last)
            } else {
                Slot::encode_mixtral(&id, &TOKENS, &st, last)
            };
            Run {
                steps,
                slot,
                tables: m.hip().expert_tables_built(),
                bucketed: None,
                offloaded: None,
            }
        }
        Arch::Qwen35 => {
            let mut m = HipQwen35::load_split(hip, set, CTX, split).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            let st = m.slot_state().expect("slot state");
            let slot = Slot::encode_qwen35(&id, &TOKENS, &st, steps.last().expect("a step"));
            Run {
                steps,
                slot,
                tables: m.hip().expert_tables_built(),
                bucketed: None,
                offloaded: None,
            }
        }
        Arch::Qwen4 => {
            let mut m = HipQwen4::load_split(hip, set, CTX, &mask).expect("load");
            m.prefill(&TOKENS[..PREFILL]).expect("prefill");
            for &t in &TOKENS[PREFILL..] {
                steps.push(m.forward(t).expect("forward"));
            }
            let st = m.slot_state().expect("slot state");
            let slot = Slot::encode_qwen4(&id, &TOKENS, &st, steps.last().expect("a step"));
            Run {
                steps,
                slot,
                tables: m.hip().expert_tables_built(),
                bucketed: None,
                offloaded: None,
            }
        }
    }
}

/// Asserts two runs are bit-identical: every logit of every step, and the slot file.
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
    assert!(a.slot == b.slot, "{what}: the slot file differs");
}

/// The number of routed layers on the device: each has gate, up and down tables.
fn device_layers(place: Place, n_layer: usize) -> u64 {
    match place {
        Place::Full => n_layer as u64,
        Place::Partial => n_layer as u64 - 1,
    }
}

const OFFLOADS: [Offload; 2] = [Offload::Off, Offload::AllHost];

// covers S08-R012
#[test]
fn the_default_path_builds_no_expert_table() {
    let name = "the_default_path_builds_no_expert_table";
    if !hip_or_skip(name) {
        return;
    }
    for arch in ARCHS {
        for offload in OFFLOADS {
            let (set, n) = fixture_set(arch, Quant::Mixed);
            let r = run(arch, &set, n, Place::Full, offload, None);
            assert_eq!(
                r.tables, 0,
                "{arch:?} {offload:?}: a table was uploaded with the switch unset"
            );
        }
    }
}

// covers S08-R012
#[test]
fn the_identity_table_is_bit_identical_to_the_stride_path_on_every_architecture() {
    let name = "the_identity_table_is_bit_identical_to_the_stride_path_on_every_architecture";
    if !hip_or_skip(name) {
        return;
    }
    for arch in ARCHS {
        for quant in [Quant::Plain, Quant::Mixed] {
            for place in [Place::Full, Place::Partial] {
                for offload in OFFLOADS {
                    let (set, n) = fixture_set(arch, quant);
                    let what = format!("{arch:?} {quant:?} {place:?} {offload:?}");
                    let base = run(arch, &set, n, place, offload, None);
                    let id = run(
                        arch,
                        &set,
                        n,
                        place,
                        offload,
                        Some(ExpertTableLayout::Identity),
                    );
                    same(&base, &id, &what);
                    // one table per routed matrix of a device layer (gate, up, down); the shared expert has none
                    assert_eq!(
                        id.tables,
                        3 * device_layers(place, n),
                        "{what}: tables uploaded"
                    );
                }
            }
        }
    }
}

// covers S08-R012
#[test]
fn a_permuted_expert_layout_gives_the_unpermuted_logits_bit_for_bit() {
    let name = "a_permuted_expert_layout_gives_the_unpermuted_logits_bit_for_bit";
    if !hip_or_skip(name) {
        return;
    }
    for arch in ARCHS {
        for quant in [Quant::Plain, Quant::Mixed] {
            for place in [Place::Full, Place::Partial] {
                for offload in OFFLOADS {
                    let (set, n) = fixture_set(arch, quant);
                    let what = format!("{arch:?} {quant:?} {place:?} {offload:?} permuted");
                    let base = run(arch, &set, n, place, offload, None);
                    let perm = run(
                        arch,
                        &set,
                        n,
                        place,
                        offload,
                        Some(ExpertTableLayout::Permuted(0x5EED)),
                    );
                    same(&base, &perm, &what);
                    assert_eq!(perm.tables, 3 * device_layers(place, n), "{what}: tables");
                }
            }
        }
    }
}

// covers S08-R012
#[test]
fn a_mixed_table_of_device_copies_and_pinned_rows_is_bit_identical_to_the_offload() {
    let name = "a_mixed_table_of_device_copies_and_pinned_rows_is_bit_identical_to_the_offload";
    if !hip_or_skip(name) {
        return;
    }
    for arch in ARCHS {
        for quant in [Quant::Plain, Quant::Mixed] {
            for place in [Place::Full, Place::Partial] {
                for offload in [Offload::AllHost, Offload::FirstResident] {
                    let (set, n) = fixture_set(arch, quant);
                    let what = format!("{arch:?} {quant:?} {place:?} {offload:?} mixed");
                    let base = run(arch, &set, n, place, offload, None);
                    let mixed = run(
                        arch,
                        &set,
                        n,
                        place,
                        offload,
                        Some(ExpertTableLayout::Mixed(1)),
                    );
                    same(&base, &mixed, &what);
                }
            }
        }
    }
}

// covers S08-R012 (the bucketed prefill is qwen3moe's)
#[test]
fn the_expert_bucketed_prefill_reads_the_table_too() {
    let name = "the_expert_bucketed_prefill_reads_the_table_too";
    if !hip_or_skip(name) {
        return;
    }
    let (set, n) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let base = run(Arch::Qwen3, &set, n, Place::Full, Offload::AllHost, None);
    // the premise: the experts are offloaded and bucketable, so the prefill of 8 rows takes the bucketed kernels
    assert_eq!(base.bucketed, Some(true), "the fixture must be bucketable");
    assert!(
        base.offloaded.unwrap_or(0) > 0,
        "the experts must be offloaded"
    );
    for layout in [
        ExpertTableLayout::Identity,
        ExpertTableLayout::Permuted(3),
        ExpertTableLayout::Mixed(2),
    ] {
        let r = run(
            Arch::Qwen3,
            &set,
            n,
            Place::Full,
            Offload::AllHost,
            Some(layout),
        );
        same(&base, &r, &format!("qwen3moe bucketed {layout:?}"));
    }
}

/// `n` values of `ty` in `rows` rows of `cols`: random, with the scales the kernels need to stay finite.
fn weight_bytes(rng: &mut Rng, ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let n = rows * cols;
    let wk = match ty {
        GgmlType::F32 => return (0..n).flat_map(|_| rng.unit().to_le_bytes()).collect(),
        GgmlType::F16 => {
            return (0..n)
                .flat_map(|_| strata_gguf::f32_to_f16(rng.unit()).to_le_bytes())
                .collect();
        }
        GgmlType::Bf16 => {
            return (0..n)
                .flat_map(|_| ((rng.unit().to_bits() >> 16) as u16).to_le_bytes())
                .collect();
        }
        GgmlType::Q8_0 => WeightKind::Q8_0,
        GgmlType::Q2_0 => WeightKind::Q2_0,
        GgmlType::Iq4Nl => WeightKind::Iq4Nl,
        GgmlType::Iq4Xs => WeightKind::Iq4Xs,
        GgmlType::Q2K => WeightKind::Q2K,
        GgmlType::Q3K => WeightKind::Q3K,
        GgmlType::Q4K => WeightKind::Q4K,
        GgmlType::Q5K => WeightKind::Q5K,
        GgmlType::Q6K => WeightKind::Q6K,
        GgmlType::Iq2Xxs => WeightKind::Iq2Xxs,
        GgmlType::Iq3Xxs => WeightKind::Iq3Xxs,
        GgmlType::Iq2S => WeightKind::Iq2S,
        GgmlType::Iq3S => WeightKind::Iq3S,
        GgmlType::Iq1M => WeightKind::Iq1M,
        GgmlType::Mxfp4 => unreachable!("MXFP4 has no HIP kernel"),
        GgmlType::I32 => unreachable!("an integer table has no HIP kernel"),
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Iq1S => {
            unreachable!("the legacy blocks have no HIP kernel (S01-R030)")
        }
    };
    kquant_rows(rng, wk, rows, cols, 0.05)
}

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

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A derangement of `0..n` from a seed: one cycle through a shuffled order, so no expert stays in its slot.
fn derangement(n: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let mut perm = vec![0; n];
    for i in 0..n {
        perm[order[i]] = order[(i + 1) % n];
    }
    perm
}

// covers S08-R012 (every exact kind, one row and several, the table against the stride path on a permuted layout)
#[test]
fn the_table_kernels_read_each_expert_from_its_entry_for_every_exact_kind() {
    use strata_hip::Buffer;
    let name = "the_table_kernels_read_each_expert_from_its_entry_for_every_exact_kind";
    if !hip_or_skip(name) {
        return;
    }
    let hip = Hip::open().expect("HIP opens");
    let kinds = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q8_0,
        GgmlType::Q2_0,
        GgmlType::Iq4Nl,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq2S,
        GgmlType::Iq3S,
        GgmlType::Iq1M,
        GgmlType::Iq4Xs,
    ];
    let (rows, cols, experts, used) = (33usize, 512usize, 5usize, 2usize);
    let mut rng = Rng::new(0xE77A);
    for (k, ty) in kinds.into_iter().enumerate() {
        let per_expert = weight_bytes(&mut rng, ty, rows, cols).len();
        // the stride layout: expert e at e * per_expert, as the loader places a tensor
        let mut data = Vec::with_capacity(per_expert * experts);
        for _ in 0..experts {
            data.extend(weight_bytes(&mut rng, ty, rows, cols));
        }
        assert_eq!(data.len(), per_expert * experts);
        let perm = derangement(experts, 0xD00 + k as u64);
        let mut stored = vec![0u8; data.len()];
        for (e, &slot) in perm.iter().enumerate() {
            stored[slot * per_expert..(slot + 1) * per_expert]
                .copy_from_slice(&data[e * per_expert..(e + 1) * per_expert]);
        }
        let w_ref = hip.buffer(&data).expect("weights");
        let w_tab: Buffer = hip.buffer(&stored).expect("permuted weights");
        for ntok in [1usize, 3] {
            let x: Vec<f32> = (0..ntok * cols).map(|_| rng.unit() * 3.0).collect();
            let ids: Vec<i32> = (0..ntok * used)
                .map(|_| (rng.next_u64() % experts as u64) as i32)
                .collect();
            let ids_buf = hip
                .buffer(
                    &ids.iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .expect("ids");
            let xbuf = hip.buffer(&bytes_of(&x)).expect("activations");
            let n = ntok * cols;
            // the activation form each kind's kernel takes: f32, Q8_0 (one scale per 32) or Q8_K (one per 256)
            let (quant, xd_stride): (Option<(Buffer, Buffer)>, usize) = match ty {
                GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => (None, 0),
                GgmlType::Q8_0 | GgmlType::Q2_0 | GgmlType::Iq4Nl => {
                    let d = hip.alloc(n / 32 * 2).expect("scales");
                    let q = hip.alloc(n).expect("quants");
                    hip.quantize_q8_0(&xbuf, &d, &q, n).expect("quantise");
                    (Some((d, q)), cols / 32)
                }
                _ => {
                    let d = hip.alloc(n / 256 * 4).expect("scales");
                    let q = hip.alloc(n).expect("quants");
                    hip.quantize_q8_k(&xbuf, &d, &q, n).expect("quantise");
                    (Some((d, q)), cols / 256)
                }
            };
            let act = match (ty, &quant) {
                (GgmlType::Q8_0 | GgmlType::Q2_0 | GgmlType::Iq4Nl, Some((d, q))) => {
                    RowsAct::Q8_0(d, q)
                }
                (GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16, _) => RowsAct::F32(&xbuf),
                (_, Some((d, q))) => RowsAct::Q8K(d, q),
                (_, None) => unreachable!("a quantised kind has its activation"),
            };
            // the table: entry e is the address of expert e's bytes in the permuted tensor
            let addrs: Vec<u8> = (0..experts)
                .flat_map(|e| ((w_tab.address() + perm[e] * per_expert) as u64).to_le_bytes())
                .collect();
            let table = hip.buffer(&addrs).expect("table");
            let out = rows * ntok;
            let y_ref = hip.alloc(out * 4).expect("output");
            let y_tab = hip.alloc(out * 4).expect("output");
            let sel_ref = RowSel::rows(ntok, cols, xd_stride, rows)
                .with_experts(&ids_buf, 1, used, per_expert);
            hip.matvec_rows(ty, &w_ref, 0, act, &y_ref, cols, rows, &sel_ref)
                .expect("stride path");
            let sel_tab = RowSel::rows(ntok, cols, xd_stride, rows)
                .with_experts(&ids_buf, 1, used, per_expert)
                .with_table(&table);
            hip.matvec_rows(ty, &w_tab, 0, act, &y_tab, cols, rows, &sel_tab)
                .expect("table path");
            let want = hip.download_f32(&y_ref, out).expect("download");
            let got = hip.download_f32(&y_tab, out).expect("download");
            let bad = (0..out)
                .filter(|&i| want[i].to_bits() != got[i].to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{ty:?} {ntok} rows: {bad} outputs read the wrong expert"
            );
        }
    }
}

// covers S08-R012 (timing; a measurement, hand-run)
#[test]
#[ignore = "timing; hand-run with --release --nocapture"]
fn the_default_decode_ms_per_token_on_the_synthetic_file() {
    let name = "the_default_decode_ms_per_token_on_the_synthetic_file";
    if !hip_or_skip(name) {
        return;
    }
    let cfg = Cfg {
        weight: GgmlType::Q4K,
        n_layer: 8,
        e: 512,
        nff: 512,
        ne: 64,
        k: 8,
        ..Cfg::base(Family::Qwen3Moe, 91)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    // six runs of 100 tokens after the 4-token prompt
    let mut m = HipQwen3Moe::load(Hip::open().expect("HIP opens"), &set, 1024).expect("load");
    let prompt = [3u32, 17, 29, 41];
    m.prefill(&prompt).expect("prefill");
    let mut tok = 5u32;
    let mut runs = Vec::new();
    for run in 0..6 {
        let t = Instant::now();
        for _ in 0..100 {
            let logits = m.forward(tok).expect("decode");
            tok = logits
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |b, (i, &x)| if x > b.1 { (i, x) } else { b },
                )
                .0 as u32;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / 100.0;
        // the first run is a warm-up (the kernels load and the device clocks ramp)
        if run > 0 {
            runs.push(ms);
        }
    }
    runs.sort_by(|a, b| a.total_cmp(b));
    let median = runs[runs.len() / 2];
    println!("ms_per_token median={median:.4} runs={runs:.4?}");
}
