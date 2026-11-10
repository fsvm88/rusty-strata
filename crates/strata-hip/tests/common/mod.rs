//! Helpers shared by the strata-hip integration tests (each test binary uses a subset).
#![allow(dead_code)]

use strata_engine::expert_plan::Profile;
use strata_gguf::GgufSet;
use strata_gpu::WeightKind;
use strata_hip::Hip;
use strata_hip::expert_place::PlacementReport;

pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

pub fn hip_or_skip() -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return None;
    }
    Some(Hip::open().expect("hip"))
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn argmax_u32(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// xorshift64*: the GPU fixture suite's generator.
pub struct Rng(pub u64);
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

pub fn hip_or_skip_device_named(test: &str) -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return None;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return None;
    }
    Some(Hip::open().expect("HIP device opens"))
}

pub fn kquant_rows(
    rng: &mut Rng,
    kind: strata_gpu::WeightKind,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
    use strata_gpu::WeightKind;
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

pub fn hip_enabled_for(test: &str) -> bool {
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

/// The prompt fed as one prefill (the chunked paths); the rest is fed one token at a time.
pub const PREFILL: usize = 8;

pub const CTX: usize = 64;

pub const MATS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Qwen3,
    Qwen2,
    Mixtral,
    Qwen35,
    Qwen4,
}

pub const ARCHS: [Arch; 5] = [
    Arch::Qwen3,
    Arch::Qwen2,
    Arch::Mixtral,
    Arch::Qwen35,
    Arch::Qwen4,
];

/// The weight kinds of the fixture: the exact F32 projections and experts, or the K-quant and IQ mixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    Plain,
    Mixed,
}

/// One placement the run asks for.
#[derive(Clone)]
pub enum Spec {
    /// No profile, no budget: the per-tensor placement (the default path).
    Default,
    /// Per-expert placement: the budget, the profile and the segment size.
    Placed {
        budget: u64,
        profile: Profile,
        segment: u64,
    },
}

pub fn load_hip(spec: &Spec) -> Hip {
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

/// xorshift64*: the GPU fixture suite's generator (the fixture reads it as `super::RngBelow`).
pub struct RngBelow(pub u64);
impl RngBelow {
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

/// The block bytes of K-quant and IQ rows (read by the fixtures as `super::kquant_rows_expert`; the generator of
/// `expert_swap_hip.rs`).
pub fn kquant_rows_expert(
    rng: &mut RngBelow,
    kind: WeightKind,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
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

/// Experts per layer of the fixture (the routed tensors' third dimension).
pub fn n_experts(set: &GgufSet) -> usize {
    set.tensor_info("blk.0.ffn_gate_exps.weight")
        .expect("routed tensor")
        .dims[2] as usize
}

/// The stored bytes of one expert of `layer`'s matrix `m` (its tensor's per-expert slice), and the padded slot stride.
pub fn geometry(set: &GgufSet, layer: usize, m: usize) -> (usize, usize) {
    let info = set
        .tensor_info(&format!("blk.{layer}.{}.weight", MATS[m]))
        .expect("routed tensor");
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    let per = rows * (cols / info.ty.block_elems()) * info.ty.block_bytes();
    (per, per.next_multiple_of(256))
}

/// The padded slot bytes of one expert of `layer` (what the planner charges): the three padded strides.
pub fn slot_bytes(set: &GgufSet, layer: usize) -> u64 {
    (0..3).map(|m| geometry(set, layer, m).1 as u64).sum()
}

/// The stored bytes of one expert of `layer` (all three matrices): what a miss reads over the bus.
pub fn host_bytes(set: &GgufSet, layer: usize) -> u64 {
    (0..3).map(|m| geometry(set, layer, m).0 as u64).sum()
}

/// A profile that ranks `pairs` in order, and the budget that holds exactly them.
pub fn profile_of(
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

/// The spec of a given residency: the residents `mask` gives, held exactly by the budget.
pub fn spec_for(set: &GgufSet, n_layer: usize, n_expert: usize, mask: &[bool]) -> Spec {
    let (profile, budget) = profile_of(set, n_layer, n_expert, &pairs_of(mask, n_expert));
    Spec::Placed {
        budget,
        profile,
        segment: 2 * slot_bytes(set, 0),
    }
}

/// The residency of every (layer, expert), layer-major, from a list of resident pairs.
pub fn mask_of(resident: &[(u16, u16)], n_layer: usize, n_expert: usize) -> Vec<bool> {
    let mut mask = vec![false; n_layer * n_expert];
    for &(l, e) in resident {
        mask[l as usize * n_expert + e as usize] = true;
    }
    mask
}

/// The resident pairs of a mask, in layer-major order (a set, for comparisons).
pub fn pairs_of(mask: &[bool], n_expert: usize) -> Vec<(u16, u16)> {
    mask.iter()
        .enumerate()
        .filter(|&(_, &r)| r)
        .map(|(i, _)| ((i / n_expert) as u16, (i % n_expert) as u16))
        .collect()
}

/// What one matrix looks like at the end of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatCheck {
    pub layer: usize,
    pub matrix: usize,
    pub on_host: Vec<bool>,
    /// The device table read back equals the host map.
    pub dev_ok: bool,
    /// Every entry's bytes, read back, equal the file's bytes of that expert.
    pub bytes_ok: bool,
    /// Every host entry is `home + e * per_expert`.
    pub home_ok: bool,
}

/// Reads one matrix's table back from the device and from its host map, and checks it against the file.
pub fn mat_checks(hip: &Hip, set: &GgufSet, report: &PlacementReport) -> Vec<MatCheck> {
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
pub fn mask_from_tables(report: &PlacementReport, n_layer: usize, n_expert: usize) -> Vec<bool> {
    let mut mask = vec![false; n_layer * n_expert];
    for mp in report.mats.iter().filter(|m| m.matrix == 0) {
        for (e, &on_host) in mp.table_on_host.iter().enumerate() {
            mask[mp.layer * n_expert + e] = !on_host;
        }
    }
    mask
}

/// Asserts two runs are bit-identical: every logit of every forward.
pub fn same_logits(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) {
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

pub fn hip_or_skip_named(test: &str) -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return None;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return None;
    }
    Some(Hip::open().expect("HIP opens"))
}

pub fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

pub fn argmax_best(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}
