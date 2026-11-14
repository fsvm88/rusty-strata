//! Helpers shared by the strata-hip integration tests (each test binary uses a subset).
#![allow(dead_code)]

use strata_engine::expert_plan::Profile;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::expert_place::PlacementReport;

pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Writes `bytes` to a uniquely named temp file, opens it as a `GgufSet`, runs `f`, then removes the file. The
/// `tag` keeps concurrent test binaries from choosing the same name (each file used to carry its own copy).
pub fn with_set<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("strata-hip-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

/// Whether a test must skip: `STRATA_TEST_HIP=0` or no device. The message is the one every test file printed.
pub fn skip() -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return true;
    }
    false
}

/// A device handle with the fast matvec path on (the engines under test are fast-mode only).
pub fn fast_hip() -> Hip {
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    hip
}

/// The worst relative error of `got` against `want`, with `want`'s largest magnitude as the scale.
pub fn worst(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max)
}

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

/// The synthetic GGUF writers and their generator (ADR 0026 stage 1: neutral, shared with strata-gpu's tests).
#[path = "../../../strata-engine/tests/common/device/mod.rs"]
pub mod device;
#[allow(unused_imports)]
pub use device::{Rng, kquant_rows};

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
#[allow(unsafe_code)] // the addresses come from the placement report of a live model
pub fn mat_checks(hip: &Hip, set: &GgufSet, report: &PlacementReport) -> Vec<MatCheck> {
    report
        .mats
        .iter()
        .map(|mp| {
            let n = mp.table.len();
            // SAFETY: the placement report names live allocations of this model; each range stays inside one
            let raw = unsafe { hip.read_address(mp.table_dev, 8 * n) }.expect("table readback");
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
                // SAFETY: as above: this expert's slot is a live range of `per` bytes
                let got = unsafe { hip.read_address(mp.table[e], per) }.expect("expert readback");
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
