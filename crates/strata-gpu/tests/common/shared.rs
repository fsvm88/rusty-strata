//! Helpers and constants that two or more strata-gpu integration tests used as identical copies. They are moved here
//! unchanged, apart from `pub` and `#[derive(Default)]` on `Lcg` (which only one copy had). Where the copies carried
//! different doc comments, each distinct doc block is kept below, labelled with the files that carried it, so the
//! words "this file" in a doc refer to the file named in its label. Mounted per test file with
//! `#[path = "common/shared.rs"] mod shared;`: it is not declared by `common/mod.rs`, so the crates that mount
//! `common` (strata-hip, strata-server) do not compile it.
#![allow(dead_code, missing_docs)]

use std::path::Path;
use std::time::{Duration, Instant};

use crate::common::fixture::{Cfg, Family};
use crate::common::{Rng, unit_vec};
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{
    DevicePlacement, EngineOptions, Gpu, GpuError, Graph, HybridEngine, MixerMatrix, Split,
    WeightKind,
};

/// From `real_file.rs`:
/// Bit patterns of a logit row (the device paths of S19-R103/R106/R114 are bit-for-bit each other's).
///
/// From `real_qwen4exp.rs`:
/// Bit patterns of a logit row (the device's own save/reload path must be bit-for-bit, S19-R104).
pub fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

pub fn opts(kv: usize) -> EngineOptions {
    EngineOptions {
        budget: u64::MAX,
        kv_capacity: kv,
    }
}

pub fn load<'a>(gpu: &Gpu, set: &'a GgufSet, k: usize) -> HybridEngine<'a> {
    HybridEngine::load(gpu, set, opts(16), Split::Layers(k)).expect("hybrid load")
}

/// From `hybrid_prefill.rs`, `hybrid_slot.rs`, `hybrid_truncate.rs`:
/// Layers of the fixture; the split tests run `K` in `0..=LAYERS`.
///
/// From `window_logits.rs`:
/// Layers of the fixture; the split tests run `K` in `0..LAYERS`.
pub const LAYERS: usize = 3;

pub fn config() -> Cfg {
    Cfg {
        n_layer: LAYERS,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_0101)
    }
}

/// The eight tokens of every run.
pub const EIGHT_TOKENS: [u32; 8] = [3, 17, 42, 5, 88, 0, 61, 9];

/// From `hybrid_prefill.rs`:
/// The tokens of the prompt.
///
/// From `hybrid_recurrent_slot.rs`, `hybrid_slot.rs`:
/// The tokens saved with the session.
///
/// From `hybrid_truncate.rs`:
/// The tokens of A, fed first.
pub const A_LEN: usize = 12;

/// From `hybrid_prefill.rs`, `hybrid_truncate.rs`:
/// Values of one side of one KV cell (2 kv heads of 64, `Cfg::base`).
pub const KV_CELL: usize = 2 * 64;

/// From `hybrid_recurrent_slot.rs`, `hybrid_slot.rs`:
/// The tokens fed after the restore (a saved cell would be stale for these).
pub const SUFFIX: [u32; 3] = [80, 81, 82];

/// From `hybrid35.rs`, `hybrid4.rs`:
/// The first token of every stream.
///
/// From `hybrid_phases.rs`:
/// The first token of every stream and the number of tokens the engines are sized for.
pub const START: u32 = 3;

/// From `hybrid35.rs`, `hybrid4.rs`:
/// The reserve of the placement tests: 1000 bytes, so the arithmetic is visible (the product default is 1,024 MiB).
///
/// From `hybrid_vram.rs`:
/// The reserve of the tests: 1000 bytes, so the arithmetic is visible (the product default is 1,024 MiB, D11).
pub const RESERVE: u64 = 1000;

/// From `hybrid35.rs`:
/// Logit bound of the hybrid against the CPU engine, relative (norm-wise), per token: the bound of `hybrid4.rs`, kept
/// unchanged. It is NOT set from the noise floor. The CPU's own 1e-6 input noise moves its logits by 4.7e-2 at the worst
/// step of config A and by 2.3e-3 for config B (`the_cpu_noise_floor_is_reported`). The device errors of config B at
/// K >= 1 (2.3e-3) equal that floor on the same steps, so for B this bound is 8.7 times looser than the floor. Tightening
/// it to B's floor would fail B by 0.13% (a design question, not decided here). The per-layer tests (S19-R098) carry the
/// tight checks.
///
/// From `hybrid4.rs`:
/// Logit bound of the hybrid against the CPU engine, relative (norm-wise), per token. It is the smallest of the CPU's
/// own noise floors of the three configurations (`the_cpu_noise_floor_is_reported`: 2.3e-2 for config C, 3.4e-2 for B,
/// 4.9e-2 for A): a device split whose rounding moves the logits less than the CPU moves itself under 1e-6 input noise
/// is as close to the CPU as this fixture allows. The measured errors sit below it (K = 1 and 2 of config A at 1e-5,
/// the device layers of config B at 4.5e-3, config A at K >= 3 at 1.1e-2). The bound is not a precision claim beyond
/// that: the fixture's chain is ill-conditioned, so the per-layer tests (S19-R093) carry the tight checks.
pub const LOGIT_BOUND: f64 = 2e-2;

/// From `hybrid35.rs`, `hybrid4.rs`:
/// The tokens of the KV-bytes stream (below the fixtures' vocabulary of 96).
pub const KV_STREAM: [u32; TOKENS] = [3, 7, 11, 2, 19, 5, 40, 8, 1, 60, 9, 22];

/// From `gated_attention.rs`:
/// Consecutive positions per run.
///
/// From `hybrid35.rs`, `hybrid4.rs`:
/// Tokens of every stream.
///
/// From `moe_residency.rs`:
/// Tokens per layer in these tests (the KV cache holds 16 cells).
pub const TOKENS: usize = 12;

pub const EPS: f32 = 1e-6;

/// From `dense_layer.rs`:
/// End-to-end tolerance on a token where a quantised activation differs between the two sides by one quant step (see
/// `check_shape` and S19-R010), per weight kind: the bound of [`flip_tol`]. Q8_0 measured 4.8e-3 (G1).
///
/// From `moe_layer.rs`:
/// End-to-end bound on a token where a quantised activation differs from the CPU chain (S19-R010 check 2).
///
/// From `stack.rs`:
/// Bound on a token where a quantised activation differs from the CPU's (S19-R010 check 2).
pub const END_TO_END_TOL: f64 = 2e-2;

/// From `dense_layer.rs`:
/// End-to-end tolerance on a token with no quant difference, and the KV cache tolerance.
///
/// From `moe_layer.rs`:
/// End-to-end and KV bound on a token with no quant difference (S19-R010).
///
/// From `stack.rs`:
/// Stage and end-to-end bound on a token with no quantised activation difference (S19-R010 check 2).
pub const STRICT_TOL: f64 = 1e-3;

/// From `moe_block.rs`:
/// Tie margin on probabilities (S19-R019) for the diagnostic of a route mismatch.
///
/// From `moe_layer.rs`:
/// Tie margin on probabilities (S19-R019): about ten times the device error measured on the test shapes.
///
/// From `real_file.rs`:
/// The route margin of S19-R013 and ADR 0010 (absolute, on the router probabilities).
///
/// From `stack.rs`:
/// Routing tie margin on probabilities (S19-R019).
pub const ROUTE_MARGIN: f64 = 1e-5;

/// From `moe_layer.rs`:
/// Tie margin on a token whose FFN input was quantised differently from the CPU (S19-R019).
///
/// From `stack.rs`:
/// Routing margin on a token whose FFN input was quantised differently (S19-R019).
pub const ROUTE_MARGIN_Q: f64 = 1e-3;

/// From `dense_layer.rs`:
/// Per-stage tolerance (norm-wise). Each stage is checked on the device's own input for that stage (chained), so it
/// measures that op alone.
///
/// From `gpu_corpus_diag.rs`:
/// The chained check bound (S19-R010 check 1), asserted.
///
/// From `moe_layer.rs`:
/// Chained per-stage tolerance (norm-wise), as S19-R010 check 1.
pub const STAGE_TOL: f64 = 1e-3;

/// From `gpu_corpus_diag.rs`:
/// The soft bound of the corpus (S19-R059), reporting only here.
///
/// From `real_file.rs`:
/// The soft bound above which a step is counted (not asserted).
///
/// From `real_qwen4exp.rs`:
/// The soft bound above which a feed is counted (printed, not asserted).
pub const SOFT: f64 = 2e-2;

/// From `gated_attention.rs`:
/// Norm-wise relative bound of every output token. A single Q8_0 rounding flip of an activation (the attention output
/// before the o projection, or the input) moves an output by about 2e-4 at these sizes, so the bound allows that with
/// margin; the typical token is about 1e-7.
///
/// From `hyper_conn.rs`:
/// Relative error bound (max abs difference over max abs value) for the three-round runs. Each round's read and write
/// is a float-rounding computation against the CPU, except that a one-ulp difference at a BF16 input can flip one
/// rounding (`hyper_connection_read_stage_accounting_pack_round0` counts them). A flip moves the output by about 1e-5
/// relative and the rounds carry it on: the worst run is 1.2e-4 (pack dims, round 2). The bound is 1e-3. A semantic
/// error is far larger (the mutation check in the report: dropping the factor 2 of the write moves `mixed` by 36% to
/// 42%), and the per-stage bound below is the tight check.
pub const BOUND: f64 = 1e-3;

pub const MIB: u64 = 1 << 20;

/// From `real_file.rs`:
/// The device budget of every load in this file (S19-R082). 12800 MiB, lowered from 13312 MiB so that the peak delta
/// stays under the session's 13000 MiB ceiling; at this budget `Split::Auto` picks a smaller K than 36.
///
/// From `real_qwen4exp.rs`:
/// The device budget of every load in this file (S19-R096): 12800 MiB, the same as the qwen3moe run (S19-R082).
pub const BUDGET: u64 = 12800 << 20;

/// From `real_file.rs`, `real_qwen4exp.rs`:
/// The device budget of a run: `STRATA_REAL_BUDGET_MIB` when set, else [`BUDGET`]. The test cap is
/// 6 GB, so a hand run can lower this without changing the test; the default keeps the historical 12800 MiB.
pub fn budget() -> u64 {
    std::env::var("STRATA_REAL_BUDGET_MIB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map_or(BUDGET, |mib| mib << 20)
}

/// From `real_file.rs`:
/// The S19-R056 quantised cap: printed as informational only, not applicable to this file (S19-R083).
///
/// From `real_qwen4exp.rs`:
/// The S19-R056 quantised cap: printed as informational only (S19-R083).
pub const CAP: f64 = 5e-2;

/// From `real_file.rs`:
/// S19-R083 (c): the factor the reported envelope uses, device error over the CPU's own noise-floor sample (same
/// order; the noise floor is one stochastic sample, 1.6e-1 to 1.9e-1 across perturbation sizes, so equality is not a
/// fair bound). **Reported, not asserted** criterion revision (the user chose (a)+(b)).
///
/// From `real_qwen4exp.rs`:
/// S19-R083 (c): the factor the reported envelope uses, device error over the CPU's own noise-floor sample.
/// **Reported, not asserted** criterion revision (the user chose (a)+(b), S19-R083).
pub const NOISE_FACTOR: f64 = 2.0;

/// From `real_file.rs`:
/// S19-R083 (c): the relative perturbation of every CPU layer input that gives the model's noise floor.
///
/// From `real_qwen4exp.rs`:
/// S19-R083 (c): the relative perturbation of every CPU layer input that gives the noise floor.
pub const NOISE_EPS: f32 = 1e-6;

pub fn open(path: &Path) -> GgufSet {
    let set = GgufSet::open(path).expect("open the real file");
    set.check_complete().expect("the file is complete");
    set
}

/// From `real_file.rs`, `real_qwen4exp.rs`:
/// The card's used device memory (sysfs, card-wide: other clients count), `None` when unreadable.
pub fn vram_used(bus: &str) -> Option<u64> {
    if bus.is_empty() || bus.contains('/') {
        return None;
    }
    std::fs::read_to_string(
        Path::new("/sys/bus/pci/devices")
            .join(bus)
            .join("mem_info_vram_used"),
    )
    .ok()?
    .trim()
    .parse()
    .ok()
}

/// From `real_file.rs`, `real_qwen4exp.rs`:
/// Waits (bounded) until the card's used memory is back near `base`, so the next load does not overlap a dropped stack.
pub fn wait_released(bus: &str, base: u64) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let used = vram_used(bus).expect("vram_used readable");
        if used <= base + 256 * MIB {
            println!(
                "released: card used {} MiB, baseline {} MiB",
                used / MIB,
                base / MIB
            );
            return;
        }
        assert!(
            Instant::now() < deadline,
            "device memory did not return to the baseline: used {} MiB, baseline {} MiB",
            used / MIB,
            base / MIB
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// From `real_file.rs`, `real_qwen4exp.rs`:
/// The two largest logits with their ids (the lower id wins a tie, as `strata_engine::sampler`).
pub fn top2(x: &[f32]) -> ((u32, f32), (u32, f32)) {
    let (mut b, mut bv) = (0usize, f32::NEG_INFINITY);
    let (mut s, mut sv) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            s = b;
            sv = bv;
            b = i;
            bv = v;
        } else if v > sv {
            s = i;
            sv = v;
        }
    }
    ((b as u32, bv), (s as u32, sv))
}

pub fn greedy(x: &[f32]) -> u32 {
    top2(x).0.0
}

pub fn max_abs(x: &[f32]) -> f64 {
    x.iter().fold(0f64, |m, &v| m.max(f64::from(v.abs())))
}

/// From `real_bisect.rs`:
/// The gap between the 8th and 9th largest router probabilities (the route margin).
///
/// From `real_file.rs`:
/// The gap between the `k`-th and the `(k+1)`-th largest probability (the route margin at the boundary).
pub fn margin(probs: &[f32], k: usize) -> f64 {
    let mut v: Vec<f32> = probs.to_vec();
    v.sort_by(|a, b| b.partial_cmp(a).expect("finite"));
    f64::from(v[k - 1] - v[k])
}

pub fn same_set(a: &[usize], b: &[usize]) -> bool {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    a.sort_unstable();
    b.sort_unstable();
    a == b
}

/// From `real_bisect.rs`, `real_file.rs`, `real_qwen4exp.rs`:
/// Deterministic uniform noise in [-1, 1) (a seeded LCG; no crate needed).
#[derive(Default)]
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    v[v.len() / 2]
}

/// From `delta_mixer.rs`:
/// A Q8_0 matrix as the mixer takes it.
///
/// From `gated_attention.rs`:
/// A Q8_0 matrix as the device takes it.
pub fn q8_matrix(bytes: &[u8]) -> MixerMatrix<'_> {
    MixerMatrix {
        bytes,
        kind: WeightKind::Q8_0,
    }
}

/// From `g3b_ops.rs`, `iq_gather.rs`:
/// Reads `n` f32 values the graph's `out` buffer holds after one execution.
pub fn read(gpu: &Gpu, graph: &Graph, out: &wgpu::Buffer, n: usize) -> Vec<f32> {
    let staging = gpu.staging((n * 4) as u64);
    graph
        .execute(gpu, Some((out, &staging, (n * 4) as u64)))
        .expect("graph");
    gpu.map_read_f32(&staging, n).expect("readback")
}

/// From `matvec_t.rs`:
/// F32 weight rows (the random byte generator would make NaNs).
///
/// From `qsa.rs`:
/// F32 weight rows (little-endian), as `GgmlType::F32` holds them.
pub fn f32_rows(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    unit_vec(rng, rows * cols)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// From `layer35.rs`, `layer4.rs`:
/// The GGUF payload bytes of `names` as the device holds them: the stored bytes, and 4 bytes per value for the 16-bit
/// tensors that the device holds as f32.
pub fn device_bytes(set: &GgufSet, names: &[String]) -> u64 {
    names
        .iter()
        .map(|n| {
            let info = set
                .tensor_info(n)
                .unwrap_or_else(|| panic!("no tensor {n}"));
            match info.ty {
                GgmlType::Bf16 | GgmlType::F16 => 4 * info.n_elements(),
                _ => set.tensor_data(n).expect("data").len() as u64,
            }
        })
        .sum()
}

/// From `hybrid35.rs`, `hybrid4.rs`:
/// A probe with a fixed free figure and a list of layer counts whose build fails with `OutOfMemory` (the test seam of
/// S19-R063; no VRAM is exhausted).
///
/// From `hybrid_vram.rs`:
/// A probe with a fixed free figure and a list of layer counts whose build fails with `OutOfMemory`.
pub struct Fake {
    pub free: Option<u64>,
    pub fail: Vec<usize>,
}

impl DevicePlacement for Fake {
    fn free_bytes(&self) -> Option<u64> {
        self.free
    }

    fn fail_build(&self, k: usize) -> Option<GpuError> {
        self.fail.contains(&k).then(|| GpuError::OutOfMemory {
            context: format!("injected at K={k}"),
        })
    }
}
