//! Optional HIP (ROCm) backend (spec S11-R013, ADR 0009).
//!
//! This crate is the AMD/HIP counterpart of [`strata-gpu`]'s WGSL path: a safe wrapper over the HIP runtime, the
//! vendored quantised matvec kernels of the upstream Strata checkout (MIT; see `hip/README.md`), and our own kernels
//! for the model graph. The first milestone runs a whole `qwen3moe` forward with the CPU reference's arithmetic
//! orders, so its logits can be compared strictly against `strata_engine::qwen3moe`.
//!
//! Without ROCm's `hipcc` the build script compiles a stub (`hip/stub.c`): the API exists and returns
//! [`HipError::Missing`], so the workspace builds on machines without a ROCm toolchain.

#![allow(unsafe_code)] // the safe layer wraps the HIP runtime directly; every block carries a SAFETY comment

mod ffi;

pub mod bailing;
mod batch;
mod chunk;
mod cpu_pool;
pub use cpu_pool::{PoolCounts, PoolStats};
pub mod deepseek2;
mod expert_path;
pub mod expert_place;
mod expert_stage;
pub use expert_stage::StageCounts;
mod gemm;
pub mod gptoss;
pub mod granite;
mod hc_path;
mod host_cache;
mod kvfmt;
pub mod lfm2;
mod mamba2;
mod mla;
pub use batch::{RowSel, RowsAct};
pub use expert_place::{DEFAULT_SEGMENT_BYTES, MIN_SEGMENT_BYTES};
pub use kvfmt::{KvPlan, KvSide, format_codes};
pub(crate) mod dense_seq;
pub mod gemma4;
mod mat;
pub mod model35;
pub mod model4;
pub mod moe;
pub mod nemotron;
pub mod offload;
mod qsa_plan;
mod shapes;
mod shared_impl;
mod spin_pool;
pub(crate) mod weights;
mod whole_model;

use std::ffi::CStr;
use std::fmt;
use std::os::raw::c_char;

use strata_gguf::GgmlType;

/// `offset + need <= bytes`, without wrapping: a huge offset must not pass a range guard by overflowing.
pub(crate) fn fits(offset: usize, need: usize, bytes: usize) -> bool {
    offset.checked_add(need).is_some_and(|end| end <= bytes)
}

/// The product of a shape's sizes, `usize::MAX` when it overflows: no buffer holds that, so a range guard refuses it.
pub(crate) fn product(sizes: &[usize]) -> usize {
    sizes.iter().fold(1, |n, &s| n.saturating_mul(s))
}

/// `at + n` cells of `cell` bytes each fit in `bytes`, without wrapping; `at` counts cells.
pub(crate) fn cells_fit(at: usize, n: usize, cell: usize, bytes: usize) -> bool {
    at.checked_add(n)
        .and_then(|end| end.checked_mul(cell))
        .is_some_and(|end| end <= bytes)
}

/// `at + n` f32 values fit in `bytes`; `at` counts values, not bytes.
pub(crate) fn f32_fits(at: usize, n: usize, bytes: usize) -> bool {
    cells_fit(at, n, 4, bytes)
}

/// One unsigned host argument of a C kernel whose parameter is `int`, without a truncating `as i32`.
fn int<N>(n: N) -> Result<i32, HipError>
where
    N: TryInto<i32> + Copy + fmt::Display,
{
    let invalid = || {
        HipError::Invalid(format!(
            "HIP kernel argument {n} is outside 0..={}",
            i32::MAX
        ))
    };
    match n.try_into() {
        Ok(v) if v >= 0 => Ok(v),
        _ => Err(invalid()),
    }
}

/// Checks every argument before a wrapper computes offsets or casts any of them for the C ABI.
pub(crate) fn int_args<N>(values: &[N]) -> Result<(), HipError>
where
    N: TryInto<i32> + Copy + fmt::Display,
{
    for &n in values {
        int(n)?;
    }
    Ok(())
}

#[cfg(test)]
mod rope_table_tests {
    use super::{TableKey, TablePlan, table_plan};

    // covers S19-R154
    #[test]
    fn a_rope_table_serves_shorter_calls_from_its_own_position() {
        let key = |n_rot, step, multi| TableKey { n_rot, step, multi };
        let many = key(64, 1, true);
        let one = key(64, 1, false);
        let held = [(one, Some((7, 1)), 256), (many, Some((100, 16)), 4096)];
        for (k, pos0, rows, need, plan) in [
            (many, 100, 16, 4096, TablePlan::Hit(1)),
            (many, 100, 2, 512, TablePlan::Hit(1)),
            (many, 100, 17, 4352, TablePlan::Grow(1)),
            (many, 101, 16, 4096, TablePlan::Rewrite(1)),
            (many, 0, 32, 8192, TablePlan::Grow(1)),
            // a one-row call neither uses nor replaces the table of several rows
            (one, 100, 1, 256, TablePlan::Rewrite(0)),
            (one, 7, 1, 256, TablePlan::Hit(0)),
            (key(64, 2, true), 100, 16, 4096, TablePlan::New),
            (key(32, 1, true), 100, 16, 4096, TablePlan::New),
        ] {
            assert_eq!(
                table_plan(held, k, pos0, rows, need),
                plan,
                "{k:?} {pos0} {rows}"
            );
        }
        // a table whose upload failed holds nothing
        let empty = [(many, None, 4096)];
        assert_eq!(table_plan(empty, many, 0, 16, 4096), TablePlan::Rewrite(0));
    }
}

#[cfg(test)]
mod int_test {
    // covers S11-R011: the last value the C `int` takes, and the first it does not
    #[test]
    fn the_i32_boundary_is_checked_without_truncation() {
        assert_eq!(super::int(i32::MAX as usize).ok(), Some(i32::MAX));
        assert!(super::int(i32::MAX as usize + 1).is_err());
    }
}

/// The format flags of a triple quantisation of `n` values (bit 0 Q8_0, bit 1 Q8_1, bit 2 Q8_K) after checking that `n` is
/// whole 256-blocks, at least one format is asked for, and every destination holds what the kernel writes.
fn triple_flags(
    n: usize,
    q80: Option<(&Buffer, &Buffer)>,
    q81: Option<&Buffer>,
    q8k: Option<(&Buffer, &Buffer)>,
) -> Result<i32, HipError> {
    let flags = i32::from(q80.is_some())
        | (i32::from(q81.is_some()) << 1)
        | (i32::from(q8k.is_some()) << 2);
    let Some(q8k_need) = shapes::q8_k_aligned(n).filter(|_| flags != 0 && n != 0 && n <= 1 << 24)
    else {
        return Err(HipError::Invalid(format!(
            "triple quantisation of {n} values (formats {flags}): bad width"
        )));
    };
    // A whole Q8_K block also contains a whole number of 32-value blocks.
    let q80_need = shapes::q8_0_scratch(n);
    let q81_need = shapes::q8_1_scratch(n, 1);
    let small = |b: &Buffer, need: usize| b.bytes < need;
    if q80.is_some_and(|(d, q)| small(d, q80_need.scales) || small(q, q80_need.data))
        || q81.is_some_and(|b| small(b, q81_need))
        || q8k.is_some_and(|(d, q)| small(d, q8k_need.scales) || small(q, q8k_need.data))
    {
        return Err(HipError::Invalid(format!(
            "triple quantisation of {n} values: a destination is too small"
        )));
    }
    Ok(flags)
}

/// Checked buffer sizes of a PLE dilated convolution: the history `(kern - 1) * dil * dh`, the weights `dh * kern`,
/// and `rows` rows of activations/out (`rows * dh`), all in bytes. Shared by the single-token and row-batched entry
/// points so the two cannot drift: kernel 1 or dilation 0 makes the history window zero and the kernel's tail index
/// negative (a write before the allocation).
pub(crate) fn ple_conv_shapes(
    dh: usize,
    kern: usize,
    dil: usize,
    rows: usize,
) -> Result<(usize, usize, usize), HipError> {
    if dh == 0 || kern < 2 || dil == 0 {
        return Err(HipError::Invalid(format!(
            "ple_conv needs a nonzero head width, a kernel of at least 2 and a nonzero dilation (head {dh}, kernel {kern}, dilation {dil})"
        )));
    }
    let hist = (kern - 1)
        .checked_mul(dil)
        .and_then(|n| n.checked_mul(dh))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| HipError::Invalid("ple_conv history size overflows".into()))?;
    let weight = dh
        .checked_mul(kern)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| HipError::Invalid("ple_conv weight size overflows".into()))?;
    let vector = rows
        .checked_mul(dh)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| HipError::Invalid("ple_conv vector size overflows".into()))?;
    Ok((hist, weight, vector))
}

/// The code the stub returns when the HIP backend is not built.
const MISSING: i32 = 1000;

/// Errors of the HIP backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HipError {
    /// The crate was built without ROCm's `hipcc` (or no AMD GPU is visible).
    Missing,
    /// A HIP runtime call failed.
    Hip {
        /// The operation that failed.
        op: &'static str,
        /// The HIP error code.
        code: i32,
        /// `hipGetErrorString`'s text.
        message: String,
    },
    /// The model or kernel asked for a weight kind this milestone does not run.
    Unsupported(String),
    /// A buffer, shape or argument does not fit.
    Invalid(String),
    /// The call must run between requests, and a request is open ([`Hip::begin_request`], ADR 0021 D7).
    RequestOpen(String),
}

impl fmt::Display for HipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => write!(
                f,
                "the HIP backend was not built (ROCm hipcc not found or no AMD GPU visible)"
            ),
            Self::Hip { op, code, message } => write!(f, "HIP {op} failed ({code}): {message}"),
            Self::Unsupported(what) => write!(f, "HIP backend: {what}"),
            Self::Invalid(what) => write!(f, "HIP backend: {what}"),
            Self::RequestOpen(what) => write!(f, "HIP backend: {what} (a request is open)"),
        }
    }
}

impl std::error::Error for HipError {}

impl HipError {
    /// Whether the runtime found no memory for an allocation (`hipErrorOutOfMemory`).
    pub(crate) fn out_of_memory(&self) -> bool {
        matches!(self, Self::Hip { code: 2, .. })
    }
}

static RUNTIME_OPENED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this process has opened HIP, also when that failed: the runtime keeps memory of the card from then on (S27-R011).
#[must_use]
pub fn runtime_opened() -> bool {
    RUNTIME_OPENED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The cards of the amdgpu driver: `mem_info_vram_total` and, where it can be read, that minus `mem_info_vram_used`, in bytes.
/// Nothing without amdgpu sysfs.
fn sysfs_cards() -> impl Iterator<Item = (usize, Option<usize>)> {
    let entries = std::fs::read_dir("/sys/class/drm").into_iter().flatten();
    entries.flatten().filter_map(|entry| {
        let dir = entry.path().join("device");
        let read = |name: &str| -> Option<usize> {
            std::fs::read_to_string(dir.join(name))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        let total = read("mem_info_vram_total")?;
        let free = read("mem_info_vram_used").map(|used| total.saturating_sub(used));
        Some((total, free))
    })
}

/// The card's free memory as `rocm-smi` and the kernel driver see it, in bytes: that of the DRM device whose total equals
/// `total` (the first match when two cards are identical). `None` without such a device (not Linux, no amdgpu sysfs).
fn sysfs_card_free(total: usize) -> Option<usize> {
    sysfs_cards().find(|(t, _)| *t == total)?.1
}

/// The free memory of the amdgpu card that has the most, in bytes, by the kernel's counters and without opening HIP: no
/// [`Hip::free_bytes_now`] that reads these counters gives more. `None` without them.
#[must_use]
pub fn most_card_free() -> Option<usize> {
    sysfs_cards().filter_map(|(_, free)| free).max()
}

/// The free memory every size decision uses: the smaller of what `hipMemGetInfo` reports and what the driver's own counter
/// says. On the development card (RX 9070 XT, ROCm 7.2) `hipMemGetInfo` reports about 17.0 of 17.1 GB free while the
/// desktop and another service already hold 2.7 GB (`mem_info_vram_used`, the figure `rocm-smi` shows), so a plan made from it
/// alone leaves other programs less than the reserve it was asked to keep (measured, ADR 0021 "Stage 5 built").
fn card_free(total: usize, hip_free: usize) -> usize {
    sysfs_card_free(total).map_or(hip_free, |sys| sys.min(hip_free))
}

/// The selected device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// `hipDeviceProp_t::name` (for example "AMD Radeon RX 9070 XT").
    pub name: String,
    /// Total device memory in bytes.
    pub total_bytes: usize,
    /// Free device memory in bytes at open time.
    pub free_bytes: usize,
}

/// The first validation code of the C ABI (`hip/include/strata/kernels/validate.h`); codes from here up are argument
/// rejections, not `hipError_t` values.
const FIRST_VALIDATION: i32 = 2001;
/// One past the last validation code (`kBuffer` = 2011).
const LAST_VALIDATION: i32 = 2011;

/// Refuses a residual read back from the device layers (ADR 0042): a non-finite value names the last device layer
/// instead of letting the CPU tail blame its own first layer.
pub(crate) fn check_device_residual(values: &[f32], device_layers: usize) -> Result<(), HipError> {
    match values.iter().position(|v| !v.is_finite()) {
        Some(i) => Err(HipError::Invalid(format!(
            "the residual from device layer {} is not finite ({} at {i} of {}); a poisoned weight or an overflow",
            device_layers.saturating_sub(1),
            values[i],
            values.len()
        ))),
        None => Ok(()),
    }
}

/// Diagnostic for the split engines (ADR 0042): with `STRATA_HIP_CHECK` set, reports the first non-finite value in
/// `what` (and the largest magnitude seen). It changes nothing when the variable is absent.
pub(crate) fn debug_values(values: &[f32], what: &str) -> Result<(), HipError> {
    if !strata_gguf::switch::given("STRATA_HIP_CHECK") {
        return Ok(());
    }
    if let Some(i) = values.iter().position(|v| !v.is_finite()) {
        let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        return Err(HipError::Invalid(format!(
            "DEBUG non-finite {what}: {} at {i} of {} (max |v| {max:e})",
            values[i],
            values.len()
        )));
    }
    Ok(())
}

/// Checks a HIP result, mapping the stub's code to [`HipError::Missing`] and the C ABI's argument codes
/// (`2001..=2011`) to [`HipError::Invalid`] with the code and the C side's text, so a failure names the call and the
/// class of bad argument.
fn check(op: &'static str, code: i32) -> Result<(), HipError> {
    if code == 0 {
        return Ok(());
    }
    if code == MISSING {
        return Err(HipError::Missing);
    }
    let message = error_string(code);
    if (FIRST_VALIDATION..=LAST_VALIDATION).contains(&code) {
        return Err(HipError::Invalid(format!("{op}: {message} (code {code})")));
    }
    Err(HipError::Hip { op, code, message })
}

fn error_string(code: i32) -> String {
    // SAFETY: the C wrapper returns a NUL-terminated static string for any code.
    let p = unsafe { ffi::strata_hip_error_string(code) };
    if p.is_null() {
        return format!("error {code}");
    }
    // SAFETY: non-null and NUL-terminated per the C ABI above.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// RoPE scaling constants for the kernels (see `RopeCfg` in `kernels.hip`): computed on the host by the engine's own
/// functions so the device applies exactly the CPU's per-pair formula.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RopeCfg {
    scaled: i32,
    freq_scale: f32,
    ext_factor: f32,
    mscale: f32,
    corr_low: f32,
    corr_high: f32,
    /// The device address of the (cos, sin) table of this launch (`kernels.hip` `RopeCfg::tab`); 0 = none.
    tab: u64,
}

const _: () = assert!(std::mem::size_of::<RopeCfg>() == 32);

/// A device table of the (cos, sin) pairs of `rows` positions `pos0 + r * step`, for `n_rot` rotated dimensions (`step` 1:
/// consecutive tokens; a QSA ratio: the first cells of a chunk's pooled indexer blocks, S19-R122).
struct RopeTable {
    key: TableKey,
    /// The positions its buffer holds: the first one and how many; none until an upload has gone through.
    filled: Option<(usize, usize)>,
    buf: Buffer,
}

/// What tells the rope tables apart (S19-R154): rotated dims, position step, and one row or several.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TableKey {
    n_rot: usize,
    step: usize,
    multi: bool,
}

/// How a call for some rows gets its rope table ([`table_plan`]).
#[derive(Debug, PartialEq, Eq)]
enum TablePlan {
    /// Table `.0` holds the rows.
    Hit(usize),
    /// Table `.0` is rewritten in place.
    Rewrite(usize),
    /// Table `.0` is replaced by a larger one.
    Grow(usize),
    /// There is no table of this kind yet.
    New,
}

/// The table for `rows` positions from `pos0`, `need` bytes, among `tables` (their key, filled positions and buffer bytes): one
/// of the same key and first position serves any call with at most its rows, another one is rewritten.
fn table_plan(
    tables: impl IntoIterator<Item = (TableKey, Option<(usize, usize)>, usize)>,
    key: TableKey,
    pos0: usize,
    rows: usize,
    need: usize,
) -> TablePlan {
    let of_key = tables.into_iter().enumerate().find(|(_, t)| t.0 == key);
    match of_key {
        None => TablePlan::New,
        Some((i, (_, Some((p, n)), _))) if p == pos0 && rows <= n => TablePlan::Hit(i),
        Some((i, (_, _, bytes))) if bytes >= need => TablePlan::Rewrite(i),
        Some((i, _)) => TablePlan::Grow(i),
    }
}

impl RopeCfg {
    /// The plain rotation.
    pub const NONE: Self = Self {
        scaled: 0,
        freq_scale: 1.0,
        ext_factor: 0.0,
        mscale: 1.0,
        corr_low: 0.0,
        corr_high: 0.0,
        tab: 0,
    };

    /// The constants of `scaling` for `n_rot` rotated dimensions, as `rope_pair_cos_sin` derives them.
    #[must_use]
    pub fn of(scaling: &strata_engine::rope::RopeScaling, n_rot: usize) -> Self {
        if scaling.is_none() {
            return Self::NONE;
        }
        let (low, high) = scaling.corr_dims(n_rot);
        let freq_scale = scaling.freq_scale() as f32;
        let mut mscale = scaling.attn_factor as f32;
        let ext_factor = scaling.ext_factor as f32;
        if ext_factor != 0.0 {
            mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
        }
        Self {
            scaled: 1,
            freq_scale,
            ext_factor,
            mscale,
            corr_low: low as f32,
            corr_high: high as f32,
            tab: 0,
        }
    }
}

/// The HIP runtime and one stream. Buffers and kernel calls borrow it.
pub struct Hip {
    stream: ffi::HipStream,
    info: DeviceInfo,
    /// Routed-expert bytes still allowed in video memory (expert offload); `u64::MAX` = no limit.
    expert_budget: std::sync::atomic::AtomicU64,
    /// Routed-expert bytes placed in pinned host memory so far.
    offloaded: std::sync::atomic::AtomicU64,
    /// Whether [`Self::set_expert_vram_budget`] was called: the models then count their routed uses (S23-R018).
    expert_offload: std::sync::atomic::AtomicBool,
    /// Whether the models loaded from now on count their routed experts on the device (S08-R013, opt-in; see
    /// [`RouteCounts`]). Off: no counter buffer is allocated and no counting kernel is launched.
    route_counting: std::sync::atomic::AtomicBool,
    /// Fast matvec mode (see [`Hip::set_fast_matvec`]).
    fast_matvec: std::sync::atomic::AtomicBool,
    /// The fewest query rows for which the split attention takes the matrix-core kernel (see [`Hip::set_attn_matrix_core_rows`]).
    attn_wmma_rows: std::sync::atomic::AtomicUsize,
    /// Native launches made so far (tests assert the fast path ran).
    fast_launches: std::sync::atomic::AtomicU64,
    /// The prefill GEMM's rocBLAS handle and fp16 scratch buffers (ADR 0030), made on first use.
    gemm: gemm::GemmState,
    /// Cells of the device-resident KV ring (the dense models' `--kv-resident`); 0 = the full cache on the device.
    kv_window: std::sync::atomic::AtomicUsize,
    /// Storage format of the keys and of the values (0 f32, 1 f16, 2 int8, 3 q4): appended cells are rounded to what the
    /// CPU engine's quantised cache would return.
    kv_formats: [std::sync::atomic::AtomicI32; 2],
    /// Flag/config overrides of the file's RoPE scaling (resolved against the file at model load) and the scaling in
    /// force for this device's models.
    rope_args: std::sync::Mutex<Option<strata_engine::rope::RopeScalingArgs>>,
    rope: std::sync::Mutex<strata_engine::rope::RopeScaling>,
    /// Device tables of the CPU engine's (cos, sin) values, one per (rotated dimensions, rows), refilled when the first
    /// position changes (so one small upload per token, not one per layer).
    rope_tables: std::sync::Mutex<Vec<RopeTable>>,
    /// Staging rows of the packed MLA latent cache writes (grown on demand).
    mla_stage: std::sync::Mutex<Option<Buffer>>,
    /// The pinned bounce buffers of large uploads from pageable memory (S19-R173), made on first use.
    bounce: std::sync::Mutex<Option<Bounce>>,
    /// The test-only expert-table layout (ADR 0021 stage 1): `None` in production, so no table is built.
    expert_table: std::sync::Mutex<Option<ExpertTableLayout>>,
    /// Expert tables uploaded to the device so far.
    expert_tables: std::sync::atomic::AtomicU64,
    /// The learned profile of the per-expert placement (ADR 0021 stage 2); `None` keeps the per-tensor placement.
    expert_profile: std::sync::Mutex<Option<std::sync::Arc<strata_engine::expert_plan::Profile>>>,
    /// The device segment size of the per-expert placement, bytes (ADR 0021 D5).
    expert_segment: std::sync::atomic::AtomicU64,
    /// Host memory the pinned homes must fit in, when set (test override; `None` reads `MemAvailable`).
    host_mem_available_override: std::sync::Mutex<Option<u64>>,
    /// Host LRU expert cache policy (Q5): cold experts stay in the GGUF and are staged into pinned host slots
    /// on demand. Off in the library; the server turns it on from the environment before a `qwen4exp` load.
    host_cache: std::sync::Mutex<host_cache::HostExpertPolicy>,
    /// Nanoseconds and bytes spent staging missed experts from the GGUF into the host cache (`take_host_copy`).
    host_copy: [std::sync::atomic::AtomicU64; 3],
    /// Whether a model loaded on this handle was planned per expert.
    expert_placed: std::sync::atomic::AtomicBool,
    /// The published placement of the planned model (test support; see [`expert_place::PlacementReport`]).
    placement_report: std::sync::Mutex<expert_place::PlacementReport>,
    /// Test switch (ADR 0021 stage 2, S08-R015): the 1-based segment allocation that fails, `0` when off.
    segment_fault_at: std::sync::atomic::AtomicU64,
    /// Whether the injected failure repeats for every segment allocation from `segment_fault_at` on.
    segment_fault_persistent: std::sync::atomic::AtomicBool,
    /// Segment allocations counted since the switch was armed.
    segment_allocs: std::sync::atomic::AtomicU64,
    /// Bytes of the segment allocation that failed in the current placement attempt; the replan takes it.
    segment_failure: std::sync::Mutex<Option<u64>>,
    /// Bytes of the last allocation of any kind that ran out of memory in the current placement attempt (the replan
    /// takes it when no expert segment failed: a KV, scratch or dense allocation that did not fit beside the experts).
    alloc_failure: std::sync::Mutex<Option<u64>>,
    /// ADR 0056 G2 (S19-R155): set once the engine's load and warm-up are done ([`Self::seal`]); from then on a device
    /// allocation outside a declared scope is counted in `late_bytes`.
    sealed: std::sync::atomic::AtomicBool,
    /// Depth of the declared scopes ([`Self::declare`]): the in-place resize and the adaptive pass, whose bytes the
    /// governor planned.
    declared: std::sync::atomic::AtomicUsize,
    /// Device bytes allocated after [`Self::seal`] outside a declared scope.
    late_bytes: std::sync::atomic::AtomicU64,
    /// ADR 0056 G4 (S19-R159): a shrink may run while a request is open (the in-request guard, at a pass boundary).
    resize_in_request: std::sync::atomic::AtomicBool,
    /// Whether the BF16 hyper-connection down/up matrices are requantised to Q8_0 at load ([`Self::hc_q8_0`]).
    hc_q8_0: bool,
    /// A cap on the query rows one prompt-attention launch carries (0: the scores scratch decides); tests use it to force sub-blocks.
    attn_rows_cap: std::sync::atomic::AtomicUsize,
    /// Whether a prompt chunk's one-phase buffers share one allocation ([`Self::set_chunk_arena`], S19-R124).
    chunk_arena: std::sync::atomic::AtomicBool,
    /// Requests open on this handle ([`Self::begin_request`]); a swap pass is refused while any is (ADR 0021 D7).
    requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Test switch (ADR 0021 stage 4): the swap copy that fails once, counted from the arming (0 is off).
    swap_fault_at: std::sync::atomic::AtomicU64,
    /// Swap copies made since the switch was armed.
    swap_copies: std::sync::atomic::AtomicU64,
}

thread_local! {
    /// Device and pinned buffers owned by this thread and not yet dropped (test support, [`live_device_buffers`]).
    static LIVE_BUFFERS: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
    /// Owned buffers this thread ever made (test support, [`device_buffers_made`]): the gross count, which a free does not lower.
    static BUFFERS_MADE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The order of uploads, stream syncs and buffer frees on this thread while recording (test support, [`record_device_events`]).
    static EVENTS: std::cell::RefCell<Option<Vec<&'static str>>> = const { std::cell::RefCell::new(None) };
}

/// Starts (`true`, with an empty log) or stops (`false`, discarding it) recording the order of `"upload"`, `"sync"` and
/// `"free"` events on the calling thread (test support: the order a shrink frees its segments in relative to the table upload
/// and the stream sync, ADR 0021 D7).
#[doc(hidden)]
pub fn record_device_events(on: bool) {
    EVENTS.with(|e| *e.borrow_mut() = on.then(Vec::new));
}

/// The events recorded since [`record_device_events`] started, leaving the log empty and recording on.
#[doc(hidden)]
#[must_use]
pub fn take_device_events() -> Vec<&'static str> {
    EVENTS.with(|e| {
        e.borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    })
}

fn note_event(what: &'static str) {
    EVENTS.with(|e| {
        if let Some(v) = e.borrow_mut().as_mut() {
            v.push(what);
        }
    });
}

/// The number of owned device and pinned buffers the calling thread has made so far (test support: a gross allocation count;
/// [`live_device_buffers`] is the net one, so an allocation that is freed again before the call is invisible to it).
#[doc(hidden)]
#[must_use]
pub fn device_buffers_made() -> u64 {
    BUFFERS_MADE.with(std::cell::Cell::get)
}

/// The number of owned device and pinned buffers that are alive on the calling thread (test support: a leak check).
/// A borrowed view is not counted, because it never frees its memory.
#[doc(hidden)]
#[must_use]
pub fn live_device_buffers() -> i64 {
    LIVE_BUFFERS.with(std::cell::Cell::get)
}

/// Live device bytes across the process (pinned host memory excluded). Test support: the plan functions claim to cover
/// every allocation, so a load can be checked against its plan.
/// Token rows of a `qwen4exp` prompt chunk on the grouped expert launches unless `STRATA_HIP_CHUNK_ROWS` says otherwise
/// (ADR 0051): every routed expert is read once a chunk, so an 8k prompt in two chunks reads each host-resident expert
/// twice instead of four times at 2,048 rows. With the one-phase buffers in one arena (S19-R124) a 4,096-row chunk takes
/// less device memory than a 2,048-row one did before (Qwen4-35B-A3B: ~212 KB a row).
pub(crate) const QWEN4_CHUNK_ROWS: usize = 4096;

static LIVE_DEVICE_BYTES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// The device bytes currently allocated (not pinned host memory).
#[doc(hidden)]
#[must_use]
pub fn live_device_bytes() -> u64 {
    LIVE_DEVICE_BYTES
        .load(std::sync::atomic::Ordering::Relaxed)
        .max(0) as u64
}

fn count_device_bytes(delta: i64) {
    LIVE_DEVICE_BYTES.fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
}

/// Counts one owned buffer on this thread.
fn count_buffer(delta: i64) {
    LIVE_BUFFERS.with(|c| c.set(c.get() + delta));
    if delta < 0 {
        note_event("free");
    }
    if delta > 0 {
        BUFFERS_MADE.with(|c| c.set(c.get() + delta as u64));
    }
}

/// How the test switch [`Hip::set_expert_table_layout`] lays out a routed expert tensor (ADR 0021 stage 1). Test only:
/// production never sets it, and the default path builds no table.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTableLayout {
    /// Expert `e` stored at slot `e`, with the table pointing at it (the table's identity).
    Identity,
    /// Expert `e` stored at a seeded cyclic permutation of the slots (every expert moves; the table maps it back).
    Permuted(u64),
    /// Expert `e` stored at slot `e`, and every other expert also copied to device memory: the table points at the device
    /// copy for those and at the tensor's own (possibly pinned host) bytes for the rest.
    Mixed(u64),
}

impl fmt::Debug for Hip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hip").field("info", &self.info).finish()
    }
}

impl Hip {
    /// Whether the real kernels were built, as opposed to the no-`hipcc` stub. This says nothing about a visible GPU.
    #[must_use]
    pub fn is_built() -> bool {
        cfg!(hip_backend)
    }

    /// Whether an AMD GPU and the built kernels are available.
    #[must_use]
    pub fn is_available() -> bool {
        // SAFETY: a plain device-count query.
        unsafe { ffi::strata_hip_device_count() > 0 }
    }

    /// Opens device 0 and creates a stream.
    ///
    /// # Errors
    /// [`HipError::Missing`] without a ROCm build/GPU; [`HipError::Hip`] when the runtime fails.
    pub fn open() -> Result<Self, HipError> {
        // SAFETY: queried before any other call; the count bounds device 0.
        if unsafe { ffi::strata_hip_device_count() } <= 0 {
            return Err(HipError::Missing);
        }
        // also when the open then fails: what the runtime keeps in that case is not known
        RUNTIME_OPENED.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut name = [0 as c_char; 256];
        let (mut total, mut free_bytes) = (0usize, 0usize);
        // SAFETY: the buffer is 256 bytes and the out-pointers are valid.
        check("device info", unsafe {
            ffi::strata_hip_device_info(0, name.as_mut_ptr(), 256, &mut total, &mut free_bytes)
        })?;
        // SAFETY: a valid NUL-terminated buffer written by the call above.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mut stream = std::ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        check("stream create", unsafe {
            ffi::strata_hip_stream_create(&mut stream)
        })?;
        Ok(Self {
            stream,
            expert_budget: std::sync::atomic::AtomicU64::new(u64::MAX),
            offloaded: std::sync::atomic::AtomicU64::new(0),
            expert_offload: std::sync::atomic::AtomicBool::new(false),
            route_counting: std::sync::atomic::AtomicBool::new(false),
            fast_matvec: std::sync::atomic::AtomicBool::new(false),
            attn_wmma_rows: std::sync::atomic::AtomicUsize::new(16),
            fast_launches: std::sync::atomic::AtomicU64::new(0),
            gemm: gemm::GemmState::default(),
            kv_window: std::sync::atomic::AtomicUsize::new(0),
            kv_formats: [
                std::sync::atomic::AtomicI32::new(0),
                std::sync::atomic::AtomicI32::new(0),
            ],
            rope_args: std::sync::Mutex::new(None),
            rope: std::sync::Mutex::new(strata_engine::rope::RopeScaling::none()),
            rope_tables: std::sync::Mutex::new(Vec::new()),
            mla_stage: std::sync::Mutex::new(None),
            bounce: std::sync::Mutex::new(None),
            expert_table: std::sync::Mutex::new(None),
            expert_tables: std::sync::atomic::AtomicU64::new(0),
            expert_profile: std::sync::Mutex::new(None),
            expert_segment: std::sync::atomic::AtomicU64::new(expert_place::DEFAULT_SEGMENT_BYTES),
            host_mem_available_override: std::sync::Mutex::new(None),
            host_cache: std::sync::Mutex::new(host_cache::HostExpertPolicy::off()),
            host_copy: [const { std::sync::atomic::AtomicU64::new(0) }; 3],
            expert_placed: std::sync::atomic::AtomicBool::new(false),
            placement_report: std::sync::Mutex::new(expert_place::PlacementReport::default()),
            segment_fault_at: std::sync::atomic::AtomicU64::new(0),
            segment_fault_persistent: std::sync::atomic::AtomicBool::new(false),
            segment_allocs: std::sync::atomic::AtomicU64::new(0),
            segment_failure: std::sync::Mutex::new(None),
            alloc_failure: std::sync::Mutex::new(None),
            sealed: std::sync::atomic::AtomicBool::new(false),
            declared: std::sync::atomic::AtomicUsize::new(0),
            late_bytes: std::sync::atomic::AtomicU64::new(0),
            resize_in_request: std::sync::atomic::AtomicBool::new(false),
            attn_rows_cap: std::sync::atomic::AtomicUsize::new(0),
            chunk_arena: std::sync::atomic::AtomicBool::new(strata_gguf::switch::default_on(
                "STRATA_CHUNK_ARENA",
            )),
            // on unless `STRATA_HC_Q8_0=0` (768 MiB on the IQ3_S pack for a mean KLD of 0.0245, vram-reduction.md)
            hc_q8_0: strata_gguf::switch::default_on("STRATA_HC_Q8_0"),
            requests: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            swap_fault_at: std::sync::atomic::AtomicU64::new(0),
            swap_copies: std::sync::atomic::AtomicU64::new(0),
            info: DeviceInfo {
                name,
                total_bytes: total,
                free_bytes: card_free(total, free_bytes),
            },
        })
    }

    /// The selected device.
    #[must_use]
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Waits for every enqueued call.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the stream reports an error.
    pub fn sync(&self) -> Result<(), HipError> {
        note_event("sync");
        // SAFETY: the stream is owned by `self` and valid until drop.
        check("stream sync", unsafe {
            ffi::strata_hip_stream_sync(self.stream)
        })
    }

    /// Allocates device memory.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the allocation fails (typically out of memory).
    pub fn alloc(&self, bytes: usize) -> Result<Buffer, HipError> {
        let mut p = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer.
        if let Err(e) = check("malloc", unsafe { ffi::strata_hip_malloc(&mut p, bytes) }) {
            if matches!(e, HipError::Hip { code: 2, .. }) {
                *self
                    .alloc_failure
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(bytes as u64);
            }
            return Err(e);
        }
        count_buffer(1);
        count_device_bytes(bytes as i64);
        self.note_late_alloc(bytes);
        // Diagnostic (ADR 0042): with STRATA_HIP_POISON set, a fresh allocation holds a NaN pattern, so a kernel that
        // reads a region nobody wrote produces a visible non-finite value instead of the allocator's leftovers.
        if strata_gguf::switch::given("STRATA_HIP_POISON") {
            // SAFETY: `p` is the allocation of `bytes` bytes just made, and the stream is this device's own.
            check("memset", unsafe {
                ffi::strata_hip_memset(p, 0xFF, bytes, self.stream)
            })?;
        }
        Ok(Buffer {
            ptr: p,
            bytes,
            host: false,
            packed: false,
            pack_code: 0,
            aux: None,
            preserve: false,
        })
    }

    /// Marks the end of the load and its warm-up (ADR 0056 G2, S19-R155): a device allocation from now on outside a
    /// [`Self::declare`] scope is a late one, counted in [`Self::late_alloc_bytes`] and logged at debug.
    pub fn seal(&self) {
        self.sealed
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Opens (`true`) or closes (`false`) a declared scope: allocations inside one were planned by the caller (the
    /// in-place expert resize, the adaptive pass) and are not late. Scopes nest; every open needs its close.
    pub fn declare(&self, open: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        if open {
            self.declared.fetch_add(1, Relaxed);
        } else {
            let _ = self
                .declared
                .fetch_update(Relaxed, Relaxed, |d| d.checked_sub(1));
        }
    }

    /// Device bytes allocated after [`Self::seal`] outside a declared scope (S19-R155): the allocations the governor
    /// could not see coming. Zero on a well-warmed engine.
    #[must_use]
    pub fn late_alloc_bytes(&self) -> u64 {
        self.late_bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn note_late_alloc(&self, bytes: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.sealed.load(Relaxed) && self.declared.load(Relaxed) == 0 {
            self.late_bytes.fetch_add(bytes as u64, Relaxed);
            tracing::debug!(target: "strata::device", bytes, "device allocation after the load (not declared)");
        }
    }

    /// Allocates one segment of the per-expert placement (ADR 0021 D5, S08-R015). A failure is recorded for the replan
    /// ([`expert_place::load_placed`]). The test switch [`Self::fail_segment_alloc_after`] fails one on purpose; with the
    /// switch off this is one relaxed load and then [`Self::alloc`].
    pub(crate) fn alloc_segment(&self, bytes: usize) -> Result<Buffer, HipError> {
        use std::sync::atomic::Ordering::Relaxed;
        let at = self.segment_fault_at.load(Relaxed);
        let injected = at != 0 && {
            let n = self.segment_allocs.fetch_add(1, Relaxed) + 1;
            n == at || (n >= at && self.segment_fault_persistent.load(Relaxed))
        };
        let result = if injected {
            Err(HipError::Hip {
                op: "malloc (expert segment)",
                code: 2,
                message: "injected by Hip::fail_segment_alloc_after (test switch)".into(),
            })
        } else {
            self.alloc(bytes)
        };
        if result.is_err() {
            *self
                .segment_failure
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(bytes as u64);
        }
        result
    }

    /// Test switch (ADR 0021 stage 2, S08-R015): the `n`th (1-based) expert segment allocation from now fails, once. The
    /// replan then retries with the segments that follow. Hidden from the docs; off unless armed.
    #[doc(hidden)]
    pub fn fail_segment_alloc_after(&self, n: u64) {
        self.arm_segment_fault(n, false);
    }

    /// Test switch (ADR 0021 stage 4): the `n`th (1-based) host-to-device copy of an expert swap from now fails, once. The
    /// copies before it have already been made, so the pass is cut short: the case the server's reload exists for. Hidden.
    #[doc(hidden)]
    pub fn fail_swap_copy_after(&self, n: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.swap_copies.store(0, Relaxed);
        self.swap_fault_at.store(n, Relaxed);
    }

    /// One expert swap copy is about to be made (ADR 0021 stage 4): fails when the test switch names this copy.
    pub(crate) fn swap_copy_check(&self) -> Result<(), HipError> {
        use std::sync::atomic::Ordering::Relaxed;
        let at = self.swap_fault_at.load(Relaxed);
        if at == 0 {
            return Ok(());
        }
        if self.swap_copies.fetch_add(1, Relaxed) + 1 == at {
            self.swap_fault_at.store(0, Relaxed);
            return Err(HipError::Hip {
                op: "memcpy (expert swap)",
                code: 2,
                message: "injected by Hip::fail_swap_copy_after (test switch)".into(),
            });
        }
        Ok(())
    }

    /// Test switch (ADR 0021 stage 2, S08-R015): every expert segment allocation from the `n`th (1-based) on fails. With
    /// `n = 1` no segment can be allocated, so the replan runs down to zero resident experts. Hidden from the docs.
    #[doc(hidden)]
    pub fn fail_segment_allocs_from(&self, n: u64) {
        self.arm_segment_fault(n, true);
    }

    fn arm_segment_fault(&self, n: u64, persistent: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        self.segment_allocs.store(0, Relaxed);
        self.segment_fault_persistent.store(persistent, Relaxed);
        self.segment_fault_at.store(n.max(1), Relaxed);
    }

    /// Takes the bytes of the segment allocation that failed in this attempt, if one did.
    pub(crate) fn take_segment_failure(&self) -> Option<u64> {
        self.segment_failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    /// Takes the bytes of the last allocation that ran out of memory in this attempt, if one did.
    pub(crate) fn take_alloc_failure(&self) -> Option<u64> {
        self.alloc_failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    /// Clears the failure records at the start of a placement attempt.
    pub(crate) fn clear_segment_failure(&self) {
        let _ = self.take_segment_failure();
        let _ = self.take_alloc_failure();
    }

    /// Free video memory right now, in bytes (the device query, not the snapshot taken at open).
    ///
    /// # Errors
    /// [`HipError::Hip`] when the query fails.
    pub fn free_bytes_now(&self) -> Result<usize, HipError> {
        let mut name = [0 as c_char; 256];
        let (mut total, mut free_bytes) = (0usize, 0usize);
        // SAFETY: the buffer is 256 bytes and the out-pointers are valid.
        check("device info", unsafe {
            ffi::strata_hip_device_info(0, name.as_mut_ptr(), 256, &mut total, &mut free_bytes)
        })?;
        Ok(card_free(total, free_bytes))
    }

    /// Whether [`Self::free_bytes_now`] counts what graphics programs hold: only the kernel's counters show it.
    #[must_use]
    pub fn sees_other_programs(&self) -> bool {
        sysfs_card_free(self.info.total_bytes).is_some()
    }

    /// Limits the routed-expert weights loaded from now on to `bytes` of video memory: experts are placed in load order
    /// (the first layers stay resident) and the rest go to pinned host memory that the kernels read over the bus.
    pub fn set_expert_vram_budget(&self, bytes: u64) {
        self.expert_budget
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
        self.offloaded
            .store(0, std::sync::atomic::Ordering::Relaxed);
        self.expert_offload
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the routed experts of the models loaded from now on are under an expert budget (the server's
    /// `--expert-cache-mib`): only then do the models count routed uses (S23-R018).
    #[must_use]
    pub fn expert_offload_set(&self) -> bool {
        self.expert_offload
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Makes the models loaded from now on count their routed experts on the device (S08-R013). Set it before the load:
    /// a model reads the flag once, when it is built. Counting launches one small kernel per router call and reads
    /// nothing back until [`RouteCounts::take`].
    pub fn set_route_counting(&self, on: bool) {
        self.route_counting
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Selects the fast matvec mode for the models loaded from now on (set it before the load: a matrix reads the flag
    /// once, when it is built). Off (the default, and what the test suite runs): every quantised matvec is the CPU
    /// engine's arithmetic bit for bit (the exact kernels, one thread per row, far from the memory bandwidth). On: the
    /// plain (non-routed) quantised matrices of a model use the vendored llama.cpp-derived `native_mmvq` kernels (Q8_1
    /// activations, whole waves per row), several times faster and within the tolerance of the CPU engine but not bit
    /// for bit (ADR 0029).
    pub fn set_fast_matvec(&self, on: bool) {
        self.fast_matvec
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Sets the fewest query rows for which the split-KV attention uses the matrix-core kernel (default 16, the prompt chunks).
    /// With 1 a decode step and a verify window take it too, and the crossovers below which the generic row kernel is faster are the
    /// ones measured on the Ternary Bonsai 2.5 shape (see `attention_rows`). The matrix-core kernel rounds the queries, keys and
    /// values to binary16 for its products (f32 accumulation), so a model whose decode is held to the CPU engine's arithmetic keeps
    /// the default.
    pub fn set_attn_matrix_core_rows(&self, rows: usize) {
        self.attn_wmma_rows.store(
            rows.clamp(1, i32::MAX as usize),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// The setting of [`Self::set_attn_matrix_core_rows`].
    #[must_use]
    pub fn attn_matrix_core_rows(&self) -> usize {
        self.attn_wmma_rows
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Native (fast mode) matvec launches made on this device so far, plain and expert-indexed.
    #[must_use]
    pub fn fast_launches(&self) -> u64 {
        self.fast_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Token rows one batched launch may carry: the GEMM-sized 256 in fast mode when rocBLAS opens, else 16.
    #[must_use]
    pub(crate) fn chunk_rows(&self) -> usize {
        if self.fast_matvec() && self.gemm_available() {
            // `STRATA_HIP_CHUNK_ROWS` (32 to 8192) overrides: a bigger chunk dequantises each weight once per more tokens
            // (`qwen4exp` takes at least `QWEN4_CHUNK_ROWS` unless the variable is set)
            static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *ROWS.get_or_init(|| {
                strata_gguf::switch::number::<usize>("STRATA_HIP_CHUNK_ROWS")
                    .map_or(256, |n| n.clamp(32, 8192))
            })
        } else {
            16
        }
    }

    /// Caps the query rows of one prompt-attention launch for the models loaded from now on (0 removes the cap).
    pub fn set_attn_rows_cap(&self, n: usize) {
        self.attn_rows_cap
            .store(n, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn attn_rows_cap(&self) -> usize {
        self.attn_rows_cap
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the models loaded from now on carve the prompt-chunk buffers that only one phase of a layer uses from one
    /// shared allocation (S19-R124; on unless `STRATA_CHUNK_ARENA=0`). Off allocates each buffer on its own: same output
    /// bits, more device memory.
    pub fn set_chunk_arena(&self, on: bool) {
        self.chunk_arena
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn chunk_arena(&self) -> bool {
        self.chunk_arena.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the hyper-connection matrices are requantised to Q8_0 at load (on unless `STRATA_HC_Q8_0=0`): only in the
    /// fast matvec mode, which already trades CPU bit-identity for speed (ADR 0029). The exact kernels keep every weight
    /// as the file stores it, so their bit-for-bit comparison with the CPU engine still holds.
    #[must_use]
    pub(crate) fn hc_q8_0(&self) -> bool {
        self.fast_matvec() && self.hc_q8_0
    }

    /// Whether the fast matvec mode is on (see [`Self::set_fast_matvec`]).
    #[must_use]
    pub fn fast_matvec(&self) -> bool {
        self.fast_matvec.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the models loaded from now on count their routed experts (see [`Self::set_route_counting`]).
    #[must_use]
    pub fn route_counting(&self) -> bool {
        self.route_counting
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Keeps only the newest `cells` KV cells of each layer in video memory from now on (a ring), with the full history
    /// mirrored in pinned host memory that the attention kernel reads over the bus for the older cells. `None` or 0 is the
    /// full cache on the device. Applies to the dense models loaded after this call.
    pub fn set_kv_window(&self, cells: Option<usize>) {
        self.kv_window
            .store(cells.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    }

    /// RoPE scaling flags to resolve against each model's own metadata at load (`--rope-scaling` and friends).
    pub fn set_rope_args(&self, args: Option<strata_engine::rope::RopeScalingArgs>) {
        *self
            .rope_args
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = args;
    }

    /// The scaling a model with the file's `file` scaling runs under: the flags resolved against it, or the file's own.
    /// Also makes it the scaling of every rope launch on this device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] with the resolver's message for an invalid combination.
    pub fn resolve_rope(
        &self,
        file: &strata_engine::rope::RopeScaling,
    ) -> Result<strata_engine::rope::RopeScaling, HipError> {
        let args = *self
            .rope_args
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let scaling = match args {
            Some(a) if a.any() => a.resolve(file).map_err(HipError::Invalid)?,
            _ => *file,
        };
        *self
            .rope
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = scaling;
        // the tables were made under the previous scaling
        self.rope_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        Ok(scaling)
    }

    /// The rope constants of a launch for `rows` tokens at positions `pos0..pos0 + rows`, with the device table of the CPU
    /// engine's (cos, sin) of those positions. The kernels read the table instead of computing `cos`/`sin` on the device,
    /// whose results differ from the host libm's in the last bit. A `theta_scale` that is not the one the engine derives
    /// from the scaling (`freq_base ^ (-2 / n_rot)`) gets no table.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the table cannot be allocated or uploaded.
    pub(crate) fn rope_cfg(
        &self,
        n_rot: usize,
        pos0: usize,
        rows: usize,
        theta_scale: f32,
    ) -> Result<RopeCfg, HipError> {
        self.rope_cfg_step(n_rot, pos0, rows, 1, theta_scale)
    }

    /// [`Self::rope_cfg`] for rows at positions `pos0 + r * step` (S19-R122).
    ///
    /// # Errors
    /// As [`Self::rope_cfg`].
    pub(crate) fn rope_cfg_step(
        &self,
        n_rot: usize,
        pos0: usize,
        rows: usize,
        step: usize,
        theta_scale: f32,
    ) -> Result<RopeCfg, HipError> {
        int_args(&[n_rot, rows])?;
        // one row has one position whatever the step: one table serves both
        let step = if rows <= 1 { 1 } else { step };
        if rows > 0 && shapes::last_position(pos0, rows, step).is_none() {
            return Err(HipError::Invalid(format!(
                "rope position of the last of {rows} rows from {pos0} with step {step} is past i32::MAX"
            )));
        }
        let scaling = *self
            .rope
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cfg = RopeCfg::of(&scaling, n_rot);
        let want = scaling.theta_scale(n_rot);
        if want.to_bits() != theta_scale.to_bits() {
            // not the engine's angles (a hand-made `theta_scale`, as some kernel tests use): no table, the kernel computes
            // the angles itself. Every model derives its `theta_scale` from the scaling this way, and the real-file tests
            // hold them to the CPU engine bit for bit.
            return Ok(cfg);
        }
        let half = n_rot / 2;
        let mut tables = self
            .rope_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // S19-R154: one table per (rotated dims, step, one row or several); a table of `rows` positions from `pos0` serves
        // any call from the same position with at most as many rows, and a miss rewrites it in place (the upload is
        // ordered on the stream after the launches that read the old angles), growing its buffer only when too small:
        // a prompt's tail chunk of a new size no longer allocates device memory inside a request
        let key = TableKey {
            n_rot,
            step,
            multi: rows > 1,
        };
        let need = product(&[rows, half, 8]).max(8);
        let held = tables.iter().map(|t| (t.key, t.filled, t.buf.bytes));
        let plan = table_plan(held, key, pos0, rows, need);
        if let TablePlan::Hit(i) = plan {
            cfg.tab = tables[i].buf.ptr as u64;
            return Ok(cfg);
        }
        let mut bytes = Vec::with_capacity(rows * half * 8);
        for r in 0..rows {
            for (c, s) in strata_engine::rope::rope_pair_cos_sin(
                n_rot,
                (pos0 + r * step) as u32,
                &scaling,
                None,
            ) {
                bytes.extend_from_slice(&c.to_le_bytes());
                bytes.extend_from_slice(&s.to_le_bytes());
            }
        }
        let i = match plan {
            TablePlan::Hit(i) | TablePlan::Rewrite(i) => i,
            TablePlan::Grow(_) | TablePlan::New => {
                if let TablePlan::Grow(i) = plan {
                    // free the small buffer before the larger one is made
                    tables.swap_remove(i);
                }
                tables.push(RopeTable {
                    key,
                    filled: None,
                    buf: self.alloc(need)?,
                });
                tables.len() - 1
            }
        };
        // nothing counts as filled while the upload can fail: the next call would read angles nobody wrote
        tables[i].filled = None;
        self.upload(&tables[i].buf, &bytes)?;
        tables[i].filled = Some((pos0, rows));
        cfg.tab = tables[i].buf.ptr as u64;
        Ok(cfg)
    }

    /// Sets the KV storage format codes (0 f32, 1 f16, 2 int8, 3 q4) of the keys and the values. Cells appended from now
    /// on are rounded exactly as the CPU engine's quantised cache stores and returns them, so attention over them is the
    /// CPU's arithmetic at that format. The device cache itself stays f32: the format changes the numbers, not the memory.
    pub fn set_kv_format(&self, keys: i32, values: i32) {
        self.kv_formats[0].store(keys, std::sync::atomic::Ordering::Relaxed);
        self.kv_formats[1].store(values, std::sync::atomic::Ordering::Relaxed);
    }

    /// The KV format the keys and values are stored in (the codes of [`Self::set_kv_format`] as the engine's enum).
    #[must_use]
    pub fn kv_format(&self) -> strata_engine::attention::KvFormat {
        use strata_engine::attention::KvFormat;
        match self.kv_format_codes() {
            (1, 1) => KvFormat::F16,
            (2, 2) => KvFormat::Int8,
            (3, 3) => KvFormat::Q4,
            (2, 3) => KvFormat::K8V4,
            _ => KvFormat::F32,
        }
    }

    pub(crate) fn kv_format_codes(&self) -> (i32, i32) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.kv_formats[0].load(Relaxed),
            self.kv_formats[1].load(Relaxed),
        )
    }

    /// The KV ring size set by [`Self::set_kv_window`], if any.
    #[must_use]
    pub fn kv_window(&self) -> Option<usize> {
        match self.kv_window.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        }
    }

    /// Routed-expert bytes placed in pinned host memory since [`Self::set_expert_vram_budget`].
    #[must_use]
    pub fn offloaded_expert_bytes(&self) -> u64 {
        self.offloaded.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Test switch (ADR 0021 stage 1): the routed expert tensors loaded from now on are published with a device pointer
    /// table in `layout`; `None` (the default, and production) loads them as before, with no table.
    #[doc(hidden)]
    pub fn set_expert_table_layout(&self, layout: Option<ExpertTableLayout>) {
        *self
            .expert_table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = layout;
    }

    /// Expert tables uploaded to the device on this handle (ADR 0021 stage 1): zero unless the test switch was set.
    #[doc(hidden)]
    #[must_use]
    pub fn expert_tables_built(&self) -> u64 {
        self.expert_tables
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The layout the test switch asks for, if any.
    pub(crate) fn expert_table_layout(&self) -> Option<ExpertTableLayout> {
        *self
            .expert_table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Counts one uploaded expert table.
    pub(crate) fn note_expert_table(&self) {
        self.expert_tables
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Sets the learned profile of the per-expert placement (ADR 0021 stage 2) for the models loaded from now on, or
    /// clears it (`None`: the per-tensor placement, as before). A profile turns the route counters on: the placement's
    /// hit and miss counts come from them. It needs the expert budget ([`Self::set_expert_vram_budget`]) at load.
    pub fn set_expert_profile(&self, profile: Option<strata_engine::expert_plan::Profile>) {
        let on = profile.is_some();
        *self
            .expert_profile
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = profile.map(std::sync::Arc::new);
        if on {
            self.set_route_counting(true);
        }
    }

    /// The profile set by [`Self::set_expert_profile`].
    pub(crate) fn expert_profile(
        &self,
    ) -> Option<std::sync::Arc<strata_engine::expert_plan::Profile>> {
        self.expert_profile
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Whether a model loaded on this handle was placed per expert (the profile was given and planned).
    #[must_use]
    pub fn expert_placed(&self) -> bool {
        self.expert_placed
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Sets the device segment size of the per-expert placement, in MiB (`device.expert_segment_mib`, S08-R016, ADR 0021
    /// D5). Each segment holds `floor(segment / slot)` experts. Refused below [`MIN_SEGMENT_BYTES`], the spec's minimum.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `mib` is below the minimum or its byte count does not fit.
    pub fn set_expert_segment_mib(&self, mib: u64) -> Result<(), HipError> {
        let bytes = mib.checked_mul(1 << 20).filter(|&b| b >= MIN_SEGMENT_BYTES);
        let Some(bytes) = bytes else {
            return Err(HipError::Invalid(format!(
                "device.expert_segment_mib {mib} is below the minimum of {} MiB (S08-R016)",
                MIN_SEGMENT_BYTES >> 20
            )));
        };
        self.expert_segment
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Test switch (ADR 0021 stage 2): the device segment size of the per-expert placement, in bytes, with no minimum.
    /// The synthetic fixtures are a few KiB per expert, so they set a smaller size than the spec allows to exercise
    /// several segments per layer. Production sets the size through [`Self::set_expert_segment_mib`] only.
    #[doc(hidden)]
    pub fn set_expert_segment_bytes(&self, bytes: u64) {
        self.expert_segment
            .store(bytes.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// The device segment size of the per-expert placement.
    pub(crate) fn expert_segment_bytes(&self) -> u64 {
        self.expert_segment
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The expert budget still unclaimed: `u64::MAX` when none was set.
    pub(crate) fn expert_budget_now(&self) -> u64 {
        self.expert_budget
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Test switch (ADR 0021 stage 2): the host memory the pinned homes must fit in, in place of the machine's
    /// `MemAvailable`. `None` restores the default.
    #[doc(hidden)]
    pub fn set_host_mem_available_bytes(&self, bytes: Option<u64>) {
        *self
            .host_mem_available_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = bytes;
    }

    /// The host memory the pinned homes must fit in (the test override, else `MemAvailable`), or `None` when unknown.
    pub(crate) fn host_mem_available_bytes(&self) -> Option<u64> {
        let over = *self
            .host_mem_available_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        over.or_else(expert_place::host_mem_available)
    }

    /// Turns the host LRU expert cache on/off and reads its ceilings from the environment (Q5).
    pub fn set_host_expert_cache_from_env(&self) {
        *self
            .host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            host_cache::HostExpertPolicy::from_env();
    }

    /// Turns the host LRU expert cache off for an architecture whose launches do not stage experts: a cold one would be read as
    /// zeros, without an error. Its experts are pinned instead.
    pub(crate) fn keep_experts_pinned(&self) {
        *self
            .host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            host_cache::HostExpertPolicy::off();
    }

    /// Whether the host LRU expert cache is on for models loaded from now on.
    #[must_use]
    pub fn host_expert_cache_enabled(&self) -> bool {
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .enabled()
    }

    /// Bytes the host cache may still add, under the soft/hard ceilings and the `MemAvailable` reserve.
    pub(crate) fn host_expert_cache_grant(&self, want: u64) -> u64 {
        let available = self.host_mem_available_bytes().unwrap_or(0);
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .grant(want, available)
    }

    /// Bytes the host cache could hold now (see `HostExpertPolicy::capacity`); 0 when it is off or `MemAvailable` is
    /// unknown.
    pub(crate) fn host_expert_cache_capacity(&self) -> u64 {
        let available = self.host_mem_available_bytes().unwrap_or(0);
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .capacity(available)
    }

    /// Counts one host-cache lookup (hit or miss) for the adaptive ceiling.
    pub(crate) fn note_host_expert(&self, hit: bool) {
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .note(hit);
    }

    /// Adds one staged expert's copy time (`ns`) and size to the counters of [`Self::take_host_copy`].
    pub(crate) fn note_host_copy(&self, ns: u64, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.host_copy[0].fetch_add(ns, Relaxed);
        self.host_copy[1].fetch_add(bytes, Relaxed);
    }

    /// Adds the time of one pinned chunk allocation to the counters of [`Self::take_host_copy`].
    pub(crate) fn note_host_grow(&self, ns: u64) {
        self.host_copy[2].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }

    /// `(copy nanoseconds, copied bytes, chunk-allocation nanoseconds)` of the host cache since the last call (then
    /// reset): staging missed experts from the GGUF, and allocating the pinned chunks.
    #[must_use]
    pub fn take_host_copy(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.host_copy[0].swap(0, Relaxed),
            self.host_copy[1].swap(0, Relaxed),
            self.host_copy[2].swap(0, Relaxed),
        )
    }

    /// `(hits, misses, granted bytes, soft ceiling)` of the host cache.
    #[must_use]
    pub fn host_expert_cache_stats(&self) -> (u64, u64, u64, u64) {
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats()
    }

    /// Bytes the host cache should free to keep its reserve free, 0 when memory is not tight (Q5).
    pub(crate) fn host_expert_cache_relief(&self) -> u64 {
        let Some(available) = self.host_mem_available_bytes() else {
            return 0;
        };
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .relief(available)
    }

    /// Grants `bytes` to the host cache past its ceilings but within the `MemAvailable - reserve` headroom (see
    /// `HostExpertPolicy::force`); 0 when the cache is off or `MemAvailable` is unknown.
    pub(crate) fn host_expert_cache_force(&self, bytes: u64) -> u64 {
        let available = self.host_mem_available_bytes().unwrap_or(0);
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .force(bytes, available)
    }

    /// Returns `bytes` to the host cache's budget after a shrink, so growth can use the space again (Q5).
    pub(crate) fn host_expert_cache_release(&self, bytes: u64) {
        self.host_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .release(bytes);
    }

    /// Opens a request on this handle (ADR 0021 D7). While the returned guard lives, an expert swap pass
    /// ([`crate::moe::HipMoe::expert_swap_pass`] and its siblings) is refused with
    /// [`HipError::RequestOpen`]. The engine has no request notion of its own: a server holds one around each
    /// generation (ADR 0021 stage 4). The guard owns its counter, so it does not borrow the model.
    #[must_use = "the request is open only while the guard lives"]
    pub fn begin_request(&self) -> RequestScope {
        self.requests
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        RequestScope {
            open: std::sync::Arc::clone(&self.requests),
        }
    }

    /// Allows (`true`) or forbids again (`false`) an expert shrink while a request is open (ADR 0056 G4, S19-R159): the
    /// in-request guard opens it around its own call, at a pass boundary, after waiting for the device. Grows and swap
    /// passes stay between requests (ADR 0021 D7).
    pub fn allow_resize_in_request(&self, on: bool) {
        self.resize_in_request
            .store(on, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether [`Self::allow_resize_in_request`] is on.
    pub(crate) fn resize_in_request_allowed(&self) -> bool {
        self.resize_in_request
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Whether a request is open on this handle ([`Self::begin_request`]).
    pub(crate) fn in_request(&self) -> bool {
        self.requests.load(std::sync::atomic::Ordering::SeqCst) > 0
    }

    /// Test support (ADR 0021 stage 3): reads `len` bytes at `addr` back to the host, from video or pinned host memory.
    /// The expert tables' device contents are read this way.
    ///
    /// # Safety
    /// `addr..addr + len` must lie inside one live device or pinned host allocation owned by this handle (or by a model
    /// loaded through it), and that allocation must not be freed or reused during the call.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the copy fails.
    #[doc(hidden)]
    // SAFETY: the caller promises a live allocation of this handle; the body only passes the address to the copy.
    pub unsafe fn read_address(&self, addr: usize, len: usize) -> Result<Vec<u8>, HipError> {
        let view = Buffer::borrowed(addr as *mut std::os::raw::c_void, len, false);
        self.download(&view, len)
    }

    /// Test support (ADR 0021 stage 3): writes `data` at `addr`, in video or pinned host memory (the poisoned slots of
    /// the swap tests).
    ///
    /// # Safety
    /// `addr..addr + data.len()` must lie inside one live device or pinned host allocation owned by this handle (or by
    /// a model loaded through it), and that allocation must not be freed or reused during the call.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the copy fails.
    #[doc(hidden)]
    // SAFETY: the caller promises a live allocation of this handle; the body only passes the address to the copy.
    pub unsafe fn write_address(&self, addr: usize, data: &[u8]) -> Result<(), HipError> {
        let view = Buffer::borrowed(addr as *mut std::os::raw::c_void, data.len(), false);
        self.upload(&view, data)
    }

    /// Copies `len` bytes from the pinned host range at `src` into the device buffer `dst` (a swap's host-to-device
    /// copy, ADR 0021 stage 3), on the stream.
    ///
    /// # Safety
    /// `src..src + len` must lie inside one live pinned host allocation that stays allocated and unchanged by the host
    /// until the copy has completed on this handle's stream. The expert homes are read-only after load. A staged
    /// host-cache slot may be released by the swap/grow/publish path before that pass's host sync: pre-sync reuse is
    /// only by another device copy on the same stream (stream-ordered after this copy, including when `take_slot`
    /// chooses a released or evicted slot as a later `stage_from_device` victim). No host CPU write, chunk drop/free,
    /// or host staging (`ensure`/`copy`) may touch the slot before the pass syncs.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the copy fails.
    // SAFETY: the caller's contract above covers the raw pinned host range.
    pub(crate) unsafe fn upload_from_pinned(
        &self,
        dst: &Buffer,
        src: usize,
        len: usize,
    ) -> Result<(), HipError> {
        // SAFETY: the caller's contract above: a live, read-only pinned range of `len` bytes.
        let data = unsafe { std::slice::from_raw_parts(src as *const u8, len) };
        // already pinned: the direct copy, no bounce
        self.upload_direct(dst, 0, data)
    }

    /// Enqueues a copy of `len` bytes from device address `src` into the pinned host range at `dst`, on the stream, without
    /// waiting (S19-R162: a swap pass stages a demoted expert from its device slot).
    ///
    /// # Safety
    /// `src..src + len` must be inside a live device allocation owned by this handle, `dst..dst + len` inside a live
    /// pinned host allocation that no host CPU code reads or writes, and whose chunk is not dropped or freed, until the
    /// stream is synced; both allocations must outlive the copy. Later device copies on the same stream may reuse
    /// `dst` in stream order after this copy; no host CPU write, chunk drop/free, or host staging (`ensure`/`copy`)
    /// may touch `dst` before the pass sync.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the copy cannot be enqueued.
    // SAFETY: the caller's contract above covers both raw address ranges.
    pub(crate) unsafe fn download_to_pinned(
        &self,
        src: usize,
        dst: usize,
        len: usize,
    ) -> Result<(), HipError> {
        // SAFETY: the caller's contract above: both ranges are live, the destination is pinned and unaliased until the sync.
        check("memcpy d2h (staged expert)", unsafe {
            ffi::strata_hip_memcpy_d2h(
                dst as *mut std::os::raw::c_void,
                src as *const std::os::raw::c_void,
                len,
                self.stream,
            )
        })
    }

    /// Publishes a swap pass (ADR 0021 stage 3): the resident set (each cold expert replaced by its hot one), the
    /// offloaded bytes, and the tables of the matrices the pass touched, so the placement report follows the placement.
    pub(crate) fn expert_placement_swapped(
        &self,
        swaps: &[(usize, usize, usize)],
        offloaded: u64,
        tables: Vec<expert_place::MatTable>,
    ) {
        self.offloaded
            .store(offloaded, std::sync::atomic::Ordering::Relaxed);
        let mut r = self
            .placement_report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &(layer, hot, cold) in swaps {
            if let Some(p) = r
                .resident
                .iter_mut()
                .find(|p| **p == (layer as u16, cold as u16))
            {
                *p = (layer as u16, hot as u16);
            }
        }
        r.offloaded_bytes = offloaded;
        for t in tables {
            if let Some(m) = r
                .mats
                .iter_mut()
                .find(|m| m.layer == t.layer && m.matrix == t.matrix)
            {
                m.table = t.table;
                m.table_on_host = t.on_host;
            }
        }
    }

    /// Publishes a resize (ADR 0021 stage 5): the experts that left or entered video memory, the non-resident bytes, and
    /// each touched matrix's table and segments.
    pub(crate) fn expert_placement_resized(
        &self,
        demoted: &[(usize, usize)],
        promoted: &[(usize, usize)],
        offloaded: u64,
        mats: Vec<expert_place::MatResized>,
    ) {
        self.offloaded
            .store(offloaded, std::sync::atomic::Ordering::Relaxed);
        let mut r = self
            .placement_report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        r.resident
            .retain(|p| !demoted.contains(&(p.0 as usize, p.1 as usize)));
        r.resident
            .extend(promoted.iter().map(|&(l, e)| (l as u16, e as u16)));
        r.offloaded_bytes = offloaded;
        for t in mats {
            if let Some(m) = r
                .mats
                .iter_mut()
                .find(|m| m.layer == t.layer && m.matrix == t.matrix)
            {
                m.table = t.table;
                m.table_on_host = t.on_host;
                m.segments = t.segments;
                m.segment_bytes = t.segment_bytes;
            }
        }
    }

    /// Starts one placement attempt: forgets the previous attempt's published matrices and any failure record. A
    /// replanned load runs this once per attempt, so only the attempt that succeeds is published.
    pub(crate) fn begin_placement_attempt(&self) {
        self.clear_segment_failure();
        self.placement_report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .mats
            .clear();
    }

    /// Publishes the placement of a model that loaded (ADR 0021 D8, S08-R015): marks the handle, sets the non-resident
    /// bytes as offloaded (the bucket gate and the offload's byte count), and keeps the resident set, the budget the
    /// plan was made at and the number of replans for the test report. Called once, on success, so a failed attempt
    /// changes none of these.
    pub(crate) fn expert_placement_published(
        &self,
        plan: &expert_place::Plan,
        budget: u64,
        replans: u32,
    ) {
        self.expert_placed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.offloaded
            .store(plan.offloaded, std::sync::atomic::Ordering::Relaxed);
        let mut r = self
            .placement_report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        r.resident = plan.resident.clone();
        r.resident_bytes = plan.resident_bytes;
        r.offloaded_bytes = plan.offloaded;
        r.budget = budget;
        r.replans = replans;
    }

    /// Records one routed matrix's published placement (test support, ADR 0021 stage 2).
    pub(crate) fn note_mat_placement(&self, m: expert_place::MatPlacement) {
        self.placement_report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .mats
            .push(m);
    }

    /// The published placement of the planned model (test support, ADR 0021 stage 2): the resident set the planner chose,
    /// and each routed matrix's home, table and segments. Empty when no model was planned on this handle.
    #[doc(hidden)]
    #[must_use]
    pub fn expert_placement_report(&self) -> expert_place::PlacementReport {
        self.placement_report
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Whether `bytes` of one expert tensor still fit the video-memory budget (and takes them); `false` places the
    /// tensor in host memory and counts it as offloaded.
    pub(crate) fn claim_expert_bytes(&self, bytes: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let left = self.expert_budget.load(Relaxed);
        if left == u64::MAX {
            return true;
        }
        if bytes <= left {
            self.expert_budget.store(left - bytes, Relaxed);
            true
        } else {
            self.offloaded.fetch_add(bytes, Relaxed);
            false
        }
    }

    /// Copies `data` into pinned host memory that kernels read directly over the bus (zero copy): the weights that do
    /// not fit the card's memory (expert offload). Reads from it run at bus speed, not memory speed.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the pinned allocation fails.
    pub fn buffer_host(&self, data: &[u8]) -> Result<Buffer, HipError> {
        let mut p = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer.
        check("host_alloc", unsafe {
            ffi::strata_hip_host_alloc(&mut p, data.len(), 0)
        })?;
        count_buffer(1);
        let b = Buffer {
            ptr: p,
            bytes: data.len(),
            host: true,
            packed: false,
            pack_code: 0,
            aux: None,
            preserve: false,
        };
        // SAFETY: the allocation holds `data.len()` bytes and nothing else aliases it yet.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p.cast::<u8>(), data.len()) };
        Ok(b)
    }

    /// `bytes` of pinned host memory with unspecified contents (no staging copy): for a buffer the caller fills before
    /// any kernel reads it.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the pinned allocation fails.
    pub fn buffer_host_uninit(&self, bytes: usize) -> Result<Buffer, HipError> {
        let mut p = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer.
        check("host_alloc", unsafe {
            ffi::strata_hip_host_alloc(&mut p, bytes, 0)
        })?;
        count_buffer(1);
        Ok(Buffer {
            ptr: p,
            bytes,
            host: true,
            packed: false,
            pack_code: 0,
            aux: None,
            preserve: false,
        })
    }

    /// Allocates and uploads `data`.
    ///
    /// # Errors
    /// As [`Self::alloc`] or [`Self::upload`].
    pub fn buffer(&self, data: &[u8]) -> Result<Buffer, HipError> {
        let b = self.alloc(data.len())?;
        self.upload(&b, data)?;
        Ok(b)
    }

    /// Uploads f32 values to the start of `dst`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `data` does not fit; [`HipError::Hip`] on a runtime failure.
    pub fn upload_f32(&self, dst: &Buffer, data: &[f32]) -> Result<(), HipError> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload(dst, &bytes)
    }

    /// Uploads bytes to the start of `dst`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `data` does not fit; [`HipError::Hip`] on a runtime failure.
    pub fn upload(&self, dst: &Buffer, data: &[u8]) -> Result<(), HipError> {
        if data.len() > dst.bytes {
            return Err(HipError::Invalid(format!(
                "upload {} bytes into a {}-byte buffer",
                data.len(),
                dst.bytes
            )));
        }
        self.upload_at(dst, 0, data)
    }

    /// Uploads `data` to `dst` at a byte offset.
    ///
    /// `data` is taken to be pageable memory: from [`BOUNCE_MIN`] bytes up it is copied through pinned bounce buffers
    /// (S19-R173). A direct copy from pageable memory that large makes the runtime pin the source in place, and a pinned
    /// file mapping then stays in the process's page tables: the runtime repopulates it after `MADV_DONTNEED` (~10 GiB of
    /// the Qwen4 pack stayed resident that way). `STRATA_UPLOAD_BOUNCE=0` restores the direct copy. The bytes on the
    /// device are the same either way.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit.
    pub fn upload_at(&self, dst: &Buffer, offset: usize, data: &[u8]) -> Result<(), HipError> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if data.len() < BOUNCE_MIN
            || *OFF.get_or_init(|| !strata_gguf::switch::default_on("STRATA_UPLOAD_BOUNCE"))
        {
            return self.upload_direct(dst, offset, data);
        }
        if !fits(offset, data.len(), dst.bytes) {
            return Err(HipError::Invalid(format!(
                "upload {} bytes at {offset} into a {}-byte buffer",
                data.len(),
                dst.bytes
            )));
        }
        note_event("upload");
        let mut guard = self
            .bounce
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            match Bounce::new(self) {
                Ok(b) => *guard = Some(b),
                // no pinned memory for the bounce: the direct copy still lands the same bytes
                Err(_) => {
                    drop(guard);
                    return self.upload_direct(dst, offset, data);
                }
            }
        }
        let Some(b) = guard.as_mut() else {
            return self.upload_direct(dst, offset, data);
        };
        for (i, piece) in data.chunks(BOUNCE_CHUNK).enumerate() {
            let k = i % 2;
            // the copy queued from this bounce buffer last time must have read it before it is refilled
            if b.queued[k] {
                self.event_sync(&b.done[k])?;
                b.queued[k] = false;
            }
            // SAFETY: the bounce buffer is `BOUNCE_CHUNK >= piece.len()` bytes of pinned host memory this Hip owns, and no
            // queued copy reads it (synced above).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    piece.as_ptr(),
                    b.bufs[k].ptr.cast::<u8>(),
                    piece.len(),
                );
            }
            // SAFETY: the destination range `offset + i * BOUNCE_CHUNK .. + piece.len()` is inside the checked range above;
            // the source is the bounce buffer, which stays alive and unwritten until `done[k]` completes.
            check("memcpy h2d (bounce)", unsafe {
                ffi::strata_hip_memcpy_h2d(
                    dst.ptr.cast::<u8>().add(offset + i * BOUNCE_CHUNK).cast(),
                    b.bufs[k].ptr.cast_const(),
                    piece.len(),
                    self.stream,
                )
            })?;
            self.record(&b.done[k], None)?;
            b.queued[k] = true;
        }
        Ok(())
    }

    /// [`Self::upload_at`] without the bounce: one copy straight from `data` (pinned sources, and small ones).
    fn upload_direct(&self, dst: &Buffer, offset: usize, data: &[u8]) -> Result<(), HipError> {
        note_event("upload");
        if !fits(offset, data.len(), dst.bytes) {
            return Err(HipError::Invalid(format!(
                "upload {} bytes at {offset} into a {}-byte buffer",
                data.len(),
                dst.bytes
            )));
        }
        // SAFETY: the checked range is inside the allocation.
        check("memcpy h2d", unsafe {
            ffi::strata_hip_memcpy_h2d(
                dst.ptr.cast::<u8>().add(offset).cast(),
                data.as_ptr().cast(),
                data.len(),
                self.stream,
            )
        })
    }

    /// Downloads `len` bytes from the start of `src` (and waits).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a runtime failure.
    pub fn download(&self, src: &Buffer, len: usize) -> Result<Vec<u8>, HipError> {
        if len > src.bytes {
            return Err(HipError::Invalid(format!(
                "download {len} bytes from a {}-byte buffer",
                src.bytes
            )));
        }
        let mut out = vec![0u8; len];
        // SAFETY: the source range is inside the allocation and the destination holds `len` bytes.
        check("memcpy d2h", unsafe {
            ffi::strata_hip_memcpy_d2h(out.as_mut_ptr().cast(), src.ptr, len, self.stream)
        })?;
        self.sync()?;
        Ok(out)
    }

    /// Downloads `n` f32 values (and waits).
    ///
    /// # Errors
    /// As [`Self::download`].
    pub fn download_f32(&self, src: &Buffer, n: usize) -> Result<Vec<f32>, HipError> {
        let bytes = self.download(src, product(&[n, 4]))?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// [`Self::download_f32`] through a persistent pinned host buffer: the copy needs no staging of a fresh pageable
    /// allocation per call (a decode trace showed ~0.5 ms between the head matvec and the logits copy), and the result is
    /// the same values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a source or staging buffer smaller than `n` values or a staging buffer that is not pinned
    /// host memory; [`HipError::Hip`] on a copy failure.
    pub fn download_f32_pinned(
        &self,
        src: &Buffer,
        n: usize,
        staging: &Buffer,
    ) -> Result<Vec<f32>, HipError> {
        self.queue_copy_pinned(src, n, staging)?;
        self.sync()?;
        // SAFETY: the copy was checked to fit and the stream was synchronised after it was queued; the staging allocation
        // is 4-byte aligned pinned host memory holding `n` f32 values.
        let values = unsafe { std::slice::from_raw_parts(staging.ptr.cast::<f32>(), n) };
        Ok(values.to_vec())
    }

    /// The first `n` values that kernels wrote straight into the pinned host buffer `out`, after waiting for the stream.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a device buffer or one smaller than `n` values; [`HipError::Hip`] on a runtime failure.
    pub(crate) fn read_pinned(&self, out: &Buffer, n: usize) -> Result<Vec<f32>, HipError> {
        if !out.host || n > out.bytes / 4 {
            return Err(HipError::Invalid(format!(
                "{n} values from a {}-byte {} buffer",
                out.bytes,
                if out.host { "host" } else { "device" }
            )));
        }
        self.sync()?;
        // SAFETY: the stream is idle and the checked range is inside the 4-byte aligned pinned allocation.
        let values = unsafe { std::slice::from_raw_parts(out.ptr.cast::<f32>(), n) };
        Ok(values.to_vec())
    }

    /// [`Self::download_f32_pinned`] in two steps, so that only the work queued so far is waited for: this queues the copy and
    /// records `done` after it; [`Self::wait_download`] reads the values.
    pub(crate) fn queue_download_pinned(
        &self,
        src: &Buffer,
        n: usize,
        staging: &Buffer,
        done: &HipEvent,
    ) -> Result<(), HipError> {
        self.queue_copy_pinned(src, n, staging)?;
        self.record(done, None)
    }

    /// The `n` values of the copy [`Self::queue_download_pinned`] queued with `done`.
    pub(crate) fn wait_download(
        &self,
        staging: &Buffer,
        n: usize,
        done: &HipEvent,
    ) -> Result<Vec<f32>, HipError> {
        if !staging.host || n > staging.bytes / 4 {
            return Err(HipError::Invalid(format!(
                "{n} values from a {}-byte staging buffer",
                staging.bytes
            )));
        }
        self.event_sync(done)?;
        // SAFETY: the copy queued before `done` has completed, and the checked range is inside the pinned allocation.
        let values = unsafe { std::slice::from_raw_parts(staging.ptr.cast::<f32>(), n) };
        Ok(values.to_vec())
    }

    fn queue_copy_pinned(&self, src: &Buffer, n: usize, staging: &Buffer) -> Result<(), HipError> {
        let len = n
            .checked_mul(4)
            .ok_or_else(|| HipError::Invalid("download size overflows".into()))?;
        if !staging.host || len > staging.bytes || len > src.bytes {
            return Err(HipError::Invalid(format!(
                "pinned download of {len} bytes from a {}-byte buffer into a {}-byte {} buffer",
                src.bytes,
                staging.bytes,
                if staging.host { "host" } else { "device" }
            )));
        }
        // SAFETY: the source range is inside the allocation and the staging buffer holds `len` bytes of pinned memory.
        // a copy *kernel* writes the pinned buffer over the bus: the runtime's D2H blit/DMA path added ~0.5 ms of latency
        // between the head matvec and the copy in the decode trace
        check("copy_at (pinned)", unsafe {
            ffi::strata_hip_copy_at(src.ptr.cast(), staging.ptr.cast(), 0, n as i32, self.stream)
        })
    }

    /// Diagnostic for the split engines (ADR 0042): with `STRATA_HIP_CHECK` set, reads `buf` back and reports the first
    /// non-finite value in `what`, with the largest magnitude seen. It changes nothing when the variable is absent.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a value is not finite; a device readback error.
    #[doc(hidden)]
    pub fn debug_check(&self, buf: &Buffer, n: usize, what: &str) -> Result<(), HipError> {
        if !strata_gguf::switch::given("STRATA_HIP_CHECK") {
            return Ok(());
        }
        let values = self.download_f32(buf, n)?;
        debug_values(&values, what)
    }

    /// Downloads `n` i32 values (and waits).
    ///
    /// # Errors
    /// As [`Self::download`].
    pub fn download_i32(&self, src: &Buffer, n: usize) -> Result<Vec<i32>, HipError> {
        let bytes = self.download(src, product(&[n, 4]))?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }

    /// Runs the vendored native matvec for a quantised weight kind (`ncols` 1..8), quantising `x` into `scratch`.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a kind without a kernel; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mmvq_f32(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        x: &Buffer,
        scratch: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        ncols: usize,
    ) -> Result<(), HipError> {
        let ty = i32::try_from(kind.id()).map_err(|_| HipError::Unsupported("type id".into()))?;
        if !(1..=8).contains(&ncols) {
            return Err(HipError::Invalid(format!("ncols {ncols} outside 1..=8")));
        }
        shapes::matvec_need(kind, n_in, n_out, ncols)?.check(
            "native mmvq",
            &[(weights, 0)],
            &[(x, 0)],
            &[(y, 0)],
        )?;
        shapes::check_activation("native mmvq", scratch, Self::q8_1_bytes(n_in, ncols))?;
        // SAFETY: every buffer is owned and at least the size its shape implies (the caller checks the model's).
        check("native mmvq", unsafe {
            ffi::strata_hip_mmvq_f32(
                ty,
                weights.ptr,
                x.ptr.cast(),
                scratch.ptr,
                y.ptr.cast(),
                i32::try_from(n_in).map_err(|_| HipError::Invalid("n_in".into()))?,
                i32::try_from(n_out).map_err(|_| HipError::Invalid("n_out".into()))?,
                i32::try_from(ncols).map_err(|_| HipError::Invalid("ncols".into()))?,
                self.stream,
            )
        })
    }

    /// The scratch size [`Self::mmvq_f32`] needs.
    #[must_use]
    pub fn q8_1_bytes(n_in: usize, ncols: usize) -> usize {
        // the kernel library answers 0 for a shape past `i32`, which every buffer would hold
        if i32::try_from(product(&[n_in, ncols])).is_err() {
            return usize::MAX;
        }
        // SAFETY: a pure size computation.
        unsafe { ffi::strata_hip_q8_1_bytes(n_in as i32, ncols as i32) }
    }

    /// The token embedding rows for the host token ids `tokens`, dequantised to f32.
    ///
    /// Every host id is checked against the actual table row count (`table.bytes / row_bytes`, where `row_bytes` is the
    /// checked row size of `kind` and `e`) before any upload or gather: a negative or out-of-range id returns
    /// [`HipError::Invalid`] and leaves `token_buf` and `out` untouched. The exact little-endian id bytes are uploaded
    /// into the device staging buffer `token_buf` (which must be device memory holding `tokens.len() * 4` bytes) before
    /// the gather launch; no host sync or download is done.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a table kind without a gather; [`HipError::Invalid`] for a bad shape, a token
    /// outside the table, or a buffer smaller than its range.
    pub fn embed(
        &self,
        kind: GgmlType,
        table: &Buffer,
        tokens: &[i32],
        token_buf: &Buffer,
        out: &Buffer,
        e: usize,
    ) -> Result<(), HipError> {
        let k = match kind {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Bf16 => 2,
            GgmlType::Q8_0 => 3,
            other => {
                return Err(HipError::Unsupported(format!(
                    "embedding gather for {} (F32, F16, BF16 and Q8_0 are built)",
                    other.name()
                )));
            }
        };
        let n = tokens.len();
        int_args(&[e, n])?;
        if e == 0 || n == 0 {
            return Err(HipError::Invalid(format!(
                "embed needs a token count and width, not {n} x {e}"
            )));
        }
        let row = crate::mat::Mat::row_bytes_checked(kind, e)?;
        if table.bytes < row {
            return Err(HipError::Invalid(format!(
                "embed needs at least one whole {}-byte table row, not {} bytes",
                row, table.bytes
            )));
        }
        let rows = table.bytes / row;
        let token_bytes = n
            .checked_mul(4)
            .ok_or_else(|| HipError::Invalid("embed token byte size overflows".into()))?;
        if token_buf.host
            || !fits(0, token_bytes, token_buf.bytes)
            || !f32_fits(0, product(&[n, e]), out.bytes)
        {
            return Err(HipError::Invalid(format!(
                "embed of {n} {} rows of {e}: the staging ({}, device={}) or output ({}) buffer is smaller than its shape",
                kind.name(),
                token_buf.bytes,
                !token_buf.host,
                out.bytes
            )));
        }
        let validate = |token: i32| -> Result<(), HipError> {
            if token < 0 || token as usize >= rows {
                return Err(HipError::Invalid(format!(
                    "embedding token {token} outside the {rows} table rows"
                )));
            }
            Ok(())
        };
        // No heap allocation on the decode hot path; a prompt chunk uploads its exact validated bytes at once.
        let mut stack = [0u8; 4 * 16];
        if n <= stack.len() / 4 {
            for (i, &token) in tokens.iter().enumerate() {
                validate(token)?;
                stack[i * 4..i * 4 + 4].copy_from_slice(&token.to_le_bytes());
            }
            self.upload_at(token_buf, 0, &stack[..token_bytes])?;
        } else {
            let mut bytes = Vec::with_capacity(token_bytes);
            for &token in tokens {
                validate(token)?;
                bytes.extend_from_slice(&token.to_le_bytes());
            }
            self.upload_at(token_buf, 0, &bytes)?;
        }
        // SAFETY: every token was checked against `rows = table.bytes / row`; `token_buf` is device memory holding the
        // exact uploaded ids and `out` holds `n * e` f32 values. `int_args` checked `e` and `n` fit the C `int`.
        check("embed", unsafe {
            ffi::strata_hip_embed(
                k,
                table.ptr,
                e as i32,
                token_buf.ptr.cast(),
                n as i32,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// Weighted RMS norm of one row (the CPU's `rms_norm_weighted`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer smaller than `n` values; [`HipError::Hip`] on a launch failure.
    pub fn rms_norm(
        &self,
        x: &Buffer,
        w: &Buffer,
        n: usize,
        eps: f32,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte(
            "rms_norm",
            &[("input", x), ("weight", w), ("output", out)],
            n,
        )?;
        if self.fast_matvec() {
            return self.rms_norm_fast(x, w, n, eps, out, 1);
        }
        // SAFETY: the checked buffers hold `n` values.
        check("rms_norm", unsafe {
            ffi::strata_hip_rms_norm(
                x.ptr.cast(),
                w.ptr.cast(),
                n as i32,
                eps,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The fast-mode RMS norm of `rows` rows (float wave reductions, ADR 0029).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer; [`HipError::Hip`] on a launch failure.
    pub(crate) fn rms_norm_fast(
        &self,
        x: &Buffer,
        w: &Buffer,
        n: usize,
        eps: f32,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        int_args(&[n, rows])?;
        shapes::check_4byte("rms_norm_fast", &[("weight", w)], n)?;
        shapes::check_4byte(
            "rms_norm_fast",
            &[("input", x), ("output", out)],
            product(&[rows, n]),
        )?;
        // SAFETY: the checked buffers hold `rows * n` values and `n` weights.
        check("rms_norm_fast", unsafe {
            ffi::strata_hip_rms_norm_fast_rows(
                x.ptr.cast(),
                w.ptr.cast(),
                n as i32,
                eps,
                out.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// The fast-mode F32 matvec of `rows` activation rows (one wave per output row, ADR 0029).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub(crate) fn matvec_f32_fast_rows(
        &self,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        if rows == 0 {
            return Ok(());
        }
        if n_in == 0 || n_out == 0 || !n_in.is_multiple_of(4) {
            return Err(HipError::Invalid(format!(
                "the fast f32 matvec needs a nonzero matrix with a width divisible by 4 ({n_out} x {n_in})"
            )));
        }
        shapes::matvec_need(GgmlType::F32, n_in, n_out, rows)?.check(
            "fast f32 matvec",
            &[(w, 0)],
            &[(x, 0)],
            &[(y, 0)],
        )?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: `w` is `n_out` rows of `n_in`, `x` and `y` hold `rows` rows.
        check("matvec_f32_fast", unsafe {
            ffi::strata_hip_matvec_f32_fast_rows(
                w.ptr.cast(),
                x.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::matvec_f32_fast_rows`] of two matrices of one shape on the same rows in one launch (each output equals the single
    /// launch's, bit for bit).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a shape the kernel does not take or a buffer too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_f32_fast_pair_rows(
        &self,
        (w1, w2): (&Buffer, &Buffer),
        x: &Buffer,
        (y1, y2): (&Buffer, &Buffer),
        n_in: usize,
        n_out: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        if n_in == 0 || n_out == 0 || rows == 0 || !n_in.is_multiple_of(4) {
            return Err(HipError::Invalid(format!(
                "f32 pair matvec: {n_out} x {n_in} x {rows} is not a shape this kernel takes"
            )));
        }
        shapes::matvec_need(GgmlType::F32, n_in, n_out, rows)?.check(
            "f32 pair matvec",
            &[(w1, 0), (w2, 0)],
            &[(x, 0)],
            &[(y1, 0), (y2, 0)],
        )?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the checks above prove the buffers hold the shapes.
        check("matvec_f32_pair", unsafe {
            ffi::strata_hip_matvec_f32_fast_pair_rows(
                w1.ptr.cast(),
                w2.ptr.cast(),
                x.ptr.cast(),
                y1.ptr.cast(),
                y2.ptr.cast(),
                n_in as i32,
                n_out as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::matvec_half_fast_rows`] for a BF16 matrix with rows of more than 1024 inputs (a multiple of 8), then
    /// `silu(y * scale)` on every result as it is written: the stored values equal the matvec followed by `silu_scale`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer or a row the kernel does not take; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_bf16_silu_fast_rows(
        &self,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        rows: usize,
        scale: f32,
    ) -> Result<(), HipError> {
        if n_in <= 1024 || !n_in.is_multiple_of(8) || rows == 0 || n_out == 0 {
            return Err(HipError::Invalid(format!(
                "bf16 matvec + silu: {n_out} x {n_in} x {rows} is not a shape this kernel takes"
            )));
        }
        shapes::matvec_need(GgmlType::Bf16, n_in, n_out, rows)?.check(
            "bf16 matvec + silu",
            &[(w, 0)],
            &[(x, 0)],
            &[(y, 0)],
        )?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the checks above prove the buffers hold the shapes.
        check("matvec_bf16_silu_fast", unsafe {
            ffi::strata_hip_matvec_bf16_silu_fast_rows(
                w.ptr.cast(),
                x.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                rows as i32,
                scale,
                self.stream,
            )
        })
    }

    /// The fast-mode BF16/F16 matvec of `rows` activation rows: one 128-thread block per output row with coalesced
    /// 16-bit weight loads (the dense BF16/F16 matrices of `qwen4exp`, which would otherwise take the exact
    /// one-thread-per-row kernel).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a kind that is not BF16/F16 or a buffer too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_half_fast_rows(
        &self,
        kind: GgmlType,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        if rows == 0 {
            return Ok(());
        }
        if !matches!(kind, GgmlType::Bf16 | GgmlType::F16) {
            return Err(HipError::Invalid(format!(
                "the fast 16-bit matvec takes BF16 or F16, not {}",
                kind.name()
            )));
        }
        if n_in == 0 || n_out == 0 {
            return Err(HipError::Invalid(format!(
                "the fast 16-bit matvec needs a nonzero matrix ({n_out} x {n_in})"
            )));
        }
        let w_bytes = n_in
            .checked_mul(n_out)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| HipError::Invalid("fast 16-bit weight size overflows".into()))?;
        let x_bytes = rows
            .checked_mul(n_in)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("fast 16-bit input size overflows".into()))?;
        let y_bytes = rows
            .checked_mul(n_out)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("fast 16-bit output size overflows".into()))?;
        if w.bytes < w_bytes || x.bytes < x_bytes || y.bytes < y_bytes {
            return Err(HipError::Invalid(format!(
                "fast 16-bit matvec buffers: weights {} of {w_bytes}, input {} of {x_bytes}, output {} of {y_bytes}",
                w.bytes, x.bytes, y.bytes
            )));
        }
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: `w` is `n_out` rows of `n_in`, `x` and `y` hold `rows` rows.
        check("matvec_half_fast", unsafe {
            match kind {
                GgmlType::Bf16 => ffi::strata_hip_matvec_bf16_fast_rows(
                    w.ptr.cast(),
                    x.ptr.cast(),
                    y.ptr.cast(),
                    n_in as i32,
                    n_out as i32,
                    rows as i32,
                    self.stream,
                ),
                _ => ffi::strata_hip_matvec_f16_fast_rows(
                    w.ptr.cast(),
                    x.ptr.cast(),
                    y.ptr.cast(),
                    n_in as i32,
                    n_out as i32,
                    rows as i32,
                    self.stream,
                ),
            }
        })
    }

    /// The fast-mode router of `rows` rows (ADR 0029).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn router_fast(
        &self,
        logits: &Buffer,
        n: usize,
        k: usize,
        norm: bool,
        probs: &Buffer,
        ids: &Buffer,
        wts: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        int_args(&[n, k, rows])?;
        shapes::check_4byte(
            "router_fast",
            &[("logits", logits), ("probabilities", probs)],
            product(&[rows, n]),
        )?;
        shapes::check_4byte(
            "router_fast",
            &[("ids", ids), ("weights", wts)],
            product(&[rows, k]),
        )?;
        // SAFETY: the checked buffers hold `rows` rows of `n`/`k` entries.
        check("router_fast", unsafe {
            ffi::strata_hip_router_fast_rows(
                logits.ptr.cast(),
                n as i32,
                k as i32,
                i32::from(norm),
                probs.ptr.cast(),
                ids.ptr.cast(),
                wts.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// QK RMS norm and NEOX rope for `n_head` heads, one token at `pos`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a head length over 256 or an odd rotate length.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        x: &Buffer,
        gain: &Buffer,
        n_head: usize,
        hd: usize,
        n_rot: usize,
        eps: f32,
        pos: u32,
        theta_scale: f32,
        sections: Option<&Buffer>,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n_head, hd, n_rot])?;
        int(pos)?;
        shapes::check_rotated(hd, n_rot)?;
        shapes::check_4byte(
            "qk_norm_rope",
            &[("input", x), ("output", out)],
            product(&[n_head, hd]),
        )?;
        shapes::check_4byte("qk_norm_rope", &[("gain", gain)], hd)?;
        if sections.is_some_and(|s| s.bytes < 16) {
            return Err(HipError::Invalid(
                "qk_norm_rope: the sections buffer needs 4 i32 values".into(),
            ));
        }
        let rc = self.rope_cfg(n_rot, pos as usize, 1, theta_scale)?;
        // SAFETY: the checked buffers hold `n_head * hd` values and `hd` gains; each block writes `hd` values.
        check("qk_norm_rope", unsafe {
            ffi::strata_hip_qk_norm_rope(
                x.ptr.cast(),
                gain.ptr.cast(),
                n_head as i32,
                hd as i32,
                n_rot as i32,
                eps,
                pos as i32,
                theta_scale,
                sections.map_or(std::ptr::null::<std::os::raw::c_int>(), |b| b.ptr.cast()),
                out.ptr.cast(),
                &rc,
                self.stream,
            )
        })
    }

    /// Rotates `n_head` heads without a QK norm: NEOX pairs (`interleaved = false`) or NORM adjacent pairs.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a head length over 256 or an odd rotate length.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &Buffer,
        n_head: usize,
        hd: usize,
        n_rot: usize,
        pos: u32,
        theta_scale: f32,
        interleaved: bool,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n_head, hd, n_rot])?;
        int(pos)?;
        shapes::check_rotated(hd, n_rot)?;
        shapes::check_4byte(
            "rope",
            &[("input", x), ("output", out)],
            product(&[n_head, hd]),
        )?;
        let rc = self.rope_cfg(n_rot, pos as usize, 1, theta_scale)?;
        // SAFETY: the checked buffers hold `n_head * hd` values; each block reads and writes `hd` values.
        check("rope", unsafe {
            ffi::strata_hip_rope(
                x.ptr.cast(),
                n_head as i32,
                hd as i32,
                n_rot as i32,
                pos as i32,
                theta_scale,
                i32::from(interleaved),
                out.ptr.cast(),
                &rc,
                self.stream,
            )
        })
    }

    /// GDN causal conv + SiLU over `channels`, updating the carried state.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn gdn_conv(
        &self,
        state: &Buffer,
        qkv: &Buffer,
        w: &Buffer,
        out: &Buffer,
        channels: usize,
        kernel: usize,
    ) -> Result<(), HipError> {
        // `kernel == 1` means a zero-column state, which the kernel writes *before* the allocation (`state[ch - channels]`)
        int_args(&[channels, kernel])?;
        let fits = shapes::conv_need(channels, kernel, 1)
            .is_some_and(|need| need.fits(state.bytes, w.bytes, qkv.bytes, out.bytes));
        if !fits {
            return Err(HipError::Invalid("gdn conv scratch too small".into()));
        }
        // SAFETY: the sizes are checked above.
        check("gdn_conv", unsafe {
            ffi::strata_hip_gdn_conv(
                state.ptr.cast(),
                qkv.ptr.cast(),
                w.ptr.cast(),
                out.ptr.cast(),
                channels as i32,
                kernel as i32,
                self.stream,
            )
        })
    }

    /// In-place GDN L2 norm over `rows` rows of `cols` starting at a byte offset (the q or k half of the convolved QKV).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a launch failure.
    pub fn gdn_l2_at(
        &self,
        x: &Buffer,
        offset: usize,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), HipError> {
        int_args(&[rows, cols])?;
        let need = rows
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(4))
            .unwrap_or(usize::MAX);
        if !fits(offset, need, x.bytes) {
            return Err(HipError::Invalid("gdn_l2 range outside the buffer".into()));
        }
        // SAFETY: the checked range starts at `offset`.
        check("gdn_l2_at", unsafe {
            ffi::strata_hip_gdn_l2(
                x.ptr.cast::<u8>().add(offset).cast(),
                rows as i32,
                cols as i32,
                eps,
                self.stream,
            )
        })
    }

    /// `x *= scale` for `n` values starting at a byte offset.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a launch failure.
    pub fn gdn_scale_at(
        &self,
        x: &Buffer,
        offset: usize,
        n: usize,
        scale: f32,
    ) -> Result<(), HipError> {
        int_args(&[n])?;
        if !n
            .checked_mul(4)
            .is_some_and(|need| fits(offset, need, x.bytes))
        {
            return Err(HipError::Invalid(
                "gdn_scale range outside the buffer".into(),
            ));
        }
        // SAFETY: the checked range starts at `offset`.
        check("gdn_scale_at", unsafe {
            ffi::strata_hip_gdn_scale(
                x.ptr.cast::<u8>().add(offset).cast(),
                n as i32,
                scale,
                self.stream,
            )
        })
    }

    /// One delta-rule recurrence step for all value heads, with the q, k and v views of one convolved QKV buffer at byte
    /// offsets.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a range does not fit; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_delta_at(
        &self,
        state: &Buffer,
        qkv: &Buffer,
        q_off: usize,
        k_off: usize,
        v_off: usize,
        g: &Buffer,
        beta: &Buffer,
        out: &Buffer,
        n_v: usize,
        n_k: usize,
        hd: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_v, n_k, hd])?;
        if [q_off, k_off, v_off].iter().any(|at| !at.is_multiple_of(4)) {
            return Err(HipError::Invalid(
                "gdn_delta views are not at whole values".into(),
            ));
        }
        // one row, which is the whole buffer
        let offs = (q_off / 4, k_off / 4, v_off / 4);
        shapes::delta_need((n_v, n_k, hd), offs, qkv.bytes / 4, 1)?.check(
            "gdn_delta_at",
            (state, qkv),
            [g, beta],
            out,
        )?;
        // SAFETY: the views start at the offsets, and every buffer holds the checked shape.
        check("gdn_delta_at", unsafe {
            ffi::strata_hip_gdn_delta(
                state.ptr.cast(),
                qkv.ptr.cast::<u8>().add(q_off).cast(),
                qkv.ptr.cast::<u8>().add(k_off).cast(),
                qkv.ptr.cast::<u8>().add(v_off).cast(),
                g.ptr.cast(),
                beta.ptr.cast(),
                out.ptr.cast(),
                n_v as i32,
                n_k as i32,
                hd as i32,
                self.stream,
            )
        })
    }

    /// The GDN output norm, per head, gated by `silu(z)`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a head dimension over 128.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_norm_gate(
        &self,
        o: &Buffer,
        z: &Buffer,
        norm: &Buffer,
        eps: f32,
        n_v: usize,
        hd: usize,
        sigmoid_gate: bool,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n_v, hd])?;
        if hd > 128 {
            return Err(HipError::Invalid(format!(
                "GDN head dimension {hd} over 128"
            )));
        }
        shapes::check_4byte(
            "gdn_norm_gate",
            &[("input", o), ("gate", z), ("output", out)],
            product(&[n_v, hd]),
        )?;
        shapes::check_4byte("gdn_norm_gate", &[("norm", norm)], hd)?;
        // SAFETY: the checked buffers hold `n_v * hd` values and `hd` norm weights.
        check("gdn_norm_gate", unsafe {
            ffi::strata_hip_gdn_norm_gate(
                o.ptr.cast(),
                z.ptr.cast(),
                norm.ptr.cast(),
                eps,
                n_v as i32,
                hd as i32,
                i32::from(sigmoid_gate),
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// Copies `n` values of `src` into `dst` starting at value `at`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a launch failure.
    pub fn copy_at(&self, src: &Buffer, dst: &Buffer, at: usize, n: usize) -> Result<(), HipError> {
        int_args(&[at, n])?;
        let end = at.checked_add(n).and_then(|e| e.checked_mul(4));
        if end.is_none_or(|e| e > dst.bytes) || n.saturating_mul(4) > src.bytes {
            return Err(HipError::Invalid("copy range outside the buffers".into()));
        }
        // SAFETY: the checked range and the source's caller-declared length.
        check("copy_at", unsafe {
            ffi::strata_hip_copy_at(
                src.ptr.cast(),
                dst.ptr.cast(),
                at as i32,
                n as i32,
                self.stream,
            )
        })
    }

    /// Appends one QSA indexer key to the raw store at `pos`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the slot is outside the buffer; [`HipError::Hip`] on a launch failure.
    pub fn indexer_append(
        &self,
        raw: &Buffer,
        k: &Buffer,
        pos: usize,
        dim: usize,
    ) -> Result<(), HipError> {
        int_args(&[pos, dim])?;
        if !cells_fit(pos, 1, product(&[dim, 4]), raw.bytes) || !f32_fits(0, dim, k.bytes) {
            return Err(HipError::Invalid(
                "indexer key slot outside the store".into(),
            ));
        }
        // SAFETY: the checked slot holds `dim` values and the key buffer holds `dim` values.
        check("indexer_append", unsafe {
            ffi::strata_hip_indexer_append(
                raw.ptr.cast(),
                k.ptr.cast(),
                pos as i32,
                dim as i32,
                self.stream,
            )
        })
    }

    /// Pools `ratio` raw keys starting at `first` into one mean key.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn indexer_pool(
        &self,
        raw: &Buffer,
        first: usize,
        ratio: usize,
        dim: usize,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[first, ratio, dim])?;
        if first
            .checked_add(ratio)
            .and_then(|e| e.checked_mul(dim))
            .and_then(|v| v.checked_mul(4))
            .is_none_or(|b| b > raw.bytes)
            || dim.saturating_mul(4) > out.bytes
        {
            return Err(HipError::Invalid(
                "indexer pool range outside the buffers".into(),
            ));
        }
        // SAFETY: the checked range and the caller's buffers.
        check("indexer_pool", unsafe {
            ffi::strata_hip_indexer_pool(
                raw.ptr.cast(),
                first as i32,
                ratio as i32,
                dim as i32,
                1,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// Pools, norms and ropes every QSA indexer block that the cells `pos0 + 1 ..= pos0 + n` complete (a prompt chunk of
    /// `n` tokens after `pos0` cached cells, or one decode token with `n` 1) into `pooled` at the block's row, in two
    /// launches (S19-R122): the means of all those blocks straight into `pooled`, then the RMS norm with `k_norm` and the
    /// partial rope at each block's first cell, in place. Bit-identical to [`Self::indexer_pool`], [`Self::qk_norm_rope`]
    /// at the block's first cell and [`Self::copy_at`] per block. Returns the number of blocks completed.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a block's cells are outside `raw`, its row outside `pooled`, `k_norm` is shorter than
    /// `dim` or `dim` is over 256; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_pool_chunk(
        &self,
        raw: &Buffer,
        pooled: &Buffer,
        pos0: usize,
        n: usize,
        ratio: usize,
        dim: usize,
        k_norm: &Buffer,
        n_rot: usize,
        eps: f32,
        theta_scale: f32,
    ) -> Result<usize, HipError> {
        let blocks = qsa_plan::completed_blocks(pos0, n, ratio)?;
        if blocks.is_empty() {
            return Ok(0);
        }
        let (b0, nb) = (blocks.start, blocks.len());
        let first = b0 * ratio;
        let row_bytes = dim.saturating_mul(4);
        if dim == 0
            || dim > 256
            || n_rot > dim
            || (blocks.end * ratio).saturating_mul(row_bytes) > raw.bytes
            || blocks.end.saturating_mul(row_bytes) > pooled.bytes
            || row_bytes > k_norm.bytes
        {
            return Err(HipError::Invalid(
                "indexer chunk pool outside the buffers".into(),
            ));
        }
        let rows = chunk::view(pooled, b0 * dim, nb * dim);
        // SAFETY: the checked ranges: `blocks` reads cells `first..blocks.end * ratio` of `raw` and writes its rows of `pooled`.
        check("indexer_pool", unsafe {
            ffi::strata_hip_indexer_pool(
                raw.ptr.cast(),
                first as i32,
                ratio as i32,
                dim as i32,
                nb as i32,
                rows.ptr.cast(),
                self.stream,
            )
        })?;
        let rc = self.rope_cfg_step(n_rot, first, nb, ratio, theta_scale)?;
        // SAFETY: `nb` rows of `dim` values, normed in place (each block reads its row before it writes it).
        check("qk_norm_rope_rows", unsafe {
            ffi::strata_hip_qk_norm_rope_rows(
                rows.ptr.cast(),
                k_norm.ptr.cast(),
                1,
                dim as i32,
                n_rot as i32,
                eps,
                first as i32,
                ratio as i32,
                theta_scale,
                std::ptr::null(),
                rows.ptr.cast(),
                nb as i32,
                &rc,
                self.stream,
            )
        })?;
        Ok(nb)
    }

    /// Scores the complete indexer blocks: `sum over heads of relu(q_head . pooled_block)`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the output is too small; [`HipError::Hip`] on a launch failure.
    pub fn indexer_scores(
        &self,
        qn: &Buffer,
        pooled: &Buffer,
        n_blocks: usize,
        n_head: usize,
        dim: usize,
        scores: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n_blocks, n_head, dim])?;
        if n_blocks
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(4))
            .is_none_or(|b| b > pooled.bytes)
            || n_head
                .checked_mul(dim)
                .and_then(|v| v.checked_mul(4))
                .is_none_or(|b| b > qn.bytes)
            || n_blocks.saturating_mul(4) > scores.bytes
        {
            return Err(HipError::Invalid("indexer score buffers too small".into()));
        }
        // SAFETY: the checked buffers hold the shapes this launch reads and writes.
        check("indexer_scores", unsafe {
            ffi::strata_hip_indexer_scores(
                qn.ptr.cast(),
                pooled.ptr.cast(),
                n_blocks as i32,
                n_head as i32,
                dim as i32,
                scores.ptr.cast(),
                self.stream,
            )
        })
    }

    /// Selects the QSA cells of one query on the device, in the order of `strata_engine::qsa::selection` (S04-R060,
    /// S19-R111, S19-R168): one launch finds the block at sort position `whole` (a radix select over the complete
    /// blocks' `scores`, one per block) and writes the ascending cell list to `cells` (`i32`, `width` values). Nothing is
    /// read back: the count is `width` (returned), because with `n_cells > width` the budget always ends inside the
    /// blocks (`whole < n_blocks`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n_cells <= width` (the dense case selects nothing), the ratio is zero, the budget
    /// does not fit, or a buffer is too small; [`HipError::Hip`] on a launch failure.
    pub fn qsa_select(
        &self,
        scores: &Buffer,
        cells: &Buffer,
        n_cells: usize,
        ratio: usize,
        width: usize,
    ) -> Result<usize, HipError> {
        int_args(&[n_cells, ratio, width])?;
        let b = qsa_plan::budget(n_cells, ratio, width)?;
        if !f32_fits(0, b.blocks, scores.bytes) || !f32_fits(0, width, cells.bytes) {
            return Err(HipError::Invalid("QSA buffers too small".into()));
        }
        // SAFETY: the checked buffers hold `b.blocks` scores and `width` cells; the kernel reads only those scores and
        // writes the `b.cells` block cells and the `b.tail` cells, `width` in all.
        check("qsa_select", unsafe {
            ffi::strata_hip_qsa_select(
                scores.ptr.cast(),
                b.blocks as i32,
                ratio as i32,
                b.whole as i32,
                b.rest as i32,
                b.tail as i32,
                b.cells as i32,
                cells.ptr.cast(),
                self.stream,
            )
        })?;
        Ok(width)
    }

    /// PLE per-stream gates from the key and query.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gates(
        &self,
        key: &Buffer,
        query: &Buffer,
        e: usize,
        h: usize,
        scale: f32,
        gates: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[e, h])?;
        shapes::check_4byte(
            "ple_gates",
            &[("key", key), ("query", query)],
            product(&[h, e]),
        )?;
        shapes::check_4byte("ple_gates", &[("gates", gates)], h)?;
        // SAFETY: key/query hold `h * e` values and gates `h`.
        check("ple_gates", unsafe {
            ffi::strata_hip_ple_gates(
                key.ptr.cast(),
                query.ptr.cast(),
                e as i32,
                h as i32,
                scale,
                gates.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The PLE gated value: `value` repeated per stream times the stream gate.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn ple_gated(
        &self,
        value: &Buffer,
        gates: &Buffer,
        e: usize,
        h: usize,
        gated: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[e, h])?;
        shapes::check_4byte("ple_gated", &[("value", value)], e)?;
        shapes::check_4byte("ple_gated", &[("gates", gates)], h)?;
        shapes::check_4byte("ple_gated", &[("gated", gated)], product(&[h, e]))?;
        // SAFETY: value holds `e`, gates `h`, gated `h * e`.
        check("ple_gated", unsafe {
            ffi::strata_hip_ple_gated(
                value.ptr.cast(),
                gates.ptr.cast(),
                e as i32,
                h as i32,
                gated.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The PLE dilated causal conv, updating `hist`.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &self,
        hist: &Buffer,
        normalized: &Buffer,
        w: &Buffer,
        out: &Buffer,
        dh: usize,
        kern: usize,
        dil: usize,
    ) -> Result<(), HipError> {
        // kernel 1 (or dilation 0) makes `hist_cols = 0`: the kernel's tail index `(hist_cols - 1) * dh + ch` is then
        // negative and writes before the history allocation. The model validator refuses it, but this is a public API.
        let (hist_need, weight_need, vec_need) = crate::ple_conv_shapes(dh, kern, dil, 1)?;
        if hist.bytes < hist_need
            || w.bytes < weight_need
            || normalized.bytes < vec_need
            || out.bytes < vec_need
        {
            return Err(HipError::Invalid(format!(
                "ple_conv buffers: history {} of {hist_need}, weights {} of {weight_need}, inputs {}, output {} of {vec_need}",
                hist.bytes, w.bytes, normalized.bytes, out.bytes
            )));
        }
        // SAFETY: hist holds `(kern - 1) * dil * dh`, normalized/out `dh`, w `dh * kern`.
        check("ple_conv", unsafe {
            ffi::strata_hip_ple_conv(
                hist.ptr.cast(),
                normalized.ptr.cast(),
                w.ptr.cast(),
                out.ptr.cast(),
                dh as i32,
                kern as i32,
                dil as i32,
                self.stream,
            )
        })
    }

    /// `res += gated + conv`.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn ple_add(
        &self,
        res: &Buffer,
        gated: &Buffer,
        conv: &Buffer,
        dh: usize,
    ) -> Result<(), HipError> {
        int_args(&[dh])?;
        shapes::check_4byte(
            "ple_add",
            &[("res", res), ("gated", gated), ("conv", conv)],
            dh,
        )?;
        // SAFETY: all three checked buffers hold `dh` values.
        check("ple_add", unsafe {
            ffi::strata_hip_ple_add(
                res.ptr.cast(),
                gated.ptr.cast(),
                conv.ptr.cast(),
                dh as i32,
                self.stream,
            )
        })
    }

    /// Repeats `x`'s `n` values `times` times.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn repeat(&self, x: &Buffer, n: usize, times: usize, out: &Buffer) -> Result<(), HipError> {
        int_args(&[n, times])?;
        shapes::check_4byte("repeat", &[("input", x)], n)?;
        shapes::check_4byte("repeat", &[("output", out)], product(&[n, times]))?;
        // SAFETY: `out` has `n * times` values and `x` has `n`.
        check("repeat", unsafe {
            ffi::strata_hip_repeat(
                x.ptr.cast(),
                n as i32,
                times as i32,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// Per-stream RMS norm for a hyper-connection read.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn hc_norm(
        &self,
        res: &Buffer,
        norm: &Buffer,
        e: usize,
        h: usize,
        eps: f32,
        xn: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[e, h])?;
        shapes::check_4byte(
            "hc_norm",
            &[("residual", res), ("norm", norm), ("output", xn)],
            product(&[h, e]),
        )?;
        // SAFETY: the checked buffers hold `h * e` values.
        check("hc_norm", unsafe {
            ffi::strata_hip_hc_norm(
                res.ptr.cast(),
                norm.ptr.cast(),
                e as i32,
                h as i32,
                eps,
                xn.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The `hc` mix's up matvec (Q8_0 weights `w` of `h * e` rows of `rank` inputs against the Q8_1 row `q81`), its stream sum into
    /// `out` (`e` values) and the inject projection (`inj_w`: BF16, `inj_rows` rows of `h * e` inputs, into `y_inj`) in one launch
    /// for one token; `out` and `y_inj` equal what the up matvec, the `hc` gate buffer and [`Self::hc_sum_inject`] make, bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for `h != 4` or a buffer smaller than its rows; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_up_sum_inject(
        &self,
        w: &Buffer,
        q81: &Buffer,
        xn: &Buffer,
        out: &Buffer,
        (e, h, rank): (usize, usize, usize),
        inj_w: &Buffer,
        y_inj: &Buffer,
        inj_rows: usize,
    ) -> Result<(), HipError> {
        let rows = e.saturating_mul(h);
        if h != 4
            || rank == 0
            || shapes::q8_1_aligned(rank, 1).is_none_or(|need| q81.bytes < need)
            || !rows.is_multiple_of(8)
            || w.bytes < shapes::q8_0_packed_bytes(rank, rows)
            || !f32_fits(0, rows, xn.bytes)
            || !f32_fits(0, e, out.bytes)
            || inj_w.bytes < inj_rows.saturating_mul(rows).saturating_mul(2)
            || !f32_fits(0, inj_rows, y_inj.bytes)
            || inj_rows == 0
        {
            return Err(HipError::Invalid(format!(
                "hc_up_sum_inject: h {h} is not 4, or a buffer is too small for e {e}, rank {rank}"
            )));
        }
        // SAFETY: the checks above prove every buffer holds its rows.
        check("hc_up_sum_inject", unsafe {
            ffi::strata_hip_hc_up_sum_inject(
                w.ptr,
                q81.ptr,
                xn.ptr.cast(),
                out.ptr.cast(),
                e as i32,
                h as i32,
                rank as i32,
                inj_w.ptr,
                y_inj.ptr.cast(),
                inj_rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::silu_scale`] and the native Q8_1 row of its result ([`Self::quantize_q8_1_native`]) in one launch: `x` ends as
    /// `silu(x * scale)` and `q81` holds the bytes the two launches would make.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is not a multiple of 32 or a buffer is too small; [`HipError::Hip`] on a launch failure.
    pub fn silu_scale_q81(
        &self,
        x: &Buffer,
        n: usize,
        scale: f32,
        q81: &Buffer,
    ) -> Result<(), HipError> {
        if n == 0
            || shapes::q8_1_aligned(n, 1).is_none_or(|need| q81.bytes < need)
            || !f32_fits(0, n, x.bytes)
        {
            return Err(HipError::Invalid(format!(
                "silu_scale_q81({n}): not whole 32-blocks or a buffer is too small"
            )));
        }
        // SAFETY: the checks above prove `x` holds `n` values and `q81` the `n / 32` blocks.
        check("silu_scale_q81", unsafe {
            ffi::strata_hip_silu_scale_q81(x.ptr.cast(), n as i32, scale, q81.ptr, self.stream)
        })
    }

    /// `y = W * q81(silu(x * scale))` for a Q8_0 `W` of `n_out` rows of `rank` inputs, in one launch (S19-R147): the same bits
    /// as [`Self::silu_scale_q81`] then [`Self::mmvq_pre`], except that `x` keeps its values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a rank that is not a multiple of 32 under 1,024 or a buffer too small; [`HipError::Hip`] on a
    /// launch failure.
    pub(crate) fn hc_up_silu_q80(
        &self,
        x: &Buffer,
        rank: usize,
        scale: f32,
        w: &Buffer,
        y: &Buffer,
        n_out: usize,
    ) -> Result<(), HipError> {
        if rank == 0
            || !rank.is_multiple_of(32)
            || rank >= 1024
            || n_out == 0
            || n_out > i32::MAX as usize
            || x.bytes < rank * 4
            || w.bytes < shapes::q8_0_packed_bytes(rank, n_out)
            || y.bytes < n_out.saturating_mul(4)
        {
            return Err(HipError::Invalid(format!(
                "hc_up_silu_q80({rank} -> {n_out}): bad shape or a buffer is too small"
            )));
        }
        // SAFETY: the checks above prove `x` holds `rank` values, `w` the `n_out` rows and `y` the `n_out` outputs.
        check("hc_up_silu_q80", unsafe {
            ffi::strata_hip_hc_up_silu_q80(
                x.ptr.cast(),
                rank as i32,
                scale,
                w.ptr,
                y.ptr.cast(),
                n_out as i32,
                self.stream,
            )
        })
    }

    /// `x = silu(x * scale)`.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn silu_scale(&self, x: &Buffer, n: usize, scale: f32) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("silu_scale", &[("input", x)], n)?;
        // SAFETY: `x` holds `n` values.
        check("silu_scale", unsafe {
            ffi::strata_hip_silu_scale(x.ptr.cast(), n as i32, scale, self.stream)
        })
    }

    /// The hyper-connection gated sum over `h` streams.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn hc_sum(
        &self,
        xn: &Buffer,
        gate: &Buffer,
        e: usize,
        h: usize,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[e, h])?;
        shapes::check_4byte("hc_sum", &[("input", xn), ("gate", gate)], product(&[h, e]))?;
        shapes::check_4byte("hc_sum", &[("output", out)], e)?;
        // SAFETY: the checked inputs hold `h * e` values and `out` `e`.
        check("hc_sum", unsafe {
            ffi::strata_hip_hc_sum(
                xn.ptr.cast(),
                gate.ptr.cast(),
                e as i32,
                h as i32,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The hyper-connection write-back.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn hc_combine(
        &self,
        res: &Buffer,
        block_out: &Buffer,
        inject: &Buffer,
        e: usize,
        h: usize,
    ) -> Result<(), HipError> {
        int_args(&[e, h])?;
        shapes::check_4byte("hc_combine", &[("residual", res)], product(&[h, e]))?;
        shapes::check_4byte("hc_combine", &[("block", block_out)], e)?;
        shapes::check_4byte("hc_combine", &[("inject", inject)], h)?;
        // SAFETY: `res` holds `h * e`, `block_out` `e` and `inject` `h` values.
        check("hc_combine", unsafe {
            ffi::strata_hip_hc_combine(
                res.ptr.cast(),
                block_out.ptr.cast(),
                inject.ptr.cast(),
                e as i32,
                h as i32,
                self.stream,
            )
        })
    }

    /// Splits a gated attention query projection into the query and gate halves.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn split_qgate(
        &self,
        qfull: &Buffer,
        q: &Buffer,
        gate: &Buffer,
        n_head: usize,
        hd: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_head, hd])?;
        shapes::check_4byte(
            "split_qgate",
            &[("qfull", qfull)],
            product(&[2, n_head, hd]),
        )?;
        shapes::check_4byte(
            "split_qgate",
            &[("q", q), ("gate", gate)],
            product(&[n_head, hd]),
        )?;
        // SAFETY: the checked buffers hold `n_head * 2 * hd` and `n_head * hd` values.
        check("split_qgate", unsafe {
            ffi::strata_hip_split_qgate(
                qfull.ptr.cast(),
                q.ptr.cast(),
                gate.ptr.cast(),
                n_head as i32,
                hd as i32,
                self.stream,
            )
        })
    }

    /// Appends one token's keys and values to the caches at `pos`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the cache does not hold `pos + 1` cells.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append(
        &self,
        k: &Buffer,
        v: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        nkv: usize,
        hd: usize,
        pos: usize,
    ) -> Result<(), HipError> {
        int_args(&[nkv, hd, pos])?;
        let source = product(&[nkv, hd, 4]);
        if k.bytes < source || v.bytes < source {
            return Err(HipError::Invalid(format!(
                "kv cache too small for position {pos} ({nkv} kv heads of {hd})"
            )));
        }
        crate::kvfmt::check_kv_cells_at("kv_append kc", kc, pos, 1, nkv, hd)?;
        crate::kvfmt::check_kv_cells_at("kv_append vc", vc, pos, 1, nkv, hd)?;
        // SAFETY: the checked source and cache ranges are inside the buffers.
        check("kv_append", unsafe {
            ffi::strata_hip_kv_append(
                k.ptr.cast(),
                v.ptr.cast(),
                kc.ptr.cast(),
                vc.ptr.cast(),
                kc.scale_ptr(),
                vc.scale_ptr(),
                nkv as i32,
                hd as i32,
                pos as i32,
                kc.store_mode(self.kv_format_codes().0),
                vc.store_mode(self.kv_format_codes().1),
                self.stream,
            )
        })
    }

    /// Whether the split-KV attention (fast mode) runs for up to `n_max` cells (`n_eff` of them read, after a window)
    /// with `stride` scratch floats per (row, head): enough cells to split and room for the chunk partials. `min_cells` is
    /// the crossover below which the extra launch is not worth it: the f32 path needs 384, a packed cache (whose generic
    /// kernel dequantises every value) already gains from the split below that.
    pub(crate) fn attn_split_ok(
        &self,
        n_max: usize,
        n_eff: usize,
        hd: usize,
        stride: usize,
        min_cells: usize,
    ) -> bool {
        self.attn_split_ok_chunks(n_max, n_eff, hd, stride, min_cells, 256)
    }

    /// [`Self::attn_split_ok`] with one partial record per `chunk_cells` cells (256, or 256 times the sweep length of the matrix-core
    /// prompt kernel).
    pub(crate) fn attn_split_ok_chunks(
        &self,
        n_max: usize,
        n_eff: usize,
        hd: usize,
        stride: usize,
        min_cells: usize,
        chunk_cells: usize,
    ) -> bool {
        self.fast_matvec()
            && hd.is_multiple_of(4)
            && (4..=256).contains(&hd)
            && n_eff >= min_cells
            && product(&[n_max.div_ceil(chunk_cells), hd + 2]) <= stride
    }

    /// Cells swept per workgroup of the matrix-core prompt attention, in units of 256: 8 in Bonsai mode ([`Self::set_attn_matrix_core_rows`]
    /// = 1), otherwise 1 (one partial record per 256 cells).
    pub(crate) fn attn_wmma_sub(&self) -> usize {
        if self.attn_matrix_core_rows() == 1 {
            8
        } else {
            1
        }
    }

    /// The split-KV attention launch; see `k_attn_split_part`. `scores` is the partials scratch (`stride` floats per (row, head)).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_split(
        &self,
        (q, kc, vc): (&Buffer, &Buffer, &Buffer),
        (sinks, gate): (Option<&Buffer>, Option<&Buffer>),
        (n_pos0, n_swa, rows): (usize, usize, usize),
        (n_head, nkv, hd): (usize, usize, usize),
        (scores, stride): (&Buffer, usize),
        out: &Buffer,
        attn_scale: f32,
    ) -> Result<(), HipError> {
        int_args(&[n_pos0, n_swa, rows, n_head, nkv, hd, stride])?;
        // SAFETY: the caller sized the buffers for the shapes and checked `attn_split_ok`.
        check("attention_split", unsafe {
            ffi::strata_hip_attention_split(
                q.ptr.cast(),
                kc.ptr.cast(),
                vc.ptr.cast(),
                sinks.map_or(std::ptr::null(), |b| b.ptr.cast_const().cast()),
                gate.map_or(std::ptr::null(), |b| b.ptr.cast_const().cast()),
                n_pos0 as i32,
                n_head as i32,
                nkv as i32,
                hd as i32,
                scores.ptr.cast(),
                stride as i32,
                out.ptr.cast(),
                rows as i32,
                n_swa as i32,
                attn_scale,
                kc.read_mode(),
                vc.read_mode(),
                kc.scale_ptr(),
                vc.scale_ptr(),
                self.attn_matrix_core_rows() as i32,
                self.attn_wmma_sub() as i32,
                self.stream,
            )
        })
    }

    /// Decode attention over `n_pos` cells; `scores` is scratch of `n_head * n_pos` f32. `n_pos == 0` is a no-op that
    /// returns `Ok(())` before checking buffers or launching.
    ///
    /// # Safety
    /// In every call that passes the host's shape and buffer checks, when `cells` is `Some`, its device-resident i32
    /// list must contain `n_pos` valid cell indices (`0 <= cell < cells_in_cache`) for both `kc` and `vc`; a list from
    /// [`Self::qsa_select`] over the same caches satisfies this. The caches must hold every referenced cell (main rows
    /// and, for packed int8/q4, the per-head f32 scale rows) and the caller must keep them live for the launch. The
    /// host checks that both caches hold at least `n_pos` cells of their main rows and packed scales; when `cells` is
    /// `None`, the kernel reads exactly those `0..n_pos` cells and no device index is read. The wrapper refuses a
    /// short `cells` buffer or bad shape before launching.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, q: &Buffer, k: &Buffer, v: &Buffer, s: &Buffer, o: &Buffer) {
    ///     let _ = h.attention(q, k, v, None, None, 1, 1, 1, 4, s, o);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n_head` is not a multiple of `nkv` or `scores` is too small.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the optional device-resident cell list.
    pub unsafe fn attention(
        &self,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        gate: Option<&Buffer>,
        cells: Option<&Buffer>,
        n_pos: usize,
        n_head: usize,
        nkv: usize,
        hd: usize,
        scores: &Buffer,
        out: &Buffer,
    ) -> Result<(), HipError> {
        if n_pos == 0 {
            return Ok(());
        }
        if nkv == 0 || n_head == 0 || hd == 0 {
            return Err(HipError::Invalid(
                "attention needs nonzero head counts and head width".into(),
            ));
        }
        int_args(&[n_pos, n_head, nkv, hd])?;
        if !n_head.is_multiple_of(nkv) {
            return Err(HipError::Invalid(format!(
                "{n_head} query heads are not a multiple of {nkv} kv heads"
            )));
        }
        shapes::check_4byte("attention", &[("q", q)], product(&[n_head, hd]))?;
        if let Some(g) = gate {
            shapes::check_4byte("attention", &[("gate", g)], product(&[n_head, hd]))?;
        }
        if let Some(c) = cells {
            shapes::check_4byte("attention", &[("cells", c)], n_pos)?;
        }
        crate::kvfmt::check_kv_cells("attention kc", kc, n_pos, nkv, hd)?;
        crate::kvfmt::check_kv_cells("attention vc", vc, n_pos, nkv, hd)?;
        let score_bytes = n_head
            .checked_mul(n_pos)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("the attention score size overflows".into()))?;
        let out_bytes = n_head
            .checked_mul(hd)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("the attention output size overflows".into()))?;
        if scores.bytes < score_bytes || out.bytes < out_bytes {
            return Err(HipError::Invalid("attention scratch too small".into()));
        }
        // the generic kernel takes heads of up to 256; the split one reads wider heads from an f32 cache only
        if hd > 256 && (kc.packed || vc.packed) {
            return Err(HipError::Invalid(format!(
                "a packed KV cache with head_dim {hd} exceeds the 256-wide kernel row"
            )));
        }
        // f32 and packed caches both take the split kernel; a QSA selection (`cells`) does not
        let min_cells = shapes::split_min_cells(false, 1, kc.packed || vc.packed);
        if cells.is_none()
            && min_cells.is_some_and(|min| self.attn_split_ok(n_pos, n_pos, hd, n_pos, min))
        {
            return self.attention_split(
                (q, kc, vc),
                (None, gate),
                (n_pos, 0, 1),
                (n_head, nkv, hd),
                (scores, n_pos),
                out,
                0.0,
            );
        }
        // SAFETY: the caller's q/kc/vc hold the shape and `scores`/`out` are checked above.
        check("attention", unsafe {
            ffi::strata_hip_attention(
                q.ptr.cast(),
                kc.ptr.cast(),
                vc.ptr.cast(),
                gate.map_or(std::ptr::null(), |g| g.ptr.cast()),
                cells.map_or(std::ptr::null(), |c| c.ptr.cast()),
                n_pos as i32,
                n_head as i32,
                nkv as i32,
                hd as i32,
                scores.ptr.cast(),
                out.ptr.cast(),
                kc.read_mode(),
                vc.read_mode(),
                kc.scale_ptr(),
                vc.scale_ptr(),
                self.stream,
            )
        })
    }

    /// Router: softmax over `n` logits, top-`k` (lower index on ties), weights normalised with the CPU's floor.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for `k` outside 1..=64 or a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn router(
        &self,
        logits: &Buffer,
        n: usize,
        k: usize,
        norm: bool,
        probs: &Buffer,
        ids: &Buffer,
        wts: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n, k])?;
        shapes::check_top_k(k, n)?;
        shapes::check_4byte("router", &[("logits", logits), ("probabilities", probs)], n)?;
        shapes::check_4byte("router", &[("ids", ids), ("weights", wts)], k)?;
        // the fast kernel keeps a row of up to 512 experts in 16 registers per lane; above that the exact kernel
        if self.fast_matvec() && n <= 512 {
            return self.router_fast(logits, n, k, norm, probs, ids, wts, 1);
        }
        // SAFETY: the checked buffers hold `n` logits/probabilities and `k` ids/weights.
        check("router", unsafe {
            ffi::strata_hip_router(
                logits.ptr.cast(),
                n as i32,
                k as i32,
                i32::from(norm),
                probs.ptr.cast(),
                ids.ptr.cast(),
                wts.ptr.cast(),
                self.stream,
            )
        })
    }

    /// `gate = silu(gate) * up` in place.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer smaller than `n` values; [`HipError::Hip`] on a launch failure.
    pub fn silu_mul(&self, gate: &Buffer, up: &Buffer, n: usize) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("silu_mul", &[("gate", gate), ("up", up)], n)?;
        // SAFETY: the checked buffers hold `n` values.
        check("silu_mul", unsafe {
            ffi::strata_hip_silu_mul(gate.ptr.cast(), up.ptr.cast(), n as i32, self.stream)
        })
    }

    /// [`Self::silu_mul`] and [`Self::quantize_q8_0`] of the result in one launch: `gate = silu(gate) * up` for `n` values
    /// (a multiple of 32), and `gate`'s Q8_0 blocks into `d` / `qs`. Both outputs equal the two launches' bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is not a multiple of 32 or a buffer is too small; [`HipError::Hip`] on a launch failure.
    pub fn silu_mul_quant(
        &self,
        gate: &Buffer,
        up: &Buffer,
        n: usize,
        d: &Buffer,
        qs: &Buffer,
    ) -> Result<(), HipError> {
        self.check_quant_fusion("silu_mul_quant", &[gate, up], n, d, qs)?;
        // SAFETY: the checks above prove every buffer holds `n` values and the quantised blocks.
        check("silu_mul_quant", unsafe {
            ffi::strata_hip_silu_mul_quant(
                gate.ptr.cast(),
                up.ptr.cast(),
                n as i32,
                d.ptr.cast(),
                qs.ptr.cast(),
                self.stream,
            )
        })
    }

    /// EXPERIMENT (`STRATA_EMU_UP_TAU`): zeroes `gate[i]` where `|up[i]| < tau` (`n` values), so the following SwiGLU
    /// product of that channel is exactly 0. Counts the zeroed and seen channels ([`Self::take_up_mask_counts`]).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a buffer holds fewer than `n` values; [`HipError::Hip`] on a launch failure.
    pub fn up_mask(&self, gate: &Buffer, up: &Buffer, n: usize, tau: f32) -> Result<(), HipError> {
        if n == 0 || !f32_fits(0, n, gate.bytes) || !f32_fits(0, n, up.bytes) {
            return Err(HipError::Invalid(format!(
                "up_mask({n}): a buffer is too small or n is 0"
            )));
        }
        // SAFETY: the check above proves both buffers hold `n` f32 values.
        check("up_mask", unsafe {
            ffi::strata_hip_up_mask(
                gate.ptr.cast(),
                up.ptr.cast(),
                i32::try_from(n).map_err(|_| HipError::Invalid("n".into()))?,
                tau,
                self.stream,
            )
        })
    }

    /// `(channels zeroed, channels seen)` by [`Self::up_mask`] since the last call, then reset to zero.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the device read fails.
    pub fn take_up_mask_counts(&self) -> Result<(u64, u64), HipError> {
        let mut out = [0u64; 2];
        // SAFETY: `out` holds the two counters the call writes.
        check("up_mask_counts", unsafe {
            ffi::strata_hip_up_mask_counts(out.as_mut_ptr(), 1)
        })?;
        Ok((out[0], out[1]))
    }

    /// [`Self::silu_scale`] and [`Self::quantize_q8_0`] of the result in one launch (`n` a multiple of 32).
    ///
    /// # Errors
    /// As [`Self::silu_mul_quant`].
    pub fn silu_scale_quant(
        &self,
        x: &Buffer,
        n: usize,
        scale: f32,
        d: &Buffer,
        qs: &Buffer,
    ) -> Result<(), HipError> {
        self.check_quant_fusion("silu_scale_quant", &[x], n, d, qs)?;
        // SAFETY: the checks above prove every buffer holds `n` values and the quantised blocks.
        check("silu_scale_quant", unsafe {
            ffi::strata_hip_silu_scale_quant(
                x.ptr.cast(),
                n as i32,
                scale,
                d.ptr.cast(),
                qs.ptr.cast(),
                self.stream,
            )
        })
    }

    fn check_quant_fusion(
        &self,
        what: &str,
        floats: &[&Buffer],
        n: usize,
        d: &Buffer,
        qs: &Buffer,
    ) -> Result<(), HipError> {
        let Some(need) = shapes::q8_0_aligned(n).filter(|_| n > 0) else {
            return Err(HipError::Invalid(format!(
                "{what}: Q8_0 needs whole 32-blocks, not {n}"
            )));
        };
        let blocks = n / 32;
        if floats.iter().any(|b| b.bytes() < n.saturating_mul(4))
            || d.bytes() < need.scales
            || qs.bytes() < need.data
        {
            return Err(HipError::Invalid(format!(
                "{what}({n}): a buffer is smaller than its {n} values or {blocks} quantised blocks"
            )));
        }
        Ok(())
    }

    /// Two BF16 matrices of one shape (more than 1024 inputs, a multiple of 8) on the same activation rows in one launch:
    /// both outputs equal two [`Self::matvec_half_fast_rows`] calls bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a shape the kernel does not take or a buffer too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_bf16_pair_rows(
        &self,
        (w1, w2): (&Buffer, &Buffer),
        x: &Buffer,
        (y1, y2): (&Buffer, &Buffer),
        n_in: usize,
        n_out: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        if n_in <= 1024 || !n_in.is_multiple_of(8) || n_out == 0 || rows == 0 {
            return Err(HipError::Invalid(format!(
                "bf16 pair matvec: {n_out} x {n_in} x {rows} is not a shape this kernel takes"
            )));
        }
        shapes::matvec_need(GgmlType::Bf16, n_in, n_out, rows)?.check(
            "bf16 pair matvec",
            &[(w1, 0), (w2, 0)],
            &[(x, 0)],
            &[(y1, 0), (y2, 0)],
        )?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the checks above prove the buffers hold the shapes.
        check("matvec_bf16_pair", unsafe {
            ffi::strata_hip_matvec_bf16_pair_rows(
                w1.ptr.cast(),
                w2.ptr.cast(),
                x.ptr.cast(),
                y1.ptr.cast(),
                y2.ptr.cast(),
                n_in as i32,
                n_out as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// The delta-net conv of `rows` tokens and the gate scalars from the `beta`/`alpha` projections in one launch (they are
    /// independent): `conv_out`, the conv `state`, `beta` and `g` equal [`Self::gdn_conv_rows`] followed by
    /// [`Self::gdn_gates_rows`] bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_conv_gates_rows(
        &self,
        (state, qkv, cw, conv_out): (&Buffer, &Buffer, &Buffer, &Buffer),
        (channels, kernel): (usize, usize),
        (braw, araw, dt, a, beta, g): (&Buffer, &Buffer, &Buffer, &Buffer, &Buffer, &Buffer),
        nv: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        let total = nv.saturating_mul(rows);
        let fits = shapes::conv_need(channels, kernel, rows)
            .is_some_and(|need| need.fits(state.bytes, cw.bytes, qkv.bytes, conv_out.bytes));
        if nv == 0
            || !fits
            || [braw, araw, beta, g]
                .iter()
                .any(|b| b.bytes < total.saturating_mul(4))
            || dt.bytes < nv.saturating_mul(4)
            || a.bytes < nv.saturating_mul(4)
        {
            return Err(HipError::Invalid(
                "gdn conv+gates: a buffer is smaller than its shape".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its shape.
        check("gdn_conv_gates", unsafe {
            ffi::strata_hip_gdn_conv_gates(
                state.ptr.cast(),
                qkv.ptr.cast(),
                cw.ptr.cast(),
                conv_out.ptr.cast(),
                channels as i32,
                kernel as i32,
                rows as i32,
                braw.ptr.cast(),
                araw.ptr.cast(),
                dt.ptr.cast(),
                a.ptr.cast(),
                beta.ptr.cast(),
                g.ptr.cast(),
                nv as i32,
                self.stream,
            )
        })
    }

    /// [`Self::gdn_conv_gates_rows`] for one decode token, with the q and k heads (the first `l2_heads` heads of 128 values, an even
    /// number) also normalised and the first `l2_nscale` scaled, in the same launch: `conv_out` equals the conv followed by
    /// [`Self::gdn_l2_scale_rows`] bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small or heads that do not pair into 256-channel blocks; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_conv_gates_l2(
        &self,
        (state, qkv, cw, conv_out): (&Buffer, &Buffer, &Buffer, &Buffer),
        (channels, kernel): (usize, usize),
        (braw, araw, dt, a, beta, g): (&Buffer, &Buffer, &Buffer, &Buffer, &Buffer, &Buffer),
        nv: usize,
        (l2_heads, l2_eps, l2_nscale, l2_scale): (usize, f32, usize, f32),
    ) -> Result<(), HipError> {
        let fits = shapes::conv_need(channels, kernel, 1)
            .is_some_and(|need| need.fits(state.bytes, cw.bytes, qkv.bytes, conv_out.bytes));
        if nv == 0
            || l2_heads == 0
            || !l2_heads.is_multiple_of(2)
            || l2_nscale > l2_heads
            || product(&[l2_heads, 128]) > channels
            || !fits
            || [braw, araw, beta, g, dt, a]
                .iter()
                .any(|b| b.bytes < nv.saturating_mul(4))
        {
            return Err(HipError::Invalid(
                "gdn conv+gates+l2: a buffer is smaller than its shape".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its shape.
        check("gdn_conv_gates_l2", unsafe {
            ffi::strata_hip_gdn_conv_gates_l2(
                state.ptr.cast(),
                qkv.ptr.cast(),
                cw.ptr.cast(),
                conv_out.ptr.cast(),
                channels as i32,
                kernel as i32,
                braw.ptr.cast(),
                araw.ptr.cast(),
                dt.ptr.cast(),
                a.ptr.cast(),
                beta.ptr.cast(),
                g.ptr.cast(),
                nv as i32,
                l2_heads as i32,
                l2_eps,
                l2_nscale as i32,
                l2_scale,
                self.stream,
            )
        })
    }

    /// One decode token of the delta rule with 128-wide heads and the gated head norm as its epilogue: `out` (`n_v * 128` values)
    /// equals [`Self::gdn_delta_rows`] then [`Self::gdn_norm_gate_rows`] bit for bit, and the state advances the same.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_delta_norm_gate(
        &self,
        (state, conv): (&Buffer, &Buffer),
        (q_off, k_off, v_off, stride): (usize, usize, usize, usize),
        (g, beta, z, normw): (&Buffer, &Buffer, &Buffer, &Buffer),
        (eps, sigmoid_gate): (f32, bool),
        out: &Buffer,
        (n_v, n_k): (usize, usize),
    ) -> Result<(), HipError> {
        self.gdn_delta_norm_gate_q81(
            (state, conv),
            (q_off, k_off, v_off, stride),
            (g, beta, z, normw),
            (eps, sigmoid_gate),
            (out, None),
            (n_v, n_k),
        )
    }

    /// [`Self::gdn_delta_norm_gate`] that also writes the Q8_1 row of `out` (`n_v * 128 / 32` blocks of 36 bytes) to `out.1`
    /// when given (S19-R143): the same bytes as [`Self::quantize_q8_1`] of `out`, without its launch.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_delta_norm_gate_q81(
        &self,
        (state, conv): (&Buffer, &Buffer),
        (q_off, k_off, v_off, stride): (usize, usize, usize, usize),
        (g, beta, z, normw): (&Buffer, &Buffer, &Buffer, &Buffer),
        (eps, sigmoid_gate): (f32, bool),
        (out, q81): (&Buffer, Option<&Buffer>),
        (n_v, n_k): (usize, usize),
    ) -> Result<(), HipError> {
        let head = 128usize;
        if q81.is_some_and(|q| shapes::q8_1_aligned(head, n_v).is_none_or(|need| q.bytes < need)) {
            return Err(HipError::Invalid(
                "gdn delta+norm-gate: the Q8_1 row is smaller than its shape".into(),
            ));
        }
        let need = shapes::delta_need((n_v, n_k, head), (q_off, k_off, v_off), stride, 1)?;
        need.check("gdn delta+norm-gate", (state, conv), [g, beta], out)?;
        if z.bytes < need.values || normw.bytes < head * 4 {
            return Err(HipError::Invalid(
                "gdn delta+norm-gate: a buffer is smaller than its shape".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its shape.
        check("gdn_delta_norm_gate", unsafe {
            ffi::strata_hip_gdn_delta_norm_gate_q81(
                state.ptr.cast(),
                conv.ptr.cast(),
                q_off as i32,
                k_off as i32,
                v_off as i32,
                stride as i32,
                g.ptr.cast(),
                beta.ptr.cast(),
                z.ptr.cast(),
                normw.ptr.cast(),
                eps,
                i32::from(sigmoid_gate),
                out.ptr.cast(),
                q81.map_or(std::ptr::null_mut(), |q| q.ptr.cast()),
                n_v as i32,
                n_k as i32,
                self.stream,
            )
        })
    }

    /// The delta-net gate scalars of `rows` token rows of `nv` heads: `beta = 1 / (1 + exp(-braw))` and
    /// `g = softplus(araw + dt[h]) * a[h]` (softplus is the identity above 20), with the host libm's `expf` and a
    /// double-precision logarithm.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a buffer is too small; [`HipError::Hip`] on a launch failure.
    // the step runs the fused conv+gates launch; this one stays as the reference its unit test compares against
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn gdn_gates_rows(
        &self,
        braw: &Buffer,
        araw: &Buffer,
        dt: &Buffer,
        a: &Buffer,
        beta: &Buffer,
        g: &Buffer,
        nv: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        let total = nv
            .checked_mul(rows)
            .ok_or_else(|| HipError::Invalid("gate scalar count overflows".into()))?;
        for (what, buf, need) in [
            ("beta_raw", braw, total),
            ("alpha_raw", araw, total),
            ("beta", beta, total),
            ("g", g, total),
            ("dt_bias", dt, nv),
            ("a", a, nv),
        ] {
            if !f32_fits(0, need, buf.bytes) {
                return Err(HipError::Invalid(format!(
                    "gdn gates: {what} holds {} bytes, {need} values needed",
                    buf.bytes
                )));
            }
        }
        // SAFETY: every buffer holds the values checked above.
        check("gdn_gates", unsafe {
            ffi::strata_hip_gdn_gates(
                braw.ptr.cast(),
                araw.ptr.cast(),
                dt.ptr.cast(),
                a.ptr.cast(),
                beta.ptr.cast(),
                g.ptr.cast(),
                i32::try_from(nv).map_err(|_| HipError::Invalid("nv too large".into()))?,
                i32::try_from(rows).map_err(|_| HipError::Invalid("rows too large".into()))?,
                self.stream,
            )
        })
    }

    /// Sets `n` f32 values to zero.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an overflowing size or a buffer shorter than `n` values;
    /// [`HipError::Hip`] on a launch failure.
    pub fn fill_zero(&self, a: &Buffer, n: usize) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("fill_zero", &[("buffer", a)], n)?;
        // SAFETY: `a` holds `n` values.
        check("fill_zero", unsafe {
            ffi::strata_hip_fill_zero(a.ptr.cast(), n as i32, self.stream)
        })
    }

    /// The vendored native matvec on raw addresses: `ncols` activation rows of `n_in` f32 from byte `x_off` of `x` are
    /// quantised into `scratch` and multiplied by the `n_out` rows at byte `w_off` of `weights`; row `c` of the result
    /// lands at `y[y_off + c * n_out]` (values). The caller guarantees the shapes the kernel validates (`n_in` a whole
    /// number of blocks, `ncols` 1..=8).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a bad `ncols`; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mmvq_at(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        w_off: usize,
        x: &Buffer,
        x_off: usize,
        scratch: &Buffer,
        y: &Buffer,
        y_off: usize,
        n_in: usize,
        n_out: usize,
        ncols: usize,
    ) -> Result<(), HipError> {
        let ty = i32::try_from(kind.id()).map_err(|_| HipError::Unsupported("type id".into()))?;
        if !(1..=8).contains(&ncols) {
            return Err(HipError::Invalid(format!("ncols {ncols} outside 1..=8")));
        }
        shapes::matvec_need(kind, n_in, n_out, ncols)?.check(
            "native mmvq",
            &[(weights, w_off)],
            &[(x, x_off)],
            &[(y, product(&[y_off, 4]))],
        )?;
        shapes::check_activation("native mmvq", scratch, Self::q8_1_bytes(n_in, ncols))?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the offsets stay inside buffers the caller sized for the shapes; the kernel reads `n_out` rows of
        // `n_in` values at `w_off`, `ncols * n_in` activations at `x_off`, and writes `ncols * n_out` values at `y_off`.
        check("native mmvq", unsafe {
            ffi::strata_hip_mmvq_f32(
                ty,
                weights.ptr.cast::<u8>().add(w_off).cast(),
                x.ptr.cast::<f32>().cast::<u8>().add(x_off).cast(),
                scratch.ptr,
                y.ptr.cast::<f32>().add(y_off),
                i32::try_from(n_in).map_err(|_| HipError::Invalid("n_in".into()))?,
                i32::try_from(n_out).map_err(|_| HipError::Invalid("n_out".into()))?,
                ncols as i32,
                self.stream,
            )
        })
    }

    /// Quantises one row of `n_in` values (a multiple of 32) to Q8_1 into `scratch` with the quantiser the fast matvec uses,
    /// for [`Self::mmvq_pre`] calls that share the row.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer; [`HipError::Hip`] on a launch failure.
    pub fn quantize_q8_1_native(
        &self,
        x: &Buffer,
        scratch: &Buffer,
        n_in: usize,
    ) -> Result<(), HipError> {
        if !n_in.is_multiple_of(32)
            || !f32_fits(0, n_in, x.bytes)
            || scratch.bytes < Self::q8_1_bytes(n_in, 1)
        {
            return Err(HipError::Invalid(format!(
                "quantize_q8_1_native({n_in}): a buffer is too small or the row is not whole 32-blocks"
            )));
        }
        // SAFETY: the checks above prove both buffers hold the row.
        check("native q8_1", unsafe {
            ffi::strata_hip_quantize_q8_1_native(
                x.ptr.cast(),
                scratch.ptr,
                i32::try_from(n_in).map_err(|_| HipError::Invalid("n_in".into()))?,
                1,
                self.stream,
            )
        })
    }

    /// `silu(gate) * up` quantised to one Q8_1 row for [`Self::mmvq_pre`], in one launch (`n_in` a multiple of 32): the row
    /// equals [`Self::silu_mul`] followed by [`Self::quantize_q8_1_native`] bit for bit, and `gate` is left untouched.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer; [`HipError::Hip`] on a launch failure.
    pub(crate) fn silu_mul_quantize_q8_1(
        &self,
        gate: &Buffer,
        up: &Buffer,
        scratch: &Buffer,
        n_in: usize,
    ) -> Result<(), HipError> {
        if !n_in.is_multiple_of(32)
            || !f32_fits(0, n_in, gate.bytes)
            || !f32_fits(0, n_in, up.bytes)
            || scratch.bytes < Self::q8_1_bytes(n_in, 1)
        {
            return Err(HipError::Invalid(format!(
                "silu_mul_quantize_q8_1({n_in}): a buffer is too small or the row is not whole 32-blocks"
            )));
        }
        // SAFETY: the checks above prove the buffers hold the row.
        check("silu mul q8_1", unsafe {
            ffi::strata_hip_silu_mul_quantize_q8_1(
                gate.ptr.cast(),
                up.ptr.cast(),
                scratch.ptr,
                i32::try_from(n_in).map_err(|_| HipError::Invalid("n_in".into()))?,
                1,
                self.stream,
            )
        })
    }

    /// [`Self::mmvq_pre`] for two matrices of one kind and shape on one quantised row, in one launch (each output equals its
    /// own `mmvq_pre`, bit for bit). Q8_0 only where the multi-column exact layout applies (`n_in` of at least 1024 values);
    /// Q2_0 and PQ2_0 (the Ternary Bonsai decode) always (the kernel runs the two matrices singly where its rows per
    /// workgroup do not divide `n_out`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer or a kind other than Q8_0, Q2_0 and PQ2_0; [`HipError::Hip`] on a launch
    /// failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mmvq_pair_pre(
        &self,
        kind: GgmlType,
        (w1, w2): (&Buffer, &Buffer),
        xq: &Buffer,
        (y1, y2): (&Buffer, &Buffer),
        n_in: usize,
        (n_out, n_out2): (usize, usize),
    ) -> Result<(), HipError> {
        if !matches!(kind, GgmlType::Q8_0 | GgmlType::Q2_0 | GgmlType::Pq2_0) {
            return Err(HipError::Invalid(format!(
                "mmvq_pair_pre: {kind:?} has no pair launch"
            )));
        }
        if kind == GgmlType::Q8_0 && (n_in < 1024 || n_out2 != n_out) {
            return Err(HipError::Invalid(format!(
                "mmvq_pair_pre: Q8_0 takes two matrices of one shape and 1024 inputs or more, not {n_out} and {n_out2} rows of {n_in}"
            )));
        }
        for (w, y, rows) in [(w1, y1, n_out), (w2, y2, n_out2)] {
            shapes::matvec_need(kind, n_in, rows, 1)?.check(
                "mmvq_pair_pre",
                &[(w, 0)],
                &[],
                &[(y, 0)],
            )?;
        }
        shapes::check_activation("mmvq_pair_pre", xq, Self::q8_1_bytes(n_in, 1))?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the checks above prove the weights, the quantised row and the outputs hold the shapes.
        check("native mmvq pair pre", unsafe {
            ffi::strata_hip_mmvq_pair_pre(
                i32::try_from(kind.id()).map_err(|_| HipError::Unsupported("type id".into()))?,
                w1.ptr,
                w2.ptr,
                xq.ptr,
                y1.ptr.cast::<f32>(),
                y2.ptr.cast::<f32>(),
                i32::try_from(n_in).map_err(|_| HipError::Invalid("n_in".into()))?,
                i32::try_from(n_out).map_err(|_| HipError::Invalid("n_out".into()))?,
                i32::try_from(n_out2).map_err(|_| HipError::Invalid("n_out2".into()))?,
                self.stream,
            )
        })
    }

    /// [`Self::mmvq_pre`] for three Ternary Bonsai matrices (Q2_0 or PQ2_0) of one kind and input width on one quantised row, in one
    /// launch: each output equals its own `mmvq_pre`, bit for bit (the q, k and v projections of an attention layer).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer or a kind other than Q2_0 and PQ2_0; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mmvq_triple_pre(
        &self,
        kind: GgmlType,
        ws: [&Buffer; 3],
        xq: &Buffer,
        ys: [&Buffer; 3],
        n_in: usize,
        rows: [usize; 3],
    ) -> Result<(), HipError> {
        if !matches!(kind, GgmlType::Q2_0 | GgmlType::Pq2_0) {
            return Err(HipError::Invalid(format!(
                "mmvq_triple_pre: {kind:?} has no triple launch"
            )));
        }
        for i in 0..3 {
            shapes::matvec_need(kind, n_in, rows[i], 1)?.check(
                "mmvq_triple_pre",
                &[(ws[i], 0)],
                &[],
                &[(ys[i], 0)],
            )?;
        }
        shapes::check_activation("mmvq_triple_pre", xq, Self::q8_1_bytes(n_in, 1))?;
        let cint =
            |v: usize, what: &str| i32::try_from(v).map_err(|_| HipError::Invalid(what.to_owned()));
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the checks above prove the weights, the quantised row and the outputs hold the shapes.
        check("native mmvq triple pre", unsafe {
            ffi::strata_hip_mmvq_triple_pre(
                i32::try_from(kind.id()).map_err(|_| HipError::Unsupported("type id".into()))?,
                ws[0].ptr,
                ws[1].ptr,
                ws[2].ptr,
                xq.ptr,
                ys[0].ptr.cast::<f32>(),
                ys[1].ptr.cast::<f32>(),
                ys[2].ptr.cast::<f32>(),
                cint(n_in, "n_in")?,
                cint(rows[0], "rows 1")?,
                cint(rows[1], "rows 2")?,
                cint(rows[2], "rows 3")?,
                self.stream,
            )
        })
    }

    /// One-column native matvec on an activation already quantised by [`Self::quantize_q8_1_native`]: the result equals
    /// `mmvq_at` with `ncols = 1` on the same row.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mmvq_pre(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        w_off: usize,
        xq: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        let ty = i32::try_from(kind.id()).map_err(|_| HipError::Unsupported("type id".into()))?;
        shapes::matvec_need(kind, n_in, n_out, 1)?.check(
            "mmvq_pre",
            &[(weights, w_off)],
            &[],
            &[(y, 0)],
        )?;
        shapes::check_activation("mmvq_pre", xq, Self::q8_1_bytes(n_in, 1))?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the checks above prove the weights, the quantised row and the output hold the shapes.
        check("native mmvq pre", unsafe {
            ffi::strata_hip_mmvq_pre(
                ty,
                weights.ptr.cast::<u8>().add(w_off).cast(),
                xq.ptr,
                y.ptr.cast::<f32>(),
                i32::try_from(n_in).map_err(|_| HipError::Invalid("n_in".into()))?,
                i32::try_from(n_out).map_err(|_| HipError::Invalid("n_out".into()))?,
                1,
                self.stream,
            )
        })
    }

    /// [`Self::mmvq_pre`] for `ncols` (1 to 8) activation rows quantised back to back in `xq`: `y` gets `ncols * n_out` values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer or a column count outside 1..=8; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mmvq_pre_cols(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        xq: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        ncols: usize,
    ) -> Result<(), HipError> {
        let ty = i32::try_from(kind.id()).map_err(|_| HipError::Unsupported("type id".into()))?;
        if !(1..=8).contains(&ncols) {
            return Err(HipError::Invalid(format!("ncols {ncols} outside 1..=8")));
        }
        shapes::matvec_need(kind, n_in, n_out, ncols)?.check(
            "mmvq_pre_cols",
            &[(weights, 0)],
            &[],
            &[(y, 0)],
        )?;
        shapes::check_activation("mmvq_pre_cols", xq, Self::q8_1_rows_bytes(n_in, ncols))?;
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the checks above prove the weights, the quantised rows and the output hold the shapes.
        check("native mmvq pre cols", unsafe {
            ffi::strata_hip_mmvq_pre(
                ty,
                weights.ptr,
                xq.ptr,
                y.ptr.cast::<f32>(),
                i32::try_from(n_in).map_err(|_| HipError::Invalid("n_in".into()))?,
                i32::try_from(n_out).map_err(|_| HipError::Invalid("n_out".into()))?,
                ncols as i32,
                self.stream,
            )
        })
    }

    /// The expert-indexed native matvec: row `t` of `ntok` (`ids[t * id_stride + id_slot]` names its expert, `per_expert`
    /// bytes apart in `weights`) multiplies the activation row `t` of `x` (all rows read row 0 when `broadcast`), `y` row
    /// `t` gets `n_out` values. One launch; `scratch` holds the Q8_1 rows ([`Self::q8_1_bytes`] of `n_in` and `ntok`).
    ///
    /// # Safety
    /// In every call that passes the host's checks, every id read at `ids[t * id_stride + id_slot]` (`t < ntok`) is in
    /// live memory accessible to the device (video or pinned host) and must be in `0..weights.bytes / per_expert` with
    /// `per_expert >= need.weights` for the matrix shape, so `id * per_expert +` the weight row bytes stays inside
    /// `weights`; the host checks the id buffer length, the matrix geometry and all other buffer sizes, and refuses a
    /// bad shape or short buffer before launching. A router over the matrix's expert count writes valid ids.
    ///
    /// ```compile_fail
    /// use strata_gguf::GgmlType;
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, w: &Buffer, x: &Buffer, s: &Buffer, ids: &Buffer, y: &Buffer) {
    ///     let _ = h.mmvq_ids(GgmlType::Q4K, w, 144, x, false, s, ids, 1, 0, y, 256, 1, 1);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a bad shape or short buffer; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident expert ids.
    pub unsafe fn mmvq_ids(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        per_expert: usize,
        x: &Buffer,
        broadcast: bool,
        scratch: &Buffer,
        ids: &Buffer,
        id_stride: usize,
        id_slot: usize,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        ntok: usize,
    ) -> Result<(), HipError> {
        let ty = i32::try_from(kind.id()).map_err(|_| HipError::Unsupported("type id".into()))?;
        let c = |v: usize, what: &str| {
            i32::try_from(v).map_err(|_| HipError::Invalid(format!("{what} too large")))
        };
        let need = shapes::matvec_need(kind, n_in, n_out, ntok)?;
        if need.weights > per_expert || per_expert > weights.bytes {
            return Err(HipError::Invalid(format!(
                "native mmvq ids: an expert of {} bytes, {per_expert} apart, in a {}-byte buffer",
                need.weights, weights.bytes
            )));
        }
        let read = if broadcast { 1 } else { ntok };
        shapes::matvec_need(kind, n_in, n_out, read)?.check(
            "native mmvq ids",
            &[],
            &[(x, 0)],
            &[],
        )?;
        need.check("native mmvq ids", &[], &[], &[(y, 0)])?;
        shapes::check_activation(
            "native mmvq ids",
            scratch,
            Self::q8_1_rows_bytes(n_in, read),
        )?;
        if ntok == 0
            || !cells_fit(
                product(&[ntok - 1, id_stride]).saturating_add(id_slot),
                1,
                4,
                ids.bytes,
            )
        {
            return Err(HipError::Invalid(format!(
                "native mmvq ids: {ntok} ids, {id_stride} apart from {id_slot}, in a {}-byte buffer",
                ids.bytes
            )));
        }
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the caller sized every buffer for the shapes (see the method docs); the kernel reads `ntok` ids, the
        // experts they name inside `weights`, and writes `ntok * n_out` values.
        check("native mmvq ids", unsafe {
            ffi::strata_hip_mmvq_ids_f32(
                ty,
                weights.ptr,
                x.ptr.cast(),
                i32::from(broadcast),
                scratch.ptr,
                ids.ptr.cast(),
                c(id_stride, "id_stride")?,
                c(id_slot, "id_slot")?,
                y.ptr.cast(),
                c(n_in, "n_in")?,
                c(n_out, "n_out")?,
                c(ntok, "ntok")?,
                per_expert,
                self.stream,
            )
        })
    }

    /// Whether the expert-indexed native matvec has a kernel for `kind`.
    #[must_use]
    pub fn mmvq_ids_supported(kind: GgmlType) -> bool {
        // SAFETY: a pure capability query.
        unsafe { ffi::strata_hip_mmvq_ids_supported(kind.id() as i32) != 0 }
    }

    /// Whether the vendored native matvec has a kernel for `kind`.
    #[must_use]
    pub fn mmvq_supported(kind: GgmlType) -> bool {
        // SAFETY: a pure capability query.
        unsafe { ffi::strata_hip_mmvq_supported(kind.id() as i32) != 0 }
    }

    /// Queues `a += y` after the host publishes generation `want` (see `cpu_pool::Slot`): the kernel waits, on the
    /// device, for the flag word in `cell` (a pinned host buffer of `n` result values, then the flag, then the error
    /// word), so the host does not block while a CPU worker fills `y`. A missed deadline sets the error word.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `cell` is too small or not host memory; [`HipError::Hip`] on a launch failure.
    pub fn cpu_join(&self, a: &Buffer, cell: &Buffer, want: u32, n: usize) -> Result<(), HipError> {
        if !cell.host || !f32_fits(n, 2, cell.bytes) || !f32_fits(0, n, a.bytes) {
            return Err(HipError::Invalid("cpu_join: buffers too small".into()));
        }
        let y = cell.ptr.cast::<f32>();
        // SAFETY: the checked sizes: `y` holds `n` values, the flag and error words follow it.
        check("cpu_join", unsafe {
            ffi::strata_hip_cpu_join(
                a.ptr.cast(),
                y,
                y.add(n).cast::<u32>(),
                want,
                y.add(n + 1).cast::<u32>(),
                n as i32,
                self.stream,
            )
        })
    }

    /// `a += b`.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn add_inplace(&self, a: &Buffer, b: &Buffer, n: usize) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("add_inplace", &[("a", a), ("b", b)], n)?;
        // SAFETY: both checked buffers hold `n` values.
        check("add_inplace", unsafe {
            ffi::strata_hip_add_inplace(a.ptr.cast(), b.ptr.cast(), n as i32, self.stream)
        })
    }

    /// The routed experts' weighted sum of one token plus the residual: `out = Σ_slot (dn[slot] + bias[ids[slot]]) * wts[slot] + mixed`,
    /// summed in slot order with plain (not fused) multiplies and adds, as the CPU engine's `moe_combine` followed by the residual add.
    /// `dn` holds `used * e` values, `bias` `n_expert * e`, `ids_wts` is `used` i32 expert ids followed by `used` f32 weights.
    ///
    /// # Safety
    /// In every call that passes the host's buffer and shape checks, the first `used` i32 entries of `ids_wts` are
    /// device-resident expert ids and must each be in `0..n_expert` where `bias` holds `n_expert * e` f32 values (the
    /// ids are used to index the bias rows). The host checks the buffer sizes; the C entry enforces `used <= e`, and a
    /// router over `n_expert` or a host route uploaded by the caller satisfies the id range.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, dn: &Buffer, bias: &Buffer, ids_wts: &Buffer, mixed: &Buffer, out: &Buffer) {
    ///     let _ = h.moe_combine(dn, bias, ids_wts, mixed, out, 1, 4);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for short buffers or invalid shape; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident expert ids indexing `bias`.
    pub unsafe fn moe_combine(
        &self,
        dn: &Buffer,
        bias: &Buffer,
        ids_wts: &Buffer,
        mixed: &Buffer,
        out: &Buffer,
        used: usize,
        e: usize,
    ) -> Result<(), HipError> {
        int_args(&[used, e])?;
        shapes::check_4byte("moe_combine", &[("dn", dn)], product(&[used, e]))?;
        shapes::check_4byte("moe_combine", &[("bias", bias)], e)?;
        shapes::check_4byte("moe_combine", &[("ids_wts", ids_wts)], product(&[2, used]))?;
        shapes::check_4byte("moe_combine", &[("mixed", mixed), ("out", out)], e)?;
        // SAFETY: the checked buffers hold the sizes documented above; `ids_wts` holds `2 * used` 4-byte values.
        check("moe_combine", unsafe {
            ffi::strata_hip_moe_combine(
                dn.ptr.cast(),
                bias.ptr.cast(),
                ids_wts.ptr.cast(),
                ids_wts.ptr.cast::<f32>().add(used),
                mixed.ptr.cast(),
                out.ptr.cast(),
                used as i32,
                e as i32,
                self.stream,
            )
        })
    }

    /// The query of `rows` consecutive `deepseek2` tokens (positions `pos..pos + rows`) for the MLA attention, fast mode only: `q` is
    /// `[row][head][nope | rope]`; `qn` gets the nope parts (`[row][head][nope]`) and `qpe` the rope parts rotated with the CPU's interleaved
    /// pairing (`[row][head][rope]`).
    ///
    /// # Errors
    /// [`HipError::Hip`] when the rotation table cannot be made or a launch fails.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_q(
        &self,
        q: &Buffer,
        qn: &Buffer,
        qpe: &Buffer,
        n_head: usize,
        nope: usize,
        rp: usize,
        (pos, rows): (usize, usize),
        theta_scale: f32,
    ) -> Result<(), HipError> {
        int_args(&[n_head, nope, rp, pos, rows])?;
        let width = nope.saturating_add(rp);
        shapes::check_4byte("mla_q", &[("q", q)], product(&[rows, n_head, width]))?;
        shapes::check_4byte("mla_q", &[("qn", qn)], product(&[rows, n_head, nope]))?;
        shapes::check_4byte("mla_q", &[("qpe", qpe)], product(&[rows, n_head, rp]))?;
        let rc = self.rope_cfg(rp, pos, rows, theta_scale)?;
        // SAFETY: the checked buffers hold `rows * n_head * (nope + rp)`, `rows * n_head * nope` and `rows * n_head * rp`.
        check("mla_q", unsafe {
            ffi::strata_hip_mla_q(
                q.ptr.cast(),
                qn.ptr.cast(),
                qpe.ptr.cast(),
                n_head as i32,
                nope as i32,
                rp as i32,
                rows as i32,
                &rc,
                self.stream,
            )
        })
    }

    /// Writes the latent cache cells of `rows` tokens at positions `base..base + rows`: the weighted RMS norm of the latent part of each raw
    /// `kv` row (`[row][kl + rp]`) and its rope key rotated with the CPU's interleaved pairing, fast mode only.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a cache too small; [`HipError::Hip`] when the table cannot be made or a launch fails.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_cache_rows(
        &self,
        kv: &Buffer,
        norm_w: &Buffer,
        kc: &Buffer,
        (kl, rp): (usize, usize),
        eps: f32,
        (base, rows): (usize, usize),
        theta_scale: f32,
    ) -> Result<(), HipError> {
        int_args(&[base, kl, rp, rows])?;
        if rows == 0 || kl == 0 || rp == 0 {
            return Err(HipError::Invalid(format!(
                "MLA cache rows need positive rows, kl and rp, not {rows}, {kl}, {rp}"
            )));
        }
        let raw = kl
            .checked_add(rp)
            .filter(|&raw| raw <= i32::MAX as usize)
            .ok_or_else(|| HipError::Invalid("MLA cache width kl + rp overflows an int".into()))?;
        if kv.bytes < product(&[rows, raw, 4]) || !f32_fits(0, kl, norm_w.bytes) {
            return Err(HipError::Invalid(
                "the MLA cache write needs a cache, inputs and norm weights that hold their ranges"
                    .into(),
            ));
        }
        crate::kvfmt::check_kv_cells_at("mla_cache_rows kc", kc, base, rows, 1, raw)?;
        let rc = self.rope_cfg(rp, base, rows, theta_scale)?;
        let w = raw;
        let mut stage = self
            .mla_stage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // a packed cache: the rows are made in f32 staging cells (cell 0 ..) and packed into the cache
        #[allow(
            clippy::expect_used,
            reason = "the staging buffer was allocated just above (ADR 0040)"
        )]
        let (dst, dst_base) = if kc.packed {
            if stage.as_ref().is_none_or(|b| b.bytes < rows * w * 4) {
                *stage = Some(self.alloc(rows * w * 4)?);
            }
            (stage.as_ref().expect("staging buffer"), 0)
        } else {
            (kc, base)
        };
        // SAFETY: the sizes are checked above (and the staging buffer holds `rows` cells).
        check("mla_cache_rows", unsafe {
            ffi::strata_hip_mla_cache_rows(
                kv.ptr.cast(),
                norm_w.ptr.cast(),
                dst.ptr.cast(),
                dst_base as i32,
                kl as i32,
                rp as i32,
                eps,
                rows as i32,
                &rc,
                self.stream,
            )
        })?;
        if kc.packed {
            self.kv_pack_rows(dst, kc, w, base, rows)?;
        }
        Ok(())
    }

    /// Packs `rows` f32 rows of `w` values from `src` into the cells `pos0 ..` of the packed cache `kc` (the CPU's `KvStore::push`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a plain f32 cache or a cache that does not hold the cells.
    pub fn kv_pack_rows(
        &self,
        src: &Buffer,
        kc: &Buffer,
        w: usize,
        pos0: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        int_args(&[w, pos0, rows])?;
        if !kc.packed || src.bytes < product(&[rows, w, 4]) {
            return Err(HipError::Invalid(
                "kv_pack_rows needs a packed cache that holds the cells".into(),
            ));
        }
        crate::kvfmt::check_kv_cells_at("kv_pack_rows kc", kc, pos0, rows, 1, w)?;
        // SAFETY: the sizes are checked above.
        check("kv_pack_rows", unsafe {
            ffi::strata_hip_kv_pack_rows(
                src.ptr.cast(),
                kc.ptr.cast(),
                kc.scale_ptr(),
                w as i32,
                pos0 as i32,
                rows as i32,
                kc.read_mode(),
                self.stream,
            )
        })
    }

    /// The MLA attention of `rows` consecutive tokens over the latent cache `kc` (`[cell][kl + rp]`, f32 or packed), fast mode only, with the cells
    /// split across blocks (a local softmax per 128-cell chunk, then a merge): row `r` attends to the first `n0 + r` cells; `qa` is
    /// `[row][head][kl]`, `qpe` `[row][head][rp]`, `lat` gets `[row][head][kl]`, `part` is scratch of [`Self::mla_part_floats`] values.
    ///
    /// # Safety
    /// In every call that passes the host's buffer and shape checks, when `cells` is `Some`, its device-resident i32
    /// list must contain `n0 + rows - 1` valid cell indices into `kc` (`0 <= cell < cells_in_cache`), and the cache
    /// must hold every referenced cell (main rows and packed scale rows). A list from [`Self::qsa_select`] over the
    /// same cache satisfies this. The host checks the `cells` buffer length, the first `n0 + rows - 1` cells' main and
    /// packed scale ranges in `kc`, and all scratch; it refuses a short buffer or bad shape before launching and cannot
    /// read the device entries on the host, so cell indices and any cells beyond that prefix remain the caller's
    /// contract.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, qa: &Buffer, qpe: &Buffer, kc: &Buffer, part: &Buffer, lat: &Buffer, cells: &Buffer) {
    ///     let _ = h.mla_attention_split(qa, qpe, kc, (1, 1), 1, (4, 2), part, lat, 1.0, Some(cells));
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for `n0 == 0`, `rows == 0`, width over 1088, scratch that is too small, or a KV cache
    /// (main rows or packed scales) too short for the last row's `n0 + rows - 1` cells.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the optional device-resident cell list.
    pub unsafe fn mla_attention_split(
        &self,
        qa: &Buffer,
        qpe: &Buffer,
        kc: &Buffer,
        (n0, rows): (usize, usize),
        n_head: usize,
        (kl, rp): (usize, usize),
        part: &Buffer,
        lat: &Buffer,
        scale: f32,
        cells: Option<&Buffer>,
    ) -> Result<(), HipError> {
        int_args(&[n0, rows, n_head, kl, rp])?;
        let width = kl.saturating_add(rp);
        if let Some(c) = cells {
            shapes::check_4byte(
                "mla_attention_split",
                &[("cells", c)],
                n0.saturating_add(rows.saturating_sub(1)),
            )?;
        }
        shapes::check_4byte(
            "mla_attention_split",
            &[("qa", qa)],
            product(&[rows, n_head, kl]),
        )?;
        shapes::check_4byte(
            "mla_attention_split",
            &[("qpe", qpe)],
            product(&[rows, n_head, rp]),
        )?;
        if n0 == 0 || rows == 0 || width > 1088 {
            return Err(HipError::Invalid(
                "the MLA attention needs positive n0/rows and width up to 1088".into(),
            ));
        }
        let Some(widest) = shapes::last_position(n0, rows, 1) else {
            return Err(HipError::Invalid(
                "the MLA attention's last row cell count overflows an int".into(),
            ));
        };
        crate::kvfmt::check_kv_cells("mla_attention_split kc", kc, widest, 1, width)?;
        if part.bytes < product(&[Self::mla_part_floats(widest, rows, n_head, kl), 4])
            || lat.bytes < product(&[rows, n_head, kl, 4])
        {
            return Err(HipError::Invalid(
                "the MLA attention needs f32 cache and big enough scratch".into(),
            ));
        }
        // SAFETY: the sizes are checked above.
        check("mla_attention_split", unsafe {
            ffi::strata_hip_mla_attention_split(
                qa.ptr.cast(),
                qpe.ptr.cast(),
                kc.ptr.cast(),
                n0 as i32,
                n_head as i32,
                kl as i32,
                rp as i32,
                part.ptr.cast(),
                lat.ptr.cast(),
                scale,
                rows as i32,
                kc.read_mode(),
                kc.scale_ptr(),
                cells.map_or(std::ptr::null(), |c| c.ptr.cast_const().cast()),
                self.stream,
            )
        })
    }

    /// `out = LayerNorm(x) * w + b` of one row of `n` values (eps `eps`).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn layer_norm_bias(
        &self,
        x: &Buffer,
        w: &Buffer,
        b: &Buffer,
        n: usize,
        eps: f32,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte(
            "layer_norm_bias",
            &[("x", x), ("weight", w), ("bias", b), ("out", out)],
            n,
        )?;
        // SAFETY: all four checked buffers hold `n` values.
        check("layer_norm_bias", unsafe {
            ffi::strata_hip_layer_norm_bias(
                x.ptr.cast(),
                w.ptr.cast(),
                b.ptr.cast(),
                n as i32,
                eps,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The V3.2 indexer's selection for one token: scores the `n` cached indexer keys `ik` (`[cell][hd]`) against the rotated query heads
    /// `iq` (`[head][hd]`) with the head weights `wts` (times `scale`) and writes the `k` best positions, ascending, to `cells` (`k <= n`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for sizes out of range; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_select(
        &self,
        (iq, ik, wts): (&Buffer, &Buffer, &Buffer),
        (n, n_head, hd): (usize, usize, usize),
        scale: f32,
        k: usize,
        scores: &Buffer,
        cells: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n, n_head, hd, k])?;
        if n == 0
            || n_head == 0
            || hd == 0
            || !hd.is_multiple_of(4)
            || k == 0
            || k > n
            || !f32_fits(0, n, scores.bytes)
            || !f32_fits(0, k, cells.bytes)
            || ik.bytes < product(&[n, hd, 4])
            || iq.bytes < product(&[n_head, hd, 4])
            || !f32_fits(0, n_head, wts.bytes)
        {
            return Err(HipError::Invalid("idx_select sizes".into()));
        }
        // SAFETY: the sizes are checked above.
        check("idx_select", unsafe {
            ffi::strata_hip_idx_select(
                iq.ptr.cast(),
                ik.ptr.cast(),
                wts.ptr.cast(),
                n as i32,
                n_head as i32,
                hd as i32,
                scale,
                k as i32,
                scores.ptr.cast(),
                cells.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The scratch values [`Self::mla_attention_split`] needs for `rows` rows whose longest attends to `n_max` cells.
    #[must_use]
    pub fn mla_part_floats(n_max: usize, rows: usize, n_head: usize, kl: usize) -> usize {
        product(&[rows, n_head, n_max.div_ceil(128), kl.saturating_add(2)])
    }

    /// Whether the grouped expert launch ([`Self::mmvq_grouped`]) has a kernel for `kind`.
    #[must_use]
    pub fn grouped_supported(kind: GgmlType) -> bool {
        // SAFETY: a pure capability query.
        unsafe { ffi::strata_hip_grouped_supported(kind.id() as i32) != 0 }
    }

    /// The most tiles [`Self::group_build`] can make for `n_pairs` pairs over `experts` experts (the grid height of the
    /// grouped launch). Returns 0 outside the kernel's `1..=65536` pairs / `1..=512` experts range.
    #[must_use]
    pub fn group_max_tiles(n_pairs: usize, experts: usize) -> usize {
        let Ok(n_pairs) = i32::try_from(n_pairs) else {
            return 0;
        };
        let Ok(experts) = i32::try_from(experts) else {
            return 0;
        };
        // SAFETY: a pure arithmetic query with both arguments representable by the C ABI.
        unsafe { ffi::strata_hip_group_max_tiles(n_pairs, experts) as usize }
    }

    /// The bytes of the tile table [`Self::group_build`] writes for `max_tiles` tiles (3 i32 each).
    #[must_use]
    pub fn group_tile_bytes(max_tiles: usize) -> usize {
        product(&[max_tiles, 12])
    }

    /// Sorts the `n_pairs` pair ids by expert (`ids[pair]` is the pair's expert; an id outside `0..experts` is skipped) into `perm` (i32,
    /// `n_pairs`), stably, and cuts the runs into tiles of at most 16 pairs in `tiles` (3 i32 each, [`Self::group_tile_bytes`] of [`Self::group_max_tiles`]); `n_tiles` (one i32) gets the count.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for `n_pairs` outside `1..=65536`, `experts` outside `1..=512`, a zero computed tile
    /// capacity, or `ids`/`perm`/`tiles`/`n_tiles` too small.
    #[allow(clippy::too_many_arguments)]
    pub fn group_build(
        &self,
        ids: &Buffer,
        n_pairs: usize,
        experts: usize,
        perm: &Buffer,
        tiles: &Buffer,
        n_tiles: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n_pairs, experts])?;
        if !(1..=65536).contains(&n_pairs) || !(1..=512).contains(&experts) {
            return Err(HipError::Invalid(format!(
                "group_build needs 1..=65536 pairs and 1..=512 experts, not {n_pairs} and {experts}"
            )));
        }
        let max = Self::group_max_tiles(n_pairs, experts);
        if max == 0 {
            return Err(HipError::Invalid(
                "group_build tile capacity is zero for the requested shape".into(),
            ));
        }
        if !f32_fits(0, n_pairs, ids.bytes)
            || !f32_fits(0, n_pairs, perm.bytes)
            || tiles.bytes < Self::group_tile_bytes(max)
            || n_tiles.bytes < 4
        {
            return Err(HipError::Invalid(
                "group_build ids or scratch too small".into(),
            ));
        }
        // SAFETY: the sizes are checked above; `ids` holds `n_pairs` i32 entries (the kernel bounds-checks every id against
        // `experts` and skips an id outside 0..experts before writing any tile or permutation entry).
        check("group_build", unsafe {
            ffi::strata_hip_group_build(
                ids.ptr.cast(),
                n_pairs as i32,
                experts as i32,
                perm.ptr.cast(),
                tiles.ptr.cast(),
                n_tiles.ptr.cast(),
                self.stream,
            )
        })
    }

    /// Bytes of the Q8_1 rows of `ncols` rows of `n_in` values (any row count; `n_in` a multiple of 32).
    #[must_use]
    pub fn q8_1_rows_bytes(n_in: usize, ncols: usize) -> usize {
        Self::q8_1_bytes(product(&[n_in, ncols]), 1)
    }

    /// Quantises `ncols` rows of `n_in` f32 values to Q8_1 into `scratch` ([`Self::q8_1_rows_bytes`]).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for scratch that is too small.
    pub fn quantize_q8_1(
        &self,
        x: &Buffer,
        scratch: &Buffer,
        n_in: usize,
        ncols: usize,
    ) -> Result<(), HipError> {
        if scratch.bytes < Self::q8_1_rows_bytes(n_in, ncols)
            || x.bytes < product(&[n_in, ncols, 4])
        {
            return Err(HipError::Invalid("quantize_q8_1 scratch too small".into()));
        }
        // SAFETY: the sizes are checked above.
        check("quantize_q8_1", unsafe {
            ffi::strata_hip_quantize_q8_1(
                x.ptr.cast(),
                scratch.ptr,
                n_in as i32,
                ncols as i32,
                self.stream,
            )
        })
    }

    /// The grouped expert matvec of a prompt chunk (fast mode): every tile of [`Self::group_build`] multiplies its expert's matrix
    /// (`n_out` rows of `n_in` values of `kind`, `per_expert` bytes apart in `weights`) by the Q8_1 activation rows of its pairs (pair `p`
    /// reads row `p / x_div`), `y[p * n_out + row]`. `max_tiles` is the grid height ([`Self::group_max_tiles`]).
    ///
    /// # Safety
    /// In every call that passes the host's shape and buffer checks, `tiles` and `n_tiles` must be the tile table
    /// written by [`Self::group_build`] on this stream for the same ids, with `max_tiles >= *n_tiles`; every `perm[p]`
    /// it wrote is a valid pair index into the activation rows `x_q8_1`, and `x_q8_1` holds every row `p / x_div` it
    /// names; `y` has room for every pair row, and `perm` has the `n_pairs` i32 entries `group_build` wrote. A zero tile
    /// count (`*n_tiles == 0`, an empty table that reads no tile or perm entry) is also accepted. Each tile's `expert`
    /// must be a valid expert of `weights` (or of `table` when given, whose entries point to live expert bytes of this
    /// matrix's shape), and the selected expert rows must fit `per_expert` and the pointed-to allocation.
    ///
    /// Host-checkable checks only cover: kind support and matrix geometry; `max_tiles > 0`, `x_div > 0` and
    /// `need.weights <= per_expert <= weights.bytes`; at least one Q8_1 row in `x_q8_1`; at least one output row (for
    /// `n_out`) in `y`; at least 4 bytes in `perm` and `n_tiles`, and `group_tile_bytes(max_tiles)` in `tiles`. The
    /// actual pair count lives in the device tile/perm tables and is not a parameter, so full multi-row `x_q8_1`/`y`
    /// ranges, the actual `perm` length (`n_pairs`), tile/perm contents, `*n_tiles <= max_tiles`, and the optional
    /// pointer table's length/content (and pointed-to expert allocations when `table` is given) are the unsafe caller's
    /// contract; the host cannot check them without a synchronisation or a hot-path download.
    ///
    /// ```compile_fail
    /// use strata_gguf::GgmlType;
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, w: &Buffer, x: &Buffer, y: &Buffer, p: &Buffer, t: &Buffer, n: &Buffer) {
    ///     let _ = h.mmvq_grouped(GgmlType::Q4K, w, 144, x, 1, y, (256, 1), (p, t, n), 1, None);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a kind without a grouped kernel, bad shape or a host-checkable minimum buffer too
    /// short; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident tile, permutation and pointer tables.
    pub unsafe fn mmvq_grouped(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        per_expert: usize,
        x_q8_1: &Buffer,
        x_div: usize,
        y: &Buffer,
        (n_in, n_out): (usize, usize),
        (perm, tiles, n_tiles): (&Buffer, &Buffer, &Buffer),
        max_tiles: usize,
        table: Option<&Buffer>,
    ) -> Result<(), HipError> {
        int_args(&[x_div, n_in, n_out, max_tiles])?;
        if !Self::grouped_supported(kind) {
            return Err(HipError::Invalid(format!(
                "{} has no grouped expert kernel",
                kind.name()
            )));
        }
        let need = shapes::matvec_need(kind, n_in, n_out, 1)?;
        if max_tiles == 0
            || x_div == 0
            || need.weights > per_expert
            || per_expert > weights.bytes
            || shapes::q8_1_aligned(n_in, 1).is_none_or(|need| x_q8_1.bytes < need)
            || !f32_fits(0, n_out, y.bytes)
            || perm.bytes < 4
            || tiles.bytes < Self::group_tile_bytes(max_tiles)
            || n_tiles.bytes < 4
        {
            return Err(HipError::Invalid(format!(
                "grouped matvec ({n_out} x {n_in}) buffers too small or bad shape"
            )));
        }
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the caller's contract covers the device-resident tile/perm/pointer contents; the checks above prove the
        // explicit buffer ranges and one-expert stride fit. `group_build` wrote `perm`/`tiles`/`n_tiles` on this stream.
        check("mmvq_grouped", unsafe {
            ffi::strata_hip_mmvq_grouped(
                kind.id() as i32,
                weights.ptr,
                table.map_or(std::ptr::null(), |t| t.ptr.cast()),
                per_expert,
                x_q8_1.ptr,
                x_div as i32,
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                perm.ptr.cast(),
                tiles.ptr,
                n_tiles.ptr.cast(),
                max_tiles as i32,
                self.stream,
            )
        })
    }

    /// One Kimi Delta Attention step of `bailingmoe3` (ADR 0035): `conv_out` is the convolved `[q | k | v]` (`3 * di`), `g_raw` the decay
    /// projection (`di`), `beta_raw` the step projection (`n_head`); `state` is `[head][dk][dk]` (updated in place); `out` gets `di` values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a head width over 256 or inconsistent sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn kda_step(
        &self,
        conv_out: &Buffer,
        g_raw: &Buffer,
        (dt_b, a): (&Buffer, &Buffer),
        beta_raw: &Buffer,
        state: &Buffer,
        out: &Buffer,
        (n_head, dk): (usize, usize),
        bound: f32,
        eps: f32,
    ) -> Result<(), HipError> {
        int_args(&[n_head, dk])?;
        let di = product(&[n_head, dk]);
        int_args(&[di])?;
        if n_head == 0
            || dk == 0
            || dk > 256
            || conv_out.bytes < product(&[3, di, 4])
            || state.bytes < product(&[n_head, dk, dk, 4])
            || !f32_fits(0, di, out.bytes)
            || !f32_fits(0, di, g_raw.bytes)
            || !f32_fits(0, di, dt_b.bytes)
            || !f32_fits(0, n_head, a.bytes)
            || !f32_fits(0, n_head, beta_raw.bytes)
        {
            return Err(HipError::Invalid(
                "the KDA step needs a head width up to 256 and big enough buffers".into(),
            ));
        }
        // SAFETY: the sizes are checked above.
        check("kda_step", unsafe {
            ffi::strata_hip_kda_step(
                conv_out.ptr.cast(),
                g_raw.ptr.cast(),
                dt_b.ptr.cast(),
                a.ptr.cast(),
                beta_raw.ptr.cast(),
                state.ptr.cast(),
                out.ptr.cast(),
                n_head as i32,
                di as i32,
                dk as i32,
                bound,
                eps,
                self.stream,
            )
        })
    }

    /// The KDA output: a per-head weighted RMS norm (`o_norm`, `dk` weights) times `sigmoid(og)`, `n_head * dk` values.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn kda_out(
        &self,
        out: &Buffer,
        o_norm: &Buffer,
        og: &Buffer,
        normed: &Buffer,
        (n_head, dk): (usize, usize),
        eps: f32,
    ) -> Result<(), HipError> {
        int_args(&[n_head, dk])?;
        if n_head == 0 || dk == 0 {
            return Err(HipError::Invalid(format!(
                "KDA output needs positive heads and width, not {n_head} x {dk}"
            )));
        }
        shapes::check_4byte(
            "kda_out",
            &[("out", out), ("og", og), ("normed", normed)],
            product(&[n_head, dk]),
        )?;
        shapes::check_4byte("kda_out", &[("o_norm", o_norm)], dk)?;
        // SAFETY: the checked buffers hold `n_head * dk` values (`o_norm` `dk`).
        check("kda_out", unsafe {
            ffi::strata_hip_kda_out(
                out.ptr.cast(),
                o_norm.ptr.cast(),
                og.ptr.cast(),
                normed.ptr.cast(),
                n_head as i32,
                dk as i32,
                eps,
                self.stream,
            )
        })
    }

    /// `att[(r * n_head + h) * vd + d] *= sigmoid(gl[r * n_head + h])` for `rows` rows of `n_head` heads of `vd` values (the MLA output gate of
    /// `bailingmoe3`).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn head_sigmoid_gate(
        &self,
        att: &Buffer,
        gl: &Buffer,
        (n_head, vd): (usize, usize),
        rows: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_head, vd, rows])?;
        shapes::check_4byte(
            "head_sigmoid_gate",
            &[("att", att)],
            product(&[rows, n_head, vd]),
        )?;
        shapes::check_4byte(
            "head_sigmoid_gate",
            &[("gate", gl)],
            product(&[rows, n_head]),
        )?;
        // SAFETY: the checked buffers hold `rows * n_head * vd` values and `rows * n_head` gates.
        check("head_sigmoid_gate", unsafe {
            ffi::strata_hip_head_sigmoid_gate(
                att.ptr.cast(),
                gl.ptr.cast(),
                n_head as i32,
                vd as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// The Mamba2 convolution of one token (ADR 0035): `zxbcdt` is the input projection `[z (di) | xBC (cd) | dt]`; the causal depthwise
    /// convolution over `state` (`[kernel - 1][cd]`, slid in place) and the new `xBC`, the optional bias and SiLU go to `conv_out` (`cd`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a kernel under two taps or buffers that are too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_conv(
        &self,
        zxbcdt: &Buffer,
        conv_w: &Buffer,
        conv_b: Option<&Buffer>,
        state: &Buffer,
        conv_out: &Buffer,
        di: usize,
        cd: usize,
        kernel: usize,
    ) -> Result<(), HipError> {
        int_args(&[di, cd, kernel])?;
        if kernel < 2
            || !f32_fits(di, cd, zxbcdt.bytes)
            || conv_w.bytes < product(&[cd, kernel, 4])
            || conv_b.is_some_and(|b| !f32_fits(0, cd, b.bytes))
            || state.bytes < product(&[kernel - 1, cd, 4])
            || !f32_fits(0, cd, conv_out.bytes)
        {
            return Err(HipError::Invalid("mamba2 conv scratch too small".into()));
        }
        // SAFETY: the sizes are checked above.
        check("mamba2_conv", unsafe {
            ffi::strata_hip_mamba2_conv(
                zxbcdt.ptr.cast(),
                conv_w.ptr.cast(),
                conv_b.map_or(std::ptr::null(), |b| b.ptr.cast()),
                state.ptr.cast(),
                conv_out.ptr.cast(),
                di as i32,
                cd as i32,
                kernel as i32,
                self.stream,
            )
        })
    }

    /// The Mamba2 selective state update of one token (ADR 0035): the step sizes `dt` sit after `z` and `xBC` in `zxbcdt`; `conv_out` holds the
    /// convolved `[x (di) | B (ng * ds) | C (ng * ds)]`; `s` is the `[di][ds]` state (updated in place); `y` gets `silu(z) * (scan + x * D)`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for inconsistent head/group counts, overflowing dimensions, or buffers smaller than
    /// the Mamba2 projection, convolution, state, or output shapes; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba2_scan(
        &self,
        zxbcdt: &Buffer,
        conv_out: &Buffer,
        (dt_b, a, dd): (&Buffer, &Buffer, &Buffer),
        s: &Buffer,
        y: &Buffer,
        (di, cd, ds): (usize, usize, usize),
        (nh, ng): (usize, usize),
    ) -> Result<(), HipError> {
        int_args(&[di, cd, ds, nh, ng])?;
        if di == 0
            || cd == 0
            || ds == 0
            || nh == 0
            || ng == 0
            || !di.is_multiple_of(nh)
            || !nh.is_multiple_of(ng)
        {
            return Err(HipError::Invalid("mamba2 head and group counts".into()));
        }
        let state_cells = product(&[di, ds]);
        // `zxbcdt` is `z (di) | xBC (cd) | dt (nh)`: the projection width is a sum, not `di * cd`.
        let ok = f32_fits(0, di.saturating_add(cd).saturating_add(nh), zxbcdt.bytes)
            && f32_fits(0, di.saturating_add(product(&[2, ng, ds])), conv_out.bytes)
            && f32_fits(0, nh, dt_b.bytes)
            && f32_fits(0, nh, a.bytes)
            && f32_fits(0, nh, dd.bytes)
            && f32_fits(0, state_cells, s.bytes)
            && f32_fits(0, di, y.bytes);
        if !ok {
            return Err(HipError::Invalid(
                "mamba2 scan buffers are smaller than the shapes".into(),
            ));
        }
        // SAFETY: the buffers hold the shapes checked above.
        check("mamba2_scan", unsafe {
            ffi::strata_hip_mamba2_scan(
                zxbcdt.ptr.cast(),
                conv_out.ptr.cast(),
                dt_b.ptr.cast(),
                a.ptr.cast(),
                dd.ptr.cast(),
                s.ptr.cast(),
                y.ptr.cast(),
                di as i32,
                cd as i32,
                ds as i32,
                nh as i32,
                ng as i32,
                self.stream,
            )
        })
    }

    /// The grouped RMS norm of `ng` groups of `gw` values: `out = y * rsqrt(mean(y^2) + eps) * w` per group.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short `y`, `w`, or `out` buffers;
    /// [`HipError::Hip`] on a launch failure.
    pub fn group_rms_norm(
        &self,
        y: &Buffer,
        w: &Buffer,
        out: &Buffer,
        gw: usize,
        ng: usize,
        eps: f32,
    ) -> Result<(), HipError> {
        int_args(&[gw, ng])?;
        shapes::check_4byte(
            "group_rms_norm",
            &[("y", y), ("weight", w), ("out", out)],
            product(&[gw, ng]),
        )?;
        // SAFETY: the checked buffers hold `gw * ng` values.
        check("group_rms_norm", unsafe {
            ffi::strata_hip_group_rms_norm(
                y.ptr.cast(),
                w.ptr.cast(),
                out.ptr.cast(),
                gw as i32,
                ng as i32,
                eps,
                self.stream,
            )
        })
    }

    /// `g[i] = gelu(g[i]) * u[i]` over `n` values with `gemma4`'s GELU (ggml's, with the binary16 rounding of its table).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn gelu_mul(&self, g: &Buffer, u: &Buffer, n: usize) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("gelu_mul", &[("gate", g), ("up", u)], n)?;
        // SAFETY: both checked buffers hold `n` values.
        check("gelu_mul", unsafe {
            ffi::strata_hip_gelu_mul(g.ptr.cast(), u.ptr.cast(), n as i32, self.stream)
        })
    }

    /// The fused expert products `gu[slot][gate (ff) | up (ff)]` into `out[slot][ff] = gelu(gate) * up` for `used` slots.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn gelu_mul_fused(
        &self,
        gu: &Buffer,
        out: &Buffer,
        ff: usize,
        used: usize,
    ) -> Result<(), HipError> {
        int_args(&[ff, used])?;
        shapes::check_4byte("gelu_mul_fused", &[("gu", gu)], product(&[used, 2, ff]))?;
        shapes::check_4byte("gelu_mul_fused", &[("out", out)], product(&[used, ff]))?;
        // SAFETY: the checked buffers hold `used * 2 * ff` and `used * ff` values.
        check("gelu_mul_fused", unsafe {
            ffi::strata_hip_gelu_mul_fused(
                gu.ptr.cast(),
                out.ptr.cast(),
                ff as i32,
                used as i32,
                self.stream,
            )
        })
    }

    /// NEOX rope of one token row of `n_head` heads of `hd` values from a (cos, sin) table of `n_rot / 2` pairs (`tab`, `n_rot` f32).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn rope_neox_tab(
        &self,
        x: &Buffer,
        out: &Buffer,
        (n_head, hd, n_rot): (usize, usize, usize),
        tab: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n_head, hd, n_rot])?;
        shapes::check_4byte(
            "rope_neox_tab",
            &[("input", x), ("output", out)],
            product(&[n_head, hd]),
        )?;
        shapes::check_4byte("rope_neox_tab", &[("table", tab)], n_rot)?;
        // SAFETY: the checked buffers hold `n_head * hd` values and `n_rot` table values.
        check("rope_neox_tab", unsafe {
            ffi::strata_hip_rope_neox_tab(
                x.ptr.cast(),
                out.ptr.cast(),
                n_head as i32,
                hd as i32,
                n_rot as i32,
                tab.ptr.cast(),
                self.stream,
            )
        })
    }

    /// `wts[s] *= scale[ids[s]]` for `used` slots (`gemma4`'s per-expert factor on the down projection).
    ///
    /// # Safety
    /// In every call that passes the host's buffer and shape checks, every device-resident id `ids[s]` (`s < used`) must
    /// be a non-negative expert index inside the `scale` table (`0 <= id < scale.bytes / 4`; `scale` holds one f32 per
    /// expert). The host checks the `wts`/`ids` buffer lengths and that `scale` is nonempty, and refuses a bad shape or
    /// short buffer before launching; a router over the same expert count as `scale` satisfies the id range.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, wts: &Buffer, ids: &Buffer, scale: &Buffer) {
    ///     let _ = h.scale_wts_by_expert(wts, ids, scale, 1);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for short buffers; [`HipError::Hip`] on a launch failure.
    // SAFETY: the caller's contract above covers the device-resident ids indexing `scale`.
    pub unsafe fn scale_wts_by_expert(
        &self,
        wts: &Buffer,
        ids: &Buffer,
        scale: &Buffer,
        used: usize,
    ) -> Result<(), HipError> {
        int_args(&[used])?;
        shapes::check_4byte(
            "scale_wts_by_expert",
            &[("weights", wts), ("ids", ids)],
            used,
        )?;
        shapes::check_4byte("scale_wts_by_expert", &[("scale", scale)], 1)?;
        // SAFETY: the checked buffers hold `used` weights/ids and at least one scale entry; the expert ids are the
        // device producer's contract for the scale table's length.
        check("scale_wts", unsafe {
            ffi::strata_hip_scale_wts(
                wts.ptr.cast(),
                ids.ptr.cast(),
                scale.ptr.cast(),
                used as i32,
                self.stream,
            )
        })
    }

    /// `x[i] *= scale` over `n` values.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn scale_all(&self, x: &Buffer, scale: f32, n: usize) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("scale_all", &[("x", x)], n)?;
        // SAFETY: `x` holds `n` values.
        check("scale_all", unsafe {
            ffi::strata_hip_scale_all(x.ptr.cast(), scale, n as i32, self.stream)
        })
    }

    /// `x = max(x, 0)^2` over `n` values (the `nemotron_h` activation).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn relu_sq(&self, x: &Buffer, n: usize) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("relu_sq", &[("x", x)], n)?;
        // SAFETY: `x` holds `n` values.
        check("relu_sq", unsafe {
            ffi::strata_hip_relu_sq(x.ptr.cast(), n as i32, self.stream)
        })
    }

    /// The `lfm2moe` short convolution of one token: `bcx` is the in-projection `[b | c | x]` (`3 * e`), `state` the window of the last `l - 1`
    /// values of `b * x` per channel (`[k][e]`, updated in place), `conv_w` `l` taps per channel; `y` gets `e` values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a window under two taps or buffers that are too small; [`HipError::Hip`] on a launch failure.
    pub fn lfm2_conv(
        &self,
        bcx: &Buffer,
        conv_w: &Buffer,
        state: &Buffer,
        y: &Buffer,
        e: usize,
        l: usize,
    ) -> Result<(), HipError> {
        int_args(&[e, l])?;
        if l < 2
            || bcx.bytes < product(&[3, e, 4])
            || conv_w.bytes < product(&[e, l, 4])
            || state.bytes < product(&[l - 1, e, 4])
            || !f32_fits(0, e, y.bytes)
        {
            return Err(HipError::Invalid("lfm2 conv scratch too small".into()));
        }
        // SAFETY: the sizes are checked above.
        check("lfm2_conv", unsafe {
            ffi::strata_hip_lfm2_conv(
                bcx.ptr.cast(),
                conv_w.ptr.cast(),
                state.ptr.cast(),
                y.ptr.cast(),
                e as i32,
                l as i32,
                self.stream,
            )
        })
    }

    /// The `deepseek2` router for `rows` token rows, fast mode only (the engine's `route_from_logits`): sigmoid or softmax gating over the
    /// `n` logits, the selection bias added for the choice only, the group filter when `groups > 1`, the top `k` by selection score (lower
    /// index on ties), their unbiased probabilities as weights, normalised (floored) when `norm` and scaled when `scale` is not 0 or 1.
    /// `ids` and `wts` hold `rows * k` values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for `n` over 512 or `k` outside `1..=n`.
    #[allow(clippy::too_many_arguments)]
    pub fn route_ds2(
        &self,
        logits: &Buffer,
        bias: Option<&Buffer>,
        n: usize,
        k: usize,
        sigmoid: bool,
        (groups, group_used): (usize, usize),
        norm: bool,
        scale: f32,
        ids: &Buffer,
        wts: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        int_args(&[n, k, groups, group_used, rows])?;
        if n == 0 || n > 512 || k == 0 || k > n || groups > 64 {
            return Err(HipError::Invalid(format!(
                "router of {n} experts, top-{k}, {groups} groups out of range"
            )));
        }
        shapes::check_4byte("route_ds2", &[("logits", logits)], product(&[rows, n]))?;
        if let Some(b) = bias {
            shapes::check_4byte("route_ds2", &[("bias", b)], n)?;
        }
        shapes::check_4byte(
            "route_ds2",
            &[("ids", ids), ("weights", wts)],
            product(&[rows, k]),
        )?;
        // SAFETY: the checked buffers hold `rows * n` logits, `n` biases (when given) and `rows * k` ids/weights.
        check("route_ds2", unsafe {
            ffi::strata_hip_route_ds2(
                logits.ptr.cast(),
                bias.map_or(std::ptr::null(), |b| b.ptr.cast()),
                n as i32,
                k as i32,
                i32::from(sigmoid),
                groups as i32,
                group_used as i32,
                i32::from(norm),
                scale,
                ids.ptr.cast(),
                wts.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// The `gpt-oss` expert activation of every (token, slot) pair row of a prompt chunk, fast mode only: `gate` and `up` are `[pair][nff]`,
    /// pair `p` uses the expert `ids[p]` (the biases `gate_b`/`up_b` are `n_expert * nff`), `act[pair][nff]` gets `swiglu_oai`.
    ///
    /// # Safety
    /// In every call that passes the host's buffer and shape checks, every device-resident id `ids[p]` (`p < n_pairs`)
    /// must be in `0..n_expert`, where `gate_b` and `up_b` each hold `n_expert * nff` f32 values (the ids select the
    /// bias row). The host checks the gate/up/act/id buffer lengths and that the biases hold at least one expert row, and
    /// refuses a bad shape or short buffer before launching; a router over `n_expert` or a host route uploaded by the
    /// caller satisfies the id range.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, g: &Buffer, u: &Buffer, gb: &Buffer, ub: &Buffer, ids: &Buffer, act: &Buffer) {
    ///     let _ = h.swiglu_oai_pairs(g, u, gb, ub, ids, 1, 8, act);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for short buffers or bad shape; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident ids indexing the bias tables.
    pub unsafe fn swiglu_oai_pairs(
        &self,
        gate: &Buffer,
        up: &Buffer,
        gate_b: &Buffer,
        up_b: &Buffer,
        ids: &Buffer,
        n_pairs: usize,
        nff: usize,
        act: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[n_pairs, nff])?;
        shapes::check_4byte(
            "swiglu_oai_pairs",
            &[("gate", gate), ("up", up), ("act", act)],
            product(&[n_pairs, nff]),
        )?;
        shapes::check_4byte("swiglu_oai_pairs", &[("ids", ids)], n_pairs)?;
        shapes::check_4byte(
            "swiglu_oai_pairs",
            &[("gate_b", gate_b), ("up_b", up_b)],
            nff,
        )?;
        // SAFETY: the checked buffers hold `n_pairs * nff` values, `n_pairs` ids and at least one expert's biases; the
        // expert ids are the device producer's contract for the bias table's length.
        check("swiglu_oai_pairs", unsafe {
            ffi::strata_hip_swiglu_oai_pairs(
                gate.ptr.cast(),
                up.ptr.cast(),
                gate_b.ptr.cast(),
                up_b.ptr.cast(),
                ids.ptr.cast(),
                n_pairs as i32,
                nff as i32,
                act.ptr.cast(),
                self.stream,
            )
        })
    }

    /// For `rows` tokens of a `gpt-oss` prompt chunk: `out[t] = sum over the token's slots of (dn[pair] + bias[ids[pair]]) * wts[pair] +
    /// mixed[t]`, pair `t * used + slot`, `dn` `[pair][e]`.
    ///
    /// # Safety
    /// In every call that passes the host's buffer and shape checks, every device-resident id `ids[pair]` (`pair <
    /// rows * used`) must be in `0..n_expert`, where `bias` holds `n_expert * e` f32 values. The host checks the
    /// ids/wts/dn/mixed/out buffer lengths and that `bias` holds at least one expert row, and refuses a bad shape or
    /// short buffer before launching; a router over `n_expert` or a host route uploaded by the caller satisfies the id
    /// range.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, dn: &Buffer, bias: &Buffer, ids: &Buffer, wts: &Buffer, mixed: &Buffer, out: &Buffer) {
    ///     let _ = h.moe_combine_rows(dn, bias, ids, wts, mixed, out, 1, 4, 1);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for short buffers or bad shape; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident ids indexing `bias`.
    pub unsafe fn moe_combine_rows(
        &self,
        dn: &Buffer,
        bias: &Buffer,
        ids: &Buffer,
        wts: &Buffer,
        mixed: &Buffer,
        out: &Buffer,
        used: usize,
        e: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        int_args(&[used, e, rows])?;
        shapes::check_4byte("moe_combine_rows", &[("dn", dn)], product(&[rows, used, e]))?;
        shapes::check_4byte("moe_combine_rows", &[("bias", bias)], e)?;
        shapes::check_4byte(
            "moe_combine_rows",
            &[("ids", ids), ("weights", wts)],
            product(&[rows, used]),
        )?;
        shapes::check_4byte(
            "moe_combine_rows",
            &[("mixed", mixed), ("out", out)],
            product(&[rows, e]),
        )?;
        // SAFETY: the checked buffers hold `rows * used * e`, `rows * used`, `rows * e` and at least one bias row.
        check("moe_combine_rows", unsafe {
            ffi::strata_hip_moe_combine_rows(
                dn.ptr.cast(),
                bias.ptr.cast(),
                ids.ptr.cast(),
                wts.ptr.cast(),
                mixed.ptr.cast(),
                out.ptr.cast(),
                used as i32,
                e as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// The `gpt-oss` attention of `rows` token rows, fast mode only (f32 caches, the parallel float order): row `r` attends to the
    /// `n_pos0 + r` cells `0..` of `kc`/`vc` (`[cell][nkv * hd]`), the newest `n_swa` of them when `n_swa > 0`, with the softmax over the
    /// scores and the head's sink logit `sinks[h]` (which adds no value row); the scores are scaled by `attn_scale` (0: `1 / sqrt(hd)`).
    /// `scores` holds `rows * n_head * score_stride` values. `rows == 0` is a no-op that returns `Ok(())`; for `rows > 0` the
    /// caches must hold the last row's `n_pos0 + rows - 1` cells (main rows and packed scales).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a head size that is not a multiple of 4 up to 512, a short cache or scratch that is too small.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sink(
        &self,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        sinks: &Buffer,
        n_pos0: usize,
        n_head: usize,
        nkv: usize,
        hd: usize,
        scores: &Buffer,
        score_stride: usize,
        out: &Buffer,
        rows: usize,
        n_swa: usize,
        attn_scale: f32,
    ) -> Result<(), HipError> {
        int_args(&[n_pos0, n_head, nkv, hd, score_stride, rows, n_swa])?;
        if rows == 0 {
            return Ok(());
        }
        if n_head == 0
            || nkv == 0
            || hd < 4
            || !hd.is_multiple_of(4)
            || hd > 512
            || !n_head.is_multiple_of(nkv)
        {
            return Err(HipError::Invalid(
                "the sink attention needs a head size that is a multiple of 4 up to 512 and whole kv groups"
                    .into(),
            ));
        }
        shapes::check_4byte("attention_sink", &[("q", q)], product(&[rows, n_head, hd]))?;
        shapes::check_4byte("attention_sink", &[("sinks", sinks)], n_head)?;
        let score_cells = rows
            .checked_mul(n_head)
            .and_then(|n| n.checked_mul(score_stride))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("the sink attention score size overflows".into()))?;
        let out_bytes = rows
            .checked_mul(n_head)
            .and_then(|n| n.checked_mul(hd))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("the sink attention output size overflows".into()))?;
        let Some(widest) = shapes::last_position(n_pos0, rows, 1) else {
            return Err(HipError::Invalid(format!(
                "sink attention of {rows} rows from {n_pos0} cells"
            )));
        };
        crate::kvfmt::check_kv_cells("attention_sink kc", kc, widest, nkv, hd)?;
        crate::kvfmt::check_kv_cells("attention_sink vc", vc, widest, nkv, hd)?;
        if widest > score_stride || scores.bytes < score_cells || out.bytes < out_bytes {
            return Err(HipError::Invalid("attention scratch too small".into()));
        }
        let n_eff = if n_swa > 0 { widest.min(n_swa) } else { widest };
        if !kc.packed && !vc.packed && self.attn_split_ok(widest, n_eff, hd, score_stride, 384) {
            return self.attention_split(
                (q, kc, vc),
                (Some(sinks), None),
                (n_pos0, n_swa, rows),
                (n_head, nkv, hd),
                (scores, score_stride),
                out,
                attn_scale,
            );
        }
        // SAFETY: the scratch sizes are checked above; the caller's caches hold `n_pos0 + rows - 1` cells.
        check("attention_sink", unsafe {
            ffi::strata_hip_attention_sink(
                q.ptr.cast(),
                kc.ptr.cast(),
                vc.ptr.cast(),
                sinks.ptr.cast(),
                n_pos0 as i32,
                n_head as i32,
                nkv as i32,
                hd as i32,
                scores.ptr.cast(),
                score_stride as i32,
                out.ptr.cast(),
                rows as i32,
                n_swa as i32,
                attn_scale,
                kc.read_mode(),
                vc.read_mode(),
                kc.scale_ptr(),
                vc.scale_ptr(),
                self.stream,
            )
        })
    }

    /// The `gpt-oss` expert activation of every slot of one token, fast mode only (the device `expf`): `gu` holds `used * nff` gate
    /// products then `used * nff` up products, the biases `gate_b`/`up_b` (`n_expert * nff`) of the expert `ids[slot]` are added, then
    /// `swiglu_oai` (limit 7, alpha 1.702) gives `act[slot * nff + j]`.
    ///
    /// # Safety
    /// In every call that passes the host's buffer and shape checks, every device-resident id `ids[slot]` (`slot < used`)
    /// must be in `0..n_expert`, where `gate_b` and `up_b` each hold `n_expert * nff` f32 values. The host checks the
    /// gu/act/id buffer lengths and that the biases hold at least one expert row, and refuses a bad shape or short
    /// buffer before launching; a router over `n_expert` or a host route uploaded by the caller satisfies the id range.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, gu: &Buffer, gb: &Buffer, ub: &Buffer, ids: &Buffer, act: &Buffer) {
    ///     let _ = h.swiglu_oai_ids(gu, gb, ub, ids, 1, 8, act);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for short buffers or bad shape; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident ids indexing the bias tables.
    pub unsafe fn swiglu_oai_ids(
        &self,
        gu: &Buffer,
        gate_b: &Buffer,
        up_b: &Buffer,
        ids: &Buffer,
        used: usize,
        nff: usize,
        act: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[used, nff])?;
        shapes::check_4byte("swiglu_oai_ids", &[("gu", gu)], product(&[2, used, nff]))?;
        shapes::check_4byte("swiglu_oai_ids", &[("ids", ids)], used)?;
        shapes::check_4byte("swiglu_oai_ids", &[("act", act)], product(&[used, nff]))?;
        shapes::check_4byte("swiglu_oai_ids", &[("gate_b", gate_b), ("up_b", up_b)], nff)?;
        // SAFETY: the checked buffers hold `2 * used * nff`, `used` ids, `used * nff` outputs and one expert's biases; the
        // expert ids are the device producer's contract for the bias table's length.
        check("swiglu_oai_ids", unsafe {
            ffi::strata_hip_swiglu_oai_ids(
                gu.ptr.cast(),
                gate_b.ptr.cast(),
                up_b.ptr.cast(),
                ids.ptr.cast(),
                used as i32,
                nff as i32,
                act.ptr.cast(),
                self.stream,
            )
        })
    }

    /// `out += tmp * w`.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn axpy_weight(
        &self,
        out: &Buffer,
        tmp: &Buffer,
        w: f32,
        n: usize,
    ) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("axpy_weight", &[("out", out), ("tmp", tmp)], n)?;
        // SAFETY: both checked buffers hold `n` values.
        check("axpy_weight", unsafe {
            ffi::strata_hip_axpy_weight(out.ptr.cast(), tmp.ptr.cast(), w, n as i32, self.stream)
        })
    }

    /// Argmax over `n` values, lowest index on ties.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer smaller than its range; [`HipError::Hip`] on a launch failure.
    pub fn argmax(&self, x: &Buffer, n: usize, out: &Buffer) -> Result<(), HipError> {
        int_args(&[n])?;
        shapes::check_4byte("argmax", &[("input", x)], n)?;
        shapes::check_4byte("argmax", &[("output", out)], 1)?;
        // SAFETY: the checked buffers hold `n` values and at least one i32.
        check("argmax", unsafe {
            ffi::strata_hip_argmax(x.ptr.cast(), n as i32, out.ptr.cast(), self.stream)
        })
    }

    /// The longest row [`Self::logits_topk`] takes (128 parts of 2,048 values).
    pub const LOGITS_TOPK_MAX_N: usize = 128 * 2048;

    /// The `i32` scratch [`Self::logits_topk`] needs for a row of `n` values.
    #[must_use]
    pub fn logits_topk_scratch(n: usize) -> usize {
        let n = i32::try_from(n).unwrap_or(i32::MAX);
        // SAFETY: a pure size computation on an integer.
        usize::try_from(unsafe { ffi::strata_hip_logits_topk_scratch_ints(n) }).unwrap_or(0)
    }

    /// The top `k` candidates of one logits row (`x`, `n` values) in the sampler's selection order (S05-R014: larger
    /// value first, lower id on ties, NaN and -inf never candidates), and the row's first non-finite id. `out` gets
    /// `2 + 2k` `i32`: the candidate count (`min(k, candidates)`), the first non-finite id (`i32::MAX`: none), `k` ids,
    /// then `k` values as their bits.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `k` is 0 or above 64, the row is longer than 262,144 values, or a buffer is too small;
    /// [`HipError::Hip`] on a launch failure.
    pub fn logits_topk(
        &self,
        x: &Buffer,
        n: usize,
        k: usize,
        scratch: &Buffer,
        out: &Buffer,
    ) -> Result<(), HipError> {
        if k == 0 || k > 64 || n == 0 || n > Self::LOGITS_TOPK_MAX_N {
            return Err(HipError::Invalid(format!("logits top-k: n {n}, k {k}")));
        }
        if x.bytes < n * 4
            || scratch.bytes < Self::logits_topk_scratch(n) * 4
            || out.bytes < (2 + 2 * k) * 4
        {
            return Err(HipError::Invalid("logits top-k: buffers too small".into()));
        }
        // SAFETY: the checked buffers hold the row, the scratch for its parts and the `2 + 2k` outputs.
        check("logits_topk", unsafe {
            ffi::strata_hip_logits_topk(
                x.ptr.cast(),
                n as i32,
                k as i32,
                scratch.ptr.cast(),
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// [`Self::logits_topk`] and its readback (S05-R014): the row's first `k` candidates as (value, id) in the selection
    /// order, or the row's first non-finite value (id and value; the row is then read whole, once, to name it). `out` is
    /// pinned host memory: the merge kernel writes it over the bus and the host reads it after the stream syncs (the
    /// runtime's D2H copy cost 52-88 us for these few hundred bytes, more than the 1 MB pinned row it replaces).
    ///
    /// # Errors
    /// As [`Self::logits_topk`]; [`HipError::Invalid`] when `out` is not pinned host memory; [`HipError::Hip`] on a
    /// copy failure.
    pub fn logits_topk_read(
        &self,
        x: &Buffer,
        n: usize,
        k: usize,
        scratch: &Buffer,
        out: &Buffer,
    ) -> Result<LogitsTop, HipError> {
        if !out.host {
            return Err(HipError::Invalid(
                "logits top-k readback: `out` must be pinned host memory".into(),
            ));
        }
        self.logits_topk(x, n, k, scratch, out)?;
        self.sync()?;
        // SAFETY: the launch above wrote `2 + 2k` i32 into this pinned allocation (`logits_topk` checked its size) and
        // the stream is synchronised; the allocation is 4-byte aligned.
        let words = unsafe { std::slice::from_raw_parts(out.ptr.cast::<i32>(), 2 + 2 * k) };
        Ok(match decode_topk(words, k) {
            Ok(candidates) => LogitsTop {
                candidates,
                first_bad: None,
            },
            Err(index) => {
                let row = self.download_f32(x, n)?;
                let value = row.get(index).copied().unwrap_or(f32::NAN);
                LogitsTop {
                    candidates: Vec::new(),
                    first_bad: Some((index, value)),
                }
            }
        })
    }

    /// The decode FFN input's activation quantisations in one launch: Q8_0 (`q80` = scales, quants), the native Q8_1 row (`q81`)
    /// and Q8_K (`q8k` = scales, quants), whichever are given. Each output equals the one its own launch
    /// ([`Self::quantize_q8_0`], [`Self::quantize_q8_1_native`], [`Self::quantize_q8_k`]) makes, bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is not a multiple of 256, no format is asked for, or a buffer is too small;
    /// [`HipError::Hip`] on a launch failure.
    pub fn quantize_triple(
        &self,
        x: &Buffer,
        n: usize,
        q80: Option<(&Buffer, &Buffer)>,
        q81: Option<&Buffer>,
        q8k: Option<(&Buffer, &Buffer)>,
    ) -> Result<(), HipError> {
        if !f32_fits(0, n, x.bytes) {
            return Err(HipError::Invalid(format!(
                "quantize_triple({n}): the source is too small"
            )));
        }
        let flags = triple_flags(n, q80, q81, q8k)?;
        let ptr = |b: &Buffer| b.ptr;
        let none = std::ptr::null_mut::<std::os::raw::c_void>();
        // SAFETY: every destination was checked against the sizes the kernel writes for `n` values.
        check("quantize_triple", unsafe {
            ffi::strata_hip_quantize_triple(
                x.ptr.cast(),
                n as i32,
                flags,
                q80.map_or(none, |(d, _)| ptr(d)).cast(),
                q80.map_or(none, |(_, q)| ptr(q)).cast(),
                q81.map_or(none, ptr),
                q8k.map_or(none, |(d, _)| ptr(d)).cast(),
                q8k.map_or(none, |(_, q)| ptr(q)).cast(),
                self.stream,
            )
        })
    }

    /// The stream sum of one token row ([`Self::hc_sum_rows`] with one row: `h` streams of width `e` in `xn` and `gate`, into
    /// `out`) and [`Self::quantize_triple`] of its output in one launch (S19-R169). `out` and every format given equal the
    /// two launches' bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `e` is not a multiple of 256, no format is asked for, or a buffer is too small;
    /// [`HipError::Hip`] on a launch failure.
    pub fn hc_sum_quantize_triple(
        &self,
        (xn, gate): (&Buffer, &Buffer),
        (e, h): (usize, usize),
        out: &Buffer,
        q80: Option<(&Buffer, &Buffer)>,
        q81: Option<&Buffer>,
        q8k: Option<(&Buffer, &Buffer)>,
    ) -> Result<(), HipError> {
        let he = h.saturating_mul(e);
        if h == 0
            || h > 64
            || !f32_fits(0, he, xn.bytes)
            || !f32_fits(0, he, gate.bytes)
            || !f32_fits(0, e, out.bytes)
        {
            return Err(HipError::Invalid(format!(
                "hc sum+triple: {h} streams of {e} do not fit the buffers"
            )));
        }
        let flags = triple_flags(e, q80, q81, q8k)?;
        let ptr = |b: &Buffer| b.ptr;
        let none = std::ptr::null_mut::<std::os::raw::c_void>();
        // SAFETY: the sources hold `h * e` values, `out` holds `e`, and every destination was checked against the sizes
        // the kernel writes for `e` values.
        check("hc_sum_quantize_triple", unsafe {
            ffi::strata_hip_hc_sum_quant3(
                xn.ptr.cast(),
                gate.ptr.cast(),
                e as i32,
                h as i32,
                out.ptr.cast(),
                flags,
                q80.map_or(none, |(d, _)| ptr(d)).cast(),
                q80.map_or(none, |(_, q)| ptr(q)).cast(),
                q81.map_or(none, ptr),
                q8k.map_or(none, |(d, _)| ptr(d)).cast(),
                q8k.map_or(none, |(_, q)| ptr(q)).cast(),
                self.stream,
            )
        })
    }

    /// `v[i] = max(tanh(v[i] * inv) * clamp, 0)^2` over the first `n` values of `v`, with the CPU's bits (S27-R017).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `v` does not hold `n` values; [`HipError::Hip`] on a launch failure.
    pub fn relu_sq_clamped(
        &self,
        v: &Buffer,
        n: usize,
        inv: f32,
        clamp: f32,
    ) -> Result<(), HipError> {
        let count = i32::try_from(n)
            .ok()
            .filter(|&c| c > 0 && n.saturating_mul(4) <= v.bytes())
            .ok_or_else(|| HipError::Invalid(format!("{n} values do not fit the buffer")))?;
        // SAFETY: the check above proves the kernel's `n` values are inside the buffer.
        check("relu_sq_clamped", unsafe {
            ffi::strata_hip_relu_sq_clamped(v.ptr.cast(), count, inv, clamp, self.stream)
        })
    }

    /// Quantises `n` f32 values to Q8_0 blocks (`d` u16, `qs` i8), the CPU's `quantize_q8_0`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is not a multiple of 32.
    pub fn quantize_q8_0(
        &self,
        x: &Buffer,
        d: &Buffer,
        qs: &Buffer,
        n: usize,
    ) -> Result<(), HipError> {
        let Some(need) = shapes::q8_0_aligned(n) else {
            return Err(HipError::Invalid(format!(
                "Q8_0 needs whole 32-blocks, not {n}"
            )));
        };
        // A destination smaller than the quantised output would make the kernel write past the allocation. Checking
        // here turns a scratch-sizing bug into an error instead of device corruption.
        if x.bytes() < n.saturating_mul(4) || d.bytes() < need.scales || qs.bytes() < need.data {
            return Err(HipError::Invalid(format!(
                "quantize_q8_0({n}): the source holds {} bytes (needs {}), destinations {} + {} (need {} + {})",
                x.bytes(),
                n.saturating_mul(4),
                d.bytes(),
                qs.bytes(),
                need.scales,
                need.data
            )));
        }
        // SAFETY: the check above proves `d` and `qs` fit `n / 32` blocks.
        check("quantize_q8_0", unsafe {
            ffi::strata_hip_quantize_q8_0(
                x.ptr.cast(),
                d.ptr.cast(),
                qs.ptr.cast(),
                n as i32,
                self.stream,
            )
        })
    }

    /// Quantises `n` f32 values to Q8_K blocks (`d` f32 per 256, `qs` i8), the CPU's `quantize_q8_k`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is not a multiple of 256.
    pub fn quantize_q8_k(
        &self,
        x: &Buffer,
        d: &Buffer,
        qs: &Buffer,
        n: usize,
    ) -> Result<(), HipError> {
        let Some(need) = shapes::q8_k_aligned(n) else {
            return Err(HipError::Invalid(format!(
                "Q8_K needs whole 256-blocks, not {n}"
            )));
        };
        if x.bytes() < n.saturating_mul(4) || d.bytes() < need.scales || qs.bytes() < need.data {
            return Err(HipError::Invalid(format!(
                "quantize_q8_k({n}): the source holds {} bytes (needs {}), destinations {} + {} (need {} + {})",
                x.bytes(),
                n.saturating_mul(4),
                d.bytes(),
                qs.bytes(),
                need.scales,
                need.data
            )));
        }
        // SAFETY: the check above proves `d` and `qs` fit `n / 256` blocks.
        check("quantize_q8_k", unsafe {
            ffi::strata_hip_quantize_q8_k(
                x.ptr.cast(),
                d.ptr.cast(),
                qs.ptr.cast(),
                n as i32,
                self.stream,
            )
        })
    }

    /// Switches the small-K native matvecs between `native_small_k_rows_kernel` (`true`, the default unless
    /// `STRATA_SMALLK_ROWS=0`) and `native_small_mmvq_kernel` (S19-R146; the same bits). Process-wide; returns the previous
    /// setting. For tests that compare the two.
    #[cfg(test)]
    pub(crate) fn set_small_k_rows(&self, on: bool) -> bool {
        // SAFETY: a plain flag setter with no pointer arguments.
        unsafe { ffi::strata_hip_set_small_k_rows(i32::from(on)) != 0 }
    }

    /// Switches the two-block Q6_K rows (a routed expert's down projection) between `k_matvec_q6k_row16` (`true`, the default
    /// unless `STRATA_Q6K_ROW16=0`) and `k_matvec_q6k_wave<2>` (S19-R174; the same bits). Process-wide; returns the previous
    /// setting. For tests that compare the two.
    #[cfg(test)]
    pub(crate) fn set_q6k_row16(&self, on: bool) -> bool {
        // SAFETY: a plain flag setter with no pointer arguments.
        unsafe { ffi::strata_hip_set_q6k_row16(i32::from(on)) != 0 }
    }

    /// Makes this thread's next matvec launches (the native small and pair Q8_0 kernels) any-order launches until called
    /// again with `false`: they get no barrier before them, so they may start while the stream's previous kernels still run.
    /// Only the second and later members of a group of independent launches may be marked, and only when every input of the
    /// group was produced before the group's first (in-order) launch. `STRATA_ANY_ORDER=0` turns every call into a no-op.
    pub(crate) fn any_order(&self, on: bool) {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| !strata_gguf::switch::default_on("STRATA_ANY_ORDER")) {
            return;
        }
        // SAFETY: a plain thread-local flag setter with no pointer arguments.
        unsafe {
            ffi::strata_hip_set_any_order(i32::from(on));
        }
    }

    /// `silu(gate) * up` into `gate` and its Q8_K quantisation (`d` scales, `qs` quants) in one launch: the same bytes as
    /// [`Self::silu_mul`] then [`Self::quantize_q8_k`] (one launch fewer per routed layer of a decode step).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an `n` that is not whole 256-blocks or a buffer that is too small; [`HipError::Hip`] on a
    /// launch failure.
    pub fn silu_mul_quant_q8_k(
        &self,
        gate: &Buffer,
        up: &Buffer,
        n: usize,
        d: &Buffer,
        qs: &Buffer,
    ) -> Result<(), HipError> {
        let Some(need) = shapes::q8_k_aligned(n).filter(|_| n > 0) else {
            return Err(HipError::Invalid(format!(
                "silu_mul_quant_q8_k({n}): needs whole 256-blocks and buffers that hold them"
            )));
        };
        if gate.bytes() < n.saturating_mul(4)
            || up.bytes() < n.saturating_mul(4)
            || d.bytes() < need.scales
            || qs.bytes() < need.data
        {
            return Err(HipError::Invalid(format!(
                "silu_mul_quant_q8_k({n}): needs whole 256-blocks and buffers that hold them"
            )));
        }
        // SAFETY: the checks above prove every buffer holds `n` values and the `n / 256` quantised blocks.
        check("silu_mul_quant_q8_k", unsafe {
            ffi::strata_hip_silu_mul_quantize_q8_k(
                gate.ptr.cast(),
                up.ptr.cast(),
                d.ptr.cast(),
                qs.ptr.cast(),
                n as i32,
                self.stream,
            )
        })
    }

    /// The CPU/device expert split of one routed layer on the device (ADR 0053 step 1; the host rule is
    /// `cpu_pool::pick`): the CPU takes up to `k` of the `used` slots whose expert has a nonzero byte at `bits_offset + id`
    /// of `host_bits` (a matrix's table buffer, see `Mat::split_table`), from
    /// the highest slot down. `out` receives `2 + 5 * used` i32 words: keep count, cpu count, then keep ids, cpu ids, keep
    /// weights (f32 bits), cpu weights (f32 bits) and cpu slots, `used` words each. Not used by the decode path yet.
    ///
    /// # Safety
    /// In every call that passes the host's used-range and buffer checks, every device-resident id `ids[s]` (`s < used`)
    /// must be in `0..host_bits.bytes - bits_offset` (the kernel reads `host_bits[bits_offset + id]`). The host checks
    /// the used range and all buffer lengths including that at least one table byte follows `bits_offset`, and refuses a
    /// bad shape or short buffer before launching; a router over the matrix's experts and a split table sized for that
    /// expert count satisfy the id range.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, ids: &Buffer, wts: &Buffer, table: &Buffer, out: &Buffer) {
    ///     let _ = h.expert_split(ids, wts, (table, 0), 0, 1, out);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for `used` outside 1..=16 or buffers too small.
    // SAFETY: the caller's contract above covers the device-resident ids indexing `host_bits`.
    pub unsafe fn expert_split(
        &self,
        ids: &Buffer,
        wts: &Buffer,
        (host_bits, bits_offset): (&Buffer, usize),
        k: usize,
        used: usize,
        out: &Buffer,
    ) -> Result<(), HipError> {
        int_args(&[k, used])?;
        if used == 0
            || used > 16
            || ids.bytes() < used * 4
            || wts.bytes() < used * 4
            || out.bytes() < (2 + 5 * used) * 4
            || host_bits.bytes() <= bits_offset
        {
            return Err(HipError::Invalid(format!(
                "expert_split(used {used}): needs 1..=16 slots and buffers that hold them"
            )));
        }
        // SAFETY: the checks above prove the id/weight/out buffers hold what the kernel reads and writes; the kernel only
        // indexes `host_bits` with the ids, which the caller guarantees are below the table length.
        check("expert_split", unsafe {
            ffi::strata_hip_expert_split(
                ids.ptr.cast(),
                wts.ptr.cast(),
                host_bits.ptr.cast::<u8>().wrapping_add(bits_offset).cast(),
                k as i32,
                used as i32,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    ///
    /// # Errors
    /// [`HipError::Invalid`] for another kind.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_q8k(
        &self,
        kind: GgmlType,
        w: &Buffer,
        d: &Buffer,
        qs: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        self.matvec_q8k_at(kind, w, 0, d, qs, y, n_in, n_out)
    }

    /// [`Self::matvec_q8k`] over the rows starting at `offset` bytes.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for another kind or a range that does not fit; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_q8k_at(
        &self,
        kind: GgmlType,
        w: &Buffer,
        offset: usize,
        d: &Buffer,
        qs: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_in, n_out])?;
        let id = crate::batch::exact_q8k(kind)?;
        shapes::matvec_need(kind, n_in, n_out, 1)?.check(
            "K-quant matvec",
            &[(w, offset)],
            &[],
            &[(y, 0)],
        )?;
        let Some(act) = shapes::q8_k_aligned(n_in) else {
            return Err(HipError::Invalid(format!(
                "K-quant matvec needs whole 256-blocks, not {n_in}"
            )));
        };
        shapes::check_activation("K-quant matvec", d, act.scales)?;
        shapes::check_activation("K-quant matvec", qs, act.data)?;
        // SAFETY: the checked range starts at `offset`; the kernel reads `need` bytes and the `n_in / 256` activation blocks.
        check("matvec_q8k_at", unsafe {
            ffi::strata_hip_matvec_q8k(
                id,
                w.ptr.cast::<u8>().add(offset),
                d.ptr.cast(),
                qs.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                self.stream,
            )
        })
    }

    /// Exact Q8_0 matvec over an already quantised activation (the CPU's order).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn matvec_q8_0(
        &self,
        w: &Buffer,
        d: &Buffer,
        qs: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_in, n_out])?;
        shapes::matvec_need(GgmlType::Q8_0, n_in, n_out, 1)?.check(
            "q8_0 matvec",
            &[(w, 0)],
            &[],
            &[(y, 0)],
        )?;
        let Some(act) = shapes::q8_0_aligned(n_in) else {
            return Err(HipError::Invalid(format!(
                "q8_0 matvec needs whole 32-blocks, not {n_in}"
            )));
        };
        shapes::check_activation("q8_0 matvec", d, act.scales)?;
        shapes::check_activation("q8_0 matvec", qs, act.data)?;
        // SAFETY: the checked buffers have the shape this launch reads and writes.
        check("matvec_q8_0", unsafe {
            ffi::strata_hip_matvec_q8_0(
                w.ptr.cast(),
                d.ptr.cast(),
                qs.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                self.stream,
            )
        })
    }

    /// [`Self::matvec_q8_0`] over the rows starting at `offset` bytes (a fused expert stack).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_q8_0_at(
        &self,
        w: &Buffer,
        offset: usize,
        d: &Buffer,
        qs: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_in, n_out])?;
        shapes::matvec_need(GgmlType::Q8_0, n_in, n_out, 1)?.check(
            "q8_0 matvec",
            &[(w, offset)],
            &[],
            &[(y, 0)],
        )?;
        let Some(act) = shapes::q8_0_aligned(n_in) else {
            return Err(HipError::Invalid(format!(
                "q8_0 matvec needs whole 32-blocks, not {n_in}"
            )));
        };
        shapes::check_activation("q8_0 matvec", d, act.scales)?;
        shapes::check_activation("q8_0 matvec", qs, act.data)?;
        // SAFETY: the checked range starts at `offset` and the activation blocks and output fit their buffers.
        check("matvec_q8_0_at", unsafe {
            ffi::strata_hip_matvec_q8_0(
                w.ptr.cast::<u8>().add(offset),
                d.ptr.cast(),
                qs.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                self.stream,
            )
        })
    }

    /// Exact F32 matvec (the CPU's dot order).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn matvec_f32(
        &self,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_in, n_out])?;
        shapes::matvec_need(GgmlType::F32, n_in, n_out, 1)?.check(
            "f32 matvec",
            &[(w, 0)],
            &[(x, 0)],
            &[(y, 0)],
        )?;
        // SAFETY: the checked buffers have the shape this launch reads and writes.
        check("matvec_f32", unsafe {
            ffi::strata_hip_matvec_f32(
                w.ptr.cast(),
                x.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                self.stream,
            )
        })
    }

    /// [`Self::matvec_f32`] over the rows starting at `offset` bytes.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_f32_at(
        &self,
        w: &Buffer,
        offset: usize,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_in, n_out])?;
        shapes::matvec_need(GgmlType::F32, n_in, n_out, 1)?.check(
            "f32 matvec",
            &[(w, offset)],
            &[(x, 0)],
            &[(y, 0)],
        )?;
        // SAFETY: the checked range starts at `offset` and the buffers hold `n_out * n_in`, `n_in` and `n_out` f32 values.
        check("matvec_f32_at", unsafe {
            ffi::strata_hip_matvec_f32(
                w.ptr.cast::<u8>().add(offset).cast(),
                x.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                self.stream,
            )
        })
    }

    /// Exact F16 matvec over the rows starting at `offset` bytes (the activation rounded to f16, the CPU's order).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_f16_at(
        &self,
        w: &Buffer,
        offset: usize,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_in, n_out])?;
        shapes::matvec_need(GgmlType::F16, n_in, n_out, 1)?.check(
            "f16 matvec",
            &[(w, offset)],
            &[(x, 0)],
            &[(y, 0)],
        )?;
        // SAFETY: the checked range starts at `offset` and the buffers hold the matrix, input and output values.
        check("matvec_f16_at", unsafe {
            ffi::strata_hip_matvec_f16(
                w.ptr.cast::<u8>().add(offset).cast(),
                x.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                self.stream,
            )
        })
    }

    /// Exact BF16 matvec over the rows starting at `offset` bytes (the activation rounded to BF16, the CPU's order).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_bf16_at(
        &self,
        w: &Buffer,
        offset: usize,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), HipError> {
        int_args(&[n_in, n_out])?;
        shapes::matvec_need(GgmlType::Bf16, n_in, n_out, 1)?.check(
            "bf16 matvec",
            &[(w, offset)],
            &[(x, 0)],
            &[(y, 0)],
        )?;
        // SAFETY: the checked range starts at `offset` and the buffers hold the matrix, input and output values.
        check("matvec_bf16_at", unsafe {
            ffi::strata_hip_matvec_bf16(
                w.ptr.cast::<u8>().add(offset).cast(),
                x.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                self.stream,
            )
        })
    }
}

// SAFETY: a HIP stream is an opaque runtime handle; the HIP runtime is thread-safe for calls on it, and every model
// use in this crate is serialized (one `Hip` per model, one call at a time).
unsafe impl Send for Hip {}
// SAFETY: as above; `&Hip` only issues thread-safe runtime queries and kernel launches.
unsafe impl Sync for Hip {}

impl Drop for Hip {
    fn drop(&mut self) {
        // the bounce buffers wait for their queued copies while the stream still exists
        drop(
            self.bounce
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take(),
        );
        // SAFETY: the stream was created by `open` and is not used after this drop.
        let _ = unsafe { ffi::strata_hip_stream_destroy(self.stream) };
    }
}

/// Uploads from pageable memory of at least this many bytes go through the pinned bounce buffers (S19-R173). Smaller
/// ones are copied directly: the runtime stages those through its own pinned buffers and does not pin the source. A probe
/// on ROCm 7 (gfx1201) found sources of 64 KiB and less staged and sources from 128 KiB up pinned in place.
pub(crate) const BOUNCE_MIN: usize = 64 << 10;

/// Bytes of one bounce buffer; two alternate, so one is refilled while the copy from the other runs.
pub(crate) const BOUNCE_CHUNK: usize = 8 << 20;

/// The two pinned bounce buffers of [`Hip::upload_at`] and the events that say when the copy queued from each finished.
struct Bounce {
    bufs: [Buffer; 2],
    done: [HipEvent; 2],
    /// Whether a copy from `bufs[k]` was queued and not yet waited for.
    queued: [bool; 2],
}

impl Bounce {
    fn new(hip: &Hip) -> Result<Self, HipError> {
        Ok(Self {
            bufs: [
                hip.buffer_host_uninit(BOUNCE_CHUNK)?,
                hip.buffer_host_uninit(BOUNCE_CHUNK)?,
            ],
            done: [hip.event()?, hip.event()?],
            queued: [false; 2],
        })
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        // a queued copy still reads its bounce buffer: wait for it before the pinned memory is freed
        for k in 0..2 {
            if self.queued[k] {
                // SAFETY: a live event made by `Hip::event`.
                let code = unsafe { ffi::strata_hip_event_sync(self.done[k].ev) };
                if code != 0 {
                    // ADR 0060 D6: a failed quiesce must not free memory a kernel may still read
                    tracing::error!(
                        target: "strata::device",
                        k,
                        code,
                        "leaking a pinned bounce buffer after a failed event wait (ADR 0060 D6)"
                    );
                    self.bufs[k].preserve_on_error();
                }
            }
        }
    }
}

/// A HIP event without timing, for ordering a [`SideStream`] against the main stream (S19-R121).
pub(crate) struct HipEvent {
    ev: *mut std::os::raw::c_void,
}

// SAFETY: an event is an opaque runtime handle; the runtime is thread-safe for record/wait/sync on it, and its owner
// (one model) uses it from one call at a time.
unsafe impl Send for HipEvent {}
// SAFETY: as above.
unsafe impl Sync for HipEvent {}

impl Drop for HipEvent {
    fn drop(&mut self) {
        // SAFETY: created by `Hip::event`, not used after this drop.
        let _ = unsafe { ffi::strata_hip_event_destroy(self.ev) };
    }
}

/// A second stream of the device, for copies that run beside the main stream's kernels (S19-R121). Dropping it waits
/// for its queued work first, so no copy outlives the buffers its owner frees next.
pub(crate) struct SideStream {
    stream: ffi::HipStream,
    /// ADR 0060 D6: an owner whose quiesce failed asks drop to leave the stream alive.
    preserve: bool,
}

// SAFETY: as for `Hip`: an opaque runtime handle used by one owner at a time.
unsafe impl Send for SideStream {}
// SAFETY: as above.
unsafe impl Sync for SideStream {}

impl Drop for SideStream {
    fn drop(&mut self) {
        if self.preserve {
            tracing::error!(
                target: "strata::device",
                "leaking a HIP side stream after a failed synchronisation (ADR 0060 D6)"
            );
            return;
        }
        // SAFETY: created by `Hip::side_stream`; if the sync fails the stream may still have work in flight, so it is
        // leaked rather than destroyed (ADR 0060 D6).
        unsafe {
            let code = ffi::strata_hip_stream_sync(self.stream);
            if code != 0 {
                tracing::error!(
                    target: "strata::device",
                    code,
                    "leaking a HIP side stream whose drop synchronisation failed (ADR 0060 D6)"
                );
                return;
            }
            let _ = ffi::strata_hip_stream_destroy(self.stream);
        }
    }
}

impl SideStream {
    /// Waits on the host until every copy queued on the stream has finished.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the runtime reports a failure.
    pub(crate) fn sync(&self) -> Result<(), HipError> {
        // SAFETY: a live stream.
        check("side stream sync", unsafe {
            ffi::strata_hip_stream_sync(self.stream)
        })
    }

    /// Marks the stream to be deliberately left alive on drop after a failed quiesce (ADR 0060 D6): its owner could
    /// not prove the queued copies are complete, so destroying the stream or freeing their buffers is unsafe. Logged
    /// when the drop runs. A preserved stream is not destroyed.
    // called by the expert-staging package when its drop sync fails
    #[allow(dead_code)]
    pub(crate) fn preserve_on_error(&mut self) {
        self.preserve = true;
    }
}

impl Hip {
    /// A new event (no timing).
    ///
    /// # Errors
    /// [`HipError::Hip`] when the runtime cannot create one.
    pub(crate) fn event(&self) -> Result<HipEvent, HipError> {
        let mut ev = std::ptr::null_mut();
        // SAFETY: `ev` is a valid out-pointer.
        check("event create", unsafe {
            ffi::strata_hip_event_create(&mut ev)
        })?;
        Ok(HipEvent { ev })
    }

    /// A new stream beside the main one.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the runtime cannot create one.
    pub(crate) fn side_stream(&self) -> Result<SideStream, HipError> {
        let mut stream = std::ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        check("side stream create", unsafe {
            ffi::strata_hip_stream_create(&mut stream)
        })?;
        Ok(SideStream {
            stream,
            preserve: false,
        })
    }

    /// Records `ev` on the main stream (`side` `None`) or on `side`: it completes when the work queued before it has.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the runtime reports a failure.
    pub(crate) fn record(&self, ev: &HipEvent, side: Option<&SideStream>) -> Result<(), HipError> {
        let s = side.map_or(self.stream, |x| x.stream);
        // SAFETY: a live event and stream.
        check("event record", unsafe {
            ffi::strata_hip_event_record(ev.ev, s)
        })
    }

    /// Makes `side`'s later work wait on the device until `ev` completes (no host wait).
    ///
    /// # Errors
    /// [`HipError::Hip`] when the runtime reports a failure.
    pub(crate) fn side_wait(&self, side: &SideStream, ev: &HipEvent) -> Result<(), HipError> {
        // SAFETY: a live event and stream; an event never recorded counts as complete.
        check("stream wait event", unsafe {
            ffi::strata_hip_stream_wait_event(side.stream, ev.ev)
        })
    }

    /// Waits on the host until `ev` completes.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the runtime reports a failure.
    pub(crate) fn event_sync(&self, ev: &HipEvent) -> Result<(), HipError> {
        // SAFETY: a live event.
        check("event sync", unsafe { ffi::strata_hip_event_sync(ev.ev) })
    }

    /// Copies `len` bytes from the pinned host address `src_addr` into `dst` at `offset`, on `side` (it runs beside the
    /// main stream's kernels).
    ///
    /// # Safety
    /// `src_addr` must hold `len` readable bytes of pinned host memory that stay allocated and unchanged until the copy has
    /// finished (an event recorded on `side` after it, waited on before anything may free or rewrite them).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range does not fit `dst`; [`HipError::Hip`] when the copy cannot be queued.
    // SAFETY: an `unsafe fn` for its caller's contract (`# Safety` above); the body checks the device range itself.
    pub(crate) unsafe fn side_copy_from_host(
        &self,
        side: &SideStream,
        dst: &Buffer,
        offset: usize,
        src_addr: usize,
        len: usize,
    ) -> Result<(), HipError> {
        if dst.host || !fits(offset, len, dst.bytes) {
            return Err(HipError::Invalid(format!(
                "side copy of {len} bytes at {offset} into a {}-byte buffer",
                dst.bytes
            )));
        }
        // SAFETY: the checked range is inside the device allocation; the source is the caller's contract.
        check("side memcpy h2d", unsafe {
            ffi::strata_hip_memcpy_h2d(
                dst.ptr.cast::<u8>().add(offset).cast(),
                src_addr as *const std::os::raw::c_void,
                len,
                side.stream,
            )
        })
    }
}

/// Device memory owned by this crate; freed on drop.
#[derive(Debug)]
pub struct Buffer {
    ptr: *mut std::os::raw::c_void,
    bytes: usize,
    /// Pinned host memory the device reads over the bus (zero copy), freed with `hipHostFree`.
    host: bool,
    /// A packed KV cache buffer (see `kvfmt`): its format code, and the per-row scales of int8/q4.
    packed: bool,
    pack_code: i32,
    aux: Option<Box<Buffer>>,
    /// ADR 0060 D6: a failed quiesce asks drop to leave the allocation and its accounting allocated.
    preserve: bool,
}

impl Buffer {
    /// Writes `data` into a pinned host buffer from the host (no device copy launch): for the small per-layer lists the host
    /// builds and kernels read over the bus. The caller makes sure no queued kernel still reads the bytes (for the CPU
    /// pool's slot lists: the host writes them only after the device has published the layer's ids, which are produced
    /// after the previous layer's kernels, in stream order).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a device buffer or a write past the end.
    pub(crate) fn write_host(&self, data: &[u8]) -> Result<(), HipError> {
        if !self.host || data.len() > self.bytes {
            return Err(HipError::Invalid(format!(
                "host write of {} bytes into a {}-byte {} buffer",
                data.len(),
                self.bytes,
                if self.host { "host" } else { "device" }
            )));
        }
        // SAFETY: the allocation holds `bytes >= data.len()` bytes of pinned host memory; the caller orders the write
        // against the device reads (see above).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.cast::<u8>(), data.len()) };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// A non-owning view of the `n` values from value `at` of a pinned host buffer, for a kernel to write.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a device buffer or a range outside it.
    pub(crate) fn host_part(
        &self,
        at: usize,
        n: usize,
    ) -> Result<std::mem::ManuallyDrop<Self>, HipError> {
        let end = at.checked_add(n).and_then(|e| e.checked_mul(4));
        if !self.host || end.is_none_or(|e| e > self.bytes) {
            return Err(HipError::Invalid(format!(
                "{n} values at {at} of a {}-byte buffer",
                self.bytes
            )));
        }
        // SAFETY: the checked offset stays inside the allocation.
        let ptr = unsafe { self.ptr.cast::<u8>().add(at * 4) };
        Ok(Self::borrowed(ptr.cast(), n * 4, true))
    }

    /// Bytes of the per-row scales of a packed KV cache buffer (0 otherwise).
    #[must_use]
    pub fn aux_bytes(&self) -> usize {
        self.aux.as_ref().map_or(0, |a| a.bytes)
    }

    /// The allocation's size in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether the allocation is pinned host memory read over the bus (expert offload) rather than video memory.
    #[must_use]
    pub fn is_host(&self) -> bool {
        self.host
    }

    /// The address the kernels read the allocation at (video or pinned host memory). Test support for the expert table
    /// (ADR 0021 stage 1): the table entries are such addresses.
    #[doc(hidden)]
    #[must_use]
    pub fn address(&self) -> usize {
        self.ptr as usize
    }

    /// A non-owning view of `bytes` bytes at `ptr`, in video memory or pinned host memory (`host`): the host path of a
    /// tabled expert (ADR 0021 stage 1) passes it to the `_at` kernels. The view frees nothing when dropped.
    pub(crate) fn borrowed(
        ptr: *mut std::os::raw::c_void,
        bytes: usize,
        host: bool,
    ) -> std::mem::ManuallyDrop<Self> {
        std::mem::ManuallyDrop::new(Self {
            ptr,
            bytes,
            host,
            packed: false,
            pack_code: 0,
            aux: None,
            preserve: false,
        })
    }

    /// Marks this allocation to be deliberately leaked on drop after a failed quiesce (ADR 0060 D6): the owner could
    /// not prove no kernel will still write it, so freeing it or lowering its accounting is unsafe. Logged on drop;
    /// normal destruction is unchanged. Auxiliary allocations (packed cache scales) are preserved with it.
    pub(crate) fn preserve_on_error(&mut self) {
        self.preserve = true;
    }
}

pub use strata_engine::expert_plan::ExpertStats;

/// The per-model counter: the counts of one routed row are fixed by the placement at load (the router picks exactly
/// `used` distinct experts per layer, whatever the ids are), so a step adds `rows` times them. No device readback.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExpertCount {
    enabled: bool,
    per_row: ExpertStats,
    total: ExpertStats,
    /// Device layers whose gate, up and down experts are all in video memory (the placement at load).
    resident_layers: u64,
}

impl ExpertCount {
    /// A counter for a model loaded under an expert budget (`enabled`); without one it counts nothing and reports none.
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    /// Adds one device MoE layer: `used` routed experts per row, and for each of its gate, up and down matrices whether
    /// it is in host memory and the bytes of one expert's slice of it.
    pub(crate) fn add_layer(&mut self, used: u64, mats: [(bool, u64); 3]) {
        if !self.enabled {
            return;
        }
        let host_bytes: u64 = mats.iter().filter(|m| m.0).map(|m| m.1).sum();
        if mats.iter().any(|m| m.0) {
            self.per_row.misses += used;
            self.per_row.read_bytes += used * host_bytes;
        } else {
            self.per_row.hits += used;
            self.resident_layers += 1;
        }
    }

    /// The device layers whose experts are all in video memory (the expert slots of a profile, S08-R013).
    pub(crate) fn resident_layers(&self) -> u64 {
        self.resident_layers
    }

    /// Counts `rows` token rows through the device layers.
    pub(crate) fn note_rows(&mut self, rows: u64) {
        if self.enabled {
            self.total.hits += rows * self.per_row.hits;
            self.total.misses += rows * self.per_row.misses;
            self.total.read_bytes += rows * self.per_row.read_bytes;
        }
    }

    /// The counts since the last call, then zero; `None` when the model was loaded without an expert budget.
    pub(crate) fn take(&mut self) -> Option<ExpertStats> {
        self.enabled.then(|| std::mem::take(&mut self.total))
    }
}

/// Routed-expert counts on the device (S08-R013, opt-in): `layers * n_expert` u32 counters, one per (layer, expert).
///
/// Each router call of a device layer adds one count per routed (row, slot) with a counting kernel, so the counters
/// never leave the device during a token. [`Self::take`] reads them and zeroes them, and the caller adds them into a
/// host `u64` total, so a `u32` counter only has to hold one request. The counts are exact: the router picks `used`
/// distinct experts per row, and the kernel counts exactly those ids.
pub struct RouteCounts {
    buf: Buffer,
    layers: usize,
    n_expert: usize,
}

impl RouteCounts {
    /// The counters for `layers` layers of `n_expert` experts, zeroed; `None` when counting is off on `hip`
    /// ([`Hip::set_route_counting`]), in which case nothing is allocated.
    pub fn new(hip: &Hip, layers: usize, n_expert: usize) -> Result<Option<Self>, HipError> {
        if !hip.route_counting() {
            return Ok(None);
        }
        // the layer offset reaches the kernel as an `i32`, and a hostile pair must not wrap the allocation
        let cells = layers.checked_mul(n_expert).filter(|&c| c > 0);
        let bytes = cells
            .and_then(|c| c.checked_mul(4))
            .filter(|_| cells.is_some_and(|c| c <= i32::MAX as usize));
        let Some(bytes) = bytes else {
            return Err(HipError::Invalid(format!(
                "route counters for {layers} layers of {n_expert} experts"
            )));
        };
        let buf = hip.alloc(bytes)?;
        hip.upload(&buf, &vec![0u8; bytes])?;
        Ok(Some(Self {
            buf,
            layers,
            n_expert,
        }))
    }

    /// What a kernel that publishes `ids` routed ids needs to count them for a layer: the counters, the layer's first one and how many it
    /// has; a null pointer when nothing is counted.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a layer without counters or more ids than the kernels count.
    fn args(
        counts: Option<(&Self, usize)>,
        ids: usize,
    ) -> Result<(*mut std::ffi::c_void, i32, i32), HipError> {
        let Some((r, layer)) = counts else {
            return Ok((std::ptr::null_mut(), 0, 0));
        };
        if layer >= r.layers || ids > 64 {
            return Err(HipError::Invalid(
                "route counts: a layer outside the counters, or more than 64 ids".into(),
            ));
        }
        // `new` allocated `layers * n_expert` counters, which fit an `i32`
        let first = (layer * r.n_expert) as i32;
        Ok((r.buf.ptr.cast(), first, r.n_expert as i32))
    }

    /// Counts the `rows` routed rows of `layer`: `ids` holds `rows * k` expert ids (row-major, as the router writes them).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    pub fn note(
        &self,
        hip: &Hip,
        layer: usize,
        ids: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<(), HipError> {
        if layer >= self.layers {
            return Err(HipError::Invalid(format!(
                "route count for layer {layer}, but only {} layers are counted",
                self.layers
            )));
        }
        // the kernel's `k` is an i32 and it returns success without counting above 64
        if k == 0 || k > 64 {
            return Err(HipError::Invalid(format!(
                "route counts take 1..=64 experts per row, not {k}"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let need = rows.checked_mul(k).and_then(|v| v.checked_mul(4));
        if rows > i32::MAX as usize || need.is_none_or(|need| need > ids.bytes) {
            return Err(HipError::Invalid(
                "route count ids outside the buffer".into(),
            ));
        }
        // SAFETY: `ids` holds `rows * k` entries (checked above) and the counters hold `layers * n_expert` entries
        // (checked in `new`); the kernel only increments in-range ids (`0 <= id < n_expert`).
        check("count_routes", unsafe {
            ffi::strata_hip_count_routes(
                ids.ptr.cast(),
                rows as i32,
                k as i32,
                self.n_expert as i32,
                self.buf.ptr.cast(),
                (layer * self.n_expert) as i32,
                hip.stream,
            )
        })
    }

    /// Experts per layer covered by the counters.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// Reads the counters (one download, which waits for the device) and zeroes them. Returns `layers * n_expert`
    /// counts, layer-major.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the download or the reset fails; the counters may then hold a partial count.
    pub fn take(&self, hip: &Hip) -> Result<Vec<u64>, HipError> {
        let bytes = self.layers * self.n_expert * 4;
        let raw = hip.download(&self.buf, bytes)?;
        hip.upload(&self.buf, &vec![0u8; bytes])?;
        let (words, _) = raw.as_chunks::<4>();
        Ok(words
            .iter()
            .map(|c| u64::from(u32::from_le_bytes(*c)))
            .collect())
    }
}

// SAFETY: a device pointer may be moved between threads; access is serialized by the owning model, and the HIP runtime
// allocations are host-thread neutral.
unsafe impl Send for Buffer {}
// SAFETY: as above; a shared `&Buffer` is only read by kernels unless the caller passes it as an output, which the safe
// API guards by taking `&Buffer` (device memory is interior-mutable by design, and models serialize their calls).
unsafe impl Sync for Buffer {}

/// EXPERIMENT SUPPORT for `scripts/paired-ab.sh`: whether the file `/tmp/strata-exp/<name>` exists, looked up at most every
/// 50 ms per thread, so a benchmark can switch a change on and off inside one running server. No caller outside an experiment.
#[allow(dead_code)]
pub(crate) fn exp_flag(name: &str) -> bool {
    thread_local! {
        static CACHE: std::cell::RefCell<(std::time::Instant, std::collections::HashMap<String, bool>)> =
            std::cell::RefCell::new((std::time::Instant::now(), std::collections::HashMap::new()));
    }
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0.elapsed() > std::time::Duration::from_millis(50) {
            c.0 = std::time::Instant::now();
            c.1.clear();
        }
        *c.1.entry(name.to_owned())
            .or_insert_with(|| std::path::Path::new("/tmp/strata-exp").join(name).exists())
    })
}

/// A reusable asynchronous device-to-host fetch: a pinned landing buffer and a generation word. [`Self::begin`] queues a
/// one-block kernel that writes the words and then the generation into pinned host memory, [`Self::finish_i32`] polls that
/// word, so work queued after `begin` (another matrix chain) keeps the device busy while the host reads the value and decides
/// what to launch next. No copy blit and no event: both added about 40 us of device idle per layer (`upstream-speed-gap.md`).
pub(crate) struct PinnedFetch {
    host: Buffer,
    /// Bytes of data in `host`; the generation word follows, 8-byte aligned.
    data_bytes: usize,
    gen_: std::sync::atomic::AtomicU32,
}

// SAFETY: the host buffer is `Send`; the kernel and the host poll only touch it through `&self` calls.
unsafe impl Send for PinnedFetch {}
// SAFETY: as above; `begin`/`finish_i32` are used by one request at a time (the model is behind a lock).
unsafe impl Sync for PinnedFetch {}

/// The generation after `last`. 0 is what a fresh landing buffer holds, so no publish has it.
fn next_generation(last: u32) -> u32 {
    last.wrapping_add(1).max(1)
}

/// Whether `bytes` can be published from a buffer of `src` bytes into a landing buffer of `landing` bytes.
///
/// # Errors
/// [`HipError::Invalid`] when they are more than either holds, none, or not whole words.
fn publish_range(bytes: usize, src: usize, landing: usize) -> Result<(), HipError> {
    if bytes > src || bytes > landing || !bytes.is_multiple_of(4) || bytes == 0 {
        return Err(HipError::Invalid(format!(
            "fetch of {bytes} bytes from a {src}-byte buffer into a {landing}-byte landing buffer"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod publish_tests {
    use super::{next_generation, publish_range};

    #[test]
    fn a_generation_is_never_the_one_of_a_fresh_buffer() {
        assert_eq!(
            [0, 1, 41, u32::MAX - 1, u32::MAX].map(next_generation),
            [1, 2, 42, u32::MAX, 1]
        );
    }

    #[test]
    fn a_publish_is_whole_words_inside_both_buffers() {
        for (bytes, src, landing) in [(4, 4, 8), (64, 64, 64), (8, 100, 8)] {
            assert!(
                publish_range(bytes, src, landing).is_ok(),
                "{bytes} {src} {landing}"
            );
        }
        for (bytes, src, landing) in [(0, 8, 8), (6, 8, 8), (12, 8, 16), (12, 16, 8)] {
            assert!(
                publish_range(bytes, src, landing).is_err(),
                "{bytes} {src} {landing}"
            );
        }
    }
}

impl PinnedFetch {
    /// A fetch of up to `bytes` bytes (a multiple of 4).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a size that is not a multiple of 4; [`HipError::Hip`] when the pinned allocation fails.
    pub(crate) fn new(hip: &Hip, bytes: usize) -> Result<Self, HipError> {
        if !bytes.is_multiple_of(4) {
            return Err(HipError::Invalid(format!(
                "fetch of {bytes} bytes is not whole words"
            )));
        }
        let data_bytes = bytes.max(4).div_ceil(8) * 8;
        let host = hip.buffer_host(&vec![0u8; data_bytes + 8])?;
        Ok(Self {
            host,
            data_bytes,
            gen_: std::sync::atomic::AtomicU32::new(0),
        })
    }

    fn flag(&self) -> &std::sync::atomic::AtomicU32 {
        // SAFETY: the word at `data_bytes` is inside the allocation (`new` added 8 bytes), 4-byte aligned, and only
        // touched through this atomic on the host and a release store on the device.
        unsafe {
            &*(self
                .host
                .ptr
                .cast::<u8>()
                .add(self.data_bytes)
                .cast::<std::sync::atomic::AtomicU32>())
        }
    }

    /// Queues the kernel that publishes the first `bytes` bytes of `src` and then the next generation.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `bytes` exceeds either buffer or is not whole words; [`HipError::Hip`] on a launch failure.
    pub(crate) fn begin(
        &self,
        hip: &Hip,
        src: &Buffer,
        bytes: usize,
        counts: Option<(&RouteCounts, usize)>,
    ) -> Result<(), HipError> {
        publish_range(bytes, src.bytes, self.data_bytes)?;
        let (counters, first, n_expert) = RouteCounts::args(counts, bytes / 4)?;
        let r = self.next_region(src, bytes);
        // SAFETY: both ranges are inside their allocations (checked above); the landing buffer outlives the kernel
        // because `finish_i32` waits for the generation before the next `begin` and `Drop` waits too.
        check("fetch publish", unsafe {
            ffi::strata_hip_pub_words(
                r.src.cast(),
                r.dst.cast(),
                r.n,
                r.flag.cast(),
                r.gen_,
                counters.cast(),
                first,
                n_expert,
                hip.stream,
            )
        })
    }

    /// The region that publishes the first `bytes` bytes of `src` here, under the next generation. The caller has checked the range
    /// ([`publish_range`]) and launches it: a generation that no kernel publishes would be waited for in vain.
    fn next_region(&self, src: &Buffer, bytes: usize) -> ffi::PubRegion {
        use std::sync::atomic::Ordering::Relaxed;
        let gen_ = next_generation(self.gen_.load(Relaxed));
        self.gen_.store(gen_, Relaxed);
        ffi::PubRegion {
            src: src.ptr.cast(),
            dst: self.host.ptr.cast(),
            // SAFETY: the flag word sits `data_bytes` into the allocation (`new` added 8 bytes).
            flag: unsafe { self.host.ptr.cast::<u8>().add(self.data_bytes) }.cast(),
            n: (bytes / 4) as i32,
            gen_,
        }
    }

    /// [`Self::begin`] for this fetch and two more in ONE launch (the ids, the weights and the activation the CPU pool takes
    /// every decode layer): each landing buffer gets its words and then its own generation, so each `finish_*` waits for
    /// exactly what it did before, and two launches (about 6 us each on the critical path) are gone.
    ///
    /// # Errors
    /// As [`Self::begin`].
    pub(crate) fn begin_with(
        &self,
        hip: &Hip,
        (src, bytes, counts): (&Buffer, usize, Option<(&RouteCounts, usize)>),
        others: [(&PinnedFetch, &Buffer, usize); 2],
    ) -> Result<(), HipError> {
        let (counters, first, n_expert) = RouteCounts::args(counts, bytes / 4)?;
        let regions = Self::regions([(self, src, bytes), others[0], others[1]])?;
        // SAFETY: every range is inside its allocation (checked in `regions`); the landing buffers outlive the kernel because
        // `finish_*` waits for the generation before the next `begin` and `Drop` waits too.
        check("fetch publish", unsafe {
            ffi::strata_hip_pub_words3(regions.as_ptr(), counters, first, n_expert, hip.stream)
        })
    }

    /// The three regions of one multi-publish launch: all of them checked before the first takes its next generation.
    fn regions(
        parts: [(&PinnedFetch, &Buffer, usize); 3],
    ) -> Result<[ffi::PubRegion; 3], HipError> {
        for (f, src, bytes) in parts {
            publish_range(bytes, src.bytes, f.data_bytes)?;
        }
        Ok(parts.map(|(f, src, bytes)| f.next_region(src, bytes)))
    }

    /// [`Self::begin_with`] fused with the router that makes the words (S19-R137): ONE launch computes the F32 router row
    /// `logits = w x` (`n` experts of `n_in` inputs), selects the top `k` into `ids`/`wts` (probabilities into `probs`,
    /// renormalised when `norm`), and publishes the ids here (with the route counts), the weights into `others[0]` and
    /// the activation `x` into `others[1]`, each `others` entry with its byte count. Every output is the three separate
    /// launches' (`matvec_f32_fast_rows`, `router_fast`, `begin_with`) bit for bit. `done` is a zeroed device word only this
    /// call uses; the kernel leaves it zero. `gate` (one F32 row of `n_in` and a one-value output) is computed in the same
    /// launch as `matvec_f32_fast_rows` of that row would (S19-R138: the shared expert's gate scalar).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a shape the fused kernel does not take (`n_in` not a multiple of 4, more than 512 experts,
    /// `k` outside `1..=min(n, 64)`) or a buffer too small; as [`Self::begin`] otherwise.
    pub(crate) fn begin_routed(
        &self,
        hip: &Hip,
        (w, x, n_in, n, k, norm): (&Buffer, &Buffer, usize, usize, usize, bool),
        (logits, probs, ids, wts): (&Buffer, &Buffer, &Buffer, &Buffer),
        counts: Option<(&RouteCounts, usize)>,
        [(fw, w_bytes), (fx, x_bytes)]: [(&PinnedFetch, usize); 2],
        (done, gate): (&Buffer, Option<(&Buffer, &Buffer)>),
    ) -> Result<(), HipError> {
        if n_in == 0 || !n_in.is_multiple_of(4) || n == 0 || n > 512 || k == 0 || k > n.min(64) {
            return Err(HipError::Invalid(format!(
                "fused route publish: {n} experts of {n_in} inputs, top {k}"
            )));
        }
        let fits = |b: &Buffer, words: usize| f32_fits(0, words, b.bytes);
        if !(n.checked_mul(n_in).is_some_and(|c| fits(w, c))
            && fits(x, n_in)
            && fits(logits, n)
            && fits(probs, n)
            && fits(ids, k)
            && fits(wts, k)
            && fits(done, 1)
            && gate.is_none_or(|(w2, y2)| fits(w2, n_in) && fits(y2, 1)))
        {
            return Err(HipError::Invalid(
                "fused route publish: a buffer is smaller than its shape".into(),
            ));
        }
        let (counters, first, n_expert) = RouteCounts::args(counts, k)?;
        let regions = Self::regions([(self, ids, 4 * k), (fw, wts, w_bytes), (fx, x, x_bytes)])?;
        // SAFETY: the shapes fit their buffers (checked above), every publish range is inside its allocation (checked in
        // `regions`), and the landing buffers outlive the kernel (`finish_*` waits for the generation, as `Drop` does).
        check("fused route publish", unsafe {
            ffi::strata_hip_route_pub(
                w.ptr.cast(),
                x.ptr.cast(),
                logits.ptr.cast(),
                n_in as i32,
                n as i32,
                k as i32,
                i32::from(norm),
                probs.ptr.cast(),
                ids.ptr.cast(),
                wts.ptr.cast(),
                regions.as_ptr(),
                counters,
                first,
                n_expert,
                done.ptr.cast(),
                gate.map_or(std::ptr::null(), |(w2, _)| w2.ptr.cast_const().cast()),
                gate.map_or(std::ptr::null_mut(), |(_, y2)| y2.ptr.cast()),
                hip.stream,
            )
        })
    }

    /// Waits for the generation of the last [`Self::begin`] and returns its first `n` values as i32.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` values do not fit or the kernel has not published after ten seconds.
    pub(crate) fn finish_i32(&self, n: usize) -> Result<Vec<i32>, HipError> {
        if !f32_fits(0, n, self.data_bytes) {
            return Err(HipError::Invalid(format!(
                "{n} values from a {}-byte landing buffer",
                self.data_bytes
            )));
        }
        self.wait()?;
        // SAFETY: the kernel published (the generation matches, acquire order) and the landing buffer holds at least
        // `n * 4` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(self.host.ptr.cast::<u8>(), n * 4) };
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }

    fn wait(&self) -> Result<(), HipError> {
        let want = self.gen_.load(std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        let mut spins = 0u32;
        while self.flag().load(std::sync::atomic::Ordering::Acquire) != want {
            spins += 1;
            if spins > 20_000 {
                std::thread::yield_now();
                if t0.elapsed() > std::time::Duration::from_secs(10) {
                    return Err(HipError::Invalid(
                        "the device did not publish a fetch in ten seconds".into(),
                    ));
                }
            } else {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }
}

impl PinnedFetch {
    /// As [`Self::finish_i32`], for `n` f32 values.
    ///
    /// # Errors
    /// As [`Self::finish_i32`].
    pub(crate) fn finish_f32(&self, n: usize) -> Result<Vec<f32>, HipError> {
        Ok(self
            .finish_i32(n)?
            .into_iter()
            .map(|v| f32::from_bits(v as u32))
            .collect())
    }
}

impl Drop for PinnedFetch {
    fn drop(&mut self) {
        // a queued publish must not land in freed memory: wait for the last one (the stream is idle at drop in practice)
        if let Err(e) = self.wait() {
            // ADR 0060 D6: the device may still publish into the landing buffer, so preserve it instead of freeing it
            tracing::error!(
                target: "strata::device",
                error = %e,
                "leaking a pinned fetch landing buffer after a failed wait (ADR 0060 D6)"
            );
            self.host.preserve_on_error();
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.preserve {
            // ADR 0060 D6: intentional, logged leak on the failed-quiesce path; accounting stays allocated.
            tracing::error!(
                target: "strata::device",
                bytes = self.bytes,
                host = self.host,
                "leaking a HIP allocation whose owner could not be quiesced (ADR 0060 D6)"
            );
            if let Some(aux) = self.aux.as_deref_mut() {
                aux.preserve_on_error();
            }
            return;
        }
        count_buffer(-1);
        if !self.host {
            count_device_bytes(-(self.bytes as i64));
        }
        // SAFETY: `ptr` came from `strata_hip_malloc` or `strata_hip_host_alloc` (as `host` says) and is freed exactly
        // once here.
        let _ = unsafe {
            if self.host {
                ffi::strata_hip_host_free(self.ptr)
            } else {
                ffi::strata_hip_free(self.ptr)
            }
        };
    }
}

/// An open request on a [`Hip`] handle (ADR 0021 D7): expert swap passes are refused while it lives. Dropping it closes
/// the request. See [`Hip::begin_request`].
#[derive(Debug)]
pub struct RequestScope {
    open: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Drop for RequestScope {
    fn drop(&mut self) {
        self.open.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A read-only view of a handle's open requests (ADR 0021 D7), for a caller that cannot take the model's lock while a
/// request holds it (the server's token callback). It reads the count and nothing else. See [`Hip::request_probe`].
#[derive(Debug, Clone)]
pub struct RequestProbe {
    open: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl RequestProbe {
    /// Whether a [`RequestScope`] of this handle is alive.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.open.load(std::sync::atomic::Ordering::SeqCst) > 0
    }
}

impl Hip {
    /// A probe of this handle's open requests (see [`RequestProbe`]).
    #[must_use]
    pub fn request_probe(&self) -> RequestProbe {
        RequestProbe {
            open: std::sync::Arc::clone(&self.requests),
        }
    }
}

/// A f32 buffer allocated from `hip`.
///
/// # Errors
/// As [`Hip::alloc`].
pub fn f32_buffer(hip: &Hip, n: usize) -> Result<Buffer, HipError> {
    hip.alloc(n * 4)
}

/// The first candidates of a logits row read back from the device ([`Hip::logits_topk_read`], S05-R014).
#[derive(Debug, Clone, PartialEq)]
pub struct LogitsTop {
    /// (value, id) in the sampler's selection order: larger value first, lower id on ties, NaN and -inf left out.
    pub candidates: Vec<(f32, u32)>,
    /// The row's first non-finite value (id, value); the candidates are then empty.
    pub first_bad: Option<(usize, f32)>,
}

/// The candidates in the `2 + 2k` words that [`Hip::logits_topk`] writes, as (value, id).
///
/// # Errors
/// The id of the row's first non-finite value, if it has one.
fn decode_topk(words: &[i32], k: usize) -> Result<Vec<(f32, u32)>, usize> {
    let (head, lists) = words.split_at(2);
    if head[1] != i32::MAX {
        return Err(usize::try_from(head[1]).unwrap_or(0));
    }
    let count = usize::try_from(head[0]).unwrap_or(0).min(k);
    let (ids, values) = lists.split_at(k);
    let pairs = values.iter().zip(ids).take(count);
    Ok(pairs
        .map(|(&v, &id)| (f32::from_bits(v as u32), id as u32))
        .collect())
}

#[cfg(test)]
mod topk_tests {
    use super::decode_topk;

    // covers S05-R014
    #[test]
    fn the_words_of_a_top_k_are_a_count_a_bad_id_ids_and_values() {
        let bits = |v: f32| v.to_bits() as i32;
        let words = |count, bad| [count, bad, 7, 3, 9, bits(2.5), bits(-1.0), bits(-0.0)];
        let ok = i32::MAX;
        assert_eq!(decode_topk(&words(2, ok), 3), Ok(vec![(2.5, 7), (-1.0, 3)]));
        assert_eq!(decode_topk(&words(0, ok), 3), Ok(vec![]));
        // a count that no kernel writes stays inside the lists
        for count in [3, 4, i32::MAX] {
            assert_eq!(decode_topk(&words(count, ok), 3).map(|c| c.len()), Ok(3));
        }
        assert_eq!(decode_topk(&words(-1, ok), 3), Ok(vec![]));
        // a bad value wins over any candidates
        assert_eq!(decode_topk(&words(2, 0), 3), Err(0));
        assert_eq!(decode_topk(&words(2, 41), 3), Err(41));
    }
}

/// Uploads i32 values into a fresh buffer.
///
/// # Errors
/// As [`Hip::alloc`] or [`Hip::upload`].
pub fn i32_buffer_of(hip: &Hip, data: &[i32]) -> Result<Buffer, HipError> {
    let b = hip.alloc(data.len() * 4)?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hip.upload(&b, &bytes)?;
    Ok(b)
}

/// Uploads f32 values into a fresh buffer.
///
/// # Errors
/// As [`Hip::alloc`] or [`Hip::upload`].
pub fn f32_buffer_of(hip: &Hip, data: &[f32]) -> Result<Buffer, HipError> {
    let b = f32_buffer(hip, data.len())?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hip.upload(&b, &bytes)?;
    Ok(b)
}

#[cfg(test)]
mod hadamard_tests;

#[cfg(test)]
mod fast_rows_tests;

#[cfg(test)]
mod mmvq_sweep_tests;
#[cfg(test)]
mod q6k_row16_tests;
#[cfg(test)]
mod small_k_rows_tests;

#[cfg(test)]
mod hc_up_tests;

#[cfg(test)]
mod gemm_share_tests;

#[cfg(test)]
mod expf_tests;

#[cfg(test)]
mod mmq_tests;

#[cfg(test)]
mod delta_x4_tests;

#[cfg(test)]
mod delta_regs_tests;

#[cfg(test)]
mod decode_probe_tests;

#[cfg(test)]
mod offload_fault_tests;

#[cfg(test)]
mod mxfp4_group_tests;

#[cfg(test)]
#[path = "../tests/modules/int_args_tests.rs"]
mod int_args_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn hip() -> Option<Hip> {
        if !Hip::is_available() {
            eprintln!("SKIP: no HIP device");
            return None;
        }
        Some(Hip::open().expect("open"))
    }

    /// Everything one routed publish leaves behind: the device logits, probabilities, ids and weights, the three landing
    /// buffers' words, the route counts and the gate scalar of every token.
    type RoutedOut = (
        Vec<u32>,
        Vec<u32>,
        Vec<i32>,
        Vec<u32>,
        Vec<i32>,
        Vec<u32>,
        Vec<u32>,
        Vec<u64>,
        Vec<u32>,
    );

    // covers S19-R137, S19-R138
    #[test]
    fn the_fused_route_publish_is_the_three_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        hip.set_route_counting(true);
        let mut seed = 7u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        // (experts, slots, renormalise, inputs): the Qwen4 shape, fewer experts, the most one wave holds, an odd count
        for &(n, k, norm, e) in &[
            (256usize, 8usize, true, 2048usize),
            (128, 4, false, 1024),
            (512, 10, true, 2048),
            (200, 8, true, 516),
        ] {
            let w: Vec<f32> = (0..n * e).map(|_| next()).collect();
            let w2: Vec<f32> = (0..e).map(|_| next()).collect();
            let bw2 = f32_buffer_of(&hip, &w2).unwrap();
            // three tokens, the third a repeat of the first (the fused kernel's counter must start from zero every launch)
            let mut xs: Vec<Vec<f32>> = (0..2).map(|_| (0..e).map(|_| next()).collect()).collect();
            xs.push(xs[0].clone());
            let bw = f32_buffer_of(&hip, &w).unwrap();
            let run = |fused: bool| -> RoutedOut {
                let bx = f32_buffer(&hip, e).unwrap();
                let (logits, probs) = (f32_buffer(&hip, n).unwrap(), f32_buffer(&hip, n).unwrap());
                let (ids, wts) = (f32_buffer(&hip, k).unwrap(), f32_buffer(&hip, k).unwrap());
                let fetch = PinnedFetch::new(&hip, 4 * k).unwrap();
                let fw = PinnedFetch::new(&hip, 4 * k).unwrap();
                let fx = PinnedFetch::new(&hip, 4 * e).unwrap();
                let rc = RouteCounts::new(&hip, 2, n)
                    .unwrap()
                    .expect("counting is on");
                let done = hip.alloc(4).unwrap();
                hip.upload(&done, &[0u8; 4]).unwrap();
                let y2 = f32_buffer(&hip, 1).unwrap();
                let mut host = (Vec::new(), Vec::new(), Vec::new());
                let mut gates = Vec::new();
                for x in &xs {
                    hip.upload_f32(&bx, x).unwrap();
                    if fused {
                        fetch
                            .begin_routed(
                                &hip,
                                (&bw, &bx, e, n, k, norm),
                                (&logits, &probs, &ids, &wts),
                                Some((&rc, 1)),
                                [(&fw, 4 * k), (&fx, 4 * e)],
                                (&done, Some((&bw2, &y2))),
                            )
                            .unwrap();
                    } else {
                        hip.matvec_f32_fast_rows(&bw2, &bx, &y2, e, 1, 1).unwrap();
                        hip.matvec_f32_fast_rows(&bw, &bx, &logits, e, n, 1)
                            .unwrap();
                        hip.router_fast(&logits, n, k, norm, &probs, &ids, &wts, 1)
                            .unwrap();
                        fetch
                            .begin_with(
                                &hip,
                                (&ids, 4 * k, Some((&rc, 1))),
                                [(&fw, &wts, 4 * k), (&fx, &bx, 4 * e)],
                            )
                            .unwrap();
                    }
                    host.0.extend(fetch.finish_i32(k).unwrap());
                    host.1
                        .extend(fw.finish_f32(k).unwrap().iter().map(|v| v.to_bits()));
                    host.2
                        .extend(fx.finish_f32(e).unwrap().iter().map(|v| v.to_bits()));
                    gates.push(hip.download_f32(&y2, 1).unwrap()[0].to_bits());
                }
                let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                (
                    bits(hip.download_f32(&logits, n).unwrap()),
                    bits(hip.download_f32(&probs, n).unwrap()),
                    hip.download_i32(&ids, k).unwrap(),
                    bits(hip.download_f32(&wts, k).unwrap()),
                    host.0,
                    host.1,
                    host.2,
                    rc.take(&hip).unwrap(),
                    gates,
                )
            };
            let (a, b) = (run(false), run(true));
            assert_eq!(a.4.len(), 3 * k);
            assert_eq!(
                a.7.iter().sum::<u64>(),
                3 * k as u64,
                "every routed slot counted once"
            );
            assert_eq!(a, b, "{n} experts, top {k}, norm {norm}, {e} inputs");
        }
    }

    // covers S19-R148
    #[test]
    fn a_q8_0_pair_on_one_row_equals_two_single_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let mut seed = 99u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8
        };
        // 512 x 2,048 and the others pad the pair's grid (1,024, 1,022, 1,536 and 2,048 blocks: S19-R148), 1,024 rows the
        // single launch's (512 blocks)
        for &(n_in, n_out) in &[
            (1024usize, 64usize),
            (2560, 640),
            (4096, 96),
            (2048, 512),
            (2048, 511),
            (1024, 768),
            (2048, 1024),
        ] {
            let blocks = n_in / 32 * n_out;
            let mk_w = |next: &mut dyn FnMut() -> u8| -> Vec<u8> {
                let mut w = Vec::with_capacity(blocks * 34);
                for _ in 0..blocks {
                    // a finite half scale (exponent bits kept below 0x7c), then 32 random int8 quants
                    let d = (u16::from(next() & 0x3b) << 8) | u16::from(next());
                    w.extend_from_slice(&d.to_le_bytes());
                    for _ in 0..32 {
                        w.push(next());
                    }
                }
                w
            };
            let (wa, wb) = (mk_w(&mut next), mk_w(&mut next));
            let (ba, bb) = (hip.buffer(&wa).unwrap(), hip.buffer(&wb).unwrap());
            let x: Vec<f32> = (0..n_in)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
                .collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let q = hip.alloc(Hip::q8_1_bytes(n_in, 1)).unwrap();
            hip.quantize_q8_1_native(&xb, &q, n_in).unwrap();
            let (s1, s2) = (
                f32_buffer(&hip, n_out).unwrap(),
                f32_buffer(&hip, n_out).unwrap(),
            );
            let (p1, p2) = (
                f32_buffer(&hip, n_out).unwrap(),
                f32_buffer(&hip, n_out).unwrap(),
            );
            hip.mmvq_pre(GgmlType::Q8_0, &ba, 0, &q, &s1, n_in, n_out)
                .unwrap();
            hip.mmvq_pre(GgmlType::Q8_0, &bb, 0, &q, &s2, n_in, n_out)
                .unwrap();
            hip.mmvq_pair_pre(
                GgmlType::Q8_0,
                (&ba, &bb),
                &q,
                (&p1, &p2),
                n_in,
                (n_out, n_out),
            )
            .unwrap();
            hip.sync().unwrap();
            for (a, b) in [(&s1, &p1), (&s2, &p2)] {
                assert_eq!(
                    hip.download(a, n_out * 4).unwrap(),
                    hip.download(b, n_out * 4).unwrap(),
                    "n_in {n_in} n_out {n_out}"
                );
            }
        }
    }

    #[test]
    fn a_ternary_bonsai_pair_on_one_row_equals_two_single_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let mut seed = 4242u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8
        };
        // PQ2_0: a half scale and 32 bytes of 2-bit codes per 128 values; Q2_0: a half scale and 16 bytes per 64 values.
        // n_out 67 and 66 + 11 are not divisible by the rows per workgroup: the call runs the two matrices singly; the other
        // shapes pair two matrices with different row counts (qkv with z).
        for &(kind, group, bytes) in &[
            (GgmlType::Pq2_0, 128usize, 34usize),
            (GgmlType::Q2_0, 64, 18),
        ] {
            for &(n_in, n_out, n_out2) in &[
                (1024usize, 64usize, 64usize),
                (5120, 640, 384),
                (2560, 96, 160),
                (1280, 67, 67),
                (1280, 66, 11),
            ] {
                let mk_w = |next: &mut dyn FnMut() -> u8, rows: usize| -> Vec<u8> {
                    let blocks = n_in / group * rows;
                    let mut w = Vec::with_capacity(blocks * bytes);
                    for _ in 0..blocks {
                        let d = (u16::from(next() & 0x3b) << 8) | u16::from(next());
                        w.extend_from_slice(&d.to_le_bytes());
                        for _ in 0..bytes - 2 {
                            w.push(next());
                        }
                    }
                    w
                };
                let (wa, wb) = (mk_w(&mut next, n_out), mk_w(&mut next, n_out2));
                let (ba, bb) = (hip.buffer(&wa).unwrap(), hip.buffer(&wb).unwrap());
                let x: Vec<f32> = (0..n_in)
                    .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
                    .collect();
                let xb = f32_buffer_of(&hip, &x).unwrap();
                let q = hip.alloc(Hip::q8_1_bytes(n_in, 1)).unwrap();
                hip.quantize_q8_1_native(&xb, &q, n_in).unwrap();
                let mk = |n: usize| f32_buffer(&hip, n).unwrap();
                let (s1, s2, p1, p2) = (mk(n_out), mk(n_out2), mk(n_out), mk(n_out2));
                hip.mmvq_pre(kind, &ba, 0, &q, &s1, n_in, n_out).unwrap();
                hip.mmvq_pre(kind, &bb, 0, &q, &s2, n_in, n_out2).unwrap();
                hip.mmvq_pair_pre(kind, (&ba, &bb), &q, (&p1, &p2), n_in, (n_out, n_out2))
                    .unwrap();
                hip.sync().unwrap();
                for (a, b, n) in [(&s1, &p1, n_out), (&s2, &p2, n_out2)] {
                    let (single, pair) = (
                        hip.download(a, n * 4).unwrap(),
                        hip.download(b, n * 4).unwrap(),
                    );
                    assert!(single.iter().any(|&v| v != 0), "{kind:?} all zero");
                    assert_eq!(single, pair, "{kind:?} n_in {n_in} rows {n_out}+{n_out2}");
                }
            }
        }
    }

    // covers S17-R009
    #[test]
    fn a_ternary_bonsai_triple_on_one_row_equals_three_single_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let mut seed = 777u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8
        };
        // q (with its gate), k and v of an attention layer, and shapes whose rows do not divide the rows per workgroup (the call then runs
        // the three matrices singly)
        for &(kind, group, bytes) in &[
            (GgmlType::Pq2_0, 128usize, 34usize),
            (GgmlType::Q2_0, 64, 18),
        ] {
            for &(n_in, rows) in &[
                (5120usize, [12288usize, 1024, 1024]),
                (2560, [640, 96, 160]),
                (1024, [64, 64, 64]),
                (1280, [67, 67, 67]),
                (1280, [66, 11, 8]),
            ] {
                let mk_w = |next: &mut dyn FnMut() -> u8, rows: usize| -> Vec<u8> {
                    let blocks = n_in / group * rows;
                    let mut w = Vec::with_capacity(blocks * bytes);
                    for _ in 0..blocks {
                        let d = (u16::from(next() & 0x3b) << 8) | u16::from(next());
                        w.extend_from_slice(&d.to_le_bytes());
                        for _ in 0..bytes - 2 {
                            w.push(next());
                        }
                    }
                    w
                };
                let ws: Vec<Vec<u8>> = rows.iter().map(|&r| mk_w(&mut next, r)).collect();
                let bufs: Vec<Buffer> = ws.iter().map(|w| hip.buffer(w).unwrap()).collect();
                let x: Vec<f32> = (0..n_in)
                    .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
                    .collect();
                let xb = f32_buffer_of(&hip, &x).unwrap();
                let q = hip.alloc(Hip::q8_1_bytes(n_in, 1)).unwrap();
                hip.quantize_q8_1_native(&xb, &q, n_in).unwrap();
                let mk = |n: usize| f32_buffer(&hip, n).unwrap();
                let singles: Vec<Buffer> = rows.iter().map(|&r| mk(r)).collect();
                let triples: Vec<Buffer> = rows.iter().map(|&r| mk(r)).collect();
                for i in 0..3 {
                    hip.mmvq_pre(kind, &bufs[i], 0, &q, &singles[i], n_in, rows[i])
                        .unwrap();
                }
                hip.mmvq_triple_pre(
                    kind,
                    [&bufs[0], &bufs[1], &bufs[2]],
                    &q,
                    [&triples[0], &triples[1], &triples[2]],
                    n_in,
                    rows,
                )
                .unwrap();
                hip.sync().unwrap();
                for i in 0..3 {
                    let (single, triple) = (
                        hip.download(&singles[i], rows[i] * 4).unwrap(),
                        hip.download(&triples[i], rows[i] * 4).unwrap(),
                    );
                    assert!(single.iter().any(|&v| v != 0), "{kind:?} all zero");
                    assert_eq!(
                        single, triple,
                        "{kind:?} n_in {n_in} rows {rows:?} matrix {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_f32_pair_equals_two_single_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        for &(n_in, n_out, rows) in &[(5120usize, 48usize, 1usize), (64, 7, 3), (2560, 16, 4)] {
            let val = |i: usize, salt: usize| {
                (((i * 2_654_435_761 + salt * 40_503) >> 7) % 2001) as f32 / 700.0 - 1.4
            };
            let wa: Vec<f32> = (0..n_in * n_out).map(|i| val(i, 1)).collect();
            let wb: Vec<f32> = (0..n_in * n_out).map(|i| val(i, 2)).collect();
            let x: Vec<f32> = (0..n_in * rows).map(|i| val(i, 3)).collect();
            let (ba, bb, xb) = (
                f32_buffer_of(&hip, &wa).unwrap(),
                f32_buffer_of(&hip, &wb).unwrap(),
                f32_buffer_of(&hip, &x).unwrap(),
            );
            let mk = || f32_buffer(&hip, n_out * rows).unwrap();
            let (s1, s2, p1, p2) = (mk(), mk(), mk(), mk());
            hip.matvec_f32_fast_rows(&ba, &xb, &s1, n_in, n_out, rows)
                .unwrap();
            hip.matvec_f32_fast_rows(&bb, &xb, &s2, n_in, n_out, rows)
                .unwrap();
            hip.matvec_f32_fast_pair_rows((&ba, &bb), &xb, (&p1, &p2), n_in, n_out, rows)
                .unwrap();
            hip.sync().unwrap();
            for (a, b) in [(&s1, &p1), (&s2, &p2)] {
                let (single, pair) = (
                    hip.download(a, n_out * rows * 4).unwrap(),
                    hip.download(b, n_out * rows * 4).unwrap(),
                );
                assert!(single.iter().any(|&v| v != 0), "all zero");
                assert_eq!(single, pair, "n_in {n_in} n_out {n_out} rows {rows}");
            }
        }
    }

    #[test]
    fn the_hc_up_sum_inject_launch_equals_the_up_matvec_then_the_sum_inject_launch() {
        let Some(hip) = hip() else { return };
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8
        };
        for &(e, rank) in &[(256usize, 64usize), (2560, 320), (2560, 512)] {
            let h = 4usize;
            let rows = e * h;
            let blocks = rows * rank / 32;
            let mut w = Vec::with_capacity(blocks * 34);
            for _ in 0..blocks {
                let d = (u16::from(next() & 0x2f) << 8) | u16::from(next());
                w.extend_from_slice(&d.to_le_bytes());
                for _ in 0..32 {
                    w.push(next());
                }
            }
            let wb = hip.buffer(&w).unwrap();
            let x: Vec<f32> = (0..rank)
                .map(|i| ((i * 29 % 97) as f32 - 48.0) / 9.0)
                .collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let q = hip.alloc(Hip::q8_1_bytes(rank, 1)).unwrap();
            hip.quantize_q8_1_native(&xb, &q, rank).unwrap();
            let xn: Vec<f32> = (0..rows)
                .map(|i| ((i * 13 % 211) as f32 - 100.0) / 31.0)
                .collect();
            let xnb = f32_buffer_of(&hip, &xn).unwrap();
            // BF16 inject weights: finite values from random 16-bit patterns with a small exponent
            let mut inj = Vec::new();
            for _ in 0..4 * rows {
                let b = (u16::from(next() & 0x3f) << 8) | u16::from(next());
                inj.extend_from_slice(&b.to_le_bytes());
            }
            let ib = hip.buffer(&inj).unwrap();
            let gate = f32_buffer(&hip, rows).unwrap();
            let (o1, y1) = (f32_buffer(&hip, e).unwrap(), f32_buffer(&hip, 4).unwrap());
            let (o2, y2) = (f32_buffer(&hip, e).unwrap(), f32_buffer(&hip, 4).unwrap());
            hip.mmvq_pre(GgmlType::Q8_0, &wb, 0, &q, &gate, rank, rows)
                .unwrap();
            hip.hc_sum_inject(&xnb, &gate, e, h, &o1, &ib, &y1, 4)
                .unwrap();
            hip.hc_up_sum_inject(&wb, &q, &xnb, &o2, (e, h, rank), &ib, &y2, 4)
                .unwrap();
            hip.sync().unwrap();
            assert_eq!(
                hip.download(&o1, e * 4).unwrap(),
                hip.download(&o2, e * 4).unwrap(),
                "out, e {e} rank {rank}"
            );
            assert_eq!(
                hip.download(&y1, 16).unwrap(),
                hip.download(&y2, 16).unwrap(),
                "inject, e {e} rank {rank}"
            );
        }
    }

    #[test]
    #[ignore = "hand-run timing"]
    fn hc_up_sum_inject_timing() {
        let Some(hip) = hip() else { return };
        let (e, h, rank) = (2560usize, 4usize, 320usize);
        let rows = e * h;
        let w = vec![0x11u8; rows * rank / 32 * 34];
        let mut wv = w.clone();
        for b in wv.chunks_mut(34) {
            b[0] = 0;
            b[1] = 0x2c; // a finite half scale
        }
        let wb = hip.buffer(&wv).unwrap();
        let x: Vec<f32> = (0..rank).map(|i| (i % 7) as f32 - 3.0).collect();
        let xb = f32_buffer_of(&hip, &x).unwrap();
        let q = hip.alloc(Hip::q8_1_bytes(rank, 1)).unwrap();
        hip.quantize_q8_1_native(&xb, &q, rank).unwrap();
        let xn = f32_buffer_of(&hip, &vec![0.5f32; rows]).unwrap();
        let ib = hip.buffer(&vec![0x3cu8; 4 * rows * 2]).unwrap();
        let gate = f32_buffer(&hip, rows).unwrap();
        let (o1, y1) = (f32_buffer(&hip, e).unwrap(), f32_buffer(&hip, 4).unwrap());
        for round in 0..2 {
            let n = 2000;
            let t = std::time::Instant::now();
            for _ in 0..n {
                hip.mmvq_pre(GgmlType::Q8_0, &wb, 0, &q, &gate, rank, rows)
                    .unwrap();
            }
            hip.sync().unwrap();
            let a = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            let t = std::time::Instant::now();
            for _ in 0..n {
                hip.hc_sum_inject(&xn, &gate, e, h, &o1, &ib, &y1, 4)
                    .unwrap();
            }
            hip.sync().unwrap();
            let b = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            let t = std::time::Instant::now();
            for _ in 0..n {
                hip.hc_up_sum_inject(&wb, &q, &xn, &o1, (e, h, rank), &ib, &y1, 4)
                    .unwrap();
            }
            hip.sync().unwrap();
            let c = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            if round == 1 {
                println!("up {a:.1} us, sum_inject {b:.1} us, fused {c:.1} us");
            }
        }
    }

    #[test]
    fn the_conv_gates_l2_launch_equals_the_conv_gates_then_the_l2_scale_launch() {
        let Some(hip) = hip() else { return };
        let mut seed = 5u32;
        let mut rnd = |scale: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((seed >> 8) % 20001) as f32 - 10000.0) / 10000.0 * scale
        };
        for &(channels, l2_heads, nscale, nv) in &[
            (1280usize, 4usize, 2usize, 8usize),
            (4096 + 2048, 32, 16, 32),
        ] {
            let kernel = 4usize;
            let mk = |v: Vec<f32>| f32_buffer_of(&hip, &v).unwrap();
            let state: Vec<f32> = (0..(kernel - 1) * channels).map(|_| rnd(1.0)).collect();
            let qkv: Vec<f32> = (0..channels).map(|_| rnd(2.0)).collect();
            let cw: Vec<f32> = (0..channels * kernel).map(|_| rnd(0.5)).collect();
            let braw: Vec<f32> = (0..nv).map(|_| rnd(3.0)).collect();
            let araw: Vec<f32> = (0..nv).map(|_| rnd(3.0)).collect();
            let dt: Vec<f32> = (0..nv).map(|_| rnd(1.0)).collect();
            let a: Vec<f32> = (0..nv).map(|_| rnd(1.0)).collect();
            let (st1, st2) = (mk(state.clone()), mk(state));
            let (qb, cb) = (mk(qkv), mk(cw));
            let (bb, ab, db, avb) = (mk(braw), mk(araw), mk(dt), mk(a));
            let (o1, o2) = (
                f32_buffer(&hip, channels).unwrap(),
                f32_buffer(&hip, channels).unwrap(),
            );
            let (be1, g1) = (f32_buffer(&hip, nv).unwrap(), f32_buffer(&hip, nv).unwrap());
            let (be2, g2) = (f32_buffer(&hip, nv).unwrap(), f32_buffer(&hip, nv).unwrap());
            hip.gdn_conv_gates_rows(
                (&st1, &qb, &cb, &o1),
                (channels, kernel),
                (&bb, &ab, &db, &avb, &be1, &g1),
                nv,
                1,
            )
            .unwrap();
            hip.gdn_l2_scale_rows(&o1, l2_heads, 128, 1e-6, channels, 1, nscale, 0.0884)
                .unwrap();
            hip.gdn_conv_gates_l2(
                (&st2, &qb, &cb, &o2),
                (channels, kernel),
                (&bb, &ab, &db, &avb, &be2, &g2),
                nv,
                (l2_heads, 1e-6, nscale, 0.0884),
            )
            .unwrap();
            hip.sync().unwrap();
            for (x, y, what) in [
                (&o1, &o2, "conv_out"),
                (&st1, &st2, "state"),
                (&be1, &be2, "beta"),
                (&g1, &g2, "g"),
            ] {
                let len = x.bytes();
                assert_eq!(
                    hip.download(x, len).unwrap(),
                    hip.download(y, len).unwrap(),
                    "{what}, channels {channels}"
                );
            }
        }
    }

    #[test]
    fn the_row_parallel_conv_of_a_prompt_chunk_equals_the_rows_one_at_a_time() {
        let Some(hip) = hip() else { return };
        let mut seed = 11u32;
        let mut rnd = |scale: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((seed >> 8) % 20001) as f32 - 10000.0) / 10000.0 * scale
        };
        let (channels, kernel, nv) = (1280usize, 4usize, 8usize);
        for rows in [16usize, 20, 70] {
            let mk = |v: &[f32]| f32_buffer_of(&hip, v).unwrap();
            let state: Vec<f32> = (0..(kernel - 1) * channels).map(|_| rnd(1.0)).collect();
            let qkv: Vec<f32> = (0..rows * channels).map(|_| rnd(2.0)).collect();
            let cw: Vec<f32> = (0..channels * kernel).map(|_| rnd(0.5)).collect();
            let braw: Vec<f32> = (0..rows * nv).map(|_| rnd(3.0)).collect();
            let araw: Vec<f32> = (0..rows * nv).map(|_| rnd(3.0)).collect();
            let dt: Vec<f32> = (0..nv).map(|_| rnd(1.0)).collect();
            let a: Vec<f32> = (0..nv).map(|_| rnd(1.0)).collect();
            let (st_par, st_seq) = (mk(&state), mk(&state));
            let (cb, db, avb) = (mk(&cw), mk(&dt), mk(&a));
            let out_par = f32_buffer(&hip, rows * channels).unwrap();
            let (be_par, g_par) = (
                f32_buffer(&hip, rows * nv).unwrap(),
                f32_buffer(&hip, rows * nv).unwrap(),
            );
            hip.gdn_conv_gates_rows(
                (&st_par, &mk(&qkv), &cb, &out_par),
                (channels, kernel),
                (&mk(&braw), &mk(&araw), &db, &avb, &be_par, &g_par),
                nv,
                rows,
            )
            .unwrap();
            let (mut out_seq, mut be_seq, mut g_seq) = (Vec::new(), Vec::new(), Vec::new());
            for r in 0..rows {
                let one = f32_buffer(&hip, channels).unwrap();
                let (be, g) = (f32_buffer(&hip, nv).unwrap(), f32_buffer(&hip, nv).unwrap());
                hip.gdn_conv_gates_rows(
                    (
                        &st_seq,
                        &mk(&qkv[r * channels..(r + 1) * channels]),
                        &cb,
                        &one,
                    ),
                    (channels, kernel),
                    (
                        &mk(&braw[r * nv..(r + 1) * nv]),
                        &mk(&araw[r * nv..(r + 1) * nv]),
                        &db,
                        &avb,
                        &be,
                        &g,
                    ),
                    nv,
                    1,
                )
                .unwrap();
                hip.sync().unwrap();
                out_seq.extend(hip.download(&one, one.bytes()).unwrap());
                be_seq.extend(hip.download(&be, be.bytes()).unwrap());
                g_seq.extend(hip.download(&g, g.bytes()).unwrap());
            }
            hip.sync().unwrap();
            for (got, want, what) in [
                (
                    hip.download(&out_par, out_par.bytes()).unwrap(),
                    out_seq,
                    "conv_out",
                ),
                (
                    hip.download(&st_par, st_par.bytes()).unwrap(),
                    hip.download(&st_seq, st_seq.bytes()).unwrap(),
                    "state",
                ),
                (
                    hip.download(&be_par, be_par.bytes()).unwrap(),
                    be_seq,
                    "beta",
                ),
                (hip.download(&g_par, g_par.bytes()).unwrap(), g_seq, "g"),
            ] {
                assert_eq!(got, want, "{what}, rows {rows}");
            }
        }
    }

    #[test]
    fn the_delta_launch_with_the_norm_gate_epilogue_equals_the_two_launches() {
        let Some(hip) = hip() else { return };
        let mut seed = 77u32;
        let mut rnd = |scale: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((seed >> 8) % 20001) as f32 - 10000.0) / 10000.0 * scale
        };
        for &(n_v, n_k) in &[(4usize, 2usize), (32, 16)] {
            let head = 128usize;
            let key = n_k * head;
            let stride = 2 * key + n_v * head;
            let mk = |v: Vec<f32>| f32_buffer_of(&hip, &v).unwrap();
            let state: Vec<f32> = (0..n_v * head * head).map(|_| rnd(0.3)).collect();
            let conv: Vec<f32> = (0..stride).map(|_| rnd(1.0)).collect();
            let g: Vec<f32> = (0..n_v).map(|_| rnd(1.0) - 0.5).collect();
            let beta: Vec<f32> = (0..n_v).map(|_| rnd(0.5) + 0.5).collect();
            let z: Vec<f32> = (0..n_v * head).map(|_| rnd(3.0)).collect();
            let normw: Vec<f32> = (0..head).map(|_| rnd(1.0) + 1.0).collect();
            let (s1, s2) = (mk(state.clone()), mk(state));
            let (cb, gb, bb, zb, nb) = (mk(conv), mk(g), mk(beta), mk(z), mk(normw));
            let delta = f32_buffer(&hip, n_v * head).unwrap();
            let (o1, o2) = (
                f32_buffer(&hip, n_v * head).unwrap(),
                f32_buffer(&hip, n_v * head).unwrap(),
            );
            for sigmoid in [true, false] {
                hip.gdn_delta_rows(
                    &s1,
                    &cb,
                    (0, key, 2 * key),
                    stride,
                    &gb,
                    &bb,
                    &delta,
                    n_v,
                    n_k,
                    head,
                    1,
                )
                .unwrap();
                hip.gdn_norm_gate_rows(&delta, &zb, &nb, 1e-6, n_v, head, sigmoid, &o1, 1)
                    .unwrap();
                hip.gdn_delta_norm_gate(
                    (&s2, &cb),
                    (0, key, 2 * key, stride),
                    (&gb, &bb, &zb, &nb),
                    (1e-6, sigmoid),
                    &o2,
                    (n_v, n_k),
                )
                .unwrap();
                hip.sync().unwrap();
                assert_eq!(
                    hip.download(&o1, n_v * head * 4).unwrap(),
                    hip.download(&o2, n_v * head * 4).unwrap(),
                    "out, n_v {n_v} sigmoid {sigmoid}"
                );
                assert_eq!(
                    hip.download(&s1, n_v * head * head * 4).unwrap(),
                    hip.download(&s2, n_v * head * head * 4).unwrap(),
                    "state, n_v {n_v} sigmoid {sigmoid}"
                );
            }
        }
    }

    #[test]
    fn the_device_opens_and_reports_its_name() {
        let Some(hip) = hip() else { return };
        let info = hip.info();
        assert!(!info.name.is_empty(), "{info:?}");
        assert!(info.total_bytes > 0, "{info:?}");
        eprintln!(
            "HIP device: {} ({} MiB total, {} MiB free)",
            info.name,
            info.total_bytes >> 20,
            info.free_bytes >> 20
        );
    }

    #[test]
    fn buffers_round_trip() {
        let Some(hip) = hip() else { return };
        let b = f32_buffer_of(&hip, &[1.5, -2.25, 0.0, 7.0]).expect("upload");
        let got = hip.download_f32(&b, 4).expect("download");
        assert_eq!(got, vec![1.5, -2.25, 0.0, 7.0]);
    }

    /// The fast BF16 matvec's arithmetic, on the host: thread `t` of a 128-thread row sums the 16-byte groups `t`,
    /// `t + 128`, ... (eight fmas each, the activation rounded to BF16), each wave of 32 is reduced by the XOR tree, and the
    /// four wave sums are added `(w0 + w1) + (w2 + w3)`. The one-wave-per-row kernel for short rows must give these bits.
    fn bf16_fast_row_reference(w: &[u16], x: &[f32]) -> f32 {
        let n8 = x.len() / 8;
        let bf = |b: u16| f32::from_bits(u32::from(b) << 16);
        let mut per_thread = [0.0f32; 128];
        for (t, acc) in per_thread.iter_mut().enumerate() {
            let mut i = t;
            while i < n8 {
                for k in 0..8 {
                    let xv = bf(strata_gguf::f32_to_bf16(x[i * 8 + k]));
                    *acc = bf(w[i * 8 + k]).mul_add(xv, *acc);
                }
                i += 128;
            }
        }
        let wave = |lanes: &[f32]| {
            let mut v = lanes.to_vec();
            for off in [16usize, 8, 4, 2, 1] {
                v = (0..32).map(|l| v[l] + v[l ^ off]).collect();
            }
            v[0]
        };
        let w: Vec<f32> = per_thread.chunks(32).map(wave).collect();
        (w[0] + w[1]) + (w[2] + w[3])
    }

    // covers S19-R135
    #[test]
    fn the_fast_bf16_matvec_keeps_its_reduction_order_for_short_and_long_rows() {
        let Some(hip) = hip() else { return };
        let mut s = 0x9E37_79B9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        // short rows (one wave per row: groups of 8 up to 128 per row, n_out not a multiple of the 4 rows per block),
        // mid rows (one wave per two rows, 129..256 groups and 256..4,096 outputs: S19-R135; 1,032 has one second group,
        // 2,048 the QSA indexer's query projection, odd n_out leaves a wave's second row empty) and rows past the limits (the
        // 128-thread kernel)
        for (n_in, n_out, rows) in [
            (96usize, 5usize, 2usize),
            (320, 41, 2),
            (1024, 9, 2),
            (1032, 3, 2),
            (1032, 257, 1),
            (1544, 301, 2),
            (2048, 513, 2),
            (2048, 128, 1),
            (2056, 300, 1),
            (2560, 7, 1),
        ] {
            let w: Vec<u16> = (0..n_in * n_out)
                .map(|_| strata_gguf::f32_to_bf16(next() * 0.2))
                .collect();
            let x: Vec<f32> = (0..n_in * rows).map(|_| next() * 3.0).collect();
            let wb = hip
                .buffer(&w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
                .expect("w");
            let xb = f32_buffer_of(&hip, &x).expect("x");
            let yb = f32_buffer(&hip, n_out * rows).expect("y");
            hip.matvec_half_fast_rows(GgmlType::Bf16, &wb, &xb, &yb, n_in, n_out, rows)
                .expect("launch");
            let got = hip.download_f32(&yb, n_out * rows).expect("y");
            for r in 0..rows {
                for o in 0..n_out {
                    let want = bf16_fast_row_reference(
                        &w[o * n_in..(o + 1) * n_in],
                        &x[r * n_in..(r + 1) * n_in],
                    );
                    assert_eq!(
                        got[r * n_out + o].to_bits(),
                        want.to_bits(),
                        "n_in {n_in} n_out {n_out} row {r} out {o}: {} vs {want}",
                        got[r * n_out + o]
                    );
                }
            }
        }
    }

    #[test]
    fn the_device_gate_scalars_equal_the_host_formula_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let mut s = 0xC0FF_EE11u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let (nv, rows) = (32usize, 3usize);
        // beta_raw over a wide range, alpha_raw crossing the softplus identity branch at 20
        let braw: Vec<f32> = (0..nv * rows).map(|_| next() * 12.0).collect();
        let araw: Vec<f32> = (0..nv * rows).map(|_| next() * 25.0).collect();
        let dt: Vec<f32> = (0..nv).map(|_| next() * 2.0).collect();
        let a: Vec<f32> = (0..nv).map(|_| -next().abs() * 3.0 - 0.01).collect();
        let b = |v: &[f32]| f32_buffer_of(&hip, v).expect("upload");
        let (bb, ab, db, aa) = (b(&braw), b(&araw), b(&dt), b(&a));
        let (beta, g) = (
            f32_buffer(&hip, nv * rows).expect("beta"),
            f32_buffer(&hip, nv * rows).expect("g"),
        );
        hip.gdn_gates_rows(&bb, &ab, &db, &aa, &beta, &g, nv, rows)
            .expect("launch");
        let (got_beta, got_g) = (
            hip.download_f32(&beta, nv * rows).expect("beta"),
            hip.download_f32(&g, nv * rows).expect("g"),
        );
        let ulps =
            |x: f32, y: f32| (i64::from(x.to_bits() as i32) - i64::from(y.to_bits() as i32)).abs();
        let mut worst = 0;
        for r in 0..rows {
            for h in 0..nv {
                let at = r * nv + h;
                let want_beta = 1.0 / (1.0 + (-braw[at]).exp());
                let xx = araw[at] + dt[h];
                let sp = if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
                let want_g = sp * a[h];
                worst = worst
                    .max(ulps(got_beta[at], want_beta))
                    .max(ulps(got_g[at], want_g));
                assert!(
                    ulps(got_beta[at], want_beta) <= 4,
                    "beta {} vs {want_beta}",
                    got_beta[at]
                );
                assert!(ulps(got_g[at], want_g) <= 4, "g {} vs {want_g}", got_g[at]);
            }
        }
        eprintln!(
            "device gate scalars: worst difference {worst} ulp over {} values",
            2 * nv * rows
        );
    }

    fn rand_floats(seed: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn the_fused_launches_equal_the_launches_they_replace_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let n = 640usize;
        let blocks = n / 32;
        let (g0, u0) = (rand_floats(7, n, 6.0), rand_floats(9, n, 3.0));
        let bufs = |v: &[f32]| f32_buffer_of(&hip, v).expect("upload");
        let q = |what: &str| {
            (
                hip.alloc(blocks * 2).expect(what),
                hip.alloc(blocks * 32).expect(what),
            )
        };
        // silu(gate) * up, then Q8_0
        let (ga, ua) = (bufs(&g0), bufs(&u0));
        let (da, qa) = q("a");
        hip.silu_mul(&ga, &ua, n).expect("silu_mul");
        hip.quantize_q8_0(&ga, &da, &qa, n).expect("quantize");
        let (gb, ub) = (bufs(&g0), bufs(&u0));
        let (db, qb) = q("b");
        hip.silu_mul_quant(&gb, &ub, n, &db, &qb).expect("fused");
        assert_eq!(
            hip.download(&ga, n * 4).expect("d"),
            hip.download(&gb, n * 4).expect("d")
        );
        assert_eq!(
            hip.download(&da, blocks * 2).expect("d"),
            hip.download(&db, blocks * 2).expect("d")
        );
        assert_eq!(
            hip.download(&qa, n).expect("d"),
            hip.download(&qb, n).expect("d")
        );
        // silu(x * scale), then Q8_0
        let (xa, xb) = (bufs(&g0), bufs(&g0));
        let (dc, qc) = q("c");
        let (dd, qd) = q("d");
        hip.silu_scale(&xa, n, 0.25).expect("silu_scale");
        hip.quantize_q8_0(&xa, &dc, &qc, n).expect("quantize");
        hip.silu_scale_quant(&xb, n, 0.25, &dd, &qd).expect("fused");
        assert_eq!(
            hip.download(&xa, n * 4).expect("d"),
            hip.download(&xb, n * 4).expect("d")
        );
        assert_eq!(
            hip.download(&dc, blocks * 2).expect("d"),
            hip.download(&dd, blocks * 2).expect("d")
        );
        assert_eq!(
            hip.download(&qc, n).expect("d"),
            hip.download(&qd, n).expect("d")
        );
    }

    #[test]
    fn the_fused_l2_and_scale_equal_the_separate_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        // 3 q heads then 3 k heads of 128 values, two token rows with a stride past the heads
        let (nk, cols, rows, stride) = (3usize, 128usize, 2usize, 6 * 128 + 64);
        let v = rand_floats(11, rows * stride, 4.0);
        let (a, b) = (
            f32_buffer_of(&hip, &v).expect("a"),
            f32_buffer_of(&hip, &v).expect("b"),
        );
        let scale = 1.0 / (cols as f32).sqrt();
        hip.gdn_l2_rows(&a, 0, nk, cols, 1e-6, stride, rows)
            .expect("q");
        hip.gdn_l2_rows(&a, nk * cols, nk, cols, 1e-6, stride, rows)
            .expect("k");
        hip.gdn_scale_rows(&a, 0, nk * cols, scale, stride, rows)
            .expect("scale");
        hip.gdn_l2_scale_rows(&b, 2 * nk, cols, 1e-6, stride, rows, nk, scale)
            .expect("fused");
        assert_eq!(
            hip.download(&a, rows * stride * 4).expect("a"),
            hip.download(&b, rows * stride * 4).expect("b")
        );
    }

    #[test]
    fn a_shared_q8_1_row_gives_the_matvec_of_the_per_call_quantisation() {
        let Some(hip) = hip() else { return };
        for (kind, n_in, n_out) in [
            (GgmlType::Q6K, 512usize, 33usize),
            (GgmlType::Q4K, 768, 17),
            (GgmlType::Iq4Xs, 512, 9),
        ] {
            // arbitrary block bytes: both launches must read them identically, whatever they decode to
            let row = crate::mat::Mat::row_bytes_checked(kind, n_in).expect("row bytes");
            let w: Vec<u8> = rand_floats(100, row * n_out, 1.0)
                .iter()
                .map(|v| (v.to_bits() >> 8) as u8)
                .collect();
            let wb = hip.buffer(&w).expect("w");
            let x = f32_buffer_of(&hip, &rand_floats(5, n_in, 2.0)).expect("x");
            let scratch = hip.alloc(Hip::q8_1_bytes(n_in, 8)).expect("scratch");
            let (ya, yb) = (
                f32_buffer(&hip, n_out).expect("ya"),
                f32_buffer(&hip, n_out).expect("yb"),
            );
            hip.mmvq_at(kind, &wb, 0, &x, 0, &scratch, &ya, 0, n_in, n_out, 1)
                .expect("per call");
            let shared = hip.alloc(Hip::q8_1_bytes(n_in, 1)).expect("shared");
            hip.quantize_q8_1_native(&x, &shared, n_in)
                .expect("quantise");
            hip.mmvq_pre(kind, &wb, 0, &shared, &yb, n_in, n_out)
                .expect("pre");
            assert_eq!(
                hip.download(&ya, n_out * 4).expect("ya"),
                hip.download(&yb, n_out * 4).expect("yb"),
                "{}",
                kind.name()
            );
        }
    }

    // covers S11-R011: the input's offset counts bytes and the output's counts values
    #[test]
    fn a_native_matvec_takes_its_last_offsets_and_refuses_the_next() {
        let Some(hip) = hip() else { return };
        let (kind, n_in, n_out) = (GgmlType::Q8_0, 256usize, 64usize);
        let row: Vec<u8> = (0..n_in / 32)
            .flat_map(|b| {
                let q = (0..32).map(move |j| (b * 7 + j * 3) as u8);
                0x2E66u16.to_le_bytes().into_iter().chain(q)
            })
            .collect();
        let w = hip.buffer(&row.repeat(n_out)).expect("w");
        let x = f32_buffer_of(&hip, &rand_floats(5, 2 * n_in, 2.0)).expect("x");
        let y = f32_buffer(&hip, 2 * n_out).expect("y");
        let scratch = hip.alloc(Hip::q8_1_bytes(n_in, 8)).expect("scratch");
        let run = |x_off: usize, y_off: usize| {
            hip.mmvq_at(kind, &w, 0, &x, x_off, &scratch, &y, y_off, n_in, n_out, 1)
        };
        hip.fill_zero(&y, 2 * n_out).expect("zeros");
        run(n_in * 4, n_out).expect("the last offsets that fit");
        let got = hip.download_f32(&y, 2 * n_out).expect("y");
        assert!(got[..n_out].iter().all(|v| *v == 0.0), "written too early");
        assert!(got[n_out..].iter().all(|v| *v != 0.0), "not written");
        for y_off in [n_out + 1, 2 * n_out, 4 * n_out, usize::MAX] {
            assert!(
                matches!(run(0, y_off), Err(HipError::Invalid(_))),
                "{y_off}"
            );
        }
        for x_off in [n_in * 4 + 4, n_in * 8, usize::MAX - 3] {
            assert!(
                matches!(run(x_off, 0), Err(HipError::Invalid(_))),
                "{x_off}"
            );
        }
    }

    #[test]
    fn the_fused_hc_combine_norm_equals_the_two_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let (e, h, rows) = (320usize, 4usize, 3usize);
        let b = |seed: u32, n: usize, scale: f32| {
            f32_buffer_of(&hip, &rand_floats(seed, n, scale)).expect("upload")
        };
        let (res_a, res_b) = (b(21, rows * h * e, 3.0), b(21, rows * h * e, 3.0));
        let (blk, inj, norm) = (
            b(22, rows * e, 2.0),
            b(23, rows * h, 4.0),
            b(24, h * e, 1.5),
        );
        let (xn_a, xn_b) = (
            f32_buffer(&hip, rows * h * e).expect("xn a"),
            f32_buffer(&hip, rows * h * e).expect("xn b"),
        );
        hip.hc_combine_rows(&res_a, &blk, &inj, e, h, rows)
            .expect("combine");
        hip.hc_norm_rows(&res_a, &norm, e, h, 1e-6, &xn_a, rows)
            .expect("norm");
        hip.hc_combine_norm_rows(&res_b, &blk, &inj, &norm, e, h, 1e-6, &xn_b, rows)
            .expect("fused");
        let n = rows * h * e * 4;
        assert_eq!(
            hip.download(&res_a, n).expect("res a"),
            hip.download(&res_b, n).expect("res b")
        );
        assert_eq!(
            hip.download(&xn_a, n).expect("xn a"),
            hip.download(&xn_b, n).expect("xn b")
        );
    }

    // covers S19-R132 (the register path up to 2,048 values a stream, the loop past it, two token rows)
    // covers S19-R140 (its DPP f64 sum and Q8_1 max/sum against the two-launch path and the native quantiser's shuffles)
    #[test]
    fn the_combine_norm_q81_launch_writes_the_quantised_row_of_xn() {
        let Some(hip) = hip() else { return };
        for (e, h, rows) in [
            (512usize, 4usize, 1usize),
            (2048, 4, 1),
            (2048, 4, 2),
            (2304, 4, 2),
        ] {
            let b = |seed: u32, n: usize, scale: f32| {
                f32_buffer_of(&hip, &rand_floats(seed, n, scale)).expect("upload")
            };
            let streams = rows * h * e;
            let (res_a, res_b) = (b(31, streams, 3.0), b(31, streams, 3.0));
            let (blk, inj, norm) = (
                b(32, rows * e, 2.0),
                b(33, rows * h, 4.0),
                b(34, h * e, 1.5),
            );
            let (xn_a, xn_b) = (
                f32_buffer(&hip, streams).expect("xn a"),
                f32_buffer(&hip, streams).expect("xn b"),
            );
            let (qa, qb) = (
                hip.alloc(Hip::q8_1_rows_bytes(streams, 1)).expect("qa"),
                hip.alloc(Hip::q8_1_rows_bytes(streams, 1)).expect("qb"),
            );
            hip.hc_combine_norm_rows(&res_a, &blk, &inj, &norm, e, h, 1e-6, &xn_a, rows)
                .expect("two launches");
            hip.quantize_q8_1_native(&xn_a, &qa, streams)
                .expect("quantise");
            hip.hc_combine_norm_q81_rows(
                (&res_b, &blk, &inj, &norm),
                (e, h, 1e-6),
                (&xn_b, &qb),
                rows,
            )
            .expect("fused");
            let ctx = format!("e {e}, rows {rows}");
            assert_eq!(
                hip.download(&res_a, streams * 4).expect("res a"),
                hip.download(&res_b, streams * 4).expect("res b"),
                "{ctx}: residual"
            );
            assert_eq!(
                hip.download(&xn_a, streams * 4).expect("xn a"),
                hip.download(&xn_b, streams * 4).expect("xn b"),
                "{ctx}: xn"
            );
            let n = Hip::q8_1_rows_bytes(streams, 1);
            assert_eq!(
                hip.download(&qa, n).expect("qa"),
                hip.download(&qb, n).expect("qb"),
                "{ctx}: q8_1 row"
            );
        }
    }

    #[test]
    fn the_hc_sum_q81_launch_writes_the_quantised_row_of_its_output() {
        let Some(hip) = hip() else { return };
        let (e, h) = (512usize, 4usize);
        let b = |seed: u32, n: usize, scale: f32| {
            f32_buffer_of(&hip, &rand_floats(seed, n, scale)).expect("upload")
        };
        let (xn, gate) = (b(41, h * e, 3.0), b(42, h * e, 2.0));
        let (out_a, out_b) = (
            f32_buffer(&hip, e).expect("a"),
            f32_buffer(&hip, e).expect("b"),
        );
        let (qa, qb) = (
            hip.alloc(Hip::q8_1_rows_bytes(e, 1)).expect("qa"),
            hip.alloc(Hip::q8_1_rows_bytes(e, 1)).expect("qb"),
        );
        hip.hc_sum_rows(&xn, &gate, e, h, &out_a, 1).expect("sum");
        hip.quantize_q8_1_native(&out_a, &qa, e).expect("quantise");
        hip.hc_sum_q81((&xn, &gate), (e, h), (&out_b, &qb))
            .expect("fused");
        assert_eq!(
            hip.download(&out_a, e * 4).expect("a"),
            hip.download(&out_b, e * 4).expect("b")
        );
        let n = Hip::q8_1_rows_bytes(e, 1);
        assert_eq!(
            hip.download(&qa, n).expect("qa"),
            hip.download(&qb, n).expect("qb")
        );
    }

    // covers S19-R169
    #[test]
    fn the_hc_sum_triple_launch_equals_the_sum_then_the_triple_quantiser_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let h = 4usize;
        for e in [256usize, 2048, 4096] {
            let mut xs = rand_floats(51 + e as u32, h * e, 3.0);
            // one all-zero 256-block (the Q8_K zero-scale branch) and signed zeros
            for c in 0..h {
                xs[c * e..c * e + 256].fill(0.0);
                if e > 300 {
                    xs[c * e + 300] = -0.0;
                }
            }
            let xn = f32_buffer_of(&hip, &xs).expect("xn");
            let gate = f32_buffer_of(&hip, &rand_floats(61, h * e, 2.0)).expect("gate");
            for flags in 1..8u32 {
                let bufs = || {
                    (
                        f32_buffer(&hip, e).expect("out"),
                        hip.alloc(e / 32 * 2).expect("d8"),
                        hip.alloc(e).expect("q8"),
                        hip.alloc(Hip::q8_1_rows_bytes(e, 1)).expect("q81"),
                        hip.alloc(e / 256 * 4).expect("kd"),
                        hip.alloc(e).expect("kq"),
                    )
                };
                let a = bufs();
                let b = bufs();
                type Six = (Buffer, Buffer, Buffer, Buffer, Buffer, Buffer);
                type Picked<'a> = (
                    Option<(&'a Buffer, &'a Buffer)>,
                    Option<&'a Buffer>,
                    Option<(&'a Buffer, &'a Buffer)>,
                );
                fn pick(x: &Six, flags: u32) -> Picked<'_> {
                    (
                        (flags & 1 != 0).then_some((&x.1, &x.2)),
                        (flags & 2 != 0).then_some(&x.3),
                        (flags & 4 != 0).then_some((&x.4, &x.5)),
                    )
                }
                hip.hc_sum_rows(&xn, &gate, e, h, &a.0, 1).expect("sum");
                let (p80, p81, pk) = pick(&a, flags);
                hip.quantize_triple(&a.0, e, p80, p81, pk).expect("triple");
                let (p80, p81, pk) = pick(&b, flags);
                hip.hc_sum_quantize_triple((&xn, &gate), (e, h), &b.0, p80, p81, pk)
                    .expect("fused");
                let ctx = format!("e {e} flags {flags}");
                let same = |x: &Buffer, y: &Buffer, n: usize, what: &str| {
                    assert_eq!(
                        hip.download(x, n).expect("x"),
                        hip.download(y, n).expect("y"),
                        "{ctx}: {what}"
                    );
                };
                same(&a.0, &b.0, e * 4, "sum");
                if flags & 1 != 0 {
                    same(&a.1, &b.1, e / 32 * 2, "q8_0 scales");
                    same(&a.2, &b.2, e, "q8_0 quants");
                }
                if flags & 2 != 0 {
                    same(&a.3, &b.3, Hip::q8_1_rows_bytes(e, 1), "q8_1 row");
                }
                if flags & 4 != 0 {
                    same(&a.4, &b.4, e / 256 * 4, "q8_k scales");
                    same(&a.5, &b.5, e, "q8_k quants");
                }
            }
        }
        // a width that is not whole 256-blocks is refused
        let small = f32_buffer(&hip, 4 * 288).expect("small");
        let out = f32_buffer(&hip, 288).expect("out");
        let q81 = hip.alloc(Hip::q8_1_rows_bytes(288, 1)).expect("q81");
        assert!(
            hip.hc_sum_quantize_triple((&small, &small), (288, 4), &out, None, Some(&q81), None)
                .is_err()
        );
    }

    #[test]
    fn the_routed_pair_launch_equals_two_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        for kind in [
            GgmlType::Iq2S,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
            GgmlType::Iq4Xs,
            GgmlType::Q4K,
        ] {
            let (experts, used, n_in, n_out) = (40usize, 8usize, 2560usize, 640usize);
            let row = crate::mat::Mat::row_bytes_checked(kind, n_in).expect("row bytes");
            let per = row * n_out;
            let bytes = |seed: u32| -> Vec<u8> {
                rand_floats(seed, per * experts, 1.0)
                    .iter()
                    .map(|v| (v.to_bits() >> 8) as u8)
                    .collect()
            };
            let (w1, w2) = (
                hip.buffer(&bytes(1)).expect("w1"),
                hip.buffer(&bytes(2)).expect("w2"),
            );
            let x = f32_buffer_of(&hip, &rand_floats(3, n_in, 2.0)).expect("x");
            let (xd, xq) = (
                hip.alloc(n_in / 256 * 4).expect("xd"),
                hip.alloc(n_in).expect("xq"),
            );
            hip.quantize_q8_k(&x, &xd, &xq, n_in).expect("q8k");
            let ids: Vec<i32> = (0..used).map(|i| ((i * 5 + 1) % experts) as i32).collect();
            let idb = hip
                .buffer(
                    &ids.iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .expect("ids");
            // a pointer table per matrix (ADR 0021), as the placed model uses: each expert's address
            let table = |w: &Buffer| {
                hip.buffer(
                    &(0..experts)
                        .flat_map(|e| ((w.address() + e * per) as u64).to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .expect("table")
            };
            let (t1, t2) = (table(&w1), table(&w2));
            // SAFETY: the test's ids are `(i * 5 + 1) % experts`, in range for both matrices, the tables point to the
            // live expert rows of the 40-expert weight buffers, and the ids/activation/output buffers are sized.
            let sel = |w: &Buffer| unsafe {
                let t = if std::ptr::eq(w, &w1) { &t1 } else { &t2 };
                RowSel::rows(used, 0, 0, n_out)
                    .with_experts(&idb, 0, 1, per)
                    .with_table(t)
            };
            let ys: Vec<Buffer> = (0..4)
                .map(|_| f32_buffer(&hip, used * n_out).expect("y"))
                .collect();
            // SAFETY: the selections carry the checked test ids and live expert tables; the buffers are sized.
            unsafe {
                hip.matvec_rows(
                    kind,
                    &w1,
                    0,
                    RowsAct::Q8K(&xd, &xq),
                    &ys[0],
                    n_in,
                    n_out,
                    &sel(&w1),
                )
                .expect("gate");
                hip.matvec_rows(
                    kind,
                    &w2,
                    0,
                    RowsAct::Q8K(&xd, &xq),
                    &ys[1],
                    n_in,
                    n_out,
                    &sel(&w2),
                )
                .expect("up");
                hip.matvec_q8k_pair_rows(
                    kind,
                    (&w1, &w2),
                    (&xd, &xq),
                    (&ys[2], &ys[3]),
                    n_in,
                    n_out,
                    (&sel(&w1), &sel(&w2)),
                )
                .expect("pair");
            }
            let n = used * n_out * 4;
            assert_eq!(
                hip.download(&ys[0], n).expect("y0"),
                hip.download(&ys[2], n).expect("y2"),
                "{} gate",
                kind.name()
            );
            assert_eq!(
                hip.download(&ys[1], n).expect("y1"),
                hip.download(&ys[3], n).expect("y3"),
                "{} up",
                kind.name()
            );
        }
    }

    #[test]
    fn the_fused_hc_sum_and_inject_equal_the_two_launches_bit_for_bit() {
        let Some(hip) = hip() else { return };
        let (e, h, n_out) = (512usize, 4usize, 4usize);
        let he = h * e;
        let b = |seed: u32, n: usize, scale: f32| {
            f32_buffer_of(&hip, &rand_floats(seed, n, scale)).expect("upload")
        };
        let (xn, gate) = (b(31, he, 2.0), b(32, he, 3.0));
        let w16: Vec<u8> = rand_floats(33, he * n_out, 0.3)
            .iter()
            .flat_map(|v| strata_gguf::f32_to_bf16(*v).to_le_bytes())
            .collect();
        let w = hip.buffer(&w16).expect("w");
        let (out_a, out_b) = (
            f32_buffer(&hip, e).expect("a"),
            f32_buffer(&hip, e).expect("b"),
        );
        let (inj_a, inj_b) = (
            f32_buffer(&hip, n_out).expect("a"),
            f32_buffer(&hip, n_out).expect("b"),
        );
        hip.hc_sum_rows(&xn, &gate, e, h, &out_a, 1).expect("sum");
        hip.matvec_half_fast_rows(GgmlType::Bf16, &w, &xn, &inj_a, he, n_out, 1)
            .expect("inject");
        hip.hc_sum_inject(&xn, &gate, e, h, &out_b, &w, &inj_b, n_out)
            .expect("fused");
        assert_eq!(
            hip.download(&out_a, e * 4).expect("a"),
            hip.download(&out_b, e * 4).expect("b")
        );
        assert_eq!(
            hip.download(&inj_a, n_out * 4).expect("a"),
            hip.download(&inj_b, n_out * 4).expect("b")
        );
    }

    #[test]
    fn the_bf16_pair_and_the_conv_gates_launches_equal_the_launches_they_replace_bit_for_bit() {
        let Some(hip) = hip() else { return };
        // two BF16 matrices on the same activation row
        let (n_in, n_out, rows) = (2560usize, 32usize, 2usize);
        let bf = |seed: u32| -> Vec<u8> {
            rand_floats(seed, n_in * n_out, 0.3)
                .iter()
                .flat_map(|v| strata_gguf::f32_to_bf16(*v).to_le_bytes())
                .collect()
        };
        let (w1, w2) = (
            hip.buffer(&bf(41)).expect("w1"),
            hip.buffer(&bf(42)).expect("w2"),
        );
        let x = f32_buffer_of(&hip, &rand_floats(43, rows * n_in, 2.0)).expect("x");
        let ys: Vec<Buffer> = (0..4)
            .map(|_| f32_buffer(&hip, rows * n_out).expect("y"))
            .collect();
        hip.matvec_half_fast_rows(GgmlType::Bf16, &w1, &x, &ys[0], n_in, n_out, rows)
            .expect("a");
        hip.matvec_half_fast_rows(GgmlType::Bf16, &w2, &x, &ys[1], n_in, n_out, rows)
            .expect("b");
        hip.matvec_bf16_pair_rows((&w1, &w2), &x, (&ys[2], &ys[3]), n_in, n_out, rows)
            .expect("pair");
        let n = rows * n_out * 4;
        assert_eq!(
            hip.download(&ys[0], n).expect("y0"),
            hip.download(&ys[2], n).expect("y2")
        );
        assert_eq!(
            hip.download(&ys[1], n).expect("y1"),
            hip.download(&ys[3], n).expect("y3")
        );
        // the delta-net conv and the gate scalars
        let (channels, kernel, nv) = (700usize, 4usize, 32usize);
        let b = |seed: u32, n: usize, sc: f32| {
            f32_buffer_of(&hip, &rand_floats(seed, n, sc)).expect("buf")
        };
        let mk = || {
            (
                b(51, (kernel - 1) * channels, 1.0),
                b(52, rows * channels, 2.0),
                b(53, channels * kernel, 0.5),
                f32_buffer(&hip, rows * channels).expect("out"),
                b(54, rows * nv, 6.0),
                b(55, rows * nv, 12.0),
                f32_buffer(&hip, rows * nv).expect("beta"),
                f32_buffer(&hip, rows * nv).expect("g"),
            )
        };
        let (dt, a) = (b(56, nv, 2.0), b(57, nv, 1.0));
        let (s1, q1, c1, o1, br1, ar1, be1, g1) = mk();
        let (s2, q2, c2, o2, br2, ar2, be2, g2) = mk();
        hip.gdn_conv_rows(&s1, &q1, &c1, &o1, channels, kernel, rows)
            .expect("conv");
        hip.gdn_gates_rows(&br1, &ar1, &dt, &a, &be1, &g1, nv, rows)
            .expect("gates");
        hip.gdn_conv_gates_rows(
            (&s2, &q2, &c2, &o2),
            (channels, kernel),
            (&br2, &ar2, &dt, &a, &be2, &g2),
            nv,
            rows,
        )
        .expect("fused");
        for (x, y, len) in [
            (&o1, &o2, rows * channels),
            (&s1, &s2, (kernel - 1) * channels),
            (&be1, &be2, rows * nv),
            (&g1, &g2, rows * nv),
        ] {
            assert_eq!(
                hip.download(x, len * 4).expect("x"),
                hip.download(y, len * 4).expect("y")
            );
        }
    }

    #[test]
    #[ignore = "a 4M-value sweep, run by hand: cargo test -p strata-hip --lib -- --ignored gate_scalar_sweep --nocapture"]
    fn gate_scalar_sweep() {
        let Some(hip) = hip() else { return };
        let (nv, rows) = (1000usize, 4000usize);
        let n = nv * rows;
        let braw = rand_floats(71, n, 14.0);
        let araw = rand_floats(72, n, 24.0);
        let dt = rand_floats(73, nv, 3.0);
        let a = rand_floats(74, nv, 2.0);
        let b = |v: &[f32]| f32_buffer_of(&hip, v).expect("upload");
        let (bb, ab, db, aa) = (b(&braw), b(&araw), b(&dt), b(&a));
        let (beta, g) = (
            f32_buffer(&hip, n).expect("beta"),
            f32_buffer(&hip, n).expect("g"),
        );
        hip.gdn_gates_rows(&bb, &ab, &db, &aa, &beta, &g, nv, rows)
            .expect("launch");
        let (gb, gg) = (
            hip.download_f32(&beta, n).expect("beta"),
            hip.download_f32(&g, n).expect("g"),
        );
        let (mut mb, mut mg, mut worst) = (0usize, 0usize, 0i64);
        for r in 0..rows {
            for h in 0..nv {
                let at = r * nv + h;
                let wb = 1.0 / (1.0 + (-braw[at]).exp());
                let xx = araw[at] + dt[h];
                let sp = if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
                let wg = sp * a[h];
                let ulps = |x: f32, y: f32| {
                    (i64::from(x.to_bits() as i32) - i64::from(y.to_bits() as i32)).abs()
                };
                mb += usize::from(gb[at].to_bits() != wb.to_bits());
                mg += usize::from(gg[at].to_bits() != wg.to_bits());
                worst = worst.max(ulps(gb[at], wb)).max(ulps(gg[at], wg));
            }
        }
        eprintln!(
            "gate scalars over {n} values: beta differs {mb}, g differs {mg}, worst {worst} ulp"
        );
    }

    #[test]
    fn silu_mul_into_a_q8_1_row_equals_silu_mul_then_the_native_quantiser_bit_for_bit() {
        let Some(hip) = hip() else { return };
        // a wide range (the exp special-case paths at |n| > 126 and > 192 included)
        let n = 1280usize;
        let mut g = rand_floats(81, n, 30.0);
        g[0] = -200.0;
        g[1] = 200.0;
        g[2] = 0.0;
        let u = rand_floats(82, n, 3.0);
        let (ga, ua) = (
            f32_buffer_of(&hip, &g).expect("g"),
            f32_buffer_of(&hip, &u).expect("u"),
        );
        let (gb, ub) = (
            f32_buffer_of(&hip, &g).expect("g"),
            f32_buffer_of(&hip, &u).expect("u"),
        );
        let (qa, qb) = (
            hip.alloc(Hip::q8_1_bytes(n, 1)).expect("qa"),
            hip.alloc(Hip::q8_1_bytes(n, 1)).expect("qb"),
        );
        hip.silu_mul(&ga, &ua, n).expect("silu_mul");
        hip.quantize_q8_1_native(&ga, &qa, n).expect("quantise");
        hip.silu_mul_quantize_q8_1(&gb, &ub, &qb, n).expect("fused");
        let bytes = Hip::q8_1_bytes(n, 1);
        assert_eq!(
            hip.download(&qa, bytes).expect("qa"),
            hip.download(&qb, bytes).expect("qb")
        );
    }

    #[test]
    #[ignore = "timing, run by hand: cargo test -p strata-hip --release --lib -- --ignored attention_timing --nocapture"]
    fn attention_timing() {
        let Some(hip) = hip() else { return };
        let (nh, nkv, hd) = (16usize, 2usize, 256usize);
        for (fk, fv, name) in [(2, 2, "int8"), (3, 3, "q4"), (1, 1, "f16")] {
            hip.set_kv_format(fk, fv);
            for cells in [300usize, 2000] {
                let kb = f32_buffer_of(&hip, &rand_floats(1, cells * nkv * hd, 1.0)).expect("k");
                let vb = f32_buffer_of(&hip, &rand_floats(2, cells * nkv * hd, 1.0)).expect("v");
                let kc = hip
                    .kv_cache_buffer(cells, nkv, hd, crate::KvSide::Keys)
                    .expect("kc");
                let vc = hip
                    .kv_cache_buffer(cells, nkv, hd, crate::KvSide::Values)
                    .expect("vc");
                hip.kv_append_rows(&kb, &vb, &kc, &vc, nkv, hd, 0, cells)
                    .expect("append");
                let q = f32_buffer_of(&hip, &rand_floats(3, nh * hd, 1.0)).expect("q");
                let gate = f32_buffer_of(&hip, &rand_floats(4, nh * hd, 1.0)).expect("gate");
                let sc = f32_buffer(&hip, nh * cells).expect("scores");
                let out = f32_buffer(&hip, nh * hd).expect("out");
                let run = || {
                    // SAFETY: `cells` is `None` so no device cell list is read; the caches hold `cells` cells and
                    // every buffer is sized for the shape.
                    unsafe {
                        hip.attention(
                            &q,
                            &kc,
                            &vc,
                            Some(&gate),
                            None,
                            cells,
                            nh,
                            nkv,
                            hd,
                            &sc,
                            &out,
                        )
                        .expect("attention")
                    }
                };
                for _ in 0..20 {
                    run();
                }
                hip.sync().expect("sync");
                let t = std::time::Instant::now();
                for _ in 0..300 {
                    run();
                }
                hip.sync().expect("sync");
                let us = t.elapsed().as_secs_f64() * 1e6 / 300.0;
                let bits: u32 = hip
                    .download_f32(&out, nh * hd)
                    .expect("out")
                    .iter()
                    .fold(0u32, |a, v| a.rotate_left(5) ^ v.to_bits());
                eprintln!(
                    "exact attention, {name} KV, {cells} cells: {us:.1} us per launch (output hash {bits:08x})"
                );
            }
        }
    }

    #[test]
    fn the_exact_f32_matvec_matches_the_dot_order() {
        let Some(hip) = hip() else { return };
        // deterministic pseudo-random values
        let mut s = 0x1234_5678u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let (n_in, n_out) = (64usize, 7usize);
        let w: Vec<f32> = (0..n_in * n_out).map(|_| next()).collect();
        let x: Vec<f32> = (0..n_in).map(|_| next()).collect();
        let want: Vec<f32> = (0..n_out)
            .map(|r| strata_gguf::vecdot::dot_f32(&w[r * n_in..(r + 1) * n_in], &x))
            .collect();
        let wb = f32_buffer_of(&hip, &w).expect("w");
        let xb = f32_buffer_of(&hip, &x).expect("x");
        let yb = f32_buffer(&hip, n_out).expect("y");
        hip.matvec_f32(&wb, &xb, &yb, n_in, n_out).expect("matvec");
        let got = hip.download_f32(&yb, n_out).expect("download");
        assert_eq!(got, want, "the exact f32 matvec is the CPU dot order");
    }

    #[test]
    fn the_exact_q8_0_matvec_matches_the_cpu_kernel() {
        use strata_engine::linear::Matrix;
        let Some(hip) = hip() else { return };
        let mut s = 0x9e37_79b9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let (n_in, n_out) = (64usize, 9usize);
        let weights: Vec<f32> = (0..n_in * n_out).map(|_| next()).collect();
        // Q8_0 block layout: f16 scale then 32 i8
        let mut bytes = Vec::new();
        for row in weights.chunks_exact(n_in) {
            for blk in row.as_chunks::<32>().0 {
                let q = strata_engine::quant::quantize_q8_0(blk);
                bytes.extend_from_slice(&q[0].d.to_le_bytes());
                bytes.extend(q[0].qs.iter().map(|&v| v as u8));
            }
        }
        let x: Vec<f32> = (0..n_in).map(|_| next()).collect();
        let m = Matrix::new(&bytes, GgmlType::Q8_0, n_out, n_in).expect("matrix");
        let mut want = vec![0f32; n_out];
        m.matvec(&x, &mut want);
        // the activation as the CPU's QAct: f16 scale + int8
        let q = strata_engine::quant::quantize_q8_0(&x);
        let mut d_bytes = Vec::new();
        let mut qs = Vec::new();
        for b in &q {
            d_bytes.extend_from_slice(&b.d.to_le_bytes());
            qs.extend(b.qs.iter().map(|&v| v as u8));
        }
        let wb = hip.buffer(&bytes).expect("w");
        let xb = f32_buffer_of(&hip, &x).expect("x");
        let db = hip.buffer(&d_bytes).expect("d");
        let qb = hip.buffer(&qs).expect("qs");
        let yb = f32_buffer(&hip, n_out).expect("y");
        hip.quantize_q8_0(&xb, &db, &qb, n_in).expect("quantize");
        hip.matvec_q8_0(&wb, &db, &qb, &yb, n_in, n_out)
            .expect("matvec");
        let got = hip.download_f32(&yb, n_out).expect("download");
        // the GPU quantiser must equal the CPU's block for block
        let got_d = hip.download(&db, d_bytes.len()).expect("d");
        assert_eq!(got_d, d_bytes, "Q8_0 activation scales");
        assert_eq!(got, want, "the exact Q8_0 matvec is the CPU kernel's");
    }
}
