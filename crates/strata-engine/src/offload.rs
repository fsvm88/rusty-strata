//! Matrix-vector offload: lets an optional device run chosen weight matrices of the CPU engines unchanged (spec S24, ADR 0025).
//!
//! A device backend registers a [`MatvecOffload`]. [`crate::linear::Matrix::matvec`] and `matvec_seq` ask the registered offloads
//! first; an offload that holds the matrix (it recognises the weight bytes' address) computes the product and the CPU code
//! carries on with the result. An offload that does not hold it returns `false` and the CPU computes as always. The device kernels
//! reproduce the CPU's summation order bit for bit, so the engine's results do not change whichever side ran a matrix.
//!
//! `matmul` (the batched prefill) is not offloaded: it reads each weight once for many rows on the CPU. With nothing registered
//! the cost is one relaxed atomic load per product.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use strata_gguf::GgmlType;

use crate::residency::StoreSize;

/// One product of a group: the matrix as [`MatvecOffload::matvec`] takes it, and where its result goes.
pub struct Job<'a> {
    /// The matrix's stored bytes.
    pub data: &'a [u8],
    /// Its type.
    pub ty: GgmlType,
    /// Its rows.
    pub rows: usize,
    /// Its row length.
    pub cols: usize,
    /// `rows` values.
    pub out: &'a mut [f32],
}

/// The most activations one group takes: the CPU engine's prompt chunk (S27-R016) and what the devices size their buffers for.
/// One constant, because a chunk larger than a device's limit would fall back to one submission per token without a word.
pub const BATCH_MAX: usize = 32;

/// Matrices one grouped product takes at most.
pub const GROUP_MAX: usize = 8;

/// A stored matrix, as [`MatvecOffload::matvec`] takes it.
#[derive(Clone, Copy)]
pub struct Stored<'a> {
    /// Its stored bytes.
    pub data: &'a [u8],
    /// Its type.
    pub ty: GgmlType,
    /// Its rows.
    pub rows: usize,
    /// Its row length.
    pub cols: usize,
}

/// A fused stack of routed experts: `n` matrices of `rows x cols`, one after the other.
#[derive(Clone, Copy)]
pub struct Stack<'a> {
    /// The stored bytes of all of them.
    pub data: &'a [u8],
    /// Their type.
    pub ty: GgmlType,
    /// Rows of one.
    pub rows: usize,
    /// Row length.
    pub cols: usize,
    /// How many.
    pub n: usize,
}

/// The number of `cols`-wide rows in `x`, when it is a nonempty multiple of `cols` with at most [`BATCH_MAX`] rows.
#[inline]
#[must_use]
pub fn batch_rows(x: &[f32], cols: usize) -> Option<usize> {
    if cols == 0 {
        return None;
    }
    let rows = x.len() / cols;
    (rows != 0 && rows <= BATCH_MAX && rows * cols == x.len()).then_some(rows)
}

/// The number of `up.cols`-wide rows in `x` for an FFN with compatible `up` and `down` (`up.rows == down.cols`), when
/// [`batch_rows`] accepts it.
#[inline]
#[must_use]
pub fn ffn_rows(up: Stored<'_>, down: Stored<'_>, x: &[f32]) -> Option<usize> {
    let rows = batch_rows(x, up.cols)?;
    (up.rows == down.cols).then_some(rows)
}

/// Whether `out_len` is the `rows * output_rows` values a product must write.
#[inline]
#[must_use]
pub fn output_len(rows: usize, output_rows: usize, out_len: usize) -> bool {
    out_len == rows * output_rows
}

/// The first job's `cols` and the activation count for a group of jobs on `x`, when there is at least one job and at most
/// [`GROUP_MAX`], and [`batch_rows`] accepts `x`. The other jobs' `cols` and output lengths are not checked here:
/// [`job_shape`] checks each one later, inside each backend's lookup closure.
#[inline]
#[must_use]
pub fn group_base(jobs: &[Job<'_>], x: &[f32]) -> Option<(usize, usize)> {
    let cols = jobs.first()?.cols;
    if jobs.len() > GROUP_MAX {
        return None;
    }
    let rows = batch_rows(x, cols)?;
    Some((cols, rows))
}

/// Whether `job` has the group's `cols` and `rows * job.rows` output values.
#[inline]
#[must_use]
pub fn job_shape(job: &Job<'_>, cols: usize, rows: usize) -> bool {
    job.cols == cols && output_len(rows, job.rows, job.out.len())
}

/// What a device did with routed experts: which items it held, and `down.rows` values for every one of `ids` in
/// their order (filled for the held ones). `None` outputs mean it failed and the caller computes the held ones too.
pub type ExpertRuns = (Vec<bool>, Option<Vec<f32>>);

/// Routed experts of one or more tokens, `down(relu_sq(up x))` each.
pub struct Experts<'a> {
    /// The `up` stack.
    pub up: Stack<'a>,
    /// The `down` stack.
    pub down: Stack<'a>,
    /// The chosen experts, one item each.
    pub ids: &'a [usize],
    /// The token of each item.
    pub token: &'a [usize],
    /// The tokens' inputs, `up.cols` values each.
    pub x: &'a [f32],
    /// The activation is `max(tanh(v * inv) * clamp, 0)^2`.
    pub inv: f32,
    /// See `inv`.
    pub clamp: f32,
}

/// What an offload has done since it was loaded (S27-R009, S27-R010).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OffloadStats {
    /// Dense products the device computed.
    pub products: u64,
    /// Device calls that failed; the CPU computed what they were for.
    pub failed_calls: u64,
    /// Routed experts resident on the device now.
    pub experts_resident: u64,
    /// Expert items (expert and token) the device computed.
    pub expert_hits: u64,
    /// Expert items the CPU computed although the offload was given a store: not resident, a failed call, or a store that was
    /// dropped or could not be allocated.
    pub expert_misses: u64,
    /// Experts copied to the device.
    pub admissions: u64,
    /// Device bytes of those copies.
    pub admission_bytes: u64,
}

/// The counters a backend keeps for its [`OffloadStats`], and its one warning about failed calls.
#[derive(Default)]
pub struct Counters {
    products: AtomicU64,
    failed_calls: AtomicU64,
    experts_resident: AtomicU64,
    expert_hits: AtomicU64,
    expert_misses: AtomicU64,
    admissions: AtomicU64,
    admission_bytes: AtomicU64,
    groups_run: AtomicU64,
    batches_run: AtomicU64,
    ffns_run: AtomicU64,
    /// A [`StoreState`], written under the store's lock and read without it.
    store: AtomicU8,
    /// What the store holds, for readers that must not wait for the store's lock: never held over a device call.
    store_memory: Mutex<Option<StoreMemory>>,
    store_auto: AtomicBool,
    store_failures: AtomicU32,
}

impl Counters {
    /// The expert store's state.
    #[must_use]
    pub fn store(&self) -> StoreState {
        let at = usize::from(self.store.load(Ordering::Relaxed));
        StoreState::ALL.get(at).copied().unwrap_or_default()
    }

    /// The expert store is in `state` now.
    pub fn set_store(&self, state: StoreState) {
        self.store.store(state as u8, Ordering::Relaxed);
    }

    /// The expert store goes from `from` to `to`; `false`, and nothing changed, when it was in another state.
    #[must_use]
    pub fn turn_store(&self, from: StoreState, to: StoreState) -> bool {
        self.store
            .compare_exchange(from as u8, to as u8, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }

    /// The size of the expert store was not asked for: it comes from the free memory.
    pub fn set_store_auto(&self) {
        self.store_auto.store(true, Ordering::Relaxed);
    }

    /// The expert store took `size` of the card named `device`.
    pub fn allocated(&self, device: &str, size: &StoreSize) {
        let auto = self.store_auto.load(Ordering::Relaxed);
        *self.held() = Some(StoreMemory {
            experts: size.slots,
            bytes: size.bytes(),
            auto,
        });
        self.store_failures.store(0, Ordering::Relaxed);
        let sized = if auto { "; automatic size" } else { "" };
        tracing::info!(target: "strata::device", "{device}: {size}{sized}");
    }

    /// The expert store gave its memory back.
    pub fn freed(&self) {
        *self.held() = None;
        self.resident(0);
    }

    fn held(&self) -> MutexGuard<'_, Option<StoreMemory>> {
        self.store_memory
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// See [`MatvecOffload::store_memory`].
    #[must_use]
    pub fn store_memory(&self) -> Option<StoreMemory> {
        *self.held()
    }

    /// See [`MatvecOffload::store_failures`].
    #[must_use]
    pub fn store_failures(&self) -> u32 {
        self.store_failures.load(Ordering::Relaxed)
    }

    /// The expert store was not allocated: what it is now, and one line in the log. A size that nobody asked for is not worth a
    /// warning, and one that found no memory is tried again (S27-R025).
    pub fn no_store(&self, e: &NoStore) {
        let auto = self.store_auto.load(Ordering::Relaxed);
        self.set_store(match e.cause {
            NoStoreCause::NoRoom => StoreState::Dropped,
            NoStoreCause::NoMemory if auto => {
                self.store_failures.fetch_add(1, Ordering::Relaxed);
                StoreState::Dropped
            }
            NoStoreCause::TooSmall if auto => StoreState::Off,
            _ => StoreState::Failed,
        });
        let why = &e.why;
        if auto && e.cause != NoStoreCause::Device {
            tracing::info!(target: "strata::device",
                "no expert store on the card ({why}); the CPU computes the routed experts");
        } else {
            tracing::warn!(target: "strata::device",
                "no expert store on the card ({why}); the CPU computes the routed experts");
        }
    }

    /// The device computed `n` dense products.
    pub fn products(&self, n: u64) {
        self.products.fetch_add(n, Ordering::Relaxed);
    }

    /// Submissions that carried a group of products.
    #[inline]
    #[must_use]
    pub fn groups_run(&self) -> u64 {
        self.groups_run.load(Ordering::Relaxed)
    }

    /// FFNs done in one submission.
    #[inline]
    #[must_use]
    pub fn ffns_run(&self) -> u64 {
        self.ffns_run.load(Ordering::Relaxed)
    }

    /// Submissions that carried several activations.
    #[inline]
    #[must_use]
    pub fn batches_run(&self) -> u64 {
        self.batches_run.load(Ordering::Relaxed)
    }

    /// The device computed one FFN in a single submission.
    #[inline]
    pub fn record_ffn(&self) {
        self.ffns_run.fetch_add(1, Ordering::Relaxed);
    }

    /// The device computed a group of products for `n` activations in a single submission.
    #[inline]
    pub fn record_group(&self, n: usize) {
        self.groups_run.fetch_add(1, Ordering::Relaxed);
        if n > 1 {
            self.batches_run.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// After a failed call the device could not be waited for (`why`): what it still reads or writes is not known, so the store's
    /// memory is neither used nor freed while the model is loaded.
    pub fn unsettled(&self, why: &dyn std::fmt::Display) {
        self.set_store(StoreState::Failed);
        self.resident(0);
        tracing::warn!(target: "strata::device",
            "the expert store is not used again until the model is loaded anew: waiting for the device failed ({why}); the CPU \
             computes the routed experts");
    }

    /// A device call for `what` failed; the first one is logged.
    pub fn failed(&self, what: &str, e: &dyn std::fmt::Display) {
        if self.failed_calls.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(target: "strata::device",
                "{what} failed on the device ({e}); the CPU engine computes it instead (later failures are only counted)");
        }
    }

    /// A configured store was offered `items` expert items and answered `runs`.
    pub fn experts(&self, items: usize, runs: Option<&ExpertRuns>) {
        let hits = match runs {
            Some((held, Some(_))) => held.iter().filter(|h| **h).count(),
            _ => 0,
        };
        self.expert_hits.fetch_add(hits as u64, Ordering::Relaxed);
        self.expert_misses
            .fetch_add(items.saturating_sub(hits) as u64, Ordering::Relaxed);
    }

    /// `n` experts of `bytes` device bytes each were copied to the device.
    pub fn admitted(&self, n: usize, bytes: u64) {
        if n > 0 {
            self.admissions.fetch_add(n as u64, Ordering::Relaxed);
            self.admission_bytes
                .fetch_add((n as u64).saturating_mul(bytes), Ordering::Relaxed);
        }
    }

    /// `n` experts are resident now.
    pub fn resident(&self, n: usize) {
        self.experts_resident.store(n as u64, Ordering::Relaxed);
    }

    /// What was counted so far.
    #[must_use]
    pub fn stats(&self) -> OffloadStats {
        let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
        OffloadStats {
            products: get(&self.products),
            failed_calls: get(&self.failed_calls),
            experts_resident: get(&self.experts_resident),
            expert_hits: get(&self.expert_hits),
            expert_misses: get(&self.expert_misses),
            admissions: get(&self.admissions),
            admission_bytes: get(&self.admission_bytes),
        }
    }
}

/// What became of an offload's expert store (S27-R025).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StoreState {
    /// There is none: it was not asked for, or cannot be made for this file or device.
    #[default]
    Off,
    /// It holds experts, or will from the next expert call on.
    On,
    /// It gave its memory back, or never took any, because the card's reserve was short.
    Dropped,
    /// Its allocation failed: it stays off until the model is loaded again.
    Failed,
}

impl StoreState {
    /// Every state, in declaration order.
    pub const ALL: [Self; 4] = [Self::Off, Self::On, Self::Dropped, Self::Failed];

    /// Its name in `/health` and `/metrics`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Dropped => "dropped",
            Self::Failed => "failed",
        }
    }
}

/// Why an expert store was not allocated; [`Counters::no_store`] says what the store is then.
#[derive(Debug)]
pub struct NoStore {
    /// The kind of reason.
    pub cause: NoStoreCause,
    /// The reason.
    pub why: String,
}

/// See [`NoStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoStoreCause {
    /// Not one expert fits in the memory that is free now.
    NoRoom,
    /// Not one expert fits in the configured size, however much is free.
    TooSmall,
    /// The device found no memory for an allocation.
    NoMemory,
    /// Another error of the device.
    Device,
}

/// What an expert store holds of the card's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreMemory {
    /// Experts it has room for.
    pub experts: u64,
    /// Its device bytes, scratch included.
    pub bytes: u64,
    /// The size came from the free memory, not from `device.expert_cache_mib`.
    pub auto: bool,
}

/// A device holding some weight matrices.
pub trait MatvecOffload: Send + Sync {
    /// The expert store's state. Never waits for a running call.
    fn store_state(&self) -> StoreState {
        StoreState::Off
    }

    /// What the expert store holds of the card now; `None` while it holds nothing. Never waits for a running call.
    fn store_memory(&self) -> Option<StoreMemory> {
        None
    }

    /// Allocations of an automatic expert store that failed for lack of memory since the last one that worked. Never waits.
    fn store_failures(&self) -> u32 {
        0
    }

    /// The card's free memory now, whoever holds the rest; `None` when the driver does not say.
    fn card_free(&self) -> Option<u64> {
        None
    }

    /// Between two passes: waits for the uploads in flight, forgets every resident and gives the store's memory back to the card.
    /// The CPU computes the experts until [`Self::rebuild_store`]. `false`, and nothing done, without a store or beside a
    /// running call. A store whose last call panicked is dropped like any other.
    fn drop_store(&self) -> bool {
        false
    }

    /// Lets a dropped store hold experts again, sized from the memory free then. `false`, and nothing done, when it is not
    /// dropped or beside a running call.
    fn rebuild_store(&self) -> bool {
        false
    }

    /// The counters, for `/metrics`: never waits for a running product.
    fn stats(&self) -> OffloadStats {
        OffloadStats::default()
    }

    /// Runs due opt-in profile maintenance at a request boundary. The default has no profile state.
    fn profile_tick(&self) {}

    /// Runs the experts of `job` this device holds (S27-R018) while `rest`, given which those are, computes the others on the
    /// caller's thread. `None` (and `rest` not called) when it holds no experts at all.
    fn experts(&self, _job: &Experts<'_>, _rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
        None
    }

    /// Computes `out = W * x` for the matrix whose stored bytes are `data` (`rows` rows of `cols` values of `ty`) and returns `true`,
    /// or returns `false` (leaving `out` untouched) when this offload does not hold exactly that matrix.
    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool;

    /// Computes every job on the `n` activations in `x` (`n` rows of the jobs' `cols`; each `out` holds `n` rows of its `rows`)
    /// in one device submission and returns `true`; or returns `false` (no
    /// output touched) when it does not hold all of them or cannot group them, and the caller runs them one by one.
    fn matvec_group(&self, _jobs: &mut [Job<'_>], _x: &[f32]) -> bool {
        false
    }

    /// `out = down * f(up * x)` for the `n` activations in `x`, with `f(v) = max(tanh(v * inv) * clamp, 0)^2` as the CPU
    /// computes it, in one device submission; `false` (nothing written) when it does not do that for these matrices.
    fn ffn(
        &self,
        _up: Stored<'_>,
        _down: Stored<'_>,
        _x: &[f32],
        _inv: f32,
        _clamp: f32,
        _out: &mut [f32],
    ) -> bool {
        false
    }
}

static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
type Entry = (usize, Arc<dyn MatvecOffload>);
static REGISTRY: RwLock<Vec<Entry>> = RwLock::new(Vec::new());

/// The registration of an offload; dropping it removes the offload (always drop it before the weights it recognises are unmapped).
#[must_use = "dropping the registration unregisters the offload"]
pub struct Registration(usize);

/// Registers `offload` for every CPU engine in the process.
pub fn register(offload: Arc<dyn MatvecOffload>) -> Registration {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    REGISTRY
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .push((id, offload));
    ACTIVE.fetch_add(1, Ordering::Release);
    Registration(id)
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut reg = REGISTRY.write().unwrap_or_else(PoisonError::into_inner);
        let before = reg.len();
        reg.retain(|(id, _)| *id != self.0);
        if reg.len() < before {
            ACTIVE.fetch_sub(1, Ordering::Release);
        }
    }
}

/// Whether any offload is registered.
#[inline]
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire) != 0
}

/// The first registered offload that keeps experts runs its share of `job`; see [`MatvecOffload::experts`].
pub(crate) fn try_experts(job: &Experts<'_>, rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
    if !active() {
        return None;
    }
    // not under the registry's lock: `rest` multiplies matrices, which reads the registry again
    let list: Vec<Arc<dyn MatvecOffload>> = {
        let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
        reg.iter().map(|(_, o)| o.clone()).collect()
    };
    list.iter().find_map(|o| o.experts(job, rest))
}

/// Asks the registered offloads for [`MatvecOffload::ffn`]; `true` when one did it.
pub(crate) fn try_ffn(
    up: Stored<'_>,
    down: Stored<'_>,
    x: &[f32],
    inv: f32,
    clamp: f32,
    out: &mut [f32],
) -> bool {
    let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    reg.iter().any(|(_, o)| o.ffn(up, down, x, inv, clamp, out))
}

/// Asks the registered offloads to compute all `jobs` on `x` at once; `true` when one did.
pub(crate) fn try_matvec_group(jobs: &mut [Job<'_>], x: &[f32]) -> bool {
    let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    reg.iter().any(|(_, o)| o.matvec_group(jobs, x))
}

/// Asks the registered offloads to compute `out = W * x`; `true` when one did.
#[inline]
pub(crate) fn try_matvec(
    data: &[u8],
    ty: GgmlType,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    if ACTIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    reg.iter()
        .any(|(_, o)| o.matvec(data, ty, rows, cols, x, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(rows: usize, cols: usize) -> Stored<'static> {
        Stored {
            data: &[],
            ty: GgmlType::F32,
            rows,
            cols,
        }
    }

    fn job<'a>(rows: usize, cols: usize, out: &'a mut [f32]) -> Job<'a> {
        Job {
            data: &[],
            ty: GgmlType::F32,
            rows,
            cols,
            out,
        }
    }

    #[test]
    fn counters_record_ffns_groups_and_keep_stats() {
        let c = Counters::default();
        let runs = || (c.ffns_run(), c.groups_run(), c.batches_run());
        assert_eq!(runs(), (0, 0, 0));
        assert_eq!(c.stats(), OffloadStats::default());
        c.record_ffn();
        assert_eq!(runs(), (1, 0, 0));
        c.record_group(1);
        assert_eq!(runs(), (1, 1, 0));
        c.record_group(2);
        c.record_ffn();
        assert_eq!(runs(), (2, 2, 1));
        c.record_group(BATCH_MAX);
        assert_eq!(runs(), (2, 3, 2));
        c.products(3);
        let before = c.stats();
        c.record_ffn();
        c.record_group(1);
        assert_eq!(c.stats(), before);
        assert_eq!(
            c.stats(),
            OffloadStats {
                products: 3,
                ..OffloadStats::default()
            }
        );
    }

    #[test]
    fn batch_rows_checks_nonempty_multiple_and_the_batch_limit() {
        assert_eq!(batch_rows(&[0.; 4], 4), Some(1));
        assert_eq!(batch_rows(&[0.; BATCH_MAX * 4], 4), Some(BATCH_MAX));
        assert_eq!(batch_rows(&[0.; (BATCH_MAX + 1) * 4], 4), None);
        assert_eq!(batch_rows(&[], 4), None);
        assert_eq!(batch_rows(&[0.; 4], 0), None);
        assert_eq!(batch_rows(&[], 0), None);
        assert_eq!(batch_rows(&[0.; 3], 4), None);
        assert_eq!(batch_rows(&[0.; 10], 4), None);
    }

    #[test]
    fn ffn_rows_and_output_keep_up_down_and_batch_boundaries() {
        let (up, down) = (stored(8, 4), stored(2, 8));
        assert_eq!(ffn_rows(up, down, &[0.; 4]), Some(1));
        assert_eq!(ffn_rows(up, down, &[0.; BATCH_MAX * 4]), Some(BATCH_MAX));
        assert_eq!(ffn_rows(up, down, &[0.; (BATCH_MAX + 1) * 4]), None);
        assert_eq!(ffn_rows(up, down, &[]), None);
        assert_eq!(ffn_rows(up, down, &[0.; 5]), None);
        assert_eq!(ffn_rows(stored(8, 0), stored(2, 0), &[0.; 4]), None);
        assert_eq!(ffn_rows(up, stored(2, 7), &[0.; 4]), None);
        assert!(output_len(1, 2, 2));
        assert!(output_len(BATCH_MAX, 2, BATCH_MAX * 2));
        assert!(!output_len(2, 2, 3));
        assert!(!output_len(1, 2, 0));
    }

    #[test]
    fn group_base_checks_jobs_limit_and_input() {
        let empty: &[Job<'_>] = &[];
        assert_eq!(group_base(empty, &[0.; 4]), None);

        let (mut a, mut b) = ([5f32; 2], [6f32; 4]);
        let jobs = [job(1, 4, &mut a), job(2, 4, &mut b)];
        assert_eq!(group_base(&jobs, &[0.; 8]), Some((4, 2)));
        assert_eq!(group_base(&jobs, &[]), None);
        assert_eq!(group_base(&jobs, &[0.; 7]), None);
        assert_eq!(group_base(&jobs, &[0.; (BATCH_MAX + 1) * 4]), None);

        let (mut one, mut two) = ([1f32; BATCH_MAX], [2f32; 2 * BATCH_MAX]);
        let batch = [job(1, 4, &mut one), job(2, 4, &mut two)];
        assert_eq!(
            group_base(&batch, &[0.; BATCH_MAX * 4]),
            Some((4, BATCH_MAX))
        );

        let mut zero = [9f32; 1];
        let zero_cols = [job(1, 0, &mut zero)];
        assert_eq!(group_base(&zero_cols, &[0.; 4]), None);
        assert_eq!(zero, [9f32; 1]);

        let mut outs = [[3f32; 1]; GROUP_MAX + 1];
        let nine: Vec<Job<'_>> = outs.iter_mut().map(|o| job(1, 1, o)).collect();
        assert_eq!(group_base(&nine[..GROUP_MAX], &[0.; 1]), Some((1, 1)));
        assert_eq!(group_base(&nine, &[0.; 1]), None);
    }

    #[test]
    fn job_shape_checks_cols_output_and_short_circuits_before_multiplication() {
        let (mut a, mut b) = ([5f32; 2], [6f32; 4]);
        let (one, two) = (job(1, 4, &mut a), job(2, 4, &mut b));
        assert!(job_shape(&one, 4, 2));
        assert!(job_shape(&two, 4, 2));
        assert!(!job_shape(&two, 3, 2));

        let mut short = [9f32; 3];
        let wrong = job(2, 4, &mut short);
        assert!(!job_shape(&wrong, 4, 2));
        assert_eq!(short, [9f32; 3]);

        let mut hostile_out = [7f32; 1];
        let hostile = job(usize::MAX, 3, &mut hostile_out);
        assert!(!job_shape(&hostile, 4, 2));
        assert_eq!(hostile_out, [7f32; 1]);
    }
}
