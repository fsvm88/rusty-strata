//! The CPU expert pool (S08-R014; upstream's CPU pool, `--pcie-frac`): for one decode token, the CPU computes some of a
//! layer's routed experts that live in the host LRU cache while the device computes the rest, so their bytes are read
//! from RAM by the CPU instead of over PCIe by the GPU (`ai-docs/research/cpu-kernels.md`).
//!
//! `STRATA_CPU_EXPERTS=k` sets the experts per layer the CPU may take (0 is off). Unset, the server picks `auto_experts` for a
//! `qwen4exp` model (3 on a host with 8 or more hardware threads and no draft source); the library default stays off. The CPU kernels sum in
//! another order than the device's, so the text can differ from the pool-off path; the split is a fixed rule on the
//! routed ids (the highest host-resident slots), never timing, so a run is deterministic.

use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use strata_engine::linear::{Matrix, QAct};

use crate::HipError;
use crate::host_cache::HostExpertCache;
use crate::mat::Mat;

/// Rows per parallel task.
const CHUNK: usize = 80;

/// The experts per layer the CPU may take, from `STRATA_CPU_EXPERTS` (0 when unset, malformed or 0: off).
pub(crate) fn from_env() -> usize {
    strata_gguf::switch::number::<usize>("STRATA_CPU_EXPERTS")
        .unwrap_or(0)
        .min(64)
}

/// The experts per layer the server gives the CPU when `STRATA_CPU_EXPERTS` is unset (S08-R014). Three, measured +5-10% decode
/// (Qwen4 Q5_K_XL and Q6_K, `ai-docs/research/qwen4-35b-a3b.md` s10/s12), unless the host has fewer than 8 hardware threads (the
/// pool would compete with the rest of the host work) or a draft source is on (verify windows run the overlapped window path,
/// which the pool turns off). It only acts when the host expert cache is on and a routed expert is host-resident, so a model
/// that sits wholly on the device never uses it.
pub(crate) fn auto_experts(cores: usize, drafting: bool) -> usize {
    if drafting || cores < 8 { 0 } else { 3 }
}

/// The slots (indexes into `ids`) the CPU takes: up to `max` host-resident ones, from the highest slot down, returned in
/// slot order. `on_host(id)` says whether an expert is host-resident.
pub(crate) fn pick(ids: &[usize], max: usize, on_host: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut slots: Vec<usize> = (0..ids.len())
        .rev()
        .filter(|&k| on_host(ids[k]))
        .take(max)
        .collect();
    slots.reverse();
    slots
}

/// The staged host bytes of expert `id` in `c`.
fn staged(c: &HostExpertCache, id: usize) -> Result<&[u8], HipError> {
    c.staged_bytes(id)
        .ok_or_else(|| HipError::Invalid(format!("CPU expert pool: expert {id} is not staged")))
}

/// One expert matrix of a tabled `Mat`, read from its staged host bytes.
fn matrix<'a>(m: &Mat, bytes: &'a [u8]) -> Result<Matrix<'a>, HipError> {
    Matrix::new(bytes, m.kind(), m.rows(), m.cols())
        .map_err(|e| HipError::Invalid(format!("CPU expert pool: {e}")))
}

/// The staged `[gate, up, down]` matrices of `ids` in order; the guards keep the slots in place.
fn staged_mats<'a>(
    mats: [&Mat; 3],
    guards: [&'a HostExpertCache; 3],
    ids: &[usize],
) -> Result<Vec<[Matrix<'a>; 3]>, HipError> {
    let mut staged_ids = Vec::with_capacity(ids.len());
    for &id in ids {
        let get = |i: usize| matrix(mats[i], staged(guards[i], id)?);
        staged_ids.push([get(0)?, get(1)?, get(2)?]);
    }
    Ok(staged_ids)
}

/// The activation quantised for `ty`'s CPU kernel.
fn act(ty: strata_gguf::GgmlType, x: &[f32]) -> Result<QAct, HipError> {
    QAct::for_type(ty, x).ok_or_else(|| {
        HipError::Unsupported(format!("CPU expert pool: no CPU kernel for {}", ty.name()))
    })
}

/// `sum over k (in order, from 0.0) of w[k] * down_k(silu(gate_k(x)) * up_k(x))` for the host-cached experts `ids`:
/// gate and up rows in parallel tasks against one quantised activation each, then down.
///
/// # Errors
/// [`HipError::Invalid`] when an expert is not staged in the host cache or a matrix shape does not fit;
/// [`HipError::Unsupported`] for a weight type without a CPU kernel.
pub(crate) fn experts(
    gate: &Mat,
    up: &Mat,
    down: &Mat,
    ids: &[usize],
    w: &[f32],
    x: &[f32],
) -> Result<Vec<f32>, HipError> {
    let (Some(gc), Some(uc), Some(dc)) = (gate.host_cache(), up.host_cache(), down.host_cache())
    else {
        return Err(HipError::Invalid(
            "CPU expert pool: the routed matrices have no host cache".into(),
        ));
    };
    let mats = staged_mats([gate, up, down], [&gc, &uc, &dc], ids)?;
    let (ff, e) = (gate.rows(), down.rows());
    let ax = [act(gate.kind(), x)?, act(up.kind(), x)?];
    // gate and up: (expert, matrix, row chunk) tasks
    let jobs: Vec<(usize, usize, usize)> = (0..ids.len())
        .flat_map(|k| (0..2).flat_map(move |m| (0..ff.div_ceil(CHUNK)).map(move |c| (k, m, c))))
        .collect();
    let parts: Vec<Vec<f32>> = jobs
        .par_iter()
        .map(|&(k, m, c)| {
            let r0 = c * CHUNK;
            let mut out = vec![0f32; CHUNK.min(ff - r0)];
            mats[k][m].rows_with(&ax[m], r0, &mut out);
            out
        })
        .collect();
    let mut h = vec![vec![0f32; ff]; ids.len()];
    let mut g = vec![0f32; ff];
    for (k, hk) in h.iter_mut().enumerate() {
        for m in 0..2 {
            let dst = if m == 0 { &mut g } else { &mut *hk };
            for c in 0..ff.div_ceil(CHUNK) {
                let part = &parts[(k * 2 + m) * ff.div_ceil(CHUNK) + c];
                dst[c * CHUNK..c * CHUNK + part.len()].copy_from_slice(part);
            }
        }
        for (v, &a) in hk.iter_mut().zip(&g) {
            *v *= a / (1.0 + (-a).exp());
        }
    }
    let ah: Vec<QAct> = h
        .iter()
        .map(|hk| act(down.kind(), hk))
        .collect::<Result<_, _>>()?;
    let djobs: Vec<(usize, usize)> = (0..ids.len())
        .flat_map(|k| (0..e.div_ceil(CHUNK)).map(move |c| (k, c)))
        .collect();
    let dparts: Vec<Vec<f32>> = djobs
        .par_iter()
        .map(|&(k, c)| {
            let r0 = c * CHUNK;
            let mut out = vec![0f32; CHUNK.min(e - r0)];
            mats[k][2].rows_with(&ah[k], r0, &mut out);
            out
        })
        .collect();
    let mut y = vec![0f32; e];
    for (k, &wk) in w.iter().enumerate().take(ids.len()) {
        for c in 0..e.div_ceil(CHUNK) {
            let part = &dparts[k * e.div_ceil(CHUNK) + c];
            for (yv, &v) in y[c * CHUNK..].iter_mut().zip(part) {
                *yv += wk * v;
            }
        }
    }
    Ok(y)
}

/// A raw pointer to disjoint output ranges the pool's tasks write.
struct Out(*mut f32);
impl Out {
    fn ptr(&self) -> *mut f32 {
        self.0
    }
}
// SAFETY: every task writes its own range; the owner reads only after `par_for` returns.
unsafe impl Send for Out {}
// SAFETY: as above.
unsafe impl Sync for Out {}

/// The spinning pool the CPU experts run on: `STRATA_CPU_SPIN_THREADS` helpers (default 5; the audit measured two threads
/// at the 50 GB/s DRAM ceiling), created on first use.
fn spin() -> &'static strata_engine::spin_pool::SpinPool {
    static POOL: std::sync::OnceLock<strata_engine::spin_pool::SpinPool> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = strata_gguf::switch::number::<usize>("STRATA_CPU_SPIN_THREADS")
            .unwrap_or(5)
            .min(31);
        strata_engine::spin_pool::SpinPool::new(n)
    })
}

fn coordinator() -> &'static strata_engine::spin_pool::Coordinator {
    static C: std::sync::OnceLock<strata_engine::spin_pool::Coordinator> =
        std::sync::OnceLock::new();
    C.get_or_init(strata_engine::spin_pool::Coordinator::new)
}

/// Whether the CPU experts run on the spinning pool: on unless `STRATA_CPU_SPIN=0` (measured +3.5-4.4% decode against the
/// rayon path with identical output bits, `ai-docs/research/qwen4-35b-a3b.md`, ADR 0051 step 3).
pub(crate) fn spin_from_env() -> bool {
    strata_gguf::switch::default_on("STRATA_CPU_SPIN")
}

/// [`experts`] on the spinning pool: the same row kernels over the same row chunks and the same summation order (so the
/// result is bit-equal to it), with the work split by [`strata_engine::spin_pool::SpinPool::par_for`] and no per-chunk allocation.
///
/// # Errors
/// As [`experts`].
pub(crate) fn experts_spin(
    gate: &Mat,
    up: &Mat,
    down: &Mat,
    ids: &[usize],
    w: &[f32],
    x: &[f32],
) -> Result<Vec<f32>, HipError> {
    let (Some(gc), Some(uc), Some(dc)) = (gate.host_cache(), up.host_cache(), down.host_cache())
    else {
        return Err(HipError::Invalid(
            "CPU expert pool: the routed matrices have no host cache".into(),
        ));
    };
    let mats = staged_mats([gate, up, down], [&gc, &uc, &dc], ids)?;
    let (ff, e, nk) = (gate.rows(), down.rows(), ids.len());
    let ax = [act(gate.kind(), x)?, act(up.kind(), x)?];
    let pool = spin();
    let fc = ff.div_ceil(CHUNK);
    let ec = e.div_ceil(CHUNK);
    // gate and up: g[k] and h[k] (the up product, scaled in place below)
    let mut g = vec![0f32; nk * ff];
    let mut h = vec![0f32; nk * ff];
    let (gp, hp) = (Out(g.as_mut_ptr()), Out(h.as_mut_ptr()));
    pool.par_for(nk * 2 * fc, &|t| {
        let (k, rest) = (t / (2 * fc), t % (2 * fc));
        let (m, c) = (rest / fc, rest % fc);
        let r0 = c * CHUNK;
        let len = CHUNK.min(ff - r0);
        let base = if m == 0 { gp.ptr() } else { hp.ptr() };
        // SAFETY: (k, m, c) names a range no other task writes, inside the `nk * ff` buffer.
        let out = unsafe { std::slice::from_raw_parts_mut(base.add(k * ff + r0), len) };
        mats[k][m].rows_with(&ax[m], r0, out);
    });
    // h[k] = up * silu(gate), then each expert's activation, quantised for the down kernel
    let mut ah: Vec<Option<QAct>> = (0..nk).map(|_| None).collect();
    let ahp = AhOut(ah.as_mut_ptr());
    let hp2 = Out(h.as_mut_ptr());
    pool.par_for(nk, &|k| {
        // SAFETY: expert k's rows of `h` and slot k of `ah` belong to this task alone.
        let hk = unsafe { std::slice::from_raw_parts_mut(hp2.ptr().add(k * ff), ff) };
        for (v, &a) in hk.iter_mut().zip(&g[k * ff..(k + 1) * ff]) {
            *v *= a / (1.0 + (-a).exp());
        }
        let q = QAct::for_type(down.kind(), hk);
        // SAFETY: slot k is written by this task only.
        unsafe { *ahp.ptr().add(k) = q };
    });
    let ah: Vec<QAct> = ah
        .into_iter()
        .map(|q| {
            q.ok_or_else(|| {
                HipError::Unsupported(format!(
                    "CPU expert pool: no CPU kernel for {}",
                    down.kind().name()
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let mut d = vec![0f32; nk * e];
    let dp = Out(d.as_mut_ptr());
    pool.par_for(nk * ec, &|t| {
        let (k, c) = (t / ec, t % ec);
        let r0 = c * CHUNK;
        let len = CHUNK.min(e - r0);
        // SAFETY: (k, c) names a range no other task writes, inside the `nk * e` buffer.
        let out = unsafe { std::slice::from_raw_parts_mut(dp.ptr().add(k * e + r0), len) };
        mats[k][2].rows_with(&ah[k], r0, out);
    });
    let mut y = vec![0f32; e];
    for (k, &wk) in w.iter().enumerate().take(nk) {
        for (yv, &v) in y.iter_mut().zip(&d[k * e..(k + 1) * e]) {
            *yv += wk * v;
        }
    }
    Ok(y)
}

/// A raw pointer to the per-expert activation slots.
struct AhOut(*mut Option<QAct>);
impl AhOut {
    fn ptr(&self) -> *mut Option<QAct> {
        self.0
    }
}
// SAFETY: every task writes its own slot; the owner reads after `par_for` returns.
unsafe impl Send for AhOut {}
// SAFETY: as above.
unsafe impl Sync for AhOut {}

/// Counters of the pool's work (ADR 0051 step 1): how many of the routed experts that were host-resident the CPU took, how many
/// were left to the device (reading them over PCIe), and the CPU jobs' own run time. Shared with the worker threads.
#[derive(Debug, Default)]
pub struct PoolStats {
    layers: AtomicU64,
    host_routed: AtomicU64,
    taken: AtomicU64,
    job_ns: AtomicU64,
    jobs: AtomicU64,
}

/// A snapshot of [`PoolStats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolCounts {
    /// Pool-eligible layer steps seen (one decode token through one MoE layer).
    pub layers: u64,
    /// Routed experts that were host-resident in those steps.
    pub host_routed: u64,
    /// Of those, the experts the CPU computed.
    pub taken: u64,
    /// CPU jobs that finished.
    pub jobs: u64,
    /// Their summed run time, nanoseconds (the wall time inside the worker, not CPU time).
    pub job_ns: u64,
}

impl PoolCounts {
    /// Host-resident routed experts the device had to read itself.
    #[must_use]
    pub fn left_to_device(&self) -> u64 {
        self.host_routed.saturating_sub(self.taken)
    }
}

impl PoolStats {
    /// Records one layer step: `host_routed` host-resident routed experts, `taken` of them given to the CPU.
    pub(crate) fn note_layer(&self, host_routed: usize, taken: usize) {
        self.layers.fetch_add(1, Ordering::Relaxed);
        self.host_routed
            .fetch_add(host_routed as u64, Ordering::Relaxed);
        self.taken.fetch_add(taken as u64, Ordering::Relaxed);
    }

    /// The counters now.
    #[must_use]
    pub fn snapshot(&self) -> PoolCounts {
        PoolCounts {
            layers: self.layers.load(Ordering::Relaxed),
            host_routed: self.host_routed.load(Ordering::Relaxed),
            taken: self.taken.load(Ordering::Relaxed),
            jobs: self.jobs.load(Ordering::Relaxed),
            job_ns: self.job_ns.load(Ordering::Relaxed),
        }
    }
}

/// A CPU job in flight: the worker reads the model's staged expert bytes, so the model must not go away before it ends.
/// Dropping the handle waits for it (the model declares the handle before the data the worker borrows).
pub(crate) struct Inflight {
    done: Arc<AtomicBool>,
}

impl Drop for Inflight {
    fn drop(&mut self) {
        while !self.done.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }
}

/// A raw pointer the worker may carry (the borrowed data outlives it, see [`Inflight`]).
struct Carry<T>(*const T);
// SAFETY: the pointee is read-only for the job's duration and outlives it ([`Inflight`] waits in its drop).
unsafe impl<T> Send for Carry<T> {}

/// Completion publication guard for one CPU-pool job. While armed, dropping it (an unwind before normal publication)
/// zeroes the result, stores error `2` and the generation with release order, and marks the job `done`, so neither the
/// device join nor [`Inflight::drop`] can be stranded. Disarmed after normal publication.
struct Completion {
    cell: *mut f32,
    e: usize,
    want: u32,
    done: Arc<AtomicBool>,
    armed: bool,
}

// SAFETY: `cell` follows `spawn`'s contract: pinned memory that outlives the job because `Inflight::drop` waits for
// `done`, which this guard or the normal body sets only after publication.
unsafe impl Send for Completion {}

impl Completion {
    fn new(cell: *mut f32, e: usize, want: u32, done: Arc<AtomicBool>) -> Self {
        Self {
            cell,
            e,
            want,
            done,
            armed: true,
        }
    }

    /// Normal completion publication: mark the handle done and disarm the unwind guard.
    fn finish(&mut self) {
        self.done.store(true, Ordering::Release);
        self.armed = false;
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: `cell` holds `e + 2` words (see `spawn`); the guard is armed only until normal publication.
        unsafe {
            std::ptr::write_bytes(self.cell, 0, self.e);
            (*(self.cell.add(self.e + 1).cast::<AtomicU32>())).store(2, Ordering::Relaxed);
            (*(self.cell.add(self.e).cast::<AtomicU32>())).store(self.want, Ordering::Release);
        }
        self.done.store(true, Ordering::Release);
    }
}

/// Starts the CPU experts of one layer on a pool thread and returns at once. The worker writes the weighted sum into
/// `cell` (`e` values, then the flag word, then the error word: the layout of `Hip::cpu_join`), then stores `want` into
/// the flag with release order, which is what the queued device kernel waits for. A failure or panic leaves zeros in the
/// sum and `2` in the error word (the model reports it at the end of the step); the flag is published either way.
///
/// # Safety
/// `cell` must point to `e + 2` words of pinned host memory that outlives the returned handle, and `gate`, `up` and
/// `down` must outlive it too (the handle's drop waits for the worker).
// SAFETY: an `unsafe fn` states its contract in the `# Safety` section above.
pub(crate) unsafe fn spawn(
    mats: [&Mat; 3],
    job: (Vec<usize>, Vec<f32>, Vec<f32>),
    cell: *mut f32,
    e: usize,
    want: u32,
    stats: Arc<PoolStats>,
    use_spin: bool,
) -> Inflight {
    let done = Arc::new(AtomicBool::new(false));
    let (g, u, d) = (
        Carry(mats[0] as *const Mat),
        Carry(mats[1] as *const Mat),
        Carry(mats[2] as *const Mat),
    );
    let mut completion = Completion::new(cell, e, want, Arc::clone(&done));
    let body = move || {
        let (g, u, d) = (g, u, d);
        let (ids, w, x) = job;
        let t0 = std::time::Instant::now();
        // SAFETY: see `spawn`'s contract.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            if use_spin {
                experts_spin(&*g.0, &*u.0, &*d.0, &ids, &w, &x)
            } else {
                experts(&*g.0, &*u.0, &*d.0, &ids, &w, &x)
            }
        }));
        stats.job_ns.fetch_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        stats.jobs.fetch_add(1, Ordering::Relaxed);
        let cell = completion.cell;
        // SAFETY: `cell` holds `e + 2` words (see `spawn`); the device reads them only after the flag below. If this
        // code unwinds before `completion.finish()`, the armed guard publishes zeros, error `2`, the generation and
        // `done` instead.
        unsafe {
            let ok = match result {
                Ok(Ok(y)) if y.len() == e => {
                    std::ptr::copy_nonoverlapping(y.as_ptr(), cell, e);
                    true
                }
                _ => {
                    std::ptr::write_bytes(cell, 0, e);
                    false
                }
            };
            if !ok {
                (*(cell.add(e + 1).cast::<AtomicU32>())).store(2, Ordering::Relaxed);
            }
            (*(cell.add(e).cast::<AtomicU32>())).store(want, Ordering::Release);
        }
        completion.finish();
    };
    if use_spin {
        coordinator().submit(Box::new(body));
    } else {
        rayon::spawn(body);
    }
    Inflight { done }
}

/// The error word of a join cell (`0` ok, `1` the device kernel gave up waiting, `2` the CPU job failed).
///
/// # Safety
/// `cell` must point to `e + 2` words of live pinned host memory.
// SAFETY: an `unsafe fn` states its contract in the `# Safety` section above.
pub(crate) unsafe fn error_word(cell: *const f32, e: usize) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { (*(cell.add(e + 1).cast::<AtomicU32>())).load(Ordering::Acquire) }
}

#[cfg(test)]
mod tests {
    use super::{Completion, PoolStats, auto_experts, pick};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    #[test]
    fn the_counters_split_host_routed_into_taken_and_left() {
        let s = PoolStats::default();
        s.note_layer(5, 3);
        s.note_layer(2, 2);
        s.note_layer(0, 0);
        let c = s.snapshot();
        assert_eq!((c.layers, c.host_routed, c.taken), (3, 7, 5));
        assert_eq!(c.left_to_device(), 2);
    }

    #[test]
    fn the_auto_rule_is_three_unless_drafting_or_few_cores() {
        assert_eq!(auto_experts(16, false), 3);
        assert_eq!(auto_experts(8, false), 3);
        assert_eq!(auto_experts(7, false), 0);
        assert_eq!(auto_experts(32, true), 0);
    }

    #[test]
    fn the_pick_takes_the_highest_host_slots_in_slot_order() {
        let ids = [7, 3, 9, 4, 1];
        let host = |id: usize| id != 9;
        assert_eq!(pick(&ids, 2, host), vec![3, 4]);
        assert_eq!(pick(&ids, 0, host), Vec::<usize>::new());
        assert_eq!(pick(&ids, 10, host), vec![0, 1, 3, 4]);
        assert_eq!(pick(&ids, 3, |_| false), Vec::<usize>::new());
    }

    #[test]
    fn completion_guard_publishes_failure_when_unwinding_before_publication() {
        let e = 4usize;
        let mut cell = vec![9.0f32; e + 2];
        let ptr = cell.as_mut_ptr();
        let done = Arc::new(AtomicBool::new(false));
        let guard = Completion::new(ptr, e, 7, Arc::clone(&done));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = guard;
            panic!("intentional unwind before publication");
        }));
        assert!(panicked.is_err());
        assert!(cell[..e].iter().all(|&v| v == 0.0));
        // SAFETY: `cell` has `e + 2` words and the guard completed publication before unwinding.
        let (flag, err) = unsafe {
            (
                (*(ptr.add(e).cast::<AtomicU32>())).load(Ordering::Acquire),
                super::error_word(ptr, e),
            )
        };
        assert_eq!((flag, err), (7, 2));
        assert!(done.load(Ordering::Acquire));
    }

    #[test]
    fn completion_guard_disarmed_leaves_normal_publication() {
        let e = 4usize;
        let mut cell = vec![0.0f32; e + 2];
        let ptr = cell.as_mut_ptr();
        let done = Arc::new(AtomicBool::new(false));
        let mut guard = Completion::new(ptr, e, 9, Arc::clone(&done));
        // SAFETY: `cell` has `e + 2` words; this mirrors the normal body's publication.
        unsafe {
            std::ptr::copy_nonoverlapping([1.0f32, 2.0].as_ptr(), ptr, 2);
            (*(ptr.add(e).cast::<AtomicU32>())).store(9, Ordering::Release);
        }
        guard.finish();
        drop(guard);
        assert_eq!(&cell[..e], &[1.0, 2.0, 0.0, 0.0]);
        // SAFETY: `cell` has `e + 2` words; nothing writes it after `finish`.
        let (flag, err) = unsafe {
            (
                (*(ptr.add(e).cast::<AtomicU32>())).load(Ordering::Acquire),
                super::error_word(ptr, e),
            )
        };
        assert_eq!((flag, err), (9, 0));
        assert!(done.load(Ordering::Acquire));
    }
}
