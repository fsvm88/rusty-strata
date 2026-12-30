//! A small persistent pool of spinning threads for CPU expert work (ADR 0051 step 3; used by the HIP CPU pool and the
//! Vulkan Qwen4 CPU-miss path).
//!
//! The rayon path pays a thread wake-up for every job and two fork-joins inside it; one decode layer's CPU job is a few
//! hundred microseconds, so that latency sits on the critical path (the device waits for the result in `k_cpu_join`).
//! This pool keeps its workers spinning on an epoch counter while work is flowing and parks them after a quiet spell
//! (so an idle server burns nothing: a park that brings no work parks again at once, S19-R164). It is written for one caller at a time: [`SpinPool::par_for`] is a synchronous
//! parallel loop, the calling thread works too, and when it returns no worker touches the closure any more.

#![allow(unsafe_code)] // the region protocol erases a closure lifetime; every unsafe item carries a SAFETY comment

use crossbeam_queue::ArrayQueue;
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

/// How long an idle worker spins before it parks.
/// Bit position of the task count in the claim word; the low bits are the next index.
const CLAIM_SHIFT: u32 = 40;
const CLAIM_MASK: u64 = (1 << CLAIM_SHIFT) - 1;

const SPIN_BEFORE_PARK: Duration = Duration::from_millis(4);

/// The closure of the running region, lifetime erased (the region ends before `par_for` returns).
type Task = dyn Fn(usize) + Sync;

/// A panic payload stored until the caller re-raises it after region cleanup.
type PanicPayload = Box<dyn std::any::Any + Send + 'static>;

struct Shared {
    /// Bumped once per region; workers spin on it.
    epoch: AtomicU64,
    /// The region's task count (high 24 bits) and the next index to claim (low 40 bits) in ONE word, so a claim can never pair
    /// an index of one region with the size of another (a closed region is `0`: every claim fails).
    claim: AtomicU64,
    /// Tasks finished in the region.
    done: AtomicUsize,
    func: UnsafeCell<Option<*const Task>>,
    /// First panic caught in a task of the current region; taken and re-raised on the caller after cleanup.
    panic: Mutex<Option<PanicPayload>>,
    /// Test-only: make the next `par_for` publish a claimable region with no closure, to exercise `drain`'s defensive
    /// missing-closure branch.
    #[cfg(test)]
    inject_missing_closure: AtomicBool,
    stop: AtomicBool,
    /// Workers that are parked (or about to park); `par_for` unparks all when it is non-zero.
    sleepers: AtomicUsize,
    threads: Mutex<Vec<Thread>>,
    /// Spin phases a worker began after a park that brought no work (a timeout): each is `SPIN_BEFORE_PARK` of a core burnt
    /// by an idle pool. A diagnostic for the tests.
    idle_respins: AtomicUsize,
}

// SAFETY: `func` is written only by the one `par_for` caller, before the epoch is bumped with release order, and read by
// workers only after a successful claim (which acquires that write); `par_for` clears it only after every claimed index
// has incremented `done`, so the pointee outlives every claim (see `par_for`).
unsafe impl Sync for Shared {}
// SAFETY: the raw pointer in `func` is only ever dereferenced under the protocol above; the panic slot is a Mutex.
unsafe impl Send for Shared {}

/// The pool: `workers` spinning threads plus the calling thread.
pub struct SpinPool {
    shared: Arc<Shared>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    /// Serialises callers (one region at a time).
    caller: Mutex<()>,
}

impl SpinPool {
    /// A pool with `workers` helper threads (0 runs every region on the caller).
    pub fn new(workers: usize) -> Self {
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            claim: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            func: UnsafeCell::new(None),
            panic: Mutex::new(None),
            #[cfg(test)]
            inject_missing_closure: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            threads: Mutex::new(Vec::new()),
            idle_respins: AtomicUsize::new(0),
        });
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("strata-cpu-spin-{i}"))
                .spawn(move || worker(&sh))
                .ok();
            if let Some(h) = h {
                shared
                    .threads
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(h.thread().clone());
                handles.push(h);
            }
        }
        Self {
            shared,
            handles: Mutex::new(handles),
            caller: Mutex::new(()),
        }
    }

    /// Runs `f(0..n)` across the workers and the calling thread and returns when every index has finished. Each index runs
    /// exactly once. A task panic is contained; the region keeps claiming and finishing the remaining indices, the first
    /// panic is re-raised on the calling thread after the claim is closed and `func` is cleared. `f` must not call
    /// `par_for` again on the same pool.
    pub fn par_for(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        assert!(n < (1 << 24), "a region of {n} tasks");
        if n == 0 {
            return;
        }
        let _one = self.caller.lock().unwrap_or_else(PoisonError::into_inner);
        let sh = &*self.shared;
        if n == 1 {
            f(0);
            return;
        }
        // Defensive: a region normally takes its panic slot after cleanup, so this is unexpectedly `Some` only if a
        // previous caller vanished; clear it before publishing the new closure.
        *sh.panic.lock().unwrap_or_else(PoisonError::into_inner) = None;
        // SAFETY: the erased lifetime is never used past this function: every claim happens while `done < n`, and this
        // function does not return before `done == n`; a late worker's claim fails (`next >= n`) without touching the pointer.
        let erased: *const Task =
            unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync), *const Task>(f) };
        // SAFETY: no worker reads `func` until it wins a claim below, and none can while `next` holds the closed value.
        unsafe { *sh.func.get() = Some(erased) };
        #[cfg(test)]
        if sh.inject_missing_closure.swap(false, Ordering::AcqRel) {
            // SAFETY: the region is not claimable yet (`claim` still holds the closed value and the epoch is not bumped),
            // so no worker can read `func` before it is cleared for the test's missing-closure state.
            unsafe { *sh.func.get() = None };
        }
        sh.done.store(0, Ordering::Relaxed);
        sh.claim.store((n as u64) << CLAIM_SHIFT, Ordering::Release);
        sh.epoch.fetch_add(1, Ordering::Release);
        if sh.sleepers.load(Ordering::Acquire) > 0 {
            for t in sh
                .threads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
            {
                t.unpark();
            }
        }
        drain(sh);
        while sh.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
        // Close the region: later claims fail, and the pointer is dropped. `done == n` means every valid claim has
        // finished its task and incremented `done`; a late claim obtains `next >= n` and returns without reading `func`.
        sh.claim.store(0, Ordering::Release);
        // SAFETY: every task has finished and no worker can hold a valid claim that still reads `func`.
        unsafe { *sh.func.get() = None };
        let first_panic = sh
            .panic
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        drop(_one);
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    }

    /// Runs `f(index, chunk)` over `chunk`-sized disjoint pieces of `data`, across the workers and the calling
    /// thread, and returns when every piece has been written. The last piece may be shorter. `chunk` must be positive.
    ///
    /// # Panics
    /// When `chunk` is zero.
    pub fn par_for_chunks_mut<T: Send>(
        &self,
        data: &mut [T],
        chunk: usize,
        f: &(dyn Fn(usize, &mut [T]) + Sync),
    ) {
        assert!(chunk > 0, "a chunk of zero elements");
        let n = data.len().div_ceil(chunk);
        if n == 0 {
            return;
        }
        if n == 1 {
            f(0, data);
            return;
        }
        let len = data.len();
        // SAFETY: a pointer into `data` is carried into the region; every piece has one distinct index below `n`,
        // so the `chunk`-sized ranges are disjoint (the last one ends at `len`), and `par_for` does not return until
        // every piece has run, so no reference outlives this borrow.
        let base = data.as_mut_ptr() as usize;
        self.par_for(n, &|i| {
            let start = i * chunk;
            let end = (start + chunk).min(len);
            // SAFETY: as above; `i < n` keeps `start < len`, and the range is inside the original slice.
            let part =
                unsafe { std::slice::from_raw_parts_mut((base as *mut T).add(start), end - start) };
            f(i, part);
        });
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        for t in self
            .shared
            .threads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            t.unpark();
        }
        for h in self
            .handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
        {
            let _ = h.join();
        }
    }
}

/// Drops a panic payload with its destructor contained; if destroying the payload panics, that secondary payload is
/// forgotten so the caller/worker cannot unwind.
fn drop_panic_payload(payload: PanicPayload) {
    if let Err(second) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))) {
        std::mem::forget(second);
    }
}

/// Records the first panic payload in a region; later payloads are dropped with their destructor contained so a worker
/// cannot unwind out of `drain`.
fn record_panic(sh: &Shared, payload: PanicPayload) {
    let mut first = sh.panic.lock().unwrap_or_else(PoisonError::into_inner);
    if first.is_none() {
        *first = Some(payload);
    } else {
        drop_panic_payload(payload);
    }
}

/// Claims and runs indices until the region has none left. Task panics are caught here so neither the caller nor a
/// worker unwinds out of `drain`; every claimed index increments `done` even when its task panics.
fn drain(sh: &Shared) {
    loop {
        let c = sh.claim.fetch_add(1, Ordering::AcqRel);
        let (n, i) = ((c >> CLAIM_SHIFT) as usize, (c & CLAIM_MASK) as usize);
        if i >= n {
            return;
        }
        // SAFETY: the claim succeeded, so the region is open and `func` was published before `next` was reset.
        let Some(f) = (unsafe { *sh.func.get() }) else {
            // Unreachable under the protocol, but never silent: record an error while still counting the claimed index
            // complete so the caller cannot wait forever, and keep claiming the rest of the region.
            record_panic(
                sh,
                Box::new(format!(
                    "SpinPool::par_for: claimed task {i} with no closure"
                )),
            );
            sh.done.fetch_add(1, Ordering::AcqRel);
            continue;
        };
        // SAFETY: the closure outlives the region (see `par_for`).
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*f)(i) }));
        if let Err(payload) = outcome {
            record_panic(sh, payload);
        }
        sh.done.fetch_add(1, Ordering::AcqRel);
    }
}

fn worker(sh: &Shared) {
    let mut seen = sh.epoch.load(Ordering::Acquire);
    let mut idle_since = Instant::now();
    let mut parked_without_work = false;
    loop {
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        let e = sh.epoch.load(Ordering::Acquire);
        if e != seen {
            seen = e;
            drain(sh);
            idle_since = Instant::now();
            parked_without_work = false;
            continue;
        }
        if idle_since.elapsed() < SPIN_BEFORE_PARK {
            if parked_without_work {
                sh.idle_respins.fetch_add(1, Ordering::Relaxed);
                parked_without_work = false;
            }
            std::hint::spin_loop();
            continue;
        }
        sh.sleepers.fetch_add(1, Ordering::AcqRel);
        // re-check after announcing, so a region published in between is not slept through
        if sh.epoch.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
            thread::park_timeout(Duration::from_millis(50));
        }
        sh.sleepers.fetch_sub(1, Ordering::AcqRel);
        // S19-R164: `idle_since` is NOT reset here. A wake with work bumps the epoch and the next pass drains it (which
        // resets the spin window); a timeout or spurious wake parks again at once. Resetting it made every idle worker
        // spin 4 ms out of each 54 ms (7.4% of a core each, forever, on an idle server).
        parked_without_work = sh.epoch.load(Ordering::Acquire) == seen;
    }
}

/// A job for the coordinator thread.
pub type Job = Box<dyn FnOnce() + Send>;

/// A result handle for [`spawn_scoped`]: it keeps the borrowed argument alive until the job has finished (its `Drop`
/// waits), so dropping a handle never leaves the job reading freed memory.
pub struct ScopedJob<'a, R> {
    rx: Option<std::sync::mpsc::Receiver<Option<R>>>,
    done: Arc<AtomicBool>,
    _borrow: std::marker::PhantomData<&'a ()>,
}

impl<R> ScopedJob<'_, R> {
    /// Waits for the job and returns its result (`None` when the job panicked). Spins on the completion flag so a
    /// short CPU job wakes without a blocking syscall; the result is already in the channel when `done` is set.
    pub fn wait(mut self) -> Option<R> {
        while !self.done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        let rx = self.rx.take()?;
        rx.try_recv().ok().flatten()
    }
}

impl<R> Drop for ScopedJob<'_, R> {
    fn drop(&mut self) {
        while !self.done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }
}

/// Runs `f(arg)` on `coord`'s coordinator thread and returns a handle that waits for its result; the borrow of `arg`
/// is tied to the handle and its `Drop` waits for the job. The closure owns everything else it reads, so it is
/// `'static`; a panic inside `f` is caught and reported as `None`.
pub fn spawn_scoped<'a, A: Sync, R: Send + 'static>(
    coord: &Coordinator,
    arg: &'a A,
    f: impl FnOnce(&A) -> R + Send + 'static,
) -> ScopedJob<'a, R> {
    let done = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let done_job = Arc::clone(&done);
    let ptr = arg as *const A as usize;
    coord.submit(Box::new(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `ScopedJob` holds the borrow of `arg` and waits for `done` in `wait`/`Drop`, so the argument is
            // live for the whole job; `A: Sync` makes shared reads safe.
            let arg = unsafe { &*(ptr as *const A) };
            f(arg)
        }))
        .ok();
        let _ = tx.send(result);
        done_job.store(true, Ordering::Release);
    }));
    ScopedJob {
        rx: Some(rx),
        done,
        _borrow: std::marker::PhantomData,
    }
}

/// Capacity of the coordinator's bounded MPMC queue. It is allocated once (power of two); concurrent engines can
/// have at most this many pending jobs, and a full queue backpressures producers instead of losing a job (ADR 0060 D2).
pub(crate) const QUEUE_CAPACITY: usize = 256;

struct Mailbox {
    /// One process-global bounded MPMC queue; any number of producers may submit concurrently.
    queue: ArrayQueue<Job>,
    /// Set when shutdown starts: later submissions are rejected and run on the caller.
    stop: AtomicBool,
    /// Submissions that observed `stop == false` and have not finished enqueueing. Shutdown waits for zero so an
    /// accepted job can never be enqueued after the worker's final drain.
    submits: AtomicUsize,
    /// Set once shutdown has fenced every accepted submission: the worker exits when the queue is empty.
    finish: AtomicBool,
    parked: AtomicBool,
    /// As `Shared::idle_respins`, for the coordinator.
    idle_respins: AtomicUsize,
}

/// One thread that runs submitted jobs in order, spinning for a while after each so the next job starts without a wake-up.
/// Jobs submitted concurrently from several producers are executed in queue order (each producer's order is preserved
/// when no other producer interleaves). A job submitted by the coordinator worker itself runs inline (depth-first),
/// bypassing the queue, so a recursive submit cannot fill and block on the queue only that worker drains.
pub struct Coordinator {
    mb: Arc<Mailbox>,
    thread: Option<JoinHandle<()>>,
}

thread_local! {
    /// True while the current thread is executing a coordinator job (including nested inline submissions from it).
    static IN_COORDINATOR_JOB: Cell<bool> = const { Cell::new(false) };
}

/// Restores the previous worker-origin flag even if a job unwinds.
struct InJobGuard {
    prev: bool,
}

impl InJobGuard {
    fn enter() -> Self {
        Self {
            prev: IN_COORDINATOR_JOB.with(|flag| flag.replace(true)),
        }
    }
}

impl Drop for InJobGuard {
    fn drop(&mut self) {
        IN_COORDINATOR_JOB.with(|flag| flag.set(self.prev));
    }
}

fn in_coordinator_job() -> bool {
    IN_COORDINATOR_JOB.with(Cell::get)
}

/// Common job execution for every coordinator path (worker, recursive inline, no-thread inline and after-shutdown
/// inline). It keeps the inline-recursion flag active for the job and through destruction of its panic payload
/// (including the contained secondary-destructor path), so a payload destructor that submits work from the coordinator
/// worker runs inline too and cannot deadlock on the queue. Job and payload-destructor unwinds are contained, so they
/// cannot kill the consumer or escape to a caller. The coordinator does not itself publish a panicking job's cell or
/// `Inflight` completion; that job's own cleanup (for CPU-pool jobs, `cpu_pool::spawn`'s unwind guard) must do so before
/// unwinding, or an `Inflight` for that particular job could wait forever.
fn run_job(job: Job) {
    let _in_job = InJobGuard::enter();
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
        drop_panic_payload(payload);
    }
}

impl Default for Coordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl Coordinator {
    /// A coordinator with one spinning worker thread.
    pub fn new() -> Self {
        let mb = Arc::new(Mailbox {
            queue: ArrayQueue::new(QUEUE_CAPACITY),
            stop: AtomicBool::new(false),
            submits: AtomicUsize::new(0),
            finish: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            idle_respins: AtomicUsize::new(0),
        });
        let m = Arc::clone(&mb);
        let thread = thread::Builder::new()
            .name("strata-cpu-coord".into())
            .spawn(move || {
                let mut idle_since = Instant::now();
                let mut parked_without_work = false;
                loop {
                    if let Some(job) = m.queue.pop() {
                        run_job(job);
                        idle_since = Instant::now();
                        parked_without_work = false;
                        continue;
                    }
                    if m.finish.load(Ordering::Acquire) {
                        // Every accepted job was enqueued before `finish` was set. The pop above may have run
                        // before that became visible, so drain once more after observing it, then exit.
                        while let Some(job) = m.queue.pop() {
                            run_job(job);
                        }
                        return;
                    }
                    if idle_since.elapsed() < SPIN_BEFORE_PARK {
                        if parked_without_work {
                            m.idle_respins.fetch_add(1, Ordering::Relaxed);
                            parked_without_work = false;
                        }
                        std::hint::spin_loop();
                        continue;
                    }
                    m.parked.store(true, Ordering::SeqCst);
                    // re-check after announcing parked, so a push between the empty check and the park is not missed
                    if m.queue.is_empty() && !m.finish.load(Ordering::SeqCst) {
                        thread::park_timeout(Duration::from_millis(50));
                    }
                    m.parked.store(false, Ordering::SeqCst);
                    // S19-R164: no reset of `idle_since` (see `worker`): a job resets it when it runs
                    parked_without_work = m.queue.is_empty();
                }
            })
            .ok();
        Self { mb, thread }
    }

    /// Hands `job` to the coordinator queue, waiting while the bounded queue is full. Every execution path (worker,
    /// recursive inline, no-thread inline and after-shutdown inline) uses `run_job`: job panics and panicking
    /// panic-payload destructors are contained, so `submit` returns normally rather than propagating them to the caller
    /// (this settles the no-thread/after-shutdown path's earlier direct-call panic propagation). Inline jobs run
    /// depth-first, ahead of queued jobs, and nested submissions from them are inline too.
    pub fn submit(&self, job: Job) {
        if in_coordinator_job() {
            return run_job(job);
        }
        let Some(thread) = &self.thread else {
            return run_job(job);
        };
        // Register before checking `stop`; shutdown sets `stop` and then waits for `submits == 0` before setting
        // `finish`, so an accepted submission's push is always visible to the worker's final drain.
        self.mb.submits.fetch_add(1, Ordering::SeqCst);
        if self.mb.stop.load(Ordering::SeqCst) {
            self.mb.submits.fetch_sub(1, Ordering::SeqCst);
            return run_job(job);
        }
        let mut job = job;
        let mut spins = 0u32;
        loop {
            match self.mb.queue.push(job) {
                Ok(()) => break,
                Err(back) => {
                    job = back;
                    if spins < 64 {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }
        if self.mb.parked.load(Ordering::SeqCst) {
            thread.thread().unpark();
        }
        self.mb.submits.fetch_sub(1, Ordering::SeqCst);
    }

    /// Stops accepting submissions, waits for every accepted submission to finish enqueueing, and lets the worker
    /// drain the accepted jobs and exit. Idempotent; `Drop` calls it and joins the worker.
    pub fn shutdown(&self) {
        self.mb.stop.store(true, Ordering::SeqCst);
        while self.mb.submits.load(Ordering::SeqCst) != 0 {
            std::thread::yield_now();
        }
        self.mb.finish.store(true, Ordering::SeqCst);
        if let Some(t) = &self.thread {
            t.thread().unpark();
        }
    }

    /// Pending jobs in the bounded queue (test/diagnostic helper).
    #[cfg(test)]
    pub(crate) fn queued(&self) -> usize {
        self.mb.queue.len()
    }
}

#[cfg(test)]
impl SpinPool {
    /// Test-only: true when no region is open (`claim`'s task count is zero; late closed claims may still bump its low
    /// next-index bits) and the erased closure pointer has been cleared.
    pub(crate) fn region_cleaned(&self) -> bool {
        // SAFETY: test diagnostic after `par_for` returned (or unwound); no writer runs concurrently, and the option is
        // only read here.
        self.shared.claim.load(Ordering::Acquire) >> CLAIM_SHIFT == 0
            && unsafe { (*self.shared.func.get()).is_none() }
    }

    /// Test-only: make the next `par_for` publish a claimable region without its closure.
    pub(crate) fn arm_missing_closure_for_test(&self) {
        self.shared
            .inject_missing_closure
            .store(true, Ordering::Release);
    }
}

impl Drop for Coordinator {
    fn drop(&mut self) {
        self.shutdown();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Coordinator, SpinPool};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn spawn_scoped_borrows_and_returns_the_result() {
        let c = Coordinator::new();
        let data = vec![3u32, 5, 7];
        let sum = super::spawn_scoped(&c, &data, |d| d.iter().sum::<u32>()).wait();
        assert_eq!(sum, Some(15));
    }

    #[test]
    fn every_index_runs_exactly_once_across_many_regions() {
        let pool = SpinPool::new(3);
        for round in 0..2000usize {
            let n = 1 + round % 37;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.par_for(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "round {round}"
            );
        }
        assert!(pool.region_cleaned());
    }

    #[test]
    fn par_for_chunks_mut_writes_every_chunk_once() {
        let pool = SpinPool::new(3);
        for len in [1usize, 7, 64, 65, 600] {
            for chunk in [1usize, 8, 64] {
                for round in 0..20u32 {
                    let mut data = vec![0u32; len];
                    pool.par_for_chunks_mut(&mut data, chunk, &|i, part| {
                        for (k, v) in part.iter_mut().enumerate() {
                            *v = (i * 1000 + k) as u32 + round;
                        }
                    });
                    let want: Vec<u32> = (0..len)
                        .map(|j| ((j / chunk) * 1000 + j % chunk) as u32 + round)
                        .collect();
                    assert_eq!(data, want, "len {len} chunk {chunk}");
                }
            }
        }
    }

    #[test]
    fn a_pool_without_workers_runs_on_the_caller() {
        let pool = SpinPool::new(0);
        let sum = AtomicUsize::new(0);
        pool.par_for(10, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 45);
    }

    #[test]
    fn a_missing_closure_is_reported_and_the_pool_recovers() {
        let pool = SpinPool::new(2);
        pool.arm_missing_closure_for_test();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.par_for(16, &|_| {});
        }));
        assert!(panicked.is_err());
        assert!(pool.region_cleaned());
        let sum = AtomicUsize::new(0);
        pool.par_for(8, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 28);
        assert!(pool.region_cleaned());
    }

    // covers S19-R164
    #[test]
    fn an_idle_pool_stays_parked_and_still_wakes_for_work() {
        let pool = SpinPool::new(3);
        let c = Coordinator::new();
        c.submit(Box::new(|| {}));
        pool.par_for(8, &|_| {});
        // four park timeouts (50 ms) with no work: an idle worker must go back to sleep, not spin again
        std::thread::sleep(std::time::Duration::from_millis(230));
        assert_eq!(
            pool.shared.idle_respins.load(Ordering::Relaxed),
            0,
            "idle workers spun again after a park"
        );
        assert_eq!(
            c.mb.idle_respins.load(Ordering::Relaxed),
            0,
            "the idle coordinator spun again after a park"
        );
        let sum = AtomicUsize::new(0);
        pool.par_for(64, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 63 * 64 / 2);
        let (tx, rx) = std::sync::mpsc::channel();
        c.submit(Box::new(move || tx.send(7).unwrap()));
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(1)), Ok(7));
    }

    #[test]
    fn a_coordinator_without_a_thread_runs_the_job_itself() {
        let mut c = Coordinator::new();
        c.shutdown();
        let t = c.thread.take().unwrap();
        t.join().unwrap();
        for want in [1, 2] {
            let (tx, rx) = std::sync::mpsc::channel();
            c.submit(Box::new(move || tx.send(want).unwrap()));
            assert_eq!(rx.try_recv(), Ok(want));
        }
    }

    #[test]
    fn workers_wake_after_parking() {
        let pool = SpinPool::new(2);
        std::thread::sleep(std::time::Duration::from_millis(120));
        let sum = AtomicUsize::new(0);
        pool.par_for(64, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 63 * 64 / 2);
    }

    #[test]
    fn the_coordinator_runs_jobs_in_order_and_wakes_after_parking() {
        let c = Coordinator::new();
        assert_eq!(c.queued(), 0);
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        for round in 0..2 {
            for i in 0..50 {
                let l = std::sync::Arc::clone(&log);
                c.submit(Box::new(move || l.lock().unwrap().push(round * 100 + i)));
            }
            std::thread::sleep(std::time::Duration::from_millis(120));
        }
        let got = log.lock().unwrap().clone();
        let want: Vec<i32> = (0..2)
            .flat_map(|r| (0..50).map(move |i| r * 100 + i))
            .collect();
        assert_eq!(got, want);
    }
}
