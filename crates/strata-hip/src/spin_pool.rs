//! A small persistent pool of spinning threads for the CPU expert pool (ADR 0051 step 3).
//!
//! The rayon path pays a thread wake-up for every job and two fork-joins inside it; one decode layer's CPU job is a few
//! hundred microseconds, so that latency sits on the critical path (the device waits for the result in `k_cpu_join`).
//! This pool keeps its workers spinning on an epoch counter while work is flowing and parks them after a quiet spell
//! (so an idle server burns nothing: a park that brings no work parks again at once, S19-R164). It is written for one caller at a time: [`SpinPool::par_for`] is a synchronous
//! parallel loop, the calling thread works too, and when it returns no worker touches the closure any more.

use std::cell::UnsafeCell;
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

struct Shared {
    /// Bumped once per region; workers spin on it.
    epoch: AtomicU64,
    /// The region's task count (high 24 bits) and the next index to claim (low 40 bits) in ONE word, so a claim can never pair
    /// an index of one region with the size of another (a closed region is `0`: every claim fails).
    claim: AtomicU64,
    /// Tasks finished in the region.
    done: AtomicUsize,
    func: UnsafeCell<Option<*const Task>>,
    stop: AtomicBool,
    /// Workers that are parked (or about to park); `par_for` unparks all when it is non-zero.
    sleepers: AtomicUsize,
    threads: Mutex<Vec<Thread>>,
    /// Spin phases a worker began after a park that brought no work (a timeout): each is `SPIN_BEFORE_PARK` of a core burnt
    /// by an idle pool. A diagnostic for the tests.
    idle_respins: AtomicUsize,
}

// SAFETY: `func` is written only by the one `par_for` caller, before the epoch is bumped with release order, and read by
// workers only after a successful claim (which acquires that write); the pointee outlives every claim (see `par_for`).
unsafe impl Sync for Shared {}
// SAFETY: the raw pointer in `func` is only ever dereferenced under the protocol above.
unsafe impl Send for Shared {}

/// The pool: `workers` spinning threads plus the calling thread.
pub(crate) struct SpinPool {
    shared: Arc<Shared>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    /// Serialises callers (one region at a time).
    caller: Mutex<()>,
}

impl SpinPool {
    /// A pool with `workers` helper threads (0 runs every region on the caller).
    pub(crate) fn new(workers: usize) -> Self {
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            claim: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            func: UnsafeCell::new(None),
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
    /// exactly once. `f` must not call `par_for` again on the same pool.
    pub(crate) fn par_for(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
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
        // SAFETY: the erased lifetime is never used past this function: every claim happens while `done < n`, and this
        // function does not return before `done == n`; a late worker's claim fails (`next >= n`) without touching the pointer.
        let erased: *const Task =
            unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync), *const Task>(f) };
        // SAFETY: no worker reads `func` until it wins a claim below, and none can while `next` holds the closed value.
        unsafe { *sh.func.get() = Some(erased) };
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
        // close the region: later claims fail, and the pointer is dropped
        sh.claim.store(0, Ordering::Release);
        // SAFETY: every task has finished and no new claim can succeed.
        unsafe { *sh.func.get() = None };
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

/// Claims and runs indices until the region has none left.
fn drain(sh: &Shared) {
    loop {
        let c = sh.claim.fetch_add(1, Ordering::AcqRel);
        let (n, i) = ((c >> CLAIM_SHIFT) as usize, (c & CLAIM_MASK) as usize);
        if i >= n {
            return;
        }
        // SAFETY: the claim succeeded, so the region is open and `func` was published before `next` was reset.
        let Some(f) = (unsafe { *sh.func.get() }) else {
            return;
        };
        // SAFETY: the closure outlives the region (see `par_for`).
        unsafe { (*f)(i) };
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
type Job = Box<dyn FnOnce() + Send>;

struct Mailbox {
    slot: Mutex<Option<Job>>,
    ready: AtomicBool,
    parked: AtomicBool,
    stop: AtomicBool,
    /// As `Shared::idle_respins`, for the coordinator.
    idle_respins: AtomicUsize,
}

/// One thread that runs submitted jobs in order, spinning for a while after each so the next job starts without a wake-up.
pub(crate) struct Coordinator {
    mb: Arc<Mailbox>,
    thread: Option<JoinHandle<()>>,
}

impl Coordinator {
    pub(crate) fn new() -> Self {
        let mb = Arc::new(Mailbox {
            slot: Mutex::new(None),
            ready: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            idle_respins: AtomicUsize::new(0),
        });
        let m = Arc::clone(&mb);
        let thread = thread::Builder::new()
            .name("strata-cpu-coord".into())
            .spawn(move || {
                let mut idle_since = Instant::now();
                let mut parked_without_work = false;
                loop {
                    if m.stop.load(Ordering::Acquire) {
                        return;
                    }
                    if m.ready.load(Ordering::Acquire) {
                        let job = m.slot.lock().unwrap_or_else(PoisonError::into_inner).take();
                        m.ready.store(false, Ordering::Release);
                        if let Some(job) = job {
                            job();
                        }
                        idle_since = Instant::now();
                        parked_without_work = false;
                    } else if idle_since.elapsed() < SPIN_BEFORE_PARK {
                        if parked_without_work {
                            m.idle_respins.fetch_add(1, Ordering::Relaxed);
                            parked_without_work = false;
                        }
                        std::hint::spin_loop();
                    } else {
                        m.parked.store(true, Ordering::SeqCst);
                        if !m.ready.load(Ordering::SeqCst) && !m.stop.load(Ordering::SeqCst) {
                            thread::park_timeout(Duration::from_millis(50));
                        }
                        m.parked.store(false, Ordering::SeqCst);
                        // S19-R164: no reset of `idle_since` (see `worker`): a job resets it when it runs
                        parked_without_work = !m.ready.load(Ordering::Acquire);
                    }
                }
            })
            .ok();
        Self { mb, thread }
    }

    /// Hands `job` to the coordinator (jobs run one after another; the caller waits for the previous one first).
    /// Without a thread (the system refused one) the caller runs it: whoever waits for the job would wait forever.
    pub(crate) fn submit(&self, job: Job) {
        let Some(thread) = &self.thread else {
            return job();
        };
        while self.mb.ready.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        *self.mb.slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(job);
        self.mb.ready.store(true, Ordering::SeqCst);
        if self.mb.parked.load(Ordering::SeqCst) {
            thread.thread().unpark();
        }
    }
}

impl Drop for Coordinator {
    fn drop(&mut self) {
        self.mb.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Coordinator, SpinPool};
    use std::sync::atomic::{AtomicUsize, Ordering};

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
        c.mb.stop.store(true, Ordering::SeqCst);
        let t = c.thread.take().unwrap();
        t.thread().unpark();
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
