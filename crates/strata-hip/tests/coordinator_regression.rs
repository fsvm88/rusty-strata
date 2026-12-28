//! Regression and characterisation tests for the process-global CPU coordinator (ADR 0060 D2) and the
//! `SpinPool` caller/panic contracts. Host-only: no HIP device or model is touched.
//!
//! The coordinator lives in a private module, so the test target includes its source directly (the same way
//! the external sweep repro did). This keeps the test independent of the crate's HIP build features.

#[path = "../src/spin_pool.rs"]
mod spin_pool;

use spin_pool::{Coordinator, QUEUE_CAPACITY, SpinPool};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc};
use std::time::{Duration, Instant};

const PRODUCERS: usize = 8;
const PER_PRODUCER: usize = 1000;
const TOTAL: usize = PRODUCERS * PER_PRODUCER;

struct PanickingPayload;

impl Drop for PanickingPayload {
    fn drop(&mut self) {
        panic!("intentional panic-payload destructor");
    }
}

struct RecursiveSubmitPayload {
    coordinator: Arc<Coordinator>,
    completed: Arc<AtomicUsize>,
}

impl Drop for RecursiveSubmitPayload {
    fn drop(&mut self) {
        let completed = Arc::clone(&self.completed);
        self.coordinator.submit(Box::new(move || {
            completed.fetch_add(1, Ordering::Relaxed);
        }));
    }
}

/// Multiple producers must deliver every accepted job exactly once: no lost id, no duplicate.
#[test]
fn multiple_producers_execute_every_job_exactly_once() {
    let c = Arc::new(Coordinator::new());
    let (tx, rx) = mpsc::channel();
    let barrier = Arc::new(Barrier::new(PRODUCERS + 1));
    let mut threads = Vec::with_capacity(PRODUCERS);
    for producer in 0..PRODUCERS {
        let c = Arc::clone(&c);
        let tx = tx.clone();
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            for sequence in 0..PER_PRODUCER {
                let id = producer * PER_PRODUCER + sequence;
                let tx = tx.clone();
                c.submit(Box::new(move || {
                    let _ = tx.send(id);
                }));
            }
        }));
    }
    drop(tx);
    barrier.wait();
    for t in threads {
        t.join().unwrap();
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut seen = vec![0usize; TOTAL];
    let mut messages = 0usize;
    while Instant::now() < deadline && messages < TOTAL {
        match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(id) => {
                assert!(id < TOTAL, "id {id} out of range");
                seen[id] += 1;
                messages += 1;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let missing: Vec<usize> = seen
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| (n == 0).then_some(i))
        .collect();
    let duplicates = seen.iter().filter(|&&n| n > 1).count();
    assert_eq!(
        (messages, missing.len(), duplicates),
        (TOTAL, 0, 0),
        "producers={PRODUCERS}: messages={messages}, missing={}, duplicated ids={duplicates}",
        missing.len()
    );
    drop(c);
}

/// Dropping the coordinator must run every job accepted before the drop before the worker exits.
#[test]
fn shutdown_drains_accepted_jobs_before_exit() {
    let c = Coordinator::new();
    let started = Arc::new(AtomicBool::new(false));
    let ran = Arc::new(AtomicBool::new(false));
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let releaser = {
        let started = Arc::clone(&started);
        std::thread::spawn(move || {
            while !started.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            // Let the main thread queue the next job and begin dropping the coordinator.
            std::thread::sleep(Duration::from_millis(50));
            let _ = release_tx.send(());
        })
    };
    // Job 0 blocks until released, so job 1 is still accepted and pending when drop starts.
    c.submit(Box::new(move || {
        started.store(true, Ordering::Release);
        let _ = release_rx.recv();
    }));
    let ran2 = Arc::clone(&ran);
    c.submit(Box::new(move || {
        ran2.store(true, Ordering::Release);
    }));
    drop(c);
    releaser.join().unwrap();
    assert!(
        ran.load(Ordering::Acquire),
        "an accepted job was discarded on shutdown"
    );
}

/// Single-producer ordering must hold across a job burst and an idle park/wake gap.
#[test]
fn single_producer_preserves_order_and_wakes_after_parking() {
    let c = Coordinator::new();
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    for round in 0..2 {
        for i in 0..50 {
            let log = Arc::clone(&log);
            c.submit(Box::new(move || {
                log.lock().unwrap().push(round * 100 + i as usize)
            }));
        }
        let want_len = (round + 1) * 50;
        let deadline = Instant::now() + Duration::from_secs(2);
        while log.lock().unwrap().len() < want_len {
            assert!(Instant::now() < deadline, "jobs did not finish in time");
            std::thread::yield_now();
        }
        // Longer than the 4 ms spin window and one 50 ms park timeout: the worker parks, then must wake.
        std::thread::sleep(Duration::from_millis(120));
    }
    let got = log.lock().unwrap().clone();
    let want: Vec<usize> = (0..2)
        .flat_map(|r| (0..50).map(move |i| r * 100 + i))
        .collect();
    assert_eq!(got, want);
}

/// A panicking job must not kill the consumer thread and strand later accepted jobs.
#[test]
fn a_panicking_job_does_not_strand_later_jobs() {
    let c = Coordinator::new();
    let (tx, rx) = mpsc::channel();
    c.submit(Box::new(|| panic!("intentional job panic")));
    c.submit(Box::new(move || {
        let _ = tx.send(11);
    }));
    assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(11));
    drop(c);
}

/// Dropping a job's panic payload must also be contained: a panicking payload destructor cannot kill the consumer.
/// The test uses shutdown draining and a non-blocking check, not a timeout, as the completion proof.
#[test]
fn a_panicking_payload_destructor_does_not_kill_the_consumer() {
    let c = Coordinator::new();
    let started = Arc::new(AtomicBool::new(false));
    let started_job = Arc::clone(&started);
    c.submit(Box::new(move || {
        started_job.store(true, Ordering::Release);
        std::panic::panic_any(PanickingPayload);
    }));
    while !started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    let ran = Arc::new(AtomicUsize::new(0));
    let ran_job = Arc::clone(&ran);
    let (tx, rx) = mpsc::channel();
    c.submit(Box::new(move || {
        ran_job.fetch_add(1, Ordering::Relaxed);
        let _ = tx.send(());
    }));
    drop(c);
    assert_eq!(
        ran.load(Ordering::Relaxed),
        1,
        "a later accepted job must run exactly once after a panicking payload destructor"
    );
    assert!(
        rx.try_recv().is_ok(),
        "the later accepted job did not complete before shutdown drained"
    );
}

/// After-shutdown inline execution uses the same containment as queued jobs: neither a job panic nor a panicking
/// payload destructor escapes to the caller, and a later inline job still runs.
#[test]
fn after_shutdown_inline_jobs_contain_panics_and_payload_drops() {
    let c = Coordinator::new();
    c.shutdown();
    c.submit(Box::new(|| panic!("intentional inline job panic")));
    c.submit(Box::new(|| std::panic::panic_any(PanickingPayload)));
    let ran = Arc::new(AtomicUsize::new(0));
    let ran_job = Arc::clone(&ran);
    c.submit(Box::new(move || {
        ran_job.fetch_add(1, Ordering::Relaxed);
    }));
    assert_eq!(ran.load(Ordering::Relaxed), 1);
    drop(c);
}

/// A panic-payload destructor runs while the worker-origin guard is still active, so its submit into a full queue runs
/// inline instead of blocking the sole consumer. Completion is observed by a channel from the last queued job.
#[test]
fn recursive_payload_destructor_submit_while_queue_full_runs_inline() {
    let c = Arc::new(Coordinator::new());
    let completed = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    {
        let c_job = Arc::clone(&c);
        let completed_job = Arc::clone(&completed);
        c.submit(Box::new(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
            std::panic::panic_any(RecursiveSubmitPayload {
                coordinator: c_job,
                completed: completed_job,
            });
        }));
    }
    entered_rx.recv().unwrap();

    let (done_tx, done_rx) = mpsc::channel();
    let mut done_tx = Some(done_tx);
    for i in 0..QUEUE_CAPACITY {
        let completed_job = Arc::clone(&completed);
        let done_tx = if i + 1 == QUEUE_CAPACITY {
            done_tx.take()
        } else {
            None
        };
        c.submit(Box::new(move || {
            completed_job.fetch_add(1, Ordering::Relaxed);
            if let Some(tx) = done_tx {
                let _ = tx.send(());
            }
        }));
    }
    release_tx.send(()).unwrap();
    // Blocking receive: after the fix this completes without a timeout; on the old code the sole consumer is stuck in
    // the payload destructor's submit and the last queued job never signals.
    done_rx.recv().unwrap();
    assert_eq!(completed.load(Ordering::Relaxed), QUEUE_CAPACITY + 1);
    drop(c);
}

/// Recursive inline jobs share the same containment: a recursive panic and its panicking payload destructor do not
/// abort the outer job.
#[test]
fn recursive_inline_job_panics_and_payload_drops_are_contained() {
    let c = Arc::new(Coordinator::new());
    let (tx, rx) = mpsc::channel();
    let c_job = Arc::clone(&c);
    c.submit(Box::new(move || {
        c_job.submit(Box::new(|| panic!("intentional recursive job panic")));
        c_job.submit(Box::new(|| std::panic::panic_any(PanickingPayload)));
        let _ = tx.send(23);
    }));
    assert_eq!(rx.recv(), Ok(23));
    drop(c);
}

/// A full bounded queue must backpressure its producer (block in `submit`), then run every job once after draining.
#[test]
fn full_queue_backpressures_producers_without_loss() {
    let c = Arc::new(Coordinator::new());
    let started = Arc::new(AtomicBool::new(false));
    let (release_tx, release_rx) = mpsc::channel::<()>();
    {
        let started = Arc::clone(&started);
        // Job 0 occupies the only consumer until the queue has filled and a producer has blocked on it.
        c.submit(Box::new(move || {
            started.store(true, Ordering::Release);
            let _ = release_rx.recv();
        }));
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while !started.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "consumer did not start job 0");
        std::thread::yield_now();
    }

    let total = QUEUE_CAPACITY + 32;
    let hits: Arc<Vec<AtomicUsize>> = Arc::new((0..total).map(|_| AtomicUsize::new(0)).collect());
    let submitted = Arc::new(AtomicUsize::new(0));
    let producer = {
        let c = Arc::clone(&c);
        let hits = Arc::clone(&hits);
        let submitted = Arc::clone(&submitted);
        std::thread::spawn(move || {
            for i in 0..total {
                let hits = Arc::clone(&hits);
                c.submit(Box::new(move || {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }));
                submitted.fetch_add(1, Ordering::Release);
            }
        })
    };
    let deadline = Instant::now() + Duration::from_secs(2);
    while submitted.load(Ordering::Acquire) < QUEUE_CAPACITY {
        assert!(Instant::now() < deadline, "producer did not fill the queue");
        std::thread::yield_now();
    }
    assert_eq!(
        c.queued(),
        QUEUE_CAPACITY,
        "the queue is bounded at capacity"
    );
    // The next submit finds the queue full and must wait rather than drop the job.
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(submitted.load(Ordering::Acquire), QUEUE_CAPACITY);
    assert!(
        !producer.is_finished(),
        "an extra submit must block on a full queue"
    );

    release_tx.send(()).unwrap();
    producer.join().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let done = hits
            .iter()
            .filter(|h| h.load(Ordering::Relaxed) == 1)
            .count();
        if done == total {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "only {done}/{total} queued jobs ran"
        );
        std::thread::yield_now();
    }
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    drop(c);
}

/// Shutdown rejects new submissions by running them inline and still drains jobs accepted before it began.
#[test]
fn shutdown_rejects_new_submissions_inline_and_drains_accepted() {
    let c = Coordinator::new();
    let started = Arc::new(AtomicBool::new(false));
    let ran_accepted = Arc::new(AtomicBool::new(false));
    let inline = Arc::new(AtomicBool::new(false));
    let (release_tx, release_rx) = mpsc::channel::<()>();
    {
        let started = Arc::clone(&started);
        c.submit(Box::new(move || {
            started.store(true, Ordering::Release);
            let _ = release_rx.recv();
        }));
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while !started.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "consumer did not start job 0");
        std::thread::yield_now();
    }
    let flag = Arc::clone(&ran_accepted);
    c.submit(Box::new(move || flag.store(true, Ordering::Release)));

    c.shutdown();
    let flag = Arc::clone(&inline);
    c.submit(Box::new(move || flag.store(true, Ordering::Release)));
    assert!(
        inline.load(Ordering::Acquire),
        "a rejected submit must run inline, not be discarded"
    );

    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !ran_accepted.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "accepted job was not drained");
        std::thread::yield_now();
    }
    drop(c);
}

fn is_spin_worker() -> bool {
    std::thread::current()
        .name()
        .is_some_and(|n| n.starts_with("strata-cpu-spin"))
}

/// Makes sure at least one worker has started and observed an epoch bump, so a later region can claim on it.
fn wait_for_spin_worker(pool: &SpinPool) {
    for _ in 0..200 {
        let joined = AtomicBool::new(false);
        pool.par_for(8, &|_| {
            if is_spin_worker() {
                joined.store(true, Ordering::Release);
            }
            std::thread::sleep(Duration::from_millis(1));
        });
        if joined.load(Ordering::Acquire) {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("no strata-cpu-spin worker joined a region");
}

/// A worker task panic is contained, every claimed index still finishes, the erased closure/claim are cleaned up
/// before the panic is re-raised on the caller, and the pool serves the next region.
#[test]
fn par_for_worker_panic_cleans_up_and_pool_recovers() {
    let pool = SpinPool::new(2);
    wait_for_spin_worker(&pool);
    let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
    let worker_ran = AtomicBool::new(false);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.par_for(64, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
            if is_spin_worker() {
                worker_ran.store(true, Ordering::Release);
                panic!("intentional worker panic at {i}");
            }
            // Keep caller-side tasks from finishing the region before a worker has panicked.
            let deadline = Instant::now() + Duration::from_secs(5);
            while !worker_ran.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline, "no worker panicked");
                std::thread::yield_now();
            }
        });
    }));
    assert!(panicked.is_err());
    assert!(worker_ran.load(Ordering::Acquire));
    assert!(
        pool.region_cleaned(),
        "worker panic left claim/func live after the region"
    );
    assert!(
        hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
        "every claimed index must run exactly once even when a task panics"
    );
    let sum = AtomicUsize::new(0);
    pool.par_for(8, &|i| {
        sum.fetch_add(i, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 28);
    assert!(pool.region_cleaned());
}

/// A caller-side task panic is contained, remaining indices finish, cleanup happens before re-raising on the caller,
/// and the next region works.
#[test]
fn par_for_caller_panic_cleans_up_and_pool_recovers() {
    let pool = SpinPool::new(2);
    wait_for_spin_worker(&pool);
    let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
    let caller_panicked = AtomicBool::new(false);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.par_for(64, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
            if is_spin_worker() {
                // Two workers can each hold one task here, leaving the caller at least one index to claim and panic on.
                let deadline = Instant::now() + Duration::from_secs(5);
                while !caller_panicked.load(Ordering::Acquire) {
                    assert!(Instant::now() < deadline, "no caller task panicked");
                    std::thread::yield_now();
                }
            } else {
                caller_panicked.store(true, Ordering::Release);
                panic!("intentional caller panic at {i}");
            }
        });
    }));
    assert!(panicked.is_err());
    assert!(caller_panicked.load(Ordering::Acquire));
    assert!(
        pool.region_cleaned(),
        "caller panic left claim/func live after the region"
    );
    assert!(
        hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
        "every claimed index must run exactly once even when a caller task panics"
    );
    let sum = AtomicUsize::new(0);
    pool.par_for(8, &|i| {
        sum.fetch_add(i, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 28);
    assert!(pool.region_cleaned());
}

/// A recursive submit from a coordinator job must not block on a queue full of jobs only that worker can drain.
#[test]
fn recursive_submit_while_queue_full_runs_inline_without_deadlock() {
    let c = Arc::new(Coordinator::new());
    let outer_started = Arc::new(AtomicBool::new(false));
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let (outer_tx, outer_rx) = mpsc::channel::<bool>();
    {
        let c_job = Arc::clone(&c);
        let outer_started = Arc::clone(&outer_started);
        c.submit(Box::new(move || {
            outer_started.store(true, Ordering::Release);
            let _ = go_rx.recv();
            let inline_ran = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&inline_ran);
            c_job.submit(Box::new(move || flag.store(true, Ordering::Release)));
            let _ = outer_tx.send(inline_ran.load(Ordering::Acquire));
        }));
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while !outer_started.load(Ordering::Acquire) {
        assert!(
            Instant::now() < deadline,
            "consumer did not start outer job"
        );
        std::thread::yield_now();
    }
    let queued_hits: Arc<Vec<AtomicUsize>> =
        Arc::new((0..QUEUE_CAPACITY).map(|_| AtomicUsize::new(0)).collect());
    for i in 0..QUEUE_CAPACITY {
        let hits = Arc::clone(&queued_hits);
        c.submit(Box::new(move || {
            hits[i].fetch_add(1, Ordering::Relaxed);
        }));
    }
    assert_eq!(c.queued(), QUEUE_CAPACITY, "queue should be full");
    go_tx.send(()).unwrap();
    assert_eq!(
        outer_rx.recv_timeout(Duration::from_secs(2)),
        Ok(true),
        "recursive submit must run inline and finish before the outer job returns"
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let done = queued_hits
            .iter()
            .filter(|h| h.load(Ordering::Relaxed) == 1)
            .count();
        if done == QUEUE_CAPACITY {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "only {done}/{QUEUE_CAPACITY} queued jobs ran"
        );
        std::thread::yield_now();
    }
    assert!(queued_hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    drop(c);
}

/// A defensive missing-closure claim must record an error (not report success with a skipped index) and still finish
/// the region without stranding the caller.
#[test]
fn par_for_missing_closure_records_panic_and_recovers() {
    let pool = SpinPool::new(2);
    pool.arm_missing_closure_for_test();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.par_for(32, &|_| {
            panic!("closure must not be invoked when func is missing")
        });
    }));
    let payload = match panicked {
        Ok(()) => panic!("missing-closure region returned success silently"),
        Err(payload) => payload,
    };
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied());
    assert!(
        message.is_some_and(|m| m.contains("no closure")),
        "unexpected panic payload: {message:?}"
    );
    assert!(pool.region_cleaned());
    let sum = AtomicUsize::new(0);
    pool.par_for(8, &|i| {
        sum.fetch_add(i, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 28);
    assert!(pool.region_cleaned());
}

/// `SpinPool::par_for` serialises concurrent callers (the caller mutex) while every region runs each index once.
#[test]
fn par_for_services_multiple_callers_exactly_once() {
    let pool = Arc::new(SpinPool::new(2));
    let mut threads = Vec::new();
    for caller in 0..4usize {
        let pool = Arc::clone(&pool);
        threads.push(std::thread::spawn(move || {
            for round in 0..100usize {
                let n = 1 + (caller * 13 + round) % 29;
                let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                pool.par_for(n, &|i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "caller {caller} round {round}"
                );
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

/// A panic in the single-task path (`par_for(1, ..)`) unwinds without poisoning the pool; the next region runs.
/// (A panic in a multi-task region is not characterised here: the old `par_for` leaves its claim open and its
/// erased closure pointer live while workers may still claim, which is a separate concern for the parent.)
#[test]
fn par_for_single_task_panic_leaves_pool_usable() {
    let pool = SpinPool::new(2);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.par_for(1, &|_| panic!("intentional region panic"));
    }));
    assert!(panicked.is_err());
    let sum = AtomicUsize::new(0);
    pool.par_for(8, &|i| {
        sum.fetch_add(i, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 28);
}
