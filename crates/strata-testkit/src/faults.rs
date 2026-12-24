//! Failure injection for the matvec offloads (S27-R010). The backends' own unit tests arm a fault here; a backend asks
//! [`hit`] at the matching place, under `#[cfg(test)]`, so nothing of it is in a build that is not a test:
//!
//! ```ignore
//! #[cfg(test)]
//! if strata_testkit::faults::hit(strata_testkit::faults::Fault::ExpertLaunch) {
//!     return Err(...);
//! }
//! ```
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{NemoChonk, RELU_CLAMP};
use strata_engine::offload::{ExpertRuns, Experts, MatvecOffload, OffloadStats, Stack, register};
use strata_gguf::GgufSet;

/// Where a device call fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// An allocation of the expert store, after its first buffer has been made.
    ExpertAlloc,
    /// Instead of copying bytes of a newcomer into its slot. HIP: between its two halves, once per expert. Vulkan: instead of
    /// submitting the staged copies.
    ExpertUpload,
    /// Launching the experts. HIP: once the first kernel is queued. Vulkan: instead of the submission.
    ExpertLaunch,
    /// Reading the experts' results, after everything has been submitted and before anything has been waited for.
    ExpertReadback,
    /// Launching a dense product, group or FFN (HIP: once the first kernel is queued).
    Launch,
    /// Reading a dense result, after the submission.
    Readback,
    /// Vulkan: ending the recording of a command buffer (`Vulkan::finish`).
    Record,
}

const KINDS: usize = 7;
/// Calls of each kind still to let through, and then to fail.
static ARMED: Mutex<[(usize, usize); KINDS]> = Mutex::new([(0, 0); KINDS]);
static FIRED: AtomicUsize = AtomicUsize::new(0);
static RECORDERS: AtomicI64 = AtomicI64::new(0);

/// Whether this call of `kind` has to fail.
#[must_use]
pub fn hit(kind: Fault) -> bool {
    let mut armed = ARMED.lock().unwrap_or_else(PoisonError::into_inner);
    let (skip, times) = &mut armed[kind as usize];
    if *times == 0 {
        return false;
    }
    if *skip > 0 {
        *skip -= 1;
        return false;
    }
    *times -= 1;
    FIRED.fetch_add(1, Ordering::Relaxed);
    true
}

/// A backend made (`1`) or freed (`-1`) a command buffer.
pub fn recorder(delta: i64) {
    RECORDERS.fetch_add(delta, Ordering::Relaxed);
}

/// Command buffers alive.
#[must_use]
pub fn recorders() -> i64 {
    RECORDERS.load(Ordering::Relaxed)
}

/// Lets `skip` calls of `kind` pass and fails the `times` after them. Hold [`lock`].
pub fn arm(kind: Fault, skip: usize, times: usize) {
    ARMED.lock().unwrap_or_else(PoisonError::into_inner)[kind as usize] = (skip, times);
}

/// Disarms everything; how many calls failed since the last time.
pub fn disarm() -> usize {
    *ARMED.lock().unwrap_or_else(PoisonError::into_inner) = [(0, 0); KINDS];
    FIRED.swap(0, Ordering::Relaxed)
}

/// The faults, the registry and the log are the process's: one test at a time.
pub fn lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    disarm();
    warnings();
    guard
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The process's device warnings since the last call (the engine calls the offload from its pool threads too).
pub fn warnings() -> Vec<String> {
    static LOG: OnceLock<Log> = OnceLock::new();
    let log = LOG.get_or_init(|| {
        let log = Log::default();
        let writer = log.clone();
        tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .init();
        log
    });
    let text = String::from_utf8(std::mem::take(&mut *log.0.lock().unwrap())).unwrap();
    text.lines()
        .filter(|l| l.contains("WARN") && l.contains("strata::device"))
        .map(str::to_owned)
        .collect()
}

/// An offload under test with an expert store of `budget` bytes, and the device bytes of one expert once it has slots.
pub struct Subject {
    pub off: Arc<dyn MatvecOffload>,
    pub per_expert: Box<dyn Fn() -> Option<u64>>,
}

const TOKENS: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 7, 11, 13];
/// Expert items of one [`pass`]: three MoE layers and three experts a token, one token at a time and then as one chunk.
const ITEMS: u64 = 2 * 12 * 3 * 3;
/// Room for every expert of the small model, with any backend's scratch.
pub const ALL: u64 = 1 << 24;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The logits of every token, fed one at a time and then as one chunk.
fn pass(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    let mut out: Vec<Vec<u32>> = TOKENS
        .iter()
        .map(|&t| bits(&m.forward(&mut st, t).unwrap()))
        .collect();
    let mut st = m.new_state_with(KvFormat::F32);
    let all = m.forward_batch_all(&mut st, &TOKENS).unwrap();
    out.extend(all.chunks(all.len() / TOKENS.len()).map(bits));
    out
}

/// The whole model with `kind` failing once at several places, a few times in a row, and always: the logits are the CPU
/// engine's during the failures and after them, each failed call is counted once and one warning says so.
pub fn model_survives(set: &GgufSet, make: &dyn Fn(u64) -> Subject, budgets: &[u64], kind: Fault) {
    let _one = lock();
    let m = NemoChonk::load(set).unwrap();
    let want = pass(&m);
    for &budget in budgets {
        for (skip, times) in [(0, 1), (1, 1), (4, 1), (2, 3), (0, usize::MAX)] {
            // the store asks for its memory once
            if kind == Fault::ExpertAlloc && (skip, times) != (0, 1) {
                continue;
            }
            let at = format!("{kind:?} budget {budget} skip {skip} times {times}");
            let s = make(budget);
            warnings();
            let reg = register(s.off.clone());
            disarm();
            arm(kind, skip, times);
            let during = pass(&m);
            let fired = disarm();
            let seen = s.off.stats();
            let after = pass(&m);
            drop(reg);
            let last = s.off.stats();
            let warned = warnings();
            assert!(fired > 0, "{at}: nothing failed");
            assert!(times == usize::MAX || fired == times, "{at}: {fired}");
            assert!(during == want, "{at}: other logits during the failure");
            assert!(after == want, "{at}: other logits after the failure");
            assert_eq!(warned.len(), 1, "{at}: {warned:#?}");
            let alloc = kind == Fault::ExpertAlloc;
            let count = if alloc { 0 } else { fired as u64 };
            assert_eq!(seen.failed_calls, count, "{at}: {seen:?}");
            assert_eq!(last.failed_calls, count, "{at}: {last:?}");
            // every item is either the device's or the CPU's
            for (st, passes) in [(&seen, 1), (&last, 2)] {
                assert_eq!(
                    st.expert_hits + st.expert_misses,
                    ITEMS * passes,
                    "{at}: {st:?}"
                );
            }
            if alloc {
                assert_eq!((last.expert_hits, last.experts_resident), (0, 0), "{at}");
            } else {
                assert!(last.expert_hits > seen.expert_hits, "{at}: {last:?}");
                assert!(last.experts_resident > 0, "{at}: {last:?}");
                let per = (s.per_expert)().unwrap();
                assert_eq!(last.admission_bytes, last.admissions * per, "{at}");
                assert!(last.admissions >= last.experts_resident, "{at}");
            }
            assert!(last.products > seen.products, "{at}: {last:?}");
        }
    }
}

/// One call of [`MatvecOffload::experts`]: what it gave, and what `rest` was called with.
fn call(
    off: &dyn MatvecOffload,
    set: &GgufSet,
    ids: &[usize],
    seed: usize,
) -> (Option<ExpertRuns>, Vec<Vec<bool>>) {
    call_beside(off, set, ids, seed, &mut || {})
}

/// [`call`] with `beside` run while the experts are on the device.
fn call_beside(
    off: &dyn MatvecOffload,
    set: &GgufSet,
    ids: &[usize],
    seed: usize,
    beside: &mut dyn FnMut(),
) -> (Option<ExpertRuns>, Vec<Vec<bool>>) {
    let stack = |name: &str| {
        let info = set.tensor_info(name).unwrap();
        Stack {
            data: set.tensor_data(name).unwrap(),
            ty: info.ty,
            rows: info.dims[1] as usize,
            cols: info.dims[0] as usize,
            n: info.dims[2] as usize,
        }
    };
    let (up, down) = (
        stack("blk.2.ffn_up_exps.weight"),
        stack("blk.2.ffn_down_exps.weight"),
    );
    let x: Vec<f32> = (0..up.cols)
        .map(|i| ((i * 7 + seed * 13) % 29) as f32 * 0.11 - 1.5)
        .collect();
    let job = Experts {
        up,
        down,
        ids,
        token: &vec![0; ids.len()],
        x: &x,
        inv: 1.0 / RELU_CLAMP,
        clamp: RELU_CLAMP,
    };
    let mut rest = Vec::new();
    let r = off.experts(&job, &mut |held| {
        rest.push(held.to_vec());
        beside();
    });
    (r, rest)
}

/// A dense product that fails before the experts' next call, and one that fails while they run. With one queue for both
/// (`shared`) the error may be that of an expert's upload, so nothing stays resident and a launch it ran beside gives no
/// values; with a queue of their own the experts are untouched. Either way it is one failed call.
pub fn a_dense_failure_beside_the_store(
    set: &GgufSet,
    make: &dyn Fn(u64) -> Subject,
    shared: bool,
) {
    let _one = lock();
    let clean = make(ALL);
    let name = "blk.2.attn_output.weight";
    let info = set.tensor_info(name).unwrap();
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    let x: Vec<f32> = (0..cols).map(|i| (i % 7) as f32 - 3.0).collect();
    let dense = |s: &Subject| {
        let data = set.tensor_data(name).unwrap();
        s.off
            .matvec(data, info.ty, rows, cols, &x, &mut vec![0.0; rows])
    };
    for kind in [Fault::Launch, Fault::Readback] {
        let s = make(ALL);
        let at = format!("{kind:?}, shared {shared}");
        check_call(&s, &clean, set, &[0, 1, 2], 1, &at);
        assert!(dense(&s), "{at}: the product is not the device's");
        check_call(&s, &clean, set, &[2, 0, 1], 2, &at);
        assert_eq!(s.off.stats().admissions, 3, "{at}: nothing had failed");
        let again = if shared { 3 } else { 0 };

        disarm();
        arm(kind, 0, 1);
        assert!(!dense(&s), "{at}");
        assert_eq!(disarm(), 1, "{at}: nothing failed");
        for seed in [3, 4] {
            // copied again once, not at every call from now on
            check_call(&s, &clean, set, &[1, 2, 0], seed, &at);
            let st = s.off.stats();
            assert_eq!(st.admissions, 3 + again, "{at}: {st:?}");
            assert_eq!((st.experts_resident, st.failed_calls), (3, 1), "{at}");
        }

        let before = s.off.stats();
        arm(kind, 0, 1);
        let mut took = true;
        let (got, rest) = call_beside(&*s.off, set, &[0, 1, 2], 5, &mut || took = dense(&s));
        assert_eq!((disarm(), took), (1, false), "{at}: nothing failed");
        let (held, out) = got.unwrap_or_else(|| panic!("{at}: not taken"));
        assert_eq!(rest, [held], "{at}");
        assert_eq!(out.is_none(), shared, "{at}: values beside the failure");
        let st = s.off.stats();
        assert_eq!(st.failed_calls, 2, "{at}: {st:?}");
        let misses = st.expert_misses - before.expert_misses;
        assert_eq!(misses, again, "{at}: {st:?}");
        for seed in [6, 7] {
            check_call(&s, &clean, set, &[2, 1, 0], seed, &at);
            let st = s.off.stats();
            assert_eq!(st.admissions, before.admissions + again, "{at}: {st:?}");
        }
    }
}

/// All of `ids` on the device, with the bits another offload that never failed gives.
fn check_call(s: &Subject, clean: &Subject, set: &GgufSet, ids: &[usize], seed: usize, at: &str) {
    let (got, rest) = call(&*s.off, set, ids, seed);
    let (want, _) = call(&*clean.off, set, ids, seed);
    let (held, out) = got.unwrap_or_else(|| panic!("{at}: not taken"));
    let (want_held, want) = want.expect("a clean store takes the job");
    assert!(held.iter().chain(&want_held).all(|h| *h), "{at}: {held:?}");
    assert_eq!(rest, [held], "{at}");
    let out = out.unwrap_or_else(|| panic!("{at}: failed"));
    assert!(bits(&out) == bits(&want.unwrap()), "{at}: other values");
}

/// The store call by call: what a failed upload, launch and read-back leave resident and count, and that the next call, with
/// other inputs, is right. `settled` is asked right after each failed call whether the device was waited for.
pub fn store_calls_survive(
    set: &GgufSet,
    make: &dyn Fn(u64) -> Subject,
    settled: &dyn Fn() -> bool,
) {
    let _one = lock();
    let clean = make(ALL);
    // an upload that fails: three newcomers beside three residents, then all eight at once (the stage's whole size)
    for (first, ids) in [
        (vec![0, 1, 2], vec![3, 4, 5]),
        (vec![], vec![0, 1, 2, 3, 4, 5, 6, 7]),
    ] {
        let s = make(ALL);
        let at = format!("upload of {ids:?}");
        if !first.is_empty() {
            check_call(&s, &clean, set, &first, 1, &at);
        }
        let n = first.len() as u64;
        let before = s.off.stats();
        assert_eq!((before.experts_resident, before.admissions), (n, n), "{at}");
        assert_eq!((before.expert_hits, before.expert_misses), (n, 0), "{at}");
        warnings();
        disarm();
        arm(Fault::ExpertUpload, 0, 1);
        let (got, rest) = call(&*s.off, set, &ids, 2);
        assert_eq!(disarm(), 1, "{at}: nothing failed");
        assert!(settled(), "{at}: the device was not waited for");
        // the CPU computes everything, told so in either of the two ways
        match got {
            None => assert!(rest.is_empty(), "{at}: {rest:?}"),
            Some((held, out)) => {
                assert!(out.is_none(), "{at}: values from a failed call");
                assert_eq!(rest, [held], "{at}");
            }
        }
        let st = s.off.stats();
        // no slot can be trusted, so none may be resident
        assert_eq!(st.experts_resident, 0, "{at}: {st:?}");
        assert_eq!(st.failed_calls, 1, "{at}: {st:?}");
        let items = (st.expert_hits, st.expert_misses);
        assert_eq!(items, (n, ids.len() as u64), "{at}");
        assert_eq!(warnings().len(), 1, "{at}");
        let all: Vec<usize> = (0..8).collect();
        check_call(&s, &clean, set, &all, 3, &at);
        let st = s.off.stats();
        assert_eq!(st.experts_resident, 8, "{at}: {st:?}");
        assert_eq!(
            st.admission_bytes,
            st.admissions * (s.per_expert)().unwrap()
        );
        assert!(st.admissions >= n + 8, "{at}: {st:?}");
        // the second failure says nothing more
        arm(Fault::ExpertLaunch, 0, 1);
        call(&*s.off, set, &[1, 2], 4);
        assert_eq!(disarm(), 1, "{at}: nothing failed");
        assert_eq!(warnings(), Vec::<String>::new(), "{at}");
        assert_eq!(s.off.stats().failed_calls, 2, "{at}");
    }
    for kind in [Fault::ExpertLaunch, Fault::ExpertReadback] {
        let s = make(ALL);
        let at = format!("{kind:?}");
        check_call(&s, &clean, set, &[0, 1, 2], 1, &at);
        warnings();
        for round in 1..=3u64 {
            disarm();
            arm(kind, 0, 1);
            let ids = [2, 3, 1, 6];
            let (got, rest) = call(&*s.off, set, &ids, 20 + round as usize);
            assert_eq!(disarm(), 1, "{at}: nothing failed");
            assert!(settled(), "{at}: the device was not waited for");
            let (held, out) = got.unwrap_or_else(|| panic!("{at}: not taken"));
            assert!(out.is_none(), "{at}: values from a failed call");
            assert_eq!(rest, [held], "{at}: rest runs once");
            let st = s.off.stats();
            assert_eq!(st.failed_calls, round, "{at}: {st:?}");
            assert_eq!(st.expert_misses, 4 * round, "{at}: {st:?}");
            // at once, with other inputs and items: nothing of the failed call may reach this one
            check_call(&s, &clean, set, &[6, 0, 5], 40 + round as usize, &at);
            assert_eq!(s.off.stats().expert_hits, 3 + 3 * round, "{at}");
            assert_eq!(warnings().len(), usize::from(round == 1), "{at}");
        }
    }
}

/// A store the card has no room for: off for good after one warning, no failed call, every item the CPU's, and what had been
/// allocated (`device_bytes`) is given back.
pub fn a_failed_allocation_turns_the_store_off(
    set: &GgufSet,
    make: &dyn Fn(u64) -> Subject,
    device_bytes: &dyn Fn() -> u64,
) {
    let _one = lock();
    let s = make(ALL);
    let bytes = device_bytes();
    warnings();
    disarm();
    arm(Fault::ExpertAlloc, 0, 1);
    for n in 1..=3u64 {
        let (got, rest) = call(&*s.off, set, &[0, 1, 2], n as usize);
        assert!(got.is_none() && rest.is_empty());
        let want = OffloadStats {
            expert_misses: 3 * n,
            ..OffloadStats::default()
        };
        assert_eq!(s.off.stats(), want);
        assert_eq!((s.per_expert)(), None, "a size of a store that is off");
        assert_eq!(device_bytes(), bytes, "memory kept");
        assert_eq!(warnings().len(), usize::from(n == 1), "call {n}");
    }
    assert_eq!(disarm(), 1, "asked for the memory again");
}
