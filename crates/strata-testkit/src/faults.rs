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

use crate::moe_engine::bits;
use strata_engine::attention::KvFormat;
use strata_engine::linear::Matrix;
use strata_engine::nemochonk::{NemoChonk, RELU_CLAMP, relu_sq_clamped};
use strata_engine::offload::{
    ExpertRuns, Experts, Job, MatvecOffload, OffloadStats, Stack, StoreState, Stored, register,
};
use strata_gguf::{GgmlType, GgufSet};

/// Where a device call fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// An allocation of the expert store, after its first buffer has been made.
    ExpertAlloc,
    /// Instead of copying bytes of a newcomer into its slot. Instead of
    /// submitting the staged copies.
    ExpertUpload,
    /// Launching the experts. Instead of the submission.
    ExpertLaunch,
    /// Reading the experts' results, after everything has been submitted and before anything has been waited for.
    ExpertReadback,
    /// Launching a dense product, group or FFN.
    Launch,
    /// Reading a dense result, after the submission.
    Readback,
    /// Ending the recording of a command buffer (`Vulkan::finish`).
    Record,
    /// Waiting for the submitted copies of some newcomers, after the wait.
    ExpertCopy,
    /// While the dense matrices are loaded: before each matrix, and once after the last, before the scratch buffers.
    LoadAlloc,
    /// As `ExpertAlloc`, but the error is the driver's for a card that has no memory left.
    ExpertNoMemory,
    /// Waiting for the device to be idle after an error: what it still runs is not known then.
    Settle,
    /// A wait for a submission that gives up at its limit, as on a hung card.
    Hang,
}

const KINDS: usize = 12;
/// Calls of each kind still to let through, and then to fail.
static ARMED: Mutex<[(usize, usize); KINDS]> = Mutex::new([(0, 0); KINDS]);
static FIRED: AtomicUsize = AtomicUsize::new(0);
static RECORDERS: AtomicI64 = AtomicI64::new(0);
static WAITS: AtomicUsize = AtomicUsize::new(0);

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

/// The host waits for something the device was given.
pub fn waited() {
    WAITS.fetch_add(1, Ordering::Relaxed);
}

/// Host waits for device work so far (see [`waited`]). Global: compare deltas with one test running at a time.
#[must_use]
pub fn waits() -> usize {
    WAITS.load(Ordering::Relaxed)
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

/// An expert call fails and so does the wait for what it left on the device: the store is not used again, the CPU computes the
/// experts with the same logits, and the state says so.
pub fn a_store_that_cannot_settle_is_given_up(set: &GgufSet, make: &dyn Fn(u64) -> Subject) {
    let _one = lock();
    let m = NemoChonk::load(set).unwrap();
    let want = pass(&m);
    for kind in [Fault::ExpertUpload, Fault::ExpertReadback] {
        let s = make(ALL);
        let reg = register(s.off.clone());
        assert!(pass(&m) == want, "{kind:?}: before");
        // an upload needs a newcomer, and the store has seen every expert by now
        assert!(s.off.drop_store() && s.off.rebuild_store());
        warnings();
        arm(Fault::Settle, 0, 1);
        arm(kind, 0, 1);
        let during = pass(&m);
        assert_eq!(disarm(), 2, "{kind:?}: not both failed");
        assert_eq!(s.off.store_state(), StoreState::Failed, "{kind:?}");
        let seen = s.off.stats();
        assert!(during == want && pass(&m) == want, "{kind:?}: other logits");
        let last = s.off.stats();
        assert_eq!(last.expert_hits, seen.expert_hits, "{kind:?}: used again");
        assert_eq!(
            (last.failed_calls, last.experts_resident),
            (1, 0),
            "{kind:?}"
        );
        assert!(last.products > seen.products, "{kind:?}: the matrices stay");
        // nor does the guard bring it back, or count on its memory
        assert!(!s.off.drop_store() && !s.off.rebuild_store(), "{kind:?}");
        assert_eq!(s.off.store_state(), StoreState::Failed, "{kind:?}");
        let warned = warnings();
        assert!(
            warned.iter().any(|l| l.contains("not used again")),
            "{warned:#?}"
        );
        drop(reg);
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

/// Experts large enough (68 KiB a matrix) for the backends' staged uploads, which the small model's never reach.
struct Large {
    up: Vec<u8>,
    down: Vec<u8>,
    x: Vec<f32>,
}

impl Large {
    const N: usize = 48;
    const ROWS: usize = 256;
    const COLS: usize = 512;

    fn new() -> Self {
        let mut state = 1u32;
        let mut stack = || -> Vec<u8> {
            (0..Self::N * Self::ROWS * Self::COLS / 32 * 17)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let b = state.to_le_bytes()[3];
                    // a block is its scale's exponent and 32 nibbles
                    if i % 17 == 0 { 118 + b % 5 } else { b }
                })
                .collect()
        };
        let (up, down) = (stack(), stack());
        let x = (0..Self::COLS).map(|i| ((i * 7) % 29) as f32 * 0.11 - 1.5);
        Self {
            up,
            down,
            x: x.collect(),
        }
    }

    /// One token's `ids`; `beside` runs in place of the CPU's experts. The values of the held items, `None` for the others.
    fn run(
        &self,
        off: &dyn MatvecOffload,
        ids: &[usize],
        beside: &mut dyn FnMut(),
    ) -> Option<Vec<Option<Vec<u32>>>> {
        let stack = |data, rows, cols| Stack {
            data,
            ty: GgmlType::Mxfp4,
            rows,
            cols,
            n: Self::N,
        };
        let job = Experts {
            up: stack(&self.up, Self::ROWS, Self::COLS),
            down: stack(&self.down, Self::COLS, Self::ROWS),
            ids,
            token: &vec![0; ids.len()],
            x: &self.x,
            inv: 1.0 / RELU_CLAMP,
            clamp: RELU_CLAMP,
        };
        let (held, out) = off.experts(&job, &mut |_| beside())?;
        let out = out?;
        let rows = out.chunks(Self::COLS).zip(held);
        Some(rows.map(|(o, h)| h.then(|| bits(o))).collect())
    }
}

/// What the CPU engine gives for expert `e` of `l`.
fn on_the_cpu(l: &Large, e: usize) -> Vec<u32> {
    let per = Large::ROWS * Large::COLS / 32 * 17;
    let matvec = |stack: &[u8], rows, cols, x: &[f32]| {
        let mut y = vec![0f32; rows];
        Matrix::new(&stack[e * per..][..per], GgmlType::Mxfp4, rows, cols)
            .unwrap()
            .matvec(x, &mut y);
        y
    };
    let mut h = matvec(&l.up, Large::ROWS, Large::COLS, &l.x);
    relu_sq_clamped(&mut h);
    bits(&matvec(&l.down, Large::COLS, Large::ROWS, &h))
}

/// A weight block whose scale byte is 255 (NaN) contributes 0 on the device and on the CPU, to the bit (ADR 0042): in `up`
/// (expert 1), in `down` (expert 2), in both (expert 3), beside valid blocks of the same row.
pub fn a_corrupt_scale_adds_nothing(make: &dyn Fn(u64) -> Subject) {
    let _one = lock();
    let (mut corrupt, mut zeroed) = (Large::new(), Large::new());
    let per = Large::ROWS * Large::COLS / 32;
    for block in (0..per).step_by(37) {
        for (in_down, e) in [(false, 1), (true, 2), (false, 3), (true, 3)] {
            let at = (e * per + block) * 17;
            for (l, scale) in [(&mut corrupt, 255), (&mut zeroed, 128)] {
                let stack = if in_down { &mut l.down } else { &mut l.up };
                stack[at] = scale;
            }
            let stack = if in_down {
                &mut zeroed.down
            } else {
                &mut zeroed.up
            };
            stack[at + 1..at + 17].fill(0);
        }
    }
    let s = make(4 * ALL);
    let got = corrupt.run(&*s.off, &[0, 1, 2, 3], &mut || {}).unwrap();
    let valid = Large::new();
    for (e, got) in got.into_iter().enumerate() {
        let want = on_the_cpu(&zeroed, e);
        assert_eq!(want != on_the_cpu(&valid, e), e > 0, "expert {e}");
        assert!(got.unwrap() == want, "expert {e}: the device");
        assert!(on_the_cpu(&corrupt, e) == want, "expert {e}: the CPU");
    }
}

/// Activations from 2^-150 up, each block of 32 its own magnitude, before a `down` with large scales: the quantisation divides
/// denormals and overflows there, and the values have to be the CPU's all the same.
pub fn tiny_activations_keep_the_bits(make: &dyn Fn(u64) -> Subject) {
    let _one = lock();
    let mut l = Large::new();
    for (i, b) in l.up.as_chunks_mut::<17>().0.iter_mut().enumerate() {
        let act_block = i / (Large::COLS / 32) / 32;
        // every other block where the stored scale, an f16, goes from zero over its denormals to a normal value
        b[0] = if act_block.is_multiple_of(2) {
            50 + (act_block / 2 * 5 % 74) as u8
        } else {
            110 + (act_block / 2 % 16) as u8
        };
    }
    for (i, b) in l.down.as_chunks_mut::<17>().0.iter_mut().enumerate() {
        b[0] = [120, 200, 220][i % 3];
    }
    let s = make(4 * ALL);
    let ids: Vec<usize> = (0..Large::N).collect();
    let got = l.run(&*s.off, &ids, &mut || {}).unwrap();
    for (e, got) in got.into_iter().enumerate() {
        let want = on_the_cpu(&l, e);
        let values = || want.iter().map(|&w| f32::from_bits(w));
        assert!(values().all(f32::is_finite), "expert {e} overflows");
        assert!(values().any(|v| v != 0.0), "expert {e} is all zeros");
        assert!(got.unwrap() == want, "expert {e}");
    }
}

/// The copies of newcomers are only queued: nothing is waited for between them, nor before the CPU's share starts.
pub fn admissions_are_not_waited_for(make: &dyn Fn(u64) -> Subject) {
    let _one = lock();
    let large = Large::new();
    let s = make(4 * ALL);
    WAITS.store(0, Ordering::Relaxed);
    let mut at_rest = usize::MAX;
    let out = large.run(&*s.off, &[4, 9, 2], &mut || {
        at_rest = WAITS.load(Ordering::Relaxed);
    });
    assert!(out.is_some(), "{:?}", s.off.stats());
    assert_eq!(s.off.stats().admissions, 3);
    assert_eq!(at_rest, 0, "waits for the copies of 3 newcomers");
    assert!(
        WAITS.load(Ordering::Relaxed) > 0,
        "waits are not counted: the result cannot have been read without one"
    );
}

/// More newcomers in a launch than any staging holds, launches one after the other, newcomers in the slots of others, and
/// copies that fail with others queued (each of `fail`: the fault and the calls of it to let through): every item has the
/// bits of a store that copied one expert a call. `settled` as in [`store_calls_survive`].
pub fn many_admissions_keep_the_bits(
    make: &dyn Fn(u64) -> Subject,
    fail: &[(Fault, usize)],
    settled: &dyn Fn() -> bool,
) {
    let _one = lock();
    let large = Large::new();
    let clean = make(4 * ALL);
    let alone = |e| large.run(&*clean.off, &[e], &mut || {}).unwrap().remove(0);
    let want: Vec<Vec<u32>> = (0..Large::N).map(|e| alone(e).unwrap()).collect();
    for (i, w) in want.iter().enumerate() {
        assert!(
            !want[..i].contains(w),
            "experts {i} and an earlier one agree"
        );
    }
    let check = |s: &Subject, ids: &[usize], at: &str| {
        let got = large.run(&*s.off, ids, &mut || {});
        let got = got.unwrap_or_else(|| panic!("{at}: not run"));
        for (&e, g) in ids.iter().zip(&got) {
            let g = g.as_ref().unwrap_or_else(|| panic!("{at}: {e} not held"));
            assert!(*g == want[e], "{at}: other values for expert {e}");
        }
    };
    let s = make(4 * ALL);
    check(&s, &(0..40).collect::<Vec<_>>(), "40 newcomers");
    check(&s, &(0..Large::N).rev().collect::<Vec<_>>(), "8 beside 40");
    assert_eq!(s.off.stats().admissions, Large::N as u64);

    let s = make(4 * ALL);
    for start in (0..Large::N).step_by(3) {
        check(&s, &[start, start + 1, start + 2], "3 a launch");
    }
    check(&s, &(0..Large::N).collect::<Vec<_>>(), "all of them again");
    assert_eq!(s.off.stats().admissions, Large::N as u64);

    // room for some of them: the ones left out are asked for until they have taken the slots of others
    let s = make(ALL * 3 / 8);
    let all: Vec<usize> = (0..Large::N).collect();
    let first = large.run(&*s.off, &all, &mut || {}).unwrap();
    let slots = s.off.stats().admissions;
    assert!((8..Large::N as u64 - 8).contains(&slots), "{slots} slots");
    let left: Vec<usize> = all
        .iter()
        .copied()
        .filter(|&e| first[e].is_none())
        .collect();
    for round in 0..8 {
        for ids in [&left, &left, &all] {
            let got = large.run(&*s.off, ids, &mut || {}).unwrap();
            for (&e, g) in ids.iter().zip(&got) {
                let same = g.as_ref().is_none_or(|g| *g == want[e]);
                assert!(same, "round {round}: other values for expert {e}");
            }
        }
    }
    let st = s.off.stats();
    assert!(
        st.admissions >= slots + left.len() as u64,
        "{slots}: {st:?}"
    );
    assert_eq!((st.experts_resident, st.failed_calls), (slots, 0));

    for &(kind, skip) in fail {
        let at = format!("{kind:?} {skip} fails");
        let s = make(4 * ALL);
        check(&s, &[40, 41, 42], &at);
        let recorded = recorders();
        disarm();
        arm(kind, skip, 1);
        let ids: Vec<usize> = (0..40).collect();
        let got = large.run(&*s.off, &ids, &mut || {});
        assert_eq!(disarm(), 1, "{at}: nothing failed");
        assert!(settled(), "{at}: the device was not waited for");
        assert!(got.is_none(), "{at}: values from a failed call");
        assert_eq!(s.off.stats().experts_resident, 0, "{at}");
        // the launch's own may be kept, those of the copies not
        let kept = recorders() - recorded;
        assert!(kept <= 1, "{at}: {kept} command buffers left");
        // the residents of before the failure too, and the staging is written again at once
        check(&s, &(0..Large::N).rev().collect::<Vec<_>>(), &at);
        assert_eq!(s.off.stats().failed_calls, 1, "{at}");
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
    assert_eq!(s.off.store_state(), StoreState::On, "before the first call");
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
        // failed for good: the guard of the reserve (S27-R025) has nothing to drop or to build again
        assert_eq!(s.off.store_state(), StoreState::Failed, "call {n}");
        assert!(!s.off.drop_store() && !s.off.rebuild_store(), "call {n}");
        assert_eq!(s.off.store_state(), StoreState::Failed, "call {n}");
    }
    assert_eq!(disarm(), 1, "asked for the memory again");
}

/// S27-R025, the store alone: dropped straight after admissions, its memory (`device_bytes`) and command buffers go back at
/// once and calls do not take them again; built again, no slot answers for what it held before. `settled` tells whether the
/// device was waited for before the first buffer was freed, since it was last asked.
pub fn a_dropped_store_gives_all_back_and_comes_back_empty(
    make: &dyn Fn(u64) -> Subject,
    device_bytes: &dyn Fn() -> u64,
    settled: &dyn Fn() -> bool,
) {
    let _one = lock();
    let large = Large::new();
    let want: Vec<Vec<u32>> = (0..Large::N).map(|e| on_the_cpu(&large, e)).collect();
    // no store at all: nothing to drop, nothing to build
    let none = make(0);
    assert_eq!(none.off.store_state(), StoreState::Off);
    assert!(!none.off.drop_store() && !none.off.rebuild_store());
    assert_eq!(none.off.store_state(), StoreState::Off);
    drop(none);

    let s = make(4 * ALL);
    assert_eq!(s.off.store_state(), StoreState::On, "before the first call");
    assert!(!s.off.rebuild_store(), "it is not dropped");
    let (bytes, recorded) = (device_bytes(), recorders());
    // each round admits in another order, so an expert's slot of one round is another's in the next
    let orders: [Vec<usize>; 4] = [
        (0..40).collect(),
        (0..Large::N).rev().collect(),
        (0..Large::N).map(|i| (i * 5 + 3) % Large::N).collect(),
        (0..40).collect(),
    ];
    let mut before = OffloadStats::default();
    for (round, ids) in orders.iter().enumerate() {
        let at = format!("round {round}");
        // the first launch of a round is all newcomers; the second is a decode token's, whose command buffer Vulkan keeps
        for ids in [&ids[..], &ids[..3]] {
            let mut beside = || {
                assert_eq!(s.off.store_state(), StoreState::On, "{at}: beside a call");
                assert!(!s.off.drop_store(), "{at}: dropped beside a call");
            };
            let got = large.run(&*s.off, ids, &mut beside);
            let got = got.unwrap_or_else(|| panic!("{at}: not run"));
            for (&e, g) in ids.iter().zip(&got) {
                let g = g.as_ref().unwrap_or_else(|| panic!("{at}: {e} not held"));
                assert!(*g == want[e], "{at}: other values for expert {e}");
            }
        }
        let st = s.off.stats();
        let new = ids.len() as u64;
        assert_eq!(st.experts_resident, new, "{at}: {st:?}");
        // every one was copied again: none was taken for resident
        assert_eq!(st.admissions, before.admissions + new, "{at}: {st:?}");
        assert!(device_bytes() > bytes, "{at}");

        settled();
        assert!(s.off.drop_store(), "{at}: not dropped");
        assert!(settled(), "{at}: freed before the device was waited for");
        assert_eq!(device_bytes(), bytes, "{at}: device memory kept");
        assert_eq!(recorders(), recorded, "{at}: command buffers kept");
        assert_eq!((s.per_expert)(), None, "{at}: the size of a dropped store");
        for calls in 1..=2 {
            assert_eq!(s.off.store_state(), StoreState::Dropped, "{at}");
            let st = s.off.stats();
            assert_eq!(st.experts_resident, 0, "{at}: {st:?}");
            // the CPU computes them all, and no call takes the memory back
            assert!(large.run(&*s.off, ids, &mut || {}).is_none(), "{at}");
            let misses = s.off.stats().expert_misses - st.expert_misses;
            assert_eq!(misses, new, "{at}: call {calls} while dropped");
            assert_eq!(device_bytes(), bytes, "{at}: call {calls} took memory");
        }
        assert!(!s.off.drop_store(), "{at}: dropped twice");
        assert!(s.off.rebuild_store(), "{at}: not built again");
        assert_eq!(s.off.store_state(), StoreState::On, "{at}");
        before = s.off.stats();
        assert_eq!(before.experts_resident, 0, "{at}: {before:?}");
    }
    assert_eq!(before.failed_calls, 0);
}

/// S27-R025, the whole model: a sequence whose store is dropped between two tokens, right after admissions, and built again
/// later has the CPU engine's logits throughout, and the store does its share before and after.
pub fn a_dropped_store_leaves_the_logits(
    set: &GgufSet,
    make: &dyn Fn(u64) -> Subject,
    budgets: &[u64],
) {
    let _one = lock();
    let m = NemoChonk::load(set).unwrap();
    // one token at a time but for a chunk in the middle, `between` before each step
    let run = |between: &mut dyn FnMut(usize)| -> Vec<Vec<u32>> {
        let mut st = m.new_state_with(KvFormat::F32);
        let steps: Vec<&[u32]> = TOKENS[..4]
            .chunks(1)
            .chain([&TOKENS[4..9]])
            .chain(TOKENS[9..].chunks(1))
            .collect();
        let step = |(i, tokens): (usize, &[u32])| {
            between(i);
            bits(&m.forward_batch_all(&mut st, tokens).unwrap())
        };
        steps.into_iter().enumerate().map(step).collect()
    };
    let want = run(&mut |_| {});
    for &budget in budgets {
        // step 4 is the chunk: before it, over it, right at it and after it
        for (down, up) in [(1, 3), (1, 1), (3, 5), (5, 6), (4, 4)] {
            let at = format!("budget {budget}: dropped before step {down}, rebuilt before {up}");
            let s = make(budget);
            let reg = register(s.off.clone());
            let mut hits = 0;
            let got = run(&mut |step| {
                if step == down {
                    let st = s.off.stats();
                    assert!(st.experts_resident > 0, "{at}: {st:?}");
                    assert!(s.off.drop_store(), "{at}: not dropped");
                    hits = st.expert_hits;
                }
                if step == up {
                    assert_eq!(s.off.stats().expert_hits, hits, "{at}: while dropped");
                    assert!(s.off.rebuild_store(), "{at}: not built again");
                }
            });
            drop(reg);
            assert!(got == want, "{at}: other logits");
            let st = s.off.stats();
            assert!(st.expert_hits > hits, "{at}: {st:?}");
            assert_eq!(st.failed_calls, 0, "{at}");
        }
    }
}

/// Forwards to an offload, and has another thread drop its store right before the experts' call number `at`.
struct DropsBefore {
    inner: Arc<dyn MatvecOffload>,
    at: usize,
    calls: AtomicUsize,
}

impl MatvecOffload for DropsBefore {
    fn experts(&self, job: &Experts<'_>, rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
        if self.calls.fetch_add(1, Ordering::Relaxed) == self.at {
            let dropped = std::thread::scope(|s| s.spawn(|| self.inner.drop_store()).join());
            assert!(dropped.unwrap(), "not dropped between two calls");
        }
        self.inner.experts(job, rest)
    }

    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        self.inner.matvec(data, ty, rows, cols, x, out)
    }

    fn matvec_group(&self, jobs: &mut [Job<'_>], x: &[f32]) -> bool {
        self.inner.matvec_group(jobs, x)
    }

    fn ffn(
        &self,
        up: Stored<'_>,
        down: Stored<'_>,
        x: &[f32],
        inv: f32,
        clamp: f32,
        out: &mut [f32],
    ) -> bool {
        self.inner.ffn(up, down, x, inv, clamp, out)
    }
}

/// S27-R025, inside a request: another request drops the store while this one is in the middle of a token or of a prompt chunk,
/// before each of its three blocks with experts. The logits are the CPU engine's, and the store did its share until then.
pub fn a_store_dropped_between_two_blocks_leaves_the_logits(
    set: &GgufSet,
    make: &dyn Fn(u64) -> Subject,
) {
    let _one = lock();
    let m = NemoChonk::load(set).unwrap();
    let want = pass(&m);
    // the calls of `pass`: three a token, then three for the chunk
    let chunk = 3 * TOKENS.len();
    for at in [3, 4, 5, 13, 14, chunk, chunk + 1, chunk + 2] {
        let s = make(ALL);
        let off = Arc::new(DropsBefore {
            inner: s.off.clone(),
            at,
            calls: AtomicUsize::new(0),
        });
        let reg = register(off.clone());
        let got = pass(&m);
        drop(reg);
        assert_eq!(off.calls.load(Ordering::Relaxed), chunk + 3, "before {at}");
        assert!(got == want, "dropped before call {at}: other logits");
        let st = s.off.stats();
        assert!(st.expert_hits > 0, "before {at}: {st:?}");
        assert_eq!((st.experts_resident, st.failed_calls), (0, 0), "{at}");
        assert_eq!(s.off.store_state(), StoreState::Dropped, "before {at}");
    }
}

/// S27-R025: the CPU's share of a call panics (a request's panic is caught, and the server goes on). The store can still be dropped,
/// gives back all it had (`device_bytes`), and serves after it was built again.
pub fn a_store_whose_caller_panicked_can_be_dropped(
    make: &dyn Fn(u64) -> Subject,
    device_bytes: &dyn Fn() -> u64,
) {
    let _one = lock();
    let large = Large::new();
    let s = make(4 * ALL);
    let bytes = device_bytes();
    let ids = [4, 9, 2];
    let run = |beside: &mut dyn FnMut()| large.run(&*s.off, &ids, beside);
    assert!(run(&mut || {}).is_some());
    assert!(device_bytes() > bytes);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run(&mut || panic!("the CPU's share (expected in this test's output)"))
    }));
    assert!(panicked.is_err());
    assert!(s.off.drop_store(), "the memory cannot be had back");
    assert_eq!(s.off.store_state(), StoreState::Dropped);
    assert_eq!(device_bytes(), bytes, "device memory kept");
    assert!(run(&mut || {}).is_none(), "dropped");
    assert!(s.off.rebuild_store(), "not built again");
    let got = run(&mut || {}).expect("the store does not serve any more");
    for (&e, g) in ids.iter().zip(&got) {
        let same = g.as_ref().is_some_and(|g| *g == on_the_cpu(&large, e));
        assert!(same, "other values for expert {e}");
    }
    assert_eq!(s.off.stats().failed_calls, 0);
}

/// S27-R025: the card shows room and the allocation still finds none. A store nobody asked a size for (`auto`) is dropped, to be
/// tried again, and counts these failures in a row; one of the size that was asked for (`asked`) is off for good.
pub fn an_allocation_without_memory(
    set: &GgufSet,
    auto: &Subject,
    asked: &Subject,
    device_bytes: &dyn Fn() -> u64,
) {
    let _one = lock();
    let bytes = device_bytes();
    let ask = |s: &Subject| call(&*s.off, set, &[0, 1, 2], 1).0.is_some();
    let refused = |s: &Subject| {
        arm(Fault::ExpertNoMemory, 0, 1);
        assert!(!ask(s));
        assert_eq!(disarm(), 1, "no allocation was tried");
        assert_eq!(device_bytes(), bytes, "memory kept");
        assert_eq!(s.off.store_memory(), None);
        assert_eq!(s.off.stats().failed_calls, 0);
    };
    refused(asked);
    assert_eq!(asked.off.store_state(), StoreState::Failed);
    assert!(!asked.off.rebuild_store());

    assert_eq!(auto.off.store_failures(), 0);
    for n in 1..=3 {
        refused(auto);
        assert_eq!(auto.off.store_state(), StoreState::Dropped, "failure {n}");
        assert_eq!(auto.off.store_failures(), n);
        assert!(!ask(auto), "tried again at the next call");
        assert!(auto.off.rebuild_store());
        // to be allowed to allocate is not to have allocated
        assert_eq!(auto.off.store_failures(), n, "on again");
    }
    assert!(ask(auto), "room at last");
    assert_eq!(auto.off.store_failures(), 0);
    assert_eq!(auto.off.store_state(), StoreState::On);
    // another error is no lack of memory, also here
    assert!(auto.off.drop_store() && auto.off.rebuild_store());
    arm(Fault::ExpertAlloc, 0, 1);
    assert!(!ask(auto));
    assert_eq!(disarm(), 1);
    assert_eq!(auto.off.store_state(), StoreState::Failed);
}

/// S27-R018, R019: a store holds no more than the `most` experts it was made for, however much it may take, and says what it holds:
/// nothing before its allocation and after a drop. `s` was made with `auto`.
pub fn a_store_is_no_larger_than_the_file(set: &GgufSet, s: &Subject, most: u64, auto: bool) {
    let _one = lock();
    for round in 0..2 {
        assert_eq!(s.off.store_memory(), None, "round {round}: before a call");
        assert!(call(&*s.off, set, &[0, 1, 2], 1).0.is_some());
        let m = s.off.store_memory().expect("no size");
        assert_eq!((m.experts, m.auto), (most, auto), "round {round}");
        let per = (s.per_expert)().unwrap();
        assert!(m.bytes > most * per, "{m:?}: scratch is counted too");
        assert!(m.bytes < most * per + (64 << 20), "{m:?}");
        assert!(s.off.drop_store());
        assert_eq!(s.off.store_memory(), None, "round {round}: dropped");
        assert!(s.off.rebuild_store());
    }
}

/// S27-R027: a store whose warm start has just failed serves on, empty at first. Hold [`lock`].
pub fn a_store_serves_after_a_failed_warm_start(set: &GgufSet, off: Arc<dyn MatvecOffload>) {
    let m = NemoChonk::load(set).unwrap();
    let want = pass(&m);
    assert_eq!(off.store_state(), StoreState::On);
    assert_eq!(off.stats().experts_resident, 0);
    let failures = off.stats().failed_calls;
    let reg = register(off.clone());
    assert!(pass(&m) == want, "other logits after a failed warm start");
    drop(reg);
    let st = off.stats();
    assert!(st.expert_hits > 0, "{st:?}");
    assert_eq!(st.failed_calls, failures);
}

/// S27-R025: a card without room beside the reserve (`full`) is not a failure, since the room may come back. A budget that no
/// free memory can help (`tiny`: less than one expert) is one, or it would be asked for again for ever.
pub fn a_store_without_room_can_come_back(set: &GgufSet, full: &Subject, tiny: &Subject) {
    let _one = lock();
    for (s, state) in [(full, StoreState::Dropped), (tiny, StoreState::Failed)] {
        assert_eq!(s.off.store_state(), StoreState::On, "before the first call");
        let (got, _) = call(&*s.off, set, &[0, 1, 2], 1);
        assert!(got.is_none());
        assert_eq!(s.off.store_state(), state);
        assert_eq!(s.off.rebuild_store(), state == StoreState::Dropped);
        assert_eq!(s.off.stats().failed_calls, 0);
    }
}
