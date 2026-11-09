//! Optional per-pass phase timing for the CPU engines (spec S23-R010, ADR 0020 decision 4 as amended).
//!
//! An engine's batch pass notes how long its embedding, layer stack and output head took with [`record`]: three
//! `Instant` reads per pass and a thread-local add, no change to what is computed or in what order. The caller that
//! wants the split reads and clears it with [`take`] on the same thread; nobody who does not read it is affected.
//! A pass only measures what ran on the calling thread's clock, which includes the rayon work it waits for.

use std::cell::Cell;

/// The three phases of a CPU pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuPhase {
    /// Token embedding rows.
    Embed = 0,
    /// The layer stack.
    Layers = 1,
    /// Output norm and head matvec.
    Head = 2,
}

thread_local! {
    static SECS: Cell<[f64; 3]> = const { Cell::new([0.0; 3]) };
}

/// Adds `secs` to `phase` on this thread.
pub fn record(phase: CpuPhase, secs: f64) {
    SECS.with(|c| {
        let mut v = c.get();
        v[phase as usize] += secs;
        c.set(v);
    });
}

/// Returns `[embed, layers, head]` seconds noted on this thread since the last call and clears them.
#[must_use]
pub fn take() -> [f64; 3] {
    SECS.with(Cell::take)
}
