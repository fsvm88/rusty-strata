//! An opt-in wall-clock split of a decode step (`STRATA_PHASE_PROFILE=1`, S27-R014): where a token's time goes. Off, a probe is one
//! relaxed load. Phases may run at the same time on different threads, so their sum can exceed the token time.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The phases a probe can charge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// A whole token.
    Token,
    /// The routed experts (CPU).
    Experts,
    /// Device submissions, upload to read-back.
    Device,
    /// A gated delta-rule mixer, device products included.
    Gdp,
    /// An attention mixer, device products included.
    Attention,
    /// The hyper-connection reads and writes.
    Streams,
    /// The output head.
    Head,
}

const NAMES: [&str; 7] = [
    "token",
    "experts",
    "device",
    "gdp",
    "attention",
    "streams",
    "head",
];
/// Tokens between two report lines.
const EVERY: u64 = 64;

static NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static HITS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_PHASE_PROFILE").is_some_and(|v| v != "0"))
}

/// Charges the time until the guard drops to `phase`.
#[must_use]
pub fn span(phase: Phase) -> Span {
    Span(on().then(|| (phase, Instant::now(), 1)))
}

/// [`span`] of [`Phase::Token`] for `n` tokens taken together.
#[must_use]
pub fn tokens(n: usize) -> Span {
    Span(on().then(|| (Phase::Token, Instant::now(), n as u64)))
}

/// The guard of [`span`].
#[derive(Debug)]
pub struct Span(Option<(Phase, Instant, u64)>);

impl Drop for Span {
    fn drop(&mut self) {
        let Some((phase, start, n)) = self.0 else {
            return;
        };
        let i = phase as usize;
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        NANOS[i].fetch_add(ns, Ordering::Relaxed);
        HITS[i].fetch_add(n, Ordering::Relaxed);
        if phase == Phase::Token && HITS[i].load(Ordering::Relaxed) >= EVERY {
            report();
        }
    }
}

fn report() {
    let tokens = HITS[Phase::Token as usize]
        .swap(0, Ordering::Relaxed)
        .max(1) as f64;
    let mut line = String::new();
    for (i, name) in NAMES.iter().enumerate() {
        let ms = NANOS[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / tokens;
        let hits = if i == 0 {
            tokens
        } else {
            HITS[i].swap(0, Ordering::Relaxed) as f64 / tokens
        };
        line.push_str(&format!(" {name} {ms:.1}ms/{hits:.0}"));
    }
    eprintln!("phase profile per token:{line}");
}
