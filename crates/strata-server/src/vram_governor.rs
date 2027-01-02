//! The VRAM governor's arithmetic (ADR 0056, S19-R149/R150): the device expert cache is sized and resized around a reserve
//! of free card memory kept for other programs, instead of a fixed size. Pure functions, so the policy is tested without a
//! device; the Vulkan Qwen4 engine (`vulkan.rs`) measures the card and applies the decisions with its in-place
//! expert-cache resize (ADR 0021 D10, ADR 0061).

use strata_engine::attention::KvFormat;
pub use strata_engine::budget::{
    Verdict, grow_above_reserve, held_by_others, settle, to_reserve, up_to_reserve,
};
#[cfg(feature = "vulkan")]
#[cfg(feature = "vulkan")]
use strata_engine::mixtral::is_routed_expert_tensor;
use strata_engine::offload::StoreState;
#[cfg(feature = "vulkan")]
use strata_gguf::GgufSet;

/// What a model cannot do without on the card, checked before its first buffer (S19-R053): `need` is a lower bound
/// (weights, KV cache and one layer's routed experts), `budget` is `device.vram_budget_mib` in bytes and `room` the
/// card's free memory above the floor. The reason to refuse, if there is one.
#[must_use]
pub fn plan_refusal(need: u64, budget: Option<u64>, room: Option<u64>) -> Option<String> {
    const MIB: u64 = 1 << 20;
    if let Some(budget) = budget.filter(|&b| need > b) {
        return Some(format!(
            "device.vram_budget_mib = {} is under what the model needs on the card at least, {} MiB: raise it or \
             remove it",
            budget / MIB,
            need.div_ceil(MIB)
        ));
    }
    room.filter(|&r| need > r).map(|room| {
        format!(
            "the model needs at least {} MiB of video memory and {} MiB are free above the floor",
            need.div_ceil(MIB),
            room / MIB
        )
    })
}

/// The bytes by which a load of `estimate` bytes would cut into the `reserve` of a card with `free` bytes; `None` when it
/// fits. For the engines that cannot give memory back: they warn and load anyway (S19-R175).
#[must_use]
pub fn load_shortfall(estimate: u64, free: u64, reserve: u64) -> Option<u64> {
    match estimate.saturating_sub(free.saturating_sub(reserve)) {
        0 => None,
        short => Some(short),
    }
}

/// The budget of a pool that already holds `held` bytes on a card with `free` bytes left: what it holds plus the room
/// above the reserve (or less the shortfall below it), within the ceiling and the experts' total.
#[must_use]
pub fn pool_budget(free: u64, reserve: u64, held: u64, ceiling: u64, experts_total: u64) -> u64 {
    held.saturating_add(free)
        .saturating_sub(reserve)
        .min(ceiling)
        .min(experts_total)
}

/// The pool size that gives `short` bytes back: what it lacks comes off what it holds, not off a budget that is not
/// filled yet (S19-R187).
#[must_use]
pub fn shrink_target(capacity: u64, held: u64, short: u64) -> u64 {
    capacity.min(held).saturating_sub(short)
}

/// The smallest grow worth a resize pass after a load (S19-R150): below it the settle holds.
pub const MIN_GROW_BYTES: u64 = 64 << 20;

/// The load's expert budget (S19-R149): the card's free memory minus the reserve and the estimate of the non-expert
/// device bytes (`fixed`), capped by the ceiling (`device.expert_cache_mib`, when set) and by the routed experts' bytes.
/// Zero when the reserve and the fixed bytes already take all of `free`.
#[must_use]
pub fn initial_expert_budget(
    free: u64,
    reserve: u64,
    fixed: u64,
    ceiling: Option<u64>,
    experts_total: u64,
) -> u64 {
    free.saturating_sub(reserve)
        .saturating_sub(fixed)
        .min(ceiling.unwrap_or(u64::MAX))
        .min(experts_total)
}

/// The attention shape a KV estimate needs (S19-R160), read from the file's metadata by the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvShape {
    /// Layers that keep a KV cache (the non-recurrent ones of a hybrid model).
    pub attn_layers: u64,
    /// KV heads per layer (the largest, when they vary).
    pub kv_heads: u64,
    /// Key length per head.
    pub key_len: u64,
    /// Value length per head.
    pub value_len: u64,
    /// The indexer's key length per attention layer (0 without one): its keys are kept in f32.
    pub index_key_len: u64,
}

/// The device bytes of the KV cache of `context` tokens (S19-R160), for keys and values stored at `k_milli` and `v_milli`
/// thousandths of a byte per element (f32 4000, f16 2000, int8 1125, q4 625: the block scales included, rounded up). It
/// errs high on purpose: a load sizes the expert cache with it before the KV is allocated, and the settle grows back into
/// what it over-reserved.
#[must_use]
pub fn kv_bytes_estimate(shape: KvShape, context: u64, k_milli: u64, v_milli: u64) -> u64 {
    let per_token_milli = shape.attn_layers.saturating_mul(
        shape.kv_heads.saturating_mul(
            shape.key_len.saturating_mul(k_milli) + shape.value_len.saturating_mul(v_milli),
        ) + shape.index_key_len.saturating_mul(4000),
    );
    per_token_milli.saturating_mul(context) / 1000
}

/// The bytes a model file's tensors hold, split as `(non-expert, routed experts)` (`_exps` tensors, or one tensor per
/// expert: [`is_routed_expert_tensor`], S17d-R018).
#[cfg(feature = "vulkan")]
pub(crate) fn expert_split_bytes(set: &GgufSet) -> (u64, u64) {
    let (mut non_expert, mut expert) = (0u64, 0u64);
    for name in set.tensor_names() {
        let bytes = set.tensor_data(name).map_or(0, |d| d.len() as u64);
        if is_routed_expert_tensor(name) {
            expert += bytes;
        } else {
            non_expert += bytes;
        }
    }
    (non_expert, expert)
}

/// The non-expert bytes a load puts on the device, estimated from the file: every non-expert tensor but the ones the
/// engines read from host memory, the per-layer embeddings (`per_layer_token_embd.*`, streamed, 14.6 GB of the Qwen4
/// 35B pack) and the token embedding when the file has a separate `output.weight` (a host gather then). It errs high for
/// an engine that keeps other tensors on the host (ADR 0056 G1).
#[cfg(feature = "vulkan")]
pub(crate) fn device_non_expert_bytes(set: &GgufSet) -> u64 {
    let separate_output = set.tensor_info("output.weight").is_some();
    set.tensor_names()
        .filter(|n| {
            !is_routed_expert_tensor(n)
                && !n.starts_with("per_layer_token_embd")
                && !(separate_output && *n == "token_embd.weight")
        })
        .map(|n| set.tensor_data(n).map_or(0, |d| d.len() as u64))
        .sum()
}

/// The allowance a governed load adds to the non-expert weights for the rest of its fixed device bytes: the KV cache, the
/// chunk buffers and the scratch (ADR 0056 G1, S19-R149). It errs high on purpose: the settle after the load grows the
/// cache back into whatever it over-reserved, while a low estimate would eat into other programs' memory during the load.
#[cfg(feature = "vulkan")]
pub(crate) const GOVERNED_LOAD_ALLOWANCE: u64 = 2560 << 20;

/// The KV cache a governed load adds for `context` tokens (S19-R160), in thousandths of a byte per element: the layers
/// that keep a cache (all, or the non-recurrent ones of `attention.recurrent_layers`), the KV heads (the largest of a
/// per-layer array), the key and value lengths (default the embedding width over the heads) and the indexer's key length.
/// Zero when the file has no `attention.head_count_kv`: the fixed allowance then stands alone, as before.
#[cfg(feature = "vulkan")]
pub(crate) fn governed_kv_estimate_millis(
    set: &GgufSet,
    context: usize,
    k_milli: u64,
    v_milli: u64,
) -> u64 {
    let Some(arch) = set.get_str("general.architecture") else {
        return 0;
    };
    let key = |k: &str| set.get(&format!("{arch}.{k}"));
    let num = |k: &str| key(k).and_then(strata_gguf::Value::as_u64);
    let kv_heads = match key("attention.head_count_kv") {
        Some(strata_gguf::Value::Array(v)) => v.iter().filter_map(strata_gguf::Value::as_u64).max(),
        Some(v) => v.as_u64(),
        None => None,
    };
    let Some(kv_heads) = kv_heads.filter(|&h| h > 0) else {
        return 0;
    };
    let blocks = num("block_count").unwrap_or(0);
    let attn_layers = match key("attention.recurrent_layers") {
        Some(strata_gguf::Value::Array(v)) => v
            .iter()
            .filter(|x| matches!(x, strata_gguf::Value::Bool(false)))
            .count() as u64,
        _ => blocks,
    };
    let heads = num("attention.head_count").filter(|&h| h > 0).unwrap_or(1);
    let head_dim = num("embedding_length").unwrap_or(0) / heads;
    let shape = KvShape {
        attn_layers,
        kv_heads,
        key_len: num("attention.key_length").unwrap_or(head_dim),
        value_len: num("attention.value_length").unwrap_or(head_dim),
        index_key_len: num("attention.indexer.key_length").unwrap_or(0),
    };
    kv_bytes_estimate(shape, context as u64, k_milli, v_milli)
}

/// [`governed_kv_estimate_millis`] for the server's KV formats.
#[cfg(feature = "vulkan")]
pub(crate) fn governed_kv_estimate(set: &GgufSet, context: usize, kv_format: KvFormat) -> u64 {
    let (k, v) = match kv_format {
        KvFormat::F32 => (4000, 4000),
        KvFormat::F16 => (2000, 2000),
        KvFormat::Int8 => (1125, 1125),
        KvFormat::Q4 => (625, 625),
        KvFormat::K8V4 => (1125, 625),
    };
    governed_kv_estimate_millis(set, context, k, v)
}

/// The between-requests governor's constants (ADR 0056 G3, S19-R157).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Policy {
    /// Room kept above the reserve before a grow, besides the variance term.
    pub hysteresis: u64,
    /// Seconds the room must stay above the margin before a grow.
    pub dwell_secs: f64,
    /// The largest grow of one tick.
    pub step: u64,
    /// The smallest grow worth a pass.
    pub min_grow: u64,
    /// Seconds after one of our resizes during which samples are ignored (freed memory shows up late).
    pub freeze_secs: f64,
    /// The EWMA weight of a new sample of the other programs' usage.
    pub alpha: f64,
    /// Standard deviations of the other programs' usage added to the margin.
    pub k_sigma: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            hysteresis: 512 << 20,
            dwell_secs: 30.0,
            step: 512 << 20,
            min_grow: MIN_GROW_BYTES,
            freeze_secs: 5.0,
            alpha: 0.1,
            k_sigma: 2.0,
        }
    }
}

/// The between-requests governor's state (ADR 0056 G3, S19-R157): the other programs' usage as an EWMA and variance, the
/// start of the current stretch of room above the margin, and the end of the freeze after our own resize. Time is passed
/// in, in seconds from any origin.
#[derive(Debug, Clone, Default)]
pub struct Governor {
    policy: Policy,
    mean: f64,
    var: f64,
    seeded: bool,
    above_since: Option<f64>,
    frozen_until: f64,
}

impl Governor {
    /// A governor with `policy`.
    #[must_use]
    pub fn new(policy: Policy) -> Self {
        Self {
            policy,
            ..Self::default()
        }
    }

    /// The other programs' usage as the governor sees it: (mean, standard deviation) in bytes.
    #[must_use]
    pub fn others(&self) -> (u64, u64) {
        (self.mean.max(0.0) as u64, self.var.max(0.0).sqrt() as u64)
    }

    /// One sample at `now`: the card's `free` bytes, the other programs' usage `others`, the `reserve`, and the bytes the
    /// experts may still grow by under the ceiling (`room_to_ceiling`).
    pub fn observe(
        &mut self,
        now: f64,
        free: u64,
        others: u64,
        reserve: u64,
        room_to_ceiling: u64,
    ) -> Verdict {
        let p = self.policy;
        // a shortfall is acted on at once, frozen or not: the resize returns only once most of what it freed shows in the
        // free figure, so a shortfall seen now is real (G5: a 5 s freeze left the card ~400 MiB under the reserve while
        // another program kept growing)
        if free < reserve {
            self.above_since = None;
            return Verdict::Shrink(reserve - free);
        }
        if now < self.frozen_until {
            return Verdict::Hold;
        }
        let x = others as f64;
        if self.seeded {
            let d = x - self.mean;
            self.mean += p.alpha * d;
            self.var = (1.0 - p.alpha) * (self.var + p.alpha * d * d);
        } else {
            (self.mean, self.var, self.seeded) = (x, 0.0, true);
        }
        let margin = p.hysteresis + (p.k_sigma * self.var.max(0.0).sqrt()) as u64;
        let room = free - reserve;
        if room <= margin || room_to_ceiling < p.min_grow.max(1) {
            self.above_since = None;
            return Verdict::Hold;
        }
        let since = *self.above_since.get_or_insert(now);
        if now - since < p.dwell_secs {
            return Verdict::Hold;
        }
        let grow = (room - margin).min(p.step).min(room_to_ceiling);
        if grow >= p.min_grow.max(1) {
            Verdict::Grow(grow)
        } else {
            Verdict::Hold
        }
    }

    /// One of our resizes ran at `now`: samples are ignored for the freeze.
    pub fn resized(&mut self, now: f64) {
        self.frozen_until = now + self.policy.freeze_secs;
    }
}

/// What one tick does with the expert store of a matvec offload (S27-R025).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreAction {
    /// Give its memory back.
    Drop,
    /// Let it take memory again.
    Rebuild,
    /// Nothing this tick.
    Hold,
}

/// The room worth building a dropped store again for, when it may be larger (chosen, not measured).
const USEFUL_STORE: u64 = 1 << 30;

/// What a store leaves free above the reserve when it is allocated (chosen, not measured).
const STORE_MARGIN: u64 = 512 << 20;

/// The longest wait of a dropped store, however many allocations failed.
const WAIT_MAX_SECS: f64 = 600.0;

/// Keeps the reserve while a matvec offload serves (S27-R025). Its store is one allocation: all of it goes or none.
#[derive(Debug, Clone)]
pub struct StoreGuard {
    reserve: u64,
    /// See [`Self::store_reserve`].
    leave: u64,
    /// The free memory that a dropped store waits for, and for how long.
    back: u64,
    wait_secs: f64,
    /// [`Self::wait_secs`] when the last allocation worked.
    dwell_secs: f64,
    /// Since when that much has been free.
    above_since: Option<f64>,
}

impl StoreGuard {
    /// A guard of `reserve` free bytes for a store of at most `budget` bytes, with the dwell of `policy`.
    #[must_use]
    pub fn new(policy: Policy, reserve: u64, budget: u64) -> Self {
        let leave = reserve.saturating_add(STORE_MARGIN);
        Self {
            reserve,
            leave,
            back: leave.saturating_add(USEFUL_STORE.min(budget)),
            wait_secs: policy.dwell_secs,
            dwell_secs: policy.dwell_secs,
            above_since: None,
        }
    }

    /// What a store has to leave free when it is allocated: more than the reserve, or the first page another program takes
    /// would drop it again.
    #[must_use]
    pub fn store_reserve(&self) -> u64 {
        self.leave
    }

    /// Whether a store that is on has to go, with `free` bytes free: the check inside a request, which changes nothing here.
    #[must_use]
    pub fn short(&self, free: Option<u64>) -> bool {
        free.is_some_and(|f| f < self.reserve)
    }

    /// `failures` allocations in a row have failed for lack of memory: each doubles the wait of a dropped store.
    pub fn retries(&mut self, failures: u32) {
        // 2^10 dwells are far above the longest wait
        let doubled = f64::from(1u32 << failures.min(10));
        self.wait_secs = (self.dwell_secs * doubled).min(WAIT_MAX_SECS);
    }

    /// One sample at `now` (seconds from any origin): the card's `free` bytes (`None`: unknown) and the store's state.
    pub fn observe(&mut self, now: f64, free: Option<u64>, state: StoreState) -> StoreAction {
        if state == StoreState::Dropped && free.is_some_and(|f| f >= self.back) {
            let since = *self.above_since.get_or_insert(now);
            if now - since < self.wait_secs {
                return StoreAction::Hold;
            }
            // the request may drop the store again before the next sample: that one has to wait like any other
            self.above_since = None;
            return StoreAction::Rebuild;
        }
        self.above_since = None;
        if state == StoreState::On && self.short(free) {
            StoreAction::Drop
        } else {
            StoreAction::Hold
        }
    }
}

#[cfg(test)]
mod store_guard_tests {
    use strata_engine::residency::store_slots;

    use super::StoreAction::{Drop, Hold, Rebuild};
    use super::*;

    const MIB: u64 = 1 << 20;
    const RESERVE: u64 = 1_024 * MIB;
    const BUDGET: u64 = 6_000 * MIB;

    fn guard(budget: u64) -> StoreGuard {
        StoreGuard::new(Policy::default(), RESERVE, budget)
    }

    /// The first second at which a dropped store is rebuilt with `free` bytes free all the time, ticking every second.
    fn rebuilt_at(budget: u64, free: u64) -> Option<u32> {
        let mut g = guard(budget);
        (0..600).find(|&t| g.observe(f64::from(t), Some(free), StoreState::Dropped) == Rebuild)
    }

    // covers S19-R187
    #[test]
    fn a_shrink_starts_from_what_the_pool_holds() {
        // a budget of 10,000 of which 8,000 are filled: 1,000 short frees 1,000
        assert_eq!(shrink_target(10_000, 8_000, 1_000), 7_000);
        assert_eq!(shrink_target(10_000, 10_000, 1_000), 9_000);
        assert_eq!(shrink_target(500, 400, 1_000), 0);
    }

    // covers S27-R025
    #[test]
    fn below_the_reserve_the_store_is_dropped_at_once() {
        let mut g = guard(BUDGET);
        assert_eq!(g.observe(0.0, Some(RESERVE), StoreState::On), Hold);
        assert_eq!(g.observe(0.1, Some(RESERVE - 1), StoreState::On), Drop);
        // it could not be dropped (a call ran): asked again
        assert_eq!(g.observe(0.2, Some(0), StoreState::On), Drop);
        // it could: nothing more to give, and what was freed may show late
        assert_eq!(g.observe(0.3, Some(0), StoreState::Dropped), Hold);
    }

    // covers S27-R025
    #[test]
    fn a_dropped_store_comes_back_after_the_dwell_when_it_is_worth_it() {
        let p = Policy::default();
        let dwell = Some(p.dwell_secs as u32);
        let margin = RESERVE + p.hysteresis;
        assert_eq!(rebuilt_at(BUDGET, margin + BUDGET), dwell);
        // room for less than was asked for, but for a useful store
        assert_eq!(rebuilt_at(BUDGET, margin + 1_024 * MIB), dwell);
        // for a sliver of it, for none, and below the reserve
        for free in [margin + 64 * MIB, margin, RESERVE + 1, RESERVE - 1, 0] {
            assert_eq!(rebuilt_at(BUDGET, free), None, "{} MiB free", free / MIB);
        }
        // a small store is all that was asked for
        assert_eq!(rebuilt_at(100 * MIB, margin + 100 * MIB), dwell);
        assert_eq!(rebuilt_at(100 * MIB, margin + 50 * MIB), None);
    }

    // covers S27-R025
    #[test]
    fn a_dip_starts_the_dwell_again() {
        let mut g = guard(BUDGET);
        let mut at = Vec::new();
        for t in 0..100 {
            let free = if t == 20 { RESERVE + MIB } else { 9_000 * MIB };
            let a = g.observe(f64::from(t), Some(free), StoreState::Dropped);
            assert_ne!(a, Drop, "t {t}: there is nothing to drop");
            if a == Rebuild {
                at.push(t);
                break;
            }
        }
        assert_eq!(at, [51]);
    }

    // covers S27-R025
    #[test]
    fn the_dwell_of_an_earlier_drop_does_not_count() {
        let mut g = guard(BUDGET);
        let dropped = |g: &mut StoreGuard, from: u32| {
            (from..from + 100)
                .find(|&t| {
                    g.observe(f64::from(t), Some(9_000 * MIB), StoreState::Dropped) == Rebuild
                })
                .map(|t| t - from)
        };
        assert_eq!(dropped(&mut g, 0), Some(30));
        // an hour later the same happens: the room has to last anew
        for t in 31..3_600 {
            assert_eq!(
                g.observe(f64::from(t), Some(3_000 * MIB), StoreState::On),
                Hold
            );
        }
        assert_eq!(g.observe(3_600.0, Some(0), StoreState::On), Drop);
        assert_eq!(dropped(&mut g, 3_601), Some(30));
    }

    // covers S27-R025: the check inside a request goes by the reserve alone, as the tick does
    #[test]
    fn a_request_is_short_below_the_reserve_only() {
        let g = guard(BUDGET);
        for (free, short) in [
            (Some(0), true),
            (Some(RESERVE - 1), true),
            (Some(RESERVE), false),
            (Some(9_000 * MIB), false),
            (None, false),
        ] {
            assert_eq!(g.short(free), short, "{free:?}");
        }
        let none = StoreGuard::new(Policy::default(), 0, u64::MAX);
        assert!(!none.short(Some(0)), "no reserve at all");
    }

    // covers S27-R025: a request drops the store that its own first tick let come back. No tick saw the store on meanwhile, and
    // the room of before that drop is no reason to build it again
    #[test]
    fn a_drop_inside_the_request_that_rebuilt_it_waits_the_whole_dwell_again() {
        let mut g = guard(BUDGET);
        let mut tick = |t: u32| g.observe(f64::from(t), Some(9_000 * MIB), StoreState::Dropped);
        assert_eq!((0..=30).find(|&t| tick(t) == Rebuild), Some(30));
        // the request ran from 30 to 40 and gave the store back in between
        assert_eq!((41..200).find(|&t| tick(t) == Rebuild), Some(71));
    }

    // covers S27-R025: an allocation that finds no memory where the figure showed room is tried less and less often
    #[test]
    fn failed_allocations_double_the_wait_up_to_ten_minutes() {
        let mut g = guard(BUDGET);
        let mut from = 0u32;
        let mut wait = |failures: u32| {
            let at = (from..from + 2_000)
                .find(|&t| {
                    g.retries(failures);
                    let a = g.observe(f64::from(t), Some(9_000 * MIB), StoreState::Dropped);
                    a == Rebuild
                })
                .expect("never tried again");
            let waited = at - from;
            // the attempt, during which a tick may see the store on: that is no allocation yet
            g.retries(failures);
            g.observe(f64::from(at + 1), Some(9_000 * MIB), StoreState::On);
            from = at + 2;
            waited
        };
        let waits: Vec<u32> = [0, 1, 2, 3, 4, 5, 6, 40, u32::MAX].map(&mut wait).to_vec();
        assert_eq!(waits, [30, 60, 120, 240, 480, 600, 600, 600, 600]);
        // one that worked
        assert_eq!(wait(0), 30);
    }

    // covers S27-R025: without the driver's figure, without a store and after a failed allocation there is nothing to do
    #[test]
    fn it_holds_when_there_is_nothing_to_go_by_or_to_act_on() {
        let mut g = guard(BUDGET);
        for t in 0..200 {
            for state in [
                StoreState::Off,
                StoreState::On,
                StoreState::Dropped,
                StoreState::Failed,
            ] {
                assert_eq!(g.observe(f64::from(t), None, state), Hold, "{state:?}");
            }
        }
        for state in [StoreState::Off, StoreState::Failed] {
            for t in 200..400 {
                let free = if t < 300 { 0 } else { 9_000 * MIB };
                assert_eq!(
                    g.observe(f64::from(t), Some(free), state),
                    Hold,
                    "{state:?}"
                );
            }
        }
        // and the same guard still acts
        assert_eq!(g.observe(400.0, Some(0), StoreState::On), Drop);
    }

    // covers S27-R025
    #[test]
    fn the_ends_of_the_range_do_not_wrap() {
        let mut g = StoreGuard::new(Policy::default(), u64::MAX, u64::MAX);
        assert_eq!(g.store_reserve(), u64::MAX);
        assert_eq!(g.observe(0.0, Some(u64::MAX - 1), StoreState::On), Drop);
        for t in 1..100 {
            let a = g.observe(f64::from(t), Some(u64::MAX - 1), StoreState::Dropped);
            assert_eq!(a, Hold);
        }
        // no reserve at all: never short, and a store of any size has room on an empty card
        let mut g = StoreGuard::new(Policy::default(), 0, u64::MAX);
        assert_eq!(g.observe(0.0, Some(0), StoreState::On), Hold);
        let back = (1..100)
            .any(|t| g.observe(f64::from(t), Some(u64::MAX), StoreState::Dropped) == Rebuild);
        assert!(back);
    }

    /// The card over an evening, a tick every two seconds and a request after each: what happened to the store.
    struct Evening {
        guard: StoreGuard,
        total: u64,
        store: u64,
        state: StoreState,
        drops: u32,
        rebuilds: u32,
        /// The longest run of ticks after which less than the reserve was free.
        short: u32,
    }

    impl Evening {
        fn new(total: u64) -> Self {
            Self {
                guard: guard(BUDGET),
                total,
                store: 0,
                state: StoreState::On,
                drops: 0,
                rebuilds: 0,
                short: 0,
            }
        }

        fn free(&self, others: u64) -> u64 {
            self.total.saturating_sub(others + self.store)
        }

        /// Ticks `ticks`, with what the other programs hold then.
        fn run(&mut self, ticks: std::ops::Range<u32>, others: impl Fn(u32) -> u64) {
            let mut short = 0;
            for t in ticks {
                let others = others(t);
                match self
                    .guard
                    .observe(f64::from(t) * 2.0, Some(self.free(others)), self.state)
                {
                    Drop => {
                        assert_eq!(self.state, StoreState::On, "tick {t}");
                        self.drops += 1;
                        self.store = 0;
                        self.state = StoreState::Dropped;
                    }
                    Rebuild => {
                        assert_eq!(self.state, StoreState::Dropped, "tick {t}");
                        self.rebuilds += 1;
                        self.state = StoreState::On;
                    }
                    Hold => {}
                }
                // the first expert call of a request allocates
                if self.state == StoreState::On && self.store == 0 {
                    let expert = 3 * MIB;
                    self.store = expert
                        * store_slots(
                            BUDGET,
                            Some(self.free(others)),
                            self.guard.store_reserve(),
                            13 * MIB,
                            expert,
                            u64::MAX,
                        );
                    assert!(self.store > 0, "tick {t}: no room for a store");
                }
                let below = self.state == StoreState::On && self.free(others) < RESERVE;
                short = if below { short + 1 } else { 0 };
                self.short = self.short.max(short);
            }
        }
    }

    /// What a desktop that does nothing in particular adds to its share: up to 96 MiB.
    fn jitter(t: u32) -> u64 {
        u64::from(t.wrapping_mul(2_654_435_761) >> 16) % 97 * MIB
    }

    // covers S27-R025: a store sized by the free memory leaves just what it was told to, so its own size must not drop it
    #[test]
    fn a_store_that_fills_the_card_is_not_dropped_by_a_quiet_desktop() {
        // 5 GiB for the store beside the reserve: less than the budget
        let mut e = Evening::new(8_192 * MIB);
        // an hour, over which the desktop also grows by 130 MiB (seen on the real card, S27-R019)
        e.run(0..1_800, |t| {
            2_000 * MIB + jitter(t) + u64::from(t) * 130 * MIB / 1_800
        });
        assert_eq!((e.drops, e.rebuilds), (0, 0));
        // and it was not made small to get there
        assert!(e.store >= 4_096 * MIB, "{} MiB", e.store / MIB);
        // now a program takes half of the store's room and stays
        e.run(1_800..3_600, |t| 4_600 * MIB + jitter(t));
        assert_eq!((e.drops, e.rebuilds), (1, 1), "a flap");
        assert!(e.store >= 1_024 * MIB, "{} MiB", e.store / MIB);
        assert!(e.short <= 1, "{} ticks below the reserve", e.short);
    }

    // covers S27-R025
    #[test]
    fn a_program_that_takes_the_card_drops_the_store_once_until_it_ends() {
        let mut e = Evening::new(16_304 * MIB);
        e.run(0..100, |t| 6_000 * MIB + jitter(t));
        assert_eq!((e.drops, e.store / MIB), (0, 5_985));
        e.run(100..1_900, |t| 14_500 * MIB + jitter(t));
        assert_eq!((e.drops, e.rebuilds, e.store), (1, 0, 0));
        e.run(1_900..2_000, |t| 6_000 * MIB + jitter(t));
        assert_eq!((e.drops, e.rebuilds, e.store / MIB), (1, 1, 5_985));
        assert!(e.short <= 1, "{} ticks below the reserve", e.short);
    }

    // covers S27-R025: a game that loads and frees by turns
    #[test]
    fn a_swing_shorter_than_the_dwell_does_not_bring_the_store_back() {
        let mut e = Evening::new(16_304 * MIB);
        e.run(0..300, |t| {
            let game = u64::from(t % 10 >= 5) * 8_500;
            (6_000 + game) * MIB + jitter(t)
        });
        assert_eq!((e.drops, e.rebuilds, e.store), (1, 0, 0));
    }
}

#[cfg(test)]
mod tests {
    // covers S19-R175
    #[test]
    fn a_load_that_cuts_into_the_reserve_says_by_how_much() {
        assert_eq!(super::load_shortfall(70, 100, 30), None);
        assert_eq!(super::load_shortfall(71, 100, 30), Some(1));
        assert_eq!(super::load_shortfall(5, 10, 30), Some(5));
    }

    // covers S19-R053
    #[test]
    fn a_model_the_budget_or_the_card_cannot_hold_is_refused_with_the_figures() {
        const M: u64 = 1 << 20;
        assert_eq!(super::plan_refusal(100 * M, None, None), None);
        assert_eq!(
            super::plan_refusal(100 * M, Some(100 * M), Some(100 * M)),
            None
        );
        let budget = super::plan_refusal(100 * M, Some(99 * M), None).unwrap();
        assert!(budget.contains("99") && budget.contains("100"), "{budget}");
        let card = super::plan_refusal(100 * M, None, Some(50 * M)).unwrap();
        assert!(
            card.contains("100 MiB") && card.contains("50 MiB"),
            "{card}"
        );
    }

    fn quick() -> Governor {
        Governor::new(Policy {
            dwell_secs: 10.0,
            ..Policy::default()
        })
    }

    // covers S08-R016
    #[test]
    fn a_resize_moves_the_card_to_its_reserve_from_either_side() {
        assert_eq!(to_reserve(700, 1_000), Verdict::Shrink(300));
        assert_eq!(to_reserve(1_300, 1_000), Verdict::Grow(300));
        assert_eq!(to_reserve(1_000, 1_000), Verdict::Grow(0));
        // only the shortfall
        assert_eq!(up_to_reserve(700, 1_000), Verdict::Shrink(300));
        assert_eq!(up_to_reserve(1_000, 1_000), Verdict::Hold);
        assert_eq!(up_to_reserve(1_300, 1_000), Verdict::Hold);
        // only what is still there
        assert_eq!(grow_above_reserve(200, 1_300, 1_000), Verdict::Grow(200));
        assert_eq!(grow_above_reserve(500, 1_300, 1_000), Verdict::Grow(300));
        assert_eq!(grow_above_reserve(500, 1_000, 1_000), Verdict::Hold);
        assert_eq!(grow_above_reserve(500, 700, 1_000), Verdict::Hold);
    }

    #[test]
    fn what_others_hold_is_never_negative() {
        assert_eq!(held_by_others(16_000, 4_000, 9_000), 3_000);
        // the driver still counts as free what this process already took
        assert_eq!(held_by_others(16_000, 8_000, 9_000), 0);
        assert_eq!(held_by_others(16_000, 17_000, 0), 0);
    }

    // covers S19-R157
    #[test]
    fn below_the_reserve_the_governor_shrinks_at_once() {
        let mut g = quick();
        assert_eq!(
            g.observe(0.0, 700 * MIB, 3_000 * MIB, 1_024 * MIB, 0),
            Verdict::Shrink(324 * MIB)
        );
    }

    // covers S19-R157
    #[test]
    fn a_grow_waits_for_the_dwell_and_takes_one_step_above_the_margin() {
        let mut g = quick();
        // 4 GiB above the reserve, a steady desktop: no variance, margin = hysteresis
        let free = 5_120 * MIB;
        for t in 0..10 {
            assert_eq!(
                g.observe(f64::from(t), free, 2_000 * MIB, 1_024 * MIB, u64::MAX),
                Verdict::Hold,
                "t {t}: inside the dwell"
            );
        }
        assert_eq!(
            g.observe(10.0, free, 2_000 * MIB, 1_024 * MIB, u64::MAX),
            Verdict::Grow(512 * MIB),
            "one step"
        );
        // the ceiling and the room above the margin cap it
        assert_eq!(
            g.observe(11.0, free, 2_000 * MIB, 1_024 * MIB, 100 * MIB),
            Verdict::Grow(100 * MIB)
        );
        assert_eq!(
            g.observe(
                12.0,
                1_024 * MIB + 600 * MIB,
                2_000 * MIB,
                1_024 * MIB,
                u64::MAX
            ),
            Verdict::Grow(88 * MIB)
        );
        assert_eq!(
            g.observe(13.0, free, 2_000 * MIB, 1_024 * MIB, 0),
            Verdict::Hold,
            "at the ceiling"
        );
    }

    // covers S19-R157
    #[test]
    fn a_dip_under_the_margin_restarts_the_dwell() {
        let mut g = quick();
        let (free, low) = (5_120 * MIB, 1_024 * MIB + 400 * MIB);
        for t in 0..8 {
            g.observe(f64::from(t), free, 2_000 * MIB, 1_024 * MIB, u64::MAX);
        }
        assert_eq!(
            g.observe(8.0, low, 2_000 * MIB, 1_024 * MIB, u64::MAX),
            Verdict::Hold
        );
        for t in 9..19 {
            assert_eq!(
                g.observe(f64::from(t), free, 2_000 * MIB, 1_024 * MIB, u64::MAX),
                Verdict::Hold,
                "t {t}: the dwell starts over at 9"
            );
        }
        assert!(matches!(
            g.observe(19.0, free, 2_000 * MIB, 1_024 * MIB, u64::MAX),
            Verdict::Grow(_)
        ));
    }

    // covers S19-R157
    #[test]
    fn a_varying_desktop_widens_the_margin() {
        // the other programs swing by +-1 GiB (one governor) or stay put (the other); then 2,000 MiB of room for 10 s
        let run = |swing: bool| {
            let mut g = quick();
            for t in 0..40 {
                let others = if swing && t % 2 == 0 {
                    1_000
                } else if swing {
                    3_000
                } else {
                    2_000
                } * MIB;
                g.observe(f64::from(t), 5_120 * MIB, others, 1_024 * MIB, u64::MAX);
            }
            let room_free = 1_024 * MIB + 2_000 * MIB;
            let mut last = Verdict::Hold;
            for t in 40..52 {
                // the swing goes on: the room phase keeps the variance it learned
                let others = if swing && t % 2 == 0 {
                    1_000
                } else if swing {
                    3_000
                } else {
                    2_000
                } * MIB;
                last = g.observe(f64::from(t), room_free, others, 1_024 * MIB, u64::MAX);
            }
            (g.others().1, last)
        };
        let (sd, swinging) = run(true);
        assert!(sd > 700 * MIB, "sd {}", sd / MIB);
        // margin 512 + 2 sd > 1,900 MiB: 2,000 of room is not enough
        assert_eq!(swinging, Verdict::Hold);
        let (sd, quiet) = run(false);
        assert_eq!(sd, 0);
        assert_eq!(quiet, Verdict::Grow(512 * MIB));
    }

    // covers S19-R157
    #[test]
    fn samples_after_our_resize_are_not_folded_in_and_do_not_grow() {
        let mut g = quick();
        // seed the others at 2,000 MiB, then a stretch of room long enough to grow
        for t in 0..11 {
            g.observe(
                f64::from(t),
                5_120 * MIB,
                2_000 * MIB,
                1_024 * MIB,
                u64::MAX,
            );
        }
        g.resized(11.0);
        // during the freeze our counted bytes may have moved before the card shows it: a phantom change of the others
        assert_eq!(
            g.observe(12.0, 5_120 * MIB, 2_500 * MIB, 1_024 * MIB, u64::MAX),
            Verdict::Hold,
            "no grow while frozen"
        );
        assert_eq!(
            g.others().0,
            2_000 * MIB,
            "the frozen sample is not folded in"
        );
        // a shortfall is real however recent our resize: another program is growing
        assert_eq!(
            g.observe(13.0, 900 * MIB, 2_000 * MIB, 1_024 * MIB, u64::MAX),
            Verdict::Shrink(124 * MIB)
        );
    }

    // covers S19-R157
    #[test]
    fn under_the_minimum_grow_to_the_ceiling_the_governor_holds() {
        let mut g = quick();
        for t in 0..20 {
            assert_eq!(
                g.observe(f64::from(t), 5_120 * MIB, 2_000 * MIB, 1_024 * MIB, MIB),
                Verdict::Hold,
                "less than a minimum grow left under the ceiling (G5: a futile pass every tick)"
            );
        }
    }

    use super::*;

    const MIB: u64 = 1 << 20;

    // covers S19-R160
    #[test]
    fn the_kv_estimate_scales_with_the_context_and_the_format() {
        // Qwen4 35B: 11 attention layers, 2 KV heads of 256 + 256, an indexer of 128
        let q4 = KvShape {
            attn_layers: 11,
            kv_heads: 2,
            key_len: 256,
            value_len: 256,
            index_key_len: 128,
        };
        let int8_64k = kv_bytes_estimate(q4, 65_536, 1125, 1125);
        // 11 * (2 * 512 * 1.125 + 128 * 4) = 18,304 bytes a token
        assert_eq!(int8_64k, 18_304 * 65_536);
        assert_eq!(kv_bytes_estimate(q4, 131_072, 1125, 1125), 2 * int8_64k);
        assert!(kv_bytes_estimate(q4, 65_536, 2000, 2000) > int8_64k);
        assert!(kv_bytes_estimate(q4, 65_536, 1125, 625) < int8_64k);
        assert_eq!(kv_bytes_estimate(q4, 0, 1125, 1125), 0);
    }

    // covers S19-R149
    #[test]
    fn the_budget_is_free_minus_reserve_minus_fixed() {
        assert_eq!(
            initial_expert_budget(14_000 * MIB, 1_024 * MIB, 5_000 * MIB, None, 20_000 * MIB),
            7_976 * MIB
        );
    }

    // covers S19-R149
    #[test]
    fn the_ceiling_and_the_experts_total_cap_the_budget() {
        let b = |ceiling, total| {
            initial_expert_budget(14_000 * MIB, 1_024 * MIB, 5_000 * MIB, ceiling, total)
        };
        assert_eq!(b(Some(7_168 * MIB), 20_000 * MIB), 7_168 * MIB);
        assert_eq!(b(None, 3_000 * MIB), 3_000 * MIB);
        assert_eq!(b(Some(9_000 * MIB), 20_000 * MIB), 7_976 * MIB);
    }

    // covers S19-R149
    #[test]
    fn the_budget_saturates_at_zero() {
        assert_eq!(
            initial_expert_budget(900 * MIB, 1_024 * MIB, 0, None, u64::MAX),
            0
        );
        assert_eq!(
            initial_expert_budget(5_000 * MIB, 1_024 * MIB, 4_000 * MIB, None, u64::MAX),
            0
        );
    }

    // covers S19-R150
    #[test]
    fn below_the_reserve_the_settle_shrinks_by_the_shortfall() {
        assert_eq!(
            settle(
                600 * MIB,
                1_024 * MIB,
                7_000 * MIB,
                None,
                u64::MAX,
                MIN_GROW_BYTES
            ),
            Verdict::Shrink(424 * MIB)
        );
    }

    // covers S19-R150
    #[test]
    fn above_the_reserve_the_settle_grows_within_the_ceiling() {
        let total = 20_000 * MIB;
        assert_eq!(
            settle(
                3_024 * MIB,
                1_024 * MIB,
                5_000 * MIB,
                None,
                total,
                MIN_GROW_BYTES
            ),
            Verdict::Grow(2_000 * MIB)
        );
        // the ceiling leaves 500 MiB of room
        assert_eq!(
            settle(
                3_024 * MIB,
                1_024 * MIB,
                6_668 * MIB,
                Some(7_168 * MIB),
                total,
                MIN_GROW_BYTES
            ),
            Verdict::Grow(500 * MIB)
        );
        // every expert is already resident
        assert_eq!(
            settle(3_024 * MIB, 1_024 * MIB, total, None, total, MIN_GROW_BYTES),
            Verdict::Hold
        );
    }

    // covers S19-R156
    #[test]
    fn an_operator_settle_takes_any_room_within_the_ceiling() {
        assert_eq!(
            settle(9_000 * MIB, 1_024 * MIB, 0, Some(2 * MIB), u64::MAX, 0),
            Verdict::Grow(2 * MIB)
        );
        assert_eq!(
            settle(
                9_000 * MIB,
                1_024 * MIB,
                2 * MIB,
                Some(2 * MIB),
                u64::MAX,
                0
            ),
            Verdict::Hold
        );
    }

    // covers S19-R150
    #[test]
    fn a_grow_below_the_minimum_holds() {
        assert_eq!(
            settle(1_087 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Verdict::Hold
        );
        assert_eq!(
            settle(1_088 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Verdict::Grow(MIN_GROW_BYTES)
        );
        assert_eq!(
            settle(1_024 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Verdict::Hold
        );
        // at the ceiling: no room, whatever the card has free
        assert_eq!(
            settle(
                9_000 * MIB,
                1_024 * MIB,
                7_168 * MIB,
                Some(7_168 * MIB),
                u64::MAX,
                MIN_GROW_BYTES
            ),
            Verdict::Hold
        );
    }
}

#[cfg(test)]
mod pool_budget_tests {
    use super::pool_budget;

    // covers S19-R149
    #[test]
    fn what_the_pool_holds_is_not_counted_against_it() {
        // 100 free with 30 reserved, 20 already in the pool: 90 for experts, not 70
        assert_eq!(pool_budget(100, 30, 20, 1000, 1000), 90);
        // under the reserve the pool gives back the shortfall
        assert_eq!(pool_budget(10, 30, 50, 1000, 1000), 30);
        assert_eq!(pool_budget(0, 30, 20, 1000, 1000), 0);
        // the ceiling and the experts' total cap it
        assert_eq!(pool_budget(100, 30, 20, 40, 1000), 40);
        assert_eq!(pool_budget(100, 30, 20, 1000, 60), 60);
    }
}
