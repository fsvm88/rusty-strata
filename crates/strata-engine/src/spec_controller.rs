//! The adaptive MTP draft length (S06 Part B; ported from upstream `include/strata/spec/controller.hpp` and
//! `src/spec/controller.cpp`, MIT, Niko1221 and contributors): each round it picks how many drafts to chain from the
//! measured per-position acceptance, the upstream cost model of a verify pass, and a 5% margin over plain decoding.
//!
//! This is a *draft-only* policy: a shorter or longer window never changes the emitted tokens (S06-R001). The cost
//! numbers are upstream's 23 Sep measurements (a HIP engine), not re-measured for this CPU engine; the acceptance
//! priors and the EMA are learned online, which is the part the length adapts to. Off unless
//! `speculation.adaptive` is set.

/// Upstream's `K_MAX`: the longest draft window the controller considers.
pub const K_MAX: usize = 8;

/// The cost of one verify step, relative to one plain token (upstream `CostModel`; the defaults are its measurements).
#[derive(Clone, Copy, Debug)]
pub struct CostModel {
    /// One-token dense pass.
    pub dense_ms: f64,
    /// Verify-pass cost by token count `n = k + 1` (index `n - 1`).
    pub dense_ratio: [f64; K_MAX + 1],
    /// All-miss CPU expert cost.
    pub cpu_all_miss_ms: f64,
    /// Share of distinct experts served from VRAM.
    pub hit_rate: f64,
    /// Distinct-expert growth by token count.
    pub distinct_ratio: [f64; K_MAX + 1],
    /// Each extra token on an expert, as a fraction of a read.
    pub extra_use_cost: f64,
    /// Fixed per-step synchronisation.
    pub sync_ms: f64,
    /// One MTP draft token.
    pub mtp_draft_ms: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            dense_ms: 11.0,
            dense_ratio: [1.0, 1.05, 1.3, 1.45, 1.85, 2.2, 2.6, 3.0, 3.3],
            cpu_all_miss_ms: 15.8,
            hit_rate: 0.55,
            distinct_ratio: [1.0, 1.70, 2.31, 2.88, 3.40, 3.89, 4.35, 4.80, 5.2],
            extra_use_cost: 0.25,
            sync_ms: 2.4,
            mtp_draft_ms: 1.2,
        }
    }
}

impl CostModel {
    /// Step time for verifying `n = k + 1` tokens and drafting `k` MTP tokens, in milliseconds.
    #[must_use]
    pub fn step_ms(&self, k: usize) -> f64 {
        let n = (k + 1).clamp(1, K_MAX + 1);
        let dense = self.dense_ms * self.dense_ratio[n - 1];
        let u = self.distinct_ratio[n - 1];
        let uses_per_expert = n as f64 / u;
        let cpu = (1.0 - self.hit_rate)
            * self.cpu_all_miss_ms
            * u
            * (1.0 + self.extra_use_cost * (uses_per_expert - 1.0));
        let draft = k as f64 * self.mtp_draft_ms;
        dense + cpu + self.sync_ms + draft
    }
}

/// The acceptance-driven window length: per-position acceptance priors (EMA) and the upstream cost model.
#[derive(Clone, Debug)]
pub struct Controller {
    cost: CostModel,
    /// The margin over plain decoding a window must beat (upstream 5%).
    min_gain: f64,
    /// The EMA rate (upstream 0.05).
    ema: f64,
    /// Conditional acceptance of draft position `i` given the prefix.
    p: [f64; K_MAX],
}

impl Default for Controller {
    fn default() -> Self {
        Self {
            cost: CostModel::default(),
            min_gain: 0.05,
            ema: 0.05,
            // the upstream prior: 0.86 per draft position
            p: [0.86; K_MAX],
        }
    }
}

impl Controller {
    /// The window `k` in `0..=min(max_draft, K_MAX)` to draft: the largest expected tokens per ms, or `0` when no
    /// window beats plain decoding by [`Self::min_gain`].
    #[must_use]
    pub fn choose(&self, max_draft: usize) -> usize {
        let baseline = 1.0 / self.cost.step_ms(0);
        let mut best = 0;
        let mut best_rate = baseline;
        let cap = max_draft.min(K_MAX);
        for k in 1..=cap {
            let mut e = 1.0;
            let mut run = 1.0;
            for &p in self.p.iter().take(k) {
                run *= p;
                e += run;
            }
            let rate = e / self.cost.step_ms(k);
            if rate > best_rate {
                best = k;
                best_rate = rate;
            }
        }
        if best > 0 && best_rate < baseline * (1.0 + self.min_gain) {
            return 0;
        }
        best
    }

    /// After a verified round: `accepted` of the `k` drafted tokens matched (a prefix). Positions `0..accepted` were
    /// accepted, position `accepted` (if drafted) was rejected; a fully accepted window pulls the deeper positions
    /// toward its deepest rate, so the window can grow.
    pub fn observe(&mut self, k: usize, accepted: usize) {
        if k == 0 {
            return;
        }
        let accepted = accepted.min(k);
        let seen = k.min(accepted + 1);
        for (i, p) in self.p.iter_mut().enumerate().take(seen) {
            let hit = f64::from(u8::from(i < accepted));
            *p += self.ema * (hit - *p);
        }
        if accepted == k && k < K_MAX {
            let deep = self.p[k - 1];
            for p in self.p.iter_mut().skip(k) {
                *p += self.ema * (deep - *p);
            }
        }
    }

    /// The learned conditional acceptance of draft position `i` (0-based).
    #[must_use]
    pub fn acceptance(&self, position: usize) -> f64 {
        self.p[position.min(K_MAX - 1)]
    }

    /// The cost model in use.
    #[must_use]
    pub fn cost(&self) -> &CostModel {
        &self.cost
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prior_chooses_a_short_window() {
        let c = Controller::default();
        let k = c.choose(8);
        assert!(
            (2..=5).contains(&k),
            "the prior chooses k = {k}, want 2..=5"
        );
    }

    #[test]
    fn persistent_rejection_turns_drafting_off() {
        let mut c = Controller::default();
        for _ in 0..400 {
            let k = c.choose(8);
            if k == 0 {
                break;
            }
            c.observe(k, 0);
        }
        assert_eq!(
            c.choose(8),
            0,
            "a drafter that always misses is switched off"
        );
        assert!(c.acceptance(0) < 0.5, "p0 = {}", c.acceptance(0));
    }

    #[test]
    fn full_acceptance_widens_the_window() {
        let mut c = Controller::default();
        let k0 = c.choose(8);
        for _ in 0..400 {
            let k = c.choose(8);
            c.observe(k, k);
        }
        let k = c.choose(8);
        assert!(k > k0, "the window widens: {k0} -> {k}");
        assert!(c.acceptance(0) > 0.99);
    }

    #[test]
    fn the_window_respects_the_cap() {
        let c = Controller::default();
        for max in 0..=K_MAX {
            assert!(c.choose(max) <= max);
        }
    }

    #[test]
    fn a_mixed_stream_lands_between_the_extremes() {
        // iid acceptance 0.7: the window is longer than a rejecting stream's and shorter than a perfect one's
        let mut c = Controller::default();
        let mut seed = 12345u64;
        for _ in 0..2000 {
            let k = c.choose(8);
            let mut acc = 0;
            while acc < k {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((seed >> 33) as f64) / (1u64 << 31) as f64;
                if u >= 0.7 {
                    break;
                }
                acc += 1;
            }
            c.observe(k, acc);
        }
        let k = c.choose(8);
        let mut reject = Controller::default();
        for _ in 0..2000 {
            let kk = reject.choose(8);
            reject.observe(kk, 0);
        }
        let mut perfect = Controller::default();
        for _ in 0..2000 {
            let kk = perfect.choose(8);
            perfect.observe(kk, kk);
        }
        assert!(
            reject.choose(8) <= k && k <= perfect.choose(8),
            "mixed {k}, reject {}, perfect {}",
            reject.choose(8),
            perfect.choose(8)
        );
    }
}
