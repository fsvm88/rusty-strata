//! The VRAM governor's arithmetic (ADR 0056, S19-R149/R150): the device expert cache is sized and resized around a reserve
//! of free card memory kept for other programs, instead of a fixed size. Pure functions, so the policy is tested without a
//! device; the HIP engine (`hip.rs`) measures the card and applies the decisions with the in-place resize (ADR 0021 D10).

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

/// What the settle after a load does (S19-R150).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Settle {
    /// Free this many bytes of the coldest resident experts: the card is below the reserve by that much.
    Shrink(u64),
    /// Add up to this many bytes of the hottest missing experts.
    Grow(u64),
    /// Leave the cache as it is.
    Hold,
}

/// The settle decision from the card's measured `free` memory, the `reserve`, the bytes the resident experts hold, the
/// ceiling and the routed experts' total bytes: a shrink by the shortfall below the reserve; else a grow by the room above
/// it, capped so the resident bytes stay within the ceiling and the experts' total, when that is at least `min_grow`
/// ([`MIN_GROW_BYTES`] for the automatic settles; an operator's `POST /v1/vram` takes any room, S19-R156); else hold.
#[must_use]
pub fn settle(
    free: u64,
    reserve: u64,
    resident: u64,
    ceiling: Option<u64>,
    experts_total: u64,
    min_grow: u64,
) -> Settle {
    if free < reserve {
        return Settle::Shrink(reserve - free);
    }
    let cap = ceiling
        .unwrap_or(u64::MAX)
        .min(experts_total)
        .saturating_sub(resident);
    let grow = (free - reserve).min(cap);
    if grow > 0 && grow >= min_grow {
        Settle::Grow(grow)
    } else {
        Settle::Hold
    }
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

/// What one governor tick does (S19-R157).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Free this many bytes of the coldest resident experts.
    Shrink(u64),
    /// Add up to this many bytes of the hottest missing experts.
    Grow(u64),
    /// Nothing this tick.
    Hold,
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
    ) -> Action {
        let p = self.policy;
        // a shortfall is acted on at once, frozen or not: the resize returns only once most of what it freed shows in the
        // free figure, so a shortfall seen now is real (G5: a 5 s freeze left the card ~400 MiB under the reserve while
        // another program kept growing)
        if free < reserve {
            self.above_since = None;
            return Action::Shrink(reserve - free);
        }
        if now < self.frozen_until {
            return Action::Hold;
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
            return Action::Hold;
        }
        let since = *self.above_since.get_or_insert(now);
        if now - since < p.dwell_secs {
            return Action::Hold;
        }
        let grow = (room - margin).min(p.step).min(room_to_ceiling);
        if grow >= p.min_grow.max(1) {
            Action::Grow(grow)
        } else {
            Action::Hold
        }
    }

    /// One of our resizes ran at `now`: samples are ignored for the freeze.
    pub fn resized(&mut self, now: f64) {
        self.frozen_until = now + self.policy.freeze_secs;
    }
}

#[cfg(test)]
mod tests {
    fn quick() -> Governor {
        Governor::new(Policy {
            dwell_secs: 10.0,
            ..Policy::default()
        })
    }

    // covers S19-R157
    #[test]
    fn below_the_reserve_the_governor_shrinks_at_once() {
        let mut g = quick();
        assert_eq!(
            g.observe(0.0, 700 * MIB, 3_000 * MIB, 1_024 * MIB, 0),
            Action::Shrink(324 * MIB)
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
                Action::Hold,
                "t {t}: inside the dwell"
            );
        }
        assert_eq!(
            g.observe(10.0, free, 2_000 * MIB, 1_024 * MIB, u64::MAX),
            Action::Grow(512 * MIB),
            "one step"
        );
        // the ceiling and the room above the margin cap it
        assert_eq!(
            g.observe(11.0, free, 2_000 * MIB, 1_024 * MIB, 100 * MIB),
            Action::Grow(100 * MIB)
        );
        assert_eq!(
            g.observe(
                12.0,
                1_024 * MIB + 600 * MIB,
                2_000 * MIB,
                1_024 * MIB,
                u64::MAX
            ),
            Action::Grow(88 * MIB)
        );
        assert_eq!(
            g.observe(13.0, free, 2_000 * MIB, 1_024 * MIB, 0),
            Action::Hold,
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
            Action::Hold
        );
        for t in 9..19 {
            assert_eq!(
                g.observe(f64::from(t), free, 2_000 * MIB, 1_024 * MIB, u64::MAX),
                Action::Hold,
                "t {t}: the dwell starts over at 9"
            );
        }
        assert!(matches!(
            g.observe(19.0, free, 2_000 * MIB, 1_024 * MIB, u64::MAX),
            Action::Grow(_)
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
            let mut last = Action::Hold;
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
        assert_eq!(swinging, Action::Hold);
        let (sd, quiet) = run(false);
        assert_eq!(sd, 0);
        assert_eq!(quiet, Action::Grow(512 * MIB));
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
            Action::Hold,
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
            Action::Shrink(124 * MIB)
        );
    }

    // covers S19-R157
    #[test]
    fn under_the_minimum_grow_to_the_ceiling_the_governor_holds() {
        let mut g = quick();
        for t in 0..20 {
            assert_eq!(
                g.observe(f64::from(t), 5_120 * MIB, 2_000 * MIB, 1_024 * MIB, MIB),
                Action::Hold,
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
            Settle::Shrink(424 * MIB)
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
            Settle::Grow(2_000 * MIB)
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
            Settle::Grow(500 * MIB)
        );
        // every expert is already resident
        assert_eq!(
            settle(3_024 * MIB, 1_024 * MIB, total, None, total, MIN_GROW_BYTES),
            Settle::Hold
        );
    }

    // covers S19-R156
    #[test]
    fn an_operator_settle_takes_any_room_within_the_ceiling() {
        assert_eq!(
            settle(9_000 * MIB, 1_024 * MIB, 0, Some(2 * MIB), u64::MAX, 0),
            Settle::Grow(2 * MIB)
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
            Settle::Hold
        );
    }

    // covers S19-R150
    #[test]
    fn a_grow_below_the_minimum_holds() {
        assert_eq!(
            settle(1_087 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Settle::Hold
        );
        assert_eq!(
            settle(1_088 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Settle::Grow(MIN_GROW_BYTES)
        );
        assert_eq!(
            settle(1_024 * MIB, 1_024 * MIB, 0, None, u64::MAX, MIN_GROW_BYTES),
            Settle::Hold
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
            Settle::Hold
        );
    }
}
