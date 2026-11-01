//! S06-R020/R021: coupled draft sampling's host-side arithmetic, a port of upstream
//! `src/core/coupled_draft_test.cpp` and the decision vectors of `spec_prob.hpp` (MIT, Niko1221 and contributors).
//!
//! A simulated decode — windows of random size, random accepted counts, the serve loop's first window of one token
//! and the CLI's `draft_first` — checks that
//!   1. every draft the MTP chain makes is drawn with the draw of the verify row that checks it: the window at `p`
//!      draws row `t` with `p + t`, and row `t` checks the draft in row `t + 1`;
//!   2. the MTP cell of each draft predicts exactly the position that draft occupies in the next window;
//!   3. the penalty window each draft sees (the staged base, then the chain's earlier drafts) is token for token
//!      the history row `penalty_rows` gives the verify row that checks it;
//!   4. the penalty window length matches the target's.
#![allow(missing_docs)]

use strata_engine::coupled::{
    COUPLED_HIST_CAP, coupled_draft_cell, coupled_draft_counter, coupled_hist_base,
    coupled_hist_len, coupled_hist_start,
};
use strata_engine::sampler::penalty_rows;
use strata_engine::speculate::{SPEC_CTR_ACCEPT, SPEC_CTR_DRAFT, SPEC_CTR_RESID, spec_verify_row};

/// A tiny deterministic generator with the role of the C++ test's `std::mt19937`: the exact stream does not matter,
/// the cases do.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// verify.cpp `run()`: the window at `pos0` draws row `t` with counter `pos0 + t`.
fn verify_row_counter(pos0: u64, t: u64) -> u64 {
    pos0 + t
}

/// The counters and positions of a chain of `n` drafts made after a window at `p` with `a` accepted (draft()), or
/// for draft_first (`cell0 = p - 1`, `a = 0`), checked against the next window at `p_next`.
fn check_chain(p: u64, a: usize, n: usize, p_next: u64) {
    for j in 0..n {
        let cell = coupled_draft_cell(p, a, j);
        // mtp.hpp: cell c predicts the token at c + 2; the next window's row j + 1 holds position p_next + j + 1
        assert_eq!(
            cell + 2,
            p_next + j as u64 + 1,
            "draft position = its row in the next window"
        );
        // row j + 1 is kept iff it equals row j's pick, drawn at p_next + j
        assert_eq!(
            coupled_draft_counter(cell),
            verify_row_counter(p_next, j as u64),
            "draft counter = verifying row's counter"
        );
    }
}

/// The device ring for one chain: the base staged at `[cap - h, cap)` by the host, draft `i` at `cap + i`; draft
/// `j`'s window is `[coupled_hist_start(cap, j, h), + h)`. Compared with `penalty_rows` over (consumed, window).
fn check_history(rng: &mut Rng, cap: usize, h: usize, n_consumed: usize, n_drafts: usize) {
    let tok = |rng: &mut Rng| rng.below(1000) as i32;
    let consumed: Vec<i32> = (0..n_consumed).map(|_| tok(rng)).collect();
    let drafts: Vec<i32> = (0..n_drafts).map(|_| tok(rng)).collect();
    let next = tok(rng);
    let mut ring = vec![888_888i32; cap + n_drafts];
    // set_draft_history: the base into [cap - h, cap); coupled_stage_kernel copies it into the ring
    let base = coupled_hist_base(&consumed, next, h);
    assert_eq!(base.len(), h, "the base has h slots");
    ring[cap - h..cap].copy_from_slice(&base);
    // the next window: [next, drafts...], T = n_drafts + 1 rows; row j checks draft j (row j + 1)
    let mut window = vec![next];
    window.extend(&drafts);
    let rows = penalty_rows(&consumed, &window, h);
    for j in 0..n_drafts {
        let s = coupled_hist_start(cap, j, h);
        assert!(s + h <= cap + n_drafts, "the window lies inside the ring");
        assert_eq!(
            &ring[s..s + h],
            &rows[j],
            "draft history = verify row history (cap {cap}, h {h})"
        );
        ring[cap + j] = drafts[j]; // coupled_merge_kernel appends the draft after sampling it
    }
}

// covers S06-R020
#[test]
fn a_chain_cell_predicts_the_row_that_verifies_it() {
    // 1 + 2: a serve-style decode (the first window is the last prompt token alone, then MTP windows)
    let mut rng = Rng(2026_0930);
    for run in 0..200u64 {
        let mut p = 100 + run * 37; // n - 1
        let mut t = 1u64;
        for _round in 0..300 {
            let a = rng.below(t) as usize;
            let p_next = p + a as u64 + 1;
            check_chain(p, a, 7, p_next);
            p = p_next;
            t = 1 + rng.below(8); // --spec-min-p / the draft policy choose the next window's size
        }
    }
    // the CLI's draft_first: the first window at p, drafts from cell p - 1 with a = 0
    let mut p = 1u64;
    while p < 5000 {
        check_chain(p - 1, 0, 7, p);
        p += 13;
    }
}

// covers S06-R020
#[test]
fn the_penalty_ring_matches_the_verify_rows() {
    let mut rng = Rng(2026_0931);
    for cap in [8usize, 64, COUPLED_HIST_CAP] {
        for h in [1usize, 3, 8] {
            if h > cap {
                continue;
            }
            for n_consumed in [0usize, 1, 2, 5, 7, 20, 100] {
                for n_drafts in [1usize, 3, 7] {
                    check_history(&mut rng, cap, h, n_consumed, n_drafts);
                }
            }
        }
        check_history(&mut rng, cap, cap, 3, 7); // the window is the whole ring base
        check_history(&mut rng, cap, cap, 5000, 7);
    }
}

// covers S06-R020
#[test]
fn the_penalty_window_length_matches_the_targets() {
    // min(penalty_last_n, history_len) with history_len = min(penalty_last_n, 4096); 0 = off
    for pln in [-1i32, 0, 1, 64, 4095, 4096, 4097, 100_000] {
        let hist_n = pln.clamp(0, COUPLED_HIST_CAP as i32) as usize;
        let target = if hist_n > 0 {
            (pln as usize).min(hist_n)
        } else {
            0
        };
        assert_eq!(
            coupled_hist_len(pln, COUPLED_HIST_CAP),
            target,
            "penalty window length for {pln}"
        );
    }
    // off is zero, and the cap bounds a wild value
    assert_eq!(coupled_hist_len(0, COUPLED_HIST_CAP), 0);
    assert_eq!(coupled_hist_len(-5, COUPLED_HIST_CAP), 0);
    assert_eq!(coupled_hist_len(100_000, 8), 8);
}

// covers S06-R021
#[test]
fn the_uniform_spaces_are_disjoint() {
    assert_eq!(SPEC_CTR_DRAFT, 1 << 61);
    assert_eq!(SPEC_CTR_ACCEPT, 1 << 62);
    assert_eq!(SPEC_CTR_RESID, 1 << 63);
}

// covers S06-R021
#[test]
fn the_accept_rule_is_min_one_p_over_q() {
    // p: ids 0..2; q holds 0 and 1 (id 2 is missing -> a point mass for a draft 2)
    let p = [(0u32, 0.5f64), (1, 0.3), (2, 0.2)];
    let q = [(0u32, 0.25f64), (1, 0.75)];
    // d = 0: p(d)/q(d) = 2 -> min(1, 2) = 1, accepted for every uniform
    assert_eq!(spec_verify_row(&p, 0, Some(&q), 0.0, 0.0), (0, true));
    assert_eq!(spec_verify_row(&p, 0, Some(&q), 0.999, 0.0), (0, true));
    // d = 1: p(d)/q(d) = 0.4 -> accepted below 0.4, rejected above; the residual is max(0, p - q) = [0.25, 0, 0.2]
    assert_eq!(spec_verify_row(&p, 1, Some(&q), 0.399, 0.99), (1, true));
    assert_eq!(spec_verify_row(&p, 1, Some(&q), 0.401, 0.0), (0, false)); // 0.25/0.45 of the residual
    assert_eq!(spec_verify_row(&p, 1, Some(&q), 0.401, 0.6), (2, false)); // past 0.25/0.45; id 1 has no weight
    // the residual can never emit the rejected draft and never a token with max(0, p - q) = 0
    for i in 0..100 {
        let u = f32::from(i as u16) / 100.0;
        let (t, ok) = spec_verify_row(&p, 1, Some(&q), 0.5, u);
        assert!(!ok);
        assert_ne!(t, 1, "the residual skips the rejected draft");
    }
}

// covers S06-R021
#[test]
fn no_q_means_point_mass_never_q_zero() {
    let p = [(0u32, 0.6f64), (1, 0.4)];
    // no list: kept with probability p(d)
    assert_eq!(spec_verify_row(&p, 1, None, 0.399, 0.0), (1, true));
    assert_eq!(spec_verify_row(&p, 1, None, 0.401, 0.0), (0, false));
    // a list without d is a point mass too (upstream: "no q means point mass, never q = 0")
    let q = [(0u32, 0.9f64)];
    assert_eq!(spec_verify_row(&p, 1, Some(&q), 0.399, 0.0), (1, true));
    assert_eq!(spec_verify_row(&p, 1, Some(&q), 0.401, 0.0), (0, false));
    // the point-mass residual is p without d (norm over [0.6, 0] -> id 0 for every uniform)
    for i in 0..100 {
        let u = f32::from(i as u16) / 100.0;
        let (t, ok) = spec_verify_row(&p, 1, None, 0.5, u);
        assert_eq!((t, ok), (0, false));
    }
    // a draft outside p's support can never be kept; the residual follows max(0, p - q)
    assert_eq!(spec_verify_row(&p, 7, None, 0.0, 0.5), (0, false));
    assert_eq!(spec_verify_row(&p, 7, None, 0.0, 0.9), (1, false));
    // q(d) = 0 for a listed d is a point mass as well
    let q0 = [(1u32, 0.0f64), (0, 1.0)];
    assert_eq!(spec_verify_row(&p, 1, Some(&q0), 0.399, 0.0), (1, true));
    assert_eq!(spec_verify_row(&p, 1, Some(&q0), 0.401, 0.0), (0, false));
}

// covers S06-R021
#[test]
fn identical_p_and_q_accept_every_draft() {
    let p = [(3u32, 0.7f64), (5, 0.2), (8, 0.1)];
    // q = p: p(d)/q(d) = 1 -> min(1, 1) = 1 for every uniform
    for i in 0..100 {
        let u = f32::from(i as u16) / 100.0;
        for &(d, _) in &p {
            assert_eq!(spec_verify_row(&p, d, Some(&p), u, u), (d, true));
        }
    }
}
