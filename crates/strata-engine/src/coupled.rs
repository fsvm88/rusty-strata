//! Coupled draft sampling arithmetic (spec S06-R020): a port of upstream `include/strata/core/coupled_draft.hpp`
//! (MIT; Copyright (c) Niko1221 and contributors; see `THIRD_PARTY_NOTICES.md`), the relations between an MTP
//! chain's cells, the draw counter of the verify row that judges each draft, and the penalty window the drafter and
//! the verifier share.
//!
//! Positions are sequence indices. The MTP cell `c` pairs the main model's residual at position `c` with the token
//! at `c + 1` and predicts the token at `c + 2` (S06-R014). After a verify window at position `p` with `a` drafts
//! accepted, the next window starts at `p' = p + a + 1` (its row 0 is the token the window picked at row `a`); chain
//! step `j` runs at cell `p + a + j` and predicts the token at `p + a + j + 2 = p' + j + 1`, which the next window's
//! row `j` holds and verifies with the counter `p' + j` — the cell plus one. `p` here is the position of the window's
//! first row; our decode loop calls that row's draw index `first_row`, and a chain step `j` is verified by the draw
//! `sampling.counter + first_row + j` ([`crate::speculate::DraftCtx`]).
//!
//! The penalty ring: the verify row `j` of the next window counts penalties over the last `h` tokens of
//! `consumed ++ [row 0, drafts 0..j]`. The drafter mirrors that window exactly — the base (the last `h` tokens of
//! `consumed ++ [row 0]`, `-1` padded in front) plus its own earlier drafts — which is what
//! [`crate::speculate::Draft`] sampling passes to the sampler as the history.

use crate::sampler::penalty_rows;

/// The longest penalty window the coupled drafter mirrors (upstream's `kCoupledHistCap`: the server caps the
/// history at 4096).
pub const COUPLED_HIST_CAP: usize = 4096;

/// The MTP cell of chain step `j` after a window at position `p` with `a` drafts accepted (upstream
/// `coupled_draft_cell`): `p + a + j`.
#[must_use]
pub fn coupled_draft_cell(p: u64, a: usize, j: usize) -> u64 {
    p + a as u64 + j as u64
}

/// The draw counter of the verify row that checks the draft made at MTP cell `cell` (upstream
/// `coupled_draft_counter`): `cell + 1`.
#[must_use]
pub fn coupled_draft_counter(cell: u64) -> u64 {
    cell + 1
}

/// The penalty window length the draft layer and the target share (upstream `coupled_hist_len`):
/// `min(penalty_last_n, cap)`, 0 when the penalties are off.
#[must_use]
pub fn coupled_hist_len(penalty_last_n: i32, cap: usize) -> usize {
    if penalty_last_n <= 0 {
        0
    } else {
        (penalty_last_n as usize).min(cap)
    }
}

/// Where draft `j`'s penalty window starts in the ring (upstream `coupled_hist_start`): the base sits in
/// `[cap - h, cap)` and draft `i` is appended at `cap + i`, so draft `j`'s window begins at `cap + j - h`.
/// `h` must not exceed `cap + j`.
#[must_use]
pub fn coupled_hist_start(cap: usize, j: usize, h: usize) -> usize {
    debug_assert!(h <= cap + j, "the window must lie inside the ring");
    cap + j - h
}

/// The ring's base (upstream `coupled_hist_base`): the last `h` tokens of `tail ++ [next]`, `-1` padded in front —
/// exactly row 0 of [`crate::sampler::penalty_rows`] for the one-token window `[next]`.
#[must_use]
pub fn coupled_hist_base(tail: &[i32], next: i32, h: usize) -> Vec<i32> {
    penalty_rows(tail, &[next], h)
        .into_iter()
        .next()
        .unwrap_or_default()
}
