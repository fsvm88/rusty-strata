//! Prompt-lookup drafting (spec S06-R030): guess the next tokens by finding the last three tokens earlier in the
//! context and proposing what followed them. Guesses only ever cost time, never change the output (S06-R001).

use std::collections::HashMap;

use crate::sampler::{
    MAX_TOP_K, philox_uniform, sample_distribution, sample_token, sample_token_top, top_k_for,
};

/// Tokens that must match before a continuation is proposed.
pub const MIN_MATCH: usize = 3;

/// Index of every three-token sequence seen so far, with where it was last followed.
#[derive(Debug, Clone, Default)]
pub struct LookupDrafter {
    history: Vec<u32>,
    /// Trigram -> index of the token that followed it most recently.
    next_after: HashMap<[u32; MIN_MATCH], usize>,
    max_draft: usize,
}

/// Upper bound on a draft chain. The config caps `model.lookup_draft` at 16; a command-line value is clamped here so
/// arithmetic (`at + max`) and allocations (`Vec::with_capacity`) stay bounded whatever arrives.
pub const MAX_DRAFT: usize = 16;

impl LookupDrafter {
    /// A drafter proposing at most `max_draft` tokens (clamped to [`MAX_DRAFT`]).
    #[must_use]
    pub fn new(max_draft: usize) -> Self {
        Self {
            max_draft: max_draft.min(MAX_DRAFT),
            ..Self::default()
        }
    }

    /// Appends one token of context.
    pub fn push(&mut self, token: u32) {
        self.history.push(token);
        let n = self.history.len();
        // the trigram that ended just before `token` is now followed by something
        if n > MIN_MATCH {
            let key = [
                self.history[n - 4],
                self.history[n - 3],
                self.history[n - 2],
            ];
            self.next_after.insert(key, n - 1);
        }
    }

    /// Appends context (the prompt).
    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }

    /// Tokens of context seen.
    #[must_use]
    pub fn len(&self) -> usize {
        self.history.len()
    }

    /// No context yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// The continuation of the most recent earlier occurrence of the last three tokens, at most the `max_draft` given
    /// at construction (empty when there is none).
    #[must_use]
    pub fn draft(&self) -> Vec<u32> {
        self.draft_upto(self.max_draft)
    }

    fn draft_upto(&self, max: usize) -> Vec<u32> {
        let max = max.min(MAX_DRAFT);
        let n = self.history.len();
        if n < MIN_MATCH || max == 0 {
            return Vec::new();
        }
        let key = [
            self.history[n - 3],
            self.history[n - 2],
            self.history[n - 1],
        ];
        match self.next_after.get(&key) {
            Some(&at) => self.history[at..n.min(at.saturating_add(max))].to_vec(),
            None => Vec::new(),
        }
    }
}

impl Drafter for LookupDrafter {
    fn observe(&mut self, token: u32) {
        self.push(token);
    }

    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        self.draft_upto(max_draft)
    }
}

/// Draw-counter space of the coupled drafter's own draw (S06-R021, upstream `kSpecCtrDraft`): a probabilistic draft
/// is sampled from its q list with `philox(seed, draw | SPEC_CTR_DRAFT)` so that the draw is independent of the
/// verifier's accept/residual uniforms.
pub const SPEC_CTR_DRAFT: u64 = 1 << 61;
/// Draw-counter space of S06-R021's acceptance uniform (`u_accept`).
pub const SPEC_CTR_ACCEPT: u64 = 1 << 62;
/// Draw-counter space of S06-R021's residual uniform (`u_resid`).
pub const SPEC_CTR_RESID: u64 = 1 << 63;

/// One draft a [`Drafter`] proposes (S06-R021): the token and, when the drafter knows it, the distribution the token
/// was drawn from.
#[derive(Debug, Clone, PartialEq)]
pub struct Draft {
    /// The proposed token.
    pub token: u32,
    /// The drafter's post-chain distribution for this proposal, `(token id, probability)` pairs summing to 1 (at
    /// most [`crate::sampler::MAX_TOP_K`] entries); `None` means a point mass at `token` (for example the lookup
    /// drafter, which has nothing to sample).
    pub q: Option<Vec<(u32, f64)>>,
}

impl Draft {
    /// A point-mass draft (no distribution): the default for drafters that only propose tokens.
    #[must_use]
    pub fn point(token: u32) -> Self {
        Self { token, q: None }
    }
}

/// What a sampling drafter needs from the decode loop to draft for the coming verify window (S06-R020/R021).
#[derive(Debug, Clone, Copy)]
pub struct DraftCtx<'a> {
    /// The acceptance rule the loop will apply to this window.
    pub accept: DraftAccept,
    /// The target's sampling parameters: chain, penalties, seed and counter.
    pub sampling: &'a crate::sampler::SamplerParams,
    /// The draw row of the first draft: the loop verifies draft `j` with the draw
    /// `sampling.counter + first_row + j`, so a coupled drafter (S06-R020) must sample draft `j` with exactly that
    /// uniform, and a probabilistic one (S06-R021) takes its own from the same draw (see [`SPEC_CTR_DRAFT`]).
    pub first_row: u64,
}

/// A source of draft tokens for [`decode`] (spec S06-R008/R016).
///
/// When `max_draft` is 0 the decode loop never calls any method of the drafter (plain decoding). Otherwise it calls,
/// in order: [`observe`](Drafter::observe) for every prompt token before the first step and for every token it commits
/// afterwards (including the sampled token that starts each round); [`propose_detailed`](Drafter::propose_detailed) at
/// most once per step; and, after each verify window, [`on_round`](Drafter::on_round). A drafter sees only committed
/// tokens, never the drafts it proposed, so any proposal is safe: the decode loop keeps a draft only when the sampler
/// picks exactly that token (S06-R001/R002) or the opt-in probabilistic rule keeps it (S06-R021). Drafts cost time,
/// never output (coupled drafting, S06-R020, included: verification stays exact-match).
pub trait Drafter: Send {
    /// Whether [`propose_detailed`](Drafter::propose_detailed) may run on another thread while the decoder feeds the
    /// token just sampled (it reads only committed context and the drafter's own state, never the decoder). Default
    /// no. [`decode`] then feeds that token while the drafter proposes, so a round that drafts nothing costs the
    /// decoder's step alone.
    fn can_overlap(&self) -> bool {
        false
    }

    /// Appends one committed token of context. The decode loop calls this exactly once per token, in order.
    fn observe(&mut self, token: u32);

    /// Proposes up to `max_draft` tokens that may follow the current context. An empty vector means no draft for
    /// this step. The drafter must not treat the proposal as committed; the decode loop reports the outcome through
    /// [`on_round`](Drafter::on_round) and [`observe`](Drafter::observe).
    fn propose(&mut self, max_draft: usize) -> Vec<u32>;

    /// Proposes up to `max_draft` tokens with their distributions (S06-R020/R021). The decode loop calls this
    /// instead of [`propose`](Drafter::propose) for every window; `ctx` is `Some` when the loop may run an opt-in
    /// sampled mode and carries what a sampling drafter needs (the target's parameters, the acceptance rule and the
    /// draw row of the window's first draft). The default ignores `ctx` and wraps [`propose`](Drafter::propose), so
    /// a drafter that only proposes tokens keeps working unchanged.
    fn propose_detailed(&mut self, max_draft: usize, ctx: Option<&DraftCtx<'_>>) -> Vec<Draft> {
        let _ = ctx;
        self.propose(max_draft)
            .into_iter()
            .map(Draft::point)
            .collect()
    }

    /// Called after each verify window, once the accepted prefix is known. `accepted` is how many of the proposed
    /// drafts were kept; `committed` holds those kept tokens, which the drafter has already seen through
    /// [`observe`](Drafter::observe). A stateful drafter (for example one with its own cache) rolls back its
    /// speculative state here: it must not observe the committed tokens a second time. Not called for plain steps.
    fn on_round(&mut self, accepted: usize, committed: &[u32]) {
        let _ = (accepted, committed);
    }

    /// Whether this drafter needs the main model's residual rows (S06-R015/R016). When true, the decode loop feeds
    /// through [`Decoder::feed_traced`] and reports every committed position's row through
    /// [`observe_residuals`](Drafter::observe_residuals). False (the default) means the decode loop calls only
    /// `feed` and `feed_all`, exactly as before.
    fn wants_residuals(&self) -> bool {
        false
    }

    /// Residual rows (`HC * E` values each, in feeding order) of the positions the decode loop has just committed
    /// or fed. Called only when [`wants_residuals`](Drafter::wants_residuals) is true and the decoder returned them.
    /// Rows of rejected drafts are never reported.
    fn observe_residuals(&mut self, rows: &[f32]) {
        let _ = rows;
    }
}

/// The first candidates of a logits row and the row's length (S05-R014): what [`Decoder::feed_top`] returns in place of
/// the row.
#[derive(Debug, Clone, PartialEq)]
pub struct TopRow {
    /// The row's length (the vocabulary size).
    pub n_vocab: usize,
    /// (value, id) in the selection order: larger value first, lower id on ties, NaN and -inf left out; at most the `k`
    /// asked for.
    pub candidates: Vec<(f32, u32)>,
}

/// What the decode loop needs from a model run: feed tokens, and go back to an earlier point.
pub trait Decoder {
    /// A point to roll back to.
    type Checkpoint;
    /// Feeds tokens; returns the logits after the last one.
    ///
    /// # Errors
    /// The model's error.
    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, crate::model::ModelError>;
    /// Feeds tokens; returns the logits after each of them, row after row.
    ///
    /// # Errors
    /// The model's error.
    fn feed_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, crate::model::ModelError>;
    /// Feeds tokens once and returns the logits (after the last token, or after each token when `all_rows`) together
    /// with the residual rows of the model (S06-R015: `HC * E` values per token, in order), when it has them.
    ///
    /// The default feeds with `feed` or `feed_all` (one call, so the state advances once) and returns no residuals.
    /// A decoder that returns residuals for one call returns them for every call of the same kind.
    ///
    /// # Errors
    /// The model's error.
    fn feed_traced(
        &mut self,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), crate::model::ModelError> {
        let logits = if all_rows {
            self.feed_all(tokens)?
        } else {
            self.feed(tokens)?
        };
        Ok((logits, None))
    }
    /// After a verify window fed on top of the checkpoint `ck`, puts the decoder at the state after the first `rows_kept` rows of
    /// that window without running them again; `row` is the logits after row `rows_kept - 1`. Returns whether it did: `false`
    /// (the default) makes the loop restore the checkpoint and feed the kept prefix again. A decoder that can rewind (the HIP
    /// recurrent engine keeps a state per window row) turns a rejected draft from an extra pass into a few copies.
    fn rewind_window(&mut self, ck: &Self::Checkpoint, rows_kept: usize, row: &[f32]) -> bool {
        let _ = (ck, rows_kept, row);
        false
    }
    /// Proposes drafts to follow `next` (the token just sampled, not yet fed) from the decoder's own state, for a decoder that has
    /// a draft head built in (the HIP recurrent engine's MTP head keeps its inputs on the device). `None` (the default): the
    /// loop asks the drafter instead; `Some` with no tokens: no draft this step.
    fn self_draft(&mut self, next: u32, max_draft: usize) -> Option<Vec<u32>> {
        let _ = (next, max_draft);
        None
    }
    /// Feeds one token and returns the first `k` candidates of the logits after it instead of the row (S05-R014), when
    /// the decoder can (the logits stay where they were computed). `None` (the default): not offered, and nothing was
    /// fed. [`decode`] asks only during plain decoding (no drafts, so no checkpoint or window reads the row) and calls
    /// [`Self::sync_last`] before it returns.
    fn feed_top(
        &mut self,
        token: u32,
        k: usize,
    ) -> Option<Result<TopRow, crate::model::ModelError>> {
        let _ = (token, k);
        None
    }
    /// Brings the logits row of the last [`Self::feed_top`] to wherever the decoder keeps its last row, so a reader
    /// after the decode loop (a session save) sees it. The default does nothing.
    ///
    /// # Errors
    /// The model's error.
    fn sync_last(&mut self) -> Result<(), crate::model::ModelError> {
        Ok(())
    }
    /// Notes the current point.
    fn checkpoint(&self) -> Self::Checkpoint;
    /// Returns to a point noted earlier.
    fn restore(&mut self, ck: &Self::Checkpoint);
    /// Profiling hook (S23-R010): [`decode`] reports the seconds one sampler call took. The default ignores it; it
    /// changes no result.
    fn note_sample(&mut self, secs: f64) {
        let _ = secs;
    }
    /// Profiling hook (S23-R010): the seconds spent since the last call in the pass phases the decoder can split
    /// (`[embed, layers_device, layers_cpu, head]`, `0.0` = not separately measured), reset by the call. `None` (the
    /// default) = the decoder cannot split a pass. Read-only: it changes no result.
    fn take_phase_secs(&mut self) -> Option<[f64; 4]> {
        None
    }
}

/// Why decoding ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ending {
    /// The token budget ran out.
    Length,
    /// A stop token was sampled (it is not emitted).
    Stop,
    /// The caller asked to stop.
    Cancelled,
}

/// A failure while decoding.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    /// The model failed.
    #[error(transparent)]
    Model(#[from] crate::model::ModelError),
    /// The sampler failed.
    #[error(transparent)]
    Sampler(#[from] crate::sampler::SamplerError),
}

/// How a draft is accepted under sampling (S06-R002, R020, R021). Greedy decoding always uses exact match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftAccept {
    /// Keep a draft only when it equals the token the row's own draw picks (S06-R002). The default.
    #[default]
    Exact,
    /// Sample the draft with the verify row's own draw so the output is a function of the seed alone (S06-R020,
    /// upstream `coupled_draft.hpp`); the loop then keeps it by exact match, exactly as under [`Exact`](Self::Exact).
    /// Needs a drafter that can sample; a drafter with nothing to sample (prompt lookup) behaves as under `Exact`.
    Coupled,
    /// Keep a draft `d` with probability `min(1, p(d)/q(d))`, else emit a residual sample from `norm(max(0, p - q))`
    /// (S06-R021). A draft without a q list — or a `d` missing from it — is a point mass: kept with probability
    /// `p(d)`, residual `p` without `d` (upstream: "no q means point mass, never q = 0"). Draws:
    /// `u_accept = philox(seed, draw | 1<<62)`, `u_resid = philox(seed, draw | 1<<63)`, `draw = counter + position`;
    /// a q-list draft is sampled by the drafter with its own stream (`draw | 1<<61`). The output is distributed as
    /// plain sampling, but a seed no longer gives the plain text.
    Prob,
}

/// Settings of [`decode`].
pub struct DecodeParams<'a> {
    /// Sampling parameters.
    pub sampling: &'a crate::sampler::SamplerParams,
    /// Tokens that end the answer.
    pub stop: &'a [u32],
    /// Most tokens to emit.
    pub max_new: usize,
    /// Longest prompt-lookup draft verified per step (0 = plain decoding).
    pub max_draft: usize,
    /// How sampled drafts are accepted (S06-R021); ignored for greedy decoding and without drafts.
    pub accept: DraftAccept,
}

/// The residual weights of S06-R021 over `p`'s (truncated) support and their sum: `max(0, p - q)`, or `p` without
/// `d` for a point mass. A NaN entry stays NaN (the sum then fails the `> 0` test and the draft is accepted).
fn residual_weights(
    p: &[(u32, f64)],
    d: u32,
    q: Option<&[(u32, f64)]>,
    point: bool,
) -> (Vec<f64>, f64) {
    let mut w = Vec::with_capacity(p.len());
    let mut sum = 0.0;
    for &(id, pi) in p {
        let wi = if point {
            if id == d { 0.0 } else { pi }
        } else {
            let qi = q
                .and_then(|q| q.iter().find(|&&(qid, _)| qid == id).map(|&(_, pr)| pr))
                .unwrap_or(0.0);
            let wi = pi - qi;
            if wi < 0.0 { 0.0 } else { wi }
        };
        w.push(wi);
        sum += wi;
    }
    (w, sum)
}

/// The inverse-CDF pick of S06-R021's residual (upstream `spec_pick`): over `w[i]/sum`, the first cumulative sum
/// above `u` wins; past the end the last positive weight wins (the last entry when there is none).
fn spec_pick(p: &[(u32, f64)], w: &[f64], sum: f64, u: f32) -> u32 {
    let u = f64::from(u);
    let mut cum = 0.0;
    let mut last = None;
    for (i, &wi) in w.iter().enumerate() {
        if wi <= 0.0 || wi.is_nan() {
            continue; // non-positive and NaN weights are skipped, as upstream's `if (!(w[i] > 0.0))`
        }
        last = Some(p[i].0);
        cum += wi / sum;
        if u < cum {
            return p[i].0;
        }
    }
    last.unwrap_or_else(|| p.last().map_or(0, |&(id, _)| id))
}

/// One verify row of S06-R021 (ported from upstream `spec_prob.hpp`'s `spec_verify_row`, MIT, Niko1221 and
/// contributors; see `THIRD_PARTY_NOTICES.md`): a draft `d` with distribution `q` is kept
/// with probability `min(1, p(d)/q(d))`; on a reject the replacement is sampled from `norm(max(0, p - q))` over
/// `p`'s support (at most [`MAX_TOP_K`] entries). A draft with no list — or a `d` missing from it — is a point mass:
/// kept with probability `p(d)`, residual `p` without `d`. Returns the emitted token and whether it was the draft.
///
/// `p` must be the post-chain list the sampler draws from (penalties, top_k, top_p, min_p, temperature,
/// renormalised), never the raw softmax. The uniforms are S06-R021's: `u_accept` from `draw | 1<<62` and `u_resid`
/// from `draw | 1<<63`, with `draw` the row's own draw counter.
#[must_use]
pub fn spec_verify_row(
    p: &[(u32, f64)],
    d: u32,
    q: Option<&[(u32, f64)]>,
    u_accept: f32,
    u_resid: f32,
) -> (u32, bool) {
    let pd = p
        .iter()
        .find(|&&(id, _)| id == d)
        .map_or(0.0, |&(_, pr)| pr);
    let qd = q.and_then(|q| q.iter().find(|&&(id, _)| id == d).map(|&(_, pr)| pr));
    // a point mass unless a list holds d with a positive probability
    let point = !matches!(qd, Some(qd) if qd > 0.0);
    let accept = pd > 0.0
        && if point {
            f64::from(u_accept) < pd
        } else {
            f64::from(u_accept) * qd.unwrap_or(0.0) < pd
        };
    if accept {
        return (d, true);
    }
    let p = &p[..p.len().min(MAX_TOP_K)];
    let (w, sum) = residual_weights(p, d, q, point);
    if sum <= 0.0 || sum.is_nan() {
        return (d, true); // p and q agree everywhere (rounding): the draft is as likely as it can be
    }
    (spec_pick(p, &w, sum, u_resid), false)
}

/// Commits one accepted draft token: emits it, counts it and gives it to the history and the drafter.
fn accept_token(
    token: u32,
    produced: &mut usize,
    history: &mut Vec<i32>,
    drafter: &mut dyn Drafter,
    drafting: bool,
    on_token: &mut dyn FnMut(u32),
) {
    on_token(token);
    *produced += 1;
    history.push(token as i32);
    if drafting {
        drafter.observe(token);
    }
}

/// Temporary per-request timing of the speculative loop (`STRATA_SPEC_TIMING=1`), printed on drop.
struct SpecTiming {
    on: bool,
    propose: f64,
    rounds: usize,
    plain: f64,
    plain_n: usize,
    window: f64,
    window_n: usize,
    window_tokens: usize,
    start: std::time::Instant,
    observe: f64,
    sample: f64,
    restore: f64,
    replay: f64,
    rejects: usize,
    replay_tokens: usize,
}

impl SpecTiming {
    fn new() -> Self {
        Self {
            on: std::env::var_os("STRATA_SPEC_TIMING").is_some(),
            propose: 0.0,
            rounds: 0,
            plain: 0.0,
            plain_n: 0,
            window: 0.0,
            window_n: 0,
            window_tokens: 0,
            start: std::time::Instant::now(),
            observe: 0.0,
            sample: 0.0,
            restore: 0.0,
            replay: 0.0,
            rejects: 0,
            replay_tokens: 0,
        }
    }
}

impl Drop for SpecTiming {
    fn drop(&mut self) {
        if self.on {
            eprintln!(
                "spec-timing: propose {:.2}s over {} rounds ({:.0} ms each); plain feed {:.2}s over {} ({:.0} ms each); window feed {:.2}s over {} windows, {} tokens ({:.0} ms per window, {:.0} ms per token)",
                self.propose,
                self.rounds,
                1e3 * self.propose / self.rounds.max(1) as f64,
                self.plain,
                self.plain_n,
                1e3 * self.plain / self.plain_n.max(1) as f64,
                self.window,
                self.window_n,
                self.window_tokens,
                1e3 * self.window / self.window_n.max(1) as f64,
                1e3 * self.window / self.window_tokens.max(1) as f64
            );
            eprintln!(
                "spec-timing: total {:.2}s; observe_residuals+on_round {:.2}s; sampling {:.2}s",
                self.start.elapsed().as_secs_f64(),
                self.observe,
                self.sample
            );
            eprintln!(
                "spec-timing: {} rejected windows: restore {:.2}s ({:.0} ms each), replay feed {:.2}s over {} tokens ({:.0} ms per token)",
                self.rejects,
                self.restore,
                1e3 * self.restore / self.rejects.max(1) as f64,
                self.replay,
                self.replay_tokens,
                1e3 * self.replay / self.replay_tokens.max(1) as f64
            );
        }
    }
}

/// `STRATA_SPEC_OVERLAP=0` turns the overlapped draft round of [`decode`] off.
fn overlap_enabled() -> bool {
    std::env::var("STRATA_SPEC_OVERLAP").map_or(true, |v| v.trim() != "0")
}

/// Generates up to `max_new` tokens after `prompt` (whose last logits are `logits`), calling `on_token` for each.
/// With `max_draft > 0` the drafts that `drafter` proposes are verified in one pass per step. The tokens emitted are
/// the same with or without drafts, whatever the drafter proposes (spec S06-R001/R002/R016): a draft is kept only when
/// the sampler, given the same logits, history and draw counter as plain decoding, picks exactly it. Under
/// [`DraftAccept::Coupled`] the drafter may sample its drafts with that same draw (S06-R020); under
/// [`DraftAccept::Prob`] the acceptance is the probabilistic rule of S06-R021 instead, and the tokens are distributed
/// as plain sampling but a seed no longer gives the plain text. Returns the tokens emitted and why it ended.
///
/// `drafter` must be fresh (no context yet). With `max_draft > 0` this function feeds it the prompt through
/// [`Drafter::observe`]; with 0 it is not called at all.
///
/// # Errors
/// [`DecodeError`].
pub fn decode<D: Decoder>(
    d: &mut D,
    drafter: &mut dyn Drafter,
    prompt: &[u32],
    logits: Vec<f32>,
    p: &DecodeParams<'_>,
    cancelled: &dyn Fn() -> bool,
    on_token: &mut dyn FnMut(u32),
) -> Result<(usize, Ending), DecodeError> {
    let mut used_top = false;
    let out = decode_loop(
        d,
        drafter,
        prompt,
        logits,
        p,
        cancelled,
        on_token,
        &mut used_top,
    )?;
    // every exit of a loop that fed through `feed_top` (S05-R014): the decoder's last row is brought back before any
    // later reader (a session save) sees it
    if used_top {
        d.sync_last()?;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn decode_loop<D: Decoder>(
    d: &mut D,
    drafter: &mut dyn Drafter,
    prompt: &[u32],
    mut logits: Vec<f32>,
    p: &DecodeParams<'_>,
    cancelled: &dyn Fn() -> bool,
    on_token: &mut dyn FnMut(u32),
    used_top: &mut bool,
) -> Result<(usize, Ending), DecodeError> {
    // plain decoding with neutral penalties may feed through `feed_top` (S05-R014); `top` is then the row the next pick
    // reads instead of `logits`
    let top_k = if p.max_draft == 0 {
        top_k_for(p.sampling)
    } else {
        None
    };
    let mut top: Option<TopRow> = None;
    let mut history: Vec<i32> = prompt.iter().map(|&i| i as i32).collect();
    // with `max_draft` 0 the drafter is never used, so it is not fed either (plain decoding does no drafter work)
    let drafting = p.max_draft > 0;
    if drafting {
        for &t in prompt {
            drafter.observe(t);
        }
    }
    let mut produced = 0;
    // a token already decided by the residual of S06-R021, for the next position (it is not sampled again)
    let mut pending: Option<u32> = None;
    let prob = p.accept == DraftAccept::Prob && p.sampling.temperature > 0.0;
    let mut timing = SpecTiming::new();
    while produced < p.max_new {
        if cancelled() {
            return Ok((produced, Ending::Cancelled));
        }
        let next = match pending.take() {
            Some(t) => t,
            None => {
                let t = std::time::Instant::now();
                let tok = match top.take() {
                    Some(row) => {
                        sample_token_top(&row.candidates, row.n_vocab, p.sampling, produced as u64)?
                    }
                    None => sample_token(&logits, &history, p.sampling, produced as u64)?,
                };
                {
                    let e = t.elapsed().as_secs_f64();
                    timing.sample += e;
                    d.note_sample(e);
                }
                tok
            }
        };
        if p.stop.contains(&next) {
            return Ok((produced, Ending::Stop));
        }
        on_token(next);
        produced += 1;
        history.push(next as i32);
        if drafting {
            drafter.observe(next);
        }
        if produced >= p.max_new {
            break;
        }
        let ctx = DraftCtx {
            accept: p.accept,
            sampling: p.sampling,
            first_row: produced as u64,
        };
        let t_prop = std::time::Instant::now();
        if drafting
            && !prob
            && drafter.wants_residuals()
            && drafter.can_overlap()
            && overlap_enabled()
        {
            // the proposal needs the committed context and the residual rows before `next`, never the feed of `next`:
            // propose on a second thread while the decoder feeds `next`, then verify the drafts against the feed's
            // own logits (row 0) and a window of the drafts alone
            let max_draft = p.max_draft;
            let (mut drafts, fed) = std::thread::scope(|sc| {
                let dr = &mut *drafter;
                let cx = &ctx;
                let h = sc.spawn(move || dr.propose_detailed(max_draft, Some(cx)));
                let fed = d.feed_traced(&[next], false);
                let drafts = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                (drafts, fed)
            });
            let (next_logits, next_res) = fed?;
            if let Some(res) = next_res {
                drafter.observe_residuals(&res);
            }
            timing.propose += t_prop.elapsed().as_secs_f64();
            timing.rounds += 1;
            drafts.truncate(p.max_new - produced);
            if drafts.is_empty() {
                logits = next_logits;
                timing.plain += t_prop.elapsed().as_secs_f64();
                timing.plain_n += 1;
                continue;
            }
            let ck = d.checkpoint();
            let window: Vec<u32> = drafts.iter().map(|x| x.token).collect();
            let t_w = std::time::Instant::now();
            let (rows, window_res) = d.feed_traced(&window, true)?;
            timing.window += t_w.elapsed().as_secs_f64();
            timing.window_n += 1;
            timing.window_tokens += window.len();
            let nv = rows.len() / window.len();
            let mut kept = 0;
            while kept < drafts.len() && produced < p.max_new {
                let row = if kept == 0 {
                    &next_logits[..]
                } else {
                    &rows[(kept - 1) * nv..kept * nv]
                };
                let pick = sample_token(row, &history, p.sampling, produced as u64)?;
                if pick != window[kept] || p.stop.contains(&pick) {
                    break;
                }
                on_token(pick);
                produced += 1;
                history.push(pick as i32);
                drafter.observe(pick);
                kept += 1;
            }
            if let Some(res) = window_res
                && kept > 0
            {
                let row_len = res.len() / window.len();
                drafter.observe_residuals(&res[..kept * row_len]);
            }
            drafter.on_round(kept, &window[..kept]);
            if kept == drafts.len() {
                logits = rows[(kept - 1) * nv..kept * nv].to_vec();
            } else if kept == 0 {
                d.restore(&ck);
                logits = next_logits;
                timing.rejects += 1;
            } else {
                d.restore(&ck);
                logits = d.feed(&window[..kept])?;
                timing.rejects += 1;
                timing.replay_tokens += kept;
            }
            continue;
        }
        let mut drafts = if drafting {
            match d.self_draft(next, p.max_draft) {
                Some(tokens) => tokens.into_iter().map(Draft::point).collect(),
                None => drafter.propose_detailed(p.max_draft, Some(&ctx)),
            }
        } else {
            Vec::new()
        };
        timing.propose += t_prop.elapsed().as_secs_f64();
        timing.rounds += 1;
        drafts.truncate(p.max_new - produced);
        let residuals = drafting && drafter.wants_residuals();
        if drafts.is_empty() {
            let t_f = std::time::Instant::now();
            if residuals {
                let (l, res) = d.feed_traced(&[next], false)?;
                if let Some(res) = res {
                    drafter.observe_residuals(&res);
                }
                logits = l;
            } else if let Some(row) = top_k.and_then(|k| d.feed_top(next, k)) {
                top = Some(row?);
                *used_top = true;
            } else {
                logits = d.feed(&[next])?;
            }
            timing.plain += t_f.elapsed().as_secs_f64();
            timing.plain_n += 1;
            continue;
        }
        // verify window (S06-R003): [next, drafts...] in one pass, each row judged as plain decoding would
        let ck = d.checkpoint();
        let mut window = vec![next];
        window.extend(drafts.iter().map(|d| d.token));
        let t_w = std::time::Instant::now();
        let (rows, window_res) = if residuals {
            d.feed_traced(&window, true)?
        } else {
            (d.feed_all(&window)?, None)
        };
        timing.window += t_w.elapsed().as_secs_f64();
        timing.window_n += 1;
        timing.window_tokens += window.len();
        let nv = rows.len() / window.len();
        let mut kept = 0;
        while kept < drafts.len() && produced < p.max_new {
            let row = &rows[kept * nv..(kept + 1) * nv];
            let draft = drafts[kept].token;
            if prob {
                // S06-R021: a draft that is a stop token is not decided here (the position is resampled plainly
                // below; the same distribution). Otherwise `spec_verify_row` decides: min(1, p/q) from the draft's
                // list (a point mass for a draft without one), else the residual max(0, p - q).
                if p.stop.contains(&draft) {
                    break;
                }
                let draw = p.sampling.counter.wrapping_add(produced as u64);
                let t = std::time::Instant::now();
                let (ids, ex) = sample_distribution(row, &history, p.sampling)?;
                {
                    let e = t.elapsed().as_secs_f64();
                    timing.sample += e;
                    d.note_sample(e);
                }
                let plist: Vec<(u32, f64)> = ids.into_iter().zip(ex).collect();
                let u_accept = philox_uniform(p.sampling.seed, draw | SPEC_CTR_ACCEPT);
                let u_resid = philox_uniform(p.sampling.seed, draw | SPEC_CTR_RESID);
                let (token, accepted) =
                    spec_verify_row(&plist, draft, drafts[kept].q.as_deref(), u_accept, u_resid);
                if accepted {
                    accept_token(
                        token,
                        &mut produced,
                        &mut history,
                        drafter,
                        drafting,
                        on_token,
                    );
                    kept += 1;
                    continue;
                }
                pending = Some(token);
                break;
            }
            let t = std::time::Instant::now();
            let pick = sample_token(row, &history, p.sampling, produced as u64)?;
            {
                let e = t.elapsed().as_secs_f64();
                timing.sample += e;
                d.note_sample(e);
            }
            if pick != draft || p.stop.contains(&pick) {
                break;
            }
            on_token(pick);
            produced += 1;
            history.push(pick as i32);
            if drafting {
                drafter.observe(pick);
            }
            kept += 1;
        }
        let t_obs = std::time::Instant::now();
        if let Some(res) = window_res {
            // only the committed rows 0..=kept: row t is the residual of window[t], which sits at the position of
            // the token committed as t. Rows of rejected drafts are never reported (S06-R017).
            let row_len = res.len() / window.len();
            drafter.observe_residuals(&res[..(kept + 1) * row_len]);
        }
        let committed: Vec<u32> = drafts[..kept].iter().map(|d| d.token).collect();
        drafter.on_round(kept, &committed);
        timing.observe += t_obs.elapsed().as_secs_f64();
        if kept == drafts.len() {
            logits = rows[kept * nv..(kept + 1) * nv].to_vec();
        } else {
            // a draft was wrong: go back and process only what was kept (S06-R004). The drafts were truncated to the
            // remaining token budget above, so `kept < drafts.len()` means at least one more token fits.
            let t_r = std::time::Instant::now();
            if d.rewind_window(&ck, kept + 1, &rows[kept * nv..(kept + 1) * nv]) {
                logits = rows[kept * nv..(kept + 1) * nv].to_vec();
                timing.restore += t_r.elapsed().as_secs_f64();
                timing.rejects += 1;
            } else {
                d.restore(&ck);
                timing.restore += t_r.elapsed().as_secs_f64();
                let t_rf = std::time::Instant::now();
                logits = d.feed(&window[..=kept])?;
                timing.replay += t_rf.elapsed().as_secs_f64();
                timing.rejects += 1;
                timing.replay_tokens += kept + 1;
            }
        }
    }
    Ok((produced, Ending::Length))
}
