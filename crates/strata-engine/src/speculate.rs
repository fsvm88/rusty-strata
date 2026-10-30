//! Prompt-lookup drafting (spec S06-R030): guess the next tokens by finding the last three tokens earlier in the
//! context and proposing what followed them. Guesses only ever cost time, never change the output (S06-R001).

use std::collections::HashMap;

use crate::sampler::{philox_uniform, sample_distribution, sample_token};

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

impl LookupDrafter {
    /// A drafter proposing at most `max_draft` tokens.
    #[must_use]
    pub fn new(max_draft: usize) -> Self {
        Self {
            max_draft,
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
            Some(&at) => self.history[at..n.min(at + max)].to_vec(),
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

/// A source of draft tokens for [`decode`] (spec S06-R008/R016).
///
/// When `max_draft` is 0 the decode loop never calls any method of the drafter (plain decoding). Otherwise it calls,
/// in order: [`observe`](Drafter::observe) for every prompt token before the first step and for every token it commits
/// afterwards (including the sampled token that starts each round); [`propose`](Drafter::propose) at most once per
/// step; and, after each verify window, [`on_round`](Drafter::on_round).
/// A drafter sees only committed tokens, never the drafts it proposed, so any proposal is safe: the decode loop keeps
/// a draft only when the sampler picks exactly that token (S06-R001/R002). Drafts cost time, never output.
pub trait Drafter {
    /// Appends one committed token of context. The decode loop calls this exactly once per token, in order.
    fn observe(&mut self, token: u32);

    /// Proposes up to `max_draft` tokens that may follow the current context. An empty vector means no draft for
    /// this step. The drafter must not treat the proposal as committed; the decode loop reports the outcome through
    /// [`on_round`](Drafter::on_round) and [`observe`](Drafter::observe).
    fn propose(&mut self, max_draft: usize) -> Vec<u32>;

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
    /// Notes the current point.
    fn checkpoint(&self) -> Self::Checkpoint;
    /// Returns to a point noted earlier.
    fn restore(&mut self, ck: &Self::Checkpoint);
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

/// How a draft is accepted under sampling (S06-R002, R021). Greedy decoding always uses exact match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftAccept {
    /// Keep a draft only when it equals the token the row's own draw picks (S06-R002). The default.
    #[default]
    Exact,
    /// Keep a draft `d` with probability `p(d)`, else emit a residual sample from `p` with `d` removed (S06-R021).
    /// Draws: `u_accept = philox(seed, draw | 1<<62)`, `u_resid = philox(seed, draw | 1<<63)`, `draw = counter + position`.
    /// For point-mass drafts only (the lookup drafter); the output is distributed as plain sampling but a seed no
    /// longer gives the plain text.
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

/// The residual sample of S06-R021 for a point-mass draft `draft`: the inverse-CDF pick over the distribution `(ids, ex)`
/// with `draft` removed, drawn with `u`. `None` when nothing else has mass (the caller accepts the draft then).
fn residual_pick(ids: &[u32], ex: &[f64], draft: u32, u: f32) -> Option<u32> {
    let sum: f64 = ids
        .iter()
        .zip(ex)
        .filter(|&(&id, _)| id != draft)
        .map(|(_, &e)| e)
        .sum();
    if sum.is_nan() || sum <= 0.0 {
        return None;
    }
    let u = f64::from(u);
    let mut cum = 0.0;
    let mut last = None;
    for (&id, &e) in ids.iter().zip(ex) {
        if id == draft || e.is_nan() || e <= 0.0 {
            continue;
        }
        last = Some(id);
        cum += e / sum;
        if u < cum {
            return Some(id);
        }
    }
    last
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

/// Generates up to `max_new` tokens after `prompt` (whose last logits are `logits`), calling `on_token` for each.
/// With `max_draft > 0` the drafts that `drafter` proposes are verified in one pass per step. The tokens emitted are
/// the same with or without drafts, whatever the drafter proposes (spec S06-R001/R002/R016): a draft is kept only when
/// the sampler, given the same logits, history and draw counter as plain decoding, picks exactly it. Returns the
/// tokens emitted and why it ended.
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
    mut logits: Vec<f32>,
    p: &DecodeParams<'_>,
    cancelled: &dyn Fn() -> bool,
    on_token: &mut dyn FnMut(u32),
) -> Result<(usize, Ending), DecodeError> {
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
    while produced < p.max_new {
        if cancelled() {
            return Ok((produced, Ending::Cancelled));
        }
        let next = match pending.take() {
            Some(t) => t,
            None => sample_token(&logits, &history, p.sampling, produced as u64)?,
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
        let mut drafts = if drafting {
            drafter.propose(p.max_draft)
        } else {
            Vec::new()
        };
        drafts.truncate(p.max_new - produced);
        let residuals = drafting && drafter.wants_residuals();
        if drafts.is_empty() {
            logits = if residuals {
                let (l, res) = d.feed_traced(&[next], false)?;
                if let Some(res) = res {
                    drafter.observe_residuals(&res);
                }
                l
            } else {
                d.feed(&[next])?
            };
            continue;
        }
        // verify window (S06-R003): [next, drafts...] in one pass, each row judged as plain decoding would
        let ck = d.checkpoint();
        let mut window = vec![next];
        window.extend(&drafts);
        let (rows, window_res) = if residuals {
            d.feed_traced(&window, true)?
        } else {
            (d.feed_all(&window)?, None)
        };
        let nv = rows.len() / window.len();
        let mut kept = 0;
        while kept < drafts.len() && produced < p.max_new {
            let row = &rows[kept * nv..(kept + 1) * nv];
            if prob {
                // S06-R021 for a point-mass draft: a draft that is a stop token is not decided here (the position is
                // resampled plainly below; the same distribution). Otherwise accept with p(d), else the residual.
                let draft = drafts[kept];
                if p.stop.contains(&draft) {
                    break;
                }
                let draw = p.sampling.counter.wrapping_add(produced as u64);
                let (ids, ex) = sample_distribution(row, &history, p.sampling)?;
                let pd = ids
                    .iter()
                    .zip(&ex)
                    .find(|&(&id, _)| id == draft)
                    .map_or(0.0, |(_, &e)| e);
                let u_accept = f64::from(philox_uniform(p.sampling.seed, draw | 1u64 << 62));
                if u_accept < pd {
                    accept_token(
                        draft,
                        &mut produced,
                        &mut history,
                        drafter,
                        drafting,
                        on_token,
                    );
                    kept += 1;
                    continue;
                }
                let u_resid = philox_uniform(p.sampling.seed, draw | 1u64 << 63);
                match residual_pick(&ids, &ex, draft, u_resid) {
                    Some(r) => {
                        pending = Some(r);
                        break;
                    }
                    None => {
                        accept_token(
                            draft,
                            &mut produced,
                            &mut history,
                            drafter,
                            drafting,
                            on_token,
                        );
                        kept += 1;
                        continue;
                    }
                }
            }
            let pick = sample_token(row, &history, p.sampling, produced as u64)?;
            if pick != drafts[kept] || p.stop.contains(&pick) {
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
        if let Some(res) = window_res {
            // only the committed rows 0..=kept: row t is the residual of window[t], which sits at the position of
            // the token committed as t. Rows of rejected drafts are never reported (S06-R017).
            let row_len = res.len() / window.len();
            drafter.observe_residuals(&res[..(kept + 1) * row_len]);
        }
        drafter.on_round(kept, &drafts[..kept]);
        if kept == drafts.len() {
            logits = rows[kept * nv..(kept + 1) * nv].to_vec();
        } else if produced < p.max_new {
            // a draft was wrong: go back and process only what was kept (S06-R004)
            d.restore(&ck);
            logits = d.feed(&window[..=kept])?;
        }
    }
    Ok((produced, Ending::Length))
}
