//! Prompt-lookup drafting (spec S06-R030): guess the next tokens by finding the last three tokens earlier in the
//! context and proposing what followed them. Guesses only ever cost time, never change the output (S06-R001).

use std::collections::HashMap;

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

    /// The continuation of the most recent earlier occurrence of the last three tokens (empty when there is none).
    #[must_use]
    pub fn draft(&self) -> Vec<u32> {
        let n = self.history.len();
        if n < MIN_MATCH || self.max_draft == 0 {
            return Vec::new();
        }
        let key = [
            self.history[n - 3],
            self.history[n - 2],
            self.history[n - 1],
        ];
        match self.next_after.get(&key) {
            Some(&at) => self.history[at..n.min(at + self.max_draft)].to_vec(),
            None => Vec::new(),
        }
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
}

/// Generates up to `max_new` tokens after `prompt` (whose last logits are `logits`), calling `on_token` for each.
/// With `max_draft > 0` prompt-lookup drafts are verified in one pass per step. The tokens emitted are the same
/// with or without drafts (spec S06-R001/R002): a draft is kept only when the sampler, given the same logits,
/// history and draw counter as plain decoding, picks exactly it. Returns the tokens emitted and why it ended.
///
/// # Errors
/// [`DecodeError`].
pub fn decode<D: Decoder>(
    d: &mut D,
    prompt: &[u32],
    mut logits: Vec<f32>,
    p: &DecodeParams<'_>,
    cancelled: &dyn Fn() -> bool,
    on_token: &mut dyn FnMut(u32),
) -> Result<(usize, Ending), DecodeError> {
    use crate::sampler::sample_token;
    let mut history: Vec<i32> = prompt.iter().map(|&i| i as i32).collect();
    let mut drafter = (p.max_draft > 0).then(|| {
        let mut dr = LookupDrafter::new(p.max_draft);
        dr.extend(prompt);
        dr
    });
    let mut produced = 0;
    while produced < p.max_new {
        if cancelled() {
            return Ok((produced, Ending::Cancelled));
        }
        let next = sample_token(&logits, &history, p.sampling, produced as u64)?;
        if p.stop.contains(&next) {
            return Ok((produced, Ending::Stop));
        }
        on_token(next);
        produced += 1;
        history.push(next as i32);
        if let Some(dr) = &mut drafter {
            dr.push(next);
        }
        if produced >= p.max_new {
            break;
        }
        let mut drafts = drafter
            .as_ref()
            .map(LookupDrafter::draft)
            .unwrap_or_default();
        drafts.truncate(p.max_new - produced);
        if drafts.is_empty() {
            logits = d.feed(&[next])?;
            continue;
        }
        // verify window (S06-R003): [next, drafts...] in one pass, each row judged as plain decoding would
        let ck = d.checkpoint();
        let mut window = vec![next];
        window.extend(&drafts);
        let rows = d.feed_all(&window)?;
        let nv = rows.len() / window.len();
        let mut kept = 0;
        while kept < drafts.len() && produced < p.max_new {
            let row = &rows[kept * nv..(kept + 1) * nv];
            let pick = sample_token(row, &history, p.sampling, produced as u64)?;
            if pick != drafts[kept] || p.stop.contains(&pick) {
                break;
            }
            on_token(pick);
            produced += 1;
            history.push(pick as i32);
            if let Some(dr) = &mut drafter {
                dr.push(pick);
            }
            kept += 1;
        }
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
