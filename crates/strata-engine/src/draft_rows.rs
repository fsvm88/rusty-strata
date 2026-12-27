//! Which positions an MTP draft head with its own KV cache has seen (ADR 0045).
//!
//! The head's row at position `q` is made from the token at `q` and the main model's hidden state at `q - 1`, and fills one cell of
//! the head's cache. Rows the model has fed wait here, with their hidden states in a buffer of the engine, until the next proposal turns
//! them into cells. This is the bookkeeping only: the HIP and the Vulkan engine own the buffers and run the head.

/// Where the hidden state of a [`DraftRow`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenSource {
    /// The state kept from the position before the first pending row.
    Kept,
    /// Pending row `.0` of the engine's buffer.
    Pending(usize),
}

/// One row to run through the head: the token at `pos` with the hidden state of `pos - 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftRow {
    /// The position of the token.
    pub pos: usize,
    /// The token.
    pub token: u32,
    /// The hidden state of the position before it.
    pub hidden: HiddenSource,
}

/// The rows a draft head waits for and the cells it has.
#[derive(Debug, Clone)]
pub struct DraftRows {
    capacity: usize,
    /// The position of the first pending row.
    pos0: usize,
    tokens: Vec<u32>,
    /// Positions `1..=cells` have true cells (position 0 has no row).
    cells: usize,
    /// The last anchor's position and token: its cell was made before the model was fed the token.
    anchor: Option<(usize, u32)>,
    /// The engine keeps the hidden state of position `pos0 - 1`.
    kept: bool,
}

impl DraftRows {
    /// For an engine whose buffer holds `capacity` hidden rows.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            pos0: 0,
            tokens: Vec::new(),
            cells: 0,
            anchor: None,
            kept: false,
        }
    }

    /// Forgets the sequence: a new request, or a state from somewhere else.
    pub fn reset(&mut self) {
        *self = Self::new(self.capacity);
    }

    /// The pending rows.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.tokens.len()
    }

    /// Whether `n` more rows need the pending ones turned into cells first ([`Self::plan`] and [`Self::commit`] without an anchor).
    #[must_use]
    pub fn is_full_for(&self, n: usize) -> bool {
        self.tokens.len() + n > self.capacity
    }

    /// The sequence goes on at `pos`: what was recorded from there on (the rejected rows of a verify window, or more after a
    /// rollback) is not part of it.
    pub fn rewind(&mut self, pos: usize) {
        // the cell of `pos` itself stays: it is the anchor's, and `record` checks its token
        self.cells = self.cells.min(pos);
        if pos < self.pos0 {
            // the kept state belongs to a later position
            self.kept = false;
            self.pos0 = pos;
            self.tokens.clear();
        } else {
            self.tokens.truncate(pos - self.pos0);
        }
    }

    /// Records that the model feeds `tokens` at `pos`; returns the row of the buffer their hidden states go to. Rows that do not reach
    /// `pos`, or leave no room, are lost: the cells they would have made stay as they are.
    pub fn record(&mut self, pos: usize, tokens: &[u32]) -> usize {
        self.rewind(pos);
        if self.cells == pos && self.anchor != tokens.first().map(|&t| (pos, t)) {
            self.cells = pos.saturating_sub(1);
        }
        if self.pos0 + self.tokens.len() != pos || self.is_full_for(tokens.len()) {
            self.tokens.clear();
            self.kept = false;
        }
        if self.tokens.is_empty() && self.pos0 != pos {
            self.pos0 = pos;
            self.kept = false;
        }
        let at = self.tokens.len();
        self.tokens.extend_from_slice(tokens);
        at
    }

    /// The rows to run so that every position before `pos` has its cell, in order; with `anchor`, the token sampled for `pos`, its row
    /// comes last. `None` when the anchor has no hidden state to go with: there is no draft this time.
    #[must_use]
    pub fn plan(&mut self, pos: usize, anchor: Option<u32>) -> Option<Vec<DraftRow>> {
        self.rewind(pos);
        let source = |i: usize| match i.checked_sub(1) {
            Some(before) => Some(HiddenSource::Pending(before)),
            None => self.kept.then_some(HiddenSource::Kept),
        };
        let mut rows: Vec<DraftRow> = Vec::new();
        for (i, &token) in self.tokens.iter().enumerate() {
            let q = self.pos0 + i;
            if q > self.cells
                && let Some(hidden) = source(i)
            {
                rows.push(DraftRow {
                    pos: q,
                    token,
                    hidden,
                });
            }
        }
        if let Some(token) = anchor {
            if self.pos0 + self.tokens.len() != pos {
                return None;
            }
            let hidden = source(self.tokens.len())?;
            if pos > 0 {
                rows.push(DraftRow { pos, token, hidden });
            }
        }
        Some(rows)
    }

    /// The rows of [`Self::plan`] have run. Returns the pending row whose hidden state the engine has to keep for the next round.
    #[must_use]
    pub fn commit(&mut self, pos: usize, anchor: Option<u32>) -> Option<usize> {
        let last = self.tokens.len().checked_sub(1);
        if let Some(last) = last {
            self.kept = true;
            self.cells = self.cells.max(self.pos0 + last);
            self.pos0 += self.tokens.len();
            self.tokens.clear();
        }
        if let Some(token) = anchor {
            self.cells = self.cells.max(pos);
            self.anchor = Some((pos, token));
        }
        last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An engine that keeps the position of every hidden state instead of its values, and checks each row the head runs.
    struct Model {
        rows: DraftRows,
        /// The token at every position fed.
        fed: Vec<u32>,
        hidden: Vec<usize>,
        kept: usize,
        /// The token each cell was made from.
        cells: Vec<Option<u32>>,
        next: u32,
    }

    const CAP: usize = 16;

    impl Model {
        fn new() -> Self {
            Self {
                rows: DraftRows::new(CAP),
                fed: Vec::new(),
                hidden: vec![usize::MAX; CAP],
                kept: usize::MAX,
                cells: vec![None; 512],
                next: 0,
            }
        }

        fn token(&mut self) -> u32 {
            self.next += 1;
            self.next
        }

        fn run(&mut self, anchor: Option<u32>) -> bool {
            let pos = self.fed.len();
            let Some(rows) = self.rows.plan(pos, anchor) else {
                return false;
            };
            for r in &rows {
                let state = match r.hidden {
                    HiddenSource::Kept => self.kept,
                    HiddenSource::Pending(i) => self.hidden[i],
                };
                assert_eq!(state + 1, r.pos, "the hidden state of the position before");
                self.cells[r.pos] = Some(r.token);
            }
            assert!(
                rows.windows(2).all(|w| w[0].pos + 1 == w[1].pos),
                "{rows:?}"
            );
            if let Some(i) = self.rows.commit(pos, anchor) {
                self.kept = self.hidden[i];
            }
            true
        }

        fn feed(&mut self, tokens: &[u32]) {
            let pos = self.fed.len();
            if self.rows.is_full_for(tokens.len()) {
                self.run(None);
            }
            let at = self.rows.record(pos, tokens);
            for (i, &t) in tokens.iter().enumerate() {
                self.hidden[at + i] = pos + i;
                self.fed.push(t);
            }
        }

        fn prompt(&mut self, n: usize) {
            let tokens: Vec<u32> = (0..n).map(|_| self.token()).collect();
            tokens.chunks(CAP).for_each(|c| self.feed(c));
        }

        /// The positions whose cell is missing or made from another token.
        fn holes(&self) -> Vec<usize> {
            (1..self.fed.len())
                .filter(|&q| self.cells[q] != Some(self.fed[q]))
                .collect()
        }
    }

    // covers S24-R031
    #[test]
    fn every_position_gets_its_cell_whatever_the_windows_keep() {
        for prompt in [1, 2, CAP - 1, CAP, CAP + 1, 40] {
            let mut m = Model::new();
            m.prompt(prompt);
            for round in 0..60 {
                let next = m.token();
                assert!(m.run(Some(next)), "prompt {prompt} round {round}");
                let (base, kept) = (m.fed.len(), 1 + round * 7 % 4);
                let window = [next, m.token(), m.token(), m.token()];
                m.feed(&window);
                m.fed.truncate(base + kept);
                if round % 5 == 4 {
                    // plain steps right after a rewind, with no proposal between
                    m.prompt(3);
                }
            }
            let next = m.token();
            assert!(m.run(Some(next)));
            assert_eq!(m.holes(), [0usize; 0], "prompt {prompt}");
        }
    }

    #[test]
    fn another_token_than_the_anchor_gets_its_own_cell() {
        let mut m = Model::new();
        m.prompt(6);
        let sampled = m.token();
        assert!(m.run(Some(sampled)));
        // the reply was cancelled there, and the next request goes on with something else
        m.prompt(4);
        let next = m.token();
        assert!(m.run(Some(next)));
        assert_eq!(m.holes(), [0usize; 0]);
    }

    #[test]
    fn a_rollback_behind_the_cells_makes_them_again() {
        let mut m = Model::new();
        m.prompt(20);
        let next = m.token();
        assert!(m.run(Some(next)));
        // back into the prompt; the hidden state of the position before is gone, so one cell cannot be made again
        m.fed.truncate(8);
        m.prompt(6);
        let next = m.token();
        assert!(m.run(Some(next)));
        assert_eq!(m.holes(), [8]);
    }

    #[test]
    fn without_a_hidden_state_for_the_anchor_there_is_no_draft() {
        let mut m = Model::new();
        assert!(!m.run(Some(1)), "an empty sequence");
        m.prompt(5);
        m.rows.reset();
        assert!(!m.run(Some(1)), "a state from somewhere else");
        m.prompt(1);
        assert!(m.run(Some(9)), "one step later there is");
    }

    #[test]
    fn a_gap_or_a_full_buffer_drops_the_older_rows() {
        let mut r = DraftRows::new(8);
        assert_eq!(r.record(0, &[1, 2, 3]), 0);
        assert_eq!(r.record(3, &[4]), 3);
        assert_eq!(r.record(9, &[5, 6]), 0, "a gap");
        assert_eq!(r.pending(), 2);
        assert!(r.is_full_for(7) && !r.is_full_for(6));
        assert_eq!(r.record(11, &[7; 8]), 0, "no room");
        assert_eq!(r.pending(), 8);
        // the same positions again: they replace, they do not add
        assert_eq!(r.record(11, &[7; 8]), 0);
        assert_eq!(r.pending(), 8);
    }
}
