//! The resident KV window (S07-R005, ADR 0068) as arithmetic, with no device: which cells a card ring of `N` rows
//! holds, what a new chunk copies into it and what an attention has to bring from the host copy.
//!
//! Cell `c` of the window's cells lives at ring row `c % N`. The host copy holds every cell.

/// Cells to copy from the host copy into the ring: `count` of them from cell `cell` to row `row`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// The first cell.
    pub cell: usize,
    /// Its ring row.
    pub row: usize,
    /// How many.
    pub count: usize,
}

/// The state of a resident window. One for all layers: they hold the same cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvWindow {
    cells: usize,
    /// The oldest cell the ring is sure to hold. Not derived from the position: a submission that failed has perhaps
    /// overwritten rows while the position stayed.
    resident_from: usize,
}

impl KvWindow {
    /// A window of `cells` cells in a context of `context`; `None` where no window is needed (`cells >= context`) or
    /// possible (`cells == 0`, which callers refuse).
    #[must_use]
    pub fn for_context(cells: usize, context: usize) -> Option<Self> {
        (cells > 0 && cells < context).then_some(Self {
            cells,
            resident_from: 0,
        })
    }

    /// The ring's rows.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// The cells the staging buffer of a layer must hold.
    #[must_use]
    pub fn staging_cells(&self, context: usize) -> usize {
        context.saturating_sub(self.cells)
    }

    /// The cells below this come from the host copy, through staging; the rest are in the ring.
    #[must_use]
    pub fn staged(&self) -> usize {
        self.resident_from
    }

    /// The cells of a sequence of `pos` cells that are in the ring.
    #[must_use]
    pub fn on_card(&self, pos: usize) -> usize {
        pos.saturating_sub(self.resident_from).min(self.cells)
    }

    /// A chunk of `t` new cells from `pos`. Call it before the chunk is submitted. Returns what goes into the ring,
    /// after the chunk's cells are in the host copy.
    pub fn append(&mut self, pos: usize, t: usize) -> [Option<Span>; 2] {
        let end = pos + t;
        self.resident_from = self
            .resident_from
            .min(pos)
            .max(end.saturating_sub(self.cells));
        self.spans(pos.max(end.saturating_sub(self.cells)), end)
    }

    /// The sequence was replaced by `pos` cells (a restore, or a reset with 0): the ring is filled again with the
    /// newest of them, which this returns.
    pub fn restore(&mut self, pos: usize) -> [Option<Span>; 2] {
        self.resident_from = pos.saturating_sub(self.cells);
        self.spans(self.resident_from, pos)
    }

    /// `from..to`, at most a ring long, split where the ring wraps.
    fn spans(&self, from: usize, to: usize) -> [Option<Span>; 2] {
        let n = to - from;
        let row = from % self.cells;
        let first = n.min(self.cells - row);
        let span = |cell, row, count| (count > 0).then_some(Span { cell, row, count });
        [span(from, row, first), span(from + first, 0, n - first)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host copy, the ring and the staging buffer of one layer, each cell tagged with what was written to it.
    struct Sim {
        window: KvWindow,
        /// What the sequence holds: the tag of every cell below `pos`.
        truth: Vec<u64>,
        host: Vec<u64>,
        ring: Vec<u64>,
        tag: u64,
    }

    impl Sim {
        fn new(cells: usize, context: usize) -> Self {
            Self {
                window: KvWindow::for_context(cells, context).unwrap(),
                truth: Vec::new(),
                host: vec![0; context],
                ring: vec![0; cells],
                tag: 0,
            }
        }

        /// A chunk of `t` cells. `ok = false` is a submission that wrote its cells and then failed.
        fn append(&mut self, t: usize, ok: bool) {
            let pos = self.truth.len();
            let plan = self.window.append(pos, t);
            let new: Vec<u64> = (0..t).map(|i| self.tag + 1 + i as u64).collect();
            self.tag += t as u64;
            self.host[pos..pos + t].copy_from_slice(&new);
            for span in plan.into_iter().flatten() {
                for i in 0..span.count {
                    self.ring[span.row + i] = self.host[span.cell + i];
                }
            }
            let staged = self.window.staged();
            assert!(staged <= self.host.len() - self.ring.len(), "staging size");
            // what the attention of the chunk reads
            let mut want = self.truth.clone();
            want.extend_from_slice(&new);
            for (c, w) in want.iter().enumerate() {
                let got = if c < staged {
                    self.host[c]
                } else {
                    self.ring[c % self.ring.len()]
                };
                assert_eq!(got, *w, "cell {c} at pos {pos} + {t}, staged {staged}");
            }
            if ok {
                self.truth = want;
            }
        }

        /// The sequence replaced by `pos` cells: a slot restore, or a reset at 0.
        fn restore(&mut self, pos: usize) {
            self.truth = (0..pos)
                .map(|_| {
                    self.tag += 1;
                    self.tag
                })
                .collect();
            self.host[..pos].copy_from_slice(&self.truth);
            for span in self.window.restore(pos).into_iter().flatten() {
                for i in 0..span.count {
                    self.ring[span.row + i] = self.host[span.cell + i];
                }
            }
            assert_eq!(self.window.on_card(pos), pos.min(self.ring.len()));
        }
    }

    // covers S19-R195
    #[test]
    fn a_window_of_the_context_or_more_is_none() {
        assert!(KvWindow::for_context(8, 8).is_none());
        assert!(KvWindow::for_context(9, 8).is_none());
        assert!(KvWindow::for_context(0, 8).is_none());
        assert_eq!(KvWindow::for_context(3, 8).unwrap().staging_cells(8), 5);
    }

    // covers S19-R195
    #[test]
    fn spans_split_where_the_ring_wraps() {
        let mut w = KvWindow::for_context(4, 64).unwrap();
        let span = |cell, row, count| Some(Span { cell, row, count });
        assert_eq!(w.append(0, 3), [span(0, 0, 3), None]);
        assert_eq!(w.append(3, 3), [span(3, 3, 1), span(4, 0, 2)]);
        assert_eq!(w.staged(), 2);
        // a chunk longer than the ring: only its last cells go to the card
        assert_eq!(w.append(6, 9), [span(11, 3, 1), span(12, 0, 3)]);
        assert_eq!(w.staged(), 11);
        assert_eq!(w.on_card(15), 4);
    }

    // covers S19-R195
    #[test]
    fn every_read_finds_its_cell_after_appends_failures_and_restores() {
        let context = 40;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % n as u64) as usize
        };
        for cells in [1usize, 2, 5, 13, 39] {
            let mut sim = Sim::new(cells, context);
            for _ in 0..4000 {
                let room = context - sim.truth.len();
                match next(8) {
                    0 => sim.restore(next(context + 1)),
                    1 if room > 0 => sim.append(1 + next(room), false),
                    _ if room > 0 => sim.append(1 + next(room.min(9)), true),
                    _ => sim.restore(0),
                }
            }
        }
    }

    // covers S19-R195: a sequence cut without a restore (the ring keeps what is still its own)
    #[test]
    fn a_shorter_position_reads_the_host_copy_where_the_ring_was_overwritten() {
        let mut sim = Sim::new(4, 32);
        sim.append(20, true);
        for cut in [18, 16, 7, 0] {
            sim.truth.truncate(cut);
            sim.append(1, true);
            sim.append(3, true);
        }
    }
}
